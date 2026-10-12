from __future__ import annotations

import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _dependency in ("interpbench", "acdc", "iit", "tracr"):
    _dependency_path = _REPO_ROOT / "submodules" / _dependency
    if str(_dependency_path) not in sys.path:
        sys.path.append(str(_dependency_path))

from mi.evaluation import official_interpbench_evaluation as official
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
)


def _install_optional_pygraphviz_import_stub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow InterpBench evaluation imports when pygraphviz is not installed."""
    try:
        __import__("pygraphviz")
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "pygraphviz", ModuleType("pygraphviz"))


def _single_mask_patch_model(*, dtype: torch.dtype) -> SimpleNamespace:
    return SimpleNamespace(
        new_prune_scores=lambda *, init_val: {
            "mask": torch.full((1,), init_val, dtype=dtype)
        }
    )


@pytest.mark.parametrize("score", [0.0, -0.0, 0.5, -0.5])
def test_scores_round_trip_exactly_through_patch_mask_cells(score: float) -> None:
    prune_scores = official._scores_to_prune_scores(
        patch_model=_single_mask_patch_model(dtype=torch.float32),
        patch_identities=[{"patch_destination_module": "mask", "patch_idx": [0]}],
        scores=[score],
    )

    stored_score = float(prune_scores["mask"][0].item())
    assert stored_score == score
    if score == 0.0:
        assert math.copysign(1.0, stored_score) == math.copysign(1.0, score)


@pytest.mark.parametrize("score", [0.1, 1e40])
def test_patch_mask_rejects_rounding_and_overflow(
    score: float,
) -> None:
    with pytest.raises(ValueError, match="score changed|write a score"):
        official._scores_to_prune_scores(
            patch_model=_single_mask_patch_model(dtype=torch.float32),
            patch_identities=[{"patch_destination_module": "mask", "patch_idx": [0]}],
            scores=[score],
        )


def test_patch_mask_rejects_aliased_storage_after_all_scores_are_written() -> None:
    shared_mask = torch.zeros((1,), dtype=torch.float32)
    patch_model = SimpleNamespace(
        new_prune_scores=lambda *, init_val: {
            "first": shared_mask,
            "second": shared_mask,
        }
    )

    with pytest.raises(ValueError, match="score changed"):
        official._scores_to_prune_scores(
            patch_model=patch_model,
            patch_identities=[
                {"patch_destination_module": "first", "patch_idx": [0]},
                {"patch_destination_module": "second", "patch_idx": [0]},
            ],
            scores=[0.25, 0.5],
        )


@pytest.mark.parametrize(
    ("observed", "message"),
    [
        ([{"edge_idx": 0}], "missing edges"),
        ([{"edge_idx": 0}, {"edge_idx": 1}, {"edge_idx": 2}], "extra edges"),
        ([{"edge_idx": 0}, {"edge_idx": 0}], "duplicate edges"),
        ([{"edge_idx": 1}, {"edge_idx": 0}], "permuted"),
        ([{"edge_idx": 0}, {"edge_idx": 9}], "do not match the expected edges"),
    ],
)
def test_exact_edge_identity_rejects_missing_extra_duplicate_permuted_and_fuzzy(
    observed: list[dict[str, int]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        official._require_exact_ordered_identities(
            expected=({"edge_idx": 0}, {"edge_idx": 1}),
            observed=observed,
            context="test identities",
        )


def test_official_qkv_promotion_collapses_to_attention_head(monkeypatch) -> None:
    _install_optional_pygraphviz_import_stub(monkeypatch)
    from circuits_benchmark.utils.circuit.circuit import Circuit
    from circuits_benchmark.utils.circuit.circuit_node import CircuitNode
    from circuits_benchmark.utils.circuit.prepare_circuit import (
        prepare_circuit_for_evaluation,
    )

    circuit = Circuit()
    source = CircuitNode("blocks.0.hook_mlp_out")
    for letter in "qkv":
        circuit.add_edge(
            source,
            CircuitNode(f"blocks.1.hook_{letter}_input", 2),
        )

    promoted = prepare_circuit_for_evaluation(circuit)

    assert set(promoted.edges) == {
        (
            source,
            CircuitNode("blocks.1.attn.hook_result", 2),
        )
    }


def test_official_promotion_groups_preserve_duplicated_targets_and_max_gradients(
    monkeypatch,
) -> None:
    _install_optional_pygraphviz_import_stub(monkeypatch)
    write = torch.ones(1, 1)
    read = torch.ones(1, 1)
    destinations = (
        ("a1.h2.q", "blocks.1.hook_q_input", 2),
        ("a1.h2.k", "blocks.1.hook_k_input", 2),
        ("a1.h2.v", "blocks.1.hook_v_input", 2),
        ("m1.in", "blocks.1.hook_mlp_in", None),
    )
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor(
            [[0, 0, 0, 0], [1, 2, 3, 4]],
            dtype=torch.long,
        ),
        ground_truth_mask=torch.tensor([1.0, 1.0, 1.0, 1.0]),
        node_names=("m0.out", *(item[0] for item in destinations)),
        edge_records=tuple(
            RawGraphEdgeRecord(
                edge_idx=index,
                src_idx=0,
                dst_idx=index + 1,
                src_name="m0.out",
                dst_name=dst_name,
                src_module_name="blocks.0.hook_mlp_out",
                dst_module_name=dst_module_name,
                src_head_idx=None,
                dst_head_idx=dst_head_idx,
                write_matrix=write,
                read_matrix=read,
            )
            for index, (dst_name, dst_module_name, dst_head_idx) in enumerate(
                destinations
            )
        ),
        num_nodes=5,
        num_edges=4,
    )

    groups = official.build_official_interpbench_promoted_edge_groups(raw_graph)
    grouped_indices = dict(
        zip(
            groups.promoted_edge_identities,
            groups.constituent_edge_indices,
            strict=True,
        )
    )
    head_identity = (
        "blocks.0.hook_mlp_out",
        None,
        "blocks.1.attn.hook_result",
        2,
    )
    assert grouped_indices[head_identity] == (0, 1, 2)
    assert groups.dropped_edge_indices == ()

    logits = torch.tensor([0.2, 0.9, 0.9, -0.4], requires_grad=True)
    promoted_logits, promoted_labels = official.promote_interpbench_logits_and_labels(
        logits,
        raw_graph.ground_truth_mask,
        groups,
    )
    head_index = groups.promoted_edge_identities.index(head_identity)
    assert promoted_logits[head_index].item() == pytest.approx(0.9)
    assert promoted_labels[head_index].item() == 1.0
    promoted_logits[head_index].backward()
    assert logits.grad.tolist() == pytest.approx([0.0, 0.5, 0.5, 0.0])


def test_official_targets_duplicate_one_head_label_to_qkv_constituents(
    monkeypatch,
) -> None:
    _install_optional_pygraphviz_import_stub(monkeypatch)
    from circuits_benchmark.utils.circuit.circuit import Circuit
    from circuits_benchmark.utils.circuit.circuit_node import CircuitNode
    from circuits_benchmark.utils.circuit.prepare_circuit import (
        prepare_circuit_for_evaluation,
    )

    source = CircuitNode("blocks.0.hook_mlp_out")
    qkv_identities = tuple(
        (
            source.name,
            source.index,
            f"blocks.1.hook_{letter}_input",
            2,
        )
        for letter in "qkv"
    )
    mlp_identity = (
        source.name,
        source.index,
        "blocks.1.hook_mlp_in",
        None,
    )
    api = SimpleNamespace(
        circuit_class=Circuit,
        circuit_node_class=CircuitNode,
        prepare_circuit_for_evaluation=prepare_circuit_for_evaluation,
    )
    groups = official.build_official_interpbench_promoted_edge_groups_from_identities(
        (*qkv_identities, mlp_identity),
        api=api,
    )
    full = Circuit()
    truth = Circuit()
    for identity in (*qkv_identities, mlp_identity):
        edge = (
            CircuitNode(identity[0], identity[1]),
            CircuitNode(identity[2], identity[3]),
        )
        full.add_edge(*edge)
        if identity in qkv_identities:
            truth.add_edge(*edge)

    targets = official.build_official_interpbench_promoted_edge_targets(
        groups,
        full_circuit=full,
        gt_circuit=truth,
        api=api,
    )

    head_identity = (
        source.name,
        source.index,
        "blocks.1.attn.hook_result",
        2,
    )
    head_index = groups.promoted_edge_identities.index(head_identity)
    mlp_index = groups.promoted_edge_identities.index(
        (
            source.name,
            source.index,
            "blocks.1.hook_mlp_out",
            None,
        )
    )
    assert targets.promoted_labels[head_index].item() == 1.0
    assert targets.promoted_labels[mlp_index].item() == 0.0
    torch.testing.assert_close(targets.raw_labels, torch.tensor([1.0, 1.0, 1.0, 0.0]))


def test_promotion_rejects_inconsistent_qkv_labels() -> None:
    groups = official.OfficialInterpBenchPromotedEdgeGroups(
        raw_edge_count=3,
        promoted_edge_identities=(("src", None, "head", 0),),
        constituent_edge_indices=((0, 1, 2),),
        dropped_edge_indices=(),
    )

    with pytest.raises(ValueError, match="same label"):
        official.promote_interpbench_logits_and_labels(
            torch.tensor([0.1, 0.2, 0.3]),
            torch.tensor([1.0, 0.0, 1.0]),
            groups,
        )
