from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from mi.data.interpbench import InterpBenchTask, load_interpbench_task
from mi.data.interpbench_training_labels import (
    INTERPBENCH_GROUND_TRUTH_METADATA,
    build_interpbench_training_label_graph,
    describe_interpbench_behavior_metric,
)
from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchPromotedEdgeGroups,
)


@pytest.mark.parametrize(
    ("case_name", "is_categorical", "expected"),
    (("ioi", True, "ioi_kl"), ("3", True, "kl"), ("12", False, "l2")),
)
def test_describe_interpbench_behavior_metric(
    case_name: str,
    is_categorical: bool,
    expected: str,
) -> None:
    assert describe_interpbench_behavior_metric(case_name, is_categorical) == expected


def test_ground_truth_metadata_names_the_official_target_path() -> None:
    assert INTERPBENCH_GROUND_TRUTH_METADATA == {
        "ground_truth_provenance": "official_interpbench_get_gt_circuit",
        "ground_truth_format": (
            "official_promoted_labels_duplicated_to_raw_constituents"
        ),
        "ground_truth_reference": (
            "circuits_benchmark.utils.iit._acdc_utils.get_gt_circuit"
        ),
        "ground_truth_evaluation": "interpbench_promoted_head_auroc",
        "officially_dropped_raw_edges": "excluded_from_supervision",
    }


@dataclass(frozen=True)
class _Node:
    module_name: str
    head_idx: int | None


@dataclass(frozen=True)
class _Edge:
    src: _Node
    dest: _Node


def test_training_labels_use_official_ground_truth_and_duplicate_qkv(
    monkeypatch,
) -> None:
    qkv_edges = tuple(
        _Edge(
            _Node("blocks.0.hook_mlp_out", None),
            _Node(f"blocks.1.hook_{letter}_input", 2),
        )
        for letter in "qkv"
    )
    negative_edge = _Edge(
        _Node("blocks.0.hook_resid_pre", None),
        _Node("blocks.0.hook_mlp_in", None),
    )
    patch_model = SimpleNamespace(edges={*qkv_edges, negative_edge})
    correspondence = object()

    class _Case:
        def get_name(self):
            return "3"

        def get_correspondence(self, *, same_size):
            assert same_size is False
            return correspondence

        def get_ll_gt_circuit(self, *args, **kwargs):
            raise AssertionError("Only InterpBench's get_gt_circuit may build labels")

    case = _Case()
    task = InterpBenchTask(case_id="3", model=object())
    api = object()
    full_circuit = object()
    gt_circuit = object()
    observed_identities = None

    monkeypatch.setattr(
        "mi.data.interpbench_training_labels.load_interpbench_benchmark_case",
        lambda case_id, *, task: case,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_training_labels.build_official_interpbench_patchable_model",
        lambda **kwargs: patch_model,
    )

    def build_circuits(**kwargs):
        assert kwargs == {
            "case": case,
            "ll_model": task.model,
            "hl_ll_corr": correspondence,
            "api": api,
        }
        return full_circuit, gt_circuit

    monkeypatch.setattr(
        "mi.data.interpbench_training_labels.build_official_interpbench_ground_truth_circuits",
        build_circuits,
    )

    def build_groups(identities, *, api):
        nonlocal observed_identities
        observed_identities = tuple(identities)
        assert api is not None
        return OfficialInterpBenchPromotedEdgeGroups(
            raw_edge_count=4,
            promoted_edge_identities=(
                ("source", None, "head", 2),
                ("source", None, "mlp", None),
            ),
            constituent_edge_indices=((0, 1, 2), (3,)),
            dropped_edge_indices=(),
        )

    monkeypatch.setattr(
        "mi.data.interpbench_training_labels.build_official_interpbench_promoted_edge_groups_from_identities",
        build_groups,
    )

    def build_targets(groups, **kwargs):
        assert kwargs == {
            "full_circuit": full_circuit,
            "gt_circuit": gt_circuit,
            "api": api,
        }
        assert observed_identities is not None
        return SimpleNamespace(
            raw_labels=torch.tensor(
                [
                    float("hook_resid_pre" not in identity[0])
                    for identity in observed_identities
                ]
            )
        )

    monkeypatch.setattr(
        "mi.data.interpbench_training_labels.build_official_interpbench_promoted_edge_targets",
        build_targets,
    )

    observed_patch_model, positive_edges = build_interpbench_training_label_graph(
        task,
        device="cpu",
        api=api,
    )

    assert observed_patch_model is patch_model
    assert positive_edges == set(qkv_edges)


@pytest.mark.parametrize(
    ("factorized", "separate_qkv"),
    ((False, True), (True, False), (False, False)),
)
def test_training_rejects_nonofficial_candidate_graphs(
    factorized: bool,
    separate_qkv: bool,
) -> None:
    with pytest.raises(ValueError, match="factorized=True and separate_qkv=True"):
        build_interpbench_training_label_graph(
            InterpBenchTask(case_id="3", model=object()),
            factorized=factorized,
            separate_qkv=separate_qkv,
        )


@pytest.mark.requires_data
def test_case3_persisted_raw_labels_equal_official_promoted_ground_truth() -> None:
    from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case
    from mi.evaluation.official_interpbench_evaluation import (
        build_official_interpbench_ground_truth_circuits,
        build_official_interpbench_promoted_edge_groups,
        build_official_interpbench_promoted_edge_targets,
    )
    from mi.graphs.from_auto_circuit import CircuitGraphBuilder
    from mi.graphs.raw_graph_artifact import coerce_raw_graph_artifact
    from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload

    task = load_interpbench_task("3", device="cpu")
    patch_model, positive_edges = build_interpbench_training_label_graph(
        task,
        device="cpu",
    )
    graph_data = CircuitGraphBuilder().build(
        patch_model,
        ground_truth_edges=positive_edges,
    )
    raw_graph = coerce_raw_graph_artifact(
        build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=graph_data,
        )
    )
    case = load_interpbench_benchmark_case("3", task=task)
    full_circuit, gt_circuit = build_official_interpbench_ground_truth_circuits(
        case=case,
        ll_model=task.model,
        hl_ll_corr=case.get_correspondence(same_size=False),
    )
    groups = build_official_interpbench_promoted_edge_groups(raw_graph)
    targets = build_official_interpbench_promoted_edge_targets(
        groups,
        full_circuit=full_circuit,
        gt_circuit=gt_circuit,
    )

    torch.testing.assert_close(raw_graph.ground_truth_mask, targets.raw_labels)
    positive_head2 = [
        index
        for index, identity in enumerate(groups.promoted_edge_identities)
        if identity[2] == "blocks.1.attn.hook_result"
        and identity[3] == 2
        and targets.promoted_labels[index].item() == 1.0
    ]
    assert positive_head2
    for index in positive_head2:
        constituent_labels = raw_graph.ground_truth_mask[
            list(groups.constituent_edge_indices[index])
        ]
        assert bool((constituent_labels == 1).all().item())
