from __future__ import annotations

import torch

from mi.data.interpbench_case_adapter import ArtifactOnlyAdditionalTracrBenchCase
from mi.data.exact_circuit_classes import CircuitCase
from mi.data.feature_bank import (
    INTERPBENCH_RAW_FEATURE_VERSION,
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    atomic_torch_save,
    write_feature_bank_manifest,
)
from mi.data.interpbench_circuit_provenance import (
    analyze_case_ground_truth_provenance,
    build_case_ground_truth_provenances_from_feature_bank,
    build_circuit_snapshot,
)


class DummyCircuit:
    def __init__(
        self,
        *,
        nodes: tuple[str, ...],
        edges: tuple[tuple[str, str], ...],
        result_node: str | None = None,
    ) -> None:
        self.nodes = nodes
        self.edges = edges
        self._result_node = result_node

    def get_result_node(self) -> str:
        if self._result_node is None:
            raise AttributeError("no result node")
        return self._result_node


class DummyBenchmarkCase:
    __module__ = "circuits_benchmark.benchmark.cases.case_3"

    def __init__(self, circuit: DummyCircuit) -> None:
        self._circuit = circuit

    def get_ll_gt_circuit(self, granularity: str = "acdc_hooks") -> DummyCircuit:
        assert granularity == "acdc_hooks"
        return self._circuit

    def get_relative_path_from_root(self) -> str:
        return "circuits_benchmark/benchmark/cases/case_3.py"


def make_case(
    case_id: str,
    *,
    source: str = "original",
    program_name: str = "task",
    edges: tuple[tuple[str, str], ...],
    nodes: tuple[str, ...] | None = None,
) -> CircuitCase:
    resolved_nodes = (
        nodes
        if nodes is not None
        else tuple(sorted({node for edge in edges for node in edge}))
    )
    return CircuitCase(
        case_id=case_id,
        source=source,
        program_name=program_name,
        edges=tuple(sorted(edges)),
        nodes=tuple(sorted(resolved_nodes)),
    )


def _edge_record(
    *,
    edge_idx: int,
    src_idx: int,
    dst_idx: int,
    src_name: str,
    dst_name: str,
) -> dict[str, object]:
    return {
        "edge_idx": edge_idx,
        "src_idx": src_idx,
        "dst_idx": dst_idx,
        "src_name": src_name,
        "dst_name": dst_name,
        "src_module_name": src_name,
        "dst_module_name": dst_name,
        "src_head_idx": None,
        "dst_head_idx": None,
        "write_matrix": torch.ones((1, 1), dtype=torch.float32),
        "read_matrix": torch.ones((1, 1), dtype=torch.float32),
    }


def _write_feature_bank_graph_case(
    root,
    *,
    case_id: str,
    node_names: list[str],
    edges: list[tuple[int, int]],
) -> FeatureBankLayout:
    layout = FeatureBankLayout(root)
    write_feature_bank_manifest(
        layout,
        FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id=case_id,
            feature_version=INTERPBENCH_RAW_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="graph.pt",
                num_nodes=len(node_names),
                num_edges=len(edges),
            ),
            shards=(),
        ),
    )
    atomic_torch_save(
        layout.graph_path("interpbench", case_id),
        {
            "edge_index": torch.tensor(edges, dtype=torch.long).transpose(0, 1),
            "ground_truth_mask": torch.ones(len(edges), dtype=torch.float32),
            "node_names": list(node_names),
            "edge_records": [
                _edge_record(
                    edge_idx=edge_idx,
                    src_idx=src_idx,
                    dst_idx=dst_idx,
                    src_name=node_names[src_idx],
                    dst_name=node_names[dst_idx],
                )
                for edge_idx, (src_idx, dst_idx) in enumerate(edges)
            ],
            "num_nodes": len(node_names),
            "num_edges": len(edges),
        },
    )
    return layout


def test_build_circuit_snapshot_tracks_components_and_output_boundary():
    snapshot = build_circuit_snapshot(
        nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_mlp_out",
            "blocks.0.hook_resid_post",
        ),
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"),
        ),
    )

    assert snapshot.n_nodes == 4
    assert snapshot.n_edges == 2
    assert snapshot.n_components == 2
    assert snapshot.has_resid_post_node is True
    assert snapshot.resid_post_nodes == ("blocks.0.hook_resid_post",)
    assert snapshot.resid_post_in_degree == 0
    assert snapshot.resid_post_out_degree == 0
    assert snapshot.components[0].kind in {"mlp fragment", "embedding source"}
    assert snapshot.components[1].kind == "output boundary"


def test_build_circuit_snapshot_expands_node_inventory_from_edges_and_terminal():
    snapshot = build_circuit_snapshot(
        nodes=("hook_embed",),
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
        terminal_node="blocks.0.hook_resid_post",
    )

    assert snapshot.nodes == (
        "blocks.0.hook_mlp_in",
        "blocks.0.hook_resid_post",
        "hook_embed",
    )
    assert snapshot.terminal_node == "blocks.0.hook_resid_post"


def test_analyze_case_ground_truth_provenance_marks_isolated_terminal_output_drop(monkeypatch):
    released_case = make_case(
        "3",
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"),
        ),
    )
    rebuilt_circuit = DummyCircuit(
        nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_mlp_out",
            "blocks.0.hook_resid_post",
        ),
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"),
        ),
        result_node="blocks.0.hook_resid_post",
    )

    monkeypatch.setattr(
        "mi.data.interpbench_circuit_provenance._load_benchmark_case",
        lambda case_id: DummyBenchmarkCase(rebuilt_circuit),
    )

    provenance = analyze_case_ground_truth_provenance(released_case)

    assert provenance.reconstruction_status == "benchmark_native_reconstructed"
    assert provenance.terminal_output_status == "isolated_terminal_output_only_in_reconstruction"
    assert "released_without_resid_post_node" in provenance.diagnostic_flags
    assert "reconstructed_has_terminal_node" in provenance.diagnostic_flags
    assert provenance.reconstructed_only_nodes == ("blocks.0.hook_resid_post",)
    assert provenance.released_only_nodes == ()


def test_analyze_case_ground_truth_provenance_handles_unavailable_reconstruction(monkeypatch):
    released_case = make_case(
        "173",
        source="new",
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
    )

    def raise_missing(_case_id: str):
        raise FileNotFoundError("no benchmark-native case generator")

    monkeypatch.setattr(
        "mi.data.interpbench_circuit_provenance._load_benchmark_case",
        raise_missing,
    )

    provenance = analyze_case_ground_truth_provenance(released_case)

    assert provenance.reconstruction_status == "unavailable"
    assert provenance.terminal_output_status == "unresolved_without_reconstruction"
    assert provenance.reconstructed is None
    assert provenance.reconstruction_error == "no benchmark-native case generator"


def test_analyze_case_ground_truth_provenance_marks_artifact_only_reconstruction(
    monkeypatch,
):
    released_case = make_case(
        "173",
        source="new",
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
    )
    artifact_only_case = ArtifactOnlyAdditionalTracrBenchCase(
        case_id="173",
        task_name="make_swap_first_last",
        task_description="demo",
        test_lists=(
            {"input": [0, 1], "output": [1, 0]},
        ),
        input_encoder=object(),
        output_encoder=object(),
        published_model=object(),
        max_seq_len=5,
        output_vocab_size=4,
        categorical=True,
        task_spec={"rasp_code": "def make_swap_first_last():\n    return rasp.tokens\n"},
    )
    rebuilt_circuit = DummyCircuit(
        nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_resid_post",
        ),
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_resid_post"),
        ),
        result_node="blocks.0.hook_resid_post",
    )

    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._artifact_only_gt_circuit",
        lambda case, granularity: rebuilt_circuit,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_circuit_provenance._load_benchmark_case",
        lambda case_id: artifact_only_case,
    )

    provenance = analyze_case_ground_truth_provenance(released_case)

    assert provenance.reconstruction_status == "artifact_only_reconstructed"
    assert provenance.benchmark_case_origin == "artifact_only_atb"
    assert provenance.benchmark_case_reference == "submodules/tracrbench/dataset/make_swap_first_last"
    assert provenance.reconstructed is not None
    assert provenance.terminal_output_status == "terminal_output_only_in_reconstruction"


def test_analyze_case_ground_truth_provenance_keeps_reconstruction_without_terminal_node(
    monkeypatch,
):
    released_case = make_case(
        "8",
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"),
        ),
    )
    rebuilt_circuit = DummyCircuit(
        nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_mlp_out",
        ),
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"),
        ),
        result_node=None,
    )

    monkeypatch.setattr(
        "mi.data.interpbench_circuit_provenance._load_benchmark_case",
        lambda case_id: DummyBenchmarkCase(rebuilt_circuit),
    )

    provenance = analyze_case_ground_truth_provenance(released_case)

    assert provenance.reconstruction_status == "benchmark_native_reconstructed"
    assert provenance.reconstructed is not None
    assert provenance.reconstructed.terminal_node is None
    assert provenance.terminal_output_status == "unresolved_without_terminal_node"
    assert "reconstructed_without_terminal_node" in provenance.diagnostic_flags


def test_analyze_case_ground_truth_provenance_uses_terminal_node_not_any_resid_post(monkeypatch):
    released_case = make_case(
        "13",
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_resid_post"),
        ),
        nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_resid_post",
        ),
    )
    rebuilt_circuit = DummyCircuit(
        nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_resid_post",
            "blocks.1.hook_resid_post",
        ),
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_resid_post"),
            ("blocks.0.hook_resid_post", "blocks.1.hook_resid_post"),
        ),
        result_node="blocks.1.hook_resid_post",
    )

    monkeypatch.setattr(
        "mi.data.interpbench_circuit_provenance._load_benchmark_case",
        lambda case_id: DummyBenchmarkCase(rebuilt_circuit),
    )

    provenance = analyze_case_ground_truth_provenance(released_case)

    assert provenance.released.has_resid_post_node is True
    assert provenance.reconstructed.terminal_node == "blocks.1.hook_resid_post"
    assert provenance.terminal_output_status == "terminal_output_only_in_reconstruction"


def test_analyze_case_ground_truth_provenance_fails_closed_when_terminal_node_missing_from_nodes(
    monkeypatch,
):
    released_case = make_case(
        "14",
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
    )
    rebuilt_circuit = DummyCircuit(
        nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_in",
        ),
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
        result_node="blocks.0.hook_resid_post",
    )

    monkeypatch.setattr(
        "mi.data.interpbench_circuit_provenance._load_benchmark_case",
        lambda case_id: DummyBenchmarkCase(rebuilt_circuit),
    )

    provenance = analyze_case_ground_truth_provenance(released_case)

    assert provenance.reconstruction_status == "failed"
    assert provenance.reconstructed is None
    assert provenance.terminal_output_status == "unresolved_after_reconstruction_failure"
    assert "reconstruction_failed" in provenance.diagnostic_flags
    assert "result node is absent from circuit.nodes" in str(provenance.reconstruction_error)


def test_analyze_case_ground_truth_provenance_fails_closed_when_edges_reference_missing_nodes(
    monkeypatch,
):
    released_case = make_case(
        "15",
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
    )
    rebuilt_circuit = DummyCircuit(
        nodes=("hook_embed",),
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
        result_node=None,
    )

    monkeypatch.setattr(
        "mi.data.interpbench_circuit_provenance._load_benchmark_case",
        lambda case_id: DummyBenchmarkCase(rebuilt_circuit),
    )

    provenance = analyze_case_ground_truth_provenance(released_case)

    assert provenance.reconstruction_status == "failed"
    assert provenance.reconstructed is None
    assert provenance.terminal_output_status == "unresolved_after_reconstruction_failure"
    assert "edges reference nodes absent from circuit.nodes" in str(provenance.reconstruction_error)


def test_build_case_ground_truth_provenances_from_feature_bank_uses_cached_graphs(tmp_path, monkeypatch):
    layout = _write_feature_bank_graph_case(
        tmp_path,
        case_id="3",
        node_names=[
            "hook_embed",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_mlp_out",
            "blocks.0.hook_resid_post",
        ],
        edges=[(0, 1), (1, 2)],
    )
    released_case = make_case(
        "3",
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_in"),
            ("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"),
        ),
    )

    monkeypatch.setattr(
        "mi.data.interpbench_circuit_provenance._load_benchmark_case",
        lambda case_id: (_ for _ in ()).throw(AssertionError("unexpected benchmark-case load")),
    )

    [provenance] = build_case_ground_truth_provenances_from_feature_bank(
        [released_case],
        layout=layout,
    )

    assert provenance.reconstruction_status == "feature_bank_graph_reconstructed"
    assert provenance.benchmark_case_origin == "feature_bank_graph"
    assert provenance.benchmark_case_reference == "interpbench/3/graph.pt"
    assert provenance.reconstructed is not None
    assert provenance.reconstructed.terminal_node == "blocks.0.hook_resid_post"
    assert provenance.terminal_output_status == "isolated_terminal_output_only_in_reconstruction"
