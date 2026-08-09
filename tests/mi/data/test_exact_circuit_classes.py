from __future__ import annotations

import pickle

import pytest
import torch

from mi.data.exact_circuit_classes import (
    CircuitCase,
    build_exact_circuit_classes,
    build_exact_circuit_cv_manifest,
    exact_class_group_ids,
    load_feature_bank_case_node_names,
    load_staged_circuit_cases,
)
from mi.data.feature_bank import (
    INTERPBENCH_RAW_FEATURE_VERSION,
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    atomic_torch_save,
    write_feature_bank_manifest,
)


def make_case(
    case_id: str,
    source: str,
    program_name: str,
    edges: list[tuple[str, str]],
    *,
    nodes: list[str] | None = None,
) -> CircuitCase:
    inferred_nodes = sorted({node for edge in edges for node in edge})
    if nodes is not None:
        inferred_nodes = sorted(nodes)
    return CircuitCase(
        case_id=case_id,
        source=source,
        program_name=program_name,
        edges=tuple(sorted(edges)),
        nodes=tuple(inferred_nodes),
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
    manifest_num_nodes: int | None = None,
    manifest_num_edges: int = 1,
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
                num_nodes=len(node_names) if manifest_num_nodes is None else manifest_num_nodes,
                num_edges=manifest_num_edges,
            ),
            shards=(),
        ),
    )
    atomic_torch_save(
        layout.graph_path("interpbench", case_id),
        {
            "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
            "ground_truth_mask": torch.tensor([1.0], dtype=torch.float32),
            "node_names": list(node_names),
            "edge_records": [
                _edge_record(
                    edge_idx=0,
                    src_idx=0,
                    dst_idx=1,
                    src_name=node_names[0],
                    dst_name=node_names[1],
                )
            ],
            "num_nodes": len(node_names),
            "num_edges": 1,
        },
    )
    return layout


def test_build_exact_circuit_classes_requires_exact_node_and_edge_equality():
    base = make_case(
        "1",
        "original",
        "square-root",
        [("hook_embed", "blocks.0.hook_mlp_in")],
        nodes=["hook_embed", "blocks.0.hook_mlp_in"],
    )
    duplicate = make_case(
        "2",
        "new",
        "make_first_element",
        [("hook_embed", "blocks.0.hook_mlp_in")],
        nodes=["hook_embed", "blocks.0.hook_mlp_in"],
    )
    extra_isolated = make_case(
        "3",
        "original",
        "square-root-with-extra-node",
        [("hook_embed", "blocks.0.hook_mlp_in")],
        nodes=["hook_embed", "blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"],
    )

    exact_classes = build_exact_circuit_classes([base, duplicate, extra_isolated])

    assert len(exact_classes) == 2
    assert [member.case_id for member in exact_classes[0].members] == ["1", "2"]
    assert [member.case_id for member in exact_classes[1].members] == ["3"]


def test_build_exact_circuit_cv_manifest_assigns_whole_classes_to_folds():
    exact_classes = build_exact_circuit_classes(
        [
            make_case("1", "original", "a", [("n1", "n2")]),
            make_case("2", "new", "b", [("n1", "n2")]),
            make_case("3", "original", "c", [("x1", "x2")]),
            make_case("4", "new", "d", [("y1", "y2")]),
            make_case("5", "original", "e", [("z1", "z2")]),
        ]
    )

    manifest = build_exact_circuit_cv_manifest(exact_classes, n_folds=3)

    assert manifest.n_cases == 5
    assert manifest.n_exact_classes == 4
    assert len(manifest.folds) == 3
    assert sorted(manifest.case_to_exact_class) == ["1", "2", "3", "4", "5"]
    val_case_sets = [set(fold.val_case_ids) for fold in manifest.folds]
    assert sum("1" in fold for fold in val_case_sets) == 1
    assert sum("2" in fold for fold in val_case_sets) == 1
    assert any({"1", "2"} <= fold for fold in val_case_sets)
    assert sorted(manifest.diagnostics["fold_val_exact_class_counts"]) == [1, 1, 2]
    assert sorted(manifest.diagnostics["fold_val_case_counts"]) == [1, 2, 2]


def test_exact_class_group_ids_maps_members_to_representatives():
    exact_classes = build_exact_circuit_classes(
        [
            make_case("10", "original", "a", [("n1", "n2")]),
            make_case("11", "new", "b", [("n1", "n2")]),
            make_case("12", "original", "c", [("m1", "m2")]),
        ]
    )

    assert exact_class_group_ids(exact_classes) == {
        "10": "10",
        "11": "10",
        "12": "12",
    }


def test_load_staged_circuit_cases_uses_companion_node_inventory(tmp_path):
    interpbench_case_dir = tmp_path / "interpbench" / "3"
    interpbench_case_dir.mkdir(parents=True)
    with open(interpbench_case_dir / "edges.pkl", "wb") as handle:
        pickle.dump([("hook_embed", "blocks.0.hook_mlp_in")], handle)

    cases = load_staged_circuit_cases(
        data_root=tmp_path,
        include_case_ids=["3"],
        case_id_to_nodes={
            "3": (
                "blocks.0.hook_mlp_in",
                "blocks.0.hook_mlp_out",
                "hook_embed",
            ),
        },
    )

    assert len(cases) == 1
    assert cases[0].case_id == "3"
    assert cases[0].nodes == (
        "blocks.0.hook_mlp_in",
        "blocks.0.hook_mlp_out",
        "hook_embed",
    )


def test_load_staged_circuit_cases_falls_back_to_edge_induced_nodes(tmp_path):
    interpbench_case_dir = tmp_path / "interpbench" / "3"
    interpbench_case_dir.mkdir(parents=True)
    with open(interpbench_case_dir / "edges.pkl", "wb") as handle:
        pickle.dump(
            [
                ("hook_embed", "blocks.0.hook_mlp_in"),
                ("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"),
            ],
            handle,
        )

    cases = load_staged_circuit_cases(
        data_root=tmp_path,
        include_case_ids=["3"],
    )

    assert len(cases) == 1
    assert cases[0].nodes == (
        "blocks.0.hook_mlp_in",
        "blocks.0.hook_mlp_out",
        "hook_embed",
    )


def test_load_feature_bank_case_node_names_reads_cached_graph_nodes(tmp_path):
    layout = _write_feature_bank_graph_case(
        tmp_path,
        case_id="3",
        node_names=["hook_embed", "blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"],
    )

    case_id_to_nodes = load_feature_bank_case_node_names(
        layout,
        benchmark="interpbench",
        include_case_ids=["3"],
    )

    assert case_id_to_nodes == {
        "3": ("hook_embed", "blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out")
    }


def test_load_feature_bank_case_node_names_rejects_manifest_graph_mismatch(tmp_path):
    layout = _write_feature_bank_graph_case(
        tmp_path,
        case_id="3",
        node_names=["hook_embed", "blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"],
        manifest_num_nodes=4,
    )

    with pytest.raises(ValueError, match="num_nodes does not match the manifest"):
        load_feature_bank_case_node_names(
            layout,
            benchmark="interpbench",
            include_case_ids=["3"],
        )
