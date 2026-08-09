from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    FeatureTensorSpec,
    INTERPBENCH_RAW_FEATURE_VERSION,
    write_feature_bank_manifest,
)
from mi.data.interpbench_feature_graph_audit import (
    analyze_ground_truth_edge_compatibility,
    build_interpbench_feature_graph_audit,
    cached_raw_edge_to_reference_name,
    write_interpbench_feature_graph_audit,
)


def _write_case(tmp_path: Path) -> FeatureBankLayout:
    layout = FeatureBankLayout(tmp_path)
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="3",
        feature_version=INTERPBENCH_RAW_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=4,
            num_edges=2,
        ),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=2,
                tensors=(
                    FeatureTensorSpec("position_mask", (2, 5), "bool"),
                    FeatureTensorSpec("edge_source_state_indices_group_0", (1,), "int64"),
                    FeatureTensorSpec("edge_dest_state_indices_group_0", (1,), "int64"),
                    FeatureTensorSpec("source_clean_token_ids_group_0", (2, 5), "int64"),
                    FeatureTensorSpec("source_corrupt_token_ids_group_0", (2, 5), "int64"),
                    FeatureTensorSpec("source_vocab_size_group_0", (), "int64"),
                    FeatureTensorSpec("source_pos_size_group_0", (), "int64"),
                    FeatureTensorSpec("dest_grad_group_0", (2, 1, 5, 2), "float32"),
                    FeatureTensorSpec("edge_source_state_indices_group_1", (1,), "int64"),
                    FeatureTensorSpec("edge_dest_state_indices_group_1", (1,), "int64"),
                    FeatureTensorSpec("source_clean_group_1", (2, 1, 5, 4), "float32"),
                    FeatureTensorSpec("source_corrupt_group_1", (2, 1, 5, 4), "float32"),
                    FeatureTensorSpec("dest_grad_group_1", (2, 1, 5, 5), "float32"),
                ),
            ),
            FeatureBankShard(
                pool=FeatureBankPool.VAL_SUPPORT,
                relative_path="val_support.pt",
                example_count=1,
                tensors=(
                    FeatureTensorSpec("position_mask", (1, 5), "bool"),
                    FeatureTensorSpec("edge_source_state_indices_group_0", (1,), "int64"),
                    FeatureTensorSpec("edge_dest_state_indices_group_0", (1,), "int64"),
                    FeatureTensorSpec("source_clean_token_ids_group_0", (1, 5), "int64"),
                    FeatureTensorSpec("source_corrupt_token_ids_group_0", (1, 5), "int64"),
                    FeatureTensorSpec("source_vocab_size_group_0", (), "int64"),
                    FeatureTensorSpec("source_pos_size_group_0", (), "int64"),
                    FeatureTensorSpec("dest_grad_group_0", (1, 1, 5, 2), "float32"),
                    FeatureTensorSpec("edge_source_state_indices_group_1", (1,), "int64"),
                    FeatureTensorSpec("edge_dest_state_indices_group_1", (1,), "int64"),
                    FeatureTensorSpec("source_clean_group_1", (1, 1, 5, 4), "float32"),
                    FeatureTensorSpec("source_corrupt_group_1", (1, 1, 5, 4), "float32"),
                    FeatureTensorSpec("dest_grad_group_1", (1, 1, 5, 5), "float32"),
                ),
            ),
        ),
        metadata={
            "train_support_size": 2,
            "val_support_size": 1,
        },
    )
    write_feature_bank_manifest(layout, manifest)
    graph_payload = {
        "edge_index": torch.tensor([[0, 2], [1, 3]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([1.0, 0.0], dtype=torch.float32),
        "node_names": ["input", "a0.h0.q", "a0.h0", "resid_post"],
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "input",
                "dst_name": "a0.h0.q",
                "src_module_name": "blocks.0.hook_resid_pre",
                "dst_module_name": "blocks.0.hook_q_input",
                "src_head_idx": None,
                "dst_head_idx": 0,
                "src_state_kind": "token_position_coefficients",
                "src_vocab_size": 6,
                "src_pos_size": 2,
                "write_matrix": torch.zeros(8, 3),
                "read_matrix": torch.zeros(3, 2),
            },
            {
                "edge_idx": 1,
                "src_idx": 2,
                "dst_idx": 3,
                "src_name": "a0.h0",
                "dst_name": "resid_post",
                "src_module_name": "blocks.0.attn.hook_result",
                "dst_module_name": "blocks.0.hook_resid_post",
                "src_head_idx": 0,
                "dst_head_idx": None,
                "src_state_kind": "dense",
                "src_vocab_size": 0,
                "src_pos_size": 0,
                "write_matrix": torch.zeros(4, 2),
                "read_matrix": torch.zeros(2, 5),
            },
        ],
        "num_nodes": 4,
        "num_edges": 2,
    }
    torch.save(graph_payload, layout.graph_path("interpbench", "3"))
    return layout


def test_cached_raw_edge_to_reference_name_normalizes_cached_names() -> None:
    assert cached_raw_edge_to_reference_name("input", "a0.h0.q") == "input->a0.h0<q>"
    assert cached_raw_edge_to_reference_name("a3.h1", "resid_post") == "a3.h1->logits"
    assert cached_raw_edge_to_reference_name("m2.out", "m3.in") == "m2->m3"


def test_analyze_ground_truth_edge_compatibility_counts_missing_and_internal() -> None:
    gt_edges = [
        ("hook_embed", "blocks.0.hook_q_input[0]"),
        ("blocks.0.hook_q_input[0]", "blocks.0.attn.hook_q[0]"),
        ("blocks.0.attn.hook_result[0]", "blocks.1.hook_mlp_in"),
    ]
    model_edges = {
        "input->a0.h0<q>",
        "a0.h0->m1",
    }

    audit = analyze_ground_truth_edge_compatibility(gt_edges, model_mib_edges=model_edges)

    assert audit["counts"]["raw_total"] == 3
    assert audit["counts"]["internal"] == 1
    assert audit["counts"]["mappable"] == 2
    assert audit["counts"]["found_in_model_graph"] == 2
    assert audit["counts"]["missing_from_model_graph"] == 0


def test_build_interpbench_feature_graph_audit_writes_expected_tables(
    tmp_path: Path,
    monkeypatch,
) -> None:
    layout = _write_case(tmp_path / "feature_bank")
    monkeypatch.setattr(
        "mi.data.interpbench_feature_graph_audit.build_feature_bank_structural_program_split_manifest",
        lambda *args, **kwargs: SimpleNamespace(
            trainval_case_ids=("3",),
            test_case_ids=(),
            excluded_case_ids=(),
        ),
    )

    payload = build_interpbench_feature_graph_audit(
        feature_bank_root=layout.root,
        compare_upstream=False,
        top_ks=(1, 2),
    )
    output_dir = write_interpbench_feature_graph_audit(
        payload,
        output_dir=tmp_path / "audit_output",
    )

    summary = json.loads((output_dir / "audit_summary.json").read_text(encoding="utf-8"))
    assert summary["summary"]["n_selected_cases"] == 1
    assert summary["summary"]["ground_truth_case_ids"] == ["3"]
    assert summary["summary"]["full_rank_stats"]["min"] == 2.0
    assert summary["summary"]["top_k_group_coverage"]["2"]["groups_total"] == 2
    assert summary["summary"]["top_k_case_coverage"]["2"]["covered_case_ids"] == ["3"]
    assert summary["summary"]["structural_split"]["fold_details"] == []
    assert (output_dir / "case_rows.csv").exists()
    assert (output_dir / "group_rows.csv").exists()
    assert (output_dir / "pool_group_rows.csv").exists()


def test_build_interpbench_feature_graph_audit_surfaces_dynamic_mismatch_counts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    layout = _write_case(tmp_path / "feature_bank")
    monkeypatch.setattr(
        "mi.data.interpbench_feature_graph_audit.build_feature_bank_structural_program_split_manifest",
        lambda *args, **kwargs: SimpleNamespace(
            trainval_case_ids=("3",),
            test_case_ids=(),
            excluded_case_ids=(),
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_feature_graph_audit.build_interpbench_case_dynamic_feature_audit",
        lambda **kwargs: {
            "case_id": kwargs["case_id"],
            "dynamic_pool_rows": [
                {
                    "case_id": kwargs["case_id"],
                    "pool": "train_support",
                    "cached_example_count": 2,
                    "reconstructed_example_count": 2,
                    "clean_inputs_match": True,
                    "corrupt_inputs_match": False,
                    "clean_inputs_shape": [2, 4],
                    "corrupt_inputs_shape": [2, 4],
                }
            ],
            "dynamic_pool_group_rows": [
                {
                    "case_id": kwargs["case_id"],
                    "pool": "train_support",
                    "group_index": 0,
                    "expected_source_clean_shape": [2, 4, 1, 3],
                    "expected_source_corrupt_shape": [2, 4, 1, 3],
                    "expected_dest_grad_shape": [2, 4, 1, 5],
                    "expected_source_clean_token_ids_shape": [2, 4],
                    "expected_source_corrupt_token_ids_shape": [2, 4],
                    "source_clean_matches_expected": True,
                    "source_corrupt_matches_expected": False,
                    "dest_grad_matches_expected": True,
                    "source_clean_token_ids_matches_expected": True,
                    "source_corrupt_token_ids_matches_expected": False,
                }
            ],
        },
    )

    payload = build_interpbench_feature_graph_audit(
        feature_bank_root=layout.root,
        compare_upstream=False,
        include_dynamic_prompt_audit=True,
        top_ks=(2,),
    )

    summary = payload["summary"]
    assert summary["dynamic_prompt_pool_equivalence"]["pools_with_exact_prompt_match"] == 0
    assert summary["dynamic_prompt_pool_equivalence"]["pools_with_matching_clean_inputs"] == 1
    assert summary["dynamic_prompt_pool_mismatch_counts"]["pools_with_corrupt_input_mismatch"] == 1
    assert summary["dynamic_prompt_pool_mismatch_counts"]["groups_with_any_shape_mismatch"] == 1
