from __future__ import annotations

import json
from pathlib import Path

from mi.data.benchmark_statistics import (
    BenchmarkCaseStatistics,
    CaseTaskMetadata,
    FeatureBankSourceStatistics,
    GroundTruthCircuitStatistics,
    LayerModuleHeadStatistics,
    LineGraphStatistics,
    ModelStatistics,
    NumericSummary,
    RawCircuitStatistics,
    SplitInventoryStatistics,
    benchmark_statistics_payload,
)
from mi.data.mib import list_mib_task_ids
from scripts import merge_benchmark_statistics as merge_script
from scripts import verify_benchmark_statistics as verifier


def mib_statistics_row(
    case_id: str,
    *,
    target_set: str = "explicit_mib",
) -> BenchmarkCaseStatistics:
    has_ground_truth = case_id == "interpbench_ioi"
    raw_node_count = 10 if has_ground_truth else 20
    raw_edge_count = 1108 if has_ground_truth else 40
    raw_attention_count = raw_node_count // 2
    raw_mlp_count = raw_node_count - raw_attention_count
    raw_degree_mean = raw_edge_count / raw_node_count
    max_edges = raw_node_count * max(raw_node_count - 1, 0)
    raw_density = 0.0 if max_edges == 0 else raw_edge_count / max_edges
    return BenchmarkCaseStatistics(
        benchmark="mib",
        case_id=case_id,
        target_set=target_set,
        case_metadata=_case_metadata(case_id),
        model=_model_statistics(case_id),
        raw_circuit=RawCircuitStatistics(
            node_count=raw_node_count,
            edge_count=raw_edge_count,
            density_directed_no_self=raw_density,
            node_type_counts={
                "attention": raw_attention_count,
                "mlp": raw_mlp_count,
            },
            edge_type_counts={"attention->mlp": raw_edge_count},
            operator_shape_counts={"2x2x2:dense:vocab=0:pos=0": raw_edge_count},
            in_degree=constant_numeric_summary(raw_node_count, value=raw_degree_mean),
            out_degree=constant_numeric_summary(raw_node_count, value=raw_degree_mean),
            source_dim=constant_numeric_summary(raw_edge_count, value=2.0),
            shared_dim=constant_numeric_summary(raw_edge_count, value=2.0),
            dest_dim=constant_numeric_summary(raw_edge_count, value=2.0),
            source_state_kind_counts={"dense": raw_edge_count},
            line_graph=_line_graph_statistics(
                node_count=raw_edge_count,
                edge_count=raw_edge_count,
                pivot_node_count=max(1, raw_node_count // 2),
            ),
            layer_module_head=_layer_module_head_statistics(raw_node_count),
        ),
        ground_truth=(
            GroundTruthCircuitStatistics(
                has_ground_truth=True,
                edge_count=7,
                node_count=10,
                edge_fraction=7 / 1108,
                node_fraction=1.0,
                density_directed_no_self=7 / 90,
                weakly_connected_component_count=1,
                largest_weakly_connected_component_node_count=10,
                largest_weakly_connected_component_edge_count=7,
                mask_contract="serialized_mask",
                mask_shape=(1108,),
                node_type_counts={"attention": 5, "mlp": 5},
                edge_type_counts={"attention->mlp": 7},
                operator_shape_counts={"2x2x2:dense:vocab=0:pos=0": 7},
                source_state_kind_counts={"dense": 7},
                in_degree=constant_numeric_summary(10, value=0.7),
                out_degree=constant_numeric_summary(10, value=0.7),
                line_graph=_line_graph_statistics(
                    node_count=7,
                    edge_count=6,
                    pivot_node_count=3,
                ),
                layer_module_head=_layer_module_head_statistics(10),
                provenance="mib_hf_interpbench_graph_json",
                format="autocircuit_edge_mask_mapped_from_mib_eap_graph",
                reference="hf://mib-bench/interpbench/interpbench_graph.json",
                evaluation="mib_auroc",
            )
            if has_ground_truth
            else GroundTruthCircuitStatistics(
                has_ground_truth=False,
                edge_count=0,
                node_count=0,
                edge_fraction=0.0,
                node_fraction=0.0,
                mask_contract="behavior_only",
                provenance="none_behavior_only",
                format="none",
                reference="",
                evaluation="cmd_cpr",
            )
        ),
        split_inventory=SplitInventoryStatistics(
            available_pools=("val_behavior",),
            missing_standard_pools=(
                "train_support",
                "train_query",
                "train_behavior",
                "val_support",
                "val_query",
                "test_support",
                "test_query",
                "test_behavior",
            ),
            pool_example_counts={"val_behavior": 100},
            split_pool_counts={"validation": 1},
            split_pool_example_rows={"validation": 100},
            role_pool_counts={"behavior": 1},
            role_pool_example_rows={"behavior": 100},
            pool_tensor_counts={"val_behavior": 3},
            tensor_shape_counts={"clean_tokens:100x32:torch.int64": 1},
        ),
        feature_bank=FeatureBankSourceStatistics(
            feature_version="raw_fixture",
            manifest_path=f"mib/{case_id}/manifest.json",
            graph_path=f"mib/{case_id}/graph.pt",
            manifest_sha256="a" * 64,
            graph_sha256="b" * 64,
            shard_count=1,
            shard_pools=("val_behavior",),
        ),
    )


def interpbench_statistics_row(case_id: str) -> BenchmarkCaseStatistics:
    raw_node_count = 6
    raw_edge_count = 10
    return BenchmarkCaseStatistics(
        benchmark="interpbench",
        case_id=case_id,
        target_set="paper_16",
        case_metadata=CaseTaskMetadata(
            case_id=case_id,
            case_name=f"case-{case_id}",
            task_name=f"case-{case_id}",
            model_name=f"case-{case_id}",
            metric_name="auroc",
            field_sources={
                "case_id": "case_id",
                "case_name": "manifest.case_name",
                "task_name": "manifest.case_name",
                "model_name": "case_id",
                "metric_name": "manifest.metric_name",
            },
        ),
        model=ModelStatistics(
            model_id=f"interpbench-case-{case_id}",
            model_family="interpbench",
            n_layers=1,
            n_heads=1,
            d_model=16,
            d_mlp=64,
            field_sources={
                "model_id": "case_id",
                "model_family": "default",
                "parameter_count": "unknown",
                "n_layers": "raw_graph",
                "n_heads": "raw_graph",
                "d_model": "raw_graph",
                "d_mlp": "raw_graph",
                "n_ctx": "unknown",
                "d_vocab": "unknown",
            },
        ),
        raw_circuit=RawCircuitStatistics(
            node_count=raw_node_count,
            edge_count=raw_edge_count,
            density_directed_no_self=raw_edge_count
            / (raw_node_count * (raw_node_count - 1)),
            node_type_counts={"attention": 3, "mlp": 3},
            edge_type_counts={"attention->mlp": raw_edge_count},
            operator_shape_counts={"16x16x16:dense:vocab=0:pos=0": raw_edge_count},
            in_degree=constant_numeric_summary(
                raw_node_count,
                value=raw_edge_count / raw_node_count,
            ),
            out_degree=constant_numeric_summary(
                raw_node_count,
                value=raw_edge_count / raw_node_count,
            ),
            source_dim=constant_numeric_summary(raw_edge_count, value=16.0),
            shared_dim=constant_numeric_summary(raw_edge_count, value=16.0),
            dest_dim=constant_numeric_summary(raw_edge_count, value=16.0),
            source_state_kind_counts={"dense": raw_edge_count},
            line_graph=_line_graph_statistics(
                node_count=raw_edge_count,
                edge_count=9,
                pivot_node_count=3,
            ),
            layer_module_head=_layer_module_head_statistics(raw_node_count),
        ),
        ground_truth=GroundTruthCircuitStatistics(
            has_ground_truth=True,
            edge_count=4,
            node_count=5,
            edge_fraction=4 / raw_edge_count,
            node_fraction=5 / raw_node_count,
            density_directed_no_self=4 / (5 * 4),
            weakly_connected_component_count=1,
            largest_weakly_connected_component_node_count=5,
            largest_weakly_connected_component_edge_count=4,
            mask_contract="serialized_mask",
            mask_shape=(raw_edge_count,),
            node_type_counts={"attention": 2, "mlp": 3},
            edge_type_counts={"attention->mlp": 4},
            operator_shape_counts={"16x16x16:dense:vocab=0:pos=0": 4},
            source_state_kind_counts={"dense": 4},
            in_degree=constant_numeric_summary(5, value=0.8),
            out_degree=constant_numeric_summary(5, value=0.8),
            line_graph=_line_graph_statistics(
                node_count=4,
                edge_count=3,
                pivot_node_count=2,
            ),
            layer_module_head=_layer_module_head_statistics(5),
            provenance="interpbench_edges_pkl",
            format="autocircuit_edge_mask",
            reference="staged InterpBench edges.pkl",
            evaluation="auroc",
        ),
        split_inventory=SplitInventoryStatistics(
            available_pools=("val_support",),
            missing_standard_pools=(
                "train_support",
                "train_query",
                "train_behavior",
                "val_query",
                "val_behavior",
                "test_support",
                "test_query",
                "test_behavior",
            ),
            pool_example_counts={"val_support": 100},
            split_pool_counts={"validation": 1},
            split_pool_example_rows={"validation": 100},
            role_pool_counts={"support": 1},
            role_pool_example_rows={"support": 100},
            pool_tensor_counts={"val_support": 3},
            tensor_shape_counts={"source_clean_group_0:100x10x16:torch.float32": 1},
        ),
        feature_bank=FeatureBankSourceStatistics(
            feature_version="raw_fixture",
            manifest_path=f"interpbench/{case_id}/manifest.json",
            graph_path=f"interpbench/{case_id}/graph.pt",
            manifest_sha256="c" * 64,
            graph_sha256="d" * 64,
            shard_count=1,
            shard_pools=("val_support",),
        ),
    )


def constant_numeric_summary(count: int, *, value: float = 0.0) -> NumericSummary:
    return NumericSummary(
        count=count,
        minimum=value,
        maximum=value,
        mean=value,
        median=value,
    )


def write_mib_statistics_shards(tmp_path: Path, case_ids: list[str]) -> list[Path]:
    shard_paths: list[Path] = []
    for case_id in case_ids:
        shard_path = tmp_path / f"{case_id}.json"
        payload = benchmark_statistics_payload(
            [mib_statistics_row(case_id)],
            source={
                "feature_bank_root_name": "mib_feature_bank_eval_only_v3",
                "benchmark": "mib",
                "mib_target_set": "explicit_mib",
                "mib_task_ids": [case_id],
            },
        )
        shard_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        shard_paths.append(shard_path)
    return shard_paths


def write_mib_full_statistics_artifact(tmp_path: Path, shard_paths: list[Path]) -> Path:
    merged_path = tmp_path / "mib_full.json"
    payload = merge_script.merge_benchmark_statistics_payload(
        shard_paths,
        target_set="mib_full",
    )
    merged_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return merged_path


def write_interpbench_paper_16_statistics_shards(
    tmp_path: Path,
    case_ids: list[str],
) -> list[Path]:
    shard_paths: list[Path] = []
    for case_id in case_ids:
        shard_path = tmp_path / f"interpbench_{case_id}.json"
        payload = benchmark_statistics_payload(
            [interpbench_statistics_row(case_id)],
            source=interpbench_paper_16_source(selected_case_ids=[case_id]),
        )
        shard_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        shard_paths.append(shard_path)
    return shard_paths


def write_interpbench_paper_16_statistics_artifact(
    tmp_path: Path,
    shard_paths: list[Path],
) -> Path:
    merged_path = tmp_path / "interpbench_paper_16.json"
    payload = merge_script.merge_benchmark_statistics_payload(
        shard_paths,
        target_set="paper_16",
    )
    merged_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return merged_path


def mib_full_merged_source() -> dict[str, object]:
    return {
        "feature_bank_root_name": "mib_feature_bank_eval_only_v3",
        "input_artifact_count": 13,
        "input_artifacts": [
            {
                "input_index": index,
                "filename": f"{case_id}.json",
                "sha256": "a" * 64,
            }
            for index, case_id in enumerate(list_mib_task_ids())
        ],
        "target_set_override": "mib_full",
    }


def interpbench_paper_16_source(
    *,
    selected_case_ids: list[str] | None = None,
) -> dict[str, object]:
    case_ids = list(verifier.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS)
    selected = (
        case_ids
        if selected_case_ids is None
        else [str(case_id) for case_id in selected_case_ids]
    )
    return {
        "feature_bank_root_name": "raw_feature_bank_interpbench_non_ioi_support8_query1",
        "benchmark": "interpbench",
        "interpbench_eval_contract": "paper_16",
        "interpbench_case_ids": selected,
        "interpbench_eval_contract_metadata": _interpbench_eval_contract_metadata(
            selected_case_ids=selected,
        ),
    }


def _line_graph_statistics(
    *,
    node_count: int,
    edge_count: int,
    pivot_node_count: int,
) -> LineGraphStatistics:
    return LineGraphStatistics(
        node_count=node_count,
        edge_count=edge_count,
        density_directed_no_self=(
            0.0
            if node_count <= 1
            else edge_count / (node_count * (node_count - 1))
        ),
        isolated_node_count=0,
        pivot_node_count=pivot_node_count,
        pivot_node_type_counts={"attention": pivot_node_count},
        in_degree=constant_numeric_summary(node_count, value=edge_count / node_count),
        out_degree=constant_numeric_summary(node_count, value=edge_count / node_count),
        pivot_multiplicity=constant_numeric_summary(
            pivot_node_count,
            value=edge_count / pivot_node_count,
        ),
    )


def _layer_module_head_statistics(node_count: int) -> LayerModuleHeadStatistics:
    attention_count = node_count // 2
    mlp_count = node_count - attention_count
    return LayerModuleHeadStatistics(
        layer_counts={"layer_0": node_count},
        module_type_counts={
            "attention": attention_count,
            "mlp": mlp_count,
        },
        head_counts={"layer_0:head_0": max(1, attention_count)},
        attention_head_count=1,
    )


def _case_metadata(case_id: str) -> CaseTaskMetadata:
    model_name, task_name = case_id.split("_", maxsplit=1)
    return CaseTaskMetadata(
        case_id=case_id,
        case_name=case_id,
        task_name=task_name,
        model_name=model_name,
        metric_name=(
            "mib_auroc"
            if case_id == "interpbench_ioi"
            else "cmd_cpr"
        ),
        field_sources={
            "case_id": "case_id",
            "case_name": "task_id",
            "task_name": "task_id",
            "model_name": "task_id",
            "metric_name": "mib_contract",
        },
    )


def _model_statistics(case_id: str) -> ModelStatistics:
    if case_id == "interpbench_ioi":
        return ModelStatistics(
            model_id="mib-bench/interpbench",
            model_family="interpbench",
            field_sources={
                "model_id": "mib_model_registry",
                "model_family": "mib_task_id",
            },
        )
    return ModelStatistics(
        model_id=f"model-for-{case_id}",
        model_family=case_id.split("_", maxsplit=1)[0],
        parameter_count=100,
        n_layers=2,
        n_heads=2,
        d_model=16,
        d_mlp=64,
        n_ctx=128,
        d_vocab=1000,
        field_sources={
            "model_id": "manifest",
            "model_family": "mib_task_id",
            "parameter_count": "mib_model_metadata",
            "n_layers": "mib_model_metadata",
            "n_heads": "mib_model_metadata",
            "d_model": "mib_model_metadata",
            "d_mlp": "mib_model_metadata",
            "n_ctx": "mib_model_metadata",
            "d_vocab": "mib_model_metadata",
        },
    )


def _interpbench_eval_contract_metadata(
    *,
    selected_case_ids: list[str] | None = None,
) -> dict[str, object]:
    case_ids = list(verifier.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS)
    selected = (
        case_ids
        if selected_case_ids is None
        else [str(case_id) for case_id in selected_case_ids]
    )
    is_full_benchmark = selected == case_ids
    return {
        "evaluation_stage": "interpbench_paper_aligned_eval",
        "split_aliases": {"test": "paper_aligned_eval"},
        "support_set_scope": "sampled_examples",
        "support_example_count": 100,
        "support_chunking_semantics": "sampled_chunked_materialization",
        "benchmark_scope": "benchmark"
        if is_full_benchmark
        else "partial_non_benchmark",
        "is_full_benchmark_eval": is_full_benchmark,
        "is_partial_non_benchmark": not is_full_benchmark,
        "availability_dependent": False,
        "interpbench_eval_contract_name": "paper_16",
        "interpbench_eval_contract_version": 1,
        "interpbench_eval_contract_scope": "paper_aligned",
        "interpbench_eval_contract_kind": "explicit_case_ids",
        "benchmark_case_ids": case_ids,
        "requested_case_ids": selected,
        "interpbench_eval_contract_case_ids": case_ids,
        "interpbench_structural_holdout_case_ids": case_ids,
    }
