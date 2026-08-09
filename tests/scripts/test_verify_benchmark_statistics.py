from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mi.data.benchmark_statistics import (
    GroundTruthCircuitStatistics,
    benchmark_statistics_payload,
)
from mi.data.mib import list_mib_task_ids
from scripts import verify_benchmark_statistics as script
from tests.scripts.benchmark_statistics_fixtures import (
    constant_numeric_summary,
    interpbench_paper_16_source,
    interpbench_statistics_row,
    mib_full_merged_source,
    mib_statistics_row,
    write_interpbench_paper_16_statistics_artifact,
    write_interpbench_paper_16_statistics_shards,
    write_mib_full_statistics_artifact,
    write_mib_statistics_shards,
)


def test_expected_mib_full_contract_is_pinned() -> None:
    assert script.EXPECTED_MIB_FULL_CASE_IDS == (
        "interpbench_ioi",
        "gpt2_ioi",
        "qwen2.5_ioi",
        "qwen2.5_mcqa",
        "gemma2_ioi",
        "gemma2_mcqa",
        "gemma2_arc_easy",
        "llama3_ioi",
        "llama3_mcqa",
        "llama3_arithmetic_addition",
        "llama3_arithmetic_subtraction",
        "llama3_arc_easy",
        "llama3_arc_challenge",
    )
    assert len(script.EXPECTED_MIB_FULL_CASE_IDS) == 13


def test_expected_interpbench_paper_16_contract_is_pinned() -> None:
    assert script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS == (
        "3",
        "4",
        "8",
        "11",
        "13",
        "18",
        "19",
        "20",
        "21",
        "26",
        "29",
        "33",
        "34",
        "35",
        "36",
        "37",
    )
    assert len(script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS) == 16


def test_verify_mib_full_accepts_canonical_merged_shards(tmp_path: Path) -> None:
    shard_paths = write_mib_statistics_shards(tmp_path, list_mib_task_ids())
    merged_path = write_mib_full_statistics_artifact(tmp_path, shard_paths)

    script.verify_artifact(
        merged_path,
        contract="mib_full",
        shard_root=tmp_path,
    )


def test_verify_mib_full_accepts_direct_analyzer_artifact() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    payload = benchmark_statistics_payload(
        rows,
        source={
            "feature_bank_root_name": "mib_feature_bank_eval_only_v3",
            "benchmark": "mib",
            "mib_target_set": "mib_full",
            "mib_task_ids": list_mib_task_ids(),
        },
    )

    script.verify_mib_full_statistics_payload(payload)


def test_verify_interpbench_paper_16_accepts_direct_analyzer_artifact() -> None:
    rows = [
        interpbench_statistics_row(case_id)
        for case_id in script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS
    ]
    payload = benchmark_statistics_payload(
        rows,
        source=interpbench_paper_16_source(),
    )

    script.verify_interpbench_paper_16_statistics_payload(payload)


def test_verify_interpbench_paper_16_accepts_canonical_merged_shards(
    tmp_path: Path,
) -> None:
    shard_paths = write_interpbench_paper_16_statistics_shards(
        tmp_path,
        list(script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS),
    )
    merged_path = write_interpbench_paper_16_statistics_artifact(tmp_path, shard_paths)

    script.verify_artifact(
        merged_path,
        contract="interpbench_paper_16",
        shard_root=tmp_path,
    )


def test_verify_interpbench_paper_16_rejects_eval_contract_loader_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        interpbench_statistics_row(case_id)
        for case_id in script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS
    ]
    payload = benchmark_statistics_payload(
        rows,
        source=interpbench_paper_16_source(),
    )
    drifted_case_ids = list(script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS)
    drifted_case_ids[-1] = "999"
    monkeypatch.setattr(
        script,
        "load_interpbench_eval_contract_specs",
        lambda: {
            "default_contract": "paper_16",
            "contracts": [
                {
                    "name": "paper_16",
                    "version": 1,
                    "benchmark": "interpbench",
                    "scope": "paper_aligned",
                    "kind": "explicit_case_ids",
                    "case_ids": drifted_case_ids,
                    "split_alias": "paper_aligned_eval",
                }
            ],
        },
    )

    with pytest.raises(ValueError, match="case list has drifted"):
        script.verify_interpbench_paper_16_statistics_payload(payload)


def test_verify_interpbench_paper_16_rejects_missing_case() -> None:
    rows = [
        interpbench_statistics_row(case_id)
        for case_id in script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS[:-1]
    ]
    payload = benchmark_statistics_payload(
        rows,
        source=interpbench_paper_16_source(),
    )

    with pytest.raises(ValueError, match="paper-16 case IDs"):
        script.verify_interpbench_paper_16_statistics_payload(payload)


def test_verify_interpbench_paper_16_rejects_missing_contract_scope() -> None:
    rows = [
        interpbench_statistics_row(case_id)
        for case_id in script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS
    ]
    source = interpbench_paper_16_source()
    del source["interpbench_eval_contract_metadata"][
        "interpbench_eval_contract_scope"
    ]
    payload = benchmark_statistics_payload(rows, source=source)

    with pytest.raises(ValueError, match="interpbench_eval_contract_scope"):
        script.verify_interpbench_paper_16_statistics_payload(payload)


def test_verify_interpbench_paper_16_rejects_missing_inventory_contract_metadata() -> None:
    rows = [
        interpbench_statistics_row(case_id)
        for case_id in script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS
    ]
    payload = benchmark_statistics_payload(
        rows,
        source=interpbench_paper_16_source(),
    )
    del payload["inventory"]["interpbench"]["eval_contract_metadata"]

    with pytest.raises(ValueError, match="eval_contract_metadata"):
        script.verify_interpbench_paper_16_statistics_payload(payload)


def test_verify_interpbench_paper_16_rejects_missing_merged_source_contract_metadata(
    tmp_path: Path,
) -> None:
    shard_paths = write_interpbench_paper_16_statistics_shards(
        tmp_path,
        list(script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS),
    )
    merged_path = write_interpbench_paper_16_statistics_artifact(tmp_path, shard_paths)
    merged_payload = json.loads(merged_path.read_text(encoding="utf-8"))
    del merged_payload["source"]["interpbench_eval_contract_metadata"]
    merged_path.write_text(
        json.dumps(merged_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="interpbench_eval_contract_metadata"):
        script.verify_artifact(
            merged_path,
            contract="interpbench_paper_16",
            shard_root=tmp_path,
        )


def test_verify_interpbench_paper_16_rejects_ground_truth_reference_mismatch() -> None:
    rows = [
        interpbench_statistics_row(case_id)
        for case_id in script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS
    ]
    rows[0] = replace(
        rows[0],
        ground_truth=replace(rows[0].ground_truth, reference="stale reference"),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=interpbench_paper_16_source(),
    )

    with pytest.raises(ValueError, match="ground_truth.reference"):
        script.verify_interpbench_paper_16_statistics_payload(payload)


def test_verify_interpbench_paper_16_rejects_shard_contract_metadata_mismatch(
    tmp_path: Path,
) -> None:
    shard_paths = write_interpbench_paper_16_statistics_shards(
        tmp_path,
        list(script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS),
    )
    merged_path = write_interpbench_paper_16_statistics_artifact(tmp_path, shard_paths)
    shard_payload = json.loads(shard_paths[0].read_text(encoding="utf-8"))
    shard_payload["source"]["interpbench_eval_contract_metadata"][
        "interpbench_eval_contract_kind"
    ] = "structural_test_case_ids"
    shard_paths[0].write_text(
        json.dumps(shard_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    merged_payload = json.loads(merged_path.read_text(encoding="utf-8"))
    for artifact in merged_payload["source"]["input_artifacts"]:
        if artifact["filename"] == shard_paths[0].name:
            artifact["sha256"] = script.sha256_file(shard_paths[0])
            break
    merged_path.write_text(
        json.dumps(merged_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="interpbench_eval_contract_kind"):
        script.verify_artifact(
            merged_path,
            contract="interpbench_paper_16",
            shard_root=tmp_path,
        )


def test_verify_interpbench_paper_16_rejects_missing_model_metadata() -> None:
    rows = [
        interpbench_statistics_row(case_id)
        for case_id in script.EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS
    ]
    rows[0] = replace(
        rows[0],
        model=replace(rows[0].model, n_layers=None),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=interpbench_paper_16_source(),
    )

    with pytest.raises(ValueError, match="n_layers"):
        script.verify_interpbench_paper_16_statistics_payload(payload)


def test_verify_mib_full_rejects_stale_artifact_coverage() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    payload = benchmark_statistics_payload(
        rows,
        source={
            "feature_bank_root_name": "mib_feature_bank_eval_only_v3",
            "benchmark": "mib",
            "mib_target_set": "mib_full",
            "mib_task_ids": list_mib_task_ids(),
        },
    )
    payload["inventory"]["mib"]["artifact_coverage"]["full"][
        "missing_case_ids"
    ] = ["gpt2_ioi"]

    with pytest.raises(ValueError, match="missing_case_ids"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_inconsistent_artifact_coverage_count() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    payload = benchmark_statistics_payload(
        rows,
        source={
            "feature_bank_root_name": "mib_feature_bank_eval_only_v3",
            "benchmark": "mib",
            "mib_target_set": "mib_full",
            "mib_task_ids": list_mib_task_ids(),
        },
    )
    payload["inventory"]["mib"]["artifact_coverage"]["full"]["selected_case_count"] = 0

    with pytest.raises(ValueError, match="selected_case_count"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_inconsistent_quick_coverage_unexpected_ids() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    payload = benchmark_statistics_payload(
        rows,
        source={
            "feature_bank_root_name": "mib_feature_bank_eval_only_v3",
            "benchmark": "mib",
            "mib_target_set": "mib_full",
            "mib_task_ids": list_mib_task_ids(),
        },
    )
    payload["inventory"]["mib"]["artifact_coverage"]["quick"][
        "unexpected_case_ids"
    ] = []
    payload["inventory"]["mib"]["artifact_coverage"]["quick"]["exact_match"] = True

    with pytest.raises(ValueError, match="unexpected_case_ids"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_case_metadata_mismatch() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        case_metadata=replace(rows[1].case_metadata, task_name="mcqa"),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=mib_full_merged_source(),
    )

    with pytest.raises(ValueError, match="case_metadata.task_name"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_missing_task(tmp_path: Path) -> None:
    shard_paths = write_mib_statistics_shards(tmp_path, list_mib_task_ids()[:-1])
    merged_path = write_mib_full_statistics_artifact(tmp_path, shard_paths)

    with pytest.raises(ValueError, match="canonical MIB task IDs"):
        script.verify_artifact(merged_path, contract="mib_full", shard_root=tmp_path)


def test_verify_mib_full_rejects_tampered_merged_row(tmp_path: Path) -> None:
    shard_paths = write_mib_statistics_shards(tmp_path, list_mib_task_ids())
    merged_path = write_mib_full_statistics_artifact(tmp_path, shard_paths)
    payload = json.loads(merged_path.read_text(encoding="utf-8"))
    payload["cases"][1]["model"]["parameter_count"] += 1
    payload["summary"] = script.aggregate_benchmark_statistics(
        [
            script.benchmark_case_statistics_from_dict(case)
            for case in payload["cases"]
        ]
    )
    merged_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match its shard row"):
        script.verify_artifact(
            merged_path,
            contract="mib_full",
            shard_root=tmp_path,
        )


def test_verify_mib_full_rejects_stale_summary(tmp_path: Path) -> None:
    shard_paths = write_mib_statistics_shards(tmp_path, list_mib_task_ids())
    merged_path = write_mib_full_statistics_artifact(tmp_path, shard_paths)
    payload = json.loads(merged_path.read_text(encoding="utf-8"))
    payload["summary"]["raw_edge_count"]["max"] = -1
    merged_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="summary must match"):
        script.verify_artifact(merged_path, contract="mib_full")


def test_verify_mib_full_rejects_behavior_task_with_ground_truth() -> None:
    rows = [
        (
            replace(
                mib_statistics_row(case_id, target_set="mib_full"),
                ground_truth=GroundTruthCircuitStatistics(
                    has_ground_truth=True,
                    edge_count=1,
                    node_count=2,
                    edge_fraction=0.1,
                    node_fraction=0.2,
                    provenance="unexpected",
                    format="unexpected",
                    reference="unexpected",
                    evaluation="unexpected",
                ),
            )
            if case_id == "gpt2_ioi"
            else mib_statistics_row(case_id, target_set="mib_full")
        )
        for case_id in list_mib_task_ids()
    ]
    payload = benchmark_statistics_payload(
        rows,
        source=mib_full_merged_source(),
    )
    payload["summary"]["ground_truth_case_count"] = 1

    with pytest.raises(ValueError, match="behavior-only"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_ground_truth_fraction_mismatch() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[0] = replace(
        rows[0],
        ground_truth=replace(rows[0].ground_truth, edge_fraction=0.5),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=mib_full_merged_source(),
    )

    with pytest.raises(ValueError, match="edge_fraction"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_ground_truth_subgraph_mismatch() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[0] = replace(
        rows[0],
        ground_truth=replace(
            rows[0].ground_truth,
            operator_shape_counts={"2x2x2:dense:vocab=0:pos=0": 6},
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="ground_truth.operator_shape_counts"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_invalid_feature_bank_hash() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    feature_bank = rows[1].feature_bank
    assert feature_bank is not None
    rows[1] = replace(
        rows[1],
        feature_bank=replace(feature_bank, manifest_sha256="not-a-sha"),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=mib_full_merged_source(),
    )

    with pytest.raises(ValueError, match="manifest_sha256"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_split_inventory_inconsistency() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        split_inventory=replace(
            rows[1].split_inventory,
            split_pool_counts={"train": 1},
            split_pool_example_rows={"train": 100},
            role_pool_counts={"support": 1},
            role_pool_example_rows={"support": 100},
        ),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=mib_full_merged_source(),
    )

    with pytest.raises(ValueError, match="split counts do not match"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_pool_count_key_mismatches() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        split_inventory=replace(
            rows[1].split_inventory,
            pool_example_counts={"train_support": 100},
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="pool example counts"):
        script.verify_mib_full_statistics_payload(payload)

    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        split_inventory=replace(
            rows[1].split_inventory,
            pool_tensor_counts={"train_support": 3},
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="pool tensor counts"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_stale_missing_standard_pools() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        split_inventory=replace(
            rows[1].split_inventory,
            missing_standard_pools=("train_support",),
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="missing standard pools"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_shard_count_inconsistency() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    feature_bank = rows[1].feature_bank
    assert feature_bank is not None
    rows[1] = replace(
        rows[1],
        feature_bank=replace(feature_bank, shard_count=2),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=mib_full_merged_source(),
    )

    with pytest.raises(ValueError, match="shard_count does not match"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_duplicate_shard_pools() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    feature_bank = rows[1].feature_bank
    assert feature_bank is not None
    rows[1] = replace(
        rows[1],
        feature_bank=replace(
            feature_bank,
            shard_count=2,
            shard_pools=("val_behavior", "val_behavior"),
        ),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=mib_full_merged_source(),
    )

    with pytest.raises(ValueError, match="duplicate shard_pools"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_noncanonical_operator_shape_key() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        raw_circuit=replace(
            rows[1].raw_circuit,
            operator_shape_counts={"2x2x2:resid": 40},
        ),
    )
    payload = benchmark_statistics_payload(
        rows,
        source=mib_full_merged_source(),
    )

    with pytest.raises(ValueError, match="operator_shape_counts"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_semantically_invalid_operator_shape_key() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        raw_circuit=replace(
            rows[1].raw_circuit,
            operator_shape_counts={"2x2x2:resid:vocab=0:pos=0": 40},
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="source kind"):
        script.verify_mib_full_statistics_payload(payload)

    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        raw_circuit=replace(
            rows[1].raw_circuit,
            operator_shape_counts={"2x2x2:dense:vocab=10:pos=0": 40},
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="dense operator-shape metadata"):
        script.verify_mib_full_statistics_payload(payload)

    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        raw_circuit=replace(
            rows[1].raw_circuit,
            operator_shape_counts={"2x2x2:token_position:vocab=2:pos=0": 40},
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="non-canonical"):
        script.verify_mib_full_statistics_payload(payload)

    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        raw_circuit=replace(
            rows[1].raw_circuit,
            operator_shape_counts={
                "2x2x2:token_position_coefficients:vocab=3:pos=0": 40
            },
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="token-position operator-shape metadata"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_operator_source_kind_count_mismatch() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        raw_circuit=replace(
            rows[1].raw_circuit,
            source_state_kind_counts={"token_position_coefficients": 40},
        ),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match="source_state_kind_counts"):
        script.verify_mib_full_statistics_payload(payload)


@pytest.mark.parametrize(
    ("raw_circuit_changes", "message"),
    [
        ({"node_type_counts": {"attention": 1}}, "node_type_counts total"),
        ({"edge_type_counts": {"attention->mlp": 39}}, "edge_type_counts total"),
        (
            {"operator_shape_counts": {"2x2x2:dense:vocab=0:pos=0": 39}},
            "operator_shape_counts total",
        ),
        ({"source_state_kind_counts": {"dense": 39}}, "source_state_kind_counts total"),
        ({"in_degree": constant_numeric_summary(19)}, "in_degree.count"),
        ({"in_degree": constant_numeric_summary(20)}, "in_degree.mean"),
        ({"source_dim": constant_numeric_summary(39, value=2.0)}, "source_dim.count"),
        ({"density_directed_no_self": 0.1}, "density_directed_no_self"),
        ({"self_loop_count": 41}, "self_loop_count"),
        ({"isolated_node_count": 21}, "isolated_node_count"),
    ],
)
def test_verify_mib_full_rejects_raw_circuit_inventory_mismatch(
    raw_circuit_changes: dict[str, object],
    message: str,
) -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    rows[1] = replace(
        rows[1],
        raw_circuit=replace(rows[1].raw_circuit, **raw_circuit_changes),
    )
    payload = benchmark_statistics_payload(rows, source=mib_full_merged_source())

    with pytest.raises(ValueError, match=message):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_mib_full_rejects_direct_source_task_mismatch() -> None:
    rows = [mib_statistics_row(case_id, target_set="mib_full") for case_id in list_mib_task_ids()]
    payload = benchmark_statistics_payload(
        rows,
        source={
            "feature_bank_root_name": "mib_feature_bank_eval_only_v3",
            "benchmark": "mib",
            "mib_target_set": "mib_full",
            "mib_task_ids": list_mib_task_ids()[:-1],
        },
    )

    with pytest.raises(ValueError, match="source.mib_task_ids"):
        script.verify_mib_full_statistics_payload(payload)


def test_verify_no_local_leaks_rejects_machine_paths() -> None:
    with pytest.raises(ValueError, match="local or secret-looking"):
        script.verify_no_local_leaks('{"checkout_path": "C:\\\\Users\\\\user\\\\repo"}')


@pytest.mark.parametrize(
    "payload_text",
    [
        r'{"path": "\\\\server\\share\\artifact.json"}',
        '{"path": "/tmp/artifact.json"}',
        '{"token": "ghp_abcdefghijklmnopqrstuvwxyz"}',
        '{"token": "hf_abcdefghijklmnopqrstuvwxyz"}',
        '{"env": "HF_TOKEN"}',
    ],
)
def test_verify_no_local_leaks_rejects_common_secret_and_path_shapes(
    payload_text: str,
) -> None:
    with pytest.raises(ValueError, match="local or secret-looking"):
        script.verify_no_local_leaks(payload_text)


def test_verify_mib_full_rejects_shard_hash_mismatch(tmp_path: Path) -> None:
    shard_paths = write_mib_statistics_shards(tmp_path, list_mib_task_ids())
    merged_path = write_mib_full_statistics_artifact(tmp_path, shard_paths)
    first_shard = shard_paths[0]
    first_shard.write_text(
        first_shard.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sha256"):
        script.verify_artifact(
            merged_path,
            contract="mib_full",
            shard_root=tmp_path,
        )


def test_verify_mib_full_rejects_non_single_task_shard(tmp_path: Path) -> None:
    shard_paths = write_mib_statistics_shards(tmp_path, list_mib_task_ids())
    first_payload = json.loads(shard_paths[0].read_text(encoding="utf-8"))
    first_payload["source"]["mib_task_ids"] = ["interpbench_ioi", "gpt2_ioi"]
    shard_paths[0].write_text(
        json.dumps(first_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    merged_path = write_mib_full_statistics_artifact(tmp_path, shard_paths)

    with pytest.raises(ValueError, match="source.mib_task_ids"):
        script.verify_artifact(
            merged_path,
            contract="mib_full",
            shard_root=tmp_path,
        )
