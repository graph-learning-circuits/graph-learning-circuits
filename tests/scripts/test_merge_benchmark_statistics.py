from __future__ import annotations

import json
from pathlib import Path

import pytest

from mi.data.benchmark_statistics import (
    BenchmarkCaseStatistics,
    FeatureBankSourceStatistics,
    GroundTruthCircuitStatistics,
    ModelStatistics,
    RawCircuitStatistics,
    benchmark_statistics_payload,
)
from mi.file_io import sha256_file
from scripts import merge_benchmark_statistics as script


def _row(
    *,
    benchmark: str,
    case_id: str,
    target_set: str,
    model_id: str,
    parameter_count: int | None,
    node_count: int,
    edge_count: int,
    has_ground_truth: bool,
    feature_bank: bool = True,
) -> BenchmarkCaseStatistics:
    return BenchmarkCaseStatistics(
        benchmark=benchmark,
        case_id=case_id,
        target_set=target_set,
        model=ModelStatistics(
            model_id=model_id,
            model_family=benchmark,
            parameter_count=parameter_count,
        ),
        raw_circuit=RawCircuitStatistics(
            node_count=node_count,
            edge_count=edge_count,
            density_directed_no_self=(
                0.0 if node_count <= 1 else edge_count / (node_count * (node_count - 1))
            ),
            node_type_counts={"attention": node_count},
            edge_type_counts={"attention->mlp": edge_count},
            operator_shape_counts={"2x2x2:dense:vocab=0:pos=0": edge_count},
            source_state_kind_counts={"dense": edge_count},
        ),
        ground_truth=GroundTruthCircuitStatistics(
            has_ground_truth=has_ground_truth,
            edge_count=1 if has_ground_truth else 0,
            node_count=2 if has_ground_truth else 0,
            edge_fraction=(1 / edge_count) if has_ground_truth and edge_count else 0.0,
            node_fraction=(2 / node_count) if has_ground_truth and node_count else 0.0,
            provenance="interpbench_edges_pkl" if has_ground_truth else "",
            format="autocircuit_edge_mask" if has_ground_truth else "",
            reference="staged InterpBench edges.pkl" if has_ground_truth else "",
            evaluation="auroc" if has_ground_truth else "",
        ),
        feature_bank=(
            FeatureBankSourceStatistics(
                feature_version="raw_fixture",
                manifest_path=f"{benchmark}/{case_id}/manifest.json",
                graph_path=f"{benchmark}/{case_id}/graph.pt",
                manifest_sha256="a" * 64,
                graph_sha256="b" * 64,
                shard_count=1,
                shard_pools=("val_support",),
            )
            if feature_bank
            else None
        ),
    )


def _write_payload(
    path: Path,
    rows: list[BenchmarkCaseStatistics],
    *,
    corrupt_summary: bool = False,
) -> None:
    payload = benchmark_statistics_payload(
        rows,
        source={"feature_bank_root_name": "bank"},
    )
    if corrupt_summary:
        payload["summary"]["case_count"] = 999
        payload["summary"]["raw_node_count"]["mean"] = -1
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def test_merge_recomputes_summary_and_orders_cases(tmp_path: Path) -> None:
    mib_row = _row(
        benchmark="mib",
        case_id="gpt2_ioi",
        target_set="mib_quick",
        model_id="gpt2-small",
        parameter_count=30,
        node_count=4,
        edge_count=4,
        has_ground_truth=False,
    )
    interpbench_row = _row(
        benchmark="interpbench",
        case_id="2",
        target_set="paper_16",
        model_id="case-2",
        parameter_count=10,
        node_count=2,
        edge_count=1,
        has_ground_truth=True,
    )
    shard_a = tmp_path / "mib.json"
    shard_b = tmp_path / "interpbench.json"
    _write_payload(shard_a, [mib_row], corrupt_summary=True)
    _write_payload(shard_b, [interpbench_row], corrupt_summary=True)

    rows = script.merge_benchmark_statistics_rows([shard_a, shard_b])
    payload = script.merge_benchmark_statistics_payload(
        [shard_a, shard_b],
        source_key="run_label",
        source_value="demo",
    )

    assert [(row.benchmark, row.case_id) for row in rows] == [
        ("interpbench", "2"),
        ("mib", "gpt2_ioi"),
    ]
    assert payload["summary"]["case_count"] == 2
    assert payload["summary"]["raw_node_count"]["mean"] == pytest.approx(3.0)
    assert payload["summary"]["ground_truth_case_count"] == 1
    assert payload["summary"]["feature_bank_shard_pool_counts"] == {"val_support": 2}
    assert payload["source"]["feature_bank_root_name"] == "bank"
    assert payload["source"]["run_label"] == "demo"
    assert payload["source"]["input_artifacts"] == [
        {
            "input_index": 0,
            "filename": "mib.json",
            "sha256": sha256_file(shard_a),
        },
        {
            "input_index": 1,
            "filename": "interpbench.json",
            "sha256": sha256_file(shard_b),
        },
    ]
    assert str(tmp_path) not in json.dumps(payload)


def test_merge_rejects_duplicate_cases(tmp_path: Path) -> None:
    row = _row(
        benchmark="mib",
        case_id="gpt2_ioi",
        target_set="mib_quick",
        model_id="gpt2-small",
        parameter_count=30,
        node_count=4,
        edge_count=4,
        has_ground_truth=False,
    )
    shard_a = tmp_path / "a.json"
    shard_b = tmp_path / "b.json"
    _write_payload(shard_a, [row])
    _write_payload(shard_b, [row])

    with pytest.raises(ValueError, match="Duplicate benchmark statistics case"):
        script.merge_benchmark_statistics_rows([shard_a, shard_b])


def test_merge_rejects_schema_mismatch(tmp_path: Path) -> None:
    row = _row(
        benchmark="interpbench",
        case_id="2",
        target_set="paper_16",
        model_id="case-2",
        parameter_count=10,
        node_count=2,
        edge_count=1,
        has_ground_truth=True,
    )
    shard = tmp_path / "bad_schema.json"
    payload = benchmark_statistics_payload([row])
    payload["schema_version"] = 1
    shard.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version 4"):
        script.merge_benchmark_statistics_rows([shard])


def test_merge_rejects_case_row_schema_mismatch(tmp_path: Path) -> None:
    row = _row(
        benchmark="interpbench",
        case_id="2",
        target_set="paper_16",
        model_id="case-2",
        parameter_count=10,
        node_count=2,
        edge_count=1,
        has_ground_truth=True,
    )
    shard = tmp_path / "bad_case_schema.json"
    payload = benchmark_statistics_payload([row])
    payload["cases"][0]["schema_version"] = 1
    shard.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version 4"):
        script.merge_benchmark_statistics_rows([shard])


def test_merge_keeps_rows_without_feature_bank(tmp_path: Path) -> None:
    row = _row(
        benchmark="interpbench",
        case_id="2",
        target_set="paper_16",
        model_id="case-2",
        parameter_count=None,
        node_count=2,
        edge_count=1,
        has_ground_truth=True,
        feature_bank=False,
    )
    shard = tmp_path / "no_feature_bank.json"
    _write_payload(shard, [row])

    payload = script.merge_benchmark_statistics_payload([shard])

    assert payload["cases"][0]["feature_bank"] is None
    assert payload["summary"]["feature_bank_shard_pool_counts"] == {}


def test_merge_can_override_case_target_set_for_sharded_runs(tmp_path: Path) -> None:
    first_row = _row(
        benchmark="mib",
        case_id="gpt2_ioi",
        target_set="explicit_mib",
        model_id="gpt2-small",
        parameter_count=30,
        node_count=4,
        edge_count=4,
        has_ground_truth=False,
    )
    second_row = _row(
        benchmark="mib",
        case_id="qwen2.5_ioi",
        target_set="explicit_mib",
        model_id="Qwen/Qwen2.5-0.5B",
        parameter_count=500,
        node_count=5,
        edge_count=6,
        has_ground_truth=False,
    )
    first_shard = tmp_path / "first.json"
    second_shard = tmp_path / "second.json"
    _write_payload(first_shard, [first_row])
    _write_payload(second_shard, [second_row])

    payload = script.merge_benchmark_statistics_payload(
        [first_shard, second_shard],
        target_set="mib_full",
    )

    assert [case["target_set"] for case in payload["cases"]] == [
        "mib_full",
        "mib_full",
    ]
    assert payload["summary"]["target_sets"] == {"mib_full": 2}


def test_target_set_override_rejects_mixed_source_target_sets(tmp_path: Path) -> None:
    first_row = _row(
        benchmark="mib",
        case_id="gpt2_ioi",
        target_set="explicit_mib",
        model_id="gpt2-small",
        parameter_count=30,
        node_count=4,
        edge_count=4,
        has_ground_truth=False,
    )
    second_row = _row(
        benchmark="mib",
        case_id="qwen2.5_ioi",
        target_set="mib_quick",
        model_id="Qwen/Qwen2.5-0.5B",
        parameter_count=500,
        node_count=5,
        edge_count=6,
        has_ground_truth=False,
    )
    first_shard = tmp_path / "first.json"
    second_shard = tmp_path / "second.json"
    _write_payload(first_shard, [first_row])
    _write_payload(second_shard, [second_row])

    with pytest.raises(ValueError, match="one original target_set"):
        script.merge_benchmark_statistics_rows(
            [first_shard, second_shard],
            target_set="mib_full",
        )


def test_source_metadata_requires_key_and_value_together(tmp_path: Path) -> None:
    shard = tmp_path / "shard.json"
    shard.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be provided together"):
        script.build_source_metadata([shard], source_key="target_set")
    with pytest.raises(ValueError, match="must be provided together"):
        script.build_source_metadata([shard], source_value="paper_16")


def test_source_metadata_rejects_reserved_key(tmp_path: Path) -> None:
    shard = tmp_path / "shard.json"
    shard.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="reserved"):
        script.build_source_metadata(
            [shard],
            source_key="input_artifact_count",
            source_value="1",
        )


def test_source_metadata_reuses_matching_feature_bank_root_key(tmp_path: Path) -> None:
    row = _row(
        benchmark="mib",
        case_id="gpt2_ioi",
        target_set="mib_quick",
        model_id="gpt2-small",
        parameter_count=30,
        node_count=4,
        edge_count=4,
        has_ground_truth=False,
    )
    shard = tmp_path / "shard.json"
    _write_payload(shard, [row])

    source = script.build_source_metadata(
        [shard],
        source_key="feature_bank_root_name",
        source_value="bank",
    )

    assert source["feature_bank_root_name"] == "bank"


def test_cli_writes_json_and_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _row(
        benchmark="mib",
        case_id="gpt2_ioi",
        target_set="mib_quick",
        model_id="gpt2-small",
        parameter_count=30,
        node_count=4,
        edge_count=4,
        has_ground_truth=False,
    )
    shard = tmp_path / "shard.json"
    output = tmp_path / "merged.json"
    markdown = tmp_path / "merged.md"
    _write_payload(shard, [row])
    monkeypatch.setattr(
        "sys.argv",
        [
            "merge_benchmark_statistics.py",
            str(shard),
            "--output",
            str(output),
            "--markdown-output",
            str(markdown),
            "--target-set",
            "mib_full",
            "--source-key",
            "target_set",
            "--source-value",
            "quick-demo",
        ],
    )

    script.main()

    payload = json.loads(output.read_text(encoding="utf-8"))
    rendered_markdown = markdown.read_text(encoding="utf-8")
    assert payload["source"]["target_set"] == "quick-demo"
    assert payload["source"]["target_set_override"] == "mib_full"
    assert payload["cases"][0]["target_set"] == "mib_full"
    assert payload["summary"]["case_count"] == 1
    assert "Cases: 1." in rendered_markdown
    assert (
        "| mib | gpt2_ioi | mib_full | gpt2-small | 30 | - | - | 4 | 4 | "
        "0.333333 | none | 0 | - | - | - | - |"
    ) in rendered_markdown
