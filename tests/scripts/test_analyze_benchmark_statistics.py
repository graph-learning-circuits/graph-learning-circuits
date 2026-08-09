from __future__ import annotations

from types import SimpleNamespace

import pytest

from mi.data.benchmark_statistics import (
    BenchmarkCaseStatistics,
    FeatureBankSourceStatistics,
    GroundTruthCircuitStatistics,
    ModelStatistics,
    RawCircuitStatistics,
)
from scripts import analyze_benchmark_statistics as script


def _fake_feature_bank_source(source: str) -> FeatureBankSourceStatistics:
    return FeatureBankSourceStatistics(
        feature_version="mib_raw_component",
        manifest_path="mib/gpt2_ioi/manifest.json",
        graph_path="mib/gpt2_ioi/graph.pt",
        manifest_sha256="m" * 64,
        graph_sha256="g" * 64,
        graph_statistics_source=source,
    )


def _fake_statistics_row(
    *,
    graph_statistics_source: str = "",
) -> BenchmarkCaseStatistics:
    return BenchmarkCaseStatistics(
        benchmark="mib",
        case_id="gpt2_ioi",
        target_set="mib_quick",
        model=ModelStatistics(model_id="gpt2-small", parameter_count=124000000),
        raw_circuit=RawCircuitStatistics(
            node_count=4,
            edge_count=7,
            density_directed_no_self=7 / 12,
        ),
        ground_truth=GroundTruthCircuitStatistics(
            has_ground_truth=False,
            edge_count=0,
            edge_fraction=0.0,
        ),
        feature_bank=(
            _fake_feature_bank_source(graph_statistics_source)
            if graph_statistics_source
            else None
        ),
    )


def test_resolve_mib_statistics_task_ids_defaults_to_quick_set():
    task_ids, target_set = script.resolve_mib_statistics_task_ids(
        raw_task_ids="",
        target_set="quick",
    )

    assert target_set == "mib_quick"
    assert task_ids == [
        "interpbench_ioi",
        "gpt2_ioi",
        "qwen2.5_ioi",
        "qwen2.5_mcqa",
    ]


def test_resolve_mib_statistics_task_ids_can_select_broader_registry_explicitly():
    task_ids, target_set = script.resolve_mib_statistics_task_ids(
        raw_task_ids="llama3_arc_challenge,qwen2.5_mcqa",
        target_set="quick",
    )

    assert target_set == "explicit_mib"
    assert task_ids == ["qwen2.5_mcqa", "llama3_arc_challenge"]


def test_resolve_mib_statistics_task_ids_can_select_full_set():
    task_ids, target_set = script.resolve_mib_statistics_task_ids(
        raw_task_ids="",
        target_set="full",
    )

    assert target_set == "mib_full"
    assert task_ids == script.list_mib_task_ids()


def test_render_markdown_keeps_core_case_statistics():
    row = _fake_statistics_row()

    markdown = script.render_markdown([row])

    assert "Cases: 1." in markdown
    assert (
        "| mib | gpt2_ioi | mib_quick | gpt2-small | 124000000 | - | - | 4 | 7 | "
        "0.583333 | none | 0 | - | - | - | - |"
    ) in markdown


def test_render_markdown_reports_graph_statistics_source():
    row = _fake_statistics_row(
        graph_statistics_source="graph_statistics_sidecar",
    )

    markdown = script.render_markdown([row])

    assert (
        "| mib | gpt2_ioi | mib_quick | gpt2-small | 124000000 | - | "
        "graph_statistics_sidecar | 4 | 7 | 0.583333 | none | 0 | - | - | - | - |"
    ) in markdown


def test_render_markdown_keeps_available_ground_truth_counts():
    row = BenchmarkCaseStatistics(
        benchmark="mib",
        case_id="interpbench_ioi",
        target_set="mib_quick",
        model=ModelStatistics(model_id="mib-bench/interpbench"),
        raw_circuit=RawCircuitStatistics(
            node_count=4,
            edge_count=7,
            density_directed_no_self=7 / 12,
        ),
        ground_truth=GroundTruthCircuitStatistics(
            has_ground_truth=True,
            edge_count=2,
            node_count=3,
            edge_fraction=2 / 7,
            provenance="mib_hf_interpbench_graph_json",
        ),
    )

    markdown = script.render_markdown([row])

    assert (
        "| mib | interpbench_ioi | mib_quick | mib-bench/interpbench | - | - | - | "
        "4 | 7 | 0.583333 | mib_hf_interpbench_graph_json | 0 | 3 | 2 | 0 | "
        "0.285714 |"
    ) in markdown


def test_graph_statistics_source_metadata_reports_rows_and_counts():
    sidecar_row = _fake_statistics_row(
        graph_statistics_source="graph_statistics_sidecar",
    )
    legacy_row = BenchmarkCaseStatistics(
        benchmark="interpbench",
        case_id="2",
        target_set="paper_16",
        model=ModelStatistics(model_id="2"),
        raw_circuit=RawCircuitStatistics(
            node_count=2,
            edge_count=1,
            density_directed_no_self=0.5,
        ),
        ground_truth=GroundTruthCircuitStatistics(has_ground_truth=True),
        feature_bank=_fake_feature_bank_source("legacy_graph_pt"),
    )

    metadata = script.graph_statistics_source_metadata([sidecar_row, legacy_row])

    assert metadata["graph_statistics_source_counts"] == {
        "graph_statistics_sidecar": 1,
        "legacy_graph_pt": 1,
    }
    assert metadata["graph_statistics_source_rows"] == [
        {
            "benchmark": "mib",
            "case_id": "gpt2_ioi",
            "graph_statistics_source": "graph_statistics_sidecar",
        },
        {
            "benchmark": "interpbench",
            "case_id": "2",
            "graph_statistics_source": "legacy_graph_pt",
        },
    ]


def test_require_selected_graph_statistics_sidecars_reports_all_missing(
    monkeypatch,
    tmp_path,
):
    def _load_manifest(layout, benchmark, case_id):
        return SimpleNamespace(benchmark=benchmark, case_id=case_id)

    def _load_sidecar(layout, manifest):
        if manifest.case_id == "has_sidecar":
            return object()
        return None

    monkeypatch.setattr(script, "load_feature_bank_manifest", _load_manifest)
    monkeypatch.setattr(script, "load_graph_statistics_sidecar", _load_sidecar)

    with pytest.raises(ValueError) as exc_info:
        script.require_selected_graph_statistics_sidecars(
            script.FeatureBankLayout(tmp_path / "bank"),
            [
                ("mib", "missing_one"),
                ("mib", "has_sidecar"),
                ("interpbench", "missing_two"),
            ],
        )

    message = str(exc_info.value)
    assert "mib/missing_one" in message
    assert "interpbench/missing_two" in message
    assert "mib/has_sidecar" not in message


def test_main_mib_only_does_not_resolve_interpbench(monkeypatch, tmp_path, capsys):
    row = _fake_statistics_row(
        graph_statistics_source="graph_statistics_sidecar",
    )

    def _collect_statistics(**kwargs):
        assert kwargs["require_graph_statistics_sidecars"] is False
        kwargs["progress_callback"]("loading mib/gpt2_ioi")
        kwargs["progress_callback"]("loaded mib/gpt2_ioi")
        return [row]

    monkeypatch.setattr(
        script,
        "parse_args",
        lambda: SimpleNamespace(
            feature_bank_root=str(tmp_path / "feature_bank"),
            benchmark="mib",
            interpbench_eval_contract="paper_16",
            interpbench_case_ids="",
            require_curated_atb=True,
            mib_target_set="quick",
            mib_task_ids="",
            require_graph_statistics_sidecars=False,
            output="",
            markdown_output="",
        ),
    )
    monkeypatch.setattr(
        script,
        "resolve_interpbench_statistics_case_ids",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unexpected InterpBench resolution")
        ),
    )
    monkeypatch.setattr(
        script,
        "resolve_mib_statistics_task_ids",
        lambda *, raw_task_ids, target_set: (["gpt2_ioi"], "mib_quick"),
    )
    monkeypatch.setattr(script, "collect_statistics", _collect_statistics)

    script.main()

    captured = capsys.readouterr()
    output = captured.out
    assert '"benchmark": "mib"' in output
    assert '"feature_bank_root_name": "feature_bank"' in output
    assert '"artifact_coverage": {' in output
    assert '"quick": {' in output
    assert '"full": {' in output
    assert '"graph_statistics_source_counts": {' in output
    assert '"graph_statistics_sidecar": 1' in output
    assert str(tmp_path) not in output
    assert "[benchmark-statistics]" not in output
    assert "[benchmark-statistics] loading mib/gpt2_ioi" in captured.err


def test_main_require_sidecars_fails_before_collecting_or_writing(
    monkeypatch,
    tmp_path,
):
    output_path = tmp_path / "stats.json"
    markdown_path = tmp_path / "stats.md"

    monkeypatch.setattr(
        script,
        "parse_args",
        lambda: SimpleNamespace(
            feature_bank_root=str(tmp_path / "feature_bank"),
            benchmark="mib",
            interpbench_eval_contract="paper_16",
            interpbench_case_ids="",
            require_curated_atb=True,
            mib_target_set="quick",
            mib_task_ids="",
            require_graph_statistics_sidecars=True,
            output=str(output_path),
            markdown_output=str(markdown_path),
        ),
    )
    monkeypatch.setattr(
        script,
        "resolve_mib_statistics_task_ids",
        lambda *, raw_task_ids, target_set: (["gpt2_ioi"], "mib_quick"),
    )
    monkeypatch.setattr(
        script,
        "require_selected_graph_statistics_sidecars",
        lambda layout, selected_cases: (_ for _ in ()).throw(
            ValueError("missing sidecar")
        ),
    )
    monkeypatch.setattr(
        script,
        "collect_statistics",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("statistics collection must not start")
        ),
    )

    with pytest.raises(SystemExit, match="missing sidecar"):
        script.main()

    assert not output_path.exists()
    assert not markdown_path.exists()
