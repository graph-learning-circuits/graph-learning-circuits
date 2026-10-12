"""Tests for the baseline run script."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from mi.evaluation import interpbench_baseline_production as baseline_production
from mi.utils.structural_splits import DEFAULT_STRUCTURAL_SPLIT_NAME
from scripts import run_baselines

RECORD_CASES = ["2", "4", "11"]


def _fake_record(
    tmp_path: Path,
    monkeypatch,
    *,
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
    cases: list[str] | None = None,
) -> Path:
    """Write a split record whose held-out cases are RECORD_CASES and return its path."""
    record_path = tmp_path / split_name / "record.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps({"test_case_ids": RECORD_CASES if cases is None else cases}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        run_baselines,
        "structural_split_paths",
        lambda name=None: (record_path.parent / "spec.json", record_path),
    )
    return record_path


def test_requested_cases_are_checked(tmp_path: Path, monkeypatch) -> None:
    _fake_record(tmp_path, monkeypatch)

    assert run_baselines.held_out_case_ids(DEFAULT_STRUCTURAL_SPLIT_NAME) == tuple(
        RECORD_CASES
    )
    assert run_baselines.resolve_case_ids(DEFAULT_STRUCTURAL_SPLIT_NAME, "") == tuple(
        RECORD_CASES
    )
    assert run_baselines.resolve_case_ids(DEFAULT_STRUCTURAL_SPLIT_NAME, "11,2") == (
        "11",
        "2",
    )
    with pytest.raises(run_baselines.BaselineCampaignError, match="Unknown cases"):
        run_baselines.resolve_case_ids(DEFAULT_STRUCTURAL_SPLIT_NAME, "2,99")


def test_launcher_import_and_settings_do_not_load_training_runtime() -> None:
    repository = Path(__file__).resolve().parents[2]
    code = """
import importlib.abc
import sys
from pathlib import Path

class BlockTrainingImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("torch", "mi.importance.training")
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise AssertionError(f"Unexpected dependency: {fullname}")

repository = Path(sys.argv[1])
sys.path[:0] = [str(repository), str(repository / "src")]
sys.meta_path.insert(0, BlockTrainingImports())
from scripts import run_baselines
for method_id in run_baselines.METHOD_IDS:
    settings = run_baselines.published_cell_settings(method_id, 1234)
    assert settings["data_size"] == 1000
    assert settings["seed"] == 1234
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code, str(repository)],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )


def test_run_ids_follow_the_split() -> None:
    assert (
        run_baselines.setting_run_id("eap", "2", 7, 0)
        == "baseline-split_b-setting-eap-2-s7-r00"
    )
    for unsupported_split in ("main", "b"):
        with pytest.raises(ValueError, match="Unknown split"):
            run_baselines.setting_run_id("eap", "2", 7, 0, unsupported_split)


def test_published_settings_use_the_release_defaults() -> None:
    acdc = run_baselines.published_cell_settings("acdc", 1234)
    eap_ig = run_baselines.published_cell_settings("eap_ig", 5)
    eap = run_baselines.published_cell_settings("eap", 1234)

    assert acdc == {
        "data_size": 1000,
        "seed": 1234,
        "sp_learning_rate": 0.01,
        "threshold": 0.025,
        "sp_regularization": 1.0,
        "integrated_grad_steps": None,
        "sp_epochs": 3000,
    }
    assert eap_ig["integrated_grad_steps"] == 10 and eap_ig["threshold"] is None
    assert eap_ig["seed"] == 5
    assert eap["integrated_grad_steps"] is None
    assert eap == baseline_production.official_baseline_settings("eap", seed=1234)
    with pytest.raises(
        run_baselines.BaselineCampaignError, match="Unknown baseline method"
    ):
        run_baselines.published_cell_settings("nope", 1)


def test_run_cell_publishes_signed_scores_for_the_shared_evaluator(
    tmp_path: Path, monkeypatch
) -> None:
    seen: dict[str, object] = {}

    def fake_cell(*, case_id, method_id, settings, output_dir):
        seen.update(
            case_id=case_id,
            method_id=method_id,
            settings=settings,
            output_dir=output_dir,
        )
        output_dir = Path(output_dir)
        assert not output_dir.exists()
        output_dir.mkdir(parents=True)
        score_record = {
            "case_id": case_id,
            "method_id": method_id,
            "seed": settings["seed"],
            "score_semantics": "signed_attribution",
            "scores": [-0.25, 0.75],
            "ordered_edge_identities": [{"edge_idx": 0}, {"edge_idx": 1}],
        }
        (output_dir / "scores.json").write_text(
            json.dumps(score_record), encoding="utf-8"
        )
        (output_dir / "runner.log").write_text("noise", encoding="utf-8")
        return {
            "method_output_kind": run_baselines.SCORE_OUTPUT_KIND,
            "runtime_seconds": 2.5,
        }

    monkeypatch.setattr(baseline_production, "run_official_baseline_cell", fake_cell)
    fake_analysis = types.ModuleType("mi.data.interpbench_program_analysis")
    fake_analysis.load_structural_program_split_record = lambda: SimpleNamespace(
        test_case_ids=tuple(RECORD_CASES)
    )
    monkeypatch.setitem(
        sys.modules, "mi.data.interpbench_program_analysis", fake_analysis
    )
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "input"))
    monkeypatch.setenv("MI_OUTPUT_ROOT", str(tmp_path / "output"))
    monkeypatch.setenv("MI_RESULT_ROOT", str(tmp_path / "result"))

    result = run_baselines.run_cell(
        split_name=DEFAULT_STRUCTURAL_SPLIT_NAME,
        method_id="eap",
        case_id="4",
        seed=1234,
    )

    assert seen["case_id"] == "4" and seen["method_id"] == "eap"
    assert seen["settings"]["seed"] == 1234 and seen["settings"]["threshold"] is None
    destination = tmp_path / "result" / "eap" / "4" / "s1234"
    published = json.loads((destination / "result.json").read_text(encoding="utf-8"))
    assert published == result
    assert published["split_name"] == DEFAULT_STRUCTURAL_SPLIT_NAME
    assert "case_metrics" not in published
    assert "official_evaluation" not in published
    payload = json.loads((destination / published["score_relative_path"]).read_text())
    assert payload["case_id"] == "4"
    assert payload["method_id"] == "eap"
    assert payload["seed"] == 1234
    assert payload["score_semantics"] == "signed_attribution"
    assert payload["scores"] == [-0.25, 0.75]
    assert not (destination / "artifacts" / "runner.log").exists()
    with pytest.raises(run_baselines.BaselineCampaignError, match="not held out"):
        run_baselines.run_cell(
            split_name=DEFAULT_STRUCTURAL_SPLIT_NAME,
            method_id="eap",
            case_id="99",
            seed=1234,
        )


def test_run_cell_builds_a_fresh_official_circuit_for_every_sweep_value(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[dict[str, object]] = []

    def fake_cell(*, case_id, method_id, settings, output_dir):
        output_dir = Path(output_dir)
        assert not output_dir.exists()
        output_dir.mkdir(parents=True)
        (output_dir / "official-evaluation.json").write_text("{}", encoding="utf-8")
        calls.append(
            {
                "case_id": case_id,
                "method_id": method_id,
                "settings": dict(settings),
                "output_dir": output_dir,
            }
        )
        return {
            "method_output_kind": run_baselines.CIRCUIT_OUTPUT_KIND,
            "official_evaluation": {"case_id": case_id},
            "runtime_seconds": 0.5,
            "sampling": {"runner_config_seed": 1234},
        }

    monkeypatch.setattr(baseline_production, "run_official_baseline_cell", fake_cell)
    fake_analysis = types.ModuleType("mi.data.interpbench_program_analysis")
    fake_analysis.load_structural_program_split_record = lambda: SimpleNamespace(
        test_case_ids=tuple(RECORD_CASES)
    )
    monkeypatch.setitem(
        sys.modules, "mi.data.interpbench_program_analysis", fake_analysis
    )
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "input"))
    monkeypatch.setenv("MI_OUTPUT_ROOT", str(tmp_path / "output"))
    monkeypatch.setenv("MI_RESULT_ROOT", str(tmp_path / "result"))

    result = run_baselines.run_cell(
        split_name=DEFAULT_STRUCTURAL_SPLIT_NAME,
        method_id="acdc",
        case_id="2",
        seed=1234,
    )

    assert len(calls) == len(run_baselines.PUBLISHED_SWEEP_VALUES)
    assert [call["settings"]["threshold"] for call in calls] == list(
        run_baselines.PUBLISHED_SWEEP_VALUES
    )
    assert len({call["output_dir"] for call in calls}) == len(calls)
    assert result["method_output_kind"] == run_baselines.SWEPT_OUTPUT_KIND
    assert result["runtime_seconds"] == 0.5 * len(calls)
    assert result["settings"]["sweep_parameter"] == "threshold"
    assert result["settings"]["threshold"] is None
    assert "case_metrics" not in result
    assert "curve" not in result["official_evaluation"]
    assert len(result["official_evaluation"]["runs"]) == len(calls)
    artifacts = tmp_path / "result" / "acdc" / "2" / "s1234" / "artifacts"
    assert len(list(artifacts.rglob("official-evaluation.json"))) == len(calls)


def test_run_cell_keeps_acdc_replicate_identity_separate_from_runner_seed(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[dict[str, object]] = []

    def fake_cell(*, case_id, method_id, settings, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True)
        (output_dir / "official-evaluation.json").write_text("{}", encoding="utf-8")
        calls.append(dict(settings))
        return {
            "method_output_kind": run_baselines.CIRCUIT_OUTPUT_KIND,
            "official_evaluation": {"case_id": case_id},
            "runtime_seconds": 0.5,
            "sampling": {
                "runner_config_seed": 1234,
                "explicit_data_seeds": {"clean": 44, "corrupted": 45},
            },
        }

    monkeypatch.setattr(baseline_production, "run_official_baseline_cell", fake_cell)
    fake_analysis = types.ModuleType("mi.data.interpbench_program_analysis")
    fake_analysis.load_structural_program_split_record = lambda: SimpleNamespace(
        test_case_ids=tuple(RECORD_CASES)
    )
    monkeypatch.setitem(
        sys.modules, "mi.data.interpbench_program_analysis", fake_analysis
    )
    monkeypatch.setenv("MI_OUTPUT_ROOT", str(tmp_path / "output"))
    monkeypatch.setenv("MI_RESULT_ROOT", str(tmp_path / "result"))

    result = run_baselines.run_cell(
        split_name=DEFAULT_STRUCTURAL_SPLIT_NAME,
        method_id="acdc",
        case_id="2",
        seed=1,
        runner_seed=1234,
        clean_data_seed=44,
        corrupted_data_seed=45,
    )

    assert len(calls) == len(run_baselines.PUBLISHED_SWEEP_VALUES)
    assert {call["seed"] for call in calls} == {1234}
    assert {call["data_replicate"] for call in calls} == {1}
    assert {call["clean_data_seed"] for call in calls} == {44}
    assert {call["corrupted_data_seed"] for call in calls} == {45}
    assert result["seed"] == 1
    assert result["settings"]["seed"] == 1234
    assert result["settings"]["data_replicate"] == 1
    assert result["settings"]["clean_data_seed"] == 44
    assert result["settings"]["corrupted_data_seed"] == 45
    assert "case_metrics" not in result
    assert result["sampling"]["explicit_data_seeds"] == {"clean": 44, "corrupted": 45}


def test_merge_setting_results_requires_and_binds_every_setting(
    tmp_path: Path, monkeypatch
) -> None:
    fake_analysis = types.ModuleType("mi.data.interpbench_program_analysis")
    fake_analysis.load_structural_program_split_record = lambda: SimpleNamespace(
        test_case_ids=tuple(RECORD_CASES)
    )
    monkeypatch.setitem(
        sys.modules, "mi.data.interpbench_program_analysis", fake_analysis
    )
    monkeypatch.setenv("MI_RESULT_ROOT", str(tmp_path / "result"))
    staged = tmp_path / "input"
    method_id = "subnetwork_probing_nodewise"
    source_run_ids: list[str] = []
    for index, setting in enumerate(run_baselines.PUBLISHED_SWEEP_VALUES):
        run_id = run_baselines.setting_run_id(
            method_id, "2", 0, index, DEFAULT_STRUCTURAL_SPLIT_NAME
        )
        source_run_ids.append(run_id)
        root = staged / run_id
        root.mkdir(parents=True)
        payload = {
            "schema_version": run_baselines.SETTING_RESULT_SCHEMA_VERSION,
            "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
            "method_id": method_id,
            "case_id": "2",
            "seed": 0,
            "source_run_id": run_id,
            "setting_index": index,
            "setting": setting,
            "settings": {"seed": 0, "sp_regularization": setting},
            "runtime_seconds": 0.5,
            "sampling": {"runner_config_seed": 0},
            "official_evaluation": {"case_id": "2"},
        }
        (root / run_baselines.SETTING_RESULT_FILENAME).write_text(
            json.dumps(payload), encoding="utf-8"
        )
        artifacts = root / "artifacts"
        artifacts.mkdir()
        (artifacts / "official-evaluation.json").write_text("{}", encoding="utf-8")

    merged = run_baselines.merge_setting_results(
        split_name=DEFAULT_STRUCTURAL_SPLIT_NAME,
        method_id=method_id,
        case_id="2",
        seed=0,
        results_root=staged,
    )

    assert merged["source_setting_run_ids"] == source_run_ids
    assert "case_metrics" not in merged
    assert "curve" not in merged["official_evaluation"]
    assert [
        run["source_run_id"] for run in merged["official_evaluation"]["runs"]
    ] == source_run_ids
    assert len(
        list(
            (tmp_path / "result" / method_id / "2" / "s0" / "artifacts").rglob(
                "official-evaluation.json"
            )
        )
    ) == len(run_baselines.PUBLISHED_SWEEP_VALUES)

    (staged / source_run_ids[-1] / run_baselines.SETTING_RESULT_FILENAME).unlink()
    with pytest.raises(run_baselines.BaselineCampaignError, match=r"missing \[15\]"):
        run_baselines.merge_setting_results(
            split_name=DEFAULT_STRUCTURAL_SPLIT_NAME,
            method_id=method_id,
            case_id="2",
            seed=0,
            results_root=staged,
        )


def test_parser_exposes_production_commands() -> None:
    parser = run_baselines.build_parser()
    args = parser.parse_args(["run", "--method", "acdc", "--case-id", "2"])
    assert (
        args.handler is run_baselines._run and args.seed == run_baselines.PUBLISHED_SEED
    )
    setting = parser.parse_args(
        [
            "run-setting",
            "--method",
            "subnetwork_probing_nodewise",
            "--case-id",
            "2",
            "--setting-index",
            "0",
        ]
    )
    assert setting.handler is run_baselines._run_setting
    merge = parser.parse_args(
        [
            "merge-settings",
            "--method",
            "subnetwork_probing_edgewise",
            "--case-id",
            "2",
        ]
    )
    assert merge.handler is run_baselines._merge_settings
    with pytest.raises(SystemExit):
        parser.parse_args(["aggregate", "--split", DEFAULT_STRUCTURAL_SPLIT_NAME])
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--method", "nope", "--case-id", "2"])
