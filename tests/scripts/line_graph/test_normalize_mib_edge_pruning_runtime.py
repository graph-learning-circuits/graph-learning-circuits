from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle

import pytest

from scripts.line_graph import normalize_mib_edge_pruning_runtime as script


def _write_native_repo(root: Path) -> Path:
    repo = root / "mib-circuit-track"
    repo.mkdir()
    for filename in script.NATIVE_REPO_REQUIRED_FILES:
        path = repo / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# native script placeholder\n", encoding="utf-8")
    return repo


def _write_native_result(
    root: Path,
    *,
    method_dir: str,
    filename: str,
    payload: dict[str, object],
) -> Path:
    path = root / method_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)
    return path


def _result_identity(path: Path) -> dict[str, object]:
    return {
        "filename": path.name,
        "sha256": script.sha256_file(path),
        "num_bytes": int(path.stat().st_size),
    }


def _result_artifacts(relative_path: Path, absolute_path: Path) -> dict[str, object]:
    return {
        "result_files": {
            "relative": _result_identity(relative_path),
            "absolute": _result_identity(absolute_path),
        },
    }


def _placeholder_artifacts() -> dict[str, object]:
    return {
        "result_files": {
            "relative": {
                "filename": "ioi_gpt2_validation_abs-False.pkl",
                "sha256": "0" * 64,
                "num_bytes": 1,
            },
            "absolute": {
                "filename": "ioi_gpt2_validation_abs-True.pkl",
                "sha256": "1" * 64,
                "num_bytes": 1,
            },
        },
    }


def _config(tmp_path: Path, *, trust_native_pickle: bool = True):
    native_results_root = tmp_path / "native_results"
    native_results_root.mkdir()
    return script.MIBEdgePruningNormalizationConfig(
        native_results_root=native_results_root,
        native_method_dir="edge_pruning_patching_edge",
        native_repo=_write_native_repo(tmp_path),
        task_ids=("gpt2_ioi",),
        splits=script.parse_splits("val"),
        trust_native_pickle=trust_native_pickle,
    )


def _protocol() -> dict[str, object]:
    return {
        "comparison_target_prediction_support_scope": (
            "first_min_100_filtered_train_examples"
        ),
        "comparison_target_prediction_support_size": 100,
        "comparison_target_metrics_query_scope": (
            "full_filtered_validation_query_behavior"
        ),
        "native_prediction_example_scope": (
            "first_min_100_filtered_train_examples_only"
        ),
        "native_prediction_num_examples": 100,
        "native_discovery_internal_evaluation_split": "train",
        "native_discovery_internal_cmd_cpr_split": "train",
        "native_discovery_internal_num_examples": 100,
        "native_discovery_adapter": script.DISCOVERY_ADAPTER_ID,
        "native_dependency_commit": script.EXPECTED_NATIVE_MIB_COMMIT,
        "native_run_ep_sha256": script.EXPECTED_RUN_EP_SHA256,
        "native_metrics_split_names": ["val"],
        "native_metrics_num_examples": "full",
        "native_prediction_support_split_exact": True,
        "native_metrics_filter_excludes_support_exact": True,
        "native_evaluation_device_cli_exact": False,
        "native_metrics_absolute_modes": [False, True],
        "native_supported_models": ["gpt2", "qwen2.5"],
        "native_api_limitation": "visible limitation",
    }


def _timing_record(
    *,
    task_id: str = "gpt2_ioi",
    split: str = "validation",
    method_dir: str = "edge_pruning_patching_edge",
    status: str = "success",
    artifacts: dict[str, object] | None = None,
    **timings: float,
) -> dict[str, object]:
    return {
        "method_id": script.METHOD_ID,
        "benchmark": "mib",
        "native_method_dir": method_dir,
        "native_metric_absolute_modes": [False, True],
        "native_dependency_commit": script.EXPECTED_NATIVE_MIB_COMMIT,
        "native_discovery_adapter": script.DISCOVERY_ADAPTER_ID,
        "native_run_ep_sha256": script.EXPECTED_RUN_EP_SHA256,
        "timing_scope": script.TIMING_RECORD_SCOPE,
        "status": status,
        "task_id": task_id,
        "split": split,
        "artifacts": artifacts or _placeholder_artifacts(),
        **timings,
    }


def _timing_manifest(
    records: list[dict[str, object]],
    *,
    method_dir: str = "edge_pruning_patching_edge",
    protocol: dict[str, object] | None = None,
) -> dict[str, object]:
    payload = {
        "schema_version": script.TIMING_MANIFEST_SCHEMA_VERSION,
        "method_id": script.METHOD_ID,
        "benchmark": "mib",
        "native_method_dir": method_dir,
        "native_metric_absolute_modes": [False, True],
        "native_dependency": {
            "repository": script.NATIVE_MIB_REPOSITORY,
            "git_commit": script.EXPECTED_NATIVE_MIB_COMMIT,
            "run_ep_sha256": script.EXPECTED_RUN_EP_SHA256,
        },
        "native_discovery_adapter": script.DISCOVERY_ADAPTER_ID,
        "timing_scope": script.TIMING_MANIFEST_SCOPE,
        "records": records,
        "protocol": _protocol(),
    }
    if protocol is not None:
        payload["protocol"] = protocol
    return payload


def test_build_payload_normalizes_metrics_runtime_and_artifact_identity(tmp_path):
    config = _config(tmp_path)
    relative_result_path = _write_native_result(
        config.native_results_root,
        method_dir=config.native_method_dir,
        filename="ioi_gpt2_validation_abs-False.pkl",
        payload={
            "area_under": 0.25,
            "area_from_1": 0.45,
            "average": 0.35,
            "weighted_edge_counts": [1, 2],
            "faithfulnesses": [0.1, 0.2],
        },
    )
    absolute_result_path = _write_native_result(
        config.native_results_root,
        method_dir=config.native_method_dir,
        filename="ioi_gpt2_validation_abs-True.pkl",
        payload={
            "area_under": 0.20,
            "area_from_1": 0.55,
            "average": 0.40,
            "weighted_edge_counts": [1, 2],
            "faithfulnesses": [0.1, 0.2],
        },
    )
    manifest = _timing_manifest(
        [
            _timing_record(
                conversion_s=1.0,
                attribution_s=10.0,
                evaluation_s=2.0,
                artifacts=_result_artifacts(
                    relative_result_path,
                    absolute_result_path,
                ),
            )
        ],
    )

    payload = script.build_payload(
        config,
        runtime_manifest=manifest,
        source_checkout={"source_tree_digest": {"sha256": "source"}},
        environment={"schema_version": 1, "cuda_available": False},
    )

    assert payload["schema_version"] == 2
    assert payload["method_id"] == script.METHOD_ID
    assert payload["benchmark_scope"] == "partial_non_benchmark"
    assert payload["is_full_benchmark_eval"] is False
    assert payload["is_partial_non_benchmark"] is True
    assert payload["expected_task_ids"] == ["gpt2_ioi"]
    assert payload["completed_task_ids"] == ["gpt2_ioi"]
    assert payload["task_ids"] == ["gpt2_ioi"]
    assert payload["native_split_names"] == {"val": "validation"}
    assert payload["runtime_manifest_identity"]["method_id"] == script.METHOD_ID
    assert payload["runtime_manifest_identity"]["native_method_dir"] == (
        config.native_method_dir
    )
    assert payload["runtime_manifest_identity"]["native_dependency"] == {
        "repository": script.NATIVE_MIB_REPOSITORY,
        "git_commit": script.EXPECTED_NATIVE_MIB_COMMIT,
        "run_ep_sha256": script.EXPECTED_RUN_EP_SHA256,
    }
    assert payload["runtime_manifest_identity"]["native_discovery_adapter"] == (
        script.DISCOVERY_ADAPTER_ID
    )
    assert payload["runtime_protocol"]["native_api_limitation"] == "visible limitation"
    assert payload["runtime_protocol"]["native_metrics_absolute_modes"] == [False, True]
    assert payload["metric_roles"] == {
        "primary": ["cpr", "cmd"],
        "secondary": ["cmd_minus_cpr"],
    }
    assert set(payload["native_repo_identity"]["required_file_sha256"]) == set(
        script.NATIVE_REPO_REQUIRED_FILES
    )
    metrics = payload["results"]["gpt2_ioi"]["val"]
    assert metrics["cmd"] == 0.55
    assert metrics["cmd_minus_cpr"] == pytest.approx(0.3)
    assert metrics["cpr"] == 0.25
    timing = payload["runtime_timings"]["gpt2_ioi"]["val"]
    assert timing["schema_version"] == 1
    assert timing["total_s"] == 13.0
    assert timing["stages"] == {
        script.METRICS_STAGE: 2.0,
        script.PREDICTION_STAGE: 10.0,
        script.PREPROCESS_STAGE: 1.0,
    }
    assert timing["metadata"]["split"] == "val"
    assert timing["metadata"]["native_split"] == "validation"
    case = payload["cases"][0]
    assert case["artifact"] == {
        "format": script.NATIVE_RESULT_FORMAT,
        "native_method_dir": config.native_method_dir,
        "result_files": {
            "relative": {
                "filename": relative_result_path.name,
                "sha256": script.sha256_file(relative_result_path),
                "num_bytes": int(relative_result_path.stat().st_size),
            },
            "absolute": {
                "filename": absolute_result_path.name,
                "sha256": script.sha256_file(absolute_result_path),
                "num_bytes": int(absolute_result_path.stat().st_size),
            },
        },
    }
    serialized = json.dumps(payload)
    assert str(tmp_path) not in serialized
    assert "native_results" not in serialized
    assert payload["runtime_summary"]["evaluation_split_total_s"] == 13.0


def test_build_payload_rejects_native_result_identity_mismatch(tmp_path):
    config = _config(tmp_path)
    relative_result_path = _write_native_result(
        config.native_results_root,
        method_dir=config.native_method_dir,
        filename="ioi_gpt2_validation_abs-False.pkl",
        payload={"area_under": 0.25, "area_from_1": 0.45, "average": 0.35},
    )
    absolute_result_path = _write_native_result(
        config.native_results_root,
        method_dir=config.native_method_dir,
        filename="ioi_gpt2_validation_abs-True.pkl",
        payload={"area_under": 0.20, "area_from_1": 0.55, "average": 0.40},
    )
    artifacts = _result_artifacts(relative_result_path, absolute_result_path)
    relative_result_path.write_bytes(b"different native result")
    manifest = _timing_manifest(
        [
            _timing_record(
                split="validation",
                stages={script.PREDICTION_STAGE: 1.0},
                artifacts=artifacts,
            )
        ],
    )

    with pytest.raises(ValueError, match="Native result file identity"):
        script.build_payload(
            config,
            runtime_manifest=manifest,
            source_checkout={"source_tree_digest": {"sha256": "source"}},
            environment={"schema_version": 1, "cuda_available": False},
        )


def test_build_payload_requires_protocol_limitations(tmp_path):
    config = _config(tmp_path)
    for absolute_mode in (False, True):
        _write_native_result(
            config.native_results_root,
            method_dir=config.native_method_dir,
            filename=f"ioi_gpt2_validation_abs-{absolute_mode}.pkl",
            payload={
                "area_under": 0.25,
                "area_from_1": 0.55,
                "average": 0.4,
            },
        )
    manifest = _timing_manifest(
        [
            _timing_record(
                split="validation",
                stages={script.PREDICTION_STAGE: 1.0},
            )
        ],
        protocol={},
    )

    with pytest.raises(ValueError, match="missing required fields"):
        script.build_payload(
            config,
            runtime_manifest=manifest,
            source_checkout={"source_tree_digest": {"sha256": "source"}},
            environment={"schema_version": 1, "cuda_available": False},
        )


@pytest.mark.parametrize(
    ("field_name", "replacement"),
    [
        ("comparison_target_prediction_support_scope", "test_support"),
        ("comparison_target_prediction_support_size", 99),
        (
            "comparison_target_metrics_query_scope",
            "filtered_public_test_query_behavior",
        ),
        (
            "native_prediction_example_scope",
            "native_train_and_validation_dataset_builders",
        ),
        ("native_prediction_num_examples", 99),
        ("native_discovery_internal_evaluation_split", "validation"),
        ("native_discovery_internal_cmd_cpr_split", "validation"),
        ("native_discovery_internal_num_examples", 99),
        ("native_discovery_adapter", "direct_run_ep"),
        ("native_dependency_commit", "0" * 40),
        ("native_run_ep_sha256", "0" * 64),
        ("native_metrics_split_names", ["test"]),
        ("native_metrics_num_examples", 50),
        ("native_prediction_support_split_exact", False),
        ("native_metrics_filter_excludes_support_exact", False),
        ("native_evaluation_device_cli_exact", True),
        ("native_metrics_absolute_modes", [False]),
        ("native_supported_models", ["gpt2"]),
        ("native_api_limitation", ""),
    ],
)
def test_build_payload_requires_exact_option_a_protocol(
    tmp_path,
    field_name,
    replacement,
):
    config = _config(tmp_path)
    for absolute_mode in (False, True):
        _write_native_result(
            config.native_results_root,
            method_dir=config.native_method_dir,
            filename=f"ioi_gpt2_validation_abs-{absolute_mode}.pkl",
            payload={
                "area_under": 0.25,
                "area_from_1": 0.55,
                "average": 0.4,
            },
        )
    dishonest_protocol = _protocol()
    dishonest_protocol[field_name] = replacement
    manifest = _timing_manifest(
        [
            _timing_record(
                split="validation",
                stages={script.PREDICTION_STAGE: 1.0},
            )
        ],
        protocol=dishonest_protocol,
    )

    with pytest.raises(ValueError, match=field_name):
        script.build_payload(
            config,
            runtime_manifest=manifest,
            source_checkout={"source_tree_digest": {"sha256": "source"}},
            environment={"schema_version": 1, "cuda_available": False},
        )


def test_runtime_manifest_rejects_missing_requested_split(tmp_path):
    config = _config(tmp_path)
    config = script.MIBEdgePruningNormalizationConfig(
        native_results_root=config.native_results_root,
        native_method_dir=config.native_method_dir,
        native_repo=config.native_repo,
        task_ids=("gpt2_ioi",),
        splits=script.parse_splits("val,test"),
        trust_native_pickle=True,
    )

    with pytest.raises(ValueError, match="missing task/split timings"):
        script.normalize_timing_manifest(
            _timing_manifest(
                [
                    _timing_record(
                        split="val",
                        stages={script.PREDICTION_STAGE: 1.0},
                    )
                ]
            ),
            task_ids=config.task_ids,
            splits=config.splits,
            native_method_dir=config.native_method_dir,
        )


def test_runtime_manifest_rejects_unexpected_task(tmp_path):
    config = _config(tmp_path)

    with pytest.raises(ValueError, match="unexpected task/split"):
        script.normalize_timing_manifest(
            _timing_manifest(
                [
                    _timing_record(
                        task_id="qwen2.5_ioi",
                        split="val",
                        stages={script.PREDICTION_STAGE: 1.0},
                    )
                ]
            ),
            task_ids=config.task_ids,
            splits=config.splits,
            native_method_dir=config.native_method_dir,
        )


def test_config_from_args_requires_explicit_pickle_trust(tmp_path, monkeypatch):
    native_results_root = tmp_path / "native_results"
    native_results_root.mkdir()
    native_repo = _write_native_repo(tmp_path)
    args = argparse.Namespace(
        native_results_root=str(native_results_root),
        native_method_dir="edge_pruning_patching_edge",
        native_repo=str(native_repo),
        task_ids=["gpt2_ioi"],
        splits="val",
        absolute=False,
        trust_native_pickle=False,
    )
    monkeypatch.setattr(script, "list_mib_task_ids", lambda: ["gpt2_ioi"])

    with pytest.raises(ValueError, match="--trust-native-pickle"):
        script.config_from_args(args)


def test_config_from_args_defaults_to_native_supported_quick_tasks(
    tmp_path,
    monkeypatch,
):
    native_results_root = tmp_path / "native_results"
    native_results_root.mkdir()
    native_repo = _write_native_repo(tmp_path)
    args = argparse.Namespace(
        native_results_root=str(native_results_root),
        native_method_dir="edge_pruning_patching_edge",
        native_repo=str(native_repo),
        task_ids=None,
        splits="val",
        absolute=False,
        trust_native_pickle=True,
    )
    monkeypatch.setattr(
        script,
        "list_quick_mib_task_ids",
        lambda: ["interpbench_ioi", "gpt2_ioi"],
    )
    monkeypatch.setattr(
        script,
        "list_mib_task_ids",
        lambda: ["interpbench_ioi", "gpt2_ioi"],
    )

    config = script.config_from_args(args)

    assert config.task_ids == ("gpt2_ioi",)


def test_config_from_args_rejects_interpbench_task(tmp_path, monkeypatch):
    native_results_root = tmp_path / "native_results"
    native_results_root.mkdir()
    native_repo = _write_native_repo(tmp_path)
    args = argparse.Namespace(
        native_results_root=str(native_results_root),
        native_method_dir="edge_pruning_patching_edge",
        native_repo=str(native_repo),
        task_ids=["interpbench_ioi"],
        splits="val",
        absolute=False,
        trust_native_pickle=True,
    )
    monkeypatch.setattr(script, "list_mib_task_ids", lambda: ["interpbench_ioi"])

    with pytest.raises(ValueError, match="interpbench_ioi"):
        script.config_from_args(args)


def test_build_payload_validates_programmatic_config(tmp_path):
    config = _config(tmp_path)
    unsafe_config = script.MIBEdgePruningNormalizationConfig(
        native_results_root=config.native_results_root,
        native_method_dir="../edge_pruning",
        native_repo=config.native_repo,
        task_ids=config.task_ids,
        splits=config.splits,
        trust_native_pickle=True,
    )

    with pytest.raises(ValueError, match="one safe directory label"):
        script.build_payload(
            unsafe_config,
            runtime_manifest=_timing_manifest([]),
            source_checkout={"source_tree_digest": {"sha256": "source"}},
            environment={"schema_version": 1},
        )


def test_build_payload_rejects_non_validation_programmatic_config(tmp_path):
    config = _config(tmp_path)
    noncanonical_config = script.MIBEdgePruningNormalizationConfig(
        native_results_root=config.native_results_root,
        native_method_dir=config.native_method_dir,
        native_repo=config.native_repo,
        task_ids=config.task_ids,
        splits=script.parse_splits("test"),
        trust_native_pickle=True,
    )

    with pytest.raises(ValueError, match="exactly --splits=val"):
        script.build_payload(
            noncanonical_config,
            runtime_manifest=_timing_manifest([]),
            source_checkout={"source_tree_digest": {"sha256": "source"}},
            environment={"schema_version": 1},
        )


def test_native_repo_validation_fails_closed_when_required_scripts_are_missing(
    tmp_path,
):
    repo = tmp_path / "empty-native-repo"
    repo.mkdir()

    with pytest.raises(FileNotFoundError, match="missing required scripts"):
        script.validate_native_mib_repo(repo)


def test_native_metrics_rejects_interpbench_roc_payload():
    with pytest.raises(ValueError, match="reference-graph ROC"):
        script.native_metrics_from_payloads(
            {
                "FPR": [0.0, 0.5, 1.0],
                "TPR": [0.0, 1.0, 1.0],
            },
            {"area_under": 0.1, "area_from_1": 0.2, "average": 0.15},
            task_id="interpbench_ioi",
        )


def test_render_markdown_includes_auroc_when_present():
    markdown = script.render_markdown(
        {
            "runtime_timings": {"gpt2_ioi": {"test": {"total_s": 1.5}}},
            "cases": [
                {
                    "task_id": "gpt2_ioi",
                    "split": "test",
                    "metrics": {"auroc": 0.75},
                }
            ],
        }
    )

    assert "| Task | Split | AUROC | CPR | CMD | CMD-CPR | Runtime (s) |" in markdown
    assert "| gpt2_ioi | test | 0.7500 | - | - | - | 1.500000 |" in markdown


def test_native_metrics_rejects_roc_payload_for_behavior_task():
    with pytest.raises(ValueError, match="behavior-task"):
        script.native_metrics_from_payloads(
            {
                "FPR": [0.0, 1.0],
                "TPR": [0.0, 1.0],
            },
            {"area_under": 0.1, "area_from_1": 0.2, "average": 0.15},
            task_id="gpt2_ioi",
        )


def test_native_metrics_requires_complete_behavior_payload():
    with pytest.raises(ValueError, match="missing required metric fields"):
        script.native_metrics_from_payloads(
            {"area_under": 0.2, "average": 0.4},
            {"area_under": 0.1, "area_from_1": 0.2, "average": 0.15},
            task_id="gpt2_ioi",
        )


def test_native_method_dir_rejects_paths():
    with pytest.raises(ValueError, match="one safe directory label"):
        script.validate_native_method_dir("../edge_pruning")
    with pytest.raises(ValueError, match="one safe directory label"):
        script.validate_native_method_dir("C:\\edge_pruning")


def test_runtime_manifest_requires_success_status(tmp_path):
    config = _config(tmp_path)

    with pytest.raises(ValueError, match="status='success'"):
        script.normalize_timing_manifest(
            _timing_manifest(
                [
                    _timing_record(
                        status="failed",
                        split="val",
                        stages={script.PREDICTION_STAGE: 1.0},
                    )
                ]
            ),
            task_ids=config.task_ids,
            splits=config.splits,
            native_method_dir=config.native_method_dir,
        )


def test_runtime_manifest_rejects_wrong_method_identity(tmp_path):
    config = _config(tmp_path)

    with pytest.raises(ValueError, match="Runtime manifest identity"):
        script.normalize_timing_manifest(
            _timing_manifest(
                [
                    _timing_record(
                        split="val",
                        stages={script.PREDICTION_STAGE: 1.0},
                    )
                ],
                method_dir="other_method",
            ),
            task_ids=config.task_ids,
            splits=config.splits,
            native_method_dir=config.native_method_dir,
        )


def test_runtime_manifest_rejects_wrong_record_identity(tmp_path):
    config = _config(tmp_path)

    with pytest.raises(ValueError, match="Runtime manifest record identity"):
        script.normalize_timing_manifest(
            _timing_manifest(
                [
                    _timing_record(
                        method_dir="other_method",
                        split="val",
                        stages={script.PREDICTION_STAGE: 1.0},
                    )
                ]
            ),
            task_ids=config.task_ids,
            splits=config.splits,
            native_method_dir=config.native_method_dir,
        )


def test_runtime_manifest_rejects_wrong_native_dependency_identity(tmp_path):
    config = _config(tmp_path)
    manifest = _timing_manifest(
        [
            _timing_record(
                split="val",
                stages={script.PREDICTION_STAGE: 1.0},
            )
        ]
    )
    manifest["native_dependency"] = {
        "repository": script.NATIVE_MIB_REPOSITORY,
        "git_commit": "0" * 40,
        "run_ep_sha256": script.EXPECTED_RUN_EP_SHA256,
    }

    with pytest.raises(ValueError, match="native_dependency"):
        script.normalize_timing_manifest(
            manifest,
            task_ids=config.task_ids,
            splits=config.splits,
            native_method_dir=config.native_method_dir,
        )


def test_runtime_manifest_rejects_wrong_record_adapter_identity(tmp_path):
    config = _config(tmp_path)
    record = _timing_record(
        split="val",
        stages={script.PREDICTION_STAGE: 1.0},
    )
    record["native_discovery_adapter"] = "direct_run_ep"

    with pytest.raises(ValueError, match="native_discovery_adapter"):
        script.normalize_timing_manifest(
            _timing_manifest([record]),
            task_ids=config.task_ids,
            splits=config.splits,
            native_method_dir=config.native_method_dir,
        )


def test_payload_path_safety_checks_environment_strings(tmp_path):
    config = _config(tmp_path)
    relative_result_path = _write_native_result(
        config.native_results_root,
        method_dir=config.native_method_dir,
        filename="ioi_gpt2_validation_abs-False.pkl",
        payload={
            "area_under": 0.25,
            "area_from_1": 0.55,
            "average": 0.4,
        },
    )
    absolute_result_path = _write_native_result(
        config.native_results_root,
        method_dir=config.native_method_dir,
        filename="ioi_gpt2_validation_abs-True.pkl",
        payload={
            "area_under": 0.15,
            "area_from_1": 0.60,
            "average": 0.4,
        },
    )
    manifest = _timing_manifest(
        [
            _timing_record(
                split="validation",
                stages={script.PREDICTION_STAGE: 1.0},
                artifacts=_result_artifacts(
                    relative_result_path,
                    absolute_result_path,
                ),
            )
        ]
    )

    with pytest.raises(ValueError, match="absolute path-like string"):
        script.build_payload(
            config,
            runtime_manifest=manifest,
            source_checkout={"source_tree_digest": {"sha256": "source"}},
            environment={"schema_version": 1, "bad_path": "C:\\tmp\\secret"},
        )
