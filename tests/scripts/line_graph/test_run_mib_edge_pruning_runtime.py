from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.line_graph import run_mib_edge_pruning_runtime as script


def test_train_discovery_adapter_budget_matches_mib_protocol():
    assert script.CANONICAL_DISCOVERY_BUDGET == script.MIB_EVAL_SUPPORT_SIZE == 100


def _write_native_repo(root: Path) -> Path:
    repo = root / "mib-circuit-track"
    for relative_path in ("scripts/run_ep.py", "scripts/run_evaluation.py"):
        path = repo / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# native script placeholder\n", encoding="utf-8")
    return repo


def _config(tmp_path: Path, *, normalize_output: bool = True):
    return script.MIBEdgePruningRuntimeConfig(
        output_dir=tmp_path / "runtime",
        native_repo=_write_native_repo(tmp_path),
        task_ids=("gpt2_ioi",),
        splits=script.parse_splits("val"),
        support_size=100,
        metrics_num_examples=None,
        device="cuda",
        cache_dir="/cache/hf",
        native_method_name=script.DEFAULT_NATIVE_METHOD_NAME,
        native_method_dir=script.DEFAULT_NATIVE_METHOD_DIR,
        normalize_output=normalize_output,
        runtime_manifest_path=tmp_path / "runtime" / "manifest.json",
        normalized_output_path=tmp_path / "runtime" / "normalized.json",
        markdown_output_path=None,
        wandb_mode="offline",
        hyperparameters=script.NativeEdgePruningHyperparameters(max_steps=7),
    )


def _config_args(tmp_path: Path, **overrides):
    values = {
        "output_dir": str(tmp_path / "runtime"),
        "native_repo": str(_write_native_repo(tmp_path)),
        "task_ids": ["gpt2_ioi"],
        "splits": "val",
        "support_size": 100,
        "metrics_num_examples": None,
        "device": "cuda",
        "cache_dir": None,
        "native_method_name": script.DEFAULT_NATIVE_METHOD_NAME,
        "native_method_dir": script.DEFAULT_NATIVE_METHOD_DIR,
        "absolute": False,
        "max_steps": 3000,
        "prediction_batch_size": 32,
        "metrics_batch_size": 20,
        "num_cmd_examples": 100,
        "edge_learning_rate": 0.8,
        "layer_learning_rate": 0.8,
        "reg_edge_learning_rate": 0.8,
        "reg_layer_learning_rate": 0.8,
        "start_edge_sp": 0.0,
        "target_edge_sp": 0.99,
        "start_layer_sp": 0.0,
        "target_layer_sp": 0.68,
        "warmup_steps": 2500,
        "runtime_manifest_output": "",
        "normalized_output": "",
        "markdown_output": "",
        "normalize_output": True,
        "wandb_mode": "offline",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_build_run_ep_command_threads_native_support_size_and_hyperparameters(tmp_path):
    config = _config(tmp_path)
    command = script.build_run_ep_command(
        config,
        model_name="qwen2.5",
        task_name="mcqa",
        run_root=tmp_path / "run",
    )

    assert Path(command[1]).name == "run_mib_edge_pruning_train_discovery.py"
    assert command[command.index("--native-repo") + 1] == str(config.native_repo)
    assert command[command.index("--support-size") + 1] == "100"
    assert command[command.index("--models") + 1] == "qwen2.5"
    assert command[command.index("--tasks") + 1] == "mcqa"
    assert command[command.index("--num-examples") + 1] == "100"
    assert command[command.index("--num_cmd_examples") + 1] == "100"
    assert command[command.index("--max_steps") + 1] == "7"
    assert command[command.index("--cache_dir") + 1] == "/cache/hf"


def test_build_run_evaluation_command_omits_num_examples_for_full_validation_split(
    tmp_path,
):
    config = _config(tmp_path)
    circuit_file = tmp_path / "importances.json"
    command = script.build_run_evaluation_command(
        config,
        model_name="gpt2",
        task_name="ioi",
        split=script.parse_splits("val")[0],
        circuit_file=circuit_file,
        absolute=False,
    )

    assert Path(command[1]).name == "run_evaluation.py"
    assert command[command.index("--method") + 1] == "edge-pruning"
    assert command[command.index("--split") + 1] == "validation"
    assert command[command.index("--circuit_files") + 1] == str(circuit_file)
    assert "--num_examples" not in command
    assert "--absolute" not in command

    absolute_command = script.build_run_evaluation_command(
        config,
        model_name="gpt2",
        task_name="ioi",
        split=script.parse_splits("val")[0],
        circuit_file=circuit_file,
        absolute=True,
    )
    assert "--absolute" in absolute_command


def test_native_circuit_path_matches_run_ep_model_config_directory(tmp_path):
    config = _config(tmp_path)
    path = script.native_circuit_importances_path(
        config,
        task_id="qwen2.5_mcqa",
        run_root=tmp_path / "run",
    )

    assert path == (
        tmp_path
        / "run"
        / "circuits"
        / "edge-pruning_patching_edge"
        / "mcqa_qwen2.5"
        / "elr0.8_llr0.8_relr0.8_rllr0.8_tesp0.99_tlsp0.68_wm2500"
        / "importances.json"
    )


def test_runtime_manifest_records_native_split_limitations(tmp_path):
    config = _config(tmp_path)
    manifest = script.build_runtime_manifest(
        config,
        records=[
            {
                "method_id": script.METHOD_ID,
                "benchmark": "mib",
                "native_method_dir": config.native_method_dir,
                "native_metric_absolute_modes": [False, True],
                "timing_scope": script.TIMING_RECORD_SCOPE,
                "status": "success",
                "task_id": "gpt2_ioi",
                "split": "validation",
                "stages": {script.PREDICTION_STAGE: 1.0},
            }
        ],
    )

    assert manifest["timing_scope"] == script.TIMING_MANIFEST_SCOPE
    assert manifest["native_metric_absolute_modes"] == [False, True]
    assert manifest["protocol"]["comparison_target_prediction_support_size"] == 100
    assert manifest["protocol"]["native_prediction_num_examples"] == 100
    assert manifest["protocol"]["native_prediction_example_scope"] == (
        "first_min_100_filtered_train_examples_only"
    )
    assert manifest["protocol"]["native_discovery_internal_evaluation_split"] == (
        "train"
    )
    assert manifest["protocol"]["native_discovery_internal_cmd_cpr_split"] == "train"
    assert manifest["protocol"]["native_discovery_internal_num_examples"] == 100
    assert manifest["protocol"]["native_discovery_adapter"] == (
        script.DISCOVERY_ADAPTER_ID
    )
    assert manifest["protocol"]["native_dependency_commit"] == (
        script.EXPECTED_NATIVE_MIB_COMMIT
    )
    assert manifest["protocol"]["native_run_ep_sha256"] == (
        script.EXPECTED_RUN_EP_SHA256
    )
    assert manifest["protocol"]["native_metrics_num_examples"] == "full"
    assert manifest["protocol"]["native_prediction_support_split_exact"] is True
    assert manifest["protocol"]["native_metrics_filter_excludes_support_exact"] is True
    assert manifest["protocol"]["native_evaluation_device_cli_exact"] is False
    assert manifest["protocol"]["native_metrics_absolute_modes"] == [False, True]


def test_run_config_writes_manifest_and_normalized_output(tmp_path, monkeypatch):
    config = _config(tmp_path)
    captured: dict[str, object] = {}

    def fake_run_native_subprocess(command, *, config, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        command_text = " ".join(command)
        if "run_mib_edge_pruning_train_discovery.py" in command_text:
            circuit_path = script.native_circuit_importances_path(
                config,
                task_id="gpt2_ioi",
                run_root=script._task_split_run_root(
                    config,
                    task_id="gpt2_ioi",
                    split=config.splits[0],
                ),
            )
            circuit_path.parent.mkdir(parents=True, exist_ok=True)
            circuit_path.write_text("{}", encoding="utf-8")
            return
        absolute_mode = "--absolute" in command
        result_path = script.native_result_path(
            config.native_results_root,
            native_method_dir=config.native_method_dir,
            task_id="gpt2_ioi",
            split=config.splits[0],
            absolute=absolute_mode,
        )
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_bytes(b"pickle placeholder")

    def fake_build_normalized_payload(normalizer_config, **kwargs):
        captured["normalizer_config"] = normalizer_config
        captured["runtime_manifest"] = kwargs["runtime_manifest"]
        return {
            "schema_version": 1,
            "benchmark": "mib",
            "method_id": script.METHOD_ID,
            "cases": [],
        }

    monkeypatch.setattr(script, "_run_native_subprocess", fake_run_native_subprocess)
    monkeypatch.setattr(script, "build_normalized_payload", fake_build_normalized_payload)

    manifest = script.run_config(config)

    assert config.runtime_manifest_path.exists()
    assert config.normalized_output_path.exists()
    assert manifest["records"][0]["status"] == "success"
    assert manifest["records"][0]["stages"][script.PREDICTION_STAGE] >= 0.0
    result_files = manifest["records"][0]["artifacts"]["result_files"]
    assert result_files["relative"]["sha256"] == script.sha256_file(
        script.native_result_path(
            config.native_results_root,
            native_method_dir=config.native_method_dir,
            task_id="gpt2_ioi",
            split=config.splits[0],
            absolute=False,
        )
    )
    assert result_files["absolute"]["num_bytes"] > 0
    normalizer_config = captured["normalizer_config"]
    assert normalizer_config.native_results_root == config.native_results_root
    assert normalizer_config.native_method_dir == config.native_method_dir
    assert normalizer_config.task_ids == ("gpt2_ioi",)


def test_config_from_args_defaults_to_quick_mib_tasks(tmp_path, monkeypatch):
    native_repo = _write_native_repo(tmp_path)
    monkeypatch.setattr(
        script,
        "list_quick_mib_task_ids",
        lambda: ["interpbench_ioi", "gpt2_ioi"],
    )
    monkeypatch.setattr(
        script,
        "list_mib_task_ids",
        lambda: ["interpbench_ioi", "gpt2_ioi", "qwen2.5_ioi"],
    )
    args = SimpleNamespace(
        output_dir=str(tmp_path / "runtime"),
        native_repo=str(native_repo),
        task_ids=None,
        splits="val",
        support_size=100,
        metrics_num_examples=None,
        device="cuda",
        cache_dir=None,
        native_method_name=script.DEFAULT_NATIVE_METHOD_NAME,
        native_method_dir=script.DEFAULT_NATIVE_METHOD_DIR,
        absolute=False,
        max_steps=3000,
        prediction_batch_size=32,
        metrics_batch_size=20,
        num_cmd_examples=100,
        edge_learning_rate=0.8,
        layer_learning_rate=0.8,
        reg_edge_learning_rate=0.8,
        reg_layer_learning_rate=0.8,
        start_edge_sp=0.0,
        target_edge_sp=0.99,
        start_layer_sp=0.0,
        target_layer_sp=0.68,
        warmup_steps=2500,
        runtime_manifest_output="",
        normalized_output="",
        markdown_output="",
        normalize_output=True,
        wandb_mode="offline",
    )

    config = script.config_from_args(args)

    assert config.task_ids == ("gpt2_ioi",)
    assert config.support_size == 100
    assert config.metrics_num_examples is None
    assert config.native_repo.is_absolute()


def test_config_from_args_rejects_explicit_interpbench_task(tmp_path):
    native_repo = _write_native_repo(tmp_path)
    args = SimpleNamespace(
        output_dir=str(tmp_path / "runtime"),
        native_repo=str(native_repo),
        task_ids=["interpbench_ioi"],
        splits="val",
        support_size=100,
        metrics_num_examples=None,
        device="cuda",
        cache_dir=None,
        native_method_name=script.DEFAULT_NATIVE_METHOD_NAME,
        native_method_dir=script.DEFAULT_NATIVE_METHOD_DIR,
        absolute=False,
        max_steps=3000,
        prediction_batch_size=32,
        metrics_batch_size=20,
        num_cmd_examples=100,
        edge_learning_rate=0.8,
        layer_learning_rate=0.8,
        reg_edge_learning_rate=0.8,
        reg_layer_learning_rate=0.8,
        start_edge_sp=0.0,
        target_edge_sp=0.99,
        start_layer_sp=0.0,
        target_layer_sp=0.68,
        warmup_steps=2500,
        runtime_manifest_output="",
        normalized_output="",
        markdown_output="",
        normalize_output=True,
        wandb_mode="offline",
    )

    with pytest.raises(ValueError, match="interpbench_ioi"):
        script.config_from_args(args)


def test_config_from_args_rejects_multi_split_runtime(tmp_path):
    native_repo = _write_native_repo(tmp_path)
    args = SimpleNamespace(
        output_dir=str(tmp_path / "runtime"),
        native_repo=str(native_repo),
        task_ids=["gpt2_ioi"],
        splits="val,test",
        support_size=100,
        metrics_num_examples=None,
        device="cuda",
        cache_dir=None,
        native_method_name=script.DEFAULT_NATIVE_METHOD_NAME,
        native_method_dir=script.DEFAULT_NATIVE_METHOD_DIR,
        absolute=False,
        max_steps=3000,
        prediction_batch_size=32,
        metrics_batch_size=20,
        num_cmd_examples=100,
        edge_learning_rate=0.8,
        layer_learning_rate=0.8,
        reg_edge_learning_rate=0.8,
        reg_layer_learning_rate=0.8,
        start_edge_sp=0.0,
        target_edge_sp=0.99,
        start_layer_sp=0.0,
        target_layer_sp=0.68,
        warmup_steps=2500,
        runtime_manifest_output="",
        normalized_output="",
        markdown_output="",
        normalize_output=True,
        wandb_mode="offline",
    )

    with pytest.raises(ValueError, match="exactly one split"):
        script.config_from_args(args)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"splits": "test"}, "requires --splits=val"),
        ({"support_size": 99}, "requires --support-size=100"),
        ({"metrics_num_examples": 50}, "full filtered validation split"),
        ({"num_cmd_examples": 99}, "--num-cmd-examples"),
    ],
)
def test_config_from_args_rejects_noncanonical_protocol_options(
    tmp_path,
    monkeypatch,
    overrides,
    message,
):
    monkeypatch.setattr(script, "list_mib_task_ids", lambda: ["gpt2_ioi"])

    with pytest.raises(ValueError, match=message):
        script.config_from_args(_config_args(tmp_path, **overrides))


def test_config_from_args_rejects_explicit_cuda_index(tmp_path):
    native_repo = _write_native_repo(tmp_path)
    args = SimpleNamespace(
        output_dir=str(tmp_path / "runtime"),
        native_repo=str(native_repo),
        task_ids=["gpt2_ioi"],
        splits="val",
        support_size=100,
        metrics_num_examples=None,
        device="cuda:1",
        cache_dir=None,
        native_method_name=script.DEFAULT_NATIVE_METHOD_NAME,
        native_method_dir=script.DEFAULT_NATIVE_METHOD_DIR,
        absolute=False,
        max_steps=3000,
        prediction_batch_size=32,
        metrics_batch_size=20,
        num_cmd_examples=100,
        edge_learning_rate=0.8,
        layer_learning_rate=0.8,
        reg_edge_learning_rate=0.8,
        reg_layer_learning_rate=0.8,
        start_edge_sp=0.0,
        target_edge_sp=0.99,
        start_layer_sp=0.0,
        target_layer_sp=0.68,
        warmup_steps=2500,
        runtime_manifest_output="",
        normalized_output="",
        markdown_output="",
        normalize_output=True,
        wandb_mode="offline",
    )

    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        script.config_from_args(args)


def test_config_from_args_rejects_single_absolute_mode(tmp_path):
    native_repo = _write_native_repo(tmp_path)
    args = SimpleNamespace(
        output_dir=str(tmp_path / "runtime"),
        native_repo=str(native_repo),
        task_ids=["gpt2_ioi"],
        splits="val",
        support_size=100,
        metrics_num_examples=None,
        device="cuda",
        cache_dir=None,
        native_method_name=script.DEFAULT_NATIVE_METHOD_NAME,
        native_method_dir=script.DEFAULT_NATIVE_METHOD_DIR,
        absolute=True,
        max_steps=3000,
        prediction_batch_size=32,
        metrics_batch_size=20,
        num_cmd_examples=100,
        edge_learning_rate=0.8,
        layer_learning_rate=0.8,
        reg_edge_learning_rate=0.8,
        reg_layer_learning_rate=0.8,
        start_edge_sp=0.0,
        target_edge_sp=0.99,
        start_layer_sp=0.0,
        target_layer_sp=0.68,
        warmup_steps=2500,
        runtime_manifest_output="",
        normalized_output="",
        markdown_output="",
        normalize_output=True,
        wandb_mode="offline",
    )

    with pytest.raises(ValueError, match="abs-False and abs-True"):
        script.config_from_args(args)


def test_config_from_args_resolves_relative_native_repo(tmp_path, monkeypatch):
    native_repo = _write_native_repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(script, "list_quick_mib_task_ids", lambda: ["gpt2_ioi"])
    monkeypatch.setattr(script, "list_mib_task_ids", lambda: ["gpt2_ioi"])
    args = SimpleNamespace(
        output_dir=str(tmp_path / "runtime"),
        native_repo=str(native_repo.relative_to(tmp_path)),
        task_ids=None,
        splits="val",
        support_size=100,
        metrics_num_examples=None,
        device="cuda",
        cache_dir=None,
        native_method_name=script.DEFAULT_NATIVE_METHOD_NAME,
        native_method_dir=script.DEFAULT_NATIVE_METHOD_DIR,
        absolute=False,
        max_steps=3000,
        prediction_batch_size=32,
        metrics_batch_size=20,
        num_cmd_examples=100,
        edge_learning_rate=0.8,
        layer_learning_rate=0.8,
        reg_edge_learning_rate=0.8,
        reg_layer_learning_rate=0.8,
        start_edge_sp=0.0,
        target_edge_sp=0.99,
        start_layer_sp=0.0,
        target_layer_sp=0.68,
        warmup_steps=2500,
        runtime_manifest_output="",
        normalized_output="",
        markdown_output="",
        normalize_output=True,
        wandb_mode="offline",
    )

    config = script.config_from_args(args)
    command = script.build_run_ep_command(
        config,
        model_name="gpt2",
        task_name="ioi",
        run_root=tmp_path / "run",
    )

    assert config.native_repo == native_repo.resolve()
    assert Path(command[1]).is_absolute()


def test_config_from_args_resolves_relative_output_paths(tmp_path, monkeypatch):
    native_repo = _write_native_repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(script, "list_quick_mib_task_ids", lambda: ["gpt2_ioi"])
    monkeypatch.setattr(script, "list_mib_task_ids", lambda: ["gpt2_ioi"])
    args = SimpleNamespace(
        output_dir="runtime",
        native_repo=str(native_repo.relative_to(tmp_path)),
        task_ids=None,
        splits="val",
        support_size=100,
        metrics_num_examples=None,
        device="cuda",
        cache_dir="hf-cache",
        native_method_name=script.DEFAULT_NATIVE_METHOD_NAME,
        native_method_dir=script.DEFAULT_NATIVE_METHOD_DIR,
        absolute=False,
        max_steps=3000,
        prediction_batch_size=32,
        metrics_batch_size=20,
        num_cmd_examples=100,
        edge_learning_rate=0.8,
        layer_learning_rate=0.8,
        reg_edge_learning_rate=0.8,
        reg_layer_learning_rate=0.8,
        start_edge_sp=0.0,
        target_edge_sp=0.99,
        start_layer_sp=0.0,
        target_layer_sp=0.68,
        warmup_steps=2500,
        runtime_manifest_output="manifest.json",
        normalized_output="normalized.json",
        markdown_output="summary.md",
        normalize_output=True,
        wandb_mode="offline",
    )

    config = script.config_from_args(args)

    assert config.output_dir == (tmp_path / "runtime").resolve()
    assert config.runtime_manifest_path == (tmp_path / "manifest.json").resolve()
    assert config.normalized_output_path == (tmp_path / "normalized.json").resolve()
    assert config.markdown_output_path == (tmp_path / "summary.md").resolve()
    assert config.cache_dir == str((tmp_path / "hf-cache").resolve())


def test_run_config_writes_failed_manifest_before_raising(tmp_path, monkeypatch):
    config = _config(tmp_path, normalize_output=False)

    def fake_run_native_subprocess(_command, *, config, log_path):
        raise RuntimeError("native failure")

    monkeypatch.setattr(script, "_run_native_subprocess", fake_run_native_subprocess)

    with pytest.raises(RuntimeError, match="native failure"):
        script.run_config(config)

    assert config.runtime_manifest_path.exists()
    assert '"status": "failed"' in config.runtime_manifest_path.read_text()


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"splits": script.parse_splits("test")}, "requires split='val'"),
        ({"support_size": 99}, "requires support_size=100"),
        (
            {"metrics_num_examples": 8},
            "metrics_num_examples must be None",
        ),
    ],
)
def test_run_config_rejects_programmatic_noncanonical_protocol_before_subprocess(
    tmp_path,
    monkeypatch,
    overrides,
    match,
):
    config = replace(_config(tmp_path, normalize_output=False), **overrides)
    monkeypatch.setattr(
        script,
        "_run_native_subprocess",
        lambda *_args, **_kwargs: pytest.fail(
            "native subprocess must not start for a noncanonical runtime config"
        ),
    )

    with pytest.raises(ValueError, match=match):
        script.run_config(config)

    assert not config.output_dir.exists()


def test_run_config_rejects_noncanonical_discovery_callback_budget(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path, normalize_output=False)
    config = replace(
        config,
        hyperparameters=replace(config.hyperparameters, num_cmd_examples=99),
    )
    monkeypatch.setattr(
        script,
        "_run_native_subprocess",
        lambda *_args, **_kwargs: pytest.fail(
            "native subprocess must not start for a noncanonical callback budget"
        ),
    )

    with pytest.raises(ValueError, match="num_cmd_examples"):
        script.run_config(config)

    assert not config.output_dir.exists()


def test_run_config_does_not_accept_stale_native_result_files(tmp_path, monkeypatch):
    config = _config(tmp_path, normalize_output=False)
    split = config.splits[0]
    run_root = script._task_split_run_root(config, task_id="gpt2_ioi", split=split)
    circuit_path = script.native_circuit_importances_path(
        config,
        task_id="gpt2_ioi",
        run_root=run_root,
    )
    circuit_path.parent.mkdir(parents=True, exist_ok=True)
    circuit_path.write_text("stale circuit\n", encoding="utf-8")
    for absolute_mode in (False, True):
        result_path = script.native_result_path(
            config.native_results_root,
            native_method_dir=config.native_method_dir,
            task_id="gpt2_ioi",
            split=split,
            absolute=absolute_mode,
        )
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_bytes(b"stale result")

    def fake_run_native_subprocess(command, *, config, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        if "run_mib_edge_pruning_train_discovery.py" in " ".join(command):
            circuit_path.parent.mkdir(parents=True, exist_ok=True)
            circuit_path.write_text("fresh circuit\n", encoding="utf-8")

    monkeypatch.setattr(script, "_run_native_subprocess", fake_run_native_subprocess)

    with pytest.raises(RuntimeError, match="expected result pickle"):
        script.run_config(config)

    assert config.runtime_manifest_path.exists()
    assert '"status": "failed"' in config.runtime_manifest_path.read_text()
