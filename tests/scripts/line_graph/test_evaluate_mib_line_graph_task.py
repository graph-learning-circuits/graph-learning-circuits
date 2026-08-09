from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from mi.data.line_graph_feature_bank import LineGraphSplit
from scripts.line_graph import evaluate_mib_line_graph_task as script


_FIRST_ARM = "feature_attention_raw_line_dirgnn"
_SECOND_ARM = "feature_attention_raw_line_dirgnn_no_edges"
_FEATURE_BANK_CONTENT_IDENTITY = {
    "manifest_sha256": "a" * 64,
    "content_sha256": "b" * 64,
}
_CONSUMER_SOURCE_IDENTITY = {
    "commit": "c" * 40,
    "tree": "d" * 40,
    "mib_gitlink": "e" * 40,
}


class _TimingRecorder:
    def __init__(self, *, device, metadata):
        self.device = device
        self.metadata = metadata

    def stage(self, _name):
        return nullcontext()

    def to_dict(self):
        return {
            "device": self.device,
            "metadata": self.metadata,
        }


def _checkpoint_spec(
    path: Path,
    *,
    arm_name: str = _FIRST_ARM,
) -> script.MIBCheckpointSpec:
    return script.MIBCheckpointSpec(arm_name=arm_name, path=path)


def _args(
    tmp_path: Path,
    checkpoints: list[script.MIBCheckpointSpec],
    *,
    selected_arms: list[str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        feature_bank_root=tmp_path / "feature-bank",
        task_id="gpt2_ioi",
        selected_arms=(
            selected_arms
            if selected_arms is not None
            else [checkpoint.arm_name for checkpoint in checkpoints]
        ),
        checkpoints=checkpoints,
        output_dir=tmp_path / "output",
        device="cpu",
        batch_size=2,
        n_devices=1,
        max_context_edges_per_batch=None,
        operator_factor_cache=True,
        memory_profile=None,
        progress_log=None,
    )


def _completed_arm_payload(
    *,
    checkpoint_path: Path,
    importances_path: Path,
    feature_bank_path: Path,
    selected_arms: list[str],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "status": "complete",
        "task_id": "gpt2_ioi",
        "arm_name": _FIRST_ARM,
        "selected_arms": selected_arms,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": script.sha256_file(checkpoint_path),
        "feature_bank": str(feature_bank_path.resolve()),
        "feature_bank_content_identity": dict(
            _FEATURE_BANK_CONTENT_IDENTITY
        ),
        "consumer_source": dict(_CONSUMER_SOURCE_IDENTITY),
        "modular_selection": script._known_arm_selections()[
            _FIRST_ARM
        ].to_dict(),
        "localization_examples": 100,
        "importances_json": str(importances_path.resolve()),
        "importances_sha256": script.sha256_file(importances_path),
        "num_edges": 3,
        "metrics": {"cpr": 0.6, "cmd": 0.2},
    }


def test_configure_observability_changes_only_explicit_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "MI_MEMORY_PROFILE",
        "MI_PROGRESS_LOG",
        "MI_PROFILE",
        "MI_PROFILE_EVENTS",
        "MI_PROFILE_JSONL",
        "MI_PROFILE_PATH",
        "MI_PROFILE_STDOUT",
        "MI_PROFILE_MAX_DEPTH",
        "MI_PROFILE_STAGE_INTERVAL_S",
        "MI_PROFILE_SAMPLE_INTERVAL_S",
        "MI_PROFILE_INTERVAL_S",
    ):
        monkeypatch.setenv(name, "")

    assert script._configure_observability(
        memory_profile=None,
        progress_log=None,
        output_dir=tmp_path,
        task_id="gpt2_ioi",
    ) is None
    assert os.environ["MI_MEMORY_PROFILE"] == ""
    assert os.environ["MI_PROGRESS_LOG"] == ""

    profile_path = script._configure_observability(
        memory_profile=True,
        progress_log=False,
        output_dir=tmp_path,
        task_id="gpt2_ioi",
    )
    assert os.environ["MI_MEMORY_PROFILE"] == "1"
    assert os.environ["MI_PROGRESS_LOG"] == "0"
    assert profile_path is not None
    assert profile_path.parent == (
        tmp_path / "gpt2_ioi" / "_profiles"
    ).resolve()
    assert profile_path.name.endswith(f"pid-{os.getpid()}.jsonl")
    assert os.environ["MI_PROFILE_JSONL"] == str(profile_path)
    assert os.environ["MI_PROFILE_STDOUT"] == "0"
    assert os.environ["MI_PROFILE_MAX_DEPTH"] == "1"
    assert os.environ["MI_PROFILE_STAGE_INTERVAL_S"] == "60"


def test_configure_observability_preserves_explicit_profile_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit_path = tmp_path / "explicit.jsonl"
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_PATH", str(explicit_path))
    monkeypatch.setenv("MI_PROFILE_STDOUT", "1")
    monkeypatch.setenv("MI_PROFILE_MAX_DEPTH", "4")
    monkeypatch.setenv("MI_PROFILE_SAMPLE_INTERVAL_S", "7.5")
    monkeypatch.delenv("MI_PROFILE_JSONL", raising=False)
    monkeypatch.delenv("MI_PROFILE_STAGE_INTERVAL_S", raising=False)

    observed_path = script._configure_observability(
        memory_profile=None,
        progress_log=None,
        output_dir=tmp_path / "unused",
        task_id="gpt2_ioi",
    )

    assert observed_path == explicit_path.resolve()
    assert "MI_PROFILE_JSONL" not in os.environ
    assert os.environ["MI_PROFILE_STDOUT"] == "1"
    assert os.environ["MI_PROFILE_MAX_DEPTH"] == "4"
    assert os.environ["MI_PROFILE_SAMPLE_INTERVAL_S"] == "7.5"
    assert "MI_PROFILE_STAGE_INTERVAL_S" not in os.environ


def test_feature_attention_execution_observation_is_exact_and_profiled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured: list[bool] = []
    marks: list[tuple[str, dict[str, object]]] = []
    model = SimpleNamespace(
        configure_eval_feature_attention_observation=(
            lambda *, enabled: configured.append(enabled)
        ),
        eval_feature_attention_observation=lambda: {
            "realized_chunk_count": 3,
            "realized_item_count": 17,
            "realized_bytes": 272,
        },
    )
    monkeypatch.setattr(
        script,
        "profile_mark",
        lambda tag, **fields: marks.append((tag, fields)),
    )

    reader = script._configure_feature_attention_execution_observation(
        SimpleNamespace(model=model)
    )

    assert configured == [True]
    assert reader is not None
    observation = reader()
    assert observation.to_dict() == {
        "basis": "measured",
        "realized_chunk_count": 3,
        "realized_item_count": 17,
        "realized_bytes": 272,
        "peak_host_rss_bytes": None,
        "peak_cuda_allocated_bytes": None,
        "peak_cuda_reserved_bytes": None,
    }
    assert marks == [
        (
            "mib feature-attention execution observation",
            observation.to_dict(),
        )
    ]


def test_feature_attention_execution_observation_fails_closed() -> None:
    partial_model = SimpleNamespace(
        configure_eval_feature_attention_observation=lambda *, enabled: None,
    )
    with pytest.raises(TypeError, match="callable configure/read"):
        script._configure_feature_attention_execution_observation(
            SimpleNamespace(model=partial_model)
        )

    invalid_model = SimpleNamespace(
        configure_eval_feature_attention_observation=lambda *, enabled: None,
        eval_feature_attention_observation=lambda: {
            "realized_chunk_count": 1,
            "realized_item_count": 2,
        },
    )
    reader = script._configure_feature_attention_execution_observation(
        SimpleNamespace(model=invalid_model)
    )
    assert reader is not None
    with pytest.raises(ValueError, match="must contain exactly"):
        reader()


def test_resolve_task_id_strips_and_validates_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        script,
        "list_mib_task_ids",
        lambda: ["interpbench_ioi", "gpt2_ioi"],
    )

    assert script._resolve_task_id(" gpt2_ioi ") == "gpt2_ioi"
    with pytest.raises(ValueError, match="Unknown MIB task"):
        script._resolve_task_id("unknown")


def test_parse_checkpoint_spec_requires_explicit_arm_identity() -> None:
    spec = script._parse_checkpoint_spec(f" {_FIRST_ARM} = checkpoint.pt ")

    assert spec == script.MIBCheckpointSpec(
        arm_name=_FIRST_ARM,
        path=Path("checkpoint.pt"),
    )
    with pytest.raises(argparse.ArgumentTypeError, match="ARM_NAME=PATH"):
        script._parse_checkpoint_spec("checkpoint.pt")


def test_parse_args_accepts_evaluation_context_edge_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv = [
        "evaluate_mib_line_graph_task.py",
        "--feature-bank-root",
        "bank",
        "--task-id",
        "gpt2_ioi",
        "--selected-arm",
        _FIRST_ARM,
        "--checkpoint",
        f"{_FIRST_ARM}=checkpoint.pt",
        "--output-dir",
        "output",
        "--max-context-edges-per-batch",
        "500000",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    args = script.parse_args()

    assert args.max_context_edges_per_batch == 500_000
    assert args.operator_factor_cache is True

    monkeypatch.setattr(
        sys,
        "argv",
        [*argv, "--no-operator-factor-cache"],
    )
    args = script.parse_args()
    assert args.operator_factor_cache is False


def test_checkpoint_set_requires_known_unique_arms_and_paths(tmp_path: Path) -> None:
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    resolved = script._validate_checkpoint_set(
        [
            _checkpoint_spec(first),
            _checkpoint_spec(second, arm_name=_SECOND_ARM),
        ]
    )
    assert [checkpoint.arm_name for checkpoint in resolved] == [
        _FIRST_ARM,
        _SECOND_ARM,
    ]

    with pytest.raises(ValueError, match="provided more than once"):
        script._validate_checkpoint_set(
            [
                _checkpoint_spec(first),
                _checkpoint_spec(second),
            ]
        )
    with pytest.raises(ValueError, match="more than one arm"):
        script._validate_checkpoint_set(
            [
                _checkpoint_spec(first),
                _checkpoint_spec(first, arm_name=_SECOND_ARM),
            ]
        )
    with pytest.raises(ValueError, match="Unknown MIB checkpoint arm"):
        script._validate_checkpoint_set(
            [script.MIBCheckpointSpec(arm_name="unknown", path=first)]
        )


@dataclass(frozen=True)
class _GraphConfig:
    max_context_edges_per_batch: int
    unrelated_value: int = 7


def test_evaluation_context_edge_budget_is_optional_and_memory_only() -> None:
    graph_learner = SimpleNamespace(
        config=_GraphConfig(max_context_edges_per_batch=1_000_000)
    )
    setup = SimpleNamespace(
        model=SimpleNamespace(graph_learner=graph_learner)
    )

    assert script._apply_evaluation_context_edge_budget(
        setup,
        max_context_edges_per_batch=None,
    ) is None
    assert graph_learner.config == _GraphConfig(
        max_context_edges_per_batch=1_000_000
    )

    assert script._apply_evaluation_context_edge_budget(
        setup,
        max_context_edges_per_batch=500_000,
    ) == (1_000_000, 500_000)
    assert graph_learner.config == _GraphConfig(
        max_context_edges_per_batch=500_000
    )


def test_evaluation_context_edge_budget_supports_heterograph_backbone() -> None:
    backbone = SimpleNamespace(
        config=_GraphConfig(max_context_edges_per_batch=1_000_000)
    )
    setup = SimpleNamespace(
        model=SimpleNamespace(
            graph_learner=SimpleNamespace(backbone=backbone)
        )
    )

    assert script._apply_evaluation_context_edge_budget(
        setup,
        max_context_edges_per_batch=250_000,
    ) == (1_000_000, 250_000)
    assert backbone.config == _GraphConfig(
        max_context_edges_per_batch=250_000
    )


def test_evaluation_context_edge_budget_fails_closed() -> None:
    setup = SimpleNamespace(model=SimpleNamespace(graph_learner=SimpleNamespace()))
    with pytest.raises(ValueError, match="must be positive"):
        script._apply_evaluation_context_edge_budget(
            setup,
            max_context_edges_per_batch=0,
        )
    with pytest.raises(TypeError, match="does not expose"):
        script._apply_evaluation_context_edge_budget(
            setup,
            max_context_edges_per_batch=1,
        )


def test_evaluation_operator_factor_cache_is_explicit_and_fail_closed() -> None:
    configured: list[bool] = []
    setup = SimpleNamespace(
        model=SimpleNamespace(
            configure_eval_raw_operator_factor_cache=(
                lambda *, enabled: configured.append(enabled)
            )
        )
    )

    assert script._configure_evaluation_operator_factor_cache(
        setup,
        enabled=True,
    ) is True
    assert script._configure_evaluation_operator_factor_cache(
        setup,
        enabled=False,
    ) is False
    assert configured == [True, False]

    unsupported = SimpleNamespace(model=SimpleNamespace())
    assert script._configure_evaluation_operator_factor_cache(
        unsupported,
        enabled=True,
    ) is None
    with pytest.raises(TypeError, match="does not expose"):
        script._configure_evaluation_operator_factor_cache(
            unsupported,
            enabled=False,
        )
    with pytest.raises(TypeError, match="must be a boolean"):
        script._configure_evaluation_operator_factor_cache(
            setup,
            enabled=1,
        )


def test_selected_arm_set_requires_known_unique_arm_identities() -> None:
    assert script._validate_selected_arm_set(
        [f" {_FIRST_ARM} ", _SECOND_ARM]
    ) == (_FIRST_ARM, _SECOND_ARM)

    with pytest.raises(ValueError, match="at least one selected arm"):
        script._validate_selected_arm_set([])
    with pytest.raises(ValueError, match="provided more than once"):
        script._validate_selected_arm_set([_FIRST_ARM, _FIRST_ARM])
    with pytest.raises(ValueError, match="Unknown selected MIB arm"):
        script._validate_selected_arm_set(["unknown"])


def test_feature_bank_content_identity_omits_per_file_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        script,
        "feature_bank_case_content_hash",
        lambda *_args, **_kwargs: {
            **_FEATURE_BANK_CONTENT_IDENTITY,
            "file_sha256": {"manifest.json": "e" * 64},
        },
    )

    assert script._mib_feature_bank_content_identity(
        SimpleNamespace(),
        task_id="gpt2_ioi",
    ) == _FEATURE_BANK_CONTENT_IDENTITY


def test_consumer_source_identity_records_current_clean_checkout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        script,
        "repository_localization_source_identity",
        lambda: (
            _CONSUMER_SOURCE_IDENTITY["commit"],
            _CONSUMER_SOURCE_IDENTITY["tree"],
            _CONSUMER_SOURCE_IDENTITY["mib_gitlink"],
        ),
    )

    assert script._mib_consumer_source_identity() == (
        _CONSUMER_SOURCE_IDENTITY
    )


def test_timing_devices_preserves_model_parallel_device_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        script,
        "tl_model_parallel_n_devices_for_feature_bank",
        lambda task_id, device: 3,
    )

    assert script._timing_devices("gpt2_ioi", "cpu", None) == "cpu"
    assert script._timing_devices("qwen2.5_ioi", "cuda:0", None) == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
    ]
    assert script._timing_devices("qwen2.5_ioi", "cuda:0", 1) == "cuda:0"


def test_main_writes_task_local_metrics_after_score_artifact(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_paths = {
        _FIRST_ARM: tmp_path / "first.pt",
        _SECOND_ARM: tmp_path / "second.pt",
    }
    for checkpoint_path in checkpoint_paths.values():
        checkpoint_path.write_bytes(b"checkpoint")
    selected_arms = [_FIRST_ARM, _SECOND_ARM]
    first_args = _args(
        tmp_path,
        [_checkpoint_spec(checkpoint_paths[_FIRST_ARM])],
        selected_arms=selected_arms,
    )
    second_args = _args(
        tmp_path,
        [
            _checkpoint_spec(
                checkpoint_paths[_SECOND_ARM],
                arm_name=_SECOND_ARM,
            )
        ],
        selected_arms=selected_arms,
    )
    current_args = {"value": first_args}
    manifest = SimpleNamespace(case_id="gpt2_ioi")
    store = SimpleNamespace(manifest=manifest)
    call_order: list[str] = []

    monkeypatch.setattr(script, "parse_args", lambda: current_args["value"])
    monkeypatch.setattr(script, "_resolve_task_id", lambda task_id: task_id)
    monkeypatch.setattr(script, "RuntimeTimingRecorder", _TimingRecorder)
    monkeypatch.setattr(
        script,
        "required_mib_eval_feature_bank_pools",
        lambda splits: ("test_support",),
    )

    def _select_case_stores(_layout, **kwargs):
        call_order.append("select")
        assert kwargs == {
            "benchmark": "mib",
            "case_ids": ["gpt2_ioi"],
            "required_pools": ("test_support",),
        }
        return {"gpt2_ioi": store}

    monkeypatch.setattr(script, "select_case_stores", _select_case_stores)
    monkeypatch.setattr(
        script,
        "validate_mib_localization_manifest",
        lambda observed: (
            call_order.append("validate_bank"),
            100,
        )[1],
    )
    content_identity_calls: list[str] = []

    def _feature_bank_content_identity(_layout, *, task_id):
        content_identity_calls.append(task_id)
        return dict(_FEATURE_BANK_CONTENT_IDENTITY)

    monkeypatch.setattr(
        script,
        "_mib_feature_bank_content_identity",
        _feature_bank_content_identity,
    )
    monkeypatch.setattr(
        script,
        "_mib_consumer_source_identity",
        lambda: dict(_CONSUMER_SOURCE_IDENTITY),
    )
    monkeypatch.setattr(
        script,
        "build_mib_task_validation_contexts",
        lambda *_args, **_kwargs: (
            call_order.append("load_context"),
            {LineGraphSplit.TEST: object()},
        )[1],
    )
    arm_by_path = {
        path.resolve(): arm_name
        for arm_name, path in checkpoint_paths.items()
    }

    def _load_checkpoint(path, *, device):
        del device
        arm_name = arm_by_path[path]
        call_order.append(f"load_checkpoint:{arm_name}")
        setup = SimpleNamespace(
            arm_name=arm_name,
            backend="dirgnn",
            model=SimpleNamespace(
                configure_eval_raw_operator_factor_cache=(
                    lambda *, enabled: call_order.append(
                        f"configure_cache:{arm_name}:{enabled}"
                    )
                ),
                configure_eval_feature_attention_observation=(
                    lambda *, enabled: call_order.append(
                        f"configure_observation:{arm_name}:{enabled}"
                    )
                ),
                eval_feature_attention_observation=(
                    lambda: (
                        call_order.append(f"read_observation:{arm_name}"),
                        {
                            "realized_chunk_count": 2,
                            "realized_item_count": 8,
                            "realized_bytes": 128,
                        },
                    )[1]
                ),
            ),
            feature_metadata=SimpleNamespace(
                to_metadata_dict=lambda: {
                    "representation_kind": "raw_component"
                }
            ),
            modular_selection=script._known_arm_selections()[arm_name],
        )
        return (
            {"log_post_hpo_promotion": {"arm_name": arm_name}},
            setup,
        )

    monkeypatch.setattr(
        script,
        "load_line_graph_backend_setup_from_checkpoint",
        _load_checkpoint,
    )

    def _bind_artifact(contexts, *, evaluation_path):
        del contexts
        arm_name = evaluation_path.parent.name
        call_order.append(f"bind_artifact:{arm_name}")
        return {
            LineGraphSplit.TEST: SimpleNamespace(
                artifact=None,
                evaluation_path=evaluation_path,
            )
        }

    monkeypatch.setattr(
        script,
        "build_mib_artifact_evaluation_contexts",
        _bind_artifact,
    )

    def _evaluate(setup, _store, *, split_contexts, **_kwargs):
        arm_name = setup.arm_name
        call_order.append(f"evaluate:{arm_name}")
        artifact_context = split_contexts[LineGraphSplit.TEST]
        artifact_path = (
            artifact_context.evaluation_path.parent
            / "evaluation"
            / "test"
            / "importances.json"
        )
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text("{}", encoding="utf-8")
        artifact_context.artifact = SimpleNamespace(
            path=artifact_path,
            sha256=script.sha256_file(artifact_path),
            num_edges=3,
        )
        _kwargs["runtime_timings"]["test"] = {
            "schema_version": 1,
            "stages": {},
        }
        return {"test": {"cpr": 0.6, "cmd": 0.2}}

    monkeypatch.setattr(script, "evaluate_line_graph_case_store", _evaluate)

    script.main()
    completion_path = (
        first_args.output_dir / "gpt2_ioi" / "evaluation_set.json"
    )
    assert not completion_path.exists()

    current_args["value"] = second_args
    script.main()

    assert content_identity_calls == ["gpt2_ioi"] * 4
    assert call_order == [
        "select",
        "validate_bank",
        "load_context",
        f"load_checkpoint:{_FIRST_ARM}",
        f"configure_cache:{_FIRST_ARM}:True",
        f"configure_observation:{_FIRST_ARM}:True",
        f"bind_artifact:{_FIRST_ARM}",
        f"evaluate:{_FIRST_ARM}",
        f"read_observation:{_FIRST_ARM}",
        "select",
        "validate_bank",
        "load_context",
        f"load_checkpoint:{_SECOND_ARM}",
        f"configure_cache:{_SECOND_ARM}:True",
        f"configure_observation:{_SECOND_ARM}:True",
        f"bind_artifact:{_SECOND_ARM}",
        f"evaluate:{_SECOND_ARM}",
        f"read_observation:{_SECOND_ARM}",
    ]
    for arm_name in (_FIRST_ARM, _SECOND_ARM):
        output_path = (
            first_args.output_dir
            / "gpt2_ioi"
            / arm_name
            / "evaluation.json"
        )
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        assert payload["task_id"] == "gpt2_ioi"
        assert payload["arm_name"] == arm_name
        assert payload["selected_arms"] == selected_arms
        assert payload["backend"] == "dirgnn"
        assert payload["localization_examples"] == 100
        assert (
            payload["feature_bank_content_identity"]
            == _FEATURE_BANK_CONTENT_IDENTITY
        )
        assert payload["consumer_source"] == _CONSUMER_SOURCE_IDENTITY
        assert payload["checkpoint_sha256"] == script.sha256_file(
            checkpoint_paths[arm_name]
        )
        assert payload["importances_sha256"] == script.sha256_file(
            Path(payload["importances_json"])
        )
        assert payload["num_edges"] == 3
        assert payload["metrics"] == {"cpr": 0.6, "cmd": 0.2}
        assert payload["runtime_timings"]["test"]["execution_observation"] == {
            "basis": "measured",
            "realized_chunk_count": 2,
            "realized_item_count": 8,
            "realized_bytes": 128,
            "peak_host_rss_bytes": None,
            "peak_cuda_allocated_bytes": None,
            "peak_cuda_reserved_bytes": None,
        }

    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    assert completion["status"] == "complete"
    assert completion["selected_arms"] == [_FIRST_ARM, _SECOND_ARM]
    assert completion["selected_arm_count"] == 2
    assert completion["completed_arm_count"] == 2
    assert completion["consumer_source"] == _CONSUMER_SOURCE_IDENTITY
    assert set(completion["evaluations"]) == {_FIRST_ARM, _SECOND_ARM}


def test_main_delegates_to_internal_task_callable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = object()
    observed: list[object] = []
    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(
        script,
        "run_mib_line_graph_task",
        observed.append,
    )

    script.main()

    assert observed == [args]


def test_main_rejects_checkpoint_outside_selected_arm_set_before_bank_access(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    args = _args(
        tmp_path,
        [_checkpoint_spec(checkpoint)],
        selected_arms=[_SECOND_ARM],
    )

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "_resolve_task_id", lambda task_id: task_id)
    monkeypatch.setattr(
        script,
        "select_case_stores",
        lambda *_args, **_kwargs: pytest.fail(
            "arm-set mismatch must fail before feature-bank access"
        ),
    )

    with pytest.raises(ValueError, match="selected final arm set"):
        script.main()


def test_main_rejects_existing_output_before_feature_bank_access(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    args = _args(tmp_path, [_checkpoint_spec(checkpoint)])
    output_path = (
        args.output_dir
        / "gpt2_ioi"
        / _FIRST_ARM
        / "evaluation.json"
    )
    output_path.parent.mkdir(parents=True)
    output_path.write_text("preserve", encoding="utf-8")

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "_resolve_task_id", lambda task_id: task_id)
    monkeypatch.setattr(
        script,
        "select_case_stores",
        lambda *_args, **_kwargs: pytest.fail(
            "existing outputs must fail before feature-bank access"
        ),
    )

    with pytest.raises(FileExistsError, match="does not overwrite"):
        script.main()

    assert output_path.read_text(encoding="utf-8") == "preserve"


def test_main_validates_localization_bank_before_checkpoint_load(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    args = _args(tmp_path, [_checkpoint_spec(checkpoint)])
    store = SimpleNamespace(manifest=SimpleNamespace())

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "_resolve_task_id", lambda task_id: task_id)
    monkeypatch.setattr(
        script,
        "required_mib_eval_feature_bank_pools",
        lambda _splits: ("test_support",),
    )
    monkeypatch.setattr(
        script,
        "select_case_stores",
        lambda *_args, **_kwargs: {"gpt2_ioi": store},
    )
    monkeypatch.setattr(
        script,
        "validate_mib_localization_manifest",
        lambda _manifest: (_ for _ in ()).throw(
            ValueError("localization contract drift")
        ),
    )
    monkeypatch.setattr(
        script,
        "load_line_graph_backend_setup_from_checkpoint",
        lambda *_args, **_kwargs: pytest.fail(
            "checkpoint must not load before bank validation"
        ),
    )

    with pytest.raises(ValueError, match="localization contract drift"):
        script.main()


def test_main_rejects_checkpoint_arm_mismatch_before_artifact_binding(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    args = _args(tmp_path, [_checkpoint_spec(checkpoint)])
    store = SimpleNamespace(manifest=SimpleNamespace())

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "_resolve_task_id", lambda task_id: task_id)
    monkeypatch.setattr(script, "RuntimeTimingRecorder", _TimingRecorder)
    monkeypatch.setattr(
        script,
        "required_mib_eval_feature_bank_pools",
        lambda _splits: ("test_support",),
    )
    monkeypatch.setattr(
        script,
        "select_case_stores",
        lambda *_args, **_kwargs: {"gpt2_ioi": store},
    )
    monkeypatch.setattr(
        script,
        "validate_mib_localization_manifest",
        lambda _manifest: 100,
    )
    monkeypatch.setattr(
        script,
        "_mib_feature_bank_content_identity",
        lambda *_args, **_kwargs: dict(_FEATURE_BANK_CONTENT_IDENTITY),
    )
    monkeypatch.setattr(
        script,
        "_mib_consumer_source_identity",
        lambda: dict(_CONSUMER_SOURCE_IDENTITY),
    )
    monkeypatch.setattr(
        script,
        "build_mib_task_validation_contexts",
        lambda *_args, **_kwargs: {LineGraphSplit.TEST: object()},
    )
    monkeypatch.setattr(
        script,
        "load_line_graph_backend_setup_from_checkpoint",
        lambda *_args, **_kwargs: (
            {},
            SimpleNamespace(
                modular_selection=script._known_arm_selections()[_SECOND_ARM],
            ),
        ),
    )
    monkeypatch.setattr(
        script,
        "build_mib_artifact_evaluation_contexts",
        lambda *_args, **_kwargs: pytest.fail(
            "arm mismatch must fail before artifact binding"
        ),
    )

    with pytest.raises(ValueError, match="maintained arm identity"):
        script.main()

    assert not (
        args.output_dir / "gpt2_ioi" / "evaluation_set.json"
    ).exists()


def test_main_rejects_missing_checkpoint(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = _args(
        tmp_path,
        [_checkpoint_spec(tmp_path / "missing.pt")],
    )
    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "_resolve_task_id", lambda task_id: task_id)

    with pytest.raises(FileNotFoundError, match="checkpoint does not exist"):
        script.main()


@pytest.mark.parametrize(
    ("changed_role", "expected_message"),
    [
        ("checkpoint", "checkpoint SHA-256"),
        ("importances", "importances SHA-256"),
    ],
)
def test_completed_arm_validation_rejects_changed_bound_artifact(
    tmp_path: Path,
    changed_role: str,
    expected_message: str,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    importances_path = tmp_path / "importances.json"
    importances_path.write_text("{}", encoding="utf-8")
    feature_bank_path = tmp_path / "feature-bank" / "mib" / "gpt2_ioi"
    output_path = tmp_path / "evaluation.json"
    payload = _completed_arm_payload(
        checkpoint_path=checkpoint_path,
        importances_path=importances_path,
        feature_bank_path=feature_bank_path,
        selected_arms=[_FIRST_ARM],
    )
    payload[f"{changed_role}_sha256"] = "0" * 64
    output_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=expected_message):
        script._validated_completed_arm_evaluation(
            output_path,
            task_id="gpt2_ioi",
            arm_name=_FIRST_ARM,
            selected_arms=[_FIRST_ARM],
            feature_bank_path=feature_bank_path,
            feature_bank_content_identity=_FEATURE_BANK_CONTENT_IDENTITY,
            consumer_source_identity=_CONSUMER_SOURCE_IDENTITY,
            localization_examples=100,
        )


@pytest.mark.parametrize(
    ("drift_field", "expected_message"),
    [
        ("selected_arms", "selected arm set"),
        ("feature_bank_content_identity", "feature-bank content"),
        ("consumer_source", "evaluator consumer source"),
        ("localization_examples", "localization count"),
    ],
)
def test_completed_arm_validation_rejects_incremental_contract_drift(
    tmp_path: Path,
    drift_field: str,
    expected_message: str,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    importances_path = tmp_path / "importances.json"
    importances_path.write_text("{}", encoding="utf-8")
    feature_bank_path = tmp_path / "feature-bank" / "mib" / "gpt2_ioi"
    payload = _completed_arm_payload(
        checkpoint_path=checkpoint_path,
        importances_path=importances_path,
        feature_bank_path=feature_bank_path,
        selected_arms=[_FIRST_ARM],
    )
    drift_values: dict[str, object] = {
        "selected_arms": [_FIRST_ARM, _SECOND_ARM],
        "feature_bank_content_identity": {
            "manifest_sha256": "c" * 64,
            "content_sha256": "d" * 64,
        },
        "consumer_source": {
            **_CONSUMER_SOURCE_IDENTITY,
            "tree": "f" * 40,
        },
        "localization_examples": 99,
    }
    payload[drift_field] = drift_values[drift_field]
    output_path = tmp_path / "evaluation.json"
    output_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=expected_message):
        script._validated_completed_arm_evaluation(
            output_path,
            task_id="gpt2_ioi",
            arm_name=_FIRST_ARM,
            selected_arms=[_FIRST_ARM],
            feature_bank_path=feature_bank_path,
            feature_bank_content_identity=_FEATURE_BANK_CONTENT_IDENTITY,
            consumer_source_identity=_CONSUMER_SOURCE_IDENTITY,
            localization_examples=100,
        )
