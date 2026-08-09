from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.line_graph import precompute_mib_feature_bank as script


def test_configure_memory_profile_leaves_unspecified_environment_unchanged() -> None:
    with patch.dict("os.environ", {}, clear=True):
        script._configure_memory_profile(None)
        assert "MI_MEMORY_PROFILE" not in os.environ


def test_configure_memory_profile_applies_explicit_value() -> None:
    with patch.dict("os.environ", {}, clear=True):
        script._configure_memory_profile(False)
        assert os.environ["MI_MEMORY_PROFILE"] == "0"
        script._configure_memory_profile(True)
        assert os.environ["MI_MEMORY_PROFILE"] == "1"


def test_parse_args_defaults_complete_roles_off_and_accepts_flag(
    monkeypatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["precompute_mib_feature_bank.py"])
    assert script.parse_args().complete_component_roles is False

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "precompute_mib_feature_bank.py",
            "--complete-component-roles",
        ],
    )
    assert script.parse_args().complete_component_roles is True


def test_main_defaults_to_quick_tasks_and_resolves_model_parallelism(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    args = SimpleNamespace(
        task_ids=None,
        output_dir=Path(tmp_path),
        device="cuda:0",
        n_devices=None,
        batch_size=8,
        complete_component_roles=False,
        memory_profile=False,
    )
    calls: list[tuple[str, dict[str, object]]] = []
    resource_calls: list[tuple[str, str]] = []

    def _resource_count(task_id: str, device: str) -> int:
        resource_calls.append((task_id, device))
        return 2 if task_id == "qwen2.5_ioi" else 1

    def _materialize(task_id: str, **kwargs):
        calls.append((task_id, kwargs))
        return SimpleNamespace(
            benchmark="mib",
            case_id=task_id,
            graph=SimpleNamespace(num_nodes=2, num_edges=3),
            shards=(SimpleNamespace(example_count=4),),
        )

    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(
        script,
        "list_quick_mib_task_ids",
        lambda: ["interpbench_ioi", "qwen2.5_ioi"],
    )
    monkeypatch.setattr(
        script,
        "tl_model_parallel_n_devices_for_feature_bank",
        _resource_count,
    )
    monkeypatch.setattr(
        script,
        "materialize_mib_task_feature_bank",
        _materialize,
    )

    script.main()

    assert resource_calls == [
        ("interpbench_ioi", "cuda:0"),
        ("qwen2.5_ioi", "cuda:0"),
    ]
    assert [task_id for task_id, _kwargs in calls] == [
        "interpbench_ioi",
        "qwen2.5_ioi",
    ]
    assert calls[0][1] == {
        "layout": calls[0][1]["layout"],
        "batch_size": 8,
        "device": "cuda:0",
        "n_devices": 1,
        "require_complete_component_roles": False,
    }
    assert calls[1][1] == {
        "layout": calls[1][1]["layout"],
        "batch_size": 8,
        "device": "cuda:0",
        "n_devices": 2,
        "require_complete_component_roles": False,
    }
    assert "Materialized mib/interpbench_ioi" in capsys.readouterr().out


def test_main_honors_explicit_tasks_and_device_count(
    tmp_path,
    monkeypatch,
) -> None:
    args = SimpleNamespace(
        task_ids=["gpt2_ioi"],
        output_dir=Path(tmp_path),
        device="cpu",
        n_devices=3,
        batch_size=2,
        complete_component_roles=True,
        memory_profile=None,
    )
    calls: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(
        script,
        "list_quick_mib_task_ids",
        lambda: (_ for _ in ()).throw(
            AssertionError("explicit task IDs must bypass quick-task discovery")
        ),
    )
    monkeypatch.setattr(
        script,
        "tl_model_parallel_n_devices_for_feature_bank",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("explicit n_devices must bypass resource inference")
        ),
    )
    monkeypatch.setattr(
        script,
        "materialize_mib_task_feature_bank",
        lambda task_id, **kwargs: (
            calls.append((task_id, kwargs)),
            SimpleNamespace(
                benchmark="mib",
                case_id=task_id,
                graph=SimpleNamespace(num_nodes=1, num_edges=1),
                shards=(SimpleNamespace(example_count=17),),
            ),
        )[1],
    )

    script.main()

    assert calls == [
        (
            "gpt2_ioi",
            {
                "layout": calls[0][1]["layout"],
                "batch_size": 2,
                "device": "cpu",
                "n_devices": 3,
                "require_complete_component_roles": True,
            },
        )
    ]
