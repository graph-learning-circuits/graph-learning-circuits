from __future__ import annotations

import os
import subprocess
import sys

from scripts.line_graph.feature_source import (
    argv_requests_runtime_feature_source,
    configure_runtime_feature_jax_platform,
    configure_runtime_feature_jax_platform_for_argv,
    normalize_feature_source,
)


def test_normalize_feature_source_rejects_unknown_value() -> None:
    try:
        normalize_feature_source("unknown")
    except ValueError as exc:
        assert "Unsupported feature source" in str(exc)
    else:
        raise AssertionError("Expected an unsupported feature source to raise.")


def test_configure_runtime_feature_jax_platform_defaults_to_cpu(monkeypatch) -> None:
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    resolved = configure_runtime_feature_jax_platform()

    assert resolved == "cpu"
    assert os.environ["JAX_PLATFORMS"] == "cpu"
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_configure_runtime_feature_jax_platform_respects_explicit_env(
    monkeypatch,
) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "gpu,cpu")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")

    resolved = configure_runtime_feature_jax_platform()

    assert resolved == "gpu,cpu"
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"


def test_runtime_feature_argv_detection_handles_split_and_equals_forms() -> None:
    assert argv_requests_runtime_feature_source(
        ["worker", "--feature-source", "runtime"]
    )
    assert argv_requests_runtime_feature_source(
        ["worker", "--feature-source=runtime"]
    )
    assert not argv_requests_runtime_feature_source(
        ["worker", "--feature-source", "feature_bank"]
    )
    assert not argv_requests_runtime_feature_source(["worker"])
    assert argv_requests_runtime_feature_source(
        ["worker"],
        default_feature_source="runtime",
    )


def test_configure_runtime_feature_jax_platform_for_argv_is_scoped(
    monkeypatch,
) -> None:
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    resolved = configure_runtime_feature_jax_platform_for_argv(
        ["worker", "--feature-source", "feature_bank"]
    )

    assert resolved == ""
    assert "JAX_PLATFORMS" not in os.environ
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ

    resolved = configure_runtime_feature_jax_platform_for_argv(
        ["worker", "--feature-source", "runtime"]
    )

    assert resolved == "cpu"
    assert os.environ["JAX_PLATFORMS"] == "cpu"
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_configure_runtime_feature_jax_platform_for_argv_honors_default_runtime(
    monkeypatch,
) -> None:
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    resolved = configure_runtime_feature_jax_platform_for_argv(
        ["worker"],
        default_feature_source="runtime",
    )

    assert resolved == "cpu"
    assert os.environ["JAX_PLATFORMS"] == "cpu"
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_line_graph_entrypoint_import_scopes_jax_platform_to_runtime_arg() -> None:
    env = os.environ.copy()
    env.pop("JAX_PLATFORMS", None)
    env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
    code = (
        "import os, sys\n"
        "sys.argv = ['worker', '--feature-source', 'feature_bank']\n"
        "import scripts.line_graph.line_graph_grid_search\n"
        "print(os.environ.get('JAX_PLATFORMS', ''))\n"
        "print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', ''))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == ["", ""]

    code = (
        "import os, sys\n"
        "sys.argv = ['worker', '--feature-source', 'runtime']\n"
        "import scripts.line_graph.line_graph_grid_search\n"
        "print(os.environ.get('JAX_PLATFORMS', ''))\n"
        "print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', ''))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == ["cpu", "false"]

    code = (
        "import os, sys\n"
        "sys.argv = ['worker']\n"
        "import scripts.line_graph.line_graph_grid_search\n"
        "print(os.environ.get('JAX_PLATFORMS', ''))\n"
        "print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', ''))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == ["cpu", "false"]
