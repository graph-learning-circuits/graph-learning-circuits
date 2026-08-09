"""Feature-source identifiers shared by the line-graph entry points."""

from __future__ import annotations

import os
from collections.abc import Sequence


FEATURE_SOURCE_FEATURE_BANK = "feature_bank"
FEATURE_SOURCE_RUNTIME = "runtime"
FEATURE_SOURCE_CHOICES = (
    FEATURE_SOURCE_FEATURE_BANK,
    FEATURE_SOURCE_RUNTIME,
)


def normalize_feature_source(value: str) -> str:
    """Return one supported feature-source identifier."""
    resolved = str(value).strip() or FEATURE_SOURCE_FEATURE_BANK
    if resolved not in FEATURE_SOURCE_CHOICES:
        raise ValueError(
            f"Unsupported feature source {value!r}; expected one of {FEATURE_SOURCE_CHOICES}."
        )
    return resolved


def configure_runtime_feature_jax_platform(
    *,
    default_platforms: str = "cpu",
) -> str:
    """Keep runtime feature materialization from claiming the PyTorch training GPU.

    InterpBench and Tracr imports can initialize JAX/XLA before the worker knows
    which feature source will be used. Line-graph runtime features are normally
    materialized on CPU while the graph learner trains on CUDA, so the safe
    default for these entrypoints is to keep JAX on CPU unless the caller has
    explicitly chosen a platform.
    """
    if "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ:
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if "JAX_PLATFORMS" not in os.environ and str(default_platforms).strip():
        os.environ["JAX_PLATFORMS"] = str(default_platforms).strip()
    return os.environ.get("JAX_PLATFORMS", "")


def argv_requests_runtime_feature_source(
    argv: Sequence[str],
    *,
    default_feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
) -> bool:
    """Return whether argv resolves to runtime feature materialization."""
    args = [str(arg) for arg in argv]
    for index, arg in enumerate(args):
        if arg == "--feature-source":
            return index + 1 < len(args) and args[index + 1] == FEATURE_SOURCE_RUNTIME
        if arg.startswith("--feature-source="):
            return arg.split("=", 1)[1] == FEATURE_SOURCE_RUNTIME
    return normalize_feature_source(default_feature_source) == FEATURE_SOURCE_RUNTIME


def configure_runtime_feature_jax_platform_for_argv(
    argv: Sequence[str],
    *,
    default_feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    default_platforms: str = "cpu",
) -> str:
    """Apply the runtime JAX platform default only for runtime-feature commands."""
    if not argv_requests_runtime_feature_source(
        argv,
        default_feature_source=default_feature_source,
    ):
        return os.environ.get("JAX_PLATFORMS", "")
    return configure_runtime_feature_jax_platform(default_platforms=default_platforms)


__all__ = [
    "FEATURE_SOURCE_CHOICES",
    "FEATURE_SOURCE_FEATURE_BANK",
    "FEATURE_SOURCE_RUNTIME",
    "argv_requests_runtime_feature_source",
    "configure_runtime_feature_jax_platform",
    "configure_runtime_feature_jax_platform_for_argv",
    "normalize_feature_source",
]
