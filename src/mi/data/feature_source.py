"""Choose whether GCL reads features from a feature bank or computes them at run time."""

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
    """Return the feature source named by ``value``, or ``"feature_bank"`` if it is empty."""
    resolved = str(value).strip() or FEATURE_SOURCE_FEATURE_BANK
    if resolved not in FEATURE_SOURCE_CHOICES:
        raise ValueError(
            f"Unsupported feature source {value!r}. Expected one of {FEATURE_SOURCE_CHOICES}."
        )
    return resolved


def configure_runtime_feature_jax_platform(
    *,
    default_platforms: str = "cpu",
) -> str:
    """Set ``JAX_PLATFORMS`` to ``default_platforms`` and disable JAX memory preallocation.

    Environment variables that are already set take precedence.
    Call this before importing InterpBench, which can initialize JAX.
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
    """Return whether ``argv`` selects the runtime feature source."""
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
    """Apply the JAX settings only if ``argv`` selects the runtime feature source."""
    if not argv_requests_runtime_feature_source(
        argv,
        default_feature_source=default_feature_source,
    ):
        return os.environ.get("JAX_PLATFORMS", "")
    return configure_runtime_feature_jax_platform(default_platforms=default_platforms)
