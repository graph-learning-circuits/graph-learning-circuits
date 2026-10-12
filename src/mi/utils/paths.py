"""Return the data, cache, output, and result directories and create them if needed."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

DATA_ROOT_ENV_VAR = "MI_DATA_ROOT"
OUTPUT_ROOT_ENV_VAR = "MI_OUTPUT_ROOT"
RESULT_ROOT_ENV_VAR = "MI_RESULT_ROOT"
CACHE_ROOT_ENV_VAR = "MI_CACHE_ROOT"


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _configured_directory(variable: str) -> Path | None:
    value = os.environ.get(variable, "").strip()
    return Path(value).expanduser().resolve() if value else None


def _create_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def get_data_dir() -> Path:
    """Return ``MI_DATA_ROOT``, or ``.local-data/mi`` in the repository."""
    return _create_directory(
        _configured_directory(DATA_ROOT_ENV_VAR)
        or get_repo_root() / ".local-data" / "mi"
    )


def get_interpbench_dir() -> Path:
    return _create_directory(get_data_dir() / "interpbench")


def get_additional_tracrbench_dir() -> Path:
    return _create_directory(get_data_dir() / "additional_tracrbench")


def get_cache_dir() -> Path:
    """Return ``MI_CACHE_ROOT``, or ``cache`` in the data directory."""
    return _create_directory(
        _configured_directory(CACHE_ROOT_ENV_VAR) or get_data_dir() / "cache"
    )


def get_output_dir() -> Path:
    """Return ``MI_OUTPUT_ROOT``, or ``output`` in the data directory."""
    return _create_directory(
        _configured_directory(OUTPUT_ROOT_ENV_VAR) or get_data_dir() / "output"
    )


def get_result_dir() -> Path:
    """Return ``MI_RESULT_ROOT``, or the output directory."""
    return _create_directory(
        _configured_directory(RESULT_ROOT_ENV_VAR) or get_output_dir()
    )


def ensure_output_dir_allowed(
    path: str | Path,
    *,
    surface: str,
    allow_env_var: str = "MI_ALLOW_HOME_OUTPUT_DIR",
) -> Path:
    """Return the resolved output path.

    Raises ValueError if ``MI_DATA_ROOT`` is set and the path is under the home directory.
    Paths under ``MI_OUTPUT_ROOT`` are always allowed.
    Setting the variable named by ``allow_env_var`` allows any path.
    """
    output_path = Path(path).expanduser().resolve()
    output_root = _configured_directory(OUTPUT_ROOT_ENV_VAR)
    if output_root is not None and output_path.is_relative_to(output_root):
        return output_path
    if (
        _configured_directory(DATA_ROOT_ENV_VAR) is None
        or os.environ.get(allow_env_var, "").strip().lower()
        in {"1", "true", "yes", "on"}
        or not output_path.is_relative_to(Path.home().resolve())
    ):
        return output_path
    raise ValueError(
        f"{surface} output directory is under the home directory while "
        f"MI_DATA_ROOT is set. Use a path under {get_output_dir()}, or set "
        f"{allow_env_var}=1 to allow it."
    )
