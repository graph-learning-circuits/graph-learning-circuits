"""Where inputs, results, caches, and scratch live, without hardcoding a machine.

Four roots are configured independently, through ``MI_DATA_ROOT``,
``MI_OUTPUT_ROOT``, ``MI_CACHE_ROOT``, and ``MI_SCRATCH_ROOT``.
Separating them matters where the filesystem holding results is not the one
that should hold a redownloadable cache or a job's scratch.

Unset roots fall back under the repository checkout, which suits tests and
suits nothing that writes at scale.
An accessor that names a directory to write into creates it.
"""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

DEFAULT_LOCAL_DATA_ROOT = ".local-data"
DEFAULT_LOCAL_DATA_SUBDIR = "mi"
DATA_ROOT_ENV_VAR = "MI_DATA_ROOT"
LEGACY_DATA_ROOT_ENV_VAR = "DATA_ROOT"
OUTPUT_ROOT_ENV_VAR = "MI_OUTPUT_ROOT"
CACHE_ROOT_ENV_VAR = "MI_CACHE_ROOT"
SCRATCH_ROOT_ENV_VAR = "MI_SCRATCH_ROOT"


REPO_ROOT_SENTINELS: tuple[str, ...] = (".data_dir", ".git", ".gitmodules")
"""Files that mark the repository root, in the order they are checked.

``.data_dir`` and ``.git`` identify a checkout. ``.gitmodules`` covers the
released archive, which ships submodule pointers rather than submodule content
and carries neither of the other two, so an extracted archive still resolves.
"""


def _find_repo_root(start: Path | None = None) -> Path:
    """Find the repository root by looking for repo sentinel files."""
    current = (Path(__file__) if start is None else Path(start)).resolve()
    for parent in [current] + list(current.parents):
        for sentinel in REPO_ROOT_SENTINELS:
            if (parent / sentinel).exists():
                return parent
    raise FileNotFoundError(
        "Could not find repository root (none of "
        f"{', '.join(REPO_ROOT_SENTINELS)} found)"
    )


@lru_cache(maxsize=1)
def get_repo_root() -> Path:
    return _find_repo_root()


@lru_cache(maxsize=1)
def get_data_dir() -> Path:
    """Return the staged-input root, creating it if it does not exist.

    ``MI_DATA_ROOT`` is checked first, then ``DATA_ROOT``, then a ``.data_dir``
    file at the repository root.
    With none of them set this resolves inside the checkout, at
    ``.local-data/mi``.
    """
    data_dir = _configured_data_dir() or _repo_local_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def _configured_data_dir() -> Path | None:
    """Return an explicitly configured data root, if present."""
    for variable in (DATA_ROOT_ENV_VAR, LEGACY_DATA_ROOT_ENV_VAR):
        raw_path = os.environ.get(variable, "").strip()
        if raw_path:
            return Path(raw_path).expanduser().resolve()
    data_dir_file = get_repo_root() / ".data_dir"
    if not data_dir_file.exists():
        return None
    raw_path = data_dir_file.read_text(encoding="utf-8").strip()
    if not raw_path:
        return None
    return Path(raw_path).expanduser().resolve()


def has_explicit_data_dir() -> bool:
    """Return whether an environment variable or ``.data_dir`` sets the data root."""
    return _configured_data_dir() is not None


def _repo_local_data_dir() -> Path:
    return (get_repo_root() / DEFAULT_LOCAL_DATA_ROOT / DEFAULT_LOCAL_DATA_SUBDIR).resolve()


def get_hf_cache_dir() -> Path:
    """Return the Hugging Face cache root, creating it if it does not exist.

    ``HF_HOME`` wins outright, then ``MI_CACHE_ROOT``, then the parent of an
    explicitly configured data root.
    With none of them set this falls back to ``~/.cache/huggingface`` rather
    than the checkout, since downloaded model weights would otherwise
    accumulate inside the repository.
    """
    configured_hf_home = os.environ.get("HF_HOME")
    if configured_hf_home:
        hf_cache = Path(configured_hf_home).expanduser().resolve()
    elif configured_cache_root := os.environ.get(CACHE_ROOT_ENV_VAR, "").strip():
        hf_cache = Path(configured_cache_root).expanduser().resolve() / "huggingface"
    elif (configured_data_dir := _configured_data_dir()) is not None:
        hf_cache = configured_data_dir.parent / ".cache" / "huggingface"
    else:
        hf_cache = Path.home() / ".cache" / "huggingface"
    hf_cache.mkdir(parents=True, exist_ok=True)
    return hf_cache


def get_interpbench_dir() -> Path:
    interpbench_dir = get_data_dir() / "interpbench"
    interpbench_dir.mkdir(parents=True, exist_ok=True)
    return interpbench_dir


def get_additional_tracrbench_dir() -> Path:
    additional_dir = get_data_dir() / "additional_tracrbench"
    additional_dir.mkdir(parents=True, exist_ok=True)
    return additional_dir


def get_additional_tracrbench_cases_dir() -> Path:
    """Return where generated ``case_<id>.py`` modules are staged.

    Loading them from outside the checkout is what keeps the vendored
    InterpBench submodule unmodified.
    """
    cases_dir = get_data_dir() / "additional_tracrbench_cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    return cases_dir


def get_additional_tracrbench_validation_manifest_path() -> Path:
    """Get the AdditionalTracrBench artifact-only validation manifest path."""
    return get_data_dir() / "additional_tracrbench_validation.json"


def get_additional_tracrbench_canonical_validation_manifest_path() -> Path:
    """Return the full-coverage validation manifest path, beside the partial one."""
    maintained_manifest_path = get_additional_tracrbench_validation_manifest_path()
    suffix = maintained_manifest_path.suffix
    canonical_name = (
        f"{maintained_manifest_path.stem}_canonical{suffix}"
        if suffix
        else f"{maintained_manifest_path.name}_canonical"
    )
    return maintained_manifest_path.with_name(canonical_name)


def get_tracrbench_dir() -> Path:
    return get_repo_root() / "submodules" / "tracrbench"


def get_models_dir() -> Path:
    models_dir = get_data_dir() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def get_cache_dir() -> Path:
    """Return the cache root, which ``MI_CACHE_ROOT`` may place on its own filesystem.

    Its contents are reusable across runs but always rebuildable, unlike the
    output root.
    """
    configured_root = os.environ.get(CACHE_ROOT_ENV_VAR, "").strip()
    cache_dir = (
        Path(configured_root).expanduser().resolve()
        if configured_root
        else get_data_dir() / "cache"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_output_dir() -> Path:
    """Return the result root, which ``MI_OUTPUT_ROOT`` may place on its own filesystem.

    Checkpoints and metrics land here, and losing it means rerunning the work.
    """
    configured_root = os.environ.get(OUTPUT_ROOT_ENV_VAR, "").strip()
    output_dir = (
        Path(configured_root).expanduser().resolve()
        if configured_root
        else get_data_dir() / "output"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_scratch_dir() -> Path:
    """Return the scratch root, whose contents no run may depend on afterwards."""
    configured_root = os.environ.get(SCRATCH_ROOT_ENV_VAR, "").strip()
    scratch_dir = (
        Path(configured_root).expanduser().resolve()
        if configured_root
        else get_data_dir() / "scratch"
    )
    scratch_dir.mkdir(parents=True, exist_ok=True)
    return scratch_dir


def ensure_output_dir_allowed(
    path: str | Path,
    *,
    surface: str,
    allow_env_var: str = "MI_ALLOW_HOME_OUTPUT_DIR",
) -> Path:
    """Reject accidental home-directory outputs when a shared data root is configured."""
    output_path = Path(path).expanduser().resolve()
    configured_output = os.environ.get(OUTPUT_ROOT_ENV_VAR, "").strip()
    if configured_output:
        output_root = Path(configured_output).expanduser().resolve()
        try:
            output_path.relative_to(output_root)
        except ValueError:
            pass
        else:
            return output_path
    if not has_explicit_data_dir():
        return output_path
    allow_value = os.environ.get(allow_env_var, "").strip().lower()
    if allow_value in {"1", "true", "yes", "on"}:
        return output_path
    try:
        output_path.relative_to(Path.home().resolve())
    except ValueError:
        return output_path
    raise ValueError(
        f"{surface} output directory resolves under the home directory while "
        f"an external data root is configured. Use a path under {get_output_dir()} or set "
        f"{allow_env_var}=1 for a deliberate lightweight run."
    )


def ensure_hf_env_vars() -> None:
    """Point ``HF_HOME`` and ``HF_HUB_CACHE`` at the resolved cache root.

    Both are set with ``setdefault``, so a value already in the environment
    stands.
    """
    hf_cache = get_hf_cache_dir()
    os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_cache / "hub"))
