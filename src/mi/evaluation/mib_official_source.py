"""Load the pinned MIB submodule."""

from __future__ import annotations

import sys
from pathlib import Path

from mi.utils.paths import get_repo_root

MIB_UPSTREAM_COMMIT = "b759df34433c9e31043ba9e02908ce0bf20e894f"
MIB_EAP_COMMIT = "7af394a5662de8b23ad6154716a0cd3993d447a3"


def canonical_mib_root() -> Path:
    """Return the initialized MIB submodule directory."""
    root = get_repo_root() / "submodules" / "mib"
    required = (
        root / "run_attribution.py",
        root / "run_evaluation.py",
        root / "MIB_circuit_track" / "dataset.py",
        root / "EAP-IG" / "src" / "eap" / "attribute.py",
    )
    missing = [
        path.relative_to(root).as_posix() for path in required if not path.is_file()
    ]
    if missing:
        raise RuntimeError(
            f"The MIB submodule is not fully initialized. Missing files: {missing}."
        )
    return root


def canonical_mib_python_paths() -> tuple[Path, Path]:
    """Return EAP and MIB import directories in order."""
    root = canonical_mib_root()
    return root / "EAP-IG" / "src", root


def add_canonical_mib_to_path() -> tuple[Path, Path]:
    """Prepend the pinned MIB import directories to sys.path."""
    paths = canonical_mib_python_paths()
    for path in reversed(paths):
        resolved = str(path.resolve())
        if resolved in sys.path:
            sys.path.remove(resolved)
        sys.path.insert(0, resolved)
    return paths


def official_mib_source_identity() -> dict[str, str]:
    """Return the pinned MIB and EAP Git revisions."""
    return {
        "mib_upstream_commit": MIB_UPSTREAM_COMMIT,
        "mib_eap_commit": MIB_EAP_COMMIT,
    }
