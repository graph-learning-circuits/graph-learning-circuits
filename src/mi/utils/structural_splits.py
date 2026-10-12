"""Paths and result names of the evaluation split."""

from __future__ import annotations

import json
import re
from pathlib import Path

from mi.utils.paths import get_repo_root

DEFAULT_STRUCTURAL_SPLIT_NAME = "split_b"
DEFAULT_HELDOUT_SET_NAME = "heldout_split_b"


def check_structural_split_name(name: str) -> str:
    """Return ``name``, or raise ValueError if it is not the evaluation split."""
    if name != DEFAULT_STRUCTURAL_SPLIT_NAME:
        raise ValueError(
            f"Unknown split {name!r}. Expected {DEFAULT_STRUCTURAL_SPLIT_NAME!r}."
        )
    return name


def structural_split_paths(name: str | None = None) -> tuple[Path, Path]:
    """Return the paths of the split specification and the split record."""
    check_structural_split_name(DEFAULT_STRUCTURAL_SPLIT_NAME if name is None else name)
    directory = get_repo_root() / "config" / "splits" / DEFAULT_STRUCTURAL_SPLIT_NAME
    return directory / "spec.json", directory / "record.json"


def structural_split_record_identity(name: str | None = None) -> str:
    """Return the SHA-256 identifier stored in the split record."""
    _, record_path = structural_split_paths(name)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    identity = record.get("split_identity_sha256") if isinstance(record, dict) else None
    if not isinstance(identity, str) or re.fullmatch(r"[0-9a-f]{64}", identity) is None:
        raise ValueError(
            "Expected the split record to contain a valid split_identity_sha256."
        )
    return identity


def select_structural_split(name: str) -> str:
    """Check the split name and that its specification file exists."""
    resolved = check_structural_split_name(name)
    spec_path, _ = structural_split_paths(resolved)
    if not spec_path.is_file():
        raise FileNotFoundError(f"No split specification found at {spec_path}.")
    return resolved


def active_structural_split_name() -> str:
    """Return the name of the evaluation split."""
    return DEFAULT_STRUCTURAL_SPLIT_NAME


def heldout_set_name(split_name: str | None = None) -> str:
    """Return the held-out set name used in result records."""
    check_structural_split_name(
        DEFAULT_STRUCTURAL_SPLIT_NAME if split_name is None else split_name
    )
    return DEFAULT_HELDOUT_SET_NAME


def split_run_id(run_id: str, split_name: str | None = None) -> str:
    """Insert the split name after the phase prefix of ``run_id``, which ends at the first hyphen."""
    resolved = check_structural_split_name(
        DEFAULT_STRUCTURAL_SPLIT_NAME if split_name is None else split_name
    )
    phase, separator, rest = str(run_id).partition("-")
    return f"{phase}-{resolved}-{rest}" if separator else f"{phase}-{resolved}"
