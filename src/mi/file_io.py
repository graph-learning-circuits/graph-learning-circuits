"""Hash files and write text and JSON files atomically."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path | str) -> str:
    """Return the SHA-256 hex digest of a file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write_text(
    path: Path | str,
    text: str,
) -> Path:
    """Write text to a temporary file in the same directory, then replace ``path`` with it."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            newline="\n",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(text)
        assert temp_path is not None
        os.replace(temp_path, destination)
    except BaseException:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise
    return destination


def atomic_write_json(
    path: Path | str,
    data: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    allow_nan: bool = True,
) -> Path:
    """Write JSON atomically."""
    text = json.dumps(
        data,
        indent=indent,
        sort_keys=sort_keys,
        allow_nan=allow_nan,
    )
    return atomic_write_text(path, text)
