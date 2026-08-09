"""Portable file I/O helpers shared by artifact contracts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


def sha256_file(
    path: Path | str,
    *,
    chunk_bytes: int = 1 << 20,
) -> str:
    """Return the SHA256 digest for one file without loading it all at once."""
    resolved_path = Path(path)
    digest = hashlib.sha256()
    with resolved_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(
    path: Path | str,
    text: str,
) -> Path:
    """Atomically write text by replacing the destination after a temp write."""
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
    """Atomically write JSON using the canonical text-write helper."""
    text = json.dumps(
        data,
        indent=indent,
        sort_keys=sort_keys,
        allow_nan=allow_nan,
    )
    return atomic_write_text(path, text)


__all__ = ["atomic_write_json", "atomic_write_text", "sha256_file"]
