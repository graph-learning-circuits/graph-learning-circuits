from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import pytest
from mi.file_io import atomic_write_json, atomic_write_text, sha256_file


def test_atomic_write_text_replaces_destination(tmp_path):
    path = tmp_path / "payload.json"

    atomic_write_text(path, '{"a": 1}\n')
    atomic_write_text(path, '{"a": 2}\n')

    assert path.read_text(encoding="utf-8") == '{"a": 2}\n'
    assert list(tmp_path.glob(".*.tmp")) == []


def test_atomic_write_json_replaces_destination(tmp_path):
    path = tmp_path / "payload.json"

    atomic_write_json(path, {"stale": True})
    atomic_write_json(path, {"payload": [1, 2, 3]}, sort_keys=True)

    assert path.read_bytes() == b'{\n  "payload": [\n    1,\n    2,\n    3\n  ]\n}'
    assert list(tmp_path.glob(".*.tmp")) == []


def test_atomic_write_json_uses_script_helper_byte_contract(tmp_path):
    path = tmp_path / "payload.json"

    atomic_write_json(path, {"z": 1, "a": [True, None]})

    assert path.read_bytes() == (
        b'{\n'
        b'  "z": 1,\n'
        b'  "a": [\n'
        b"    true,\n"
        b"    null\n"
        b"  ]\n"
        b"}"
    )


def test_atomic_write_text_removes_temp_file_when_write_fails(tmp_path, monkeypatch):
    destination = tmp_path / "payload.txt"
    destination.write_text("original", encoding="utf-8")
    created_paths: list[Path] = []
    real_named_temporary_file = tempfile.NamedTemporaryFile

    class FailingTempFile:
        def __init__(self, *args, **kwargs):
            self._context = real_named_temporary_file(*args, **kwargs)
            self._handle = None

        def __enter__(self):
            self._handle = self._context.__enter__()
            created_paths.append(Path(self._handle.name))
            return self

        def __exit__(self, exc_type, exc, traceback):
            return self._context.__exit__(exc_type, exc, traceback)

        @property
        def name(self) -> str:
            return self._handle.name

        def write(self, text: str) -> None:
            self._handle.write(text[:1])
            raise OSError("simulated write failure")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", FailingTempFile)

    with pytest.raises(OSError, match="simulated write failure"):
        atomic_write_text(destination, "replacement")

    assert destination.read_text(encoding="utf-8") == "original"
    assert created_paths
    assert all(not path.exists() for path in created_paths)
    assert list(tmp_path.glob(".*.tmp")) == []


def test_sha256_file_hashes_file_contents(tmp_path):
    path = tmp_path / "payload.bin"
    payload = b"abc" * 4096
    path.write_bytes(payload)

    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()
