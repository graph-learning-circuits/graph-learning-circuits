from __future__ import annotations

import json

from scripts import create_artifact_lock
from scripts import verify_artifact_lock


def test_create_and_verify_artifact_lock_cli(tmp_path, monkeypatch, capsys):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    output = tmp_path / "locks" / "demo.lock.json"

    monkeypatch.setattr(
        "sys.argv",
        [
            "create_artifact_lock.py",
            "--root",
            str(root),
            "--artifact-set",
            "demo",
            "--metadata",
            "benchmark=interpbench",
            "--output",
            str(output),
        ],
    )

    create_artifact_lock.main()

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["artifact_set"] == "demo"
    assert payload["metadata"] == {"benchmark": "interpbench"}
    assert payload["files"][0]["path"] == "summary.json"
    assert str(root) not in json.dumps(payload)

    monkeypatch.setattr(
        "sys.argv",
        [
            "verify_artifact_lock.py",
            str(output),
            "--root",
            str(root),
        ],
    )

    verify_artifact_lock.main()

    captured = capsys.readouterr()
    assert "Wrote artifact lock" in captured.out
    assert "Verified artifact lock" in captured.out


def test_verify_artifact_lock_strict_ignores_relative_lock_path(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    lock_path = root / "artifact_lock.json"

    monkeypatch.setattr(
        "sys.argv",
        [
            "create_artifact_lock.py",
            "--root",
            str(root),
            "--artifact-set",
            "demo",
            "--output",
            str(lock_path),
        ],
    )
    create_artifact_lock.main()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "verify_artifact_lock.py",
            "archive/artifact_lock.json",
            "--strict",
        ],
    )

    verify_artifact_lock.main()


def test_create_artifact_lock_allows_output_outside_root(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    output = tmp_path / "tracked-lock.json"

    monkeypatch.setattr(
        "sys.argv",
        [
            "create_artifact_lock.py",
            "--root",
            str(root),
            "--artifact-set",
            "demo",
            "--output",
            str(output),
        ],
    )

    create_artifact_lock.main()

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert [entry["path"] for entry in payload["files"]] == ["summary.json"]


def test_create_artifact_lock_resolves_relative_output_before_excluding(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    (root / "locks").mkdir()
    (root / "locks" / "demo.lock.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        "sys.argv",
        [
            "create_artifact_lock.py",
            "--root",
            str(root),
            "--artifact-set",
            "demo",
            "--output",
            "locks/demo.lock.json",
        ],
    )

    create_artifact_lock.main()

    payload = json.loads(
        (tmp_path / "locks" / "demo.lock.json").read_text(encoding="utf-8")
    )
    assert [entry["path"] for entry in payload["files"]] == [
        "locks/demo.lock.json",
        "summary.json",
    ]
