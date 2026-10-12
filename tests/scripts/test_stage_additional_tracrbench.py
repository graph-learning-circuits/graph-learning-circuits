from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from scripts import stage_additional_tracrbench as staging
from scripts.stage_additional_tracrbench import main

CASE_FILES = (
    "ll_model_510.pth",
    "ll_model_cfg_510.pkl",
    "meta_510.json",
)


def _write_bundled_artifacts(root: Path, case_ids: tuple[str, ...]) -> Path:
    for case_id in case_ids:
        case_dir = root / case_id
        case_dir.mkdir(parents=True)
        for name in CASE_FILES:
            (case_dir / name).write_bytes(f"{case_id}:{name}".encode())
    return root


def _stub_summary(monkeypatch) -> None:
    monkeypatch.setattr(
        staging,
        "summarize_additional_tracrbench_staging",
        lambda *, artifacts_root=None: {
            "n_ready": 0,
            "n_expected": 2,
            "inspected_artifacts_root": str(artifacts_root),
        },
    )


def _run(monkeypatch, argv: list[str]) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["stage_additional_tracrbench.py", *argv],
    )
    main()


def test_stages_requested_published_artifacts(tmp_path, monkeypatch, capsys):
    source = _write_bundled_artifacts(tmp_path / "bundled", ("132", "173", "180"))
    target = tmp_path / "staged"
    _stub_summary(monkeypatch)
    _run(
        monkeypatch,
        [
            "--artifacts-source",
            str(source),
            "--artifacts-dir",
            str(target),
            "--case-id",
            "132",
            "--case-id",
            "173",
        ],
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["requested_case_ids"] == ["132", "173"]
    assert payload["artifacts_source"] == str(source)
    assert payload["artifacts_dir"] == str(target)
    assert payload["inspected_artifacts_root"] == str(target)
    assert not any("module" in key for key in payload)
    for case_id in ("132", "173"):
        for name in CASE_FILES:
            staged_path = target / case_id / name
            assert staged_path.read_bytes() == f"{case_id}:{name}".encode()
    assert not (target / "180").exists()


def test_staging_payload_carries_no_external_dataset_identity(
    tmp_path, monkeypatch, capsys
):
    source = _write_bundled_artifacts(tmp_path / "bundled", ("132",))
    _stub_summary(monkeypatch)
    _run(
        monkeypatch,
        [
            "--artifacts-source",
            str(source),
            "--artifacts-dir",
            str(tmp_path / "staged"),
            "--case-id",
            "132",
        ],
    )
    payload = json.loads(capsys.readouterr().out)
    assert "repo_id" not in payload
    assert "revision" not in payload


def test_staging_depends_only_on_the_standard_library_and_the_project():
    tree = ast.parse(Path(staging.__file__).read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots == {
        "__future__",
        "argparse",
        "json",
        "shutil",
        "pathlib",
        "mi",
    }


def test_default_source_is_the_bundled_artifact_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(staging, "get_repo_root", lambda: tmp_path)
    assert (
        staging.default_artifacts_source()
        == tmp_path / "data" / "additional_tracrbench"
    )


def test_stages_every_case_when_no_case_id_is_given(tmp_path, monkeypatch, capsys):
    case_ids = staging.ADDITIONAL_TRACRBENCH_CASE_IDS
    source = _write_bundled_artifacts(tmp_path / "bundled", tuple(case_ids))
    target = tmp_path / "staged"
    _stub_summary(monkeypatch)
    monkeypatch.setattr(staging, "get_additional_tracrbench_dir", lambda: target)
    monkeypatch.setattr(staging, "default_artifacts_source", lambda: source)
    _run(monkeypatch, [])
    payload = json.loads(capsys.readouterr().out)
    assert payload["requested_case_ids"] == list(case_ids)
    assert sorted(item.name for item in target.iterdir()) == sorted(case_ids)


def test_missing_bundled_case_directory_is_reported(tmp_path, monkeypatch):
    source = _write_bundled_artifacts(tmp_path / "bundled", ("132",))
    _stub_summary(monkeypatch)
    with pytest.raises(FileNotFoundError, match="173"):
        _run(
            monkeypatch,
            [
                "--artifacts-source",
                str(source),
                "--artifacts-dir",
                str(tmp_path / "staged"),
                "--case-id",
                "173",
            ],
        )


def test_staging_onto_the_bundled_source_leaves_it_intact(
    tmp_path, monkeypatch, capsys
):
    source = _write_bundled_artifacts(tmp_path / "bundled", ("132",))
    _stub_summary(monkeypatch)
    _run(
        monkeypatch,
        [
            "--artifacts-source",
            str(source),
            "--artifacts-dir",
            str(source),
            "--case-id",
            "132",
        ],
    )
    capsys.readouterr()
    for name in CASE_FILES:
        assert (source / "132" / name).read_bytes() == f"132:{name}".encode()
