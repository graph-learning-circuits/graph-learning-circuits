from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from scripts.line_graph import stage_additional_tracrbench_artifacts as staging
from scripts.line_graph.stage_additional_tracrbench_artifacts import main

CASE_FILES = (
    "ll_model_510.pth",
    "ll_model_cfg_510.pkl",
    "edges.pkl",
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
        lambda: {"n_ready": 0, "n_expected": 2},
    )


def _run(monkeypatch, argv: list[str]) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["stage_additional_tracrbench_artifacts.py", *argv],
    )
    main()


def test_stages_requested_cases_from_bundled_artifacts(tmp_path, monkeypatch, capsys):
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
            "--case-modules-source",
            str(tmp_path / "absent_modules"),
            "--case-modules-dir",
            str(tmp_path / "staged_modules"),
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
            "--case-modules-source",
            str(tmp_path / "absent_modules"),
            "--case-modules-dir",
            str(tmp_path / "staged_modules"),
            "--case-id",
            "132",
        ],
    )

    payload = json.loads(capsys.readouterr().out)
    assert "repo_id" not in payload
    assert "revision" not in payload


def test_staging_depends_only_on_the_standard_library_and_the_project():
    """Staging reads bundled files, so no download client belongs in its imports.

    The set is pinned exactly: widening it is a deliberate act on a script that
    must keep working with no network access.
    """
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


def test_default_sources_are_the_bundled_repository_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(staging, "get_repo_root", lambda: tmp_path)

    assert (
        staging.default_artifacts_source()
        == tmp_path / "data" / "additional_tracrbench"
    )
    assert (
        staging.default_case_modules_source()
        == tmp_path / "data" / "additional_tracrbench_cases"
    )


def test_stages_every_case_when_no_case_id_is_given(tmp_path, monkeypatch, capsys):
    case_ids = staging.ADDITIONAL_TRACRBENCH_CASE_IDS
    source = _write_bundled_artifacts(tmp_path / "bundled", tuple(case_ids))
    target = tmp_path / "staged"
    _stub_summary(monkeypatch)
    monkeypatch.setattr(staging, "get_repo_root", lambda: tmp_path / "repo_root")
    monkeypatch.setattr(staging, "get_additional_tracrbench_dir", lambda: target)
    monkeypatch.setattr(
        staging,
        "get_additional_tracrbench_cases_dir",
        lambda: tmp_path / "staged_modules",
    )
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
                "--case-modules-source",
                str(tmp_path / "absent_modules"),
                "--case-modules-dir",
                str(tmp_path / "staged_modules"),
                "--case-id",
                "173",
            ],
        )


def test_absent_case_modules_source_stages_nothing(tmp_path, monkeypatch, capsys):
    source = _write_bundled_artifacts(tmp_path / "bundled", ("132",))
    case_modules_dir = tmp_path / "staged_modules"
    _stub_summary(monkeypatch)

    _run(
        monkeypatch,
        [
            "--artifacts-source",
            str(source),
            "--artifacts-dir",
            str(tmp_path / "staged"),
            "--case-modules-source",
            str(tmp_path / "absent_modules"),
            "--case-modules-dir",
            str(case_modules_dir),
            "--case-id",
            "132",
        ],
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["staged_case_module_ids"] == []
    assert not case_modules_dir.exists()


def test_stages_nested_case_modules_when_present(tmp_path, monkeypatch, capsys):
    source = _write_bundled_artifacts(tmp_path / "bundled", ("132",))
    modules_source = tmp_path / "modules_source"
    nested_cases = modules_source / "circuits_benchmark" / "benchmark" / "cases"
    nested_cases.mkdir(parents=True)
    (nested_cases / "case_132.py").write_text("CASE = 132\n")
    case_modules_dir = tmp_path / "staged_modules"
    _stub_summary(monkeypatch)

    _run(
        monkeypatch,
        [
            "--artifacts-source",
            str(source),
            "--artifacts-dir",
            str(tmp_path / "staged"),
            "--case-modules-source",
            str(modules_source),
            "--case-modules-dir",
            str(case_modules_dir),
            "--case-id",
            "132",
        ],
    )

    payload = json.loads(capsys.readouterr().out)
    assert (case_modules_dir / "case_132.py").read_text() == "CASE = 132\n"
    assert payload["staged_case_module_ids"] == ["132"]
    assert payload["case_modules_source"] == str(modules_source)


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
            "--case-modules-source",
            str(tmp_path / "absent_modules"),
            "--case-modules-dir",
            str(tmp_path / "staged_modules"),
            "--case-id",
            "132",
        ],
    )

    capsys.readouterr()
    for name in CASE_FILES:
        assert (source / "132" / name).read_bytes() == f"132:{name}".encode()
