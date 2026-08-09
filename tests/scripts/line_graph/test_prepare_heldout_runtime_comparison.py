from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from scripts.line_graph import prepare_heldout_runtime_comparison as cli


def test_prepare_forwards_each_available_arm_receipt(
    monkeypatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    def fake_build(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"launch_permitted": False, "study_id": "fixture"}

    def fake_write(
        output_root: Path,
        plan: object,
        *,
        repo_root: Path,
    ) -> dict[str, object]:
        captured["output_root"] = output_root
        captured["plan"] = plan
        captured["write_repo_root"] = repo_root
        return {"launch_permitted": False}

    monkeypatch.setattr(cli, "build_heldout_runtime_plan", fake_build)
    monkeypatch.setattr(cli, "write_no_submit_package", fake_write)
    args = argparse.Namespace(
        repo_root=str(tmp_path),
        learned_binding=["a.json", "b.json"],
        output_root=str(tmp_path / "package"),
    )
    result = cli.prepare_package(args)
    assert result == {"launch_permitted": False}
    assert captured["learned_binding_paths"] == [Path("a.json"), Path("b.json")]
    assert captured["output_root"] == tmp_path / "package"
    assert captured["write_repo_root"] == tmp_path
    monkeypatch.setattr(
        cli,
        "build_heldout_runtime_plan",
        lambda **kwargs: {"launch_permitted": True},
    )
    with pytest.raises(RuntimeError, match="never be launchable"):
        cli.prepare_package(args)


def test_collect_forwards_external_package_and_authorization_digests(
    monkeypatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    def fake_collect(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"state_counts": {"missing": 1}}

    monkeypatch.setattr(cli, "collect_packaged_runtime_observations", fake_collect)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    output = tmp_path / "collection.json"
    result = cli.collect_package(
        argparse.Namespace(
            repo_root=str(repo_root),
            package_root=str(tmp_path / "package"),
            package_sha256="a" * 64,
            authorization_receipt=str(tmp_path / "authorization.json"),
            authorization_sha256="b" * 64,
            observations_root=str(tmp_path / "observations"),
            output=str(output),
        )
    )
    assert result == {"state_counts": {"missing": 1}}
    assert captured["repo_root"] == repo_root
    assert captured["package_root"] == tmp_path / "package"
    assert captured["package_sha256"] == "a" * 64
    assert captured["authorization_receipt"] == tmp_path / "authorization.json"
    assert captured["authorization_sha256"] == "b" * 64
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_collect_authentication_failure_writes_no_output(
    monkeypatch,
    tmp_path: Path,
) -> None:
    def reject(**kwargs: object) -> dict[str, object]:
        raise ValueError("Execution authorization bytes do not match the external SHA-256.")

    monkeypatch.setattr(cli, "collect_packaged_runtime_observations", reject)
    output = tmp_path / "collection.json"
    with pytest.raises(ValueError, match="authorization bytes"):
        cli.collect_package(
            argparse.Namespace(
                repo_root=str(tmp_path / "repo"),
                package_root=str(tmp_path / "package"),
                package_sha256="a" * 64,
                authorization_receipt=str(tmp_path / "authorization.json"),
                authorization_sha256="b" * 64,
                observations_root=str(tmp_path / "observations"),
                output=str(output),
            )
        )
    assert not output.exists()
    assert not output.with_suffix(".json.tmp").exists()


def test_parser_has_no_inventory_choice(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "prepare_heldout_runtime_comparison.py",
            "collect",
            "--repo-root",
            ".",
            "--package-root",
            "package",
            "--package-sha256",
            "a" * 64,
            "--authorization-receipt",
            "authorization.json",
            "--authorization-sha256",
            "b" * 64,
            "--observations-root",
            "observations",
            "--output",
            "collection.json",
        ],
    )
    args = cli.parse_args()
    assert args.command == "collect"
    assert set(vars(args)) == {
        "command",
        "repo_root",
        "package_root",
        "package_sha256",
        "authorization_receipt",
        "authorization_sha256",
        "observations_root",
        "output",
    }


def test_collect_rejects_output_aliasing_authenticated_inputs(
    monkeypatch,
    tmp_path: Path,
) -> None:
    called = False

    def fake_collect(**kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(cli, "collect_packaged_runtime_observations", fake_collect)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    package = tmp_path / "package"
    observations = tmp_path / "observations"
    authorization = tmp_path / "authorization.json"
    for output in (package / "study_plan.json", authorization):
        with pytest.raises(ValueError, match="must be outside"):
            cli.collect_package(
                argparse.Namespace(
                    repo_root=str(repo_root),
                    package_root=str(package),
                    package_sha256="a" * 64,
                    authorization_receipt=str(authorization),
                    authorization_sha256="b" * 64,
                    observations_root=str(observations),
                    output=str(output),
                )
            )
    assert called is False
