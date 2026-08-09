from __future__ import annotations

import json
from pathlib import Path

from scripts.line_graph import run_heldout_runtime_observation as cli


def test_cli_forwards_authenticated_cell_and_execution_roots(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    captured: dict[str, object] = {}

    def execute(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"cell_id": "cell_001", "state": "succeeded"}

    monkeypatch.setattr(cli, "execute_packaged_runtime_cell", execute)
    package = tmp_path / "package"
    observations = tmp_path / "observations"
    argv = [
        "--package-root",
        str(package),
        "--package-sha256",
        "a" * 64,
        "--authorization-receipt",
        str(tmp_path / "authorization.json"),
        "--authorization-sha256",
        "b" * 64,
        "--cell-id",
        "cell_001",
        "--observations-root",
        str(observations),
        "--scratch-root",
        str(tmp_path / "scratch"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--runner-output-root",
        str(tmp_path / "runner-output"),
        "--model-cache-dir",
        str(tmp_path / "models"),
    ]

    cli.main(argv)

    assert captured["package_root"] == package
    assert captured["package_sha256"] == "a" * 64
    assert captured["authorization_receipt"] == tmp_path / "authorization.json"
    assert captured["authorization_sha256"] == "b" * 64
    assert captured["cell_id"] == "cell_001"
    assert captured["observations_root"] == observations
    output = json.loads(capsys.readouterr().out)
    assert output == {
        "cell_id": "cell_001",
        "observation_path": str((observations / "cell_001.json").resolve()),
        "state": "succeeded",
    }


def test_cli_requires_every_isolated_execution_root() -> None:
    try:
        cli.parse_args([])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("CLI unexpectedly accepted an incomplete invocation.")
