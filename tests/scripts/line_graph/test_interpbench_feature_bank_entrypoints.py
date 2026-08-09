from __future__ import annotations

import pytest

from scripts.line_graph.orchestrate_interpbench_feature_bank import main as orchestrate_main
from scripts.line_graph.precompute_interpbench_feature_bank import main as precompute_main


def test_precompute_interpbench_feature_bank_defaults_to_staged_bank(
    tmp_path,
    monkeypatch,
):
    captured: list[bool] = []

    monkeypatch.setattr(
        "scripts.line_graph.precompute_interpbench_feature_bank.default_staged_structural_case_bank_ids",
        lambda **kwargs: captured.append(bool(kwargs["include_ioi"])) or ["3", "132"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.precompute_interpbench_feature_bank.materialize_interpbench_case_feature_bank",
        lambda case_id, **_kwargs: type(
            "Manifest",
            (),
            {
                "benchmark": "interpbench",
                "case_id": case_id,
                "graph": type("Graph", (), {"num_nodes": 1, "num_edges": 1})(),
                "shards": (object(),),
            },
        )(),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "precompute_interpbench_feature_bank.py",
            "--output-dir",
            str(tmp_path),
        ],
    )

    precompute_main()

    assert captured == [False]


def test_orchestrate_interpbench_feature_bank_defaults_to_staged_bank(
    tmp_path,
    monkeypatch,
):
    captured = {}

    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_interpbench_feature_bank.default_staged_structural_case_bank_ids",
        lambda **kwargs: ["3", "132"] if not kwargs["include_ioi"] else ["3", "132", "interpbench_ioi"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_interpbench_feature_bank.submit_interpbench_feature_bank_phase",
        lambda **kwargs: captured.update(kwargs) or ("12345", len(kwargs["case_ids"])),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_interpbench_feature_bank.py",
            "--output-dir",
            str(tmp_path / "bank"),
            "--dry-run",
        ],
    )

    orchestrate_main()

    assert captured["case_ids"] == ["3", "132"]


def test_precompute_interpbench_feature_bank_rejects_case_ids_outside_maintained_bank(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "scripts.line_graph.precompute_interpbench_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["3", "132"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "precompute_interpbench_feature_bank.py",
            "--output-dir",
            str(tmp_path),
            "--case-id",
            "132",
            "--case-id",
            "180",
        ],
    )

    with pytest.raises(ValueError, match="maintained staged structural bank"):
        precompute_main()


@pytest.mark.parametrize("flag", ("--require-curated-atb", "--no-require-curated-atb"))
def test_precompute_interpbench_feature_bank_rejects_retired_atb_flag(
    flag,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "precompute_interpbench_feature_bank.py",
            "--output-dir",
            str(tmp_path),
            flag,
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        precompute_main()

    assert exc_info.value.code == 2


def test_precompute_interpbench_feature_bank_rejects_retired_feature_version_before_cases(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "scripts.line_graph.precompute_interpbench_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("retired feature versions must fail before case resolution")
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "precompute_interpbench_feature_bank.py",
            "--output-dir",
            str(tmp_path),
            "--feature-version",
            "interpbench_raw_v1",
        ],
    )

    with pytest.raises(ValueError, match="Retired feature_version"):
        precompute_main()


def test_orchestrate_interpbench_feature_bank_rejects_case_ids_outside_maintained_bank(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_interpbench_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["3", "132"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_interpbench_feature_bank.py",
            "--output-dir",
            str(tmp_path / "bank"),
            "--case-id",
            "132",
            "--case-id",
            "180",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="maintained staged structural bank"):
        orchestrate_main()


@pytest.mark.parametrize("flag", ("--require-curated-atb", "--no-require-curated-atb"))
def test_orchestrate_interpbench_feature_bank_rejects_retired_atb_flag(
    flag,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_interpbench_feature_bank.py",
            "--output-dir",
            str(tmp_path / "bank"),
            flag,
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        orchestrate_main()

    assert exc_info.value.code == 2


def test_orchestrate_interpbench_feature_bank_rejects_retired_feature_version_before_cases(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "scripts.line_graph.orchestrate_interpbench_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("retired feature versions must fail before case resolution")
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "orchestrate_interpbench_feature_bank.py",
            "--output-dir",
            str(tmp_path / "bank"),
            "--feature-version",
            "interpbench_raw_v1",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="Retired feature_version"):
        orchestrate_main()
