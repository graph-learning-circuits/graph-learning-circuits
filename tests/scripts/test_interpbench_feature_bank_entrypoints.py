from __future__ import annotations

import pytest

from scripts.precompute_interpbench_feature_bank import main as precompute_main


def test_precompute_interpbench_feature_bank_defaults_to_staged_bank(
    tmp_path,
    monkeypatch,
):
    captured: list[bool] = []

    monkeypatch.setattr(
        "scripts.precompute_interpbench_feature_bank.default_staged_structural_case_bank_ids",
        lambda **kwargs: captured.append(bool(kwargs["include_ioi"])) or ["3", "132"],
    )
    monkeypatch.setattr(
        "scripts.precompute_interpbench_feature_bank.materialize_interpbench_case_feature_bank",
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


def test_precompute_interpbench_feature_bank_rejects_case_ids_outside_maintained_bank(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "scripts.precompute_interpbench_feature_bank.default_staged_structural_case_bank_ids",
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

    with pytest.raises(ValueError, match="must be cross-validation or held-out cases"):
        precompute_main()


def test_precompute_interpbench_feature_bank_rejects_retired_feature_version_before_cases(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "scripts.precompute_interpbench_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError(
                "unsupported feature versions must fail before case resolution"
            )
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

    with pytest.raises(ValueError, match="Unsupported feature_version"):
        precompute_main()
