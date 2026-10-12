from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts.graph_learning_hpo import (
    _effective_validation_export_patience,
    _write_validation_score_vectors,
)


@pytest.mark.parametrize(
    ("requested", "export_step", "expected"),
    ((5, None, 5), (5, 800, 9), (12, 800, 12)),
)
def test_selected_step_patience_prevents_early_stop(requested, export_step, expected):
    effective = _effective_validation_export_patience(requested, 100, export_step)
    assert effective == expected
    if export_step is not None:
        assert effective * 100 > export_step


def test_selected_step_export_preserves_case_and_fold_identity(tmp_path, monkeypatch):
    vector = SimpleNamespace(
        case_id="3",
        scores=SimpleNamespace(tolist=lambda: [0.25, -0.5]),
        ordered_edge_identities=("edge-a", "edge-b"),
    )
    snapshot = SimpleNamespace(
        step=300,
        case_metrics={"3": {"official_interpbench_promoted_edge_auroc": 0.75}},
        case_group_ids={"3": "group-3"},
    )

    _write_validation_score_vectors(
        validation_fns=SimpleNamespace(score_vectors={"3": vector}),
        snapshot=snapshot,
        output_dir=tmp_path,
        method_id="arm-a",
        seed=0,
        producer={"fold_index": 2, "fold_seed": 2, "selected_common_step": 300},
    )

    record = json.loads((tmp_path / "step_0300.json").read_text())[0]
    assert record["scores"] == [0.25, -0.5]
    assert record["ordered_edge_identities"] == ["edge-a", "edge-b"]
    assert (record["method_id"], record["seed"], record["score_semantics"]) == (
        "arm-a",
        0,
        "keep_logit",
    )
    assert record["producer"] == {
        "fold_index": 2,
        "fold_seed": 2,
        "selected_common_step": 300,
        "validation_group_id": "group-3",
    }


def test_score_history_rejects_incomplete_case_metrics(tmp_path):
    with pytest.raises(ValueError, match="complete case coverage"):
        _write_validation_score_vectors(
            validation_fns=SimpleNamespace(score_vectors={"3": object()}),
            snapshot=SimpleNamespace(case_metrics={}),
            output_dir=tmp_path,
            method_id="arm-a",
            seed=0,
            producer={},
        )
