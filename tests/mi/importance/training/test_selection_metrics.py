from __future__ import annotations

import pytest

from mi.importance.training.selection_metrics import (
    resolve_selection_metric_value,
    selection_metric_direction,
    selection_metric_higher_is_better,
)


def test_cmd_minus_cpr_is_minimize_metric():
    assert selection_metric_higher_is_better("cmd_minus_cpr") is False
    assert selection_metric_direction("cmd_minus_cpr") == "min"


def test_validation_metric_aliases_resolve_consistently():
    metrics = {"val_auroc": 0.8, "val_bce": 0.4}

    assert selection_metric_higher_is_better("val_auroc") is True
    assert selection_metric_direction("val_auroc") == "max"
    assert resolve_selection_metric_value(metrics, "auroc") == pytest.approx(0.8)
    assert resolve_selection_metric_value(metrics, "val_auroc") == pytest.approx(0.8)


def test_unknown_selection_metric_raises():
    with pytest.raises(KeyError):
        selection_metric_direction("not_a_real_metric")
