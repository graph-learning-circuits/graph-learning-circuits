from pathlib import Path

import pytest
import torch

from mi.evaluation.mib_official_source import canonical_mib_root
from mi.evaluation.official_mib_api import (
    MIB_OFFICIAL_PERCENTAGES,
    load_official_mib_api,
)


def test_evaluator_loads_the_canonical_submodule():
    api = load_official_mib_api()
    expected = canonical_mib_root() / "MIB_circuit_track/evaluation.py"
    assert Path(api.evaluate_area_under_curve.__code__.co_filename) == expected
    assert Path(api.evaluate_area_under_roc.__code__.co_filename) == expected


@pytest.mark.parametrize("absolute", [False, True])
def test_constant_fidelity_curve_uses_official_budgets_and_cleanup(
    monkeypatch, absolute
):
    curve = load_official_mib_api().evaluate_area_under_curve
    calls = []
    values = iter([0.0, *([5.0] * len(MIB_OFFICIAL_PERCENTAGES))])

    class Graph:
        edges = dict.fromkeys(range(1000))

        def apply_topn(self, count, absolute, *, level="edge", prune=False):
            calls.append((int(count), absolute, level, prune))

        def weighted_edge_count(self):
            return calls[-1][0]

    monkeypatch.setitem(
        curve.__globals__, "evaluate_baseline", lambda *a, **kw: torch.tensor([10.0])
    )
    monkeypatch.setitem(
        curve.__globals__,
        "evaluate_graph",
        lambda *a, **kw: torch.tensor([next(values)]),
    )
    counts, cpr, cmd, average, faithfulness = curve(
        object(),
        Graph(),
        [object()],
        lambda *a, **kw: torch.tensor([0.0]),
        quiet=True,
        absolute=absolute,
    )
    expected = [int(percentage * 1000) for percentage in MIB_OFFICIAL_PERCENTAGES]
    assert counts == expected
    assert faithfulness == [0.5] * len(expected)
    assert average == 0.5
    assert cpr == pytest.approx(0.4995)
    assert cmd == pytest.approx(0.4995)
    assert calls == [
        (0, True, "edge", False),
        *[(n, absolute, "edge", True) for n in expected],
    ]
