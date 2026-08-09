import contextlib
from types import SimpleNamespace

import pytest
import torch

from mi.evaluation.cmd_cpr import (
    CMDCPRResult,
    DEFAULT_PERCENTAGES,
    EdgeScoreMappingStats,
    compute_cmd_cpr_from_edge_scores,
    evaluate_cmd_cpr,
    evaluate_official_mib_cmd_cpr,
    format_cmd_cpr_results,
    get_task_metric,
)


def test_official_cmd_cpr_uses_two_fresh_graphs_and_reference_defaults(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "importances.json"
    path.write_text("{}", encoding="utf-8")
    graphs: list[object] = []
    calls: list[tuple[object, bool, dict[str, object]]] = []

    def _load_graph(source_path):
        assert source_path == str(path)
        graph = object()
        graphs.append(graph)
        return graph

    def _evaluate(_model, graph, _dataloader, metric, **kwargs):
        assert metric is _metric
        absolute = kwargs["absolute"]
        calls.append((graph, absolute, kwargs))
        return ([1], 0.73 if not absolute else 0.11, 0.29, 0.0, [0.0])

    def _metric(*_args, **_kwargs):
        return torch.tensor(0.0)

    official = SimpleNamespace(
        load_graph_from_json=_load_graph,
        evaluate_area_under_curve=_evaluate,
    )
    monkeypatch.setattr(
        "mi.evaluation.official_mib_api.load_official_mib_api",
        lambda: official,
    )
    result = evaluate_official_mib_cmd_cpr(
        model=object(),
        importances_path=path,
        dataloader=[object()],
        task="ioi",
        metric_fn=_metric,
    )

    assert result.cpr == 0.73
    assert result.cmd == 0.29
    assert len(graphs) == 2
    assert graphs[0] is not graphs[1]
    assert [(graph, absolute) for graph, absolute, _ in calls] == [
        (graphs[0], False),
        (graphs[1], True),
    ]
    assert all("percentages" not in kwargs for _, _, kwargs in calls)


class TestCMDCPRResult:

    def test_dataclass_fields(self):
        import dataclasses

        fields = {f.name for f in dataclasses.fields(CMDCPRResult)}
        assert "cmd" in fields
        assert "cpr" in fields
        assert "cmd_minus_cpr" in fields
        assert "faithfulnesses" in fields
        assert "percentages" in fields

    def test_creation(self):
        result = CMDCPRResult(
            cmd=0.8,
            cpr=0.2,
            cmd_minus_cpr=0.6,
            faithfulnesses=[0.5, 0.7, 0.9],
            weighted_edge_counts=[10, 50, 100],
            percentages=(0.01, 0.1, 1.0),
            baseline_score=1.0,
            corrupted_score=0.0,
        )
        assert result.cmd == 0.8
        assert result.cpr == 0.2
        assert result.cmd_minus_cpr == 0.6

    def test_average_faithfulness(self):
        result = CMDCPRResult(
            cmd=0.0,
            cpr=0.0,
            cmd_minus_cpr=0.0,
            faithfulnesses=[0.2, 0.4, 0.6],
            weighted_edge_counts=[1, 2, 3],
            percentages=(0.1, 0.5, 1.0),
            baseline_score=1.0,
            corrupted_score=0.0,
        )
        # Average of [0.2, 0.4, 0.6] = 0.4
        assert abs(result.average_faithfulness - 0.4) < 1e-6


class TestDefaultPercentages:

    def test_is_tuple(self):
        assert isinstance(DEFAULT_PERCENTAGES, tuple)

    def test_starts_small(self):
        assert DEFAULT_PERCENTAGES[0] < 0.01

    def test_ends_at_one(self):
        assert DEFAULT_PERCENTAGES[-1] == 1.0

    def test_is_sorted(self):
        assert list(DEFAULT_PERCENTAGES) == sorted(DEFAULT_PERCENTAGES)

    def test_all_positive(self):
        for p in DEFAULT_PERCENTAGES:
            assert p > 0

    def test_all_at_most_one(self):
        for p in DEFAULT_PERCENTAGES:
            assert p <= 1.0


class TestCMDCPRResultIntegrity:

    def test_cmd_minus_cpr_equals_difference(self):
        result = CMDCPRResult(
            cmd=0.75,
            cpr=0.25,
            cmd_minus_cpr=0.5,
            faithfulnesses=[],
            weighted_edge_counts=[],
            percentages=(),
            baseline_score=1.0,
            corrupted_score=0.0,
        )
        assert abs(result.cmd_minus_cpr - (result.cmd - result.cpr)) < 1e-6

    def test_result_is_serializable(self):
        import dataclasses

        result = CMDCPRResult(
            cmd=0.8,
            cpr=0.2,
            cmd_minus_cpr=0.6,
            faithfulnesses=[0.5, 0.7, 0.9],
            weighted_edge_counts=[10.0, 50.0, 100.0],
            percentages=(0.01, 0.1, 1.0),
            baseline_score=1.0,
            corrupted_score=0.0,
        )
        d = dataclasses.asdict(result)
        assert isinstance(d, dict)
        assert d["cmd"] == 0.8


def test_format_cmd_cpr_results_reports_endpoints_before_secondary_composite():
    def _result(*, cpr: float, cmd: float) -> CMDCPRResult:
        return CMDCPRResult(
            cmd=cmd,
            cpr=cpr,
            cmd_minus_cpr=cmd - cpr,
            faithfulnesses=[],
            weighted_edge_counts=[],
            percentages=(),
            baseline_score=1.0,
            corrupted_score=0.0,
        )

    table = format_cmd_cpr_results(
        {
            "zeta": _result(cpr=0.9, cmd=0.1),
            "alpha": _result(cpr=0.2, cmd=0.8),
        }
    )
    lines = table.splitlines()

    assert lines[0].index("CPR") < lines[0].index("CMD") < lines[0].index("CMD-CPR")
    assert lines[2].startswith("alpha")
    assert lines[3].startswith("zeta")


def test_evaluate_cmd_cpr_applies_mib_patches(monkeypatch):
    applied = {"count": 0}
    patched_runtime = {"count": 0}
    baseline_calls = {"count": 0}
    graph_calls = {"count": 0}

    def fake_apply_mib_patches():
        applied["count"] += 1

    @contextlib.contextmanager
    def fake_patched_eap_runtime(model, *, patch_backward: bool = False):
        del model, patch_backward
        patched_runtime["count"] += 1
        yield

    def fake_evaluate_baseline(*args, **kwargs):
        baseline_calls["count"] += 1
        return SimpleNamespace(mean=lambda: SimpleNamespace(item=lambda: 1.0))

    def fake_evaluate_graph(*args, **kwargs):
        graph_calls["count"] += 1
        return SimpleNamespace(mean=lambda: SimpleNamespace(item=lambda: 0.0))

    class DummyGraph:
        edges = [0]

        def __init__(self):
            self.topn_calls = []

        def apply_topn(self, *args, **kwargs):
            self.topn_calls.append((args, kwargs))
            return None

        def weighted_edge_count(self):
            return 1.0

    monkeypatch.setattr(
        "mi.evaluation.mib_patches.apply_mib_patches",
        fake_apply_mib_patches,
    )
    monkeypatch.setattr(
        "mi.evaluation.mib_methods.patched_eap_runtime",
        fake_patched_eap_runtime,
    )
    monkeypatch.setattr(
        "eap.evaluate.evaluate_baseline",
        fake_evaluate_baseline,
    )
    monkeypatch.setattr(
        "eap.evaluate.evaluate_graph",
        fake_evaluate_graph,
    )

    graph = DummyGraph()
    result = evaluate_cmd_cpr(
        model=object(),
        graph=graph,
        dataloader=[("clean", "corr", "labels")],
        task="ioi",
        metric_fn=lambda *args, **kwargs: None,
        percentages=(0.1, 1.0),
        quiet=True,
    )

    assert applied["count"] == 1
    assert patched_runtime["count"] == 1
    assert baseline_calls["count"] == 1
    assert graph_calls["count"] == 5
    assert len(graph.topn_calls) == 5
    assert result.baseline_score == 1.0
    assert result.corrupted_score == 0.0
    assert result.cpr == 0.0
    assert result.cmd == pytest.approx(0.9)


def test_get_task_metric_aligns_sharded_metric_inputs(monkeypatch):
    captured = {}

    def fake_get_metric(*args, **kwargs):
        del args, kwargs

        def fake_metric(circuit_logits, clean_logits, input_length, labels, mean=True, loss=False):
            captured["clean_device"] = clean_logits.device
            captured["length_device"] = input_length.device
            captured["label_device"] = labels.device
            captured["mean"] = mean
            captured["loss"] = loss
            return torch.tensor(0.0)

        return fake_metric

    monkeypatch.setattr(
        "mi.evaluation.official_mib_api.load_official_mib_metric_factory",
        lambda: fake_get_metric,
    )

    metric = get_task_metric("ioi", SimpleNamespace(tokenizer=None))
    circuit_logits = torch.empty(2, 3, device="meta")
    clean_logits = torch.randn(2, 3, device="cpu")
    input_length = torch.tensor([3, 2], device="cpu")
    labels = torch.tensor([[0, 1], [1, 0]], device="cpu")

    metric(circuit_logits, clean_logits, input_length, labels)

    assert captured["clean_device"] == circuit_logits.device
    assert captured["length_device"] == circuit_logits.device
    assert captured["label_device"] == circuit_logits.device
    assert captured["mean"] is False
    assert captured["loss"] is False


def test_compute_cmd_cpr_from_edge_scores_fails_when_no_eap_edges_match(monkeypatch):
    monkeypatch.setattr(
        "mi.evaluation.cmd_cpr._set_eap_graph_scores_from_edge_tensor",
        lambda *args, **kwargs: EdgeScoreMappingStats(
            matched_edges=0,
            total_edges=10,
            nonzero_matched_edges=0,
            min_score=0.0,
            max_score=0.0,
            mean_score=0.0,
            std_score=0.0,
        ),
    )

    with pytest.raises(RuntimeError, match="matched zero EAP edges"):
        compute_cmd_cpr_from_edge_scores(
            model=object(),
            edge_scores=torch.zeros(4),
            graph_data=object(),
            dataloader=[],
            task="ioi",
            eap_graph=object(),
        )
