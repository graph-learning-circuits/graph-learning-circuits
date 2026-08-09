from __future__ import annotations

from functools import partial
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import mi.evaluation.official_mib_api as official_mib_api_module

from mi.evaluation.evaluators import _area_under_curve
from mi.evaluation.official_mib_api import (
    MIB_CIRCUIT_LOADING_BLOB,
    MIB_DATASET_BLOB,
    MIB_EAP_COMMIT,
    MIB_EAP_EVALUATE_BLOB,
    MIB_EAP_GRAPH_BLOB,
    MIB_EAP_UTILS_BLOB,
    MIB_EVALUATION_BLOB,
    MIB_FORK_COMMIT,
    MIB_METRICS_BLOB,
    MIB_OFFICIAL_PERCENTAGES,
    MIB_UPSTREAM_COMMIT,
    MIB_UPSTREAM_EVALUATION_BLOB,
    MIB_UPSTREAM_METRICS_BLOB,
    MIB_UPSTREAM_PRINT_RESULTS_BLOB,
    MIB_UPSTREAM_RUN_EVALUATION_BLOB,
    MIB_UPSTREAM_UTILS_BLOB,
    MIB_UTILS_BLOB,
    _git_blob_sha1,
    _require_module_blob,
    _require_official_signatures,
    load_official_mib_api,
    load_official_mib_dataset_class,
    load_official_mib_metric_factory,
    official_mib_source_identity,
)


def _load_pinned_upstream_module(
    relative_path: str,
    *,
    expected_blob: str,
    module_name: str,
) -> ModuleType:
    checkout_value = os.environ.get("MI_MIB_UPSTREAM_CHECKOUT", "").strip()
    if not checkout_value:
        pytest.skip(
            "Set MI_MIB_UPSTREAM_CHECKOUT to the pinned hannamw checkout "
            "to run fork/upstream parity."
        )
    source_path = Path(checkout_value).resolve() / relative_path
    if not source_path.is_file():
        pytest.fail(
            f"MI_MIB_UPSTREAM_CHECKOUT has no {relative_path}."
        )
    observed_blob = _git_blob_sha1(source_path)
    if observed_blob != expected_blob:
        pytest.fail(
            f"Upstream MIB source {relative_path} has Git blob "
            f"{observed_blob}, expected {expected_blob}."
        )
    spec = importlib.util.spec_from_file_location(
        module_name,
        source_path,
    )
    if spec is None or spec.loader is None:
        pytest.fail(f"Could not load the pinned upstream MIB module {relative_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_pinned_upstream_evaluation() -> ModuleType:
    return _load_pinned_upstream_module(
        "MIB_circuit_track/evaluation.py",
        expected_blob=MIB_UPSTREAM_EVALUATION_BLOB,
        module_name="_mib_pinned_upstream_evaluation",
    )


class _CurveGraph:
    def __init__(self) -> None:
        self.edges = {str(index): object() for index in range(1000)}
        self.calls: list[tuple[int, bool, str, bool]] = []

    def apply_topn(
        self,
        count,
        absolute,
        *,
        level="edge",
        prune=False,
    ) -> None:
        self.calls.append((int(count), bool(absolute), str(level), bool(prune)))

    def weighted_edge_count(self) -> int:
        return self.calls[-1][0]


def _run_curve_with_oracle(
    curve,
    monkeypatch,
    *,
    absolute: bool,
) -> tuple[tuple[object, ...], list[tuple[int, bool, str, bool]]]:
    graph = _CurveGraph()
    evaluation_values = iter(
        [0.0, *[float(index) for index in range(1, 11)]]
    )
    monkeypatch.setitem(
        curve.__globals__,
        "evaluate_baseline",
        lambda *_args, **_kwargs: torch.tensor([10.0]),
    )
    monkeypatch.setitem(
        curve.__globals__,
        "evaluate_graph",
        lambda *_args, **_kwargs: torch.tensor([next(evaluation_values)]),
    )
    result = curve(
        object(),
        graph,
        [object()],
        lambda *_args, **_kwargs: torch.tensor([0.0]),
        quiet=True,
        absolute=absolute,
    )
    return result, graph.calls


def _assert_curve_results_equal(
    observed: tuple[object, ...],
    expected: tuple[object, ...],
) -> None:
    assert len(observed) == len(expected)
    for observed_field, expected_field in zip(observed, expected, strict=True):
        if isinstance(expected_field, list):
            assert observed_field == pytest.approx(expected_field)
        else:
            assert observed_field == pytest.approx(expected_field)


def _roc_graphs() -> tuple[SimpleNamespace, object]:
    edge_count = 1000
    positive_count = 100
    names = [f"edge_{index:04d}" for index in range(edge_count)]
    reference = SimpleNamespace(
        edges={
            name: SimpleNamespace(
                name=name,
                in_graph=index < positive_count,
            )
            for index, name in enumerate(names)
        }
    )

    class _Hypothesis:
        def __init__(self) -> None:
            self.edges = {
                name: SimpleNamespace(
                    name=name,
                    in_graph=False,
                    score=float(edge_count - index),
                )
                for index, name in enumerate(names)
            }

        def apply_greedy(self, count) -> None:
            selected_count = int(count)
            assert selected_count == count
            ranked = sorted(
                self.edges.values(),
                key=lambda edge: abs(edge.score),
                reverse=True,
            )
            for index, edge in enumerate(ranked):
                edge.in_graph = index < selected_count

    return reference, _Hypothesis()


def test_pinned_mib_source_identities_match_fidelity_audit():
    assert MIB_FORK_COMMIT == "c18eb530f6443769405de309ea73e675d0826742"
    assert MIB_UPSTREAM_COMMIT == "b759df34433c9e31043ba9e02908ce0bf20e894f"
    assert MIB_EAP_COMMIT == "7af394a5662de8b23ad6154716a0cd3993d447a3"
    assert MIB_EVALUATION_BLOB == "b362915dca795175f6a92a0fd73c13476ee89a99"
    assert (
        MIB_UPSTREAM_EVALUATION_BLOB
        == "a3e057e6b647a75dff9bf40a7d6e56069e8b3499"
    )
    assert (
        MIB_UPSTREAM_RUN_EVALUATION_BLOB
        == "3a80db481fc8209ac9b30fa48fd841d331f88bf0"
    )
    assert (
        MIB_UPSTREAM_PRINT_RESULTS_BLOB
        == "7d74b091d064f59e7a5d2e68021f19ccac2b7ee1"
    )
    assert MIB_CIRCUIT_LOADING_BLOB == "440e3365d5ea5707638b082102efbc26532cd36a"
    assert MIB_DATASET_BLOB == "51fc3f75170aa36a3198018b851ff15c482e90a2"
    assert MIB_METRICS_BLOB == "2a80222be896707aa55774abc5e89a04ff52f9f2"
    assert MIB_UPSTREAM_METRICS_BLOB == "89afbdd8e909389dbd63d818c5d6627437127e9c"
    assert MIB_UTILS_BLOB == "561f05cd0fa66f2e2ad093d8e9ada61f4352a710"
    assert MIB_UPSTREAM_UTILS_BLOB == "eba7e96c3452a7fda9898dbca9ef360f22f259f1"
    assert MIB_EAP_EVALUATE_BLOB == "a0a9f2bd358617e69082e4c83ab1a0278b82f266"
    assert MIB_EAP_GRAPH_BLOB == "b1e27af9a83605f2d7e60a9c9b22f183d92705fa"
    assert MIB_EAP_UTILS_BLOB == "47092e1e6862dccd82b6a316248837e2d5bc292b"


def test_official_mib_source_identity_is_path_free_and_complete():
    identity = official_mib_source_identity()

    assert identity["identity_schema_version"] == "1"
    assert identity["mib_fork_commit"] == MIB_FORK_COMMIT
    assert identity["mib_upstream_commit"] == MIB_UPSTREAM_COMMIT
    assert identity["mib_eap_commit"] == MIB_EAP_COMMIT
    assert identity["eap_utils_git_blob"] == MIB_EAP_UTILS_BLOB
    assert not any("path" in key for key in identity)
    assert load_official_mib_api().source_identity == identity


@pytest.mark.compatibility
@pytest.mark.parametrize("absolute", [False, True])
def test_fork_curve_invocation_matches_pinned_upstream_on_identical_scores(
    monkeypatch,
    absolute,
):
    upstream = _load_pinned_upstream_evaluation()
    fork_curve = load_official_mib_api().evaluate_area_under_curve

    fork_result, fork_calls = _run_curve_with_oracle(
        fork_curve,
        monkeypatch,
        absolute=absolute,
    )
    upstream_result, upstream_calls = _run_curve_with_oracle(
        upstream.evaluate_area_under_curve,
        monkeypatch,
        absolute=absolute,
    )

    _assert_curve_results_equal(fork_result, upstream_result)
    assert fork_calls == upstream_calls


@pytest.mark.compatibility
def test_fork_auroc_invocation_matches_pinned_upstream_on_identical_scores():
    upstream = _load_pinned_upstream_evaluation()
    fork_roc = load_official_mib_api().evaluate_area_under_roc
    fork_reference, fork_hypothesis = _roc_graphs()
    upstream_reference, upstream_hypothesis = _roc_graphs()

    fork_result = fork_roc(fork_reference, fork_hypothesis)
    upstream_result = upstream.evaluate_area_under_roc(
        upstream_reference,
        upstream_hypothesis,
    )

    assert set(fork_result) == set(upstream_result)
    for metric_name, upstream_values in upstream_result.items():
        assert fork_result[metric_name] == pytest.approx(upstream_values)


@pytest.mark.compatibility
def test_fork_logit_difference_invocation_matches_pinned_upstream():
    upstream = _load_pinned_upstream_module(
        "MIB_circuit_track/metrics.py",
        expected_blob=MIB_UPSTREAM_METRICS_BLOB,
        module_name="_mib_pinned_upstream_metrics",
    )
    fork_metric = load_official_mib_metric_factory()(
        "logit_diff",
        task="ioi",
        tokenizer=None,
        model=None,
    )
    upstream_metric = upstream.get_metric(
        "logit_diff",
        task="ioi",
        tokenizer=None,
        model=None,
    )
    circuit_logits = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [4.0, 1.0, -2.0]],
            [[7.0, 2.0, 1.0], [0.0, 0.0, 0.0]],
        ]
    )
    clean_logits = torch.zeros_like(circuit_logits)
    input_lengths = torch.tensor([2, 1])
    labels = torch.tensor([[0, 1], [2, 1]])

    fork_result = fork_metric(
        circuit_logits,
        clean_logits,
        input_lengths,
        labels,
        mean=False,
        loss=False,
    )
    upstream_result = upstream_metric(
        circuit_logits,
        clean_logits,
        input_lengths,
        labels,
        mean=False,
        loss=False,
    )

    assert torch.equal(fork_result, upstream_result)


def test_interpbench_auroc_aggregation_matches_upstream_print_results():
    assert _area_under_curve(
        [0.1, 0.3, 0.5],
        [0.2, 0.6, 1.0],
    ) == pytest.approx(0.48)


def test_authenticated_fork_auroc_matches_perfect_score_oracle():
    edge_count = 1000
    positive_count = 100
    names = [f"edge_{index:04d}" for index in range(edge_count)]
    reference = SimpleNamespace(
        edges={
            name: SimpleNamespace(
                name=name,
                in_graph=index < positive_count,
            )
            for index, name in enumerate(names)
        }
    )

    class _Hypothesis:
        def __init__(self):
            self.edges = {
                name: SimpleNamespace(
                    name=name,
                    in_graph=False,
                    score=float(edge_count - index),
                )
                for index, name in enumerate(names)
            }

        def apply_greedy(self, count):
            selected_count = int(count)
            assert selected_count == count
            ranked = sorted(
                self.edges.values(),
                key=lambda edge: abs(edge.score),
                reverse=True,
            )
            for index, edge in enumerate(ranked):
                edge.in_graph = index < selected_count

    result = load_official_mib_api().evaluate_area_under_roc(
        reference,
        _Hypothesis(),
    )

    expected_tpr = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.0, 1.0, 1.0]
    expected_fpr = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        100 / 900,
        400 / 900,
        1.0,
    ]
    assert result["TPR"] == pytest.approx(expected_tpr)
    assert result["FPR"] == pytest.approx(expected_fpr)
    assert result["precision"] == pytest.approx(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.2, 0.1]
    )
    assert result["recall"] == pytest.approx(expected_tpr)
    assert _area_under_curve(result["FPR"], result["TPR"]) == pytest.approx(1.0)


def test_authenticated_graph_loader_preserves_complete_query_key_value_scores(
    tmp_path,
    monkeypatch,
):
    graph = SimpleNamespace(
        nodes={
            "input": SimpleNamespace(in_graph=True),
            "a0.h0": SimpleNamespace(in_graph=True),
            "logits": SimpleNamespace(in_graph=True),
        },
        edges={
            "input->a0.h0<q>": SimpleNamespace(score=0.0, in_graph=True),
            "input->a0.h0<k>": SimpleNamespace(score=0.0, in_graph=True),
            "input->a0.h0<v>": SimpleNamespace(score=0.0, in_graph=True),
        },
        nodes_scores=object(),
        neurons_in_graph=object(),
        neurons_scores=object(),
    )
    observed_configs: list[dict[str, object]] = []

    class _Graph:
        @staticmethod
        def from_model(config, neuron_level=False, node_scores=False):
            observed_configs.append(dict(config))
            assert neuron_level is True
            assert node_scores is True
            return graph

    loader = load_official_mib_api().load_graph_from_json
    monkeypatch.setitem(loader.__globals__, "Graph", _Graph)
    path = tmp_path / "importances.json"
    path.write_text(
        json.dumps(
            {
                "cfg": {
                    "n_layers": 1,
                    "n_heads": 1,
                    "parallel_attn_mlp": False,
                    "d_model": 4,
                },
                "nodes": {
                    "input": {"in_graph": False},
                    "a0.h0": {"in_graph": False},
                    "logits": {"in_graph": False},
                },
                "edges": {
                    "input->a0.h0<q>": {
                        "score": 0.25,
                        "in_graph": False,
                    },
                    "input->a0.h0<k>": {
                        "score": -1.5,
                        "in_graph": False,
                    },
                    "input->a0.h0<v>": {
                        "score": 2.0,
                        "in_graph": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = loader(str(path))

    assert loaded is graph
    assert observed_configs == [
        {
            "n_layers": 1,
            "n_heads": 1,
            "parallel_attn_mlp": False,
            "d_model": 4,
        }
    ]
    assert {
        name: (edge.score, edge.in_graph)
        for name, edge in loaded.edges.items()
    } == {
        "input->a0.h0<q>": (0.25, False),
        "input->a0.h0<k>": (-1.5, False),
        "input->a0.h0<v>": (2.0, False),
    }


def test_git_blob_hash_uses_git_object_framing(tmp_path):
    path = tmp_path / "source.py"
    path.write_bytes(b"test content\n")

    assert _git_blob_sha1(path) == "d670460b4b4aece5915caf5c68d12f560a9fe3e4"


def test_git_blob_hash_normalizes_checkout_line_endings(tmp_path):
    path = tmp_path / "source.py"
    path.write_bytes(b"test content\r\n")

    assert _git_blob_sha1(path) == "d670460b4b4aece5915caf5c68d12f560a9fe3e4"


def test_module_blob_gate_fails_closed_on_source_drift(tmp_path):
    path = tmp_path / "evaluation.py"
    path.write_text("drift = True\n", encoding="utf-8")
    module = ModuleType("evaluation")
    module.__file__ = str(path)

    with pytest.raises(RuntimeError, match="expected"):
        _require_module_blob(module, expected_blob="0" * 40)


def test_official_signature_gate_accepts_audited_fork_extension():
    module = ModuleType("evaluation")

    def evaluate_area_under_curve(
        model,
        graph,
        dataloader,
        metrics,
        quiet=False,
        level="edge",
        log_scale=False,
        absolute=True,
        intervention="patching",
        intervention_dataloader=None,
        optimal_ablation_path=None,
        no_normalize=False,
        apply_greedy=False,
        percentages=MIB_OFFICIAL_PERCENTAGES,
    ):
        del (
            model,
            graph,
            dataloader,
            metrics,
            quiet,
            level,
            log_scale,
            absolute,
            intervention,
            intervention_dataloader,
            optimal_ablation_path,
            no_normalize,
            apply_greedy,
            percentages,
        )

    def evaluate_area_under_roc(reference, hypothesis, by_node=False):
        del reference, hypothesis, by_node

    module.evaluate_area_under_curve = evaluate_area_under_curve
    module.evaluate_area_under_roc = evaluate_area_under_roc

    _require_official_signatures(module)


def test_official_signature_gate_rejects_percentage_drift():
    module = ModuleType("evaluation")

    def evaluate_area_under_curve(
        model,
        graph,
        dataloader,
        metrics,
        absolute=True,
        percentages=(0.5, 1),
    ):
        del model, graph, dataloader, metrics, absolute, percentages

    def evaluate_area_under_roc(reference, hypothesis, by_node=False):
        del reference, hypothesis, by_node

    module.evaluate_area_under_curve = evaluate_area_under_curve
    module.evaluate_area_under_roc = evaluate_area_under_roc

    with pytest.raises(RuntimeError, match="defaults"):
        _require_official_signatures(module)


def test_authenticated_fork_curve_matches_upstream_default_oracle(monkeypatch):
    official = load_official_mib_api()
    curve = official.evaluate_area_under_curve
    evaluation_globals = curve.__globals__
    graph_calls: list[tuple[int, bool, str, bool]] = []
    eval_values = iter([0.0, *([5.0] * len(MIB_OFFICIAL_PERCENTAGES))])

    class _Graph:
        edges = {str(index): object() for index in range(1000)}

        def apply_topn(
            self,
            count,
            absolute,
            *,
            level="edge",
            prune=False,
        ):
            graph_calls.append((int(count), bool(absolute), str(level), bool(prune)))

        def weighted_edge_count(self):
            return graph_calls[-1][0]

    monkeypatch.setitem(
        evaluation_globals,
        "evaluate_baseline",
        lambda *_args, **_kwargs: torch.tensor([10.0]),
    )
    monkeypatch.setitem(
        evaluation_globals,
        "evaluate_graph",
        lambda *_args, **_kwargs: torch.tensor([next(eval_values)]),
    )

    weighted_counts, cpr, cmd, average, faithfulnesses = curve(
        object(),
        _Graph(),
        [object()],
        lambda *_args, **_kwargs: torch.tensor([0.0]),
        quiet=True,
    )

    expected_counts = [
        int(percentage * 1000)
        for percentage in MIB_OFFICIAL_PERCENTAGES
    ]
    assert weighted_counts == expected_counts
    assert faithfulnesses == [0.5] * len(MIB_OFFICIAL_PERCENTAGES)
    assert average == 0.5
    assert cpr == pytest.approx(0.4995)
    assert cmd == pytest.approx(0.4995)
    assert graph_calls == [
        (0, True, "edge", False),
        *[
            (count, True, "edge", True)
            for count in expected_counts
        ],
    ]


def test_authenticated_fork_logit_difference_matches_upstream_oracle():
    metric = partial(
        load_official_mib_metric_factory()(
            "logit_diff",
            task="ioi",
            tokenizer=None,
            model=None,
        ),
        mean=False,
        loss=False,
    )
    circuit_logits = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [4.0, 1.0, -2.0]],
            [[7.0, 2.0, 1.0], [0.0, 0.0, 0.0]],
        ]
    )
    clean_logits = torch.zeros_like(circuit_logits)
    input_lengths = torch.tensor([2, 1])
    labels = torch.tensor([[0, 1], [2, 1]])

    observed = metric(
        circuit_logits,
        clean_logits,
        input_lengths,
        labels,
    )

    assert torch.equal(observed, torch.tensor([3.0, -1.0]))

def _install_fake_package(
    monkeypatch: pytest.MonkeyPatch,
    *,
    evaluate_area_under_curve=object(),
    evaluate_area_under_roc=object(),
    load_graph_from_json=object(),
    dataset_class=object(),
    metric_factory=object(),
) -> None:
    package = ModuleType("MIB_circuit_track")
    evaluation = ModuleType("MIB_circuit_track.evaluation")
    circuit_loading = ModuleType("MIB_circuit_track.circuit_loading")
    dataset = ModuleType("MIB_circuit_track.dataset")
    metrics = ModuleType("MIB_circuit_track.metrics")
    eap_package = ModuleType("eap")
    eap_evaluate = ModuleType("eap.evaluate")
    eap_graph = ModuleType("eap.graph")
    eap_utils = ModuleType("eap.utils")

    class Graph:
        def apply_greedy(
            self,
            n_edges,
            absolute=True,
            reset=True,
            prune=True,
        ):
            return None

    evaluation.evaluate_area_under_curve = evaluate_area_under_curve
    evaluation.evaluate_area_under_roc = evaluate_area_under_roc
    circuit_loading.load_graph_from_json = load_graph_from_json
    dataset.HFEAPDataset = dataset_class
    metrics.get_metric = metric_factory
    eap_graph.Graph = Graph
    package.evaluation = evaluation
    package.circuit_loading = circuit_loading
    package.dataset = dataset
    package.metrics = metrics
    eap_package.evaluate = eap_evaluate
    eap_package.graph = eap_graph
    eap_package.utils = eap_utils

    monkeypatch.setattr(
        official_mib_api_module,
        "_require_module_blob",
        lambda *_args, **_kwargs: (Path(__file__), "fake-blob"),
    )
    for name, module in (
        ("MIB_circuit_track", package),
        ("MIB_circuit_track.evaluation", evaluation),
        ("MIB_circuit_track.circuit_loading", circuit_loading),
        ("MIB_circuit_track.dataset", dataset),
        ("MIB_circuit_track.metrics", metrics),
        ("eap", eap_package),
        ("eap.evaluate", eap_evaluate),
        ("eap.graph", eap_graph),
        ("eap.utils", eap_utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def test_load_official_api_returns_dependency_callables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def evaluate_area_under_curve(
        reference,
        hypothesis,
        percentages=MIB_OFFICIAL_PERCENTAGES,
        absolute=True,
    ):
        return "curve"

    def evaluate_area_under_roc(reference, hypothesis, by_node):
        return "roc"

    def load_graph_from_json(json_path):
        return "graph"

    _install_fake_package(
        monkeypatch,
        evaluate_area_under_curve=evaluate_area_under_curve,
        evaluate_area_under_roc=evaluate_area_under_roc,
        load_graph_from_json=load_graph_from_json,
    )

    api = load_official_mib_api()

    assert api.evaluate_area_under_curve is evaluate_area_under_curve
    assert api.evaluate_area_under_roc is evaluate_area_under_roc
    assert api.load_graph_from_json is load_graph_from_json
    assert api.source_identity == official_mib_source_identity()


@pytest.mark.parametrize(
    ("missing_name", "message"),
    [
        ("evaluate_area_under_curve", "evaluation functions are unavailable"),
        ("evaluate_area_under_roc", "evaluation functions are unavailable"),
        ("load_graph_from_json", "graph-loader signature"),
    ],
)
def test_load_official_api_rejects_missing_function(
    monkeypatch: pytest.MonkeyPatch,
    missing_name: str,
    message: str,
) -> None:
    def evaluate_area_under_curve(
        reference,
        hypothesis,
        percentages=MIB_OFFICIAL_PERCENTAGES,
        absolute=True,
    ):
        return None

    def evaluate_area_under_roc(reference, hypothesis, by_node):
        return None

    def load_graph_from_json(json_path):
        return None

    functions = {
        "evaluate_area_under_curve": evaluate_area_under_curve,
        "evaluate_area_under_roc": evaluate_area_under_roc,
        "load_graph_from_json": load_graph_from_json,
    }
    functions[missing_name] = None
    _install_fake_package(monkeypatch, **functions)

    with pytest.raises(RuntimeError, match=message):
        load_official_mib_api()


def test_load_official_dataset_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HFEAPDataset:
        pass

    _install_fake_package(monkeypatch, dataset_class=HFEAPDataset)

    assert load_official_mib_dataset_class() is HFEAPDataset


def test_load_official_dataset_class_rejects_non_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_package(monkeypatch, dataset_class=lambda: None)

    with pytest.raises(RuntimeError, match="HFEAPDataset class is unavailable"):
        load_official_mib_dataset_class()


def test_load_official_metric_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def get_metric(*_args, **_kwargs):
        return object()

    _install_fake_package(monkeypatch, metric_factory=get_metric)

    assert load_official_mib_metric_factory() is get_metric


def test_load_official_metric_factory_rejects_noncallable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_package(monkeypatch, metric_factory=None)

    with pytest.raises(RuntimeError, match="get_metric function is unavailable"):
        load_official_mib_metric_factory()
