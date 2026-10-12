from __future__ import annotations

from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch

from mi.evaluation.interpbench_mib_cmd_cpr import (
    BinaryCircuitCandidate,
    _mib_curve_areas,
    _native_candidate_faithfulness,
    _select_binary_portfolio,
    evaluate_binary_circuit_portfolio,
    evaluate_official_mib_score_vector,
    ground_truth_size_circuit,
    interpbench_mib_behavior_metric,
    mib_scores,
    raw_binary_scores_from_native_circuit,
)
from mi.evaluation.mib_methods import (
    autocircuit_edge_to_mib_name,
    patched_eap_runtime,
)
from mi.evaluation.official_mib_api import (
    MIB_OFFICIAL_PERCENTAGES,
    load_official_mib_api,
)


def test_behavior_metric_matches_interpbench_categorical_kl_per_example() -> None:
    circuit = torch.tensor(
        [
            [[9.0, -9.0], [0.2, 0.8], [1.1, -0.1]],
            [[9.0, -9.0], [0.4, 0.6], [-0.3, 1.3]],
        ]
    )
    reference = torch.tensor(
        [
            [[8.0, -8.0], [0.7, 0.3], [0.8, 0.2]],
            [[8.0, -8.0], [0.5, 0.5], [0.1, 0.9]],
        ]
    )
    metric = interpbench_mib_behavior_metric(
        case_name="categorical_case",
        categorical=True,
    )

    actual = metric(circuit, None, torch.tensor([3, 3]), reference)
    expected = (
        -torch.nn.functional.kl_div(
            torch.nn.functional.log_softmax(circuit[:, 1:], dim=-1),
            torch.nn.functional.softmax(reference[:, 1:], dim=-1),
            reduction="none",
        )
        .sum(dim=-1)
        .mean(dim=-1)
    )

    assert torch.allclose(actual, expected)


def test_behavior_metric_matches_interpbench_regression_per_example() -> None:
    circuit = torch.tensor(
        [
            [[99.0], [1.0], [4.0]],
            [[99.0], [2.0], [8.0]],
        ]
    )
    reference = torch.tensor(
        [
            [[98.0], [2.0], [2.0]],
            [[98.0], [1.0], [5.0]],
        ]
    )
    metric = interpbench_mib_behavior_metric(
        case_name="regression_case",
        categorical=False,
    )

    actual = metric(circuit, None, torch.tensor([3, 3]), reference)
    expected = -((circuit[:, 1:, 0] - reference[:, 1:, 0]) ** 2).mean(dim=-1)

    assert torch.allclose(actual, expected)


def test_score_export_preserves_logits_and_attribution_scores() -> None:
    logits = torch.tensor([-1000.0, -2.0, 0.0, 2.0, 1000.0])
    assert torch.equal(mib_scores(logits, semantics="keep_logit"), logits)
    precise_logits = torch.tensor([1.0, 1.0 + 1e-9], dtype=torch.float64)
    assert torch.equal(
        mib_scores(precise_logits, semantics="keep_logit"), precise_logits
    )
    probabilities = torch.tensor([0.0, 0.2, 0.5, 0.8, 1.0])
    assert torch.equal(
        mib_scores(probabilities, semantics="keep_probability"), probabilities
    )
    assert torch.equal(mib_scores(logits, semantics="signed_attribution"), logits)


def test_native_binary_circuit_does_not_expand_qkv_memberships() -> None:
    Node = namedtuple("Node", "module_name head_idx")
    Edge = namedtuple("Edge", "src dest")
    source = Node("blocks.0.hook_resid_pre", None)
    edges = [Edge(source, Node(f"blocks.0.hook_{letter}_input", 0)) for letter in "qkv"]
    graph_data = SimpleNamespace(edge_to_idx={edge: i for i, edge in enumerate(edges)})
    candidate = BinaryCircuitCandidate.from_native(
        "candidate",
        {
            "edges": [
                {
                    "source": {"name": source.module_name, "index": None},
                    "target": {"name": edges[0].dest.module_name, "index": 0},
                }
            ]
        },
    )
    scores = raw_binary_scores_from_native_circuit(candidate, graph_data=graph_data)
    assert scores.tolist() == [1.0, 0.0, 0.0]


def test_curve_areas_match_mib_trapezoidal_formulas() -> None:
    cmd, cpr = _mib_curve_areas(
        (0.0, 0.5, 1.0),
        percentages=(0.0, 0.5, 1.0),
    )

    assert cpr == pytest.approx(0.5)
    assert cmd == pytest.approx(0.5)


def test_ground_truth_size_circuit_is_the_largest_within_the_limit() -> None:
    sizes = (0, 1, 1, 3, 4, 4, 6)

    def evaluate(count):
        found = min(sizes[count], 2)
        return {
            "official_evaluation": {
                "edges": {
                    "true_positive_count": found,
                    "false_positive_count": sizes[count] - found,
                    "false_negative_count": 4 - found,
                }
            }
        }

    assert ground_truth_size_circuit(evaluate, 6)["requested_count"] == 5


def test_native_selection_uses_the_same_rule_at_every_budget() -> None:
    selected, sources, counts = _select_binary_portfolio(
        {"small": (0.9, 1), "large": (0.7, 10)},
        retained_candidate_ids=("small", "large"),
        total_native_edges=10,
        tie_seed=0,
        percentages=(0.1, 1.0),
    )
    assert selected == ("small", "small")
    assert sources == ("native_interpbench_circuit",) * 2
    assert counts == (1, 1)


def test_native_selection_requires_an_actual_candidate_under_each_cap() -> None:
    with pytest.raises(ValueError, match="No circuit fits"):
        _select_binary_portfolio(
            {"candidate": (0.8, 2)},
            retained_candidate_ids=("candidate",),
            total_native_edges=10,
            tie_seed=0,
            percentages=(0.1, 1.0),
        )


def test_native_selection_uses_empty_fallback_and_full_endpoint() -> None:
    ids, sources, counts = _select_binary_portfolio(
        {"candidate": (0.8, 2)},
        retained_candidate_ids=("candidate",),
        total_native_edges=10,
        tie_seed=0,
        percentages=(0.1, 1.0),
        endpoints=True,
    )
    assert ids == ("__empty__", "__full__")
    assert sources == ("empty_fallback", "full_endpoint")
    assert counts == (0, 10)


def test_native_selection_randomizes_only_exact_ties() -> None:
    selected, _, _ = _select_binary_portfolio(
        {"lower": (0.5, 1), "higher": (0.5000000000001, 1)},
        retained_candidate_ids=("lower", "higher"),
        total_native_edges=10,
        tie_seed=0,
        percentages=(0.1, 1.0),
    )
    assert selected == ("higher", "higher")


@pytest.mark.parametrize(
    ("scores", "semantics", "message"),
    [
        ([0.2, 1.1], "keep_probability", "closed unit interval"),
        ([float("nan")], "signed_attribution", "finite vector"),
        ([[0.2]], "keep_logit", "finite vector"),
    ],
)
def test_score_export_rejects_invalid_vectors(scores, semantics, message) -> None:
    with pytest.raises(ValueError, match=message):
        mib_scores(torch.tensor(scores), semantics=semantics)


@pytest.fixture(params=[False, True], ids=["regression", "categorical"])
def model_case(request):
    from auto_circuit.utils.graph_utils import patchable_model
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from mi.data.interpbench import PassthroughTokenizer

    torch.manual_seed(17)
    model = HookedTransformer(
        HookedTransformerConfig(
            n_layers=2,
            n_heads=2,
            d_model=8,
            d_head=4,
            d_mlp=12,
            n_ctx=4,
            d_vocab=7,
            act_fn="relu",
            device="cpu",
            use_attn_result=True,
            use_split_qkv_input=True,
            use_hook_mlp_in=True,
        )
    )
    model.tokenizer = PassthroughTokenizer()
    model.cfg.tokenizer_prepends_bos = True
    patch_model = patchable_model(
        model, factorized=True, separate_qkv=True, slice_output="not_first_seq"
    )
    edges = sorted(patch_model.edges, key=lambda edge: edge.name)
    graph_data = SimpleNamespace(edge_to_idx={edge: i for i, edge in enumerate(edges)})
    clean = torch.randint(0, 7, (3, 4))
    clean[:, 0] = 0
    corrupt = (clean + 1) % 7
    corrupt[:, 0] = 0
    with torch.inference_mode():
        reference = patch_model(clean)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(clean, corrupt, reference), batch_size=2
    )
    return SimpleNamespace(
        model=model,
        patch_model=patch_model,
        edges=edges,
        graph_data=graph_data,
        clean=clean,
        corrupt=corrupt,
        reference=reference,
        loader=loader,
        metric=interpbench_mib_behavior_metric(
            case_name="tiny_case", categorical=request.param
        ),
    )


def _literal_references(case):
    namespace = load_official_mib_api().evaluate_area_under_curve.__globals__
    baseline = namespace["evaluate_baseline"]
    evaluate_graph = namespace["evaluate_graph"]
    graph = namespace["Graph"].from_model(case.model)
    with patched_eap_runtime(case.model):
        full = baseline(case.model, case.loader, case.metric, quiet=True)
        graph.apply_topn(0, True)
        empty = evaluate_graph(
            case.model,
            graph,
            case.loader,
            case.metric,
            quiet=True,
            intervention="patching",
            intervention_dataloader=None,
            optimal_ablation_path=None,
        )
    return full, empty


def test_native_replay_preserves_masks_and_all_examples(model_case) -> None:
    from auto_circuit.types import AblationType
    from auto_circuit.utils.ablation_activations import src_ablations
    from auto_circuit.utils.graph_utils import patch_mode

    case = model_case
    patch_model, edges = case.patch_model, case.edges
    q_index = next(
        i
        for i, edge in enumerate(edges)
        if edge.dest.module_name == "blocks.0.hook_q_input" and edge.dest.head_idx == 0
    )
    masks = {
        "empty": torch.zeros(len(edges)),
        "full": torch.ones(len(edges)),
        "disconnected_q": torch.nn.functional.one_hot(
            torch.tensor(q_index), len(edges)
        ).float(),
        "partial": (torch.arange(len(edges)) % 3 == 0).float(),
    }
    original_slice = patch_model.out_slice
    baseline, empty, actual, example_scores = _native_candidate_faithfulness(
        patch_model,
        graph_data=case.graph_data,
        raw_binary_scores_by_candidate=masks,
        dataloader=case.loader,
        metric=case.metric,
    )
    assert patch_model.out_slice == original_slice
    expected_full, expected_empty = _literal_references(case)
    torch.testing.assert_close(baseline, expected_full)
    torch.testing.assert_close(empty, expected_empty)
    for name, mask in masks.items():
        with torch.inference_mode():
            patch = src_ablations(patch_model, case.corrupt, AblationType.RESAMPLE)
            with patch_mode(
                patch_model,
                patch,
                edges=[edge for edge, keep in zip(edges, mask) if not keep],
            ):
                outputs = patch_model(case.clean)
            values = case.metric(outputs, None, torch.full((3,), 4), case.reference)
        torch.testing.assert_close(torch.tensor(example_scores[name]), values.cpu())
        expected = (values.mean().item() - empty.mean().item()) / (
            baseline.mean().item() - empty.mean().item()
        )
        assert actual[name][0] == pytest.approx(expected, abs=1e-6)
        assert actual[name][1] == int(mask.sum())
    assert actual["full"][0] == pytest.approx(1.0, abs=1e-6)


def test_native_portfolio_retains_reference_and_circuit_measurements(model_case):
    case = model_case
    all_edges = frozenset(
        (
            edge.src.module_name,
            edge.src.head_idx,
            edge.dest.module_name,
            edge.dest.head_idx,
        )
        for edge in case.edges
    )
    result = evaluate_binary_circuit_portfolio(
        case.patch_model,
        case.patch_model,
        candidates=[
            BinaryCircuitCandidate("empty", frozenset()),
            BinaryCircuitCandidate("full", all_edges),
        ],
        graph_data=case.graph_data,
        validation_dataloader=case.loader,
        test_dataloader=case.loader,
        validation_metric=case.metric,
        test_metric=case.metric,
        tie_seed=0,
    )
    full, empty = _literal_references(case)
    for split in ("validation", "test"):
        torch.testing.assert_close(
            torch.tensor(getattr(result, f"{split}_baseline_example_scores")), full
        )
        torch.testing.assert_close(
            torch.tensor(getattr(result, f"{split}_empty_example_scores")), empty
        )
        assert getattr(result, f"{split}_empty_score") == pytest.approx(
            empty.mean().item()
        )
        measurements = getattr(result, f"{split}_example_scores_by_candidate")
        assert all(len(values) == 3 for values in measurements.values())
    assert result.selected_candidate_ids[-1] == "full"
    assert result.percentages == MIB_OFFICIAL_PERCENTAGES
    assert "test_corrupted_score" not in result.to_dict()


def test_native_reference_gap_can_be_small_and_nonzero(model_case):
    case = model_case

    def scaled_metric(*args):
        return case.metric(*args) * 1e-14

    baseline, empty, results, _ = _native_candidate_faithfulness(
        case.patch_model,
        graph_data=case.graph_data,
        raw_binary_scores_by_candidate={"full": torch.ones(len(case.edges))},
        dataloader=case.loader,
        metric=scaled_metric,
    )
    assert 0 < abs((baseline.mean() - empty.mean()).item()) < 1e-12
    assert results["full"][0] == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("sampler", ["top_k", "greedy"])
@pytest.mark.parametrize("score_transform", ["identity", "absolute"])
def test_scored_curve_matches_literal_official_values_and_executed_masks(
    model_case, sampler, score_transform, monkeypatch
):
    case = model_case
    names = tuple(autocircuit_edge_to_mib_name(edge) for edge in case.edges)
    scores = torch.arange(1, len(names) + 1, dtype=torch.float32)
    scores[names.index("input->logits")] = -1000
    actual = evaluate_official_mib_score_vector(
        case.model,
        raw_scores=scores,
        graph_data=case.graph_data,
        dataloader=case.loader,
        metric=case.metric,
        sampler=sampler,
        score_transform=score_transform,
    )
    evaluator = load_official_mib_api().evaluate_area_under_curve
    namespace = evaluator.__globals__
    evaluate_baseline = namespace["evaluate_baseline"]
    evaluate_graph = namespace["evaluate_graph"]
    baselines, traces, memberships = [], [], []

    def observed_baseline(*args, **kwargs):
        values = evaluate_baseline(*args, **kwargs)
        baselines.append(values)
        return values

    def observed_graph(model, graph, *args, **kwargs):
        values = evaluate_graph(model, graph, *args, **kwargs)
        traces.append(values)
        memberships.append(
            tuple(i for i, name in enumerate(names) if graph.edges[name].in_graph)
        )
        return values

    with monkeypatch.context() as patch:
        patch.setitem(namespace, "evaluate_baseline", observed_baseline)
        patch.setitem(namespace, "evaluate_graph", observed_graph)
        graph = namespace["Graph"].from_model(case.model)
        for name, score in zip(names, scores, strict=True):
            graph.edges[name].score = score.item()
        with patched_eap_runtime(case.model):
            expected = evaluator(
                case.model,
                graph,
                case.loader,
                case.metric,
                quiet=True,
                level="edge",
                log_scale=False,
                absolute=score_transform == "absolute",
                intervention="patching",
                apply_greedy=sampler == "greedy",
            )
        assert actual.cmd == pytest.approx(expected[2])
        assert actual.cpr == pytest.approx(expected[1])
        for curve in ("cmd", "cpr"):
            assert getattr(actual, f"{curve}_faithfulnesses") == pytest.approx(
                expected[4]
            )
            assert getattr(actual, f"{curve}_selected_raw_edge_indices") == tuple(
                memberships[1:]
            )
            torch.testing.assert_close(
                torch.tensor(getattr(actual, f"{curve}_example_scores")),
                torch.stack(traces[1:]),
            )
        torch.testing.assert_close(torch.tensor(actual.empty_example_scores), traces[0])
        torch.testing.assert_close(
            torch.tensor(actual.baseline_example_scores), baselines[-1]
        )
    assert actual.score_transform == score_transform
    assert actual.cmd_selected_raw_edge_indices == actual.cpr_selected_raw_edge_indices
    assert len(actual.cmd_example_scores) == len(MIB_OFFICIAL_PERCENTAGES)


def test_scored_observer_restores_official_namespace_on_error(model_case, monkeypatch):
    import mi.evaluation.interpbench_mib_cmd_cpr as adapter

    official = load_official_mib_api()
    namespace = official.evaluate_area_under_curve.__globals__
    baseline, evaluate_graph = (
        namespace["evaluate_baseline"],
        namespace["evaluate_graph"],
    )
    monkeypatch.setattr(adapter, "load_official_mib_api", lambda: official)

    def failing_metric(*args):
        raise ValueError("metric failed")

    case = model_case
    with pytest.raises(ValueError, match="metric failed"):
        evaluate_official_mib_score_vector(
            case.model,
            raw_scores=torch.ones(len(case.edges)),
            graph_data=case.graph_data,
            dataloader=case.loader,
            metric=failing_metric,
        )
    assert namespace["evaluate_baseline"] is baseline
    assert namespace["evaluate_graph"] is evaluate_graph
