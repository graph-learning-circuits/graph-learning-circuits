"""Evaluate InterpBench circuits with MIB's CMD and CPR and with edge ROC curves."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from mi.evaluation.mib_official_source import official_mib_source_identity
from mi.evaluation.official_mib_api import (
    MIB_OFFICIAL_PERCENTAGES,
    load_official_mib_api,
)

ScoreSemantics = Literal[
    "signed_attribution",
    "keep_logit",
    "keep_probability",
]
Sampler = Literal["top_k", "greedy"]
ScoreTransform = Literal["identity", "absolute"]


def _absolute_selection(score_transform: ScoreTransform) -> bool:
    if score_transform not in ("identity", "absolute"):
        raise ValueError(
            f"Unknown score_transform {score_transform!r}. Expected 'identity' or 'absolute'."
        )
    return score_transform == "absolute"


@dataclass(frozen=True)
class InterpBenchMIBScoreResult:
    """CMD, CPR, and metric values per example for one vector of edge scores."""

    cmd: float
    cpr: float
    cmd_faithfulnesses: tuple[float, ...]
    cpr_faithfulnesses: tuple[float, ...]
    percentages: tuple[float, ...]
    raw_edge_count: int
    source_identity: Mapping[str, str]
    sampler: Sampler
    score_transform: ScoreTransform
    cmd_selected_raw_edge_indices: tuple[tuple[int, ...], ...]
    cpr_selected_raw_edge_indices: tuple[tuple[int, ...], ...]
    cmd_example_scores: tuple[tuple[float, ...], ...]
    cpr_example_scores: tuple[tuple[float, ...], ...]
    baseline_example_scores: tuple[float, ...]
    empty_example_scores: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BinaryCircuitCandidate:
    """One binary circuit from a circuit method, before InterpBench's head-promotion rule."""

    candidate_id: str
    selected_native_edges: frozenset[tuple[str, int | None, str, int | None]]

    @classmethod
    def from_native(
        cls, candidate_id: str, circuit: Mapping[str, object]
    ) -> BinaryCircuitCandidate:
        edges = circuit.get("edges")
        if not isinstance(edges, list):
            raise ValueError("Expected the circuit to contain a list of edges.")
        return cls(candidate_id, frozenset(_edge_identity(edge) for edge in edges))


@dataclass(frozen=True)
class BinaryCircuitPortfolioResult:
    """Test CMD and CPR of binary circuits selected on validation data."""

    cmd: float
    cpr: float
    percentages: tuple[float, ...]
    validation_faithfulness_by_candidate: Mapping[str, float]
    selected_candidate_ids: tuple[str, ...]
    selected_candidate_sources: tuple[str, ...]
    selected_native_edge_counts: tuple[int, ...]
    test_faithfulnesses: tuple[float, ...]
    validation_baseline_score: float
    validation_empty_score: float
    test_baseline_score: float
    test_empty_score: float
    validation_baseline_example_scores: tuple[float, ...]
    validation_empty_example_scores: tuple[float, ...]
    validation_example_scores_by_candidate: Mapping[str, tuple[float, ...]]
    test_baseline_example_scores: tuple[float, ...]
    test_empty_example_scores: tuple[float, ...]
    test_example_scores_by_candidate: Mapping[str, tuple[float, ...]]
    tie_seed: int
    source_identity: Mapping[str, str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _slice_interpbench_outputs(
    values: Tensor,
    *,
    case_name: str,
    categorical: bool,
) -> Tensor:
    if "ioi" in case_name.lower():
        result = values[:, -1]
    else:
        result = values[:, 1:]
    if not categorical:
        result = result[..., 0]
    return result


def interpbench_mib_behavior_metric(
    *,
    case_name: str,
    categorical: bool,
) -> Callable[[Tensor, Tensor | None, Tensor, Tensor], Tensor]:
    """Return the negative of InterpBench's validation loss as an MIB metric.

    The dataloader label is the full model's output on the same clean example.
    Categorical cases use InterpBench's KL divergence and numerical cases use
    its squared error.
    The metric negates the loss because MIB's faithfulness normalization expects
    higher values to be better.
    """

    def metric(
        circuit_logits: Tensor,
        _clean_logits: Tensor | None,
        _input_lengths: Tensor,
        clean_reference_logits: Tensor,
    ) -> Tensor:
        circuit = _slice_interpbench_outputs(
            circuit_logits,
            case_name=case_name,
            categorical=categorical,
        )
        reference = _slice_interpbench_outputs(
            clean_reference_logits.to(circuit.device),
            case_name=case_name,
            categorical=categorical,
        )
        if circuit.shape != reference.shape:
            raise ValueError(
                "Expected circuit and reference outputs of the same shape, got "
                f"{tuple(circuit.shape)} and {tuple(reference.shape)}."
            )
        if categorical:
            losses = torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(circuit, dim=-1),
                torch.nn.functional.softmax(reference, dim=-1),
                reduction="none",
            ).sum(dim=-1)
        else:
            losses = (circuit - reference).square()
        while losses.ndim > 1:
            losses = losses.mean(dim=-1)
        return -losses

    return metric


def mib_scores(scores: Tensor, *, semantics: ScoreSemantics) -> Tensor:
    """Check edge scores against ``semantics`` and return them unchanged."""
    values = scores.detach()
    if values.ndim != 1 or not bool(torch.isfinite(values).all()):
        raise ValueError("Edge scores must be one finite vector.")
    if semantics == "keep_logit":
        return values
    if semantics == "keep_probability":
        if bool(((values < 0.0) | (values > 1.0)).any()):
            raise ValueError("Keep probabilities must lie in the closed unit interval.")
        return values
    if semantics == "signed_attribution":
        return values
    raise ValueError(f"Unsupported score semantics {semantics!r}.")


def _eap_edge_names(graph_data: Any) -> tuple[str, ...]:
    from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name

    names = {
        index: autocircuit_edge_to_mib_name(edge)
        for edge, index in graph_data.edge_to_idx.items()
    }
    if set(names) != set(range(len(graph_data.edge_to_idx))):
        raise ValueError("Raw edge indices must be unique and contiguous.")
    ordered = tuple(names[index] for index in range(len(names)))
    if len(set(ordered)) != len(ordered):
        raise ValueError("Raw edges do not map one-to-one to EAP edges.")
    return ordered


def _scored_eap_graph(
    model: Any,
    *,
    raw_scores: Tensor,
    graph_data: Any,
) -> Any:
    from eap.graph import Graph

    graph = Graph.from_model(model)
    names = _eap_edge_names(graph_data)
    if set(names) != set(graph.edges):
        raise ValueError("Raw edges must match the edges of the EAP graph.")
    if raw_scores.shape != (len(names),) or not bool(torch.isfinite(raw_scores).all()):
        raise ValueError("The EAP graph requires one finite score per raw edge.")
    for name, score in zip(names, raw_scores.detach().cpu().tolist(), strict=True):
        graph.edges[name].score = score
    return graph


def structural_membership(context: Any, selected: Sequence[int]) -> dict[str, object]:
    """Build a circuit from a binary edge mask and evaluate it with ``structural_circuit``."""
    from mi.evaluation.official_interpbench_evaluation import _scores_to_prune_scores

    masks = _scores_to_prune_scores(
        patch_model=context.patch_model,
        patch_identities=context.patch_edge_identities,
        scores=selected,
    )
    circuit = context.api.build_circuit(context.patch_model, masks, 0.5)
    return {
        "selected_raw_edge_indices": [i for i, v in enumerate(selected) if v],
        **structural_circuit(context, circuit),
    }


def structural_circuit(context: Any, circuit: Any) -> dict[str, object]:
    """Return FPR, TPR, and edge confusion counts after InterpBench's head-promotion rule."""
    result = context.api.calculate_fpr_and_tpr(
        circuit,
        context.gt_circuit,
        context.full_circuit,
        verbose=False,
        promote_to_heads=True,
        print_summary=False,
    ).edges
    return {
        "fpr": float(result.fpr),
        "tpr": float(result.tpr),
        "official_evaluation": {
            "edges": {
                f"{name}_count": len(getattr(result, name))
                for name in (
                    "true_positive",
                    "false_positive",
                    "true_negative",
                    "false_negative",
                )
            }
        },
    }


def ground_truth_size_circuit(
    evaluate: Callable[[int], dict[str, object]], count: int
) -> dict[str, object]:
    """Return the largest circuit with at most as many edges as the ground-truth circuit after InterpBench's head-promotion rule.

    The function uses binary search, so the number of edges after the head-promotion
    rule must not decrease as ``evaluate`` selects more edges or gates.
    """
    low, high = 0, count
    while low < high:
        middle = (low + high + 1) // 2
        edges = evaluate(middle)["official_evaluation"]["edges"]
        if edges["false_positive_count"] <= edges["false_negative_count"]:
            low = middle
        else:
            high = middle - 1
    return {"requested_count": low, **evaluate(low)}


def select_eap_circuit(
    graph: Any, count: int, *, sampler: Sampler, absolute: bool
) -> None:
    """Select ``count`` edges of ``graph`` in place with top-k or backward greedy sampling.

    The function calls MIB's EAP graph methods with pruning enabled.
    """
    if sampler == "greedy":
        graph.apply_greedy(count, absolute=absolute, prune=True)
    elif sampler == "top_k":
        graph.apply_topn(count, absolute=absolute, prune=True)
    else:
        raise ValueError(
            f"Unknown sampling method {sampler!r}. Expected 'top_k' or 'greedy'."
        )


def evaluate_mib_structural_curve(
    context: Any,
    raw_scores: Tensor,
    *,
    sampler: Sampler,
    score_transform: ScoreTransform = "identity",
) -> dict[str, object]:
    """Select one circuit at each MIB sparsity level and evaluate it against the ground-truth circuit.

    The evaluation applies InterpBench's head-promotion rule.
    The function also evaluates the largest circuit with at most as many edges as the
    ground-truth circuit.
    """
    from mi.evaluation.interpbench_structural import summarize_circuit_curve

    load_official_mib_api()
    absolute = _absolute_selection(score_transform)
    graph = _scored_eap_graph(
        context.ll_model, raw_scores=raw_scores, graph_data=context.graph_data
    )
    names = _eap_edge_names(context.graph_data)

    def evaluate(count: int) -> dict[str, object]:
        select_eap_circuit(graph, count, sampler=sampler, absolute=absolute)
        selected = [int(graph.edges[name].in_graph) for name in names]
        return structural_membership(context, selected)

    points = []
    for fraction in MIB_OFFICIAL_PERCENTAGES:
        count = math.ceil(fraction * len(graph.edges))
        points.append(
            {"fraction": fraction, "requested_count": count, **evaluate(count)}
        )
    return {
        "protocol": "ten_budget_circuits_with_InterpBench_promotion",
        "sampler": sampler,
        "score_transform": score_transform,
        "budget_unit": "native_edge",
        "rounding": "ceil",
        "points": points,
        "ground_truth_size": ground_truth_size_circuit(evaluate, len(graph.edges)),
        "summary": summarize_circuit_curve(points),
        "source_identity": official_mib_source_identity(),
    }


def evaluate_official_mib_score_vector(
    model: Any,
    *,
    raw_scores: Tensor,
    graph_data: Any,
    dataloader: Any,
    metric: Callable[..., Tensor],
    sampler: Sampler = "top_k",
    score_transform: ScoreTransform = "identity",
    quiet: bool = True,
) -> InterpBenchMIBScoreResult:
    """Compute CMD and CPR for one vector of edge scores with MIB's evaluation."""
    from mi.evaluation.mib_methods import patched_eap_runtime

    official = load_official_mib_api()
    absolute = _absolute_selection(score_transform)
    graph = _scored_eap_graph(
        model,
        raw_scores=raw_scores,
        graph_data=graph_data,
    )
    names = _eap_edge_names(graph_data)
    evaluator = official.evaluate_area_under_curve
    namespace = evaluator.__globals__
    evaluate_graph = namespace["evaluate_graph"]
    evaluate_baseline = namespace["evaluate_baseline"]
    baselines, trace, memberships = [], [], []

    def observed_baseline(*args, **kwargs):
        values = evaluate_baseline(*args, **kwargs)
        baselines.append(tuple(values.tolist()))
        return values

    def observed_graph(model, graph, *args, **kwargs):
        values = evaluate_graph(model, graph, *args, **kwargs)
        trace.append(tuple(values.tolist()))
        memberships.append(
            tuple(i for i, name in enumerate(names) if graph.edges[name].in_graph)
        )
        return values

    # Each call loads a new copy of the MIB module, so the wrappers affect only
    # this evaluation.
    namespace["evaluate_graph"] = observed_graph
    namespace["evaluate_baseline"] = observed_baseline
    try:
        with patched_eap_runtime(model):
            result = evaluator(
                model,
                graph,
                dataloader,
                metric,
                quiet=quiet,
                level="edge",
                log_scale=False,
                absolute=absolute,
                intervention="patching",
                apply_greedy=sampler == "greedy",
            )
    finally:
        namespace["evaluate_graph"] = evaluate_graph
        namespace["evaluate_baseline"] = evaluate_baseline
    if len(trace) != 1 + len(MIB_OFFICIAL_PERCENTAGES):
        raise RuntimeError("MIB must evaluate the empty circuit and ten circuits.")
    cpr = float(result[1])
    cmd = float(result[2])
    faithfulnesses = tuple(float(value) for value in result[4])
    if not all(math.isfinite(value) for value in (cpr, cmd, *faithfulnesses)):
        raise RuntimeError("MIB evaluation returned a non-finite value.")
    return InterpBenchMIBScoreResult(
        cmd=cmd,
        cpr=cpr,
        cmd_faithfulnesses=faithfulnesses,
        cpr_faithfulnesses=faithfulnesses,
        percentages=tuple(float(value) for value in MIB_OFFICIAL_PERCENTAGES),
        raw_edge_count=len(names),
        source_identity=official_mib_source_identity(),
        sampler=sampler,
        score_transform=score_transform,
        cmd_selected_raw_edge_indices=tuple(memberships[1:]),
        cpr_selected_raw_edge_indices=tuple(memberships[1:]),
        cmd_example_scores=tuple(trace[1:]),
        cpr_example_scores=tuple(trace[1:]),
        baseline_example_scores=baselines[0],
        empty_example_scores=trace[0],
    )


def _edge_identity(
    value: Mapping[str, object],
) -> tuple[str, int | None, str, int | None]:
    source = value.get("source")
    target = value.get("target")
    if not isinstance(source, Mapping) or not isinstance(target, Mapping):
        raise ValueError("Expected edge 'source' and 'target' to be mappings.")
    source_index = source.get("index")
    target_index = target.get("index")
    return (
        str(source.get("name")),
        None if source_index is None else int(source_index),
        str(target.get("name")),
        None if target_index is None else int(target_index),
    )


def raw_binary_scores_from_native_circuit(
    candidate: BinaryCircuitCandidate, *, graph_data: Any
) -> Tensor:
    """Return a vector that is 1 for each raw edge in the circuit and 0 elsewhere.

    The function does not apply InterpBench's head-promotion rule, so a query, key,
    or value edge selects only itself.
    """
    by_identity = {
        (
            edge.src.module_name,
            edge.src.head_idx,
            edge.dest.module_name,
            edge.dest.head_idx,
        ): index
        for edge, index in graph_data.edge_to_idx.items()
    }
    if len(by_identity) != len(graph_data.edge_to_idx):
        raise ValueError("Raw edge identifiers are not unique.")
    unknown = candidate.selected_native_edges - by_identity.keys()
    if unknown:
        raise ValueError(
            f"Circuit edges are not in the graph: {sorted(unknown, key=repr)}."
        )
    scores = torch.zeros(len(by_identity), dtype=torch.float32)
    for identity in candidate.selected_native_edges:
        scores[by_identity[identity]] = 1.0
    return scores


@torch.inference_mode()
def _native_candidate_faithfulness(
    model: Any,
    *,
    graph_data: Any,
    raw_binary_scores_by_candidate: Mapping[str, Tensor],
    dataloader: Any,
    metric: Callable[..., Tensor],
) -> tuple[Tensor, Tensor, dict[str, tuple[float, int]], dict[str, tuple[float, ...]]]:
    """Return reference metric values and the faithfulness of each binary circuit.

    The circuits run with auto-circuit's tree patching and resample ablation.
    The full model and empty circuit references come from MIB's evaluation.
    """
    from auto_circuit.data import PromptPairBatch
    from auto_circuit.prune import run_circuits
    from auto_circuit.types import AblationType, PatchType

    from mi.evaluation.official_mib_references import official_mib_references

    reference_batches = list(dataloader)
    batches = [
        PromptPairBatch(index, 0, clean, corrupt, reference, reference)
        for index, (clean, corrupt, reference) in enumerate(reference_batches)
    ]

    def example_metrics(outputs: Mapping[int, Tensor]) -> Tensor:
        return torch.cat(
            [
                metric(
                    outputs[batch.key],
                    None,
                    torch.full((len(batch.clean),), batch.clean.shape[1]),
                    batch.answers,
                ).cpu()
                for batch in batches
            ]
        )

    baseline, empty = official_mib_references(
        model.wrapped_model, reference_batches, metric
    )
    empty_score = empty.mean().item()
    denominator = baseline.mean().item() - empty_score
    results = {}
    example_scores = {}
    original_slice = model.out_slice
    model.out_slice = (slice(None),)
    try:
        for candidate_id, raw_scores in raw_binary_scores_by_candidate.items():
            scores = model.new_prune_scores()
            for edge, index in graph_data.edge_to_idx.items():
                scores[edge.dest.module_name][edge.patch_idx] = raw_scores[index]
            count = int(raw_scores.sum().item())
            outputs = run_circuits(
                model,
                batches,
                [count],
                scores,
                patch_type=PatchType.TREE_PATCH,
                ablation_type=AblationType.RESAMPLE,
            )
            if set(outputs) != {count}:
                raise RuntimeError("Expected run_circuits to keep the circuit size.")
            for name, mask in model.patch_masks.items():
                if not torch.equal(1 - mask, scores[name]):
                    raise RuntimeError(
                        "Expected run_circuits to keep the circuit edges."
                    )
            values = example_metrics(outputs[count])
            faithfulness = (values.mean().item() - empty_score) / denominator
            if not math.isfinite(faithfulness):
                raise RuntimeError(f"Non-finite faithfulness for {candidate_id!r}.")
            results[candidate_id] = (faithfulness, count)
            example_scores[candidate_id] = tuple(values.tolist())
    finally:
        model.out_slice = original_slice
    return baseline, empty, results, example_scores


def _select_binary_portfolio(
    validation_results: Mapping[str, tuple[float, int]],
    *,
    retained_candidate_ids: Sequence[str],
    total_native_edges: int,
    tie_seed: int,
    percentages: Sequence[float] = MIB_OFFICIAL_PERCENTAGES,
    endpoints: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...]]:
    """Select one circuit for each sparsity level from the circuits within its edge limit.

    The function picks the circuit with the lowest ``abs(1 - f) - f``, where ``f``
    is the validation faithfulness.
    A random choice seeded by ``tie_seed`` breaks exact ties.
    If ``endpoints`` is True, the function selects the full model at sparsity level 1
    and the empty circuit at each level that no circuit fits.
    """
    if total_native_edges <= 0:
        raise ValueError("Expected a positive edge count.")
    retained = tuple(str(candidate_id) for candidate_id in retained_candidate_ids)
    if not retained or len(set(retained)) != len(retained):
        raise ValueError("Circuit IDs must be nonempty and unique.")
    missing = sorted(set(retained) - set(validation_results))
    if missing:
        raise ValueError(f"Validation results are missing for circuits {missing}.")

    rng = random.Random(int(tie_seed))
    selected_ids: list[str] = []
    selected_sources: list[str] = []
    selected_native_counts: list[int] = []
    for percentage in percentages:
        resolved_percentage = float(percentage)
        if not 0.0 < resolved_percentage <= 1.0:
            raise ValueError("Sparsity levels must lie in (0, 1].")
        cap = int(resolved_percentage * total_native_edges)
        eligible = [
            candidate_id
            for candidate_id in retained
            if validation_results[candidate_id][1] <= cap
        ]
        full = resolved_percentage == 1.0
        if endpoints and (full or not eligible):
            selected_ids.append("__full__" if full else "__empty__")
            selected_sources.append("full_endpoint" if full else "empty_fallback")
            selected_native_counts.append(total_native_edges if full else 0)
            continue
        if not eligible:
            raise ValueError(
                f"No circuit fits the {resolved_percentage:g} sparsity level."
            )
        objective = {
            candidate_id: abs(1.0 - validation_results[candidate_id][0])
            - validation_results[candidate_id][0]
            for candidate_id in eligible
        }
        best_value = min(objective.values())
        chosen = rng.choice(
            sorted(
                candidate_id
                for candidate_id in eligible
                if objective[candidate_id] == best_value
            )
        )
        source = "native_interpbench_circuit"
        selected_ids.append(chosen)
        selected_sources.append(source)
        selected_native_counts.append(int(validation_results[chosen][1]))
    return (
        tuple(selected_ids),
        tuple(selected_sources),
        tuple(selected_native_counts),
    )


def _mib_curve_areas(
    faithfulnesses: Sequence[float],
    *,
    percentages: Sequence[float] = MIB_OFFICIAL_PERCENTAGES,
) -> tuple[float, float]:
    """Return CMD and CPR with the trapezoidal formulas from MIB's evaluation code."""
    if len(faithfulnesses) != len(percentages) or len(faithfulnesses) < 2:
        raise ValueError("Expected one faithfulness value per sparsity level.")
    cpr = 0.0
    cmd = 0.0
    for index in range(len(faithfulnesses) - 1):
        width = float(percentages[index + 1]) - float(percentages[index])
        left = float(faithfulnesses[index])
        right = float(faithfulnesses[index + 1])
        cpr += width * (left + right) / 2.0
        cmd += width * (abs(1.0 - left) + abs(1.0 - right)) / 2.0
    return float(cmd), float(cpr)


def evaluate_binary_circuit_portfolio(
    validation_model: Any,
    test_model: Any,
    *,
    candidates: Sequence[BinaryCircuitCandidate],
    graph_data: Any,
    validation_dataloader: Any,
    test_dataloader: Any,
    validation_metric: Callable[..., Tensor],
    test_metric: Callable[..., Tensor],
    tie_seed: int,
    endpoints: bool = False,
) -> BinaryCircuitPortfolioResult:
    """Select binary circuits on validation data and compute CMD and CPR on test data.

    ``endpoints`` is passed to ``_select_binary_portfolio``.
    """
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("Circuit IDs must be unique.")
    retained_candidate_ids = tuple(by_id)
    raw_scores = {
        candidate_id: raw_binary_scores_from_native_circuit(
            candidate,
            graph_data=graph_data,
        )
        for candidate_id, candidate in by_id.items()
    }
    validation_baseline, validation_empty, validation_results, validation_scores = (
        _native_candidate_faithfulness(
            validation_model,
            graph_data=graph_data,
            raw_binary_scores_by_candidate=raw_scores,
            dataloader=validation_dataloader,
            metric=validation_metric,
        )
    )
    selected_ids, selected_sources, selected_native_counts = _select_binary_portfolio(
        validation_results,
        retained_candidate_ids=retained_candidate_ids,
        total_native_edges=len(graph_data.edge_to_idx),
        tie_seed=tie_seed,
        endpoints=endpoints,
    )
    selected_raw_scores = {
        key: raw_scores[key] for key in set(selected_ids) if key in raw_scores
    }
    test_baseline, test_empty, test_results, test_scores = (
        _native_candidate_faithfulness(
            test_model,
            graph_data=graph_data,
            raw_binary_scores_by_candidate=selected_raw_scores,
            dataloader=test_dataloader,
            metric=test_metric,
        )
    )
    for candidate_id, values, faithfulness, count in (
        ("__empty__", test_empty, 0.0, 0),
        ("__full__", test_baseline, 1.0, len(graph_data.edge_to_idx)),
    ):
        if candidate_id in selected_ids:
            test_results[candidate_id] = faithfulness, count
            test_scores[candidate_id] = tuple(values.tolist())
    test_faithfulnesses = tuple(
        float(test_results[candidate_id][0]) for candidate_id in selected_ids
    )
    cmd, cpr = _mib_curve_areas(test_faithfulnesses)
    return BinaryCircuitPortfolioResult(
        cmd=cmd,
        cpr=cpr,
        percentages=tuple(float(value) for value in MIB_OFFICIAL_PERCENTAGES),
        validation_faithfulness_by_candidate={
            candidate_id: float(result[0])
            for candidate_id, result in validation_results.items()
        },
        selected_candidate_ids=tuple(selected_ids),
        selected_candidate_sources=tuple(selected_sources),
        selected_native_edge_counts=tuple(selected_native_counts),
        test_faithfulnesses=test_faithfulnesses,
        validation_baseline_score=validation_baseline.mean().item(),
        validation_empty_score=validation_empty.mean().item(),
        test_baseline_score=test_baseline.mean().item(),
        test_empty_score=test_empty.mean().item(),
        validation_baseline_example_scores=tuple(validation_baseline.tolist()),
        validation_empty_example_scores=tuple(validation_empty.tolist()),
        validation_example_scores_by_candidate=validation_scores,
        test_baseline_example_scores=tuple(test_baseline.tolist()),
        test_empty_example_scores=tuple(test_empty.tolist()),
        test_example_scores_by_candidate=test_scores,
        tie_seed=int(tie_seed),
        source_identity=official_mib_source_identity(),
    )
