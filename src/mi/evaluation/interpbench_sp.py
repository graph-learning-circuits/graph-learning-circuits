"""Evaluate the gates learned by Subnetwork Probing at the MIB sparsity levels."""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import networkx as nx
import torch

from mi.evaluation.interpbench_mib_cmd_cpr import (
    Sampler,
    ScoreTransform,
    _absolute_selection,
    _mib_curve_areas,
    ground_truth_size_circuit,
    structural_circuit,
)
from mi.evaluation.official_mib_api import MIB_OFFICIAL_PERCENTAGES
from mi.evaluation.official_mib_references import official_mib_references


def _parameters(masked_model: Any) -> Mapping[str, torch.Tensor]:
    if hasattr(masked_model, "_mask_parameter_dict"):
        return masked_model._mask_parameter_dict
    return masked_model._mask_logits_dict


def load_sp_model(model: Any, retained: Mapping[str, Any]) -> Any:
    """Build InterpBench's Subnetwork Probing model and load saved gate logits into it."""
    from subnetwork_probing.masked_transformer import EdgeLevelMaskedTransformer
    from subnetwork_probing.train import NodeLevelMaskedTransformer

    classes = {
        "subnetwork_probing_edgewise": EdgeLevelMaskedTransformer,
        "subnetwork_probing_nodewise": NodeLevelMaskedTransformer,
    }
    masked = classes[retained["method_id"]](
        model, **{key: retained[key] for key in ("beta", "gamma", "zeta")}
    ).to(next(model.parameters()).device)
    parameters = _parameters(masked)
    if parameters.keys() != retained["logits"].keys():
        raise ValueError("Saved Subnetwork Probing gate names do not match the model.")
    if getattr(masked, "hook_point_to_parents", {}) != retained["parents"]:
        raise ValueError(
            "Saved Subnetwork Probing parent order does not match the model."
        )
    with torch.no_grad():
        for name, value in parameters.items():
            saved = retained["logits"][name]
            if saved.shape != value.shape or not torch.isfinite(saved).all():
                raise ValueError(
                    f"Invalid saved Subnetwork Probing gate tensor {name!r}."
                )
            value.copy_(saved)
    masked.eval()
    return masked


def _logits(masked_model: Any) -> torch.Tensor:
    return torch.cat(
        [
            value.detach().reshape(-1).double()
            for value in _parameters(masked_model).values()
        ]
    )


def _sp_endpoint(hook: str, head: int) -> str:
    if hook in ("hook_embed", "hook_pos_embed"):
        return hook
    layer = int(hook.split(".")[1])
    if "resid_pre" in hook:
        return "hook_embed"
    if "resid_post" in hook:
        return "logits"
    return f"m{layer}" if "mlp" in hook else f"a{layer}.h{head}"


def sp_gate_edges(masked_model: Any) -> tuple[tuple[str, str], ...]:
    """Return the source and target node of each gate of an edgewise Subnetwork Probing model.

    The edges follow the flattened gate order.
    The query, key, and value gates of one head stay separate edges with the same endpoints.
    """
    edges = []
    for child, parameter in _parameters(masked_model).items():
        parents = [
            _sp_endpoint(parent, head)
            for parent in masked_model.hook_point_to_parents[child]
            for head in range(
                masked_model.model.cfg.n_heads if "attn.hook_result" in parent else 1
            )
        ]
        if parameter.shape[0] != len(parents):
            raise ValueError(
                f"The number of Subnetwork Probing parents does not match the gates for {child}."
            )
        edges.extend(
            (parent, _sp_endpoint(child, head))
            for parent in parents
            for head in range(parameter.shape[1])
        )
    return tuple(edges)


def select_sp_gates(
    masked_model: Any,
    count: int,
    *,
    sampler: Sampler,
    score_transform: ScoreTransform = "identity",
) -> torch.Tensor:
    """Return a binary vector that selects ``count`` gates by top-k or backward greedy sampling.

    For edgewise models, the function then removes selected edges that are not on a path
    from an embedding to the logits.
    For nodewise models, top-k and backward greedy sampling select the same gates.
    """
    scores = _logits(masked_model)
    absolute = _absolute_selection(score_transform)
    if sampler not in ("top_k", "greedy") or not 0 <= count <= scores.numel():
        raise ValueError(
            "Expected sampling method 'top_k' or 'greedy' and a count between 0 "
            "and the number of gates."
        )
    selected = torch.zeros_like(scores)
    priority = scores.abs() if absolute else scores
    selected[torch.argsort(priority, descending=True, stable=True)[:count]] = 1
    if not hasattr(masked_model, "hook_point_to_parents"):
        # In nodewise Subnetwork Probing, every gated node reaches the logits through ungated
        # connections, so the selection needs no pruning.
        return selected

    endpoints = sp_gate_edges(masked_model)
    if sampler == "greedy":
        selected = _edge_sp_greedy(endpoints, scores, count, absolute=absolute)
    return _prune_sp_edges(endpoints, selected)


def _edge_sp_greedy(endpoints, scores, count, *, absolute: bool):
    from eap.graph import Graph

    nodes = {
        name: SimpleNamespace(in_graph=name == "logits", parent_edges=[])
        for name in {node for edge in endpoints for node in edge}
    }
    edges = {}
    for index, (source, target) in enumerate(endpoints):
        edge = SimpleNamespace(
            parent=nodes[source],
            child=nodes[target],
            score=float(scores[index]),
            in_graph=False,
        )
        edges[index] = edge
        nodes[target].parent_edges.append(edge)
    Graph.apply_greedy(
        SimpleNamespace(edges=edges), count, absolute=absolute, reset=False, prune=False
    )
    return scores.new_tensor([int(edge.in_graph) for edge in edges.values()])


def _prune_sp_edges(endpoints, selected):
    graph = nx.DiGraph()
    graph.add_nodes_from(("hook_embed", "hook_pos_embed", "logits"))
    graph.add_edges_from(
        edge for edge, keep in zip(endpoints, selected, strict=True) if keep
    )
    reachable = {"hook_embed", "hook_pos_embed"}
    for source in tuple(reachable):
        reachable.update(nx.descendants(graph, source))
    reaches_output = nx.ancestors(graph, "logits") | {"logits"}
    for index, (source, target) in enumerate(endpoints):
        if source not in reachable or target not in reaches_output:
            selected[index] = 0
    return selected


@contextmanager
def fixed_sp_gates(masked_model: Any, selected: torch.Tensor):
    """Inside the context, fix the gates to the binary values in ``selected``."""
    parameters = _parameters(masked_model)
    if selected.ndim != 1 or selected.numel() != sum(
        p.numel() for p in parameters.values()
    ):
        raise ValueError("Expected one value per Subnetwork Probing gate.")
    if not torch.all((selected == 0) | (selected == 1)):
        raise ValueError("Subnetwork Probing gate values must be 0 or 1.")
    chunks = selected.split([value.numel() for value in parameters.values()])
    masks = {
        name: chunk.reshape_as(value).to(value)
        for (name, value), chunk in zip(parameters.items(), chunks)
    }
    previous = vars(masked_model).get("sample_mask")
    masked_model.sample_mask = masks.__getitem__
    try:
        yield
    finally:
        if previous is None:
            del masked_model.sample_mask
        else:
            masked_model.sample_mask = previous


@torch.inference_mode()
def sp_fidelity(masked_model: Any, dataloader: Any, metric: Any) -> torch.Tensor:
    """Return the metric value of each example under the current gates."""
    values = []
    for clean, corrupt, reference in dataloader:
        if hasattr(masked_model, "with_fwd_hooks_and_new_ablation_cache"):
            hooks = masked_model.with_fwd_hooks_and_new_ablation_cache(corrupt)
        else:
            masked_model.do_random_resample_caching(corrupt)
            hooks = masked_model.with_fwd_hooks()
        with hooks as model:
            values.append(
                metric(
                    model(clean),
                    None,
                    torch.full((len(clean),), clean.shape[1]),
                    reference,
                )
            )
    return torch.cat(values)


def sp_structural_circuit(masked_model: Any, api: Any) -> Any:
    """Build an InterpBench circuit from the current gates with the correspondence code of Subnetwork Probing."""
    from subnetwork_probing.train import (
        iterative_correspondence_from_mask,
        visualize_mask,
    )

    if hasattr(masked_model, "get_edge_level_correspondence_from_masks"):
        correspondence = masked_model.get_edge_level_correspondence_from_masks(
            use_pos_embed=True
        )
    else:
        _, removed = visualize_mask(masked_model, False)
        correspondence, _ = iterative_correspondence_from_mask(
            masked_model.model, removed, use_pos_embed=True
        )
    return api.build_from_acdc_correspondence(corr=correspondence)


@torch.inference_mode()
def sp_structural_curve(
    masked_model: Any,
    context: Any,
    *,
    sampler: Sampler,
    score_transform: ScoreTransform = "identity",
) -> dict[str, Any]:
    """Select gates at each MIB sparsity level and evaluate each circuit against the ground-truth circuit.

    The evaluation applies InterpBench's head-promotion rule.
    The function also evaluates the largest circuit with at most as many edges as the
    ground-truth circuit.
    """
    from mi.evaluation.interpbench_structural import summarize_circuit_curve

    def evaluate(count: int) -> dict[str, object]:
        selected = select_sp_gates(
            masked_model, count, sampler=sampler, score_transform=score_transform
        )
        with fixed_sp_gates(masked_model, selected):
            circuit = sp_structural_circuit(masked_model, context.api)
        return {
            "selected_gate_indices": selected.nonzero().flatten().tolist(),
            **structural_circuit(context, circuit),
        }

    total = _logits(masked_model).numel()
    points = []
    for fraction in MIB_OFFICIAL_PERCENTAGES:
        count = math.ceil(fraction * total)
        points.append(
            {"fraction": fraction, "requested_count": count, **evaluate(count)}
        )
    return {
        "protocol": "ten_budget_native_SP_circuits_with_InterpBench_promotion",
        "sampler": sampler,
        "score_transform": score_transform,
        "budget_unit": "native_sp_gate",
        "rounding": "ceil",
        "points": points,
        "ground_truth_size": ground_truth_size_circuit(evaluate, total),
        "summary": summarize_circuit_curve(points),
    }


@torch.inference_mode()
def evaluate_sp_gate_curve(
    masked_model: Any,
    *,
    dataloader: Any,
    metric: Any,
    sampler: Sampler = "top_k",
    score_transform: ScoreTransform = "identity",
) -> dict[str, Any]:
    """Compute CMD and CPR for gates selected at the MIB sparsity levels.

    The function normalizes faithfulness with the full model and empty circuit
    metric values from MIB's evaluation.
    """
    batches = list(dataloader)
    baseline_values, empty_values = official_mib_references(
        masked_model.model, batches, metric
    )
    baseline = baseline_values.mean().item()
    empty = empty_values.mean().item()
    denominator = baseline - empty
    scores = _logits(masked_model)
    faithfulnesses = []
    counts = []
    memberships = []
    example_scores = []
    for fraction in MIB_OFFICIAL_PERCENTAGES:
        count = int(fraction * scores.numel())
        selected = select_sp_gates(
            masked_model, count, sampler=sampler, score_transform=score_transform
        )
        with fixed_sp_gates(masked_model, selected):
            values = sp_fidelity(masked_model, batches, metric)
        faithfulness = (values.mean().item() - empty) / denominator
        if not math.isfinite(faithfulness):
            raise ValueError(
                "Subnetwork Probing produced a non-finite faithfulness value."
            )
        faithfulnesses.append(faithfulness)
        counts.append(int(selected.sum()))
        memberships.append(selected.nonzero().flatten().tolist())
        example_scores.append(values.cpu().tolist())
    cmd, cpr = _mib_curve_areas(faithfulnesses)
    return {
        "cmd": cmd,
        "cpr": cpr,
        "faithfulnesses": faithfulnesses,
        "percentages": list(MIB_OFFICIAL_PERCENTAGES),
        "budget_unit": "native_sp_gate",
        "gate_count": scores.numel(),
        "selected_gate_counts": counts,
        "selected_gate_indices": memberships,
        "rounding": "floor",
        "baseline_score": baseline,
        "empty_score": empty,
        "baseline_example_scores": baseline_values.tolist(),
        "empty_example_scores": empty_values.tolist(),
        "circuit_example_scores": example_scores,
        "score_export": "native_logit",
        "subgraph_selection": sampler,
        "score_transform": score_transform,
    }


@torch.inference_mode()
def sp_validation_trajectory(
    masked_model: Any, retained: Mapping[str, Any], *, dataloader: Any, metric: Any
) -> list[dict[str, float]]:
    """Return the validation fidelity loss at each saved epoch.

    The function averages the loss over four passes with sampled gates.
    The function restores the final gate logits afterward.
    """
    parameters = _parameters(masked_model)
    rows = []
    try:
        for epoch, logits in retained["trajectory"].items():
            for name, parameter in parameters.items():
                parameter.copy_(logits[name])
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                torch.manual_seed(0)
                loss = (
                    -torch.stack(
                        [
                            sp_fidelity(masked_model, dataloader, metric).mean()
                            for _ in range(4)
                        ]
                    )
                    .mean()
                    .item()
                )
            rows.append({"epoch": epoch, "fidelity_loss": loss})
    finally:
        for name, parameter in parameters.items():
            parameter.copy_(retained["logits"][name])
    return rows
