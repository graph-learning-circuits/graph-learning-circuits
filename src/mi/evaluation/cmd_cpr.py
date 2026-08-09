"""CPR and CMD, MIB's two behavioral circuit scores.

Both are areas under a faithfulness-versus-sparsity curve, so neither needs a
ground-truth circuit.
CPR (Circuit Performance Recovery) is the area under the curve and rewards
recovering clean behavior, so higher is better.
CMD (Circuit Metric Decrease) is the area between the curve and one and
penalizes deviation from clean behavior, so lower is better.
They are reported side by side rather than combined into one ranking score.

Needs the mib-circuit-track submodule on ``PYTHONPATH``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
)

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from mi.utils.memory_profile import (
    log_model_devices,
    memory_profile_enabled,
    profiled_stage,
)
from mi.utils.progress import progress_log, progress_logging_enabled, progress_stage, safe_len

if TYPE_CHECKING:
    from eap.graph import Graph as EAPGraph
    from transformer_lens import HookedTransformer

logger = logging.getLogger(__name__)

# Default sparsity percentages for evaluation curve
DEFAULT_PERCENTAGES: Tuple[float, ...] = (
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
)


def _align_metric_inputs(
    metric_fn: Callable,
) -> Callable:
    """Align sharded metric inputs to the circuit-logit device before scoring."""

    def wrapped_metric(
        circuit_logits: Tensor,
        clean_logits: Tensor,
        input_length: Tensor,
        labels: Tensor | list[int] | tuple[int, ...],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        target_device = circuit_logits.device
        if isinstance(clean_logits, Tensor) and clean_logits.device != target_device:
            clean_logits = clean_logits.to(target_device)
        if isinstance(input_length, Tensor) and input_length.device != target_device:
            input_length = input_length.to(target_device)
        if isinstance(labels, Tensor) and labels.device != target_device:
            labels = labels.to(target_device)
        return metric_fn(circuit_logits, clean_logits, input_length, labels, *args, **kwargs)

    return wrapped_metric


@dataclass
class CMDCPRResult:
    """One CPR/CMD evaluation.

    ``faithfulnesses``, ``weighted_edge_counts``, and ``percentages`` are
    parallel and index the same sparsity levels, but describe the CMD sweep
    alone; CPR is integrated from a second sweep that is not retained.
    ``baseline_score`` and ``corrupted_score`` are the metric on the clean and
    the fully ablated model, and normalize faithfulness rather than lying on
    the curve.
    ``cmd_minus_cpr`` is a derived diagnostic, not a ranking metric.
    """

    cmd: float
    cpr: float
    cmd_minus_cpr: float
    faithfulnesses: List[float]
    weighted_edge_counts: List[float]
    percentages: Tuple[float, ...]
    baseline_score: float
    corrupted_score: float

    @property
    def average_faithfulness(self) -> float:
        return sum(self.faithfulnesses) / len(self.faithfulnesses)


@dataclass(frozen=True)
class EdgeScoreMappingStats:
    """Summary of mapping a flat edge-score tensor onto an EAP graph."""

    matched_edges: int
    total_edges: int
    nonzero_matched_edges: int
    min_score: float
    max_score: float
    mean_score: float
    std_score: float


@dataclass(frozen=True)
class OfficialMIBCMDCPRResult:
    """The two official behavioral endpoints from independent graph sweeps."""

    cpr: float
    cmd: float


def evaluate_official_mib_cmd_cpr(
    model: "HookedTransformer",
    importances_path: Path | str,
    dataloader: DataLoader,
    task: str,
    metric_fn: Optional[Callable] = None,
    *,
    quiet: bool = True,
) -> OfficialMIBCMDCPRResult:
    """Evaluate one frozen score artifact with the pinned official MIB code.

    The reference implementation performs two independent calls on freshly
    loaded graphs.
    Signed ranking supplies CPR and absolute ranking supplies CMD.
    """
    from mi.evaluation.official_mib_api import load_official_mib_api

    official = load_official_mib_api()
    metric = metric_fn or get_task_metric(task, model)
    source_path = str(Path(importances_path))
    signed_graph = official.load_graph_from_json(source_path)
    absolute_graph = official.load_graph_from_json(source_path)
    if signed_graph is absolute_graph:
        raise RuntimeError("Official MIB evaluation requires two fresh graph loads.")

    with progress_stage("Official MIB CPR", details=f"task={task}"):
        signed_result = official.evaluate_area_under_curve(
            model,
            signed_graph,
            dataloader,
            metric,
            quiet=quiet,
            level="edge",
            log_scale=False,
            absolute=False,
            intervention="patching",
        )
    with progress_stage("Official MIB CMD", details=f"task={task}"):
        absolute_result = official.evaluate_area_under_curve(
            model,
            absolute_graph,
            dataloader,
            metric,
            quiet=quiet,
            level="edge",
            log_scale=False,
            absolute=True,
            intervention="patching",
        )
    cpr = float(signed_result[1])
    cmd = float(absolute_result[2])
    if not math.isfinite(cpr) or not math.isfinite(cmd):
        raise RuntimeError(
            f"Official MIB evaluation returned non-finite endpoints: cpr={cpr}, cmd={cmd}."
        )
    return OfficialMIBCMDCPRResult(cpr=cpr, cmd=cmd)


def get_task_metric(
    task: str,
    model: "HookedTransformer",
) -> Callable:
    """Build the task's metric from MIB's registry, wrapped for sharded inputs."""
    from mi.evaluation.official_mib_api import load_official_mib_metric_factory

    metric_name = "logit_diff"
    if task in ["mcqa", "arc_easy", "arc_challenge"]:
        metric_name = "logit_diff"

    tokenizer = model.tokenizer if hasattr(model, "tokenizer") else None
    metric = load_official_mib_metric_factory()(
        metric_name,
        task=task,
        tokenizer=tokenizer,
        model=model,
    )
    return _align_metric_inputs(partial(metric, mean=False, loss=False))


def _evaluate_area_under_curve_with_shared_endpoints(
    model: "HookedTransformer",
    graph: "EAPGraph",
    dataloader: DataLoader,
    metrics: Callable,
    *,
    baseline_score: float,
    corrupted_score: float,
    quiet: bool,
    level: Literal["edge", "node"],
    log_scale: bool,
    absolute: bool,
    intervention: Literal["patching", "zero", "mean", "mean-positional"],
    percentages: Tuple[float, ...],
) -> tuple[list[float], float, float, float, list[float]]:
    """Mirror MIB's AUC loop, taking the curve endpoints as arguments.

    CPR and CMD need the same sweep twice, differing only in ``absolute``.
    MIB's ``evaluate_area_under_curve()`` recomputes the clean and fully
    corrupted endpoints on every call, and those endpoints do not depend on
    ``absolute``, so passing them in halves the endpoint work.
    The top-``n`` loop itself is unchanged from the reference.
    """
    from eap.evaluate import evaluate_graph

    if level == "node":
        assert (
            graph.nodes_scores is not None
        ), "Node scores must be present for node-level evaluation"
        n_scored_items = (~torch.isnan(graph.nodes_scores)).sum().item()
    else:
        n_scored_items = len(graph.edges)

    faithfulnesses: list[float] = []
    weighted_edge_counts: list[float] = []
    for pct in percentages:
        curr_num_items = int(pct * n_scored_items)
        graph.apply_topn(curr_num_items, absolute, level=level, prune=True)
        weighted_edge_counts.append(graph.weighted_edge_count())
        ablated_score = (
            evaluate_graph(
                model,
                graph,
                dataloader,
                metrics,
                quiet=quiet,
                intervention=intervention,
            )
            .mean()
            .item()
        )
        faithfulnesses.append(
            (ablated_score - corrupted_score) / (baseline_score - corrupted_score)
        )

    area_under = 0.0
    area_from_1 = 0.0
    for i in range(len(faithfulnesses) - 1):
        x_1 = percentages[i]
        x_2 = percentages[i + 1]
        if log_scale:
            x_1 = math.log(x_1)
            x_2 = math.log(x_2)
        area_from_1 += (x_2 - x_1) * (
            (abs(1.0 - faithfulnesses[i]) + abs(1.0 - faithfulnesses[i + 1])) / 2
        )
        area_under += (x_2 - x_1) * (
            (faithfulnesses[i] + faithfulnesses[i + 1]) / 2
        )
    average = sum(faithfulnesses) / len(faithfulnesses)
    return weighted_edge_counts, area_under, area_from_1, average, faithfulnesses


def evaluate_cmd_cpr(
    model: "HookedTransformer",
    graph: "EAPGraph",
    dataloader: DataLoader,
    task: str,
    metric_fn: Optional[Callable] = None,
    level: Literal["edge", "node"] = "edge",
    intervention: Literal["patching", "zero", "mean", "mean-positional"] = "patching",
    percentages: Optional[Tuple[float, ...]] = None,
    quiet: bool = True,
) -> CMDCPRResult:
    """Score one graph whose edge scores are already populated.

    Following MIB's reference implementation, CPR and CMD come from two sweeps
    that differ only in how they rank edges: CPR by signed score, CMD by
    magnitude.
    A supplied ``metric_fn`` must take MIB's evaluation signature
    ``metric(circuit_logits, clean_logits, input_lengths, labels)``; otherwise
    the task's registered metric is used.
    Omitting ``percentages`` sweeps the ten levels in ``DEFAULT_PERCENTAGES``,
    running from a thousandth of the scored items to all of them.
    """
    from mi.evaluation.mib_patches import apply_mib_patches

    apply_mib_patches()
    from mi.evaluation.mib_methods import patched_eap_runtime

    if percentages is None:
        percentages = DEFAULT_PERCENTAGES

    if progress_logging_enabled():
        quiet = False

    if memory_profile_enabled():
        num_batches = safe_len(dataloader)
        if num_batches is None:
            num_batches = "unknown"
        print(
            f"[eval-profile] cmd_cpr start: task={task} level={level} "
            f"intervention={intervention} batches={num_batches} "
            f"percentages={len(percentages)}"
        )
        log_model_devices("cmd_cpr models", tl_model=model)

    num_batches = safe_len(dataloader)
    progress_parts = [
        f"task={task}",
        f"level={level}",
        f"intervention={intervention}",
        f"percentages={len(percentages)}",
        f"edges={len(graph.edges)}",
    ]
    if num_batches is not None:
        progress_parts.append(f"batches={num_batches}")
    progress_log("CMD-CPR setup: " + " ".join(progress_parts))

    metric_fn = metric_fn or get_task_metric(task, model)

    with patched_eap_runtime(model):
        from eap.evaluate import evaluate_baseline
        from eap.evaluate import evaluate_graph

        with progress_stage("CMD-CPR endpoints", details=f"task={task}"):
            with profiled_stage(f"cmd_cpr endpoints task={task}", model):
                baseline_score = evaluate_baseline(
                    model,
                    dataloader,
                    metric_fn,
                    quiet=quiet,
                ).mean().item()
                graph.apply_topn(0, True)
                with profiled_stage(f"cmd_cpr corrupted task={task}", model):
                    corrupted_score = (
                        evaluate_graph(
                            model,
                            graph,
                            dataloader,
                            metric_fn,
                            quiet=quiet,
                            intervention=intervention,
                        )
                        .mean()
                        .item()
                    )

        # Both sweeps share the endpoints computed above; they differ only in
        # whether edges are ranked by signed score or by magnitude.
        with progress_stage("CMD-CPR CPR", details=" ".join(progress_parts)):
            with profiled_stage(f"cmd_cpr CPR task={task}", model):
                _, cpr, _, _, _ = _evaluate_area_under_curve_with_shared_endpoints(
                    model=model,
                    graph=graph,
                    dataloader=dataloader,
                    metrics=metric_fn,
                    baseline_score=baseline_score,
                    corrupted_score=corrupted_score,
                    quiet=quiet,
                    level=level,
                    log_scale=False,
                    absolute=False,
                    intervention=intervention,
                    percentages=percentages,
                )

        with progress_stage("CMD-CPR CMD", details=" ".join(progress_parts)):
            with profiled_stage(f"cmd_cpr CMD task={task}", model):
                weighted_edge_counts, _, cmd, average, faithfulnesses = (
                    _evaluate_area_under_curve_with_shared_endpoints(
                        model=model,
                        graph=graph,
                        dataloader=dataloader,
                        metrics=metric_fn,
                        baseline_score=baseline_score,
                        corrupted_score=corrupted_score,
                        quiet=quiet,
                        level=level,
                        log_scale=False,
                        absolute=True,
                        intervention=intervention,
                        percentages=percentages,
                    )
                )

    if memory_profile_enabled():
        print(
            f"[eval-profile] cmd_cpr end: task={task} cmd={cmd:.4f} "
            f"cpr={cpr:.4f} metric={cmd - cpr:.4f}"
        )
    progress_log(
        f"CMD-CPR summary: task={task} cmd={cmd:.4f} cpr={cpr:.4f} "
        f"metric={cmd - cpr:.4f} baseline={baseline_score:.4f} "
        f"corrupted={corrupted_score:.4f}"
    )

    return CMDCPRResult(
        cmd=cmd,
        cpr=cpr,
        cmd_minus_cpr=cmd - cpr,
        faithfulnesses=faithfulnesses,
        weighted_edge_counts=weighted_edge_counts,
        percentages=percentages,
        baseline_score=baseline_score,
        corrupted_score=corrupted_score,
    )


def _set_eap_graph_scores_from_edge_tensor(
    eap_graph: "EAPGraph",
    edge_scores: Tensor,
    graph_data: Any,
) -> EdgeScoreMappingStats:
    """Populate ``eap_graph`` in place from a flat ``[n_edges]`` score tensor.

    Edges whose auto-circuit endpoints have no EAP counterpart are skipped, so
    the returned statistics report how much of the graph was reached.
    """
    from mi.evaluation.mib_methods import autocircuit_to_eap_node_name

    matched_scores: list[float] = []
    total_edges = 0
    for edge, idx in graph_data.edge_to_idx.items():
        total_edges += 1
        src_eap_name, _ = autocircuit_to_eap_node_name(edge.src.name)
        dest_eap_name, dest_qkv = autocircuit_to_eap_node_name(edge.dest.name)

        if src_eap_name is None or dest_eap_name is None:
            continue

        src_node = eap_graph.nodes.get(src_eap_name)
        dest_node = eap_graph.nodes.get(dest_eap_name)

        if src_node is not None and dest_node is not None:
            edge_name = f"{src_eap_name}->{dest_eap_name}"
            if dest_qkv:
                edge_name = f"{edge_name}<{dest_qkv}>"
            if edge_name in eap_graph.edges:
                score = float(edge_scores[idx].item())
                eap_graph.edges[edge_name].score = score
                matched_scores.append(score)
    if matched_scores:
        score_tensor = torch.tensor(matched_scores, dtype=torch.float32)
        return EdgeScoreMappingStats(
            matched_edges=len(matched_scores),
            total_edges=total_edges,
            nonzero_matched_edges=sum(abs(score) > 0.0 for score in matched_scores),
            min_score=float(score_tensor.min().item()),
            max_score=float(score_tensor.max().item()),
            mean_score=float(score_tensor.mean().item()),
            std_score=float(score_tensor.std(unbiased=False).item()),
        )
    return EdgeScoreMappingStats(
        matched_edges=0,
        total_edges=total_edges,
        nonzero_matched_edges=0,
        min_score=0.0,
        max_score=0.0,
        mean_score=0.0,
        std_score=0.0,
    )


def evaluate_edge_scores_cmd_cpr(
    model: "HookedTransformer",
    edge_scores: Dict[str, float],
    dataloader: DataLoader,
    task: str,
    **kwargs,
) -> CMDCPRResult:
    """Score a fresh graph from ``edge_scores``, keyed by EAP edge name.

    Keys absent from the model's graph are dropped silently.
    """
    from eap.graph import Graph

    graph = Graph.from_model(model)

    for edge_key, score in edge_scores.items():
        if edge_key in graph.edges:
            graph.edges[edge_key].score = score

    return evaluate_cmd_cpr(model, graph, dataloader, task, **kwargs)


def compute_cmd_cpr_from_mib_native(
    tl_model: "HookedTransformer",
    circuit_model,
    dataloader: DataLoader,
    task: str,
    **kwargs,
) -> CMDCPRResult:
    """Score a trained native MIB circuit model by exporting its log_alphas.

    The export runs through MIB's own helpers.
    A model with separate embedding nodes has its token and position embedding
    edges merged into EAP's single ``input`` node as a probability union of
    Bernoulli variables rather than summed.
    ``tl_model`` and ``circuit_model`` are the same network in two forms: the
    TransformerLens copy is what the hook-based evaluation runs on.
    """
    from edge_pruning.importance_scores.logalphas_to_scores import (
        _extract_edge_scores,
        _merge_embedding_edges,
        _as_base_model,
    )
    from eap.graph import Graph

    progress_log(
        f"Native CMD-CPR export setup: task={task} "
        f"batches={safe_len(dataloader) or 'unknown'}"
    )

    if memory_profile_enabled():
        log_model_devices(
            "native cmd_cpr models",
            tl_model=tl_model,
            circuit_model=circuit_model,
        )

    with progress_stage("Native CMD-CPR export_scores", details=f"task={task}"):
        with profiled_stage("native cmd_cpr export_scores", circuit_model):
            base = _as_base_model(circuit_model)
            edges = _extract_edge_scores(base, mode="z_score")
            if base.with_embedding_nodes:
                edges = _merge_embedding_edges(edges, mode="z_score")

            edge_scores = {k: v["score"] for k, v in edges.items()}

    with progress_stage("Native CMD-CPR populate_graph", details=f"task={task}"):
        with profiled_stage("native cmd_cpr populate_graph", tl_model):
            graph = Graph.from_model(tl_model)
            n_matched = 0
            unmatched_keys = []
            for edge_key, score in edge_scores.items():
                if edge_key in graph.edges:
                    graph.edges[edge_key].score = score
                    n_matched += 1
                else:
                    unmatched_keys.append(edge_key)

    if unmatched_keys:
        logger.warning(
            "compute_cmd_cpr_from_mib_native: %d/%d edge keys unmatched "
            "(first 5: %s)",
            len(unmatched_keys),
            len(edge_scores),
            unmatched_keys[:5],
        )
    progress_log(
        f"Native CMD-CPR graph mapping: matched={n_matched} "
        f"unmatched={len(unmatched_keys)} total={len(edge_scores)}"
    )

    with progress_stage("Native CMD-CPR evaluate", details=f"task={task}"):
        with profiled_stage("native cmd_cpr evaluate", tl_model):
            return evaluate_cmd_cpr(tl_model, graph, dataloader, task, **kwargs)


def compute_cmd_cpr_from_log_alpha(
    model: "HookedTransformer",
    log_alpha: Tensor,
    graph_data: Any,
    dataloader: DataLoader,
    task: str,
    eap_graph: "EAPGraph",
    metric_fn: Optional[Callable] = None,
    **kwargs,
) -> CMDCPRResult:
    """Score learned ``[n_edges]`` mask parameters, in auto-circuit edge order.

    The log_alphas pass through edge pruning's own hard-concrete gate before
    ranking, so what is ranked is each edge's gate value rather than its raw
    logit.
    ``eap_graph`` is overwritten in place.
    """
    from edge_pruning.modeling.l0 import continuous_z_from_log_alpha

    importance = continuous_z_from_log_alpha(log_alpha)

    _set_eap_graph_scores_from_edge_tensor(eap_graph, importance, graph_data)

    return evaluate_cmd_cpr(
        model,
        eap_graph,
        dataloader,
        task,
        metric_fn=metric_fn,
        **kwargs,
    )


def compute_cmd_cpr_from_eap(
    model: "HookedTransformer",
    eap_scores: Tensor,
    graph_data: Any,
    dataloader: DataLoader,
    task: str,
    eap_graph: "EAPGraph",
    metric_fn: Optional[Callable] = None,
    **kwargs,
) -> CMDCPRResult:
    """Score an ``[n_nodes, n_nodes]`` attribution matrix, overwriting ``eap_graph``."""
    from mi.evaluation.mib_methods import populate_eap_graph_scores

    populate_eap_graph_scores(eap_graph, eap_scores, graph_data)

    return evaluate_cmd_cpr(
        model,
        eap_graph,
        dataloader,
        task,
        metric_fn=metric_fn,
        **kwargs,
    )


def compute_cmd_cpr_from_edge_scores(
    model: "HookedTransformer",
    edge_scores: Tensor,
    graph_data: Any,
    dataloader: DataLoader,
    task: str,
    eap_graph: "EAPGraph",
    metric_fn: Optional[Callable] = None,
    **kwargs,
) -> CMDCPRResult:
    """Score a flat ``[n_edges]`` tensor, overwriting ``eap_graph`` in place.

    Raises ``RuntimeError`` when no edge maps across, which means the score
    vector and the graph disagree about the model rather than that the circuit
    is empty.
    """
    mapping = _set_eap_graph_scores_from_edge_tensor(eap_graph, edge_scores, graph_data)
    progress_log(
        "CMD-CPR edge-score mapping: "
        f"task={task} matched={mapping.matched_edges}/{mapping.total_edges} "
        f"nonzero={mapping.nonzero_matched_edges} min={mapping.min_score:.6f} "
        f"max={mapping.max_score:.6f} mean={mapping.mean_score:.6f} "
        f"std={mapping.std_score:.6f}"
    )
    if mapping.matched_edges == 0:
        raise RuntimeError(
            f"CMD-CPR edge-score mapping matched zero EAP edges for task {task!r}."
        )

    return evaluate_cmd_cpr(
        model,
        eap_graph,
        dataloader,
        task,
        metric_fn=metric_fn,
        **kwargs,
    )


def batch_evaluate_cmd_cpr(
    model: "HookedTransformer",
    method_scores: Dict[str, "EAPGraph"],
    dataloader: DataLoader,
    task: str,
    **kwargs,
) -> Dict[str, CMDCPRResult]:
    results = {}
    for method_name, graph in method_scores.items():
        logger.info(f"Evaluating {method_name} on {task}")
        results[method_name] = evaluate_cmd_cpr(
            model, graph, dataloader, task, **kwargs
        )
    return results


def format_cmd_cpr_results(
    results: Dict[str, CMDCPRResult],
    precision: int = 4,
) -> str:
    lines = ["Method".ljust(25) + "CPR".rjust(10) + "CMD".rjust(10) + "CMD-CPR".rjust(12)]
    lines.append("-" * 57)

    for method, result in sorted(results.items()):
        cpr = f"{result.cpr:.{precision}f}"
        cmd = f"{result.cmd:.{precision}f}"
        diff = f"{result.cmd_minus_cpr:.{precision}f}"
        lines.append(f"{method.ljust(25)}{cpr.rjust(10)}{cmd.rjust(10)}{diff.rjust(12)}")

    return "\n".join(lines)
