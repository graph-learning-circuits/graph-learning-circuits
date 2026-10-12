"""Build InterpBench evaluation contexts and map raw edges to promoted edges.

Raw edges are the edges of the factorized auto-circuit graph before InterpBench's
head-promotion rule merges query, key, and value edges.
InterpBench's circuit preparation (``prepare_circuit_for_evaluation``) applies this rule.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC as OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.evaluation.interpbench_structural import complete_ranking_curve
from mi.evaluation.official_interpbench_api import (
    OfficialInterpBenchStructuralApi,
    load_official_interpbench_structural_api,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
    validate_raw_graph_artifact,
)
from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload


@dataclass(frozen=True)
class OfficialInterpBenchScoreVector:
    """Edge scores for one case in raw graph edge order."""

    case_id: str
    scores: torch.Tensor
    ordered_edge_identities: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class OfficialInterpBenchPromotedEdgeGroups:
    """Groups of raw edges that InterpBench's circuit preparation maps to one promoted edge.

    ``dropped_edge_indices`` lists the raw edges that circuit preparation removes.
    """

    raw_edge_count: int
    promoted_edge_identities: tuple[tuple[str, int | None, str, int | None], ...]
    constituent_edge_indices: tuple[tuple[int, ...], ...]
    dropped_edge_indices: tuple[int, ...]


@dataclass(frozen=True)
class OfficialInterpBenchPromotedEdgeTargets:
    """Ground-truth labels of the promoted edges and of the raw edges in each group."""

    groups: OfficialInterpBenchPromotedEdgeGroups
    promoted_labels: torch.Tensor
    raw_labels: torch.Tensor


@dataclass(frozen=True)
class OfficialInterpBenchInMemoryEvaluationContext:
    """Model, circuits, and edge identifiers for evaluation against the ground-truth circuit."""

    case_id: str
    ll_model: Any
    patch_model: Any
    graph_data: Any
    raw_graph: RawGraphArtifact
    api: OfficialInterpBenchStructuralApi
    raw_edge_identities: tuple[Mapping[str, object], ...]
    patch_edge_identities: tuple[Mapping[str, object], ...]
    full_circuit: Any
    gt_circuit: Any


def build_official_interpbench_patchable_model(
    *,
    ll_model: Any,
    case: Any,
    api: OfficialInterpBenchStructuralApi,
    device: str,
) -> Any:
    """Build the factorized auto-circuit ``PatchableModel`` that InterpBench evaluation uses."""
    if "ioi" in str(case.get_name()).lower():
        raise ValueError("InterpBench circuit evaluation does not support IOI cases.")
    _set_model_flag(ll_model, "use_attn_result", True)
    _set_model_flag(ll_model, "use_split_qkv_input", True)
    if not bool(getattr(ll_model.cfg, "attn_only", False)):
        _set_model_flag(ll_model, "use_hook_mlp_in", True)
    if getattr(ll_model.cfg, "n_key_value_heads", None) is not None:
        _set_model_flag(ll_model, "ungroup_grouped_query_attention", True)
    return api.patchable_model(
        ll_model,
        factorized=True,
        slice_output="not_first_seq",
        seq_len=None,
        separate_qkv=True,
        device=torch.device(device),
    )


def _official_circuit_edge_identity(
    edge: tuple[Any, Any],
) -> tuple[str, int | None, str, int | None]:
    from_node, to_node = edge
    return (
        str(from_node.name),
        None if from_node.index is None else int(from_node.index),
        str(to_node.name),
        None if to_node.index is None else int(to_node.index),
    )


def _official_edge_identity_circuit(
    raw_edge_identities: Sequence[tuple[str, int | None, str, int | None]],
    *,
    edge_indices: Sequence[int],
    api: OfficialInterpBenchStructuralApi,
) -> Any:
    circuit = api.circuit_class()
    for edge_index in edge_indices:
        src_name, src_head_idx, dst_name, dst_head_idx = raw_edge_identities[
            int(edge_index)
        ]
        circuit.add_edge(
            api.circuit_node_class(src_name, src_head_idx),
            api.circuit_node_class(dst_name, dst_head_idx),
        )
    return circuit


def build_official_interpbench_promoted_edge_groups_from_identities(
    raw_edge_identities: Sequence[tuple[str, int | None, str, int | None]],
    *,
    api: OfficialInterpBenchStructuralApi | None = None,
) -> OfficialInterpBenchPromotedEdgeGroups:
    """Group raw edges by the promoted edge that circuit preparation maps each one to.

    Raises ValueError if preparing each raw edge alone does not reproduce the prepared
    full graph.
    """
    identities = tuple(raw_edge_identities)
    if not identities:
        raise ValueError("Expected at least one raw edge.")
    for identity in identities:
        if (
            not isinstance(identity, tuple)
            or len(identity) != 4
            or not isinstance(identity[0], str)
            or not identity[0]
            or (
                identity[1] is not None
                and (isinstance(identity[1], bool) or not isinstance(identity[1], int))
            )
            or not isinstance(identity[2], str)
            or not identity[2]
            or (
                identity[3] is not None
                and (isinstance(identity[3], bool) or not isinstance(identity[3], int))
            )
        ):
            raise ValueError(
                "Raw edge identifiers must be "
                "(source_name, source_head, destination_name, destination_head)."
            )
    resolved_api = api or load_official_interpbench_structural_api()
    full_raw = _official_edge_identity_circuit(
        identities,
        edge_indices=tuple(range(len(identities))),
        api=resolved_api,
    )
    prepared_full = resolved_api.prepare_circuit_for_evaluation(full_raw)
    expected_prepared_edges = {
        _official_circuit_edge_identity(edge) for edge in prepared_full.edges
    }
    grouped: dict[
        tuple[str, int | None, str, int | None],
        list[int],
    ] = {}
    dropped: list[int] = []
    for edge_index in range(len(identities)):
        singleton = _official_edge_identity_circuit(
            identities,
            edge_indices=(edge_index,),
            api=resolved_api,
        )
        prepared_singleton = resolved_api.prepare_circuit_for_evaluation(singleton)
        prepared_edges = tuple(prepared_singleton.edges)
        if not prepared_edges:
            dropped.append(edge_index)
            continue
        if len(prepared_edges) != 1:
            raise ValueError(
                "InterpBench circuit preparation mapped one raw edge to more than "
                "one edge."
            )
        identity = _official_circuit_edge_identity(prepared_edges[0])
        grouped.setdefault(identity, []).append(edge_index)
    observed_prepared_edges = set(grouped)
    if observed_prepared_edges != expected_prepared_edges:
        missing = sorted(expected_prepared_edges - observed_prepared_edges, key=repr)
        extra = sorted(observed_prepared_edges - expected_prepared_edges, key=repr)
        raise ValueError(
            "Preparing raw edges one at a time does not reproduce the prepared full "
            f"graph. Missing: {missing}. Extra: {extra}."
        )
    ordered_identities = tuple(sorted(grouped, key=repr))
    if not ordered_identities:
        raise ValueError("InterpBench circuit preparation removed every edge.")
    constituents = tuple(tuple(grouped[identity]) for identity in ordered_identities)
    covered = [index for group in constituents for index in group]
    if (
        len(covered) != len(set(covered))
        or set(covered) | set(dropped) != set(range(len(identities)))
        or set(covered) & set(dropped)
    ):
        raise RuntimeError("The promoted edge groups do not partition the raw edges.")
    return OfficialInterpBenchPromotedEdgeGroups(
        raw_edge_count=len(identities),
        promoted_edge_identities=ordered_identities,
        constituent_edge_indices=constituents,
        dropped_edge_indices=tuple(dropped),
    )


def build_official_interpbench_promoted_edge_groups(
    raw_graph: RawGraphArtifact,
    *,
    api: OfficialInterpBenchStructuralApi | None = None,
) -> OfficialInterpBenchPromotedEdgeGroups:
    """Group the edges of a raw graph by promoted edge."""
    validate_raw_graph_artifact(raw_graph)
    identities = tuple(
        (
            record.src_module_name,
            record.src_head_idx,
            record.dst_module_name,
            record.dst_head_idx,
        )
        for record in raw_graph.edge_records
    )
    return build_official_interpbench_promoted_edge_groups_from_identities(
        identities,
        api=api,
    )


def _validate_official_interpbench_promoted_edge_groups(
    groups: OfficialInterpBenchPromotedEdgeGroups,
) -> None:
    if (
        isinstance(groups.raw_edge_count, bool)
        or not isinstance(groups.raw_edge_count, int)
        or groups.raw_edge_count <= 0
        or len(groups.promoted_edge_identities) != len(groups.constituent_edge_indices)
        or not groups.promoted_edge_identities
        or len(set(groups.promoted_edge_identities))
        != len(groups.promoted_edge_identities)
        or any(not indices for indices in groups.constituent_edge_indices)
    ):
        raise ValueError("Promoted edge groups are malformed.")
    constituent_indices = tuple(
        index for indices in groups.constituent_edge_indices for index in indices
    )
    dropped_indices = tuple(groups.dropped_edge_indices)
    raw_indices = constituent_indices + dropped_indices
    if (
        any(type(index) is not int for index in raw_indices)
        or any(index < 0 or index >= groups.raw_edge_count for index in raw_indices)
        or len(raw_indices) != len(set(raw_indices))
        or set(raw_indices) != set(range(groups.raw_edge_count))
    ):
        raise ValueError(
            "Promoted edge groups and dropped edges must partition the raw edges."
        )


def build_official_interpbench_promoted_edge_targets(
    groups: OfficialInterpBenchPromotedEdgeGroups,
    *,
    full_circuit: Any,
    gt_circuit: Any,
    api: OfficialInterpBenchStructuralApi | None = None,
) -> OfficialInterpBenchPromotedEdgeTargets:
    """Return ground-truth labels of the promoted edges and copy them to the raw edges.

    Raw edges that circuit preparation removes get label 0, and training does not use them.
    Raises ValueError if the promoted edges differ from the edges of the prepared
    full circuit.
    """
    _validate_official_interpbench_promoted_edge_groups(groups)
    resolved_api = api or load_official_interpbench_structural_api()
    prepared_full = resolved_api.prepare_circuit_for_evaluation(full_circuit)
    prepared_gt = resolved_api.prepare_circuit_for_evaluation(gt_circuit)
    full_identities = {
        _official_circuit_edge_identity(edge) for edge in prepared_full.edges
    }
    target_identities = {
        _official_circuit_edge_identity(edge) for edge in prepared_gt.edges
    }
    grouped_identities = set(groups.promoted_edge_identities)
    if grouped_identities != full_identities:
        missing = sorted(full_identities - grouped_identities, key=repr)
        extra = sorted(grouped_identities - full_identities, key=repr)
        raise ValueError(
            "The promoted edges do not match the prepared full circuit. "
            f"Missing: {missing}. Extra: {extra}."
        )
    if not target_identities:
        raise ValueError("The InterpBench ground-truth circuit has no edges.")
    if not target_identities.issubset(full_identities):
        extra = sorted(target_identities - full_identities, key=repr)
        raise ValueError(
            "The ground-truth circuit contains edges that are not in the full "
            f"circuit: {extra}."
        )
    promoted_labels = torch.tensor(
        [
            float(identity in target_identities)
            for identity in groups.promoted_edge_identities
        ],
        dtype=torch.float32,
    )
    raw_labels = torch.zeros(groups.raw_edge_count, dtype=torch.float32)
    for label, indices in zip(
        promoted_labels,
        groups.constituent_edge_indices,
        strict=True,
    ):
        raw_labels[list(indices)] = label
    return OfficialInterpBenchPromotedEdgeTargets(
        groups=groups,
        promoted_labels=promoted_labels,
        raw_labels=raw_labels,
    )


def promote_interpbench_logits_and_labels(
    logits: torch.Tensor,
    labels: torch.Tensor,
    groups: OfficialInterpBenchPromotedEdgeGroups,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the maximum logit and the shared label of each promoted edge group."""
    if logits.ndim != 1 or labels.ndim != 1:
        raise ValueError("Expected one-dimensional logits and labels.")
    if int(logits.numel()) != groups.raw_edge_count or labels.shape != logits.shape:
        raise ValueError("Expected logits and labels with one entry per raw edge.")
    if logits.device != labels.device:
        raise ValueError("Expected logits and labels on the same device.")
    if not logits.dtype.is_floating_point or not labels.dtype.is_floating_point:
        raise ValueError("Expected floating-point logits and labels.")
    if not bool(torch.isfinite(logits).all().item()) or not bool(
        torch.isfinite(labels).all().item()
    ):
        raise ValueError("Logits and labels must be finite.")
    if not bool(((labels == 0) | (labels == 1)).all().item()):
        raise ValueError("Raw edge labels must be 0 or 1.")
    _validate_official_interpbench_promoted_edge_groups(groups)
    if groups.dropped_edge_indices:
        dropped_index = torch.tensor(
            groups.dropped_edge_indices,
            device=labels.device,
            dtype=torch.long,
        )
        if bool((labels.index_select(0, dropped_index) != 0).any().item()):
            raise ValueError(
                "Raw edges removed by circuit preparation must have label 0."
            )
    promoted_logits: list[torch.Tensor] = []
    promoted_labels: list[torch.Tensor] = []
    for constituent_indices in groups.constituent_edge_indices:
        index = torch.tensor(
            constituent_indices,
            device=logits.device,
            dtype=torch.long,
        )
        group_labels = labels.index_select(0, index)
        if bool((group_labels != group_labels[0]).any().item()):
            raise ValueError(
                "All raw edges in one promoted edge group must have the same label."
            )
        promoted_logits.append(torch.amax(logits.index_select(0, index), dim=0))
        promoted_labels.append(group_labels[0])
    return torch.stack(promoted_logits), torch.stack(promoted_labels)


def build_official_interpbench_ground_truth_circuits(
    *,
    case: Any,
    ll_model: Any,
    hl_ll_corr: Any,
    api: OfficialInterpBenchStructuralApi | None = None,
) -> tuple[Any, Any]:
    """Build the full and ground-truth circuits with InterpBench."""
    resolved_api = api or load_official_interpbench_structural_api()
    full_corr = resolved_api.tl_acdc_correspondence_class.setup_from_model(
        ll_model,
        use_pos_embed=True,
    )
    full_circuit = resolved_api.build_from_acdc_correspondence(full_corr)
    gt_circuit = resolved_api.get_gt_circuit(
        hl_ll_corr,
        full_circuit,
        ll_model.cfg.n_heads,
        case,
    )
    return full_circuit, gt_circuit


def build_official_interpbench_model_context(
    *,
    case: Any,
    ll_model: Any,
    hl_ll_corr: Any,
    device: str,
    api: OfficialInterpBenchStructuralApi | None = None,
) -> OfficialInterpBenchInMemoryEvaluationContext:
    """Build the evaluation context for one InterpBench model."""
    resolved_api = api or load_official_interpbench_structural_api()
    patch_model = build_official_interpbench_patchable_model(
        ll_model=ll_model,
        case=case,
        api=resolved_api,
        device=device,
    )
    from mi.graphs.from_auto_circuit import CircuitGraphBuilder

    graph_data = CircuitGraphBuilder().build(patch_model)
    raw_graph = coerce_raw_graph_artifact(
        build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=graph_data,
        )
    )
    raw_identities = ordered_raw_edge_identities(raw_graph)
    _, patch_identities = _rebuilt_edge_identities(
        rebuilt_raw_graph=raw_graph,
        graph_data=graph_data,
    )
    full_circuit, gt_circuit = build_official_interpbench_ground_truth_circuits(
        case=case,
        ll_model=ll_model,
        hl_ll_corr=hl_ll_corr,
        api=resolved_api,
    )
    return OfficialInterpBenchInMemoryEvaluationContext(
        case_id=str(case.get_name()),
        ll_model=ll_model,
        patch_model=patch_model,
        graph_data=graph_data,
        raw_graph=raw_graph,
        api=resolved_api,
        raw_edge_identities=raw_identities,
        patch_edge_identities=patch_identities,
        full_circuit=full_circuit,
        gt_circuit=gt_circuit,
    )


def build_official_interpbench_in_memory_context(
    *,
    raw_graph: RawGraphArtifact,
    case: Any,
    ll_model: Any,
    hl_ll_corr: Any,
    device: str,
    api: OfficialInterpBenchStructuralApi | None = None,
) -> OfficialInterpBenchInMemoryEvaluationContext:
    """Build an evaluation context and check that ``raw_graph`` has the context's edges in order."""
    validate_raw_graph_artifact(raw_graph)
    context = build_official_interpbench_model_context(
        case=case,
        ll_model=ll_model,
        hl_ll_corr=hl_ll_corr,
        device=device,
        api=api,
    )
    _require_exact_ordered_identities(
        expected=context.raw_edge_identities,
        observed=ordered_raw_edge_identities(raw_graph),
        context="supplied raw graph",
    )
    return replace(context, raw_graph=raw_graph)


def load_staged_official_interpbench_in_memory_context(
    case_id: str,
    *,
    raw_graph: RawGraphArtifact,
    device: str,
) -> OfficialInterpBenchInMemoryEvaluationContext:
    """Load an InterpBench case and build its evaluation context."""
    from mi.data.interpbench import load_interpbench_task
    from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case

    resolved_case_id = str(case_id)
    task = load_interpbench_task(resolved_case_id, device=device)
    case = load_interpbench_benchmark_case(resolved_case_id, task=task)
    get_correspondence = getattr(case, "get_correspondence", None)
    get_ll_gt_circuit = getattr(case, "get_ll_gt_circuit", None)
    if not callable(get_correspondence) or not callable(get_ll_gt_circuit):
        raise TypeError(
            "Expected an InterpBench case with get_correspondence() and "
            "get_ll_gt_circuit() methods."
        )
    hl_ll_corr = get_correspondence(same_size=False)
    return build_official_interpbench_in_memory_context(
        raw_graph=raw_graph,
        case=case,
        ll_model=task.model,
        hl_ll_corr=hl_ll_corr,
        device=device,
    )


def _set_model_flag(model: Any, name: str, value: bool) -> None:
    setter = getattr(model, f"set_{name}", None)
    if callable(setter):
        setter(value)
    else:
        setattr(model.cfg, name, value)


def ordered_raw_edge_identities(
    raw_graph: RawGraphArtifact,
) -> tuple[dict[str, object], ...]:
    """Return the identifier fields of each raw edge in graph order."""
    validate_raw_graph_artifact(raw_graph)
    return tuple(
        {
            "edge_idx": int(record.edge_idx),
            "src_idx": int(record.src_idx),
            "dst_idx": int(record.dst_idx),
            "src_name": record.src_name,
            "dst_name": record.dst_name,
            "src_module_name": record.src_module_name,
            "dst_module_name": record.dst_module_name,
            "src_head_idx": record.src_head_idx,
            "dst_head_idx": record.dst_head_idx,
            "seq_idx": record.seq_idx,
            "src_state_kind": record.src_state_kind,
            "src_vocab_size": int(record.src_vocab_size),
            "src_pos_size": int(record.src_pos_size),
        }
        for record in raw_graph.edge_records
    )


def _rebuilt_edge_identities(
    *,
    rebuilt_raw_graph: RawGraphArtifact,
    graph_data: Any,
) -> tuple[tuple[dict[str, object], ...], tuple[dict[str, object], ...]]:
    raw_identities = list(ordered_raw_edge_identities(rebuilt_raw_graph))
    patch_identities: list[dict[str, object]] = []
    for edge_idx in range(int(graph_data.num_edges)):
        edge = graph_data.idx_to_edge[edge_idx]
        raw_identity = raw_identities[edge_idx]
        patch_identities.append(
            {
                **raw_identity,
                "edge_name": str(edge.name),
                "patch_destination_module": str(edge.dest.module_name),
                "patch_idx": [int(index) for index in edge.patch_idx],
                "source_global_index": int(edge.src.src_idx),
                "destination_min_source_index": int(edge.dest.min_src_idx),
                "source_layer": int(edge.src.layer),
                "destination_layer": int(edge.dest.layer),
                "source_weight": edge.src.weight,
                "source_weight_head_dim": edge.src.weight_head_dim,
                "destination_weight": edge.dest.weight,
                "destination_weight_head_dim": edge.dest.weight_head_dim,
            }
        )
    return tuple(raw_identities), tuple(patch_identities)


def _require_exact_ordered_identities(
    *,
    expected: Sequence[Mapping[str, object]],
    observed: Sequence[Mapping[str, object]],
    context: str,
) -> None:
    expected_rows = [dict(row) for row in expected]
    observed_rows = [dict(row) for row in observed]
    if len(observed_rows) < len(expected_rows):
        raise ValueError(f"{context} are missing edges.")
    if len(observed_rows) > len(expected_rows):
        raise ValueError(f"{context} contain extra edges.")
    expected_keys = [_identity_key(row) for row in expected_rows]
    observed_keys = [_identity_key(row) for row in observed_rows]
    if len(set(observed_keys)) != len(observed_keys):
        raise ValueError(f"{context} contain duplicate edges.")
    if expected_keys == observed_keys:
        return
    if set(expected_keys) == set(observed_keys):
        raise ValueError(f"{context} are permuted.")
    raise ValueError(f"{context} do not match the expected edges.")


def _identity_key(identity: Mapping[str, object]) -> str:
    return json.dumps(dict(identity), sort_keys=True, separators=(",", ":"))


def _scores_to_prune_scores(
    *,
    patch_model: Any,
    patch_identities: Sequence[Mapping[str, object]],
    scores: Sequence[float],
) -> Mapping[str, torch.Tensor]:
    prune_scores = patch_model.new_prune_scores(init_val=0.0)
    total_mask_elements = sum(int(mask.numel()) for mask in prune_scores.values())
    if total_mask_elements != len(patch_identities):
        raise ValueError(
            "The number of PatchableModel mask entries does not match the number of edges."
        )
    written: dict[tuple[str, tuple[int, ...]], float] = {}
    for identity, score in zip(patch_identities, scores, strict=True):
        module_name = str(identity["patch_destination_module"])
        patch_idx = tuple(int(index) for index in identity["patch_idx"])
        address = (module_name, patch_idx)
        if address in written:
            raise ValueError("Two edges share one PatchableModel mask entry.")
        requested_score = float(score)
        if not math.isfinite(requested_score):
            raise ValueError("Edge scores must be finite.")
        try:
            mask = prune_scores[module_name]
            mask[patch_idx] = requested_score
        except (
            IndexError,
            KeyError,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                "Cannot write a score to its PatchableModel mask entry."
            ) from error
        written[address] = requested_score
    if len(written) != total_mask_elements:
        raise ValueError("Some PatchableModel mask entries have no score.")
    for (module_name, patch_idx), requested_score in written.items():
        try:
            stored_score = float(prune_scores[module_name][patch_idx].detach().item())
        except (IndexError, KeyError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError(
                "Cannot read a score from its PatchableModel mask entry."
            ) from error
        if (
            not math.isfinite(stored_score)
            or stored_score != requested_score
            or (
                requested_score == 0.0
                and math.copysign(1.0, stored_score)
                != math.copysign(1.0, requested_score)
            )
        ):
            raise ValueError(
                "A score changed when written to its PatchableModel mask entry."
            )
    return prune_scores


def complete_structural_curve(context, scores):
    """Return the ROC curve over all score thresholds after InterpBench's head-promotion rule."""
    targets = build_official_interpbench_promoted_edge_targets(
        build_official_interpbench_promoted_edge_groups(
            context.raw_graph, api=context.api
        ),
        full_circuit=context.full_circuit,
        gt_circuit=context.gt_circuit,
        api=context.api,
    )
    promoted, labels = promote_interpbench_logits_and_labels(
        scores.detach().cpu().double(), targets.raw_labels.double(), targets.groups
    )
    return complete_ranking_curve(labels.numpy(), promoted.numpy())
