"""Whether a case's released circuit and its rebuilt circuit differ.

Two questions are easy to conflate here.
The first is whether the released ``edges.pkl`` graph differs at all from the
graph rebuilt out of the current benchmark source.
The second is whether any such difference is testable, which is a narrower
question, because the benchmark's realism evaluation does not intervene on
arbitrary hook-level nodes.

It keeps or ablates only ``blocks.L.attn.hook_result[H]`` and
``blocks.L.hook_mlp_out``, so a discrepancy that vanishes when both graphs are
collapsed onto those nodes has no behavioral consequence to measure.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import re
from typing import Any, Iterable, Sequence

from mi.data.exact_circuit_classes import CircuitCase, case_sort_key
from mi.data.interpbench import get_case_metadata, load_interpbench_task
from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case
from mi.data.interpbench_circuit_provenance import (
    CaseGroundTruthProvenance,
    CircuitGraphSnapshot,
    build_case_ground_truth_provenances,
)
from mi.utils.paths import ensure_hf_env_vars


_ATTN_RESULT_RE = re.compile(r"^(blocks\.(\d+)\.attn\.hook_result)\[(\d+)\]$")
_MLP_OUT_RE = re.compile(r"^(blocks\.(\d+)\.hook_mlp_out)$")
_HEAD_INDEXED_HOOK_RE = re.compile(
    r"^(blocks\.(\d+)\.(?:attn\.hook_(?:q|k|v|result)|hook_[qkv]_input))\[(\d+)\]$"
)
_LAYER_SCALAR_HOOK_RE = re.compile(
    r"^(blocks\.(\d+)\.(?:hook_mlp_in|hook_mlp_out|hook_resid_post))$"
)
_GLOBAL_SCALAR_HOOK_RE = re.compile(r"^(hook_embed|hook_pos_embed)$")
_BEHAVIOR_COMPARISON_TOLERANCE = 1e-3
_TRACR_SEQUENCE_MAP_WARNING = (
    "Creating a SequenceMap with both inputs being the same SOp is discouraged. "
    "You should use a Map instead."
)


class _DropExpectedTracrWarnings(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return _TRACR_SEQUENCE_MAP_WARNING not in record.getMessage()


def suppress_expected_tracr_warnings() -> None:
    logging.getLogger("absl").addFilter(_DropExpectedTracrWarnings())


def _ablatable_node_sort_key(node_label: str) -> tuple[int, int, str]:
    attn_match = _ATTN_RESULT_RE.match(node_label)
    if attn_match is not None:
        return (int(attn_match.group(2)), 0, f"{int(attn_match.group(3)):06d}")
    mlp_match = _MLP_OUT_RE.match(node_label)
    if mlp_match is not None:
        return (int(mlp_match.group(2)), 1, "")
    return (10**9, 10**9, node_label)


def _supported_hook_node_sort_key(node_label: str) -> tuple[int, int, int, str]:
    head_indexed_match = _HEAD_INDEXED_HOOK_RE.match(node_label)
    if head_indexed_match is not None:
        base_name = head_indexed_match.group(1)
        hook_order = {
            "hook_q_input": 0,
            "hook_k_input": 1,
            "hook_v_input": 2,
            "attn.hook_q": 3,
            "attn.hook_k": 4,
            "attn.hook_v": 5,
            "attn.hook_result": 6,
        }
        for token, order in hook_order.items():
            if token in base_name:
                return (
                    int(head_indexed_match.group(2)),
                    0,
                    int(head_indexed_match.group(3)),
                    f"{order:06d}",
                )
    layer_scalar_match = _LAYER_SCALAR_HOOK_RE.match(node_label)
    if layer_scalar_match is not None:
        base_name = layer_scalar_match.group(1)
        hook_order = {
            "hook_mlp_in": 7,
            "hook_mlp_out": 8,
            "hook_resid_post": 9,
        }
        for token, order in hook_order.items():
            if token in base_name:
                return (int(layer_scalar_match.group(2)), 1, 0, f"{order:06d}")
    if node_label == "hook_embed":
        return (-2, 0, 0, "")
    if node_label == "hook_pos_embed":
        return (-1, 0, 0, "")
    return (10**9, 10**9, 10**9, node_label)


def canonicalize_ablatable_node_label(node_name: str) -> str | None:
    """Return the coarse ablatable label for a node, or ``None`` if it has none."""
    normalized = str(node_name)
    if _ATTN_RESULT_RE.match(normalized) is not None:
        return normalized
    if _MLP_OUT_RE.match(normalized) is not None:
        return normalized
    return None


def canonicalize_supported_hook_node_label(node_name: str) -> str | None:
    """Return the hook-level intervention label for a node, or ``None``."""
    normalized = str(node_name)
    if _HEAD_INDEXED_HOOK_RE.match(normalized) is not None:
        return normalized
    if _LAYER_SCALAR_HOOK_RE.match(normalized) is not None:
        return normalized
    if _GLOBAL_SCALAR_HOOK_RE.match(normalized) is not None:
        return normalized
    return None


def extract_ablatable_node_labels(snapshot: CircuitGraphSnapshot) -> tuple[str, ...]:
    """Return the coarse benchmark-ablatable nodes present in one graph snapshot."""
    labels = {
        label
        for node_name in snapshot.nodes
        for label in (canonicalize_ablatable_node_label(node_name),)
        if label is not None
    }
    return tuple(sorted(labels, key=_ablatable_node_sort_key))


def extract_supported_hook_node_labels(snapshot: CircuitGraphSnapshot) -> tuple[str, ...]:
    """Return the supported hook-level intervention nodes present in one graph snapshot."""
    labels = {
        label
        for node_name in snapshot.nodes
        for label in (canonicalize_supported_hook_node_label(node_name),)
        if label is not None
    }
    return tuple(sorted(labels, key=_supported_hook_node_sort_key))


def _all_model_ablatable_node_labels(model: Any) -> tuple[str, ...]:
    hook_dict = getattr(model, "hook_dict", {})
    available_hook_names = set(str(name) for name in hook_dict.keys())
    labels: list[str] = []
    n_layers = int(getattr(model.cfg, "n_layers"))
    n_heads = int(getattr(model.cfg, "n_heads"))
    for layer in range(n_layers):
        mlp_label = f"blocks.{layer}.hook_mlp_out"
        if mlp_label in available_hook_names:
            labels.append(mlp_label)
        attn_hook_name = f"blocks.{layer}.attn.hook_result"
        if attn_hook_name not in available_hook_names:
            continue
        for head in range(n_heads):
            labels.append(f"{attn_hook_name}[{head}]")
    return tuple(sorted(labels, key=_ablatable_node_sort_key))


def build_ablation_surface_summary(
    provenance: CaseGroundTruthProvenance,
) -> dict[str, object]:
    """Reduce one released-versus-rebuilt comparison to the ablatable nodes."""
    released = extract_ablatable_node_labels(provenance.released)
    reconstructed = (
        extract_ablatable_node_labels(provenance.reconstructed)
        if provenance.reconstructed is not None
        else ()
    )
    released_set = set(released)
    reconstructed_set = set(reconstructed)
    shared = tuple(sorted(released_set & reconstructed_set, key=_ablatable_node_sort_key))
    released_only = tuple(
        sorted(released_set - reconstructed_set, key=_ablatable_node_sort_key)
    )
    reconstructed_only = tuple(
        sorted(reconstructed_set - released_set, key=_ablatable_node_sort_key)
    )
    if provenance.reconstructed is None:
        status = "unavailable_without_reconstruction"
    elif released_only or reconstructed_only:
        status = "ablation_surface_differs"
    else:
        status = "ablation_surface_matches"
    return {
        "status": status,
        "released_nodes": list(released),
        "reconstructed_nodes": list(reconstructed),
        "shared_nodes": list(shared),
        "released_only_nodes": list(released_only),
        "reconstructed_only_nodes": list(reconstructed_only),
    }


@dataclass(frozen=True)
class CaseDiscrepancyAnalysis:
    """One case-level released-versus-rebuilt discrepancy analysis."""

    case_id: str
    source: str
    program_name: str
    reconstruction_status: str
    terminal_output_status: str
    diagnostic_flags: tuple[str, ...]
    ablation_surface_status: str
    released_ablatable_nodes: tuple[str, ...]
    reconstructed_ablatable_nodes: tuple[str, ...]
    shared_ablatable_nodes: tuple[str, ...]
    released_only_ablatable_nodes: tuple[str, ...]
    reconstructed_only_ablatable_nodes: tuple[str, ...]
    model_ablatable_nodes: tuple[str, ...] = ()
    released_retained_behavior: float | None = None
    reconstructed_retained_behavior: float | None = None
    shared_retained_behavior: float | None = None
    released_minus_shared: float | None = None
    reconstructed_minus_shared: float | None = None
    max_samples: int | None = None
    batch_size: int | None = None
    use_mean_cache: bool | None = None
    relative_change: bool | None = None
    released_only_node_effects: tuple[NodeInterventionEffect, ...] = ()
    reconstructed_only_node_effects: tuple[NodeInterventionEffect, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "source": self.source,
            "program_name": self.program_name,
            "reconstruction_status": self.reconstruction_status,
            "terminal_output_status": self.terminal_output_status,
            "diagnostic_flags": list(self.diagnostic_flags),
            "ablation_surface_status": self.ablation_surface_status,
            "released_ablatable_nodes": list(self.released_ablatable_nodes),
            "reconstructed_ablatable_nodes": list(self.reconstructed_ablatable_nodes),
            "shared_ablatable_nodes": list(self.shared_ablatable_nodes),
            "released_only_ablatable_nodes": list(self.released_only_ablatable_nodes),
            "reconstructed_only_ablatable_nodes": list(self.reconstructed_only_ablatable_nodes),
            "model_ablatable_nodes": list(self.model_ablatable_nodes),
            "released_retained_behavior": self.released_retained_behavior,
            "reconstructed_retained_behavior": self.reconstructed_retained_behavior,
            "shared_retained_behavior": self.shared_retained_behavior,
            "released_minus_shared": self.released_minus_shared,
            "reconstructed_minus_shared": self.reconstructed_minus_shared,
            "max_samples": self.max_samples,
            "batch_size": self.batch_size,
            "use_mean_cache": self.use_mean_cache,
            "relative_change": self.relative_change,
            "released_only_node_effects": [
                effect.to_dict() for effect in self.released_only_node_effects
            ],
            "reconstructed_only_node_effects": [
                effect.to_dict() for effect in self.reconstructed_only_node_effects
            ],
        }


@dataclass(frozen=True)
class _CaseScoringContext:
    case_id: str
    model: Any
    model_pair: Any
    test_set: Any
    mean_cache: dict[str, Any] | None
    model_ablatable_nodes: tuple[str, ...]


@dataclass(frozen=True)
class NodeInterventionEffect:
    """Measured effect of one discrepancy-only ablatable node."""

    node_label: str
    added_to_shared_retained_behavior: float
    added_to_shared_delta: float
    removed_from_parent_retained_behavior: float
    removed_from_parent_delta: float

    def to_dict(self) -> dict[str, object]:
        return {
            "node_label": self.node_label,
            "added_to_shared_retained_behavior": self.added_to_shared_retained_behavior,
            "added_to_shared_delta": self.added_to_shared_delta,
            "removed_from_parent_retained_behavior": self.removed_from_parent_retained_behavior,
            "removed_from_parent_delta": self.removed_from_parent_delta,
        }


@dataclass(frozen=True)
class DiscrepancySubsetScore:
    """Retained-behavior score for one subset of discrepancy-only nodes."""

    subset_kind: str
    added_node_labels: tuple[str, ...]
    kept_node_labels: tuple[str, ...]
    retained_behavior: float

    def to_dict(self) -> dict[str, object]:
        return {
            "subset_kind": self.subset_kind,
            "added_node_labels": list(self.added_node_labels),
            "kept_node_labels": list(self.kept_node_labels),
            "retained_behavior": self.retained_behavior,
        }


@dataclass(frozen=True)
class CaseDiscrepancySubsetLandscape:
    """Exhaustive retained-behavior scores over discrepancy-node subsets."""

    case_id: str
    source: str
    program_name: str
    shared_ablatable_nodes: tuple[str, ...]
    released_only_ablatable_nodes: tuple[str, ...]
    reconstructed_only_ablatable_nodes: tuple[str, ...]
    subset_scores: tuple[DiscrepancySubsetScore, ...]
    max_samples: int
    batch_size: int
    use_mean_cache: bool
    relative_change: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "source": self.source,
            "program_name": self.program_name,
            "shared_ablatable_nodes": list(self.shared_ablatable_nodes),
            "released_only_ablatable_nodes": list(self.released_only_ablatable_nodes),
            "reconstructed_only_ablatable_nodes": list(self.reconstructed_only_ablatable_nodes),
            "subset_scores": [score.to_dict() for score in self.subset_scores],
            "max_samples": self.max_samples,
            "batch_size": self.batch_size,
            "use_mean_cache": self.use_mean_cache,
            "relative_change": self.relative_change,
        }


@dataclass(frozen=True)
class HookDiscrepancyGroupScore:
    """Retained behavior after ablating one discrepancy-hook group in the full model."""

    graph_side: str
    group_kind: str
    group_label: str
    node_labels: tuple[str, ...]
    retained_behavior_after_ablation: float
    drop_from_clean: float

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_side": self.graph_side,
            "group_kind": self.group_kind,
            "group_label": self.group_label,
            "node_labels": list(self.node_labels),
            "retained_behavior_after_ablation": self.retained_behavior_after_ablation,
            "drop_from_clean": self.drop_from_clean,
        }


@dataclass(frozen=True)
class CaseHookDiscrepancyFollowup:
    """Hook-level full-model ablations for released-only and rebuilt-only discrepancy groups."""

    case_id: str
    source: str
    program_name: str
    reconstruction_status: str
    released_only_supported_hook_nodes: tuple[str, ...]
    reconstructed_only_supported_hook_nodes: tuple[str, ...]
    group_scores: tuple[HookDiscrepancyGroupScore, ...]
    max_samples: int
    batch_size: int
    use_mean_cache: bool
    relative_change: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "source": self.source,
            "program_name": self.program_name,
            "reconstruction_status": self.reconstruction_status,
            "released_only_supported_hook_nodes": list(
                self.released_only_supported_hook_nodes
            ),
            "reconstructed_only_supported_hook_nodes": list(
                self.reconstructed_only_supported_hook_nodes
            ),
            "group_scores": [score.to_dict() for score in self.group_scores],
            "max_samples": self.max_samples,
            "batch_size": self.batch_size,
            "use_mean_cache": self.use_mean_cache,
            "relative_change": self.relative_change,
        }


@dataclass(frozen=True)
class HookDiscrepancyAtomicGroup:
    """One atomic discrepancy-hook group used for full-model subset scoring."""

    graph_side: str
    group_kind: str
    group_label: str
    node_labels: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_side": self.graph_side,
            "group_kind": self.group_kind,
            "group_label": self.group_label,
            "node_labels": list(self.node_labels),
        }


@dataclass(frozen=True)
class HookDiscrepancySubsetScore:
    """Retained behavior after ablating one subset of atomic discrepancy-hook groups."""

    subset_kind: str
    selected_group_labels: tuple[str, ...]
    ablated_node_labels: tuple[str, ...]
    retained_behavior_after_ablation: float
    drop_from_clean: float

    def to_dict(self) -> dict[str, object]:
        return {
            "subset_kind": self.subset_kind,
            "selected_group_labels": list(self.selected_group_labels),
            "ablated_node_labels": list(self.ablated_node_labels),
            "retained_behavior_after_ablation": self.retained_behavior_after_ablation,
            "drop_from_clean": self.drop_from_clean,
        }


@dataclass(frozen=True)
class CaseHookDiscrepancySubsetLandscape:
    """Exhaustive subset scores over atomic discrepancy-hook groups."""

    case_id: str
    source: str
    program_name: str
    reconstruction_status: str
    atomic_groups: tuple[HookDiscrepancyAtomicGroup, ...]
    subset_scores: tuple[HookDiscrepancySubsetScore, ...]
    max_samples: int
    batch_size: int
    use_mean_cache: bool
    relative_change: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "source": self.source,
            "program_name": self.program_name,
            "reconstruction_status": self.reconstruction_status,
            "atomic_groups": [group.to_dict() for group in self.atomic_groups],
            "subset_scores": [score.to_dict() for score in self.subset_scores],
            "max_samples": self.max_samples,
            "batch_size": self.batch_size,
            "use_mean_cache": self.use_mean_cache,
            "relative_change": self.relative_change,
        }


def node_intervention_effect_from_dict(payload: dict[str, Any]) -> NodeInterventionEffect:
    return NodeInterventionEffect(
        node_label=str(payload["node_label"]),
        added_to_shared_retained_behavior=float(payload["added_to_shared_retained_behavior"]),
        added_to_shared_delta=float(payload["added_to_shared_delta"]),
        removed_from_parent_retained_behavior=float(payload["removed_from_parent_retained_behavior"]),
        removed_from_parent_delta=float(payload["removed_from_parent_delta"]),
    )


def discrepancy_subset_score_from_dict(
    payload: dict[str, Any],
) -> DiscrepancySubsetScore:
    return DiscrepancySubsetScore(
        subset_kind=str(payload["subset_kind"]),
        added_node_labels=tuple(
            str(node_label) for node_label in payload.get("added_node_labels", [])
        ),
        kept_node_labels=tuple(
            str(node_label) for node_label in payload.get("kept_node_labels", [])
        ),
        retained_behavior=float(payload["retained_behavior"]),
    )


def case_discrepancy_analysis_from_dict(
    payload: dict[str, Any],
) -> CaseDiscrepancyAnalysis:
    return CaseDiscrepancyAnalysis(
        case_id=str(payload["case_id"]),
        source=str(payload["source"]),
        program_name=str(payload["program_name"]),
        reconstruction_status=str(payload["reconstruction_status"]),
        terminal_output_status=str(payload["terminal_output_status"]),
        diagnostic_flags=tuple(str(flag) for flag in payload.get("diagnostic_flags", [])),
        ablation_surface_status=str(payload["ablation_surface_status"]),
        released_ablatable_nodes=tuple(
            str(node_label) for node_label in payload.get("released_ablatable_nodes", [])
        ),
        reconstructed_ablatable_nodes=tuple(
            str(node_label)
            for node_label in payload.get("reconstructed_ablatable_nodes", [])
        ),
        shared_ablatable_nodes=tuple(
            str(node_label) for node_label in payload.get("shared_ablatable_nodes", [])
        ),
        released_only_ablatable_nodes=tuple(
            str(node_label)
            for node_label in payload.get("released_only_ablatable_nodes", [])
        ),
        reconstructed_only_ablatable_nodes=tuple(
            str(node_label)
            for node_label in payload.get("reconstructed_only_ablatable_nodes", [])
        ),
        model_ablatable_nodes=tuple(
            str(node_label) for node_label in payload.get("model_ablatable_nodes", [])
        ),
        released_retained_behavior=(
            float(payload["released_retained_behavior"])
            if payload.get("released_retained_behavior") is not None
            else None
        ),
        reconstructed_retained_behavior=(
            float(payload["reconstructed_retained_behavior"])
            if payload.get("reconstructed_retained_behavior") is not None
            else None
        ),
        shared_retained_behavior=(
            float(payload["shared_retained_behavior"])
            if payload.get("shared_retained_behavior") is not None
            else None
        ),
        released_minus_shared=(
            float(payload["released_minus_shared"])
            if payload.get("released_minus_shared") is not None
            else None
        ),
        reconstructed_minus_shared=(
            float(payload["reconstructed_minus_shared"])
            if payload.get("reconstructed_minus_shared") is not None
            else None
        ),
        max_samples=(
            int(payload["max_samples"]) if payload.get("max_samples") is not None else None
        ),
        batch_size=(
            int(payload["batch_size"]) if payload.get("batch_size") is not None else None
        ),
        use_mean_cache=(
            bool(payload["use_mean_cache"])
            if payload.get("use_mean_cache") is not None
            else None
        ),
        relative_change=(
            bool(payload["relative_change"])
            if payload.get("relative_change") is not None
            else None
        ),
        released_only_node_effects=tuple(
            node_intervention_effect_from_dict(effect)
            for effect in payload.get("released_only_node_effects", [])
        ),
        reconstructed_only_node_effects=tuple(
            node_intervention_effect_from_dict(effect)
            for effect in payload.get("reconstructed_only_node_effects", [])
        ),
    )


def build_case_discrepancy_analysis(
    *,
    case: CircuitCase,
    provenance: CaseGroundTruthProvenance,
) -> CaseDiscrepancyAnalysis:
    """Build the pure released-versus-rebuilt discrepancy summary for one case."""
    ablation_surface = build_ablation_surface_summary(provenance)
    return CaseDiscrepancyAnalysis(
        case_id=case.case_id,
        source=case.source,
        program_name=case.program_name,
        reconstruction_status=provenance.reconstruction_status,
        terminal_output_status=provenance.terminal_output_status,
        diagnostic_flags=provenance.diagnostic_flags,
        ablation_surface_status=str(ablation_surface["status"]),
        released_ablatable_nodes=tuple(str(node) for node in ablation_surface["released_nodes"]),
        reconstructed_ablatable_nodes=tuple(
            str(node) for node in ablation_surface["reconstructed_nodes"]
        ),
        shared_ablatable_nodes=tuple(str(node) for node in ablation_surface["shared_nodes"]),
        released_only_ablatable_nodes=tuple(
            str(node) for node in ablation_surface["released_only_nodes"]
        ),
        reconstructed_only_ablatable_nodes=tuple(
            str(node) for node in ablation_surface["reconstructed_only_nodes"]
        ),
    )


def case_discrepancy_subset_landscape_from_dict(
    payload: dict[str, Any],
) -> CaseDiscrepancySubsetLandscape:
    return CaseDiscrepancySubsetLandscape(
        case_id=str(payload["case_id"]),
        source=str(payload["source"]),
        program_name=str(payload["program_name"]),
        shared_ablatable_nodes=tuple(
            str(node_label) for node_label in payload.get("shared_ablatable_nodes", [])
        ),
        released_only_ablatable_nodes=tuple(
            str(node_label)
            for node_label in payload.get("released_only_ablatable_nodes", [])
        ),
        reconstructed_only_ablatable_nodes=tuple(
            str(node_label)
            for node_label in payload.get("reconstructed_only_ablatable_nodes", [])
        ),
        subset_scores=tuple(
            discrepancy_subset_score_from_dict(score)
            for score in payload.get("subset_scores", [])
        ),
        max_samples=int(payload["max_samples"]),
        batch_size=int(payload["batch_size"]),
        use_mean_cache=bool(payload["use_mean_cache"]),
        relative_change=bool(payload["relative_change"]),
    )


def hook_discrepancy_group_score_from_dict(
    payload: dict[str, Any],
) -> HookDiscrepancyGroupScore:
    return HookDiscrepancyGroupScore(
        graph_side=str(payload["graph_side"]),
        group_kind=str(payload["group_kind"]),
        group_label=str(payload["group_label"]),
        node_labels=tuple(str(node_label) for node_label in payload.get("node_labels", [])),
        retained_behavior_after_ablation=float(
            payload["retained_behavior_after_ablation"]
        ),
        drop_from_clean=float(payload["drop_from_clean"]),
    )


def case_hook_discrepancy_followup_from_dict(
    payload: dict[str, Any],
) -> CaseHookDiscrepancyFollowup:
    return CaseHookDiscrepancyFollowup(
        case_id=str(payload["case_id"]),
        source=str(payload["source"]),
        program_name=str(payload["program_name"]),
        reconstruction_status=str(payload["reconstruction_status"]),
        released_only_supported_hook_nodes=tuple(
            str(node_label)
            for node_label in payload.get("released_only_supported_hook_nodes", [])
        ),
        reconstructed_only_supported_hook_nodes=tuple(
            str(node_label)
            for node_label in payload.get("reconstructed_only_supported_hook_nodes", [])
        ),
        group_scores=tuple(
            hook_discrepancy_group_score_from_dict(score)
            for score in payload.get("group_scores", [])
        ),
        max_samples=int(payload["max_samples"]),
        batch_size=int(payload["batch_size"]),
        use_mean_cache=bool(payload["use_mean_cache"]),
        relative_change=bool(payload["relative_change"]),
    )


def hook_discrepancy_atomic_group_from_dict(
    payload: dict[str, Any],
) -> HookDiscrepancyAtomicGroup:
    return HookDiscrepancyAtomicGroup(
        graph_side=str(payload["graph_side"]),
        group_kind=str(payload["group_kind"]),
        group_label=str(payload["group_label"]),
        node_labels=tuple(str(node_label) for node_label in payload.get("node_labels", [])),
    )


def hook_discrepancy_subset_score_from_dict(
    payload: dict[str, Any],
) -> HookDiscrepancySubsetScore:
    return HookDiscrepancySubsetScore(
        subset_kind=str(payload["subset_kind"]),
        selected_group_labels=tuple(
            str(label) for label in payload.get("selected_group_labels", [])
        ),
        ablated_node_labels=tuple(
            str(node_label) for node_label in payload.get("ablated_node_labels", [])
        ),
        retained_behavior_after_ablation=float(
            payload["retained_behavior_after_ablation"]
        ),
        drop_from_clean=float(payload["drop_from_clean"]),
    )


def case_hook_discrepancy_subset_landscape_from_dict(
    payload: dict[str, Any],
) -> CaseHookDiscrepancySubsetLandscape:
    return CaseHookDiscrepancySubsetLandscape(
        case_id=str(payload["case_id"]),
        source=str(payload["source"]),
        program_name=str(payload["program_name"]),
        reconstruction_status=str(payload["reconstruction_status"]),
        atomic_groups=tuple(
            hook_discrepancy_atomic_group_from_dict(group)
            for group in payload.get("atomic_groups", [])
        ),
        subset_scores=tuple(
            hook_discrepancy_subset_score_from_dict(score)
            for score in payload.get("subset_scores", [])
        ),
        max_samples=int(payload["max_samples"]),
        batch_size=int(payload["batch_size"]),
        use_mean_cache=bool(payload["use_mean_cache"]),
        relative_change=bool(payload["relative_change"]),
    )


def _parse_attn_result_label(node_label: str) -> tuple[str, int]:
    match = _ATTN_RESULT_RE.match(node_label)
    if match is None:
        raise ValueError(f"{node_label!r} is not an attention-result ablation node.")
    return match.group(1), int(match.group(3))


def _parse_supported_head_indexed_hook_label(node_label: str) -> tuple[str, int]:
    match = _HEAD_INDEXED_HOOK_RE.match(node_label)
    if match is None:
        raise ValueError(f"{node_label!r} is not a supported head-indexed hook node.")
    return match.group(1), int(match.group(3))


def _all_model_supported_hook_node_labels(model: Any) -> tuple[str, ...]:
    hook_dict = getattr(model, "hook_dict", {})
    available_hook_names = set(str(name) for name in hook_dict.keys())
    labels: list[str] = []
    for hook_name in sorted(available_hook_names):
        if _GLOBAL_SCALAR_HOOK_RE.match(hook_name) is not None:
            labels.append(hook_name)
            continue
        if _LAYER_SCALAR_HOOK_RE.match(hook_name) is not None:
            labels.append(hook_name)
            continue
        if re.match(
            r"^blocks\.\d+\.(?:attn\.hook_(?:q|k|v|result)|hook_[qkv]_input)$",
            hook_name,
        ):
            for head in range(int(getattr(model.cfg, "n_heads"))):
                labels.append(f"{hook_name}[{head}]")
    return tuple(sorted(labels, key=_supported_hook_node_sort_key))


def _build_nodes_to_ablate(
    model: Any,
    *,
    kept_node_labels: Iterable[str],
) -> tuple[tuple[str, ...], list[Any]]:
    import mi.compat  # noqa: F401
    from iit.utils import index
    from iit.utils.nodes import LLNode

    available_labels = _all_model_ablatable_node_labels(model)
    available_set = set(available_labels)
    kept_labels = {str(node_label) for node_label in kept_node_labels}
    unknown = tuple(sorted(kept_labels - available_set, key=_ablatable_node_sort_key))
    if unknown:
        raise ValueError(
            "Requested ablation-surface nodes are absent from the low-level model: "
            f"{unknown}"
        )
    nodes_to_ablate: list[Any] = []
    for label in available_labels:
        if label in kept_labels:
            continue
        mlp_match = _MLP_OUT_RE.match(label)
        if mlp_match is not None:
            nodes_to_ablate.append(LLNode(label, index.Ix[[None]]))
            continue
        hook_name, head_index = _parse_attn_result_label(label)
        nodes_to_ablate.append(LLNode(hook_name, index.Ix[:, :, head_index]))
    return available_labels, nodes_to_ablate


def _build_selected_supported_hook_nodes_to_ablate(
    model: Any,
    *,
    ablated_node_labels: Iterable[str],
) -> tuple[tuple[str, ...], list[Any]]:
    import mi.compat  # noqa: F401
    from iit.utils import index
    from iit.utils.nodes import LLNode

    available_labels = _all_model_supported_hook_node_labels(model)
    available_set = set(available_labels)
    requested_labels = _canonicalize_supported_hook_node_labels(ablated_node_labels)
    unknown = tuple(
        sorted(set(requested_labels) - available_set, key=_supported_hook_node_sort_key)
    )
    if unknown:
        raise ValueError(
            "Requested hook-level intervention nodes are absent from the low-level model: "
            f"{unknown}"
        )
    nodes_to_ablate: list[Any] = []
    for label in requested_labels:
        if _HEAD_INDEXED_HOOK_RE.match(label) is not None:
            hook_name, head_index = _parse_supported_head_indexed_hook_label(label)
            nodes_to_ablate.append(LLNode(hook_name, index.Ix[:, :, head_index]))
            continue
        nodes_to_ablate.append(LLNode(label, index.Ix[[None]]))
    return available_labels, nodes_to_ablate


def _get_mean_cache(
    *,
    model_pair: Any,
    dataset: Any,
    batch_size: int,
) -> dict[str, Any]:
    import torch

    loader = dataset.make_loader(batch_size=batch_size, num_workers=0)
    mean_cache: dict[str, Any] = {}
    for batch in loader:
        base_x = batch[0]
        _, cache = model_pair.ll_model.run_with_cache(base_x)
        for node_name, tensor in cache.items():
            if node_name not in mean_cache:
                mean_cache[node_name] = torch.zeros_like(tensor[0].unsqueeze(0))
            mean_cache[node_name] += tensor.mean(dim=0).unsqueeze(0) / len(loader)
    return mean_cache


def _make_ablation_hook(
    *,
    node: Any,
    mean_cache: dict[str, Any] | None,
    use_mean_cache: bool,
) -> Any:
    def zero_hook(hook_point_out: Any, hook: Any | None = None) -> Any:
        del hook
        hook_point_out[node.index.as_index] = 0
        return hook_point_out

    def mean_hook(hook_point_out: Any, hook: Any | None = None) -> Any:
        del hook
        if mean_cache is None:
            raise ValueError("mean_cache is required when use_mean_cache is true.")
        cached_tensor = mean_cache[node.name]
        hook_point_out[node.index.as_index] = cached_tensor[node.index.as_index]
        return hook_point_out

    return mean_hook if use_mean_cache else zero_hook


def _ablate_nodes(
    *,
    model_pair: Any,
    base_input: tuple[Any, ...],
    fwd_hooks: list[tuple[str, Any]],
    relative_change: bool,
) -> Any:
    import torch

    base_x = base_input[0]
    ll_out = model_pair.ll_model.run_with_hooks(base_x, fwd_hooks=fwd_hooks)
    if model_pair.hl_model.is_categorical():
        base_hl_out = model_pair.hl_model(base_x).squeeze()
        base_ll_out = model_pair.ll_model(base_x).squeeze()
        label_idx = model_pair.get_label_idxs()
        ll_out = torch.argmax(ll_out, dim=-1)[label_idx.as_index]
        base_hl_out = torch.argmax(base_hl_out, dim=-1)[label_idx.as_index]
        base_ll_out = torch.argmax(base_ll_out, dim=-1)[label_idx.as_index]
        ll_matches_hl_after_ablation = ll_out == base_hl_out
        ll_matches_hl_before_ablation = base_ll_out == base_hl_out
        changed_result = (
            (~ll_matches_hl_after_ablation).cpu().float()
            * ll_matches_hl_before_ablation.cpu().float()
        )
    else:
        base_hl_out = model_pair.hl_model(base_input).squeeze()
        base_ll_out = model_pair.ll_model(base_x).squeeze()
        ll_matches_hl_after_ablation = torch.isclose(
            ll_out.float().squeeze(),
            base_hl_out.float().to(ll_out.device),
            atol=5e-2,
        )
        ll_matches_hl_before_ablation = torch.isclose(
            base_ll_out.float(),
            base_hl_out.float(),
            atol=5e-2,
        ).cpu().float()
        changed_result = (~ll_matches_hl_after_ablation).cpu().float() * ll_matches_hl_before_ablation
    if relative_change:
        return changed_result.sum() / (ll_matches_hl_before_ablation.float().sum() + 1e-6)
    return (~ll_matches_hl_after_ablation).cpu().float().mean()


def _get_circuit_score(
    *,
    model_pair: Any,
    dataset: Any,
    nodes_to_ablate: Sequence[Any],
    mean_cache: dict[str, Any] | None,
    batch_size: int,
    use_mean_cache: bool,
    relative_change: bool,
) -> float:
    import torch

    fwd_hooks = [
        (
            node.name,
            _make_ablation_hook(
                node=node,
                mean_cache=mean_cache,
                use_mean_cache=use_mean_cache,
            ),
        )
        for node in nodes_to_ablate
    ]
    loader = dataset.make_loader(batch_size=batch_size, num_workers=0)
    result = 0.0
    with torch.no_grad():
        for batch in loader:
            base_input = batch[0]
            result += float(
                1
                - _ablate_nodes(
                    model_pair=model_pair,
                    base_input=base_input,
                    fwd_hooks=fwd_hooks,
                    relative_change=relative_change,
                )
            )
    return result / len(loader)


def _build_case_scoring_context(
    *,
    case_id: str,
    device: str,
    max_samples: int,
    batch_size: int,
    use_mean_cache: bool,
) -> _CaseScoringContext:
    import mi.compat  # noqa: F401
    from circuits_benchmark.transformers.hooked_tracr_transformer import HookedTracrTransformer
    from circuits_benchmark.utils.iit.iit_hl_model import IITHLModel
    from iit.model_pairs.iit_behavior_model_pair import IITBehaviorModelPair
    from iit.utils import IITDataset

    ensure_hf_env_vars()
    task = load_interpbench_task(case_id, device=device)
    task.model.eval()
    task.model.requires_grad_(False)
    benchmark_case = load_interpbench_benchmark_case(case_id, task=task)
    hl_model = benchmark_case.get_hl_model()
    if isinstance(hl_model, HookedTracrTransformer):
        hl_model = IITHLModel(hl_model, eval_mode=True)
    model_pair = IITBehaviorModelPair(
        hl_model=hl_model,
        ll_model=task.model,
        corr={},
        training_args={},
    )
    unique_dataset = benchmark_case.get_clean_data(
        max_samples=max_samples,
        unique_data=True,
    )
    test_set = IITDataset(unique_dataset, unique_dataset, every_combination=True)
    mean_cache = None
    if use_mean_cache:
        mean_cache = _get_mean_cache(
            model_pair=model_pair,
            dataset=unique_dataset,
            batch_size=batch_size,
        )
    available_labels = _all_model_ablatable_node_labels(task.model)
    return _CaseScoringContext(
        case_id=case_id,
        model=task.model,
        model_pair=model_pair,
        test_set=test_set,
        mean_cache=mean_cache,
        model_ablatable_nodes=available_labels,
    )


def _score_kept_node_labels_from_context(
    *,
    context: _CaseScoringContext,
    kept_node_labels: Sequence[str],
    batch_size: int,
    use_mean_cache: bool,
    relative_change: bool,
) -> float:
    _, nodes_to_ablate = _build_nodes_to_ablate(
        context.model,
        kept_node_labels=kept_node_labels,
    )
    score = _get_circuit_score(
        model_pair=context.model_pair,
        dataset=context.test_set,
        nodes_to_ablate=nodes_to_ablate,
        mean_cache=context.mean_cache,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
        relative_change=relative_change,
    )
    return score


def _score_ablated_hook_node_labels_from_context(
    *,
    context: _CaseScoringContext,
    ablated_node_labels: Sequence[str],
    batch_size: int,
    use_mean_cache: bool,
    relative_change: bool,
) -> float:
    _, nodes_to_ablate = _build_selected_supported_hook_nodes_to_ablate(
        context.model,
        ablated_node_labels=ablated_node_labels,
    )
    return _get_circuit_score(
        model_pair=context.model_pair,
        dataset=context.test_set,
        nodes_to_ablate=nodes_to_ablate,
        mean_cache=context.mean_cache,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
        relative_change=relative_change,
    )


def _canonicalize_kept_node_labels(
    kept_node_labels: Iterable[str],
) -> tuple[str, ...]:
    return tuple(sorted({str(node_label) for node_label in kept_node_labels}, key=_ablatable_node_sort_key))


def _canonicalize_supported_hook_node_labels(
    node_labels: Iterable[str],
) -> tuple[str, ...]:
    return tuple(
        sorted(
            {str(node_label) for node_label in node_labels},
            key=_supported_hook_node_sort_key,
        )
    )


def score_case_discrepancy_analysis(
    analysis: CaseDiscrepancyAnalysis,
    *,
    device: str = "cpu",
    max_samples: int = 1000,
    batch_size: int = 512,
    use_mean_cache: bool = True,
    relative_change: bool = True,
) -> CaseDiscrepancyAnalysis:
    """Attach retained-behavior scores to one pure discrepancy analysis."""
    if analysis.reconstruction_status.endswith("_reconstructed") is False:
        return replace(
            analysis,
            max_samples=max_samples,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
    context = _build_case_scoring_context(
        case_id=analysis.case_id,
        device=device,
        max_samples=max_samples,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
    )
    score_by_kept_labels: dict[tuple[str, ...], float] = {}

    def get_score(kept_node_labels: Sequence[str]) -> float:
        canonical_labels = _canonicalize_kept_node_labels(kept_node_labels)
        if canonical_labels in score_by_kept_labels:
            return score_by_kept_labels[canonical_labels]
        score_by_kept_labels[canonical_labels] = _score_kept_node_labels_from_context(
            context=context,
            kept_node_labels=canonical_labels,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
        return score_by_kept_labels[canonical_labels]

    released_score = get_score(analysis.released_ablatable_nodes)
    reconstructed_score = get_score(analysis.reconstructed_ablatable_nodes)
    shared_score = get_score(analysis.shared_ablatable_nodes)
    shared_node_set = set(analysis.shared_ablatable_nodes)
    released_node_set = set(analysis.released_ablatable_nodes)
    reconstructed_node_set = set(analysis.reconstructed_ablatable_nodes)

    def build_node_effects(
        *,
        node_labels: Sequence[str],
        parent_node_set: set[str],
        parent_score: float,
    ) -> tuple[NodeInterventionEffect, ...]:
        effects: list[NodeInterventionEffect] = []
        for node_label in node_labels:
            add_to_shared_labels = _canonicalize_kept_node_labels(shared_node_set | {node_label})
            remove_from_parent_labels = _canonicalize_kept_node_labels(
                parent_node_set - {node_label}
            )
            added_score = get_score(add_to_shared_labels)
            removed_score = get_score(remove_from_parent_labels)
            effects.append(
                NodeInterventionEffect(
                    node_label=str(node_label),
                    added_to_shared_retained_behavior=added_score,
                    added_to_shared_delta=added_score - shared_score,
                    removed_from_parent_retained_behavior=removed_score,
                    removed_from_parent_delta=parent_score - removed_score,
                )
            )
        return tuple(effects)

    return replace(
        analysis,
        model_ablatable_nodes=context.model_ablatable_nodes,
        released_retained_behavior=released_score,
        reconstructed_retained_behavior=reconstructed_score,
        shared_retained_behavior=shared_score,
        released_minus_shared=released_score - shared_score,
        reconstructed_minus_shared=reconstructed_score - shared_score,
        max_samples=max_samples,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
        relative_change=relative_change,
        released_only_node_effects=build_node_effects(
            node_labels=analysis.released_only_ablatable_nodes,
            parent_node_set=released_node_set,
            parent_score=released_score,
        ),
        reconstructed_only_node_effects=build_node_effects(
            node_labels=analysis.reconstructed_only_ablatable_nodes,
            parent_node_set=reconstructed_node_set,
            parent_score=reconstructed_score,
        ),
    )


def score_case_discrepancy_subset_landscape(
    analysis: CaseDiscrepancyAnalysis,
    *,
    device: str = "cpu",
    max_samples: int = 1000,
    batch_size: int = 512,
    use_mean_cache: bool = True,
    relative_change: bool = True,
) -> CaseDiscrepancySubsetLandscape:
    """Score every subset of the discrepancy-only nodes on the shared node base set."""
    if analysis.reconstruction_status.endswith("_reconstructed") is False:
        return CaseDiscrepancySubsetLandscape(
            case_id=analysis.case_id,
            source=analysis.source,
            program_name=analysis.program_name,
            shared_ablatable_nodes=analysis.shared_ablatable_nodes,
            released_only_ablatable_nodes=analysis.released_only_ablatable_nodes,
            reconstructed_only_ablatable_nodes=analysis.reconstructed_only_ablatable_nodes,
            subset_scores=(),
            max_samples=max_samples,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
    context = _build_case_scoring_context(
        case_id=analysis.case_id,
        device=device,
        max_samples=max_samples,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
    )
    score_by_kept_labels: dict[tuple[str, ...], float] = {}

    def get_score(kept_node_labels: Sequence[str]) -> float:
        canonical_labels = _canonicalize_kept_node_labels(kept_node_labels)
        if canonical_labels in score_by_kept_labels:
            return score_by_kept_labels[canonical_labels]
        score_by_kept_labels[canonical_labels] = _score_kept_node_labels_from_context(
            context=context,
            kept_node_labels=canonical_labels,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
        return score_by_kept_labels[canonical_labels]

    discrepancy_node_labels = tuple(
        sorted(
            {
                *analysis.released_only_ablatable_nodes,
                *analysis.reconstructed_only_ablatable_nodes,
            },
            key=_ablatable_node_sort_key,
        )
    )
    shared_node_set = set(analysis.shared_ablatable_nodes)
    released_node_set = set(analysis.released_ablatable_nodes)
    reconstructed_node_set = set(analysis.reconstructed_ablatable_nodes)
    subset_scores: list[DiscrepancySubsetScore] = []
    for bitmask in range(1 << len(discrepancy_node_labels)):
        added_node_labels = tuple(
            node_label
            for index, node_label in enumerate(discrepancy_node_labels)
            if bitmask & (1 << index)
        )
        kept_node_labels = _canonicalize_kept_node_labels(shared_node_set | set(added_node_labels))
        if not added_node_labels:
            subset_kind = "shared_kept_set"
        elif set(kept_node_labels) == released_node_set:
            subset_kind = "released_kept_set"
        elif set(kept_node_labels) == reconstructed_node_set:
            subset_kind = "reconstructed_kept_set"
        else:
            subset_kind = "intermediate_subset"
        subset_scores.append(
            DiscrepancySubsetScore(
                subset_kind=subset_kind,
                added_node_labels=added_node_labels,
                kept_node_labels=kept_node_labels,
                retained_behavior=get_score(kept_node_labels),
            )
        )
    subset_scores.sort(
        key=lambda score: (
            len(score.added_node_labels),
            score.subset_kind != "shared_kept_set",
            tuple(_ablatable_node_sort_key(node_label) for node_label in score.added_node_labels),
        )
    )
    return CaseDiscrepancySubsetLandscape(
        case_id=analysis.case_id,
        source=analysis.source,
        program_name=analysis.program_name,
        shared_ablatable_nodes=analysis.shared_ablatable_nodes,
        released_only_ablatable_nodes=analysis.released_only_ablatable_nodes,
        reconstructed_only_ablatable_nodes=analysis.reconstructed_only_ablatable_nodes,
        subset_scores=tuple(subset_scores),
        max_samples=max_samples,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
        relative_change=relative_change,
    )


def _hook_group_display_label(
    *,
    graph_side: str,
    group_kind: str,
    group_key: tuple[int, int] | int | str | None = None,
) -> str:
    side_label = (
        "released-only"
        if graph_side == "released_only"
        else "rebuilt-only"
    )
    if group_kind == "full_discrepancy_set":
        return f"{side_label} full discrepancy set"
    if group_kind == "head_bundle":
        assert isinstance(group_key, tuple) and len(group_key) == 2
        layer, head = group_key
        return f"{side_label} layer {layer} head {head} bundle"
    if group_kind == "layer_scalar_bundle":
        assert isinstance(group_key, int)
        return f"{side_label} layer {group_key} scalar bundle"
    if group_kind == "global_scalar_singleton":
        assert isinstance(group_key, str)
        return f"{side_label} {group_key}"
    raise ValueError(f"Unsupported hook-discrepancy group kind: {group_kind}")


def _build_hook_discrepancy_atomic_groups(
    *,
    provenance: CaseGroundTruthProvenance,
    graph_side: str,
) -> tuple[HookDiscrepancyAtomicGroup, ...]:
    if graph_side == "released_only":
        discrepancy_nodes = provenance.released_only_nodes
    elif graph_side == "reconstructed_only":
        discrepancy_nodes = provenance.reconstructed_only_nodes
    else:
        raise ValueError(f"Unsupported graph side: {graph_side}")
    supported_nodes = _canonicalize_supported_hook_node_labels(
        node_label
        for node_label in discrepancy_nodes
        if canonicalize_supported_hook_node_label(node_label) is not None
    )
    if not supported_nodes:
        return ()

    groups: list[HookDiscrepancyAtomicGroup] = []
    head_groups: dict[tuple[int, int], list[str]] = {}
    layer_scalar_groups: dict[int, list[str]] = {}
    global_scalar_nodes: list[str] = []
    for node_label in supported_nodes:
        head_match = _HEAD_INDEXED_HOOK_RE.match(node_label)
        if head_match is not None:
            head_groups.setdefault(
                (int(head_match.group(2)), int(head_match.group(3))),
                [],
            ).append(node_label)
            continue
        layer_scalar_match = _LAYER_SCALAR_HOOK_RE.match(node_label)
        if layer_scalar_match is not None:
            layer_scalar_groups.setdefault(int(layer_scalar_match.group(2)), []).append(
                node_label
            )
            continue
        global_scalar_nodes.append(node_label)

    for layer, head in sorted(head_groups, key=lambda item: (item[0], item[1])):
        node_labels = _canonicalize_supported_hook_node_labels(head_groups[(layer, head)])
        groups.append(
            HookDiscrepancyAtomicGroup(
                graph_side=graph_side,
                group_kind="head_bundle",
                group_label=_hook_group_display_label(
                    graph_side=graph_side,
                    group_kind="head_bundle",
                    group_key=(layer, head),
                ),
                node_labels=node_labels,
            )
        )
    for layer in sorted(layer_scalar_groups):
        node_labels = _canonicalize_supported_hook_node_labels(layer_scalar_groups[layer])
        groups.append(
            HookDiscrepancyAtomicGroup(
                graph_side=graph_side,
                group_kind="layer_scalar_bundle",
                group_label=_hook_group_display_label(
                    graph_side=graph_side,
                    group_kind="layer_scalar_bundle",
                    group_key=layer,
                ),
                node_labels=node_labels,
            )
        )
    for node_label in sorted(global_scalar_nodes, key=_supported_hook_node_sort_key):
        groups.append(
            HookDiscrepancyAtomicGroup(
                graph_side=graph_side,
                group_kind="global_scalar_singleton",
                group_label=_hook_group_display_label(
                    graph_side=graph_side,
                    group_kind="global_scalar_singleton",
                    group_key=node_label,
                ),
                node_labels=(node_label,),
            )
        )
    deduped_groups: list[HookDiscrepancyAtomicGroup] = []
    seen_node_sets: set[tuple[str, ...]] = set()
    for group in groups:
        node_labels = group.node_labels
        if node_labels in seen_node_sets:
            continue
        deduped_groups.append(group)
        seen_node_sets.add(node_labels)
    return tuple(deduped_groups)


def _build_hook_discrepancy_groups(
    *,
    provenance: CaseGroundTruthProvenance,
    graph_side: str,
) -> tuple[tuple[str, str, str, tuple[str, ...]], ...]:
    atomic_groups = _build_hook_discrepancy_atomic_groups(
        provenance=provenance,
        graph_side=graph_side,
    )
    if not atomic_groups:
        return ()
    full_node_labels = _canonicalize_supported_hook_node_labels(
        node_label
        for group in atomic_groups
        for node_label in group.node_labels
    )
    return (
        (
            graph_side,
            "full_discrepancy_set",
            _hook_group_display_label(
                graph_side=graph_side,
                group_kind="full_discrepancy_set",
            ),
            full_node_labels,
        ),
        *(
            (
                group.graph_side,
                group.group_kind,
                group.group_label,
                group.node_labels,
            )
            for group in atomic_groups
        ),
    )


def score_case_hook_discrepancy_followup(
    *,
    case: CircuitCase,
    provenance: CaseGroundTruthProvenance,
    device: str = "cpu",
    max_samples: int = 1000,
    batch_size: int = 512,
    use_mean_cache: bool = True,
    relative_change: bool = True,
) -> CaseHookDiscrepancyFollowup:
    """Score full-model hook-group ablations for discrepancy-only nodes."""
    released_only_supported_hook_nodes = _canonicalize_supported_hook_node_labels(
        node_label
        for node_label in provenance.released_only_nodes
        if canonicalize_supported_hook_node_label(node_label) is not None
    )
    reconstructed_only_supported_hook_nodes = _canonicalize_supported_hook_node_labels(
        node_label
        for node_label in provenance.reconstructed_only_nodes
        if canonicalize_supported_hook_node_label(node_label) is not None
    )
    if provenance.reconstruction_status.endswith("_reconstructed") is False:
        return CaseHookDiscrepancyFollowup(
            case_id=case.case_id,
            source=case.source,
            program_name=case.program_name,
            reconstruction_status=provenance.reconstruction_status,
            released_only_supported_hook_nodes=released_only_supported_hook_nodes,
            reconstructed_only_supported_hook_nodes=reconstructed_only_supported_hook_nodes,
            group_scores=(),
            max_samples=max_samples,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
    if (
        not released_only_supported_hook_nodes
        and not reconstructed_only_supported_hook_nodes
    ):
        return CaseHookDiscrepancyFollowup(
            case_id=case.case_id,
            source=case.source,
            program_name=case.program_name,
            reconstruction_status=provenance.reconstruction_status,
            released_only_supported_hook_nodes=released_only_supported_hook_nodes,
            reconstructed_only_supported_hook_nodes=reconstructed_only_supported_hook_nodes,
            group_scores=(),
            max_samples=max_samples,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
    context = _build_case_scoring_context(
        case_id=case.case_id,
        device=device,
        max_samples=max_samples,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
    )
    score_by_ablated_labels: dict[tuple[str, ...], float] = {}

    def get_score(ablated_node_labels: Sequence[str]) -> float:
        canonical_labels = _canonicalize_supported_hook_node_labels(ablated_node_labels)
        if canonical_labels in score_by_ablated_labels:
            return score_by_ablated_labels[canonical_labels]
        score_by_ablated_labels[canonical_labels] = _score_ablated_hook_node_labels_from_context(
            context=context,
            ablated_node_labels=canonical_labels,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
        return score_by_ablated_labels[canonical_labels]

    group_scores: list[HookDiscrepancyGroupScore] = []
    for graph_side in ("released_only", "reconstructed_only"):
        for side, group_kind, group_label, node_labels in _build_hook_discrepancy_groups(
            provenance=provenance,
            graph_side=graph_side,
        ):
            retained_behavior = get_score(node_labels)
            group_scores.append(
                HookDiscrepancyGroupScore(
                    graph_side=side,
                    group_kind=group_kind,
                    group_label=group_label,
                    node_labels=node_labels,
                    retained_behavior_after_ablation=retained_behavior,
                    drop_from_clean=1.0 - retained_behavior,
                )
            )
    group_scores.sort(
        key=lambda score: (
            score.graph_side,
            -score.drop_from_clean,
            len(score.node_labels),
            tuple(
                _supported_hook_node_sort_key(node_label)
                for node_label in score.node_labels
            ),
        )
    )
    return CaseHookDiscrepancyFollowup(
        case_id=case.case_id,
        source=case.source,
        program_name=case.program_name,
        reconstruction_status=provenance.reconstruction_status,
        released_only_supported_hook_nodes=released_only_supported_hook_nodes,
        reconstructed_only_supported_hook_nodes=reconstructed_only_supported_hook_nodes,
        group_scores=tuple(group_scores),
        max_samples=max_samples,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
        relative_change=relative_change,
    )


def score_case_hook_discrepancy_subset_landscape(
    *,
    case: CircuitCase,
    provenance: CaseGroundTruthProvenance,
    device: str = "cpu",
    max_samples: int = 1000,
    batch_size: int = 512,
    use_mean_cache: bool = True,
    relative_change: bool = True,
) -> CaseHookDiscrepancySubsetLandscape:
    """Score all subsets of the atomic discrepancy-hook groups in the full model."""
    atomic_groups = tuple(
        group
        for graph_side in ("released_only", "reconstructed_only")
        for group in _build_hook_discrepancy_atomic_groups(
            provenance=provenance,
            graph_side=graph_side,
        )
    )
    if provenance.reconstruction_status.endswith("_reconstructed") is False:
        return CaseHookDiscrepancySubsetLandscape(
            case_id=case.case_id,
            source=case.source,
            program_name=case.program_name,
            reconstruction_status=provenance.reconstruction_status,
            atomic_groups=atomic_groups,
            subset_scores=(),
            max_samples=max_samples,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
    if not atomic_groups:
        return CaseHookDiscrepancySubsetLandscape(
            case_id=case.case_id,
            source=case.source,
            program_name=case.program_name,
            reconstruction_status=provenance.reconstruction_status,
            atomic_groups=(),
            subset_scores=(),
            max_samples=max_samples,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
    context = _build_case_scoring_context(
        case_id=case.case_id,
        device=device,
        max_samples=max_samples,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
    )
    score_by_ablated_labels: dict[tuple[str, ...], float] = {}

    def get_score(ablated_node_labels: Sequence[str]) -> float:
        canonical_labels = _canonicalize_supported_hook_node_labels(ablated_node_labels)
        if canonical_labels in score_by_ablated_labels:
            return score_by_ablated_labels[canonical_labels]
        score_by_ablated_labels[canonical_labels] = _score_ablated_hook_node_labels_from_context(
            context=context,
            ablated_node_labels=canonical_labels,
            batch_size=batch_size,
            use_mean_cache=use_mean_cache,
            relative_change=relative_change,
        )
        return score_by_ablated_labels[canonical_labels]

    subset_scores: list[HookDiscrepancySubsetScore] = []
    for bitmask in range(1 << len(atomic_groups)):
        selected_groups = tuple(
            group
            for index, group in enumerate(atomic_groups)
            if bitmask & (1 << index)
        )
        ablated_node_labels = _canonicalize_supported_hook_node_labels(
            node_label
            for group in selected_groups
            for node_label in group.node_labels
        )
        if not selected_groups:
            subset_kind = "clean_baseline"
        elif len(selected_groups) == 1:
            subset_kind = "single_atomic_group"
        else:
            selected_sides = {group.graph_side for group in selected_groups}
            if len(selected_sides) == 1:
                subset_kind = "within_side_combination"
            else:
                subset_kind = "cross_side_combination"
        retained_behavior = get_score(ablated_node_labels)
        subset_scores.append(
            HookDiscrepancySubsetScore(
                subset_kind=subset_kind,
                selected_group_labels=tuple(group.group_label for group in selected_groups),
                ablated_node_labels=ablated_node_labels,
                retained_behavior_after_ablation=retained_behavior,
                drop_from_clean=1.0 - retained_behavior,
            )
        )
    subset_scores.sort(
        key=lambda score: (
            len(score.selected_group_labels),
            score.subset_kind != "clean_baseline",
            score.selected_group_labels,
        )
    )
    return CaseHookDiscrepancySubsetLandscape(
        case_id=case.case_id,
        source=case.source,
        program_name=case.program_name,
        reconstruction_status=provenance.reconstruction_status,
        atomic_groups=atomic_groups,
        subset_scores=tuple(subset_scores),
        max_samples=max_samples,
        batch_size=batch_size,
        use_mean_cache=use_mean_cache,
        relative_change=relative_change,
    )


def summarize_case_discrepancy_analyses(
    analyses: Sequence[CaseDiscrepancyAnalysis],
) -> dict[str, object]:
    """Aggregate one discrepancy-analysis suite into compact summary counts."""
    analyses = list(analyses)
    scored = [
        analysis
        for analysis in analyses
        if analysis.shared_retained_behavior is not None
    ]
    summary: dict[str, object] = {
        "n_cases": len(analyses),
        "n_with_reconstruction": sum(
            int(analysis.reconstruction_status.endswith("_reconstructed"))
            for analysis in analyses
        ),
        "n_ablation_surface_matches": sum(
            int(analysis.ablation_surface_status == "ablation_surface_matches")
            for analysis in analyses
        ),
        "n_ablation_surface_differences": sum(
            int(analysis.ablation_surface_status == "ablation_surface_differs")
            for analysis in analyses
        ),
        "n_only_non_ablatable_differences": sum(
            int(
                analysis.ablation_surface_status == "ablation_surface_matches"
                and (
                    "node_inventory_differs" in analysis.diagnostic_flags
                    or "edge_inventory_differs" in analysis.diagnostic_flags
                )
            )
            for analysis in analyses
        ),
        "n_scored_cases": len(scored),
    }
    if scored:
        released_only_effects = [
            effect
            for analysis in scored
            for effect in analysis.released_only_node_effects
        ]
        reconstructed_only_effects = [
            effect
            for analysis in scored
            for effect in analysis.reconstructed_only_node_effects
        ]
        summary.update(
            {
                "mean_released_retained_behavior": float(
                    sum(analysis.released_retained_behavior for analysis in scored if analysis.released_retained_behavior is not None)
                    / len(scored)
                ),
                "mean_reconstructed_retained_behavior": float(
                    sum(analysis.reconstructed_retained_behavior for analysis in scored if analysis.reconstructed_retained_behavior is not None)
                    / len(scored)
                ),
                "mean_shared_retained_behavior": float(
                    sum(analysis.shared_retained_behavior for analysis in scored if analysis.shared_retained_behavior is not None)
                    / len(scored)
                ),
                "n_rebuilt_outperforms_released": sum(
                    int(
                        (
                            (analysis.reconstructed_retained_behavior or 0.0)
                            - (analysis.released_retained_behavior or 0.0)
                        )
                        > _BEHAVIOR_COMPARISON_TOLERANCE
                    )
                    for analysis in scored
                ),
                "n_released_outperforms_rebuilt": sum(
                    int(
                        (
                            (analysis.released_retained_behavior or 0.0)
                            - (analysis.reconstructed_retained_behavior or 0.0)
                        )
                        > _BEHAVIOR_COMPARISON_TOLERANCE
                    )
                    for analysis in scored
                ),
                "n_scored_released_only_nodes": len(released_only_effects),
                "n_scored_reconstructed_only_nodes": len(reconstructed_only_effects),
                "n_released_only_nodes_help_shared": sum(
                    int(effect.added_to_shared_delta > _BEHAVIOR_COMPARISON_TOLERANCE)
                    for effect in released_only_effects
                ),
                "n_reconstructed_only_nodes_help_shared": sum(
                    int(effect.added_to_shared_delta > _BEHAVIOR_COMPARISON_TOLERANCE)
                    for effect in reconstructed_only_effects
                ),
                "n_released_only_nodes_needed_within_parent": sum(
                    int(effect.removed_from_parent_delta > _BEHAVIOR_COMPARISON_TOLERANCE)
                    for effect in released_only_effects
                ),
                "n_reconstructed_only_nodes_needed_within_parent": sum(
                    int(effect.removed_from_parent_delta > _BEHAVIOR_COMPARISON_TOLERANCE)
                    for effect in reconstructed_only_effects
                ),
                "comparison_tolerance": _BEHAVIOR_COMPARISON_TOLERANCE,
            }
        )
    return summary


def summarize_case_hook_discrepancy_followups(
    followups: Sequence[CaseHookDiscrepancyFollowup],
) -> dict[str, object]:
    """Aggregate hook-level full-model discrepancy ablations into compact counts."""
    followups = list(followups)
    group_scores = [
        group_score
        for followup in followups
        for group_score in followup.group_scores
    ]
    summary: dict[str, object] = {
        "n_cases": len(followups),
        "n_cases_with_group_scores": sum(int(bool(followup.group_scores)) for followup in followups),
        "n_group_scores": len(group_scores),
        "n_released_only_supported_hook_nodes": sum(
            len(followup.released_only_supported_hook_nodes)
            for followup in followups
        ),
        "n_reconstructed_only_supported_hook_nodes": sum(
            len(followup.reconstructed_only_supported_hook_nodes)
            for followup in followups
        ),
    }
    if group_scores:
        summary.update(
            {
                "max_drop_from_clean": max(
                    float(group_score.drop_from_clean) for group_score in group_scores
                ),
                "n_groups_with_material_drop": sum(
                    int(group_score.drop_from_clean > _BEHAVIOR_COMPARISON_TOLERANCE)
                    for group_score in group_scores
                ),
                "comparison_tolerance": _BEHAVIOR_COMPARISON_TOLERANCE,
            }
        )
    return summary


def summarize_case_hook_discrepancy_subset_landscapes(
    landscapes: Sequence[CaseHookDiscrepancySubsetLandscape],
) -> dict[str, object]:
    """Aggregate hook-level subset landscapes into compact summary counts."""
    landscapes = list(landscapes)
    atomic_groups = [
        group
        for landscape in landscapes
        for group in landscape.atomic_groups
    ]
    subset_scores = [
        score
        for landscape in landscapes
        for score in landscape.subset_scores
    ]
    summary: dict[str, object] = {
        "n_cases": len(landscapes),
        "n_cases_with_atomic_groups": sum(
            int(bool(landscape.atomic_groups)) for landscape in landscapes
        ),
        "n_atomic_groups": len(atomic_groups),
        "n_subset_scores": len(subset_scores),
        "n_cross_side_subset_scores": sum(
            int(score.subset_kind == "cross_side_combination")
            for score in subset_scores
        ),
    }
    if subset_scores:
        summary.update(
            {
                "max_drop_from_clean": max(
                    float(score.drop_from_clean) for score in subset_scores
                ),
                "n_subsets_with_material_drop": sum(
                    int(score.drop_from_clean > _BEHAVIOR_COMPARISON_TOLERANCE)
                    for score in subset_scores
                ),
                "comparison_tolerance": _BEHAVIOR_COMPARISON_TOLERANCE,
            }
        )
    return summary


def default_original_discrepancy_case_ids(
    *,
    cases: Sequence[CircuitCase],
    provenances: Sequence[CaseGroundTruthProvenance],
) -> list[str]:
    """Select original cases whose released and rebuilt graphs differ materially."""
    provenance_by_case = {provenance.case_id: provenance for provenance in provenances}
    selected: list[str] = []
    for case in sorted(cases, key=lambda item: case_sort_key(item.case_id)):
        if case.source != "original":
            continue
        provenance = provenance_by_case.get(case.case_id)
        if provenance is None or not provenance.reconstruction_status.endswith("_reconstructed"):
            continue
        if (
            provenance.terminal_output_status != "released_includes_terminal_output"
            or provenance.released.n_components > 1
            or provenance.released_only_nodes
            or provenance.reconstructed_only_nodes
            or provenance.released_only_edges
            or provenance.reconstructed_only_edges
        ):
            selected.append(case.case_id)
    return selected


def default_discrepancy_case_ids(
    *,
    cases: Sequence[CircuitCase],
    provenances: Sequence[CaseGroundTruthProvenance],
    include_atb: bool = False,
) -> list[str]:
    """Select materially different released-versus-rebuilt cases from the staged bank."""
    provenance_by_case = {provenance.case_id: provenance for provenance in provenances}
    selected: list[str] = []
    for case in sorted(cases, key=lambda item: case_sort_key(item.case_id)):
        if case.source != "original" and not include_atb:
            continue
        provenance = provenance_by_case.get(case.case_id)
        if provenance is None or not provenance.reconstruction_status.endswith("_reconstructed"):
            continue
        if (
            provenance.terminal_output_status != "released_includes_terminal_output"
            or provenance.released.n_components > 1
            or provenance.released_only_nodes
            or provenance.reconstructed_only_nodes
            or provenance.released_only_edges
            or provenance.reconstructed_only_edges
        ):
            selected.append(case.case_id)
    return selected


def default_ablation_surface_difference_case_ids(
    *,
    cases: Sequence[CircuitCase],
    provenances: Sequence[CaseGroundTruthProvenance],
    include_atb: bool = False,
) -> list[str]:
    """Select cases that still differ once collapsed onto the ablatable nodes."""
    provenance_by_case = {provenance.case_id: provenance for provenance in provenances}
    selected: list[str] = []
    for case in sorted(cases, key=lambda item: case_sort_key(item.case_id)):
        if case.source != "original" and not include_atb:
            continue
        provenance = provenance_by_case.get(case.case_id)
        if provenance is None or not provenance.reconstruction_status.endswith("_reconstructed"):
            continue
        if build_ablation_surface_summary(provenance)["status"] == "ablation_surface_differs":
            selected.append(case.case_id)
    return selected


def analyze_case_discrepancies(
    *,
    cases: Sequence[CircuitCase],
    provenances: Sequence[CaseGroundTruthProvenance] | None = None,
    case_ids: Sequence[str] | None = None,
    score_behavior: bool = True,
    device: str = "cpu",
    max_samples: int = 1000,
    batch_size: int = 512,
    use_mean_cache: bool = True,
    relative_change: bool = True,
) -> list[CaseDiscrepancyAnalysis]:
    """Build and optionally score discrepancy analyses for selected staged cases."""
    ordered_cases = sorted(cases, key=lambda case: case_sort_key(case.case_id))
    provenance_payload = (
        build_case_ground_truth_provenances(ordered_cases)
        if provenances is None
        else list(provenances)
    )
    provenance_by_case = {provenance.case_id: provenance for provenance in provenance_payload}
    include_case_ids = (
        default_original_discrepancy_case_ids(cases=ordered_cases, provenances=provenance_payload)
        if case_ids is None
        else [str(case_id) for case_id in case_ids]
    )
    analyses: list[CaseDiscrepancyAnalysis] = []
    for case_id in include_case_ids:
        case = next((item for item in ordered_cases if item.case_id == case_id), None)
        if case is None:
            raise ValueError(f"Requested discrepancy analysis for unknown case {case_id!r}.")
        provenance = provenance_by_case.get(case_id)
        if provenance is None:
            raise ValueError(f"No provenance payload is available for case {case_id!r}.")
        analysis = build_case_discrepancy_analysis(case=case, provenance=provenance)
        if score_behavior:
            analysis = score_case_discrepancy_analysis(
                analysis,
                device=device,
                max_samples=max_samples,
                batch_size=batch_size,
                use_mean_cache=use_mean_cache,
                relative_change=relative_change,
            )
        analyses.append(analysis)
    return analyses


def build_case_index_summary(
    case: CircuitCase,
    *,
    provenance: CaseGroundTruthProvenance,
) -> dict[str, object]:
    """Flatten one case's identity and provenance status into a summary row."""
    metadata = get_case_metadata(case.case_id)
    return {
        "case_id": case.case_id,
        "source": case.source,
        "program_name": case.program_name,
        "task_description": str(
            metadata.get("task_description", "")
            or metadata.get("task_name", "")
            or metadata.get("description", "")
        ),
        "reconstruction_status": provenance.reconstruction_status,
        "terminal_output_status": provenance.terminal_output_status,
        "diagnostic_flags": list(provenance.diagnostic_flags),
        "released_components": int(provenance.released.n_components),
    }


__all__ = [
    "CaseDiscrepancyAnalysis",
    "CaseDiscrepancySubsetLandscape",
    "CaseHookDiscrepancySubsetLandscape",
    "CaseHookDiscrepancyFollowup",
    "DiscrepancySubsetScore",
    "HookDiscrepancyAtomicGroup",
    "HookDiscrepancyGroupScore",
    "HookDiscrepancySubsetScore",
    "NodeInterventionEffect",
    "analyze_case_discrepancies",
    "default_ablation_surface_difference_case_ids",
    "build_ablation_surface_summary",
    "build_case_discrepancy_analysis",
    "build_case_index_summary",
    "case_discrepancy_analysis_from_dict",
    "case_discrepancy_subset_landscape_from_dict",
    "case_hook_discrepancy_followup_from_dict",
    "case_hook_discrepancy_subset_landscape_from_dict",
    "canonicalize_ablatable_node_label",
    "canonicalize_supported_hook_node_label",
    "default_discrepancy_case_ids",
    "default_original_discrepancy_case_ids",
    "discrepancy_subset_score_from_dict",
    "extract_ablatable_node_labels",
    "extract_supported_hook_node_labels",
    "hook_discrepancy_atomic_group_from_dict",
    "hook_discrepancy_group_score_from_dict",
    "hook_discrepancy_subset_score_from_dict",
    "node_intervention_effect_from_dict",
    "score_case_discrepancy_analysis",
    "score_case_discrepancy_subset_landscape",
    "score_case_hook_discrepancy_followup",
    "score_case_hook_discrepancy_subset_landscape",
    "summarize_case_discrepancy_analyses",
    "summarize_case_hook_discrepancy_followups",
    "summarize_case_hook_discrepancy_subset_landscapes",
]
