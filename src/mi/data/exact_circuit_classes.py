"""Grouping benchmark cases whose ground-truth circuits are the same graph.

Two cases fall in one class when their labeled node sets and directed edge
sets are equal, which is a stricter test than isomorphism.
Isomorphic-but-unequal pairs are reported separately, and the role-preserving
ones among them feed the leakage relation used to build splits.

Cross-validation assigns whole classes to folds.
Splitting a class across folds would put a case in the test fold whose exact
circuit the model has already been trained on.
"""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Mapping, Sequence

import networkx as nx
from networkx.algorithms import isomorphism
from networkx.algorithms.graph_hashing import weisfeiler_lehman_graph_hash
import torch

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankLayout,
    list_feature_bank_manifests,
    load_feature_bank_manifest,
)
from mi.data.interpbench import ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
)
from mi.utils.paths import get_additional_tracrbench_dir, get_interpbench_dir


SOURCE_LABELS = {
    "original": "InterpBench",
    "new": "ATB",
}

_BLOCK_RE = re.compile(r"blocks\.(\d+)")
_HEAD_RE = re.compile(r"\[(\d+)\]")


def _case_sort_key(case_id: str) -> tuple[int, int | str]:
    if str(case_id).isdigit():
        return (0, int(case_id))
    return (1, str(case_id))


def case_sort_key(case_id: str) -> tuple[int, int | str]:
    """Public stable sort key for mixed numeric and string case IDs."""
    return _case_sort_key(case_id)


def _mean(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    return float(sum(values)) / float(len(values))


@dataclass(frozen=True)
class CircuitCase:
    """One staged case with its ground-truth graph and program label."""

    case_id: str
    source: str
    program_name: str
    edges: tuple[tuple[str, str], ...]
    nodes: tuple[str, ...]

    @property
    def signature(self) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        """Stable exact labeled-circuit signature."""
        return (tuple(sorted(self.nodes)), tuple(sorted(self.edges)))

    @property
    def label(self) -> str:
        """Human-readable source-qualified case label."""
        return f"{SOURCE_LABELS[self.source]}:{self.case_id}"


@dataclass(frozen=True)
class ExactCircuitClass:
    """One exact labeled-circuit equality class."""

    representative_case_id: str
    members: tuple[CircuitCase, ...]
    graph: nx.DiGraph

    @property
    def n_members(self) -> int:
        return len(self.members)

    @property
    def n_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def n_edges(self) -> int:
        return self.graph.number_of_edges()

    @property
    def title(self) -> str:
        return (
            f"rep {self.representative_case_id} "
            f"({self.n_nodes} nodes / {self.n_edges} edges, {self.n_members} tasks)"
        )


@dataclass(frozen=True)
class UnlabeledIsomorphismMatch:
    """One unlabeled-isomorphic but nonidentical class pair."""

    left_representative: str
    right_representative: str
    mapping_left_to_right: dict[str, str]
    role_preserving_isomorphic: bool


@dataclass(frozen=True)
class ExactCircuitFold:
    """One grouped cross-validation fold over exact classes."""

    fold_index: int
    train_case_ids: tuple[str, ...]
    val_case_ids: tuple[str, ...]
    train_representative_case_ids: tuple[str, ...]
    val_representative_case_ids: tuple[str, ...]
    diagnostics: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "fold_index": int(self.fold_index),
            "train_case_ids": list(self.train_case_ids),
            "val_case_ids": list(self.val_case_ids),
            "train_representative_case_ids": list(self.train_representative_case_ids),
            "val_representative_case_ids": list(self.val_representative_case_ids),
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class ExactCircuitCVManifest:
    """Deterministic grouped cross-validation manifest."""

    benchmark: str
    n_folds: int
    n_cases: int
    n_exact_classes: int
    case_to_exact_class: dict[str, str]
    folds: tuple[ExactCircuitFold, ...]
    diagnostics: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "benchmark": self.benchmark,
            "n_folds": int(self.n_folds),
            "n_cases": int(self.n_cases),
            "n_exact_classes": int(self.n_exact_classes),
            "case_to_exact_class": dict(self.case_to_exact_class),
            "folds": [fold.to_dict() for fold in self.folds],
            "diagnostics": dict(self.diagnostics),
        }


def load_interpbench_program_names(data_root: Path | None = None) -> dict[str, str]:
    """Load InterpBench task descriptions from benchmark metadata."""
    interpbench_root = get_interpbench_dir() if data_root is None else Path(data_root) / "interpbench"
    metadata_path = interpbench_root / "benchmark_metadata.json"
    if not metadata_path.exists():
        return {}
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    cases = payload.get("cases", [])
    if not isinstance(cases, list):
        return {}
    names: dict[str, str] = {}
    for case in cases:
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("case_id", "")).strip()
        if not case_id:
            continue
        program_name = (
            str(case.get("task_name", "")).strip()
            or str(case.get("task_description", "")).strip()
            or str(case.get("description", "")).strip()
        )
        if program_name:
            names[case_id] = program_name
    return names


def load_additional_tracrbench_program_names() -> dict[str, str]:
    """Load the curated ATB ``case_id -> raw task_name`` mapping."""
    return {
        str(case_id): str(task_name)
        for case_id, task_name in ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME.items()
    }


def infer_case_source(case_id: str) -> str:
    """Return the source family for one staged InterpBench-style case."""
    if str(case_id) in ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME:
        return "new"
    return "original"


def _resolve_program_name(
    case_id: str,
    *,
    source: str,
    interpbench_program_names: Mapping[str, str],
    atb_program_names: Mapping[str, str],
) -> str:
    if source == "new":
        return atb_program_names.get(case_id, f"case {case_id}")
    return interpbench_program_names.get(case_id, f"case {case_id}")


def _load_pickle_edges(edges_path: Path) -> tuple[tuple[str, str], ...]:
    with open(edges_path, "rb") as handle:
        raw_edges = pickle.load(handle)
    return tuple(sorted((str(src), str(dst)) for src, dst in raw_edges))


def _load_staged_case_nodes(case_id: str) -> tuple[str, ...]:
    """Recover the full node set for one staged InterpBench-style case."""
    import gc
    import os
    from contextlib import redirect_stdout

    from mi.data.interpbench import load_interpbench_task
    from mi.data.interpbench_training_labels import (
        build_interpbench_training_label_graph,
    )
    from mi.graphs import CircuitGraphBuilder

    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        task = load_interpbench_task(case_id, device="cpu")
        patch_model, gt_edge_set = build_interpbench_training_label_graph(
            task,
            device="cpu",
        )
        graph_data = CircuitGraphBuilder().build(patch_model, ground_truth_edges=gt_edge_set)
    node_names = tuple(sorted(str(node_name) for node_name in graph_data.node_names))
    del graph_data
    del patch_model
    del task
    gc.collect()
    return node_names


def load_staged_circuit_cases(
    *,
    data_root: Path | None = None,
    include_case_ids: Sequence[str] | None = None,
    case_id_to_nodes: Mapping[str, Sequence[str]] | None = None,
    recover_exact_nodes: bool = False,
) -> list[CircuitCase]:
    """Load staged cases with ``edges.pkl`` artifacts from ``.data_dir``.

    When ``case_id_to_nodes`` is provided, it supplies the exact node set for
    each staged case.
    When ``recover_exact_nodes`` is true, the loader rebuilds each case graph to
    recover the full node inventory, including isolated nodes.
    Otherwise the staged fallback only recovers nodes that appear in at least
    one stored ground-truth edge.
    """
    interpbench_program_names = load_interpbench_program_names(data_root)
    atb_program_names = load_additional_tracrbench_program_names()
    include = None if include_case_ids is None else {str(case_id) for case_id in include_case_ids}
    resolved_data_root = None if data_root is None else Path(data_root)
    roots = (
        (
            "original",
            get_interpbench_dir()
            if resolved_data_root is None
            else resolved_data_root / "interpbench",
        ),
        (
            "new",
            get_additional_tracrbench_dir()
            if resolved_data_root is None
            else resolved_data_root / "additional_tracrbench",
        ),
    )

    cases: list[CircuitCase] = []
    for source, root in roots:
        if not root.exists():
            continue
        case_dirs = [path for path in root.iterdir() if path.is_dir() and path.name.isdigit()]
        for case_dir in sorted(case_dirs, key=lambda path: _case_sort_key(path.name)):
            if include is not None and case_dir.name not in include:
                continue
            edges_path = case_dir / "edges.pkl"
            if not edges_path.exists():
                continue
            edges = _load_pickle_edges(edges_path)
            exact_nodes = None
            if case_id_to_nodes is not None:
                exact_nodes = case_id_to_nodes.get(case_dir.name)
            nodes = (
                tuple(sorted(str(node) for node in exact_nodes))
                if exact_nodes is not None
                else (
                    _load_staged_case_nodes(case_dir.name)
                    if recover_exact_nodes
                    else tuple(
                        sorted(
                            {
                                str(node_name)
                                for source_node, target_node in edges
                                for node_name in (source_node, target_node)
                            }
                        )
                    )
                )
            )
            cases.append(
                CircuitCase(
                    case_id=case_dir.name,
                    source=source,
                    program_name=_resolve_program_name(
                        case_dir.name,
                        source=source,
                        interpbench_program_names=interpbench_program_names,
                        atb_program_names=atb_program_names,
                    ),
                    edges=edges,
                    nodes=nodes,
                )
            )
    return cases


def _torch_load_graph_payload(path: Path) -> object:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_feature_bank_case_raw_graph(
    layout: FeatureBankLayout,
    manifest: FeatureBankCaseManifest,
) -> RawGraphArtifact:
    graph_path = layout.graph_path(manifest.benchmark, manifest.case_id)
    if not graph_path.exists():
        raise FileNotFoundError(
            "Missing cached feature-bank graph artifact for "
            f"{manifest.benchmark} case {manifest.case_id!r}: {graph_path}."
        )
    raw_graph = coerce_raw_graph_artifact(_torch_load_graph_payload(graph_path))
    if int(raw_graph.num_nodes) != int(manifest.graph.num_nodes):
        raise ValueError(
            "Feature-bank graph artifact num_nodes does not match the manifest for "
            f"{manifest.benchmark} case {manifest.case_id!r}: "
            f"{int(raw_graph.num_nodes)} vs {int(manifest.graph.num_nodes)}."
        )
    if int(raw_graph.num_edges) != int(manifest.graph.num_edges):
        raise ValueError(
            "Feature-bank graph artifact num_edges does not match the manifest for "
            f"{manifest.benchmark} case {manifest.case_id!r}: "
            f"{int(raw_graph.num_edges)} vs {int(manifest.graph.num_edges)}."
        )
    if manifest.graph.graph_hash is not None:
        actual_hash = raw_graph_artifact_hash(raw_graph)
        if actual_hash != manifest.graph.graph_hash:
            raise ValueError(
                "Feature-bank graph artifact hash does not match the manifest for "
                f"{manifest.benchmark} case {manifest.case_id!r}: "
                f"{actual_hash} vs {manifest.graph.graph_hash}."
            )
    node_names = tuple(str(node_name) for node_name in raw_graph.node_names)
    if len(set(node_names)) != len(node_names):
        raise ValueError(
            "Feature-bank graph artifact contains duplicate node names for "
            f"{manifest.benchmark} case {manifest.case_id!r}."
        )
    return raw_graph


def load_feature_bank_case_raw_graph(
    layout: FeatureBankLayout,
    *,
    benchmark: str = "interpbench",
    case_id: str,
) -> RawGraphArtifact:
    """Load one validated raw graph artifact from a feature bank."""
    manifest = load_feature_bank_manifest(layout, benchmark, case_id)
    return _load_feature_bank_case_raw_graph(layout, manifest)


def load_feature_bank_case_node_names(
    layout: FeatureBankLayout,
    *,
    benchmark: str = "interpbench",
    include_case_ids: Sequence[str] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Load exact node inventories from cached feature-bank graph artifacts."""
    include = None if include_case_ids is None else {str(case_id) for case_id in include_case_ids}
    manifests = sorted(
        list_feature_bank_manifests(layout, benchmark=benchmark),
        key=lambda manifest: _case_sort_key(manifest.case_id),
    )
    case_id_to_nodes: dict[str, tuple[str, ...]] = {}
    for manifest in manifests:
        case_id = str(manifest.case_id)
        if include is not None and case_id not in include:
            continue
        raw_graph = _load_feature_bank_case_raw_graph(layout, manifest)
        case_id_to_nodes[case_id] = tuple(str(node_name) for node_name in raw_graph.node_names)
    if include is not None:
        missing_case_ids = sorted(include.difference(case_id_to_nodes), key=_case_sort_key)
        if missing_case_ids:
            raise ValueError(
                "Missing feature-bank manifests for requested cases: "
                + ", ".join(missing_case_ids)
            )
    return case_id_to_nodes


def load_feature_bank_circuit_cases(
    layout: FeatureBankLayout,
    *,
    benchmark: str = "interpbench",
    include_case_ids: Sequence[str] | None = None,
    data_root: Path | None = None,
) -> list[CircuitCase]:
    """Load exact-circuit cases from cached feature-bank graph payloads."""
    interpbench_program_names = load_interpbench_program_names(data_root)
    atb_program_names = load_additional_tracrbench_program_names()
    include = None if include_case_ids is None else {str(case_id) for case_id in include_case_ids}

    manifests = sorted(
        list_feature_bank_manifests(layout, benchmark=benchmark),
        key=lambda manifest: _case_sort_key(manifest.case_id),
    )
    cases: list[CircuitCase] = []
    for manifest in manifests:
        case_id = str(manifest.case_id)
        if include is not None and case_id not in include:
            continue
        raw_graph = _load_feature_bank_case_raw_graph(layout, manifest)
        edge_pairs = tuple(
            sorted(
                (
                    str(raw_graph.node_names[int(src_idx)]),
                    str(raw_graph.node_names[int(dst_idx)]),
                )
                for src_idx, dst_idx in raw_graph.edge_index.t().tolist()
            )
        )
        nodes = tuple(sorted(str(node_name) for node_name in raw_graph.node_names))
        source = infer_case_source(case_id)
        cases.append(
            CircuitCase(
                case_id=case_id,
                source=source,
                program_name=_resolve_program_name(
                    case_id,
                    source=source,
                    interpbench_program_names=interpbench_program_names,
                    atb_program_names=atb_program_names,
                ),
                edges=edge_pairs,
                nodes=nodes,
            )
        )
    return cases


def node_role(node_name: str) -> str:
    """Coarse node-role label for display and role-preserving checks."""
    if node_name == "hook_embed":
        return "embed"
    if node_name == "hook_pos_embed":
        return "pos_embed"
    ordered_patterns = (
        ("hook_resid_pre", "resid_pre"),
        ("hook_resid_post", "resid_post"),
        ("hook_mlp_in", "mlp_in"),
        ("hook_mlp_out", "mlp_out"),
        ("attn.hook_result", "attn_result"),
        ("hook_q_input", "q_input"),
        ("hook_k_input", "k_input"),
        ("hook_v_input", "v_input"),
        ("attn.hook_q", "q"),
        ("attn.hook_k", "k"),
        ("attn.hook_v", "v"),
        (".mlp", "mlp"),
        (".attn", "attn"),
    )
    for token, role in ordered_patterns:
        if token in node_name:
            return role
    return "other"


def short_node_label(node_name: str) -> str:
    """Compact on-graph node label that still exposes component identity."""
    if node_name in {"hook_embed", "hook_pos_embed"}:
        return node_name.replace("hook_", "")

    block_match = _BLOCK_RE.search(node_name)
    head_match = _HEAD_RE.search(node_name)
    block_prefix = f"L{block_match.group(1)}" if block_match else "L?"
    head_suffix = f"[H{head_match.group(1)}]" if head_match else ""

    replacements = (
        ("blocks.", ""),
        (".attn.", "."),
        (".hook_", "."),
        (".mlp.", "."),
        ("hook_", ""),
    )
    short_name = node_name
    for old, new in replacements:
        short_name = short_name.replace(old, new)
    short_name = short_name.replace("[", "[H")
    if short_name.startswith("0.") or short_name.startswith("1.") or short_name.startswith("2."):
        short_name = short_name.split(".", maxsplit=1)[1]
    return f"{block_prefix}{head_suffix}\n{short_name}"


def build_case_graph(case: CircuitCase) -> nx.DiGraph:
    """Build a display graph for one case."""
    graph = nx.DiGraph()
    for node in case.nodes:
        graph.add_node(node, role=node_role(node))
    graph.add_edges_from(case.edges)
    for node_name in graph.nodes:
        graph.nodes[node_name].setdefault("role", node_role(str(node_name)))
    return graph


def build_exact_circuit_classes(cases: Sequence[CircuitCase]) -> list[ExactCircuitClass]:
    """Group cases by exact labeled node-set and edge-set equality."""
    grouped: dict[
        tuple[tuple[str, ...], tuple[tuple[str, str], ...]],
        list[CircuitCase],
    ] = defaultdict(list)
    for case in cases:
        grouped[case.signature].append(case)

    exact_classes: list[ExactCircuitClass] = []
    for members in grouped.values():
        ordered_members = tuple(sorted(members, key=lambda case: _case_sort_key(case.case_id)))
        representative = ordered_members[0]
        exact_classes.append(
            ExactCircuitClass(
                representative_case_id=representative.case_id,
                members=ordered_members,
                graph=build_case_graph(representative),
            )
        )

    exact_classes.sort(
        key=lambda group: (
            group.n_nodes,
            group.n_edges,
            _case_sort_key(group.representative_case_id),
        )
    )
    return exact_classes


def _sorted_degree_signature(graph: nx.DiGraph) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return deterministic in/out-degree multisets for fast isomorphism filtering."""
    return (
        tuple(sorted(int(degree) for _node, degree in graph.in_degree())),
        tuple(sorted(int(degree) for _node, degree in graph.out_degree())),
    )


def _unlabeled_isomorphism_filter_key(exact_class: ExactCircuitClass) -> tuple[object, ...]:
    """Cheap structural signature used before exact VF2 matching."""
    graph = exact_class.graph
    return (
        int(exact_class.n_nodes),
        int(exact_class.n_edges),
        _sorted_degree_signature(graph),
        weisfeiler_lehman_graph_hash(graph),
    )


def _role_aware_isomorphism_hash(exact_class: ExactCircuitClass) -> str:
    """Return a role-aware WL hash for fast role-preserving rejection."""
    return weisfeiler_lehman_graph_hash(exact_class.graph, node_attr="role")


def exact_class_group_ids(
    exact_classes: Sequence[ExactCircuitClass],
) -> dict[str, str]:
    """Return the representative exact-class ID for every member case."""
    mapping: dict[str, str] = {}
    for exact_class in exact_classes:
        for member in exact_class.members:
            mapping[member.case_id] = exact_class.representative_case_id
    return mapping


def find_unlabeled_isomorphic_matches(
    exact_classes: Sequence[ExactCircuitClass],
) -> list[UnlabeledIsomorphismMatch]:
    """Find unlabeled-isomorphic but nonidentical class pairs."""
    buckets: dict[tuple[object, ...], list[tuple[ExactCircuitClass, str]]] = defaultdict(list)
    for exact_class in exact_classes:
        buckets[_unlabeled_isomorphism_filter_key(exact_class)].append(
            (exact_class, _role_aware_isomorphism_hash(exact_class))
        )

    matches: list[UnlabeledIsomorphismMatch] = []
    for bucket in buckets.values():
        for index, (left, left_role_hash) in enumerate(bucket):
            for right, right_role_hash in bucket[index + 1 :]:
                matcher = isomorphism.DiGraphMatcher(left.graph, right.graph)
                if not matcher.is_isomorphic():
                    continue
                role_preserving_isomorphic = False
                if left_role_hash == right_role_hash:
                    role_matcher = isomorphism.DiGraphMatcher(
                        left.graph,
                        right.graph,
                        node_match=lambda left_attrs, right_attrs: left_attrs["role"] == right_attrs["role"],
                    )
                    role_preserving_isomorphic = role_matcher.is_isomorphic()
                matches.append(
                    UnlabeledIsomorphismMatch(
                        left_representative=left.representative_case_id,
                        right_representative=right.representative_case_id,
                        mapping_left_to_right={
                            str(key): str(value)
                            for key, value in matcher.mapping.items()
                        },
                        role_preserving_isomorphic=role_preserving_isomorphic,
                    )
                )
    return matches


def _source_counts(classes: Sequence[ExactCircuitClass]) -> dict[str, int]:
    counts = {"original": 0, "new": 0}
    for exact_class in classes:
        for member in exact_class.members:
            counts[member.source] = counts.get(member.source, 0) + 1
    return counts


def _graph_size_summary(classes: Sequence[ExactCircuitClass]) -> dict[str, float]:
    node_counts = [exact_class.n_nodes for exact_class in classes]
    edge_counts = [exact_class.n_edges for exact_class in classes]
    if not node_counts:
        return {
            "n_nodes_min": 0.0,
            "n_nodes_mean": 0.0,
            "n_nodes_max": 0.0,
            "n_edges_min": 0.0,
            "n_edges_mean": 0.0,
            "n_edges_max": 0.0,
        }
    return {
        "n_nodes_min": float(min(node_counts)),
        "n_nodes_mean": _mean(node_counts),
        "n_nodes_max": float(max(node_counts)),
        "n_edges_min": float(min(edge_counts)),
        "n_edges_mean": _mean(edge_counts),
        "n_edges_max": float(max(edge_counts)),
    }


def _fold_diagnostics(
    *,
    train_classes: Sequence[ExactCircuitClass],
    val_classes: Sequence[ExactCircuitClass],
) -> dict[str, object]:
    train_cases = sum(exact_class.n_members for exact_class in train_classes)
    val_cases = sum(exact_class.n_members for exact_class in val_classes)
    diagnostics: dict[str, object] = {
        "n_train_exact_classes": len(train_classes),
        "n_val_exact_classes": len(val_classes),
        "n_train_cases": int(train_cases),
        "n_val_cases": int(val_cases),
        "train_source_counts": _source_counts(train_classes),
        "val_source_counts": _source_counts(val_classes),
    }
    diagnostics.update(
        {
            f"train_{key}": value
            for key, value in _graph_size_summary(train_classes).items()
        }
    )
    diagnostics.update(
        {
            f"val_{key}": value
            for key, value in _graph_size_summary(val_classes).items()
        }
    )
    return diagnostics


def build_exact_circuit_cv_manifest(
    exact_classes: Sequence[ExactCircuitClass],
    *,
    benchmark: str = "interpbench",
    n_folds: int = 10,
) -> ExactCircuitCVManifest:
    """Build a deterministic grouped CV manifest over exact circuit classes."""
    if n_folds <= 1:
        raise ValueError("Exact-circuit grouped CV requires at least two folds.")
    ordered_classes = sorted(
        exact_classes,
        key=lambda exact_class: (
            -exact_class.n_members,
            -exact_class.n_nodes,
            -exact_class.n_edges,
            _case_sort_key(exact_class.representative_case_id),
        ),
    )
    if len(ordered_classes) < n_folds:
        raise ValueError(
            f"Cannot build {n_folds}-fold CV from only {len(ordered_classes)} exact classes."
        )

    fold_classes: list[list[ExactCircuitClass]] = [[] for _ in range(n_folds)]
    fold_case_counts = [0 for _ in range(n_folds)]
    for exact_class in ordered_classes:
        fold_index = min(
            range(n_folds),
            key=lambda index: (
                len(fold_classes[index]),
                fold_case_counts[index],
                index,
            ),
        )
        fold_classes[fold_index].append(exact_class)
        fold_case_counts[fold_index] += exact_class.n_members

    all_exact_classes = sorted(
        exact_classes,
        key=lambda exact_class: _case_sort_key(exact_class.representative_case_id),
    )
    case_to_class = exact_class_group_ids(all_exact_classes)
    folds: list[ExactCircuitFold] = []
    for fold_index, val_classes in enumerate(fold_classes):
        train_classes = [
            exact_class
            for other_index, bucket in enumerate(fold_classes)
            if other_index != fold_index
            for exact_class in bucket
        ]
        train_case_ids = tuple(
            sorted(
                (
                    member.case_id
                    for exact_class in train_classes
                    for member in exact_class.members
                ),
                key=_case_sort_key,
            )
        )
        val_case_ids = tuple(
            sorted(
                (
                    member.case_id
                    for exact_class in val_classes
                    for member in exact_class.members
                ),
                key=_case_sort_key,
            )
        )
        folds.append(
            ExactCircuitFold(
                fold_index=fold_index,
                train_case_ids=train_case_ids,
                val_case_ids=val_case_ids,
                train_representative_case_ids=tuple(
                    sorted(
                        (exact_class.representative_case_id for exact_class in train_classes),
                        key=_case_sort_key,
                    )
                ),
                val_representative_case_ids=tuple(
                    sorted(
                        (exact_class.representative_case_id for exact_class in val_classes),
                        key=_case_sort_key,
                    )
                ),
                diagnostics=_fold_diagnostics(
                    train_classes=train_classes,
                    val_classes=val_classes,
                ),
            )
        )

    diagnostics = {
        "n_original_cases": sum(
            1
            for exact_class in all_exact_classes
            for member in exact_class.members
            if member.source == "original"
        ),
        "n_new_cases": sum(
            1
            for exact_class in all_exact_classes
            for member in exact_class.members
            if member.source == "new"
        ),
        "fold_val_exact_class_counts": [
            int(len(bucket))
            for bucket in fold_classes
        ],
        "fold_val_case_counts": [
            int(sum(exact_class.n_members for exact_class in bucket))
            for bucket in fold_classes
        ],
    }
    return ExactCircuitCVManifest(
        benchmark=str(benchmark),
        n_folds=int(n_folds),
        n_cases=int(sum(exact_class.n_members for exact_class in all_exact_classes)),
        n_exact_classes=len(all_exact_classes),
        case_to_exact_class=case_to_class,
        folds=tuple(folds),
        diagnostics=diagnostics,
    )


def build_feature_bank_exact_circuit_cv_manifest(
    layout: FeatureBankLayout,
    *,
    benchmark: str = "interpbench",
    case_ids: Sequence[str] | None = None,
    n_folds: int = 10,
) -> ExactCircuitCVManifest:
    """Build grouped exact-class CV folds from cached feature-bank graphs."""
    cases = load_feature_bank_circuit_cases(
        layout,
        benchmark=benchmark,
        include_case_ids=case_ids,
    )
    return build_exact_circuit_cv_manifest(
        build_exact_circuit_classes(cases),
        benchmark=benchmark,
        n_folds=n_folds,
    )


__all__ = [
    "case_sort_key",
    "CircuitCase",
    "ExactCircuitCVManifest",
    "ExactCircuitClass",
    "ExactCircuitFold",
    "SOURCE_LABELS",
    "UnlabeledIsomorphismMatch",
    "build_case_graph",
    "build_exact_circuit_classes",
    "build_exact_circuit_cv_manifest",
    "build_feature_bank_exact_circuit_cv_manifest",
    "exact_class_group_ids",
    "find_unlabeled_isomorphic_matches",
    "infer_case_source",
    "load_additional_tracrbench_program_names",
    "load_feature_bank_case_node_names",
    "load_feature_bank_case_raw_graph",
    "load_feature_bank_circuit_cases",
    "load_interpbench_program_names",
    "load_staged_circuit_cases",
    "node_role",
    "short_node_label",
]
