"""Provenance analysis for released InterpBench-style circuit graphs.

This module compares the released ``edges.pkl`` edge list against a graph
rebuilt from the current benchmark source when such a rebuild is available.

The goal is diagnostic rather than mechanistic:

- the released edge list is the benchmark artifact distributed with the case
- the rebuilt graph shows what the current benchmark source exposes for that case
- differences such as missing output-adjacent nodes or disconnected fragments are
  surfaced explicitly instead of being hidden behind one graph view
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import networkx as nx

from mi.data.exact_circuit_classes import (
    CircuitCase,
    case_sort_key,
    load_feature_bank_case_raw_graph,
    node_role,
)
from mi.data.feature_bank import FeatureBankLayout


RESID_POST_TOKEN = "hook_resid_post"


def _sorted_nodes(nodes: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted((str(node) for node in nodes), key=str))


def _sorted_edges(edges: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(((str(src), str(dst)) for src, dst in edges), key=lambda edge: edge))


def _graph_from_nodes_edges(
    *,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    return graph


def _component_kind(role_counts: Sequence[tuple[str, int]]) -> str:
    roles = {role for role, count in role_counts if count > 0}
    if "resid_post" in roles:
        if "attn_result" in roles:
            return "attention writeback"
        return "output boundary"
    if {"q_input", "k_input", "v_input"} & roles:
        return "attention input prep"
    if {"q", "k", "v", "attn"} & roles:
        return "attention internals"
    if {"mlp_in", "mlp_out", "mlp"} & roles:
        return "mlp fragment"
    if {"embed", "pos_embed"} & roles:
        return "embedding source"
    return "mixed fragment"


@dataclass(frozen=True)
class CircuitComponentSummary:
    """One weakly connected component inside one circuit snapshot."""

    component_index: int
    n_nodes: int
    n_edges: int
    kind: str
    role_counts: tuple[tuple[str, int], ...]
    exemplar_nodes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_index": int(self.component_index),
            "n_nodes": int(self.n_nodes),
            "n_edges": int(self.n_edges),
            "kind": self.kind,
            "role_counts": [
                {"role": str(role), "count": int(count)}
                for role, count in self.role_counts
            ],
            "exemplar_nodes": list(self.exemplar_nodes),
        }


@dataclass(frozen=True)
class CircuitGraphSnapshot:
    """One graph snapshot used in provenance comparisons."""

    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    n_components: int
    resid_post_nodes: tuple[str, ...]
    resid_post_in_degree: int | None
    resid_post_out_degree: int | None
    terminal_node: str | None
    components: tuple[CircuitComponentSummary, ...]

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def has_resid_post_node(self) -> bool:
        return bool(self.resid_post_nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_nodes": int(self.n_nodes),
            "n_edges": int(self.n_edges),
            "n_components": int(self.n_components),
            "has_resid_post_node": bool(self.has_resid_post_node),
            "resid_post_nodes": list(self.resid_post_nodes),
            "resid_post_in_degree": (
                None if self.resid_post_in_degree is None else int(self.resid_post_in_degree)
            ),
            "resid_post_out_degree": (
                None if self.resid_post_out_degree is None else int(self.resid_post_out_degree)
            ),
            "terminal_node": self.terminal_node,
            "components": [component.to_dict() for component in self.components],
        }


@dataclass(frozen=True)
class CaseGroundTruthProvenance:
    """Released-vs-rebuilt provenance for one staged case."""

    case_id: str
    source: str
    benchmark_case_origin: str
    benchmark_case_reference: str
    reconstruction_status: str
    terminal_output_status: str
    diagnostic_flags: tuple[str, ...]
    released: CircuitGraphSnapshot
    reconstructed: CircuitGraphSnapshot | None
    shared_nodes: tuple[str, ...]
    released_only_nodes: tuple[str, ...]
    reconstructed_only_nodes: tuple[str, ...]
    released_only_edges: tuple[tuple[str, str], ...]
    reconstructed_only_edges: tuple[tuple[str, str], ...]
    reconstruction_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "source": self.source,
            "benchmark_case_origin": self.benchmark_case_origin,
            "benchmark_case_reference": self.benchmark_case_reference,
            "reconstruction_status": self.reconstruction_status,
            "terminal_output_status": self.terminal_output_status,
            "diagnostic_flags": list(self.diagnostic_flags),
            "released": self.released.to_dict(),
            "reconstructed": None if self.reconstructed is None else self.reconstructed.to_dict(),
            "shared_nodes": list(self.shared_nodes),
            "released_only_nodes": list(self.released_only_nodes),
            "reconstructed_only_nodes": list(self.reconstructed_only_nodes),
            "released_only_edges": [list(edge) for edge in self.released_only_edges],
            "reconstructed_only_edges": [list(edge) for edge in self.reconstructed_only_edges],
            "reconstruction_error": self.reconstruction_error,
        }


def build_circuit_snapshot(
    *,
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
    terminal_node: str | None = None,
) -> CircuitGraphSnapshot:
    """Build one graph snapshot from labeled nodes and edges."""
    normalized_nodes = {str(node) for node in nodes}
    normalized_edges = tuple((str(src), str(dst)) for src, dst in edges)
    for source, target in normalized_edges:
        normalized_nodes.add(source)
        normalized_nodes.add(target)
    if terminal_node is not None:
        normalized_nodes.add(str(terminal_node))
    ordered_nodes = _sorted_nodes(normalized_nodes)
    ordered_edges = _sorted_edges(normalized_edges)
    graph = _graph_from_nodes_edges(nodes=ordered_nodes, edges=ordered_edges)
    resid_post_nodes = tuple(
        sorted(
            [node for node in ordered_nodes if RESID_POST_TOKEN in str(node)],
            key=str,
        )
    )
    resid_post_in_degree: int | None = None
    resid_post_out_degree: int | None = None
    if len(resid_post_nodes) == 1:
        resid_post_in_degree = int(graph.in_degree(resid_post_nodes[0]))
        resid_post_out_degree = int(graph.out_degree(resid_post_nodes[0]))

    components: list[CircuitComponentSummary] = []
    weak_components = sorted(
        nx.weakly_connected_components(graph),
        key=lambda nodes_in_component: (
            -len(nodes_in_component),
            sorted(str(node) for node in nodes_in_component),
        ),
    )
    for component_index, component_nodes in enumerate(weak_components):
        subgraph = graph.subgraph(component_nodes).copy()
        role_counter = Counter(node_role(str(node)) for node in subgraph.nodes())
        role_counts = tuple(
            sorted(role_counter.items(), key=lambda item: (-item[1], item[0]))
        )
        exemplar_nodes = tuple(sorted((str(node) for node in component_nodes), key=str)[:6])
        components.append(
            CircuitComponentSummary(
                component_index=component_index,
                n_nodes=int(subgraph.number_of_nodes()),
                n_edges=int(subgraph.number_of_edges()),
                kind=_component_kind(role_counts),
                role_counts=role_counts,
                exemplar_nodes=exemplar_nodes,
            )
        )

    return CircuitGraphSnapshot(
        nodes=ordered_nodes,
        edges=ordered_edges,
        n_components=len(weak_components),
        resid_post_nodes=resid_post_nodes,
        resid_post_in_degree=resid_post_in_degree,
        resid_post_out_degree=resid_post_out_degree,
        terminal_node=None if terminal_node is None else str(terminal_node),
        components=tuple(components),
    )


def _load_benchmark_case(case_id: str) -> Any:
    from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case

    return load_interpbench_benchmark_case(case_id)


def _benchmark_case_origin(case: Any) -> str:
    module_name = str(getattr(case.__class__, "__module__", ""))
    class_name = str(getattr(case.__class__, "__name__", ""))
    if module_name.startswith("circuits_benchmark.benchmark.cases"):
        return "vendored_interpbench"
    if module_name.startswith("mi.additional_tracrbench_cases"):
        return "staged_atb_module"
    if class_name == "ArtifactOnlyAdditionalTracrBenchCase":
        return "artifact_only_atb"
    return "other"


def _benchmark_case_reference(case: Any) -> str:
    if hasattr(case, "get_relative_path_from_root"):
        try:
            return str(case.get_relative_path_from_root())
        except Exception:
            pass
    task_name = getattr(case, "task_name", None)
    if task_name:
        return f"tracrbench:{task_name}"
    case_name = getattr(case, "get_name", None)
    if callable(case_name):
        try:
            return str(case_name())
        except Exception:
            pass
    return str(case.__class__.__name__)


def _reconstruct_snapshot_from_case(case: Any) -> CircuitGraphSnapshot:
    if not hasattr(case, "get_ll_gt_circuit"):
        raise AttributeError("benchmark case does not expose get_ll_gt_circuit")
    circuit = case.get_ll_gt_circuit(granularity="acdc_hooks")
    terminal_node: str | None = None
    if hasattr(circuit, "get_result_node"):
        try:
            terminal_candidate = circuit.get_result_node()
        except Exception:
            terminal_candidate = None
        if terminal_candidate is not None:
            terminal_node = str(terminal_candidate)
    nodes = tuple(sorted((str(node) for node in circuit.nodes), key=str))
    edges = tuple(sorted(((str(src), str(dst)) for src, dst in circuit.edges), key=lambda edge: edge))
    node_set = set(nodes)
    edge_endpoint_nodes = {endpoint for edge in edges for endpoint in edge}
    if not edge_endpoint_nodes.issubset(node_set):
        missing = tuple(sorted(edge_endpoint_nodes - node_set, key=str))
        raise ValueError(
            "reconstructed circuit edges reference nodes absent from circuit.nodes: "
            f"{missing}"
        )
    if terminal_node is not None and terminal_node not in node_set:
        raise ValueError(
            "reconstructed circuit result node is absent from circuit.nodes: "
            f"{terminal_node}"
        )
    return build_circuit_snapshot(nodes=nodes, edges=edges, terminal_node=terminal_node)


def _reconstruction_status(origin: str) -> str:
    if origin == "vendored_interpbench":
        return "benchmark_native_reconstructed"
    if origin == "staged_atb_module":
        return "staged_module_reconstructed"
    if origin == "artifact_only_atb":
        return "artifact_only_reconstructed"
    return "other_reconstructed"


def _feature_bank_graph_reference(
    layout: FeatureBankLayout,
    *,
    benchmark: str,
    case_id: str,
) -> str:
    graph_path = layout.graph_path(benchmark, case_id)
    try:
        return str(graph_path.relative_to(layout.root))
    except ValueError:
        return str(graph_path)


def _reconstruct_snapshot_from_feature_bank_graph(
    *,
    layout: FeatureBankLayout,
    benchmark: str,
    case_id: str,
) -> CircuitGraphSnapshot:
    raw_graph = load_feature_bank_case_raw_graph(
        layout,
        benchmark=benchmark,
        case_id=case_id,
    )
    edges = tuple(
        sorted(
            (
                str(raw_graph.node_names[int(src_idx)]),
                str(raw_graph.node_names[int(dst_idx)]),
            )
            for src_idx, dst_idx in raw_graph.edge_index.t().tolist()
        )
    )
    nodes = tuple(str(node_name) for node_name in raw_graph.node_names)
    resid_post_nodes = tuple(
        sorted(node_name for node_name in nodes if RESID_POST_TOKEN in str(node_name))
    )
    terminal_node = resid_post_nodes[0] if len(resid_post_nodes) == 1 else None
    return build_circuit_snapshot(nodes=nodes, edges=edges, terminal_node=terminal_node)


def _terminal_output_status(
    released: CircuitGraphSnapshot,
    reconstructed: CircuitGraphSnapshot | None,
    *,
    reconstruction_status: str,
) -> str:
    if reconstruction_status == "unavailable":
        return "unresolved_without_reconstruction"
    if reconstruction_status == "failed":
        return "unresolved_after_reconstruction_failure"
    assert reconstructed is not None
    terminal_node = reconstructed.terminal_node
    if terminal_node is None:
        return "unresolved_without_terminal_node"
    if terminal_node in set(released.nodes):
        return "released_includes_terminal_output"
    terminal_in_degree = int(
        sum(1 for source, target in reconstructed.edges if target == terminal_node)
    )
    terminal_out_degree = int(
        sum(1 for source, target in reconstructed.edges if source == terminal_node)
    )
    if terminal_in_degree == 0 and terminal_out_degree == 0:
        return "isolated_terminal_output_only_in_reconstruction"
    return "terminal_output_only_in_reconstruction"


def _diagnostic_flags(
    released: CircuitGraphSnapshot,
    reconstructed: CircuitGraphSnapshot | None,
    *,
    reconstruction_status: str,
    released_only_nodes: tuple[str, ...],
    reconstructed_only_nodes: tuple[str, ...],
    released_only_edges: tuple[tuple[str, str], ...],
    reconstructed_only_edges: tuple[tuple[str, str], ...],
) -> tuple[str, ...]:
    flags: list[str] = []
    if released.n_components > 1:
        flags.append("released_disconnected")
    if released.has_resid_post_node:
        flags.append("released_has_resid_post_node")
    else:
        flags.append("released_without_resid_post_node")
    if reconstruction_status.endswith("_reconstructed"):
        assert reconstructed is not None
        if reconstructed.n_components > 1:
            flags.append("reconstructed_disconnected")
        else:
            flags.append("reconstructed_connected")
        if reconstructed.terminal_node is not None:
            flags.append("reconstructed_has_terminal_node")
        else:
            flags.append("reconstructed_without_terminal_node")
        if released.n_components > 1 and reconstructed.n_components == 1:
            flags.append("released_fragmentation_reconnected")
        if released_only_nodes or reconstructed_only_nodes:
            flags.append("node_inventory_differs")
        if released_only_edges or reconstructed_only_edges:
            flags.append("edge_inventory_differs")
    elif reconstruction_status == "unavailable":
        flags.append("reconstruction_unavailable")
    else:
        flags.append("reconstruction_failed")
    return tuple(flags)


def _finalize_case_ground_truth_provenance(
    case: CircuitCase,
    *,
    benchmark_case_origin: str,
    benchmark_case_reference: str,
    reconstruction_status: str,
    reconstructed: CircuitGraphSnapshot | None,
    reconstruction_error: str | None,
) -> CaseGroundTruthProvenance:
    released = build_circuit_snapshot(nodes=case.nodes, edges=case.edges)
    released_node_set = set(released.nodes)
    released_edge_set = set(released.edges)
    reconstructed_node_set = set(reconstructed.nodes) if reconstructed is not None else set()
    reconstructed_edge_set = set(reconstructed.edges) if reconstructed is not None else set()

    shared_nodes = tuple(sorted(released_node_set & reconstructed_node_set, key=str))
    released_only_nodes = tuple(sorted(released_node_set - reconstructed_node_set, key=str))
    reconstructed_only_nodes = tuple(sorted(reconstructed_node_set - released_node_set, key=str))
    released_only_edges = tuple(sorted(released_edge_set - reconstructed_edge_set, key=lambda edge: edge))
    reconstructed_only_edges = tuple(sorted(reconstructed_edge_set - released_edge_set, key=lambda edge: edge))

    return CaseGroundTruthProvenance(
        case_id=case.case_id,
        source=case.source,
        benchmark_case_origin=benchmark_case_origin,
        benchmark_case_reference=benchmark_case_reference,
        reconstruction_status=reconstruction_status,
        terminal_output_status=_terminal_output_status(
            released,
            reconstructed,
            reconstruction_status=reconstruction_status,
        ),
        diagnostic_flags=_diagnostic_flags(
            released,
            reconstructed,
            reconstruction_status=reconstruction_status,
            released_only_nodes=released_only_nodes,
            reconstructed_only_nodes=reconstructed_only_nodes,
            released_only_edges=released_only_edges,
            reconstructed_only_edges=reconstructed_only_edges,
        ),
        released=released,
        reconstructed=reconstructed,
        shared_nodes=shared_nodes,
        released_only_nodes=released_only_nodes,
        reconstructed_only_nodes=reconstructed_only_nodes,
        released_only_edges=released_only_edges,
        reconstructed_only_edges=reconstructed_only_edges,
        reconstruction_error=reconstruction_error,
    )


def analyze_case_ground_truth_provenance(case: CircuitCase) -> CaseGroundTruthProvenance:
    """Compare one released case against a graph rebuilt from benchmark source."""
    benchmark_case_origin = "unresolved"
    benchmark_case_reference = ""
    reconstruction_status = "unavailable"
    reconstructed: CircuitGraphSnapshot | None = None
    reconstruction_error: str | None = None

    try:
        benchmark_case = _load_benchmark_case(case.case_id)
        benchmark_case_origin = _benchmark_case_origin(benchmark_case)
        benchmark_case_reference = _benchmark_case_reference(benchmark_case)
        if hasattr(benchmark_case, "get_ll_gt_circuit"):
            reconstructed = _reconstruct_snapshot_from_case(benchmark_case)
            reconstruction_status = _reconstruction_status(benchmark_case_origin)
        else:
            reconstruction_status = "unavailable"
    except FileNotFoundError as exc:
        reconstruction_status = "unavailable"
        reconstruction_error = str(exc)
    except (AttributeError, NotImplementedError) as exc:
        reconstruction_status = "unavailable"
        reconstruction_error = str(exc)
    except Exception as exc:
        reconstruction_status = "failed"
        reconstruction_error = f"{type(exc).__name__}: {exc}"

    return _finalize_case_ground_truth_provenance(
        case,
        benchmark_case_origin=benchmark_case_origin,
        benchmark_case_reference=benchmark_case_reference,
        reconstruction_status=reconstruction_status,
        reconstructed=reconstructed,
        reconstruction_error=reconstruction_error,
    )


def build_case_ground_truth_provenances_from_feature_bank(
    cases: Sequence[CircuitCase],
    *,
    layout: FeatureBankLayout,
    benchmark: str = "interpbench",
) -> list[CaseGroundTruthProvenance]:
    """Build released-vs-reconstructed provenance from cached feature-bank graphs."""
    ordered_cases = sorted(cases, key=lambda case: case_sort_key(case.case_id))
    provenances: list[CaseGroundTruthProvenance] = []
    for case in ordered_cases:
        reconstructed: CircuitGraphSnapshot | None = None
        reconstruction_status = "unavailable"
        reconstruction_error: str | None = None
        try:
            reconstructed = _reconstruct_snapshot_from_feature_bank_graph(
                layout=layout,
                benchmark=benchmark,
                case_id=case.case_id,
            )
            reconstruction_status = "feature_bank_graph_reconstructed"
        except FileNotFoundError as exc:
            reconstruction_status = "unavailable"
            reconstruction_error = str(exc)
        except Exception as exc:
            reconstruction_status = "failed"
            reconstruction_error = f"{type(exc).__name__}: {exc}"
        provenances.append(
            _finalize_case_ground_truth_provenance(
                case,
                benchmark_case_origin="feature_bank_graph",
                benchmark_case_reference=_feature_bank_graph_reference(
                    layout,
                    benchmark=benchmark,
                    case_id=case.case_id,
                ),
                reconstruction_status=reconstruction_status,
                reconstructed=reconstructed,
                reconstruction_error=reconstruction_error,
            )
        )
    return provenances


def build_case_ground_truth_provenances(
    cases: Sequence[CircuitCase],
) -> list[CaseGroundTruthProvenance]:
    """Build provenance analyses for ordered staged cases."""
    ordered_cases = sorted(cases, key=lambda case: case_sort_key(case.case_id))
    return [analyze_case_ground_truth_provenance(case) for case in ordered_cases]


__all__ = [
    "CaseGroundTruthProvenance",
    "CircuitComponentSummary",
    "CircuitGraphSnapshot",
    "RESID_POST_TOKEN",
    "analyze_case_ground_truth_provenance",
    "build_case_ground_truth_provenances",
    "build_case_ground_truth_provenances_from_feature_bank",
    "build_circuit_snapshot",
]
