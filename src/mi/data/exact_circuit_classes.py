"""Group cases into classes whose ground-truth circuits have the same labeled nodes and directed edges.

The module also finds pairs of classes whose circuits are isomorphic as unlabeled graphs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx
from networkx.algorithms import isomorphism
from networkx.algorithms.graph_hashing import weisfeiler_lehman_graph_hash

from mi.data.interpbench import case_sort_key

SOURCE_LABELS = {
    "original": "InterpBench",
    "new": "ATB",
}


@dataclass(frozen=True)
class CircuitCase:
    """A case with its ground-truth circuit and program name."""

    case_id: str
    source: str
    program_name: str
    edges: tuple[tuple[str, str], ...]
    nodes: tuple[str, ...]

    @property
    def signature(self) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        """Sorted nodes and edges of the circuit."""
        return (tuple(sorted(self.nodes)), tuple(sorted(self.edges)))

    @property
    def label(self) -> str:
        """Case label of the form ``<source>:<case_id>``."""
        return f"{SOURCE_LABELS[self.source]}:{self.case_id}"


@dataclass(frozen=True)
class ExactCircuitClass:
    """A class of cases whose circuits have the same labeled nodes and edges."""

    representative_case_id: str
    members: tuple[CircuitCase, ...]
    graph: nx.DiGraph

    @property
    def n_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def n_edges(self) -> int:
        return self.graph.number_of_edges()


@dataclass(frozen=True)
class UnlabeledIsomorphismMatch:
    """A pair of classes whose circuits are isomorphic as unlabeled graphs."""

    left_representative: str
    right_representative: str
    mapping_left_to_right: dict[str, str]
    role_preserving_isomorphic: bool


def node_role(node_name: str) -> str:
    """Return the role of a node, such as ``"mlp"`` or ``"q"``, from its name."""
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


def build_case_graph(case: CircuitCase) -> nx.DiGraph:
    """Build the circuit graph of a case with a ``role`` attribute on each node."""
    graph = nx.DiGraph()
    for node in case.nodes:
        graph.add_node(node, role=node_role(node))
    graph.add_edges_from(case.edges)
    for node_name in graph.nodes:
        graph.nodes[node_name].setdefault("role", node_role(str(node_name)))
    return graph


def build_exact_circuit_classes(
    cases: Sequence[CircuitCase],
) -> list[ExactCircuitClass]:
    """Group cases whose circuits have the same labeled nodes and edges."""
    grouped: dict[
        tuple[tuple[str, ...], tuple[tuple[str, str], ...]],
        list[CircuitCase],
    ] = defaultdict(list)
    for case in cases:
        grouped[case.signature].append(case)

    exact_classes: list[ExactCircuitClass] = []
    for members in grouped.values():
        ordered_members = tuple(
            sorted(members, key=lambda case: case_sort_key(case.case_id))
        )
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
            case_sort_key(group.representative_case_id),
        )
    )
    return exact_classes


def _sorted_degree_signature(
    graph: nx.DiGraph,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the sorted in-degrees and out-degrees of a graph."""
    return (
        tuple(sorted(int(degree) for _node, degree in graph.in_degree())),
        tuple(sorted(int(degree) for _node, degree in graph.out_degree())),
    )


def _unlabeled_isomorphism_filter_key(
    exact_class: ExactCircuitClass,
) -> tuple[object, ...]:
    """Return graph invariants that must agree before VF2 matching is tried."""
    graph = exact_class.graph
    return (
        int(exact_class.n_nodes),
        int(exact_class.n_edges),
        _sorted_degree_signature(graph),
        weisfeiler_lehman_graph_hash(graph),
    )


def _role_aware_isomorphism_hash(exact_class: ExactCircuitClass) -> str:
    """Return the Weisfeiler-Lehman hash of the circuit with node roles as labels."""
    return weisfeiler_lehman_graph_hash(exact_class.graph, node_attr="role")


def exact_class_group_ids(
    exact_classes: Sequence[ExactCircuitClass],
) -> dict[str, str]:
    """Map each case ID to the representative case ID of its class."""
    mapping: dict[str, str] = {}
    for exact_class in exact_classes:
        for member in exact_class.members:
            mapping[member.case_id] = exact_class.representative_case_id
    return mapping


def find_unlabeled_isomorphic_matches(
    exact_classes: Sequence[ExactCircuitClass],
) -> list[UnlabeledIsomorphismMatch]:
    """Find pairs of classes whose circuits are isomorphic as unlabeled graphs.

    Each match also records whether an isomorphism exists that preserves node roles.
    """
    buckets: dict[tuple[object, ...], list[tuple[ExactCircuitClass, str]]] = (
        defaultdict(list)
    )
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
                        node_match=lambda left_attrs, right_attrs: (
                            left_attrs["role"] == right_attrs["role"]
                        ),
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
