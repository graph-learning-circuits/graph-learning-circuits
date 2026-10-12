"""Fixture and subprocess check for the auto-circuit graph ordering tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch
from auto_circuit.types import DestNode, Edge, SrcNode

import mi.graphs.from_auto_circuit as graph_module
from mi.graphs.from_auto_circuit import CircuitGraphData
from mi.graphs.raw_graph_artifact import raw_graph_artifact_hash


@dataclass(frozen=True)
class CanonicalOrderingFixture:
    sources: tuple[SrcNode, ...]
    destinations: tuple[DestNode, ...]
    edges: tuple[Edge, ...]
    ground_truth: frozenset[Edge]
    write_matrices: dict[tuple[str, int | None], torch.Tensor]
    read_matrices: dict[tuple[str, int | None], torch.Tensor]


class _PermutedSet(set):
    """Set that iterates in the order its values were passed."""

    def __init__(self, values):
        ordered_values = tuple(values)
        super().__init__(ordered_values)
        if len(self) != len(ordered_values):
            raise ValueError("_PermutedSet values must be unique.")
        self._ordered_values = ordered_values

    def __iter__(self):
        return iter(self._ordered_values)


def canonical_ordering_fixture() -> CanonicalOrderingFixture:
    sources = (
        SrcNode(
            name="shared source",
            module_name="writers.alpha",
            layer=0,
            weight="weights.alpha",
            src_idx=0,
        ),
        SrcNode(
            name="shared source",
            module_name="writers.beta",
            layer=1,
            head_idx=0,
            head_dim=1,
            weight="weights.beta",
            weight_head_dim=0,
            src_idx=1,
        ),
        SrcNode(
            name="third source",
            module_name="writers.gamma",
            layer=2,
            head_dim=0,
            src_idx=2,
        ),
    )
    destinations = (
        DestNode(
            name="shared destination",
            module_name="readers.alpha",
            layer=1,
            min_src_idx=0,
        ),
        DestNode(
            name="shared destination",
            module_name="readers.beta",
            layer=2,
            head_idx=0,
            head_dim=1,
            min_src_idx=0,
        ),
    )
    edges = (
        Edge(sources[0], destinations[0], seq_idx=None),
        Edge(sources[0], destinations[0], seq_idx=0),
        Edge(sources[0], destinations[0], seq_idx=1),
        Edge(sources[1], destinations[0], seq_idx=None),
        Edge(sources[2], destinations[1], seq_idx=None),
    )
    return CanonicalOrderingFixture(
        sources=sources,
        destinations=destinations,
        edges=edges,
        ground_truth=frozenset({edges[1], edges[3], edges[4]}),
        write_matrices={
            ("writers.alpha", None): torch.tensor([[1.0, 2.0], [3.0, 5.0]]),
            ("writers.beta", 0): torch.tensor([[2.0, 0.0], [1.0, 4.0]]),
            ("writers.gamma", None): torch.tensor([[0.5, -1.0], [2.0, 3.0]]),
        },
        read_matrices={
            ("readers.alpha", None): torch.tensor([[1.0, -2.0], [0.5, 3.0]]),
            ("readers.beta", 0): torch.tensor([[4.0, 1.0], [-1.0, 2.0]]),
        },
    )


def _ordered_or_native_set(values, order: Sequence[int] | None):
    if order is None:
        return set(values)
    return _PermutedSet(values[index] for index in order)


def build_ordering_fixture_graph(
    fixture: CanonicalOrderingFixture,
    *,
    source_order: Sequence[int] | None = None,
    destination_order: Sequence[int] | None = None,
    edge_order: Sequence[int] | None = None,
) -> CircuitGraphData:
    """Build the fixture graph, iterating each set in Python order or in the given order."""
    model = SimpleNamespace(
        srcs=_ordered_or_native_set(fixture.sources, source_order),
        dests=_ordered_or_native_set(fixture.destinations, destination_order),
        edges=_ordered_or_native_set(fixture.edges, edge_order),
    )
    with (
        patch.object(
            graph_module,
            "resolve_auto_write_matrix",
            lambda _model, node: fixture.write_matrices[
                (node.module_name, node.head_idx)
            ],
        ),
        patch.object(
            graph_module,
            "resolve_auto_read_matrix",
            lambda _model, node: fixture.read_matrices[
                (node.module_name, node.head_idx)
            ],
        ),
    ):
        return graph_module.CircuitGraphBuilder().build(
            model,
            ground_truth_edges=set(fixture.ground_truth),
        )


def fixture_raw_graph_payload(
    graph_data: CircuitGraphData,
    fixture: CanonicalOrderingFixture,
) -> dict[str, object]:
    edge_records: list[dict[str, object]] = []
    for edge_idx, edge in graph_data.idx_to_edge.items():
        src_idx = int(graph_data.data.edge_index[0, edge_idx].item())
        dst_idx = int(graph_data.data.edge_index[1, edge_idx].item())
        edge_records.append(
            {
                "edge_idx": edge_idx,
                "src_idx": src_idx,
                "dst_idx": dst_idx,
                "src_name": graph_data.node_names[src_idx],
                "dst_name": graph_data.node_names[dst_idx],
                "src_module_name": edge.src.module_name,
                "dst_module_name": edge.dest.module_name,
                "src_head_idx": edge.src.head_idx,
                "dst_head_idx": edge.dest.head_idx,
                "seq_idx": edge.seq_idx,
                "write_matrix": fixture.write_matrices[
                    (edge.src.module_name, edge.src.head_idx)
                ],
                "read_matrix": fixture.read_matrices[
                    (edge.dest.module_name, edge.dest.head_idx)
                ],
            }
        )
    return {
        "edge_index": graph_data.data.edge_index,
        "ground_truth_mask": graph_data.data.y,
        "node_names": list(graph_data.node_names),
        "edge_records": edge_records,
        "num_nodes": graph_data.num_nodes,
        "num_edges": graph_data.num_edges,
    }


def _node_identity(node: SrcNode | DestNode) -> list[object]:
    fields: list[object] = [
        type(node).__name__,
        node.name,
        node.module_name,
        node.layer,
        node.head_idx,
        node.head_dim,
        node.weight,
        node.weight_head_dim,
    ]
    fields.append(node.src_idx if isinstance(node, SrcNode) else node.min_src_idx)
    return fields


def _edge_identity(edge: Edge) -> list[object]:
    return [_node_identity(edge.src), _node_identity(edge.dest), edge.seq_idx]


def canonical_ordering_probe_output() -> dict[str, object]:
    """Build the fixture graph with Python sets and return every output that depends on order."""
    fixture = canonical_ordering_fixture()
    graph_data = build_ordering_fixture_graph(fixture)
    raw_payload = fixture_raw_graph_payload(graph_data, fixture)
    return {
        "sources": [_node_identity(node) for node in graph_data.src_nodes],
        "destinations": [_node_identity(node) for node in graph_data.dest_nodes],
        "nodes": [_node_identity(node) for node in graph_data.nodes],
        "node_to_idx": [
            [list(key), index] for key, index in graph_data.node_to_idx.items()
        ],
        "edge_to_idx": [
            [_edge_identity(edge), index]
            for edge, index in graph_data.edge_to_idx.items()
        ],
        "idx_to_edge": [
            [index, _edge_identity(edge)]
            for index, edge in graph_data.idx_to_edge.items()
        ],
        "node_names": graph_data.node_names,
        "edge_index": graph_data.data.edge_index.tolist(),
        "edge_attr": graph_data.data.edge_attr.tolist(),
        "labels": graph_data.data.y.tolist(),
        "seq_idx": [
            graph_data.idx_to_edge[index].seq_idx
            for index in range(graph_data.num_edges)
        ],
        "raw_graph_hash": raw_graph_artifact_hash(raw_payload),
    }


if __name__ == "__main__":
    print(json.dumps(canonical_ordering_probe_output(), sort_keys=True))
