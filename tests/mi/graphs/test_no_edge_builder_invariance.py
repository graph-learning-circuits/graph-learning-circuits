"""The ``no_edges`` control removes message-passing adjacency from the built graph.

These tests pin that at the builder level.
Rewiring the raw graph's edge endpoints, while holding the node set, the edge set, and
every feature tensor fixed, leaves both no-edge builds equal on every field: the directed
line digraph from ``mi.graphs.line_graph.build_directed_line_graph`` and the structural
heterograph from ``structural_heterograph.build_structural_heterograph``.

The claim is about the graph representation, not about what a model sees.
A no-edge model still receives endpoint structure through the feature paths, which encode
it separately: feature-attention packing index-selects each edge's source and destination
node features from the raw edge records, and the grouped payloads in
``mi.graphs.edge_payload`` derive from the observed operator structure.
Neither builder reads the per-edge operator features under any connectivity control,
which is why exact tensor equality is available to test here at all.
"""

from __future__ import annotations

import dataclasses

import torch

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.structural_heterograph import (
    EDGE_NODE_TYPE_ID,
    StructuralHeterograph,
    build_structural_heterograph,
)
from mi.graphs.line_graph import DirectedLineGraph, build_directed_line_graph
from mi.graphs.raw_graph_artifact import coerce_raw_graph_artifact


# Seven generic nodes whose names resolve to the structural "unknown" node type
# and never parse as attention/MLP writers or readers, so the raw-graph semantic
# validation imposes no module-name constraints on this fixture.
NODE_NAMES: tuple[str, ...] = ("n0", "n1", "n2", "n3", "n4", "n5", "n6")

# The same node set, but node 0 is retyped to the input boundary. Used only to
# show that node identity survives the no-edge control (guards vacuity).
RETYPED_NODE_NAMES: tuple[str, ...] = ("input", "n1", "n2", "n3", "n4", "n5", "n6")

# Base DAG: every edge points from a lower to a higher node index, so the graph is
# acyclic with no self-loops by construction. Ten directed edges over seven nodes.
BASE_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (1, 4),
    (3, 5),
    (2, 4),
    (4, 5),
    (3, 6),
    (5, 6),
)

# Rewired variant: identical node count, identical edge count and edge order, and
# (built below) identical per-edge feature tensors, but different endpoints. Still
# a valid DAG (lower->higher index, no self-loops) and differs from BASE_EDGES.
REWIRED_EDGES: tuple[tuple[int, int], ...] = (
    (0, 2),
    (0, 1),
    (1, 4),
    (2, 5),
    (1, 3),
    (3, 4),
    (2, 3),
    (4, 6),
    (3, 6),
    (5, 6),
)

# Derive the compared fields from the dataclasses themselves. A future field is
# therefore included in the exact invariance comparison automatically instead
# of making this test fail solely because a hand-maintained name list is stale.
BUILDER_OUTPUT_FIELDS = {
    DirectedLineGraph: dataclasses.fields(DirectedLineGraph),
    StructuralHeterograph: dataclasses.fields(StructuralHeterograph),
}


def _operator_matrices(
    num_edges: int, *, value_offset: float
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Distinct ``value_offset`` values give distinct feature tensors of fixed shape,
    so one graph can be a pure feature perturbation of another.
    """
    write_matrices: list[torch.Tensor] = []
    read_matrices: list[torch.Tensor] = []
    for edge_idx in range(num_edges):
        base = value_offset + float(edge_idx)
        write_matrices.append(
            torch.tensor(
                [[base + 0.0, base + 0.1], [base + 0.2, base + 0.3]],
                dtype=torch.float32,
            )
        )
        read_matrices.append(
            torch.tensor(
                [[base + 0.4, base + 0.5], [base + 0.6, base + 0.7]],
                dtype=torch.float32,
            )
        )
    return write_matrices, read_matrices


def _ground_truth_mask(num_edges: int) -> torch.Tensor:
    return torch.tensor(
        [1.0 if edge_idx % 2 == 0 else 0.0 for edge_idx in range(num_edges)],
        dtype=torch.float32,
    )


def _build_raw_graph(
    edges: tuple[tuple[int, int], ...],
    *,
    node_names: tuple[str, ...],
    write_matrices: list[torch.Tensor],
    read_matrices: list[torch.Tensor],
):
    """Builds through the same ``coerce_raw_graph_artifact`` path production uses.

    Each edge gets a unique writer/reader module name, because the shared-operator dedup
    in that path would otherwise merge edges and change the edge count under test.
    ``src_name`` and ``dst_name`` are indexed out of ``node_names`` so the endpoint names
    agree with the node list, which is what the artifact validation checks.
    """
    num_edges = len(edges)
    if len(write_matrices) < num_edges or len(read_matrices) < num_edges:
        raise ValueError("Not enough operator matrices for the requested edge list.")
    edge_index = torch.tensor(
        [[src for src, _ in edges], [dst for _, dst in edges]],
        dtype=torch.long,
    )
    edge_records = [
        {
            "edge_idx": edge_idx,
            "src_idx": src,
            "dst_idx": dst,
            "src_name": node_names[src],
            "dst_name": node_names[dst],
            "src_module_name": f"writer.{edge_idx}",
            "dst_module_name": f"reader.{edge_idx}",
            "src_head_idx": None,
            "dst_head_idx": None,
            "write_matrix": write_matrices[edge_idx],
            "read_matrix": read_matrices[edge_idx],
        }
        for edge_idx, (src, dst) in enumerate(edges)
    ]
    return coerce_raw_graph_artifact(
        {
            "edge_index": edge_index,
            "ground_truth_mask": _ground_truth_mask(num_edges),
            "node_names": list(node_names),
            "num_nodes": len(node_names),
            "num_edges": num_edges,
            "edge_records": edge_records,
        }
    )


def _base_raw_graph():
    write_matrices, read_matrices = _operator_matrices(len(BASE_EDGES), value_offset=0.0)
    return _build_raw_graph(
        BASE_EDGES,
        node_names=NODE_NAMES,
        write_matrices=write_matrices,
        read_matrices=read_matrices,
    )


def _rewired_raw_graph():
    # Same feature tensors as the base graph (value_offset=0.0), only endpoints differ.
    write_matrices, read_matrices = _operator_matrices(len(REWIRED_EDGES), value_offset=0.0)
    return _build_raw_graph(
        REWIRED_EDGES,
        node_names=NODE_NAMES,
        write_matrices=write_matrices,
        read_matrices=read_matrices,
    )


def _assert_field_values_equal(left_value, right_value, *, field_path: str) -> None:
    """Compares shape, dtype, and values, and recurses into tuples of tensors."""
    if isinstance(left_value, torch.Tensor) or isinstance(right_value, torch.Tensor):
        assert isinstance(left_value, torch.Tensor) and isinstance(
            right_value, torch.Tensor
        ), f"field {field_path!r} is a tensor on only one side"
        assert left_value.shape == right_value.shape, (
            f"field {field_path!r} shape {tuple(left_value.shape)} "
            f"!= {tuple(right_value.shape)}"
        )
        assert left_value.dtype == right_value.dtype, (
            f"field {field_path!r} dtype {left_value.dtype} "
            f"!= {right_value.dtype}"
        )
        assert torch.equal(
            left_value, right_value
        ), f"field {field_path!r} tensor values differ"
        return
    if isinstance(left_value, tuple) or isinstance(right_value, tuple):
        assert isinstance(left_value, tuple) and isinstance(right_value, tuple), (
            f"field {field_path!r} is a tuple on only one side"
        )
        assert len(left_value) == len(right_value), (
            f"field {field_path!r} tuple lengths differ: "
            f"{len(left_value)} != {len(right_value)}"
        )
        for index, (left_item, right_item) in enumerate(
            zip(left_value, right_value, strict=True)
        ):
            _assert_field_values_equal(
                left_item,
                right_item,
                field_path=f"{field_path}[{index}]",
            )
        return
    assert left_value == right_value, (
        f"field {field_path!r} scalar values differ: "
        f"{left_value!r} != {right_value!r}"
    )


def _assert_build_fields_equal(left, right) -> None:
    """Enumerates fields via ``dataclasses.fields`` rather than comparing ``repr``.
    A ``repr`` comparison would pass on tensors that differ in dtype or in values a
    truncated representation never prints.
    """
    assert type(left) is type(right), (type(left), type(right))
    fields = BUILDER_OUTPUT_FIELDS.get(type(left))
    assert fields is not None, f"unreviewed builder output type {type(left)!r}"
    for field in fields:
        _assert_field_values_equal(
            getattr(left, field.name),
            getattr(right, field.name),
            field_path=field.name,
        )


def test_base_and_rewired_differ_only_in_endpoints() -> None:
    """Without this, every invariance test below would pass vacuously if the rewired
    graph were quietly identical to the base graph.
    """
    base = _base_raw_graph()
    rewired = _rewired_raw_graph()

    # The endpoints genuinely differ.
    assert not torch.equal(base.edge_index, rewired.edge_index)

    # Everything else is held fixed: node set, edge count, node names, the
    # per-edge feature tensors, and the ground-truth mask.
    assert base.num_nodes == rewired.num_nodes
    assert base.num_edges == rewired.num_edges
    assert base.node_names == rewired.node_names
    assert torch.equal(base.ground_truth_mask, rewired.ground_truth_mask)
    for base_record, rewired_record in zip(
        base.edge_records, rewired.edge_records, strict=True
    ):
        assert base_record.edge_idx == rewired_record.edge_idx
        assert torch.equal(base_record.write_matrix, rewired_record.write_matrix)
        assert torch.equal(base_record.read_matrix, rewired_record.read_matrix)


def test_builder_output_dataclass_fields_drive_invariance_comparison() -> None:
    """A builder output that grows a field the comparison table does not list would be
    compared on a subset of itself, and the invariance would hold by omission.
    """
    assert set(BUILDER_OUTPUT_FIELDS) == {
        DirectedLineGraph,
        StructuralHeterograph,
    }
    for output_type, fields in BUILDER_OUTPUT_FIELDS.items():
        assert fields == dataclasses.fields(output_type)
        assert fields


def test_no_edge_line_digraph_invariant_under_endpoint_rewiring() -> None:
    base = _base_raw_graph()
    rewired = _rewired_raw_graph()

    base_line_graph = build_directed_line_graph(
        base, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )
    rewired_line_graph = build_directed_line_graph(
        rewired, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )

    # The line-digraph node count equals the raw edge count, and the edge and pivot
    # stores are empty. DirectedLineGraph carries no node-feature tensor, so these six
    # fields are its entire content.
    assert base_line_graph.num_nodes == base.num_edges
    assert base_line_graph.edge_index.shape == (2, 0)
    assert base_line_graph.pivot_node_index.shape == (0,)
    assert base_line_graph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
    assert base_line_graph.topological_order is None
    assert base_line_graph.complete_dag_materialized is True

    # The rewired build agrees on every field, so no topology leaks through.
    _assert_build_fields_equal(base_line_graph, rewired_line_graph)


def test_no_edge_structural_heterograph_invariant_under_endpoint_rewiring() -> None:
    base = _base_raw_graph()
    rewired = _rewired_raw_graph()

    base_heterograph = build_structural_heterograph(
        base, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )
    rewired_heterograph = build_structural_heterograph(
        rewired, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )

    # Content-bearing expectations for the base build: node counts preserved, all
    # relation stores empty, node-type ids and index metadata intact.
    assert base_heterograph.num_original_nodes == base.num_nodes
    assert base_heterograph.num_edge_nodes == base.num_edges
    assert base_heterograph.num_nodes == base.num_nodes + base.num_edges
    assert base_heterograph.edge_index.shape == (2, 0)
    assert base_heterograph.relation_type.shape == (0,)
    assert base_heterograph.message_passing_edge_index.shape == (2, 0)
    assert base_heterograph.message_passing_relation_type.shape == (0,)
    assert len(base_heterograph.relation_edge_indices) == 3
    for relation_edge_index in base_heterograph.relation_edge_indices:
        assert relation_edge_index.shape == (2, 0)
    assert torch.equal(
        base_heterograph.original_node_indices,
        torch.arange(base.num_nodes, dtype=torch.long),
    )
    assert torch.equal(
        base_heterograph.edge_node_indices,
        torch.arange(base.num_nodes, base.num_nodes + base.num_edges, dtype=torch.long),
    )
    assert base_heterograph.node_type_ids.shape == (base_heterograph.num_nodes,)
    assert torch.equal(
        base_heterograph.node_type_ids[base_heterograph.edge_node_indices],
        torch.full((base.num_edges,), EDGE_NODE_TYPE_ID, dtype=torch.long),
    )
    assert base_heterograph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
    assert base_heterograph.topological_order is None
    assert base_heterograph.complete_dag_materialized is True

    # The rewired build agrees on every field, so no topology leaks through.
    _assert_build_fields_equal(base_heterograph, rewired_heterograph)


def test_observed_connectivity_builds_change_under_endpoint_rewiring() -> None:
    """Under observed connectivity the same rewiring does change both builds.
    The invariance above therefore belongs to the ``no_edges`` control, and is not a pair
    of builders that ignore topology in the first place.
    """
    base = _base_raw_graph()
    rewired = _rewired_raw_graph()

    base_line_graph = build_directed_line_graph(
        base, graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED
    )
    rewired_line_graph = build_directed_line_graph(
        rewired, graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED
    )
    # The observed line digraph has real composable-pair edges that differ.
    assert base_line_graph.edge_index.numel() > 0
    assert not torch.equal(base_line_graph.edge_index, rewired_line_graph.edge_index)

    base_heterograph = build_structural_heterograph(
        base, graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED
    )
    rewired_heterograph = build_structural_heterograph(
        rewired, graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED
    )
    # The observed incidence edges encode endpoints directly, so they differ.
    assert base_heterograph.edge_index.numel() > 0
    assert not torch.equal(
        base_heterograph.edge_index, rewired_heterograph.edge_index
    )


def test_no_edge_builds_are_not_vacuously_constant() -> None:
    """If the no-edge builders emitted a constant, the invariance above would be trivial.

    The control erases endpoint topology and nothing else, so two contrasts must still
    show through: a node's name, hence its structural type, changes the heterograph's
    ``node_type_ids``, and the edge-set cardinality changes the line digraph's
    ``num_nodes``.
    """
    base = _base_raw_graph()

    # Node identity survives: retyping node 0 to the input boundary changes the
    # node-type ids of the no-edge heterograph.
    retyped_writes, retyped_reads = _operator_matrices(len(BASE_EDGES), value_offset=0.0)
    retyped = _build_raw_graph(
        BASE_EDGES,
        node_names=RETYPED_NODE_NAMES,
        write_matrices=retyped_writes,
        read_matrices=retyped_reads,
    )
    base_heterograph = build_structural_heterograph(
        base, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )
    retyped_heterograph = build_structural_heterograph(
        retyped, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )
    assert not torch.equal(
        base_heterograph.node_type_ids, retyped_heterograph.node_type_ids
    )
    # Concretely, the retyped node's structural type changed while the count did not.
    assert base_heterograph.node_type_ids.shape == retyped_heterograph.node_type_ids.shape
    assert int(base_heterograph.node_type_ids[0]) != int(
        retyped_heterograph.node_type_ids[0]
    )

    # Edge-set cardinality survives: a graph with one fewer edge yields a no-edge
    # line digraph with a different node count.
    fewer_edges = BASE_EDGES[:-1]
    fewer_writes, fewer_reads = _operator_matrices(len(fewer_edges), value_offset=0.0)
    fewer = _build_raw_graph(
        fewer_edges,
        node_names=NODE_NAMES,
        write_matrices=fewer_writes,
        read_matrices=fewer_reads,
    )
    base_line_graph = build_directed_line_graph(
        base, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )
    fewer_line_graph = build_directed_line_graph(
        fewer, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )
    assert base_line_graph.num_nodes != fewer_line_graph.num_nodes


def test_structural_no_edge_builds_ignore_edge_operator_features() -> None:
    """Perturbing every ``write_matrix`` and ``read_matrix``, with the structure held
    fixed, leaves both no-edge builds equal on every field.
    """
    base = _base_raw_graph()

    # Same structure as the base graph; only the operator feature values change.
    perturbed_writes, perturbed_reads = _operator_matrices(
        len(BASE_EDGES), value_offset=100.0
    )
    perturbed = _build_raw_graph(
        BASE_EDGES,
        node_names=NODE_NAMES,
        write_matrices=perturbed_writes,
        read_matrices=perturbed_reads,
    )

    # Confirm the perturbation changed the features it was meant to change.
    assert not torch.equal(
        base.edge_records[0].write_matrix, perturbed.edge_records[0].write_matrix
    )
    assert not torch.equal(
        base.edge_records[0].read_matrix, perturbed.edge_records[0].read_matrix
    )

    _assert_build_fields_equal(
        build_directed_line_graph(base, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES),
        build_directed_line_graph(
            perturbed, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
        ),
    )
    _assert_build_fields_equal(
        build_structural_heterograph(
            base, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
        ),
        build_structural_heterograph(
            perturbed, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
        ),
    )
