"""Check that the ``no_edges`` line graph does not depend on edge endpoints or matrix values."""

from __future__ import annotations

import dataclasses

import torch

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.line_graph import build_directed_line_graph
from mi.graphs.raw_graph_artifact import coerce_raw_graph_artifact

# These names match no attention or MLP node name, so no module name checks apply.
NODE_NAMES: tuple[str, ...] = ("n0", "n1", "n2", "n3", "n4", "n5", "n6")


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

# The rewired graph has as many edges as BASE_EDGES, with different endpoints.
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


def _operator_matrices(
    num_edges: int, *, value_offset: float
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Create writer and reader matrices of fixed shape with different values per edge."""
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
    """Build a raw graph with a separate writer and reader module for each edge."""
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
    write_matrices, read_matrices = _operator_matrices(
        len(BASE_EDGES), value_offset=0.0
    )
    return _build_raw_graph(
        BASE_EDGES,
        node_names=NODE_NAMES,
        write_matrices=write_matrices,
        read_matrices=read_matrices,
    )


def _rewired_raw_graph():
    # The rewired graph uses the matrices of the base graph, with different endpoints.
    write_matrices, read_matrices = _operator_matrices(
        len(REWIRED_EDGES), value_offset=0.0
    )
    return _build_raw_graph(
        REWIRED_EDGES,
        node_names=NODE_NAMES,
        write_matrices=write_matrices,
        read_matrices=read_matrices,
    )


def _assert_field_values_equal(left_value, right_value, *, field_path: str) -> None:
    """Compare tensor shapes, dtypes, and values, including tensors nested in tuples."""
    if isinstance(left_value, torch.Tensor) or isinstance(right_value, torch.Tensor):
        assert isinstance(left_value, torch.Tensor) and isinstance(
            right_value, torch.Tensor
        ), f"field {field_path!r} is a tensor on only one side"
        assert left_value.shape == right_value.shape, (
            f"field {field_path!r} shape {tuple(left_value.shape)} "
            f"!= {tuple(right_value.shape)}"
        )
        assert left_value.dtype == right_value.dtype, (
            f"field {field_path!r} dtype {left_value.dtype} != {right_value.dtype}"
        )
        assert torch.equal(left_value, right_value), (
            f"field {field_path!r} tensor values differ"
        )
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
        f"field {field_path!r} scalar values differ: {left_value!r} != {right_value!r}"
    )


def _assert_build_fields_equal(left, right) -> None:
    """Compare dataclass fields, including complete tensor values."""
    assert type(left) is type(right), (type(left), type(right))
    fields = dataclasses.fields(left)
    for field in fields:
        _assert_field_values_equal(
            getattr(left, field.name),
            getattr(right, field.name),
            field_path=field.name,
        )


def test_base_and_rewired_differ_only_in_endpoints() -> None:
    base = _base_raw_graph()
    rewired = _rewired_raw_graph()

    assert not torch.equal(base.edge_index, rewired.edge_index)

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


def test_no_edge_line_digraph_invariant_under_endpoint_rewiring() -> None:
    base = _base_raw_graph()
    rewired = _rewired_raw_graph()

    base_line_graph = build_directed_line_graph(
        base, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )
    rewired_line_graph = build_directed_line_graph(
        rewired, graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES
    )

    assert base_line_graph.num_nodes == base.num_edges
    assert base_line_graph.edge_index.shape == (2, 0)
    assert base_line_graph.pivot_node_index.shape == (0,)
    assert base_line_graph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES

    _assert_build_fields_equal(base_line_graph, rewired_line_graph)


def test_observed_connectivity_builds_change_under_endpoint_rewiring() -> None:
    base = _base_raw_graph()
    rewired = _rewired_raw_graph()

    base_line_graph = build_directed_line_graph(
        base, graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED
    )
    rewired_line_graph = build_directed_line_graph(
        rewired, graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED
    )
    # The observed line graphs have edges, and their edges differ.
    assert base_line_graph.edge_index.numel() > 0
    assert not torch.equal(base_line_graph.edge_index, rewired_line_graph.edge_index)


def test_no_edge_line_graph_preserves_raw_edge_count() -> None:
    base = _base_raw_graph()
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


def test_no_edge_line_graph_ignores_edge_operator_features() -> None:
    base = _base_raw_graph()

    # The perturbed graph has the edges of the base graph, with different matrix values.
    perturbed_writes, perturbed_reads = _operator_matrices(
        len(BASE_EDGES), value_offset=100.0
    )
    perturbed = _build_raw_graph(
        BASE_EDGES,
        node_names=NODE_NAMES,
        write_matrices=perturbed_writes,
        read_matrices=perturbed_reads,
    )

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
