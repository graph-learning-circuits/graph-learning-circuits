from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import torch
import pytest

from mi.graphs import line_graph as line_graph_module
from mi.graphs import structural_heterograph
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.line_graph import DirectedLineGraph
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.graphs.structural_heterograph import (
    EDGE_NODE_TYPE_ID,
    RELATION_NEXT_EDGE,
    RELATION_SOURCE_INCIDENCE,
    RELATION_TARGET_INCIDENCE,
    build_structural_heterograph,
)


def _demo_raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0], dtype=torch.float32),
        node_names=("input", "m0.out", "resid_post"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="input",
                dst_name="m0.out",
                src_module_name="hook_embed",
                dst_module_name="blocks.0.hook_mlp_out",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
                read_matrix=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=1,
                dst_idx=2,
                src_name="m0.out",
                dst_name="resid_post",
                src_module_name="blocks.0.hook_mlp_out",
                dst_module_name="blocks.1.hook_resid_post",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.tensor([[0.5, 0.0], [0.0, 0.5]], dtype=torch.float32),
                read_matrix=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
            ),
        ),
        num_nodes=3,
        num_edges=2,
    )


def _relation_pairs(edge_index: torch.Tensor, relation_types: torch.Tensor, relation_type: int) -> set[tuple[int, int]]:
    return {
        (int(src), int(dst))
        for src, dst, current_relation in zip(
            edge_index[0].tolist(),
            edge_index[1].tolist(),
            relation_types.tolist(),
            strict=True,
        )
        if int(current_relation) == relation_type
    }


def test_build_structural_heterograph_reuses_original_nodes_and_edge_nodes() -> None:
    heterograph = build_structural_heterograph(_demo_raw_graph())

    assert heterograph.num_original_nodes == 3
    assert heterograph.num_edge_nodes == 2
    assert heterograph.num_nodes == 5
    assert tuple(heterograph.original_node_indices.tolist()) == (0, 1, 2)
    assert tuple(heterograph.edge_node_indices.tolist()) == (3, 4)
    assert heterograph.node_type_ids.shape == (heterograph.num_nodes,)
    assert tuple(heterograph.node_type_ids[heterograph.edge_node_indices].tolist()) == (
        EDGE_NODE_TYPE_ID,
        EDGE_NODE_TYPE_ID,
    )
    assert heterograph.edge_index.shape == (2, 5)
    assert _relation_pairs(
        heterograph.edge_index,
        heterograph.relation_type,
        RELATION_SOURCE_INCIDENCE,
    ) == {(0, 3), (1, 4)}
    assert _relation_pairs(
        heterograph.edge_index,
        heterograph.relation_type,
        RELATION_TARGET_INCIDENCE,
    ) == {(3, 1), (4, 2)}
    assert _relation_pairs(
        heterograph.edge_index,
        heterograph.relation_type,
        RELATION_NEXT_EDGE,
    ) == {(3, 4)}
    assert len(heterograph.relation_edge_indices) == 3
    for relation_id, relation_edges in enumerate(heterograph.relation_edge_indices):
        assert torch.equal(
            relation_edges,
            heterograph.edge_index[:, heterograph.relation_type == relation_id],
        )
    assert heterograph.message_passing_edge_index.shape == (2, 9)
    assert _relation_pairs(
        heterograph.message_passing_edge_index,
        heterograph.message_passing_relation_type,
        RELATION_SOURCE_INCIDENCE,
    ) == {
        (0, 3),
        (3, 0),
        (1, 4),
        (4, 1),
    }
    assert _relation_pairs(
        heterograph.message_passing_edge_index,
        heterograph.message_passing_relation_type,
        RELATION_TARGET_INCIDENCE,
    ) == {
        (1, 3),
        (3, 1),
        (2, 4),
        (4, 2),
    }
    assert _relation_pairs(
        heterograph.message_passing_edge_index,
        heterograph.message_passing_relation_type,
        RELATION_NEXT_EDGE,
    ) == {(3, 4)}
    assert heterograph.graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED


def test_build_structural_heterograph_no_edges_preserves_nodes_only() -> None:
    heterograph = build_structural_heterograph(
        _demo_raw_graph(),
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )

    assert heterograph.num_original_nodes == 3
    assert heterograph.num_edge_nodes == 2
    assert tuple(heterograph.original_node_indices.tolist()) == (0, 1, 2)
    assert tuple(heterograph.edge_node_indices.tolist()) == (3, 4)
    assert heterograph.edge_index.shape == (2, 0)
    assert heterograph.relation_type.shape == (0,)
    assert heterograph.message_passing_edge_index.shape == (2, 0)
    assert heterograph.message_passing_relation_type.shape == (0,)
    assert len(heterograph.relation_edge_indices) == 3
    assert all(
        tuple(relation_edges.shape) == (2, 0)
        for relation_edges in heterograph.relation_edge_indices
    )
    assert heterograph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES


def test_build_structural_heterograph_applies_explicit_connectivity_to_supplied_line_graph() -> None:
    raw_graph = _demo_raw_graph()
    observed_line_graph = DirectedLineGraph(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        pivot_node_index=torch.tensor([1], dtype=torch.long),
        num_nodes=2,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )

    heterograph = build_structural_heterograph(
        raw_graph,
        line_graph=observed_line_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )

    assert heterograph.edge_index.shape == (2, 0)
    assert heterograph.message_passing_edge_index.shape == (2, 0)
    assert heterograph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES


def test_build_structural_heterograph_complete_dag_uses_forward_node_order() -> None:
    heterograph = build_structural_heterograph(
        _demo_raw_graph(),
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
    )

    assert heterograph.num_nodes == 5
    assert heterograph.edge_index.shape == (2, 10)
    assert set(zip(heterograph.edge_index[0].tolist(), heterograph.edge_index[1].tolist(), strict=True)) == {
        (0, 3),
        (0, 1),
        (0, 4),
        (0, 2),
        (3, 1),
        (3, 4),
        (3, 2),
        (1, 4),
        (1, 2),
        (4, 2),
    }
    assert torch.equal(heterograph.relation_type, torch.full((10,), RELATION_NEXT_EDGE))
    assert torch.equal(heterograph.message_passing_edge_index, heterograph.edge_index)
    assert torch.equal(heterograph.message_passing_relation_type, heterograph.relation_type)
    assert tuple(heterograph.relation_edge_indices[0].shape) == (2, 0)
    assert tuple(heterograph.relation_edge_indices[1].shape) == (2, 0)
    assert torch.equal(heterograph.relation_edge_indices[2], heterograph.edge_index)
    assert heterograph.graph_connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG


def test_build_structural_heterograph_complete_dag_can_remain_implicit() -> None:
    raw_graph = _demo_raw_graph()
    explicit = build_structural_heterograph(
        raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
    )
    with (
        patch.object(
            structural_heterograph,
            "complete_dag_edge_index_from_order",
            side_effect=AssertionError("complete pairs must not be materialized"),
        ),
        patch.object(
            line_graph_module,
            "_build_observed_directed_line_graph",
            side_effect=AssertionError("observed pairs must not be materialized"),
        ),
    ):
        implicit = build_structural_heterograph(
            raw_graph,
            graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
            materialize_complete_dag=False,
        )
    assert int(implicit.edge_index.shape[1]) == 0
    assert int(implicit.message_passing_edge_index.shape[1]) == 0
    assert not implicit.complete_dag_materialized
    assert implicit.topological_order is not None
    assert torch.equal(implicit.topological_order, explicit.topological_order)
    assert torch.equal(
        implicit.topological_order,
        torch.tensor([0, 3, 1, 4, 2], dtype=torch.long),
    )


@pytest.mark.parametrize(
    "graph_connectivity",
    [GRAPH_CONNECTIVITY_NO_EDGES, GRAPH_CONNECTIVITY_COMPLETE_DAG],
)
def test_structural_nonobserved_conversion_avoids_observed_pair_rebuild(
    graph_connectivity: str,
) -> None:
    raw_graph = _demo_raw_graph()
    observed_line_graph = line_graph_module.build_directed_line_graph(raw_graph)
    with patch.object(
        line_graph_module,
        "_build_observed_directed_line_graph",
        side_effect=AssertionError("observed pairs must not be materialized"),
    ):
        heterograph = build_structural_heterograph(
            raw_graph,
            line_graph=observed_line_graph,
            graph_connectivity=graph_connectivity,
            materialize_complete_dag=False,
        )
    assert int(heterograph.edge_index.shape[1]) == 0
    if graph_connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
        assert heterograph.topological_order is not None


def test_structural_relation_partitions_move_and_validate_as_one_topology() -> None:
    heterograph = build_structural_heterograph(_demo_raw_graph())

    assert heterograph.to("cpu") is heterograph
    invalid_source_partition = heterograph.relation_edge_indices[0].flip([0])
    with pytest.raises(ValueError, match="partition 0 does not match"):
        replace(
            heterograph,
            relation_edge_indices=(
                invalid_source_partition,
                *heterograph.relation_edge_indices[1:],
            ),
        )


def test_build_structural_heterograph_rejects_stale_transformed_edge_ids() -> None:
    with pytest.raises(ValueError, match="outside \\[0, num_edges\\)"):
        build_structural_heterograph(
            _demo_raw_graph(),
            line_graph=DirectedLineGraph(
                edge_index=torch.tensor([[0], [2]], dtype=torch.long),
                pivot_node_index=torch.tensor([1], dtype=torch.long),
                num_nodes=2,
            ),
        )


def test_build_structural_heterograph_rejects_semantically_stale_but_in_range_adjacency() -> None:
    with pytest.raises(ValueError, match="canonical composition"):
        build_structural_heterograph(
            _demo_raw_graph(),
            line_graph=DirectedLineGraph(
                edge_index=torch.tensor([[0], [0]], dtype=torch.long),
                pivot_node_index=torch.tensor([1], dtype=torch.long),
                num_nodes=2,
            ),
        )
