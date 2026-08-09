"""Building the component-edge incidence graph, serialized as ``structural_heterograph``.

Both the circuit's components and its edges become nodes of one graph, joined
by typed relation channels recording which component writes to which edge and
which edge is read by which component.
Component identity therefore survives into message passing, which the line
digraph gives up by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    complete_dag_edge_index_from_order,
    normalize_graph_connectivity,
    topological_order_from_edge_index,
)
from mi.graphs.line_graph import (
    DirectedLineGraph,
    apply_line_graph_connectivity_control,
    build_directed_line_graph,
    validate_directed_line_graph,
)
from mi.graphs.raw_graph_artifact import RawGraphArtifact, validate_raw_graph_artifact

_NODE_TYPE_IDS = {
    "input_boundary": 0,
    "output_boundary": 1,
    "attention_writer": 2,
    "attention_q_reader": 3,
    "attention_k_reader": 4,
    "attention_v_reader": 5,
    "mlp_writer": 6,
    "mlp_reader": 7,
    "unknown": 8,
}
_NUM_NODE_TYPES = len(_NODE_TYPE_IDS)
EDGE_NODE_TYPE_ID = _NUM_NODE_TYPES
NUM_STRUCTURAL_HETEROGRAPH_NODE_TYPES = _NUM_NODE_TYPES + 1

RELATION_SOURCE_INCIDENCE = 0
RELATION_TARGET_INCIDENCE = 1
RELATION_NEXT_EDGE = 2
_STRUCTURAL_RELATION_IDS = (
    RELATION_SOURCE_INCIDENCE,
    RELATION_TARGET_INCIDENCE,
    RELATION_NEXT_EDGE,
)


@dataclass(frozen=True)
class StructuralHeterograph:
    """Component-edge incidence graph where original nodes and original edges both become nodes."""

    edge_index: Tensor
    relation_type: Tensor
    message_passing_edge_index: Tensor
    message_passing_relation_type: Tensor
    node_type_ids: Tensor
    num_nodes: int
    num_original_nodes: int
    num_edge_nodes: int
    original_node_indices: Tensor
    edge_node_indices: Tensor
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED
    relation_edge_indices: tuple[Tensor, ...] = ()
    topological_order: Tensor | None = None
    complete_dag_materialized: bool = True

    def __post_init__(self) -> None:
        connectivity = normalize_graph_connectivity(self.graph_connectivity)
        if connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
            if self.topological_order is None:
                raise ValueError(
                    "Complete-DAG structural heterographs require a topological_order."
                )
            if self.topological_order.ndim != 1 or int(
                self.topological_order.numel()
            ) != int(self.num_nodes):
                raise ValueError(
                    "Structural topological_order must contain every graph object once."
                )
            expected = torch.arange(
                int(self.num_nodes),
                dtype=torch.long,
                device=self.topological_order.device,
            )
            if self.topological_order.dtype != torch.long or not torch.equal(
                torch.sort(self.topological_order).values,
                expected,
            ):
                raise ValueError(
                    "Structural topological_order must be a torch.long permutation."
                )
            if not self.complete_dag_materialized and (
                int(self.edge_index.shape[1]) != 0
                or int(self.message_passing_edge_index.shape[1]) != 0
            ):
                raise ValueError(
                    "Implicit complete-DAG structural heterographs must not materialize pairs."
                )
        relation_edge_indices = self.relation_edge_indices
        if not relation_edge_indices:
            relation_edge_indices = _partition_relation_edge_indices(
                self.edge_index,
                self.relation_type,
            )
            object.__setattr__(self, "relation_edge_indices", relation_edge_indices)
        else:
            _validate_relation_edge_indices(
                self.edge_index,
                self.relation_type,
                relation_edge_indices,
            )

    def to(self, device: str | torch.device) -> "StructuralHeterograph":
        """Move graph topology and its canonical relation partitions together."""
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        topology_tensors = (
            self.edge_index,
            self.relation_type,
            self.message_passing_edge_index,
            self.message_passing_relation_type,
            self.node_type_ids,
            self.original_node_indices,
            self.edge_node_indices,
            *(() if self.topological_order is None else (self.topological_order,)),
            *self.relation_edge_indices,
        )
        if all(tensor.device == target for tensor in topology_tensors):
            return self
        return replace(
            self,
            edge_index=self.edge_index.to(device=target),
            relation_type=self.relation_type.to(device=target),
            message_passing_edge_index=self.message_passing_edge_index.to(device=target),
            message_passing_relation_type=self.message_passing_relation_type.to(
                device=target
            ),
            node_type_ids=self.node_type_ids.to(device=target),
            original_node_indices=self.original_node_indices.to(device=target),
            edge_node_indices=self.edge_node_indices.to(device=target),
            topological_order=(
                None
                if self.topological_order is None
                else self.topological_order.to(device=target)
            ),
            relation_edge_indices=tuple(
                edge_index.to(device=target)
                for edge_index in self.relation_edge_indices
            ),
        )


def _partition_relation_edge_indices(
    edge_index: Tensor,
    relation_type: Tensor,
) -> tuple[Tensor, ...]:
    """Partition canonical one-way edges by structural relation exactly once."""
    if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
        raise ValueError("Structural edge_index must have shape [2, E].")
    if relation_type.ndim != 1 or int(relation_type.shape[0]) != int(
        edge_index.shape[1]
    ):
        raise ValueError(
            "Structural relation_type must have shape [E] matching edge_index."
        )
    if edge_index.dtype != torch.long or relation_type.dtype != torch.long:
        raise ValueError("Structural edge and relation indices must use torch.long.")
    if edge_index.device != relation_type.device:
        raise ValueError("Structural edge_index and relation_type must share one device.")
    partitions = tuple(
        edge_index[:, relation_type == relation_id]
        for relation_id in _STRUCTURAL_RELATION_IDS
    )
    if sum(int(partition.shape[1]) for partition in partitions) != int(
        edge_index.shape[1]
    ):
        raise ValueError("Structural relation_type contains an unsupported relation id.")
    return partitions


def _validate_relation_edge_indices(
    edge_index: Tensor,
    relation_type: Tensor,
    relation_edge_indices: tuple[Tensor, ...],
) -> None:
    """Validate one exact device-aligned partition per structural relation."""
    expected_partitions = _partition_relation_edge_indices(edge_index, relation_type)
    if len(relation_edge_indices) != len(_STRUCTURAL_RELATION_IDS):
        raise ValueError(
            "Structural topology must contain exactly three canonical relation "
            f"partitions, got {len(relation_edge_indices)}."
        )
    for relation_id, partition, expected in zip(
        _STRUCTURAL_RELATION_IDS,
        relation_edge_indices,
        expected_partitions,
        strict=True,
    ):
        if partition.ndim != 2 or int(partition.shape[0]) != 2:
            raise ValueError(
                f"Structural relation partition {relation_id} must have shape [2, E]."
            )
        if partition.dtype != torch.long or partition.device != edge_index.device:
            raise ValueError(
                f"Structural relation partition {relation_id} must be a torch.long "
                "tensor on the topology device."
            )
        if not torch.equal(partition, expected):
            raise ValueError(
                f"Structural relation partition {relation_id} does not match "
                "edge_index and relation_type."
            )


def node_type_from_name(name: str) -> str:
    """Return the shared node-type category for one raw graph node name."""
    if name == "input":
        return "input_boundary"
    if name == "resid_post":
        return "output_boundary"
    if ".h" in name and name.endswith((".q", ".k", ".v")):
        suffix = name.rsplit(".", 1)[-1]
        return f"attention_{suffix}_reader"
    if ".h" in name:
        return "attention_writer"
    if name.endswith(".in"):
        return "mlp_reader"
    if name.endswith(".out"):
        return "mlp_writer"
    return "unknown"


def _line_graph_relation_signature(line_graph: DirectedLineGraph) -> tuple[tuple[int, int, int], ...]:
    if int(line_graph.edge_index.shape[1]) == 0:
        return ()
    triples = zip(
        line_graph.edge_index[0].tolist(),
        line_graph.edge_index[1].tolist(),
        line_graph.pivot_node_index.tolist(),
        strict=True,
    )
    return tuple(sorted((int(src_edge), int(dst_edge), int(pivot)) for src_edge, dst_edge, pivot in triples))


def build_structural_heterograph(
    raw_graph: RawGraphArtifact,
    *,
    line_graph: DirectedLineGraph | None = None,
    graph_connectivity: str | None = None,
    device: str | torch.device | None = None,
    materialize_complete_dag: bool | None = None,
) -> StructuralHeterograph:
    """Build the shared component-edge incidence graph for one raw graph artifact."""
    validate_raw_graph_artifact(raw_graph)
    target_device = None if device is None else torch.device(device)
    connectivity = normalize_graph_connectivity(
        graph_connectivity
        if graph_connectivity is not None
        else getattr(line_graph, "graph_connectivity", None)
    )
    resolved_materialize_complete_dag = (
        bool(getattr(line_graph, "complete_dag_materialized", True))
        if materialize_complete_dag is None
        else bool(materialize_complete_dag)
    )
    if line_graph is None:
        resolved_line_graph = build_directed_line_graph(
            raw_graph,
            graph_connectivity=connectivity,
            materialize_complete_dag=resolved_materialize_complete_dag,
        )
    else:
        line_graph_connectivity = normalize_graph_connectivity(
            line_graph.graph_connectivity
        )
        if line_graph_connectivity == connectivity:
            validate_directed_line_graph(line_graph, raw_graph=raw_graph)
            resolved_line_graph = line_graph
        else:
            resolved_line_graph = apply_line_graph_connectivity_control(
                line_graph,
                raw_graph,
                graph_connectivity=connectivity,
                materialize_complete_dag=resolved_materialize_complete_dag,
            )
    validate_directed_line_graph(resolved_line_graph, raw_graph=raw_graph)
    if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        canonical_line_graph = build_directed_line_graph(raw_graph)
        if _line_graph_relation_signature(resolved_line_graph) != _line_graph_relation_signature(
            canonical_line_graph
        ):
            raise ValueError(
                "Component-edge incidence graph requires a directed line graph whose next-edge adjacency matches "
                "the canonical composition for the current raw graph."
            )
    num_original_nodes = int(raw_graph.num_nodes)
    num_edge_nodes = int(raw_graph.num_edges)
    edge_node_offset = num_original_nodes

    observed_relation_sources: list[int] = []
    observed_relation_targets: list[int] = []
    observed_relation_types: list[int] = []
    observed_message_relation_sources: list[int] = []
    observed_message_relation_targets: list[int] = []
    observed_message_relation_types: list[int] = []

    for record in raw_graph.edge_records:
        edge_node_index = edge_node_offset + int(record.edge_idx)
        observed_relation_sources.append(int(record.src_idx))
        observed_relation_targets.append(edge_node_index)
        observed_relation_types.append(RELATION_SOURCE_INCIDENCE)
        observed_relation_sources.append(edge_node_index)
        observed_relation_targets.append(int(record.dst_idx))
        observed_relation_types.append(RELATION_TARGET_INCIDENCE)
        observed_message_relation_sources.extend(
            (
                int(record.src_idx),
                edge_node_index,
                edge_node_index,
                int(record.dst_idx),
            )
        )
        observed_message_relation_targets.extend(
            (
                edge_node_index,
                int(record.src_idx),
                int(record.dst_idx),
                edge_node_index,
            )
        )
        observed_message_relation_types.extend(
            (
                RELATION_SOURCE_INCIDENCE,
                RELATION_SOURCE_INCIDENCE,
                RELATION_TARGET_INCIDENCE,
                RELATION_TARGET_INCIDENCE,
            )
        )

    relation_line_edge_index = resolved_line_graph.edge_index
    if connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
        line_order = resolved_line_graph.topological_order
        if line_order is None:
            canonical_line_graph = build_directed_line_graph(raw_graph)
            line_order = torch.tensor(
                topological_order_from_edge_index(
                    canonical_line_graph.edge_index,
                    num_nodes=int(canonical_line_graph.num_nodes),
                ),
                dtype=torch.long,
                device=resolved_line_graph.edge_index.device,
            )
        if int(line_order.numel()) > 1:
            relation_line_edge_index = torch.stack(
                (line_order[:-1], line_order[1:]),
                dim=0,
            )
        else:
            relation_line_edge_index = resolved_line_graph.edge_index.new_empty((2, 0))
    if relation_line_edge_index.numel():
        for src_edge, dst_edge in zip(
            relation_line_edge_index[0].tolist(),
            relation_line_edge_index[1].tolist(),
            strict=True,
        ):
            observed_relation_sources.append(edge_node_offset + int(src_edge))
            observed_relation_targets.append(edge_node_offset + int(dst_edge))
            observed_relation_types.append(RELATION_NEXT_EDGE)
            observed_message_relation_sources.append(edge_node_offset + int(src_edge))
            observed_message_relation_targets.append(edge_node_offset + int(dst_edge))
            observed_message_relation_types.append(RELATION_NEXT_EDGE)

    topological_order: Tensor | None = None
    if connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=target_device)
        relation_type = torch.empty((0,), dtype=torch.long, device=target_device)
        message_passing_edge_index = torch.empty((2, 0), dtype=torch.long, device=target_device)
        message_passing_relation_type = torch.empty((0,), dtype=torch.long, device=target_device)
    elif connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
        observed_edge_index = torch.tensor(
            [observed_relation_sources, observed_relation_targets],
            dtype=torch.long,
            device=target_device,
        )
        order = topological_order_from_edge_index(
            observed_edge_index,
            num_nodes=num_original_nodes + num_edge_nodes,
        )
        topological_order = torch.tensor(
            order,
            dtype=torch.long,
            device=target_device,
        )
        if resolved_materialize_complete_dag:
            edge_index = complete_dag_edge_index_from_order(order, device=target_device)
            relation_type = torch.full(
                (int(edge_index.shape[1]),),
                RELATION_NEXT_EDGE,
                dtype=torch.long,
                device=target_device,
            )
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=target_device)
            relation_type = torch.empty((0,), dtype=torch.long, device=target_device)
        message_passing_edge_index = edge_index
        message_passing_relation_type = relation_type
    else:
        edge_index = torch.tensor(
            [observed_relation_sources, observed_relation_targets],
            dtype=torch.long,
            device=target_device,
        )
        relation_type = torch.tensor(
            observed_relation_types,
            dtype=torch.long,
            device=target_device,
        )
        message_passing_edge_index = torch.tensor(
            [observed_message_relation_sources, observed_message_relation_targets],
            dtype=torch.long,
            device=target_device,
        )
        message_passing_relation_type = torch.tensor(
            observed_message_relation_types,
            dtype=torch.long,
            device=target_device,
        )
    node_type_ids = torch.tensor(
        [
            _NODE_TYPE_IDS[node_type_from_name(node_name)]
            for node_name in raw_graph.node_names
        ]
        + [EDGE_NODE_TYPE_ID] * num_edge_nodes,
        dtype=torch.long,
        device=target_device,
    )
    original_node_indices = torch.arange(num_original_nodes, dtype=torch.long, device=target_device)
    edge_node_indices = torch.arange(
        edge_node_offset,
        edge_node_offset + num_edge_nodes,
        dtype=torch.long,
        device=target_device,
    )
    return StructuralHeterograph(
        edge_index=edge_index,
        relation_type=relation_type,
        message_passing_edge_index=message_passing_edge_index,
        message_passing_relation_type=message_passing_relation_type,
        node_type_ids=node_type_ids,
        num_nodes=num_original_nodes + num_edge_nodes,
        num_original_nodes=num_original_nodes,
        num_edge_nodes=num_edge_nodes,
        original_node_indices=original_node_indices,
        edge_node_indices=edge_node_indices,
        graph_connectivity=connectivity,
        topological_order=topological_order,
        complete_dag_materialized=resolved_materialize_complete_dag,
    )


__all__ = [
    "RELATION_NEXT_EDGE",
    "RELATION_SOURCE_INCIDENCE",
    "RELATION_TARGET_INCIDENCE",
    "EDGE_NODE_TYPE_ID",
    "NUM_STRUCTURAL_HETEROGRAPH_NODE_TYPES",
    "StructuralHeterograph",
    "build_structural_heterograph",
    "node_type_from_name",
]
