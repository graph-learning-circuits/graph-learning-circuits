"""Component graphs that store the writer and reader matrices of each edge.

Each edge record keeps its writer and reader matrices as separate tensors, so the composed operator is never computed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

_DENSE_SOURCE_STATE_KIND = "dense"
_TOKEN_POSITION_SOURCE_STATE_KIND = "token_position_coefficients"
_SOURCE_STATE_KIND_ALIASES = {
    _DENSE_SOURCE_STATE_KIND: _DENSE_SOURCE_STATE_KIND,
    "token_position": _TOKEN_POSITION_SOURCE_STATE_KIND,
    _TOKEN_POSITION_SOURCE_STATE_KIND: _TOKEN_POSITION_SOURCE_STATE_KIND,
}


@dataclass(frozen=True)
class RawGraphEdgeRecord:
    """One edge from a writer node to a reader node, with its writer and reader matrices."""

    edge_idx: int
    src_idx: int
    dst_idx: int
    src_name: str
    dst_name: str
    src_module_name: str
    dst_module_name: str
    src_head_idx: int | None
    dst_head_idx: int | None
    write_matrix: Tensor
    read_matrix: Tensor
    src_state_kind: str = "dense"
    src_vocab_size: int = 0
    src_pos_size: int = 0
    seq_idx: int | None = None

    @property
    def source_dim(self) -> int:
        return int(self.write_matrix.shape[0])

    @property
    def shared_dim(self) -> int:
        return int(self.write_matrix.shape[1])

    @property
    def dest_dim(self) -> int:
        return int(self.read_matrix.shape[1])

    @property
    def operator_shape_key(self) -> tuple[int, int, int, str, int, int]:
        return (
            self.source_dim,
            self.shared_dim,
            self.dest_dim,
            self.src_state_kind,
            self.src_vocab_size,
            self.src_pos_size,
        )


@dataclass(frozen=True)
class RawGraphArtifact:
    """Component graph with its edge records and an optional ground truth mask."""

    edge_index: Tensor
    ground_truth_mask: Tensor | None
    node_names: tuple[str, ...]
    edge_records: tuple[RawGraphEdgeRecord, ...]
    num_nodes: int
    num_edges: int


def canonicalize_raw_graph_source_state_kind(raw_value: object) -> str:
    """Return the standard name of a saved ``src_state_kind`` value."""
    raw_kind = str(raw_value).strip()
    try:
        return _SOURCE_STATE_KIND_ALIASES[raw_kind]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported src_state_kind {raw_kind!r}. "
            f"Expected one of {tuple(sorted(_SOURCE_STATE_KIND_ALIASES))}."
        ) from exc


def _validate_source_state_metadata(record: RawGraphEdgeRecord) -> None:
    """Check the source state fields of an edge record against its writer matrix."""
    if record.src_state_kind == _DENSE_SOURCE_STATE_KIND:
        if int(record.src_vocab_size) != 0 or int(record.src_pos_size) != 0:
            raise ValueError(
                "Expected src_vocab_size=0 and src_pos_size=0 for the dense source of "
                f"edge {int(record.edge_idx)}, got {int(record.src_vocab_size)} "
                f"and {int(record.src_pos_size)}."
            )
        return
    if record.src_state_kind != _TOKEN_POSITION_SOURCE_STATE_KIND:
        raise ValueError(
            f"Unsupported src_state_kind {record.src_state_kind!r} on edge {int(record.edge_idx)}."
        )
    if int(record.src_vocab_size) <= 0:
        raise ValueError(
            f"Expected a positive src_vocab_size on edge {int(record.edge_idx)}, "
            f"got {int(record.src_vocab_size)}."
        )
    if int(record.src_pos_size) < 0:
        raise ValueError(
            f"Expected a non-negative src_pos_size on edge {int(record.edge_idx)}, "
            f"got {int(record.src_pos_size)}."
        )
    expected_source_dim = int(record.src_vocab_size) + int(record.src_pos_size)
    if expected_source_dim != int(record.source_dim):
        raise ValueError(
            "Expected src_vocab_size + src_pos_size to equal the number of writer "
            f"matrix rows on edge {int(record.edge_idx)}, got "
            f"{int(record.src_vocab_size)} + {int(record.src_pos_size)} "
            f"and {int(record.source_dim)} rows."
        )


def _block_index_from_module_name(module_name: str) -> int | None:
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "blocks":
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def _parse_attention_writer_name(name: str) -> tuple[int, int] | None:
    parts = name.split(".")
    if len(parts) != 2 or not parts[0].startswith("a") or not parts[1].startswith("h"):
        return None
    try:
        return int(parts[0][1:]), int(parts[1][1:])
    except ValueError:
        return None


def _parse_attention_reader_name(name: str) -> tuple[int, int, str] | None:
    parts = name.split(".")
    if (
        len(parts) != 3
        or not parts[0].startswith("a")
        or not parts[1].startswith("h")
        or parts[2] not in {"q", "k", "v"}
    ):
        return None
    try:
        return int(parts[0][1:]), int(parts[1][1:]), parts[2]
    except ValueError:
        return None


def _parse_mlp_writer_name(name: str) -> int | None:
    layer_part, dot, suffix = name.partition(".")
    if dot != "." or suffix != "out" or not layer_part.startswith("m"):
        return None
    try:
        return int(layer_part[1:])
    except ValueError:
        return None


def _parse_mlp_reader_name(name: str) -> int | None:
    layer_part, dot, suffix = name.partition(".")
    if dot != "." or suffix != "in" or not layer_part.startswith("m"):
        return None
    try:
        return int(layer_part[1:])
    except ValueError:
        return None


def _validate_semantic_edge_metadata(
    raw_graph: RawGraphArtifact,
    record: RawGraphEdgeRecord,
) -> None:
    expected_src_name = raw_graph.node_names[int(record.src_idx)]
    if record.src_name != expected_src_name:
        raise ValueError(
            "Expected src_name to match node_names[src_idx] on edge "
            f"{int(record.edge_idx)}, got {record.src_name!r} and {expected_src_name!r}."
        )
    expected_dst_name = raw_graph.node_names[int(record.dst_idx)]
    if record.dst_name != expected_dst_name:
        raise ValueError(
            "Expected dst_name to match node_names[dst_idx] on edge "
            f"{int(record.edge_idx)}, got {record.dst_name!r} and {expected_dst_name!r}."
        )
    if not record.src_module_name:
        raise ValueError(
            f"Raw graph edge {int(record.edge_idx)} has an empty src_module_name."
        )
    if not record.dst_module_name:
        raise ValueError(
            f"Raw graph edge {int(record.edge_idx)} has an empty dst_module_name."
        )

    src_attention = _parse_attention_writer_name(record.src_name)
    if src_attention is not None:
        expected_block, expected_head = src_attention
        if _block_index_from_module_name(record.src_module_name) != expected_block:
            raise ValueError(
                "Expected src_module_name in the block of source node "
                f"{record.src_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.src_module_name!r}."
            )
        if "attn.hook_result" not in record.src_module_name:
            raise ValueError(
                "Expected an attention result src_module_name for source node "
                f"{record.src_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.src_module_name!r}."
            )
        if record.src_head_idx != expected_head:
            raise ValueError(
                "Expected src_head_idx to match the head of source node "
                f"{record.src_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.src_head_idx!r}."
            )

    dst_attention = _parse_attention_reader_name(record.dst_name)
    if dst_attention is not None:
        expected_block, expected_head, expected_reader = dst_attention
        if _block_index_from_module_name(record.dst_module_name) != expected_block:
            raise ValueError(
                "Expected dst_module_name in the block of destination node "
                f"{record.dst_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.dst_module_name!r}."
            )
        if not record.dst_module_name.endswith(
            (
                f"hook_{expected_reader}_input",
                f"attn.hook_{expected_reader}",
            )
        ):
            raise ValueError(
                f"Expected an attention {expected_reader} input dst_module_name for "
                f"destination node {record.dst_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.dst_module_name!r}."
            )
        if record.dst_head_idx != expected_head:
            raise ValueError(
                "Expected dst_head_idx to match the head of destination node "
                f"{record.dst_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.dst_head_idx!r}."
            )

    src_mlp = _parse_mlp_writer_name(record.src_name)
    if src_mlp is not None:
        if _block_index_from_module_name(record.src_module_name) != src_mlp:
            raise ValueError(
                "Expected src_module_name in the block of source node "
                f"{record.src_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.src_module_name!r}."
            )
        if "hook_mlp_out" not in record.src_module_name:
            raise ValueError(
                "Expected an MLP output src_module_name for source node "
                f"{record.src_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.src_module_name!r}."
            )

    dst_mlp = _parse_mlp_reader_name(record.dst_name)
    if dst_mlp is not None:
        if _block_index_from_module_name(record.dst_module_name) != dst_mlp:
            raise ValueError(
                "Expected dst_module_name in the block of destination node "
                f"{record.dst_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.dst_module_name!r}."
            )
        if "hook_mlp_in" not in record.dst_module_name:
            raise ValueError(
                "Expected an MLP input dst_module_name for destination node "
                f"{record.dst_name!r} on edge {int(record.edge_idx)}, "
                f"got {record.dst_module_name!r}."
            )


def validate_raw_graph_artifact(raw_graph: RawGraphArtifact) -> None:
    """Raise ValueError if the shapes, indices, or names in ``raw_graph`` are inconsistent."""
    if raw_graph.edge_index.ndim != 2 or raw_graph.edge_index.shape[0] != 2:
        raise ValueError(
            "Raw graph edge_index must have shape [2, E], "
            f"got {tuple(raw_graph.edge_index.shape)}."
        )
    if int(raw_graph.edge_index.shape[1]) != int(raw_graph.num_edges):
        raise ValueError(
            "Raw graph edge_index column count must match num_edges, "
            f"got {int(raw_graph.edge_index.shape[1])} vs {int(raw_graph.num_edges)}."
        )
    if len(raw_graph.node_names) != int(raw_graph.num_nodes):
        raise ValueError(
            "Raw graph node_names length must match num_nodes, "
            f"got {len(raw_graph.node_names)} vs {int(raw_graph.num_nodes)}."
        )
    if len(raw_graph.edge_records) != int(raw_graph.num_edges):
        raise ValueError(
            "Raw graph edge_records length must match num_edges, "
            f"got {len(raw_graph.edge_records)} vs {int(raw_graph.num_edges)}."
        )
    if raw_graph.ground_truth_mask is not None and tuple(
        raw_graph.ground_truth_mask.shape
    ) != (int(raw_graph.num_edges),):
        raise ValueError(
            "Raw graph ground_truth_mask must have shape [num_edges], "
            f"got {tuple(raw_graph.ground_truth_mask.shape)} for num_edges={int(raw_graph.num_edges)}."
        )

    edge_ids = [int(record.edge_idx) for record in raw_graph.edge_records]
    expected_edge_ids = list(range(int(raw_graph.num_edges)))
    if edge_ids != expected_edge_ids:
        raise ValueError(
            "Expected raw graph edge_records with edge_idx values "
            f"0..{int(raw_graph.num_edges) - 1} in order, got {edge_ids}."
        )

    if raw_graph.edge_index.numel():
        min_node = int(raw_graph.edge_index.min().item())
        max_node = int(raw_graph.edge_index.max().item())
        if min_node < 0 or max_node >= int(raw_graph.num_nodes):
            raise ValueError(
                "Raw graph edge_index references node ids outside [0, num_nodes), "
                f"got min={min_node} max={max_node} for num_nodes={int(raw_graph.num_nodes)}."
            )
        for record in raw_graph.edge_records:
            edge_src = int(raw_graph.edge_index[0, int(record.edge_idx)].item())
            edge_dst = int(raw_graph.edge_index[1, int(record.edge_idx)].item())
            if edge_src != int(record.src_idx) or edge_dst != int(record.dst_idx):
                raise ValueError(
                    "Raw graph edge_index columns must match edge_records src_idx and "
                    f"dst_idx, got ({edge_src}, {edge_dst}) and "
                    f"({int(record.src_idx)}, {int(record.dst_idx)}) for edge {int(record.edge_idx)}."
                )
    for record in raw_graph.edge_records:
        if not 0 <= int(record.src_idx) < int(raw_graph.num_nodes):
            raise ValueError(
                f"Raw graph edge {int(record.edge_idx)} has src_idx={int(record.src_idx)} "
                f"outside [0, {int(raw_graph.num_nodes)})."
            )
        if not 0 <= int(record.dst_idx) < int(raw_graph.num_nodes):
            raise ValueError(
                f"Raw graph edge {int(record.edge_idx)} has dst_idx={int(record.dst_idx)} "
                f"outside [0, {int(raw_graph.num_nodes)})."
            )
        _validate_source_state_metadata(record)
        _validate_semantic_edge_metadata(raw_graph, record)


def coerce_raw_graph_artifact(payload: Mapping[str, object]) -> RawGraphArtifact:
    """Build a ``RawGraphArtifact`` from a saved graph payload.

    Edges with the same writer share one writer matrix tensor, and edges with the
    same reader share one reader matrix tensor.
    """
    edge_index = payload.get("edge_index")
    edge_records = payload.get("edge_records")
    node_names = payload.get("node_names")
    if not torch.is_tensor(edge_index):
        raise TypeError("Raw graph payload must contain a tensor edge_index.")
    if not isinstance(edge_records, list):
        raise TypeError("Raw graph payload must contain edge_records as a list.")
    if not isinstance(node_names, list):
        raise TypeError("Raw graph payload must contain node_names as a list.")

    typed_records: list[RawGraphEdgeRecord] = []
    shared_write_matrices: dict[tuple[str, int | None], Tensor] = {}
    shared_read_matrices: dict[tuple[str, int | None], Tensor] = {}
    shared_source_state_metadata: dict[
        tuple[str, int | None], tuple[str, int, int]
    ] = {}

    def _coerce_operator_matrix(matrix: Tensor) -> Tensor:
        return matrix.detach().to(device="cpu", dtype=torch.float32).contiguous()

    for record in edge_records:
        if not isinstance(record, Mapping):
            raise TypeError("Each edge record must be a mapping.")
        write_matrix = record.get("write_matrix")
        read_matrix = record.get("read_matrix")
        if not torch.is_tensor(write_matrix) or not torch.is_tensor(read_matrix):
            raise TypeError(
                "Each edge record must contain write_matrix and read_matrix tensors."
            )
        src_head_idx = (
            None if record["src_head_idx"] is None else int(record["src_head_idx"])
        )
        dst_head_idx = (
            None if record["dst_head_idx"] is None else int(record["dst_head_idx"])
        )
        seq_idx = None if record.get("seq_idx") is None else int(record["seq_idx"])
        src_key = (str(record["src_module_name"]), src_head_idx)
        dst_key = (str(record["dst_module_name"]), dst_head_idx)
        src_state_kind = canonicalize_raw_graph_source_state_kind(
            record.get("src_state_kind", _DENSE_SOURCE_STATE_KIND)
        )
        src_vocab_size = int(record.get("src_vocab_size", 0))
        src_pos_size = int(record.get("src_pos_size", 0))
        coerced_write = _coerce_operator_matrix(write_matrix)
        coerced_read = _coerce_operator_matrix(read_matrix)
        existing_write = shared_write_matrices.get(src_key)
        if existing_write is None:
            shared_write_matrices[src_key] = coerced_write
        elif not torch.equal(existing_write, coerced_write):
            raise ValueError(
                "Raw graph payload has different write_matrix values for writer "
                f"{src_key!r}."
            )
        source_state_metadata = (src_state_kind, src_vocab_size, src_pos_size)
        existing_source_state_metadata = shared_source_state_metadata.get(src_key)
        if existing_source_state_metadata is None:
            shared_source_state_metadata[src_key] = source_state_metadata
        elif existing_source_state_metadata != source_state_metadata:
            raise ValueError(
                "Raw graph payload has different src_state_kind, src_vocab_size, "
                f"or src_pos_size values for writer {src_key!r}."
            )
        existing_read = shared_read_matrices.get(dst_key)
        if existing_read is None:
            shared_read_matrices[dst_key] = coerced_read
        elif not torch.equal(existing_read, coerced_read):
            raise ValueError(
                "Raw graph payload has different read_matrix values for reader "
                f"{dst_key!r}."
            )
        typed_records.append(
            RawGraphEdgeRecord(
                edge_idx=int(record["edge_idx"]),
                src_idx=int(record["src_idx"]),
                dst_idx=int(record["dst_idx"]),
                src_name=str(record["src_name"]),
                dst_name=str(record["dst_name"]),
                src_module_name=src_key[0],
                dst_module_name=dst_key[0],
                src_head_idx=src_head_idx,
                dst_head_idx=dst_head_idx,
                write_matrix=shared_write_matrices[src_key],
                read_matrix=shared_read_matrices[dst_key],
                seq_idx=seq_idx,
                src_state_kind=src_state_kind,
                src_vocab_size=src_vocab_size,
                src_pos_size=src_pos_size,
            )
        )

    ground_truth_mask = payload.get("ground_truth_mask")
    if ground_truth_mask is not None and not torch.is_tensor(ground_truth_mask):
        raise TypeError("Raw graph payload ground_truth_mask must be a tensor or None.")

    raw_graph = RawGraphArtifact(
        edge_index=edge_index.detach().to(dtype=torch.long),
        ground_truth_mask=None
        if ground_truth_mask is None
        else ground_truth_mask.detach().to(dtype=torch.float32),
        node_names=tuple(str(name) for name in node_names),
        edge_records=tuple(sorted(typed_records, key=lambda item: item.edge_idx)),
        num_nodes=int(payload["num_nodes"]),
        num_edges=int(payload["num_edges"]),
    )
    validate_raw_graph_artifact(raw_graph)
    return raw_graph


def _hash_tensor(hasher: hashlib._Hash, tensor: Tensor) -> None:
    """Update ``hasher`` with the dtype, shape, and bytes of ``tensor``."""
    cpu_tensor = tensor.detach().to(device="cpu").contiguous()
    hasher.update(str(cpu_tensor.dtype).encode("utf-8"))
    hasher.update(str(tuple(int(dim) for dim in cpu_tensor.shape)).encode("utf-8"))
    hasher.update(cpu_tensor.view(torch.uint8).numpy().tobytes())


def raw_graph_artifact_hash(
    raw_graph_or_payload: RawGraphArtifact | Mapping[str, object],
) -> str:
    """Return the SHA-256 hash of the contents of a raw graph."""
    raw_graph = (
        raw_graph_or_payload
        if isinstance(raw_graph_or_payload, RawGraphArtifact)
        else coerce_raw_graph_artifact(raw_graph_or_payload)
    )
    hasher = hashlib.sha256()
    hasher.update(str(raw_graph.num_nodes).encode("utf-8"))
    hasher.update(str(raw_graph.num_edges).encode("utf-8"))
    hasher.update("\n".join(raw_graph.node_names).encode("utf-8"))
    _hash_tensor(hasher, raw_graph.edge_index)
    if raw_graph.ground_truth_mask is None:
        hasher.update(b"ground_truth_mask:none")
    else:
        hasher.update(b"ground_truth_mask:tensor")
        _hash_tensor(hasher, raw_graph.ground_truth_mask)
    for record in raw_graph.edge_records:
        record_fields = (
            record.edge_idx,
            record.src_idx,
            record.dst_idx,
            record.src_name,
            record.dst_name,
            record.src_module_name,
            record.dst_module_name,
            record.src_head_idx,
            record.dst_head_idx,
            record.seq_idx,
            record.src_state_kind,
            record.src_vocab_size,
            record.src_pos_size,
        )
        hasher.update(repr(record_fields).encode("utf-8"))
        _hash_tensor(hasher, record.write_matrix)
        _hash_tensor(hasher, record.read_matrix)
    return hasher.hexdigest()


def raw_graph_payload(raw_graph: RawGraphArtifact) -> dict[str, object]:
    """Return a raw graph as a dictionary of CPU tensors and plain Python values."""
    validate_raw_graph_artifact(raw_graph)
    return {
        "edge_index": raw_graph.edge_index.detach().cpu(),
        "ground_truth_mask": (
            None
            if raw_graph.ground_truth_mask is None
            else raw_graph.ground_truth_mask.detach().cpu()
        ),
        "node_names": list(raw_graph.node_names),
        "edge_records": [
            {
                "edge_idx": record.edge_idx,
                "src_idx": record.src_idx,
                "dst_idx": record.dst_idx,
                "src_name": record.src_name,
                "dst_name": record.dst_name,
                "src_module_name": record.src_module_name,
                "dst_module_name": record.dst_module_name,
                "src_head_idx": record.src_head_idx,
                "dst_head_idx": record.dst_head_idx,
                "seq_idx": record.seq_idx,
                "src_state_kind": record.src_state_kind,
                "src_vocab_size": record.src_vocab_size,
                "src_pos_size": record.src_pos_size,
                "write_matrix": record.write_matrix.detach().cpu(),
                "read_matrix": record.read_matrix.detach().cpu(),
            }
            for record in raw_graph.edge_records
        ],
        "num_nodes": raw_graph.num_nodes,
        "num_edges": raw_graph.num_edges,
    }
