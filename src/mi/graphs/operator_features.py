"""Edge features from Rademacher projections of the operator along each edge.

The operator of an edge is the product of the source node's writer matrix and
the destination node's reader matrix. The functions project each factor and
multiply the small results, so the full product is never computed. The
projections depend only on the matrix sizes, so the features are the same
across runs.
"""

from __future__ import annotations

import math
from functools import cache

import torch

OPERATOR_SKETCH_SIDE = 8
OPERATOR_FEATURE_DIM = OPERATOR_SKETCH_SIDE * OPERATOR_SKETCH_SIDE


def _projection_seed(tag: str, dim: int, sketch_side: int) -> int:
    base = {
        "left": 0x13579BDF,
        "right": 0x2468ACE1,
    }[tag]
    return int((base + dim * 1315423911 + sketch_side * 2654435761) % (2**31 - 1))


@cache
def _cached_projection(dim: int, sketch_side: int, tag: str) -> torch.Tensor:
    """Return a deterministic Rademacher projection on CPU."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_projection_seed(tag, dim, sketch_side))
    proj = torch.empty(dim, sketch_side, dtype=torch.float32)
    proj.bernoulli_(0.5, generator=gen)
    proj.mul_(2.0).sub_(1.0).div_(math.sqrt(sketch_side))
    return proj


def _projection(
    dim: int, sketch_side: int, tag: str, device: torch.device
) -> torch.Tensor:
    return _cached_projection(int(dim), int(sketch_side), tag).to(device=device)


def project_write_matrix_for_composed_sketch(
    write_matrix: torch.Tensor,
    *,
    sketch_side: int = OPERATOR_SKETCH_SIDE,
) -> torch.Tensor:
    """Project the rows of a writer matrix with a fixed Rademacher projection."""
    if write_matrix.ndim != 2:
        raise ValueError(
            f"Expected a 2D writer matrix, got shape {tuple(write_matrix.shape)}."
        )
    write_matrix = write_matrix.detach().to(dtype=torch.float32)
    left = _projection(write_matrix.shape[0], sketch_side, "left", write_matrix.device)
    return left.transpose(0, 1) @ write_matrix


def project_read_matrix_for_composed_sketch(
    read_matrix: torch.Tensor,
    *,
    sketch_side: int = OPERATOR_SKETCH_SIDE,
) -> torch.Tensor:
    """Project the columns of a reader matrix with a fixed Rademacher projection."""
    if read_matrix.ndim != 2:
        raise ValueError(
            f"Expected a 2D reader matrix, got shape {tuple(read_matrix.shape)}."
        )
    read_matrix = read_matrix.detach().to(dtype=torch.float32)
    right = _projection(read_matrix.shape[1], sketch_side, "right", read_matrix.device)
    return read_matrix @ right


def sketch_composed_operator_from_projections(
    write_projected: torch.Tensor,
    read_projected: torch.Tensor,
) -> torch.Tensor:
    """Return the product of a projected writer matrix and a projected reader matrix."""
    if write_projected.ndim != 2 or read_projected.ndim != 2:
        raise ValueError(
            "Projected writer and reader matrices must both be 2D, "
            f"got {tuple(write_projected.shape)} and {tuple(read_projected.shape)}."
        )
    if write_projected.shape[1] != read_projected.shape[0]:
        raise ValueError(
            "Projected writer and reader matrices have incompatible shapes: "
            f"{tuple(write_projected.shape)} vs {tuple(read_projected.shape)}."
        )
    read_projected = read_projected.to(
        device=write_projected.device,
        dtype=write_projected.dtype,
    )
    return write_projected @ read_projected


def flatten_operator_sketch(sketch: torch.Tensor) -> torch.Tensor:
    """Flatten a 2D sketch to a float32 vector."""
    if sketch.ndim != 2:
        raise ValueError(f"Expected a 2D sketch, got shape {tuple(sketch.shape)}.")
    return sketch.reshape(-1).to(dtype=torch.float32)


def _get_attr_by_name(root: object, name: str) -> object:
    current = root
    for part in name.split("."):
        current = getattr(current, part)
    return current


def _resolve_auto_weight_tensor(
    model,
    weight_name: str,
) -> torch.Tensor:
    wrapped_model = getattr(model, "wrapped_model", model)
    tensor = _get_attr_by_name(wrapped_model, weight_name)
    if not torch.is_tensor(tensor):
        raise TypeError(
            f"Expected '{weight_name}' to be a tensor, got {type(tensor).__name__}."
        )
    return tensor.detach()


def _resolve_auto_input_write_matrix(model) -> torch.Tensor:
    wrapped_model = getattr(model, "wrapped_model", model)
    token_embed = _resolve_auto_weight_tensor(wrapped_model, "embed.W_E")
    pos_embed = None
    try:
        pos_embed = _resolve_auto_weight_tensor(wrapped_model, "pos_embed.W_pos")
    except AttributeError:
        pos_embed = None
    if pos_embed is None:
        return token_embed
    return torch.cat([token_embed, pos_embed], dim=0)


def resolve_auto_write_matrix(model, node) -> torch.Tensor:
    """Return the writer matrix of an auto-circuit source node.

    For the token embedding, the matrix stacks ``W_E`` and, if the model has
    one, ``W_pos``.
    """
    if getattr(node, "weight", None) is None:
        raise ValueError(f"Node {node} has no writer weight.")
    if str(node.weight) == "embed.W_E":
        return _resolve_auto_input_write_matrix(model)

    weight = _resolve_auto_weight_tensor(model, str(node.weight))
    if node.head_idx is not None and node.weight_head_dim is not None:
        weight = weight.select(int(node.weight_head_dim), int(node.head_idx))
    if weight.ndim != 2:
        raise ValueError(
            f"Expected a 2D writer matrix for {node}, got shape {tuple(weight.shape)}."
        )
    return weight.detach()


def resolve_auto_read_matrix(model, node) -> torch.Tensor:
    """Return the reader matrix of an auto-circuit destination node."""
    if getattr(node, "weight", None) is None:
        raise ValueError(f"Node {node} has no reader weight.")
    weight = _resolve_auto_weight_tensor(model, str(node.weight))
    if node.head_idx is not None and node.weight_head_dim is not None:
        weight = weight.select(int(node.weight_head_dim), int(node.head_idx))
    if weight.ndim != 2:
        raise ValueError(
            f"Expected a 2D reader matrix for {node}, got shape {tuple(weight.shape)}."
        )
    return weight.detach()


def build_read_edge_feature_from_projections(
    write_projected: torch.Tensor,
    read_projected: torch.Tensor,
) -> torch.Tensor:
    """Return the flattened operator sketch from projected writer and reader matrices."""
    return flatten_operator_sketch(
        sketch_composed_operator_from_projections(write_projected, read_projected)
    )
