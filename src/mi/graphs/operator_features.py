"""Edge features read off the model's own writer-to-reader operators.

The composed operator for an edge is never materialized.
Instead it is sketched down through fixed Rademacher projections, which gives
every edge the same feature width whatever the two components' dimensions are,
and does so deterministically, so a sketch is reproducible across runs.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn as nn


OPERATOR_SKETCH_SIDE = 8
OPERATOR_FEATURE_DIM = OPERATOR_SKETCH_SIDE * OPERATOR_SKETCH_SIDE

_RESIDUAL_SENTINEL = "__residual__"


def normalize_writer_graph_name(name: str) -> str:
    """Return the graph node name used for a writer identity."""
    if re.fullmatch(r"m\d+", name):
        return f"{name}.out"
    return name


def normalize_reader_graph_name(name: str) -> str:
    """Return the graph node name used for a reader identity."""
    if re.fullmatch(r"m\d+", name):
        return f"{name}.in"
    return name


def operator_feature_dim(sketch_side: int = OPERATOR_SKETCH_SIDE) -> int:
    """Return the flattened feature dimension for operator sketches."""
    return int(sketch_side) * int(sketch_side)


def _projection_seed(tag: str, dim: int, sketch_side: int) -> int:
    base = {
        "left": 0x13579BDF,
        "right": 0x2468ACE1,
    }[tag]
    return int((base + dim * 1315423911 + sketch_side * 2654435761) % (2**31 - 1))


@lru_cache(maxsize=None)
def _cached_projection(dim: int, sketch_side: int, tag: str) -> torch.Tensor:
    """Return a deterministic Rademacher projection on CPU."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_projection_seed(tag, dim, sketch_side))
    proj = torch.empty(dim, sketch_side, dtype=torch.float32)
    proj.bernoulli_(0.5, generator=gen)
    proj.mul_(2.0).sub_(1.0).div_(math.sqrt(sketch_side))
    return proj


def _projection(dim: int, sketch_side: int, tag: str, device: torch.device) -> torch.Tensor:
    return _cached_projection(int(dim), int(sketch_side), tag).to(device=device)


def sketch_matrix(
    matrix: torch.Tensor,
    *,
    sketch_side: int = OPERATOR_SKETCH_SIDE,
) -> torch.Tensor:
    """Sketch a matrix on its compute device into a fixed-size feature map."""
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(matrix.shape)}")
    matrix = matrix.detach().to(dtype=torch.float32)
    device = matrix.device
    left = _projection(matrix.shape[0], sketch_side, "left", device)
    right = _projection(matrix.shape[1], sketch_side, "right", device)
    return left.transpose(0, 1) @ matrix @ right


def sketch_composed_operator(
    write_matrix: torch.Tensor,
    read_matrix: torch.Tensor,
    *,
    sketch_side: int = OPERATOR_SKETCH_SIDE,
) -> torch.Tensor:
    """Sketch the composed writer->reader operator without materializing it."""
    if write_matrix.ndim != 2 or read_matrix.ndim != 2:
        raise ValueError(
            "write_matrix and read_matrix must both be 2D, "
            f"got {tuple(write_matrix.shape)} and {tuple(read_matrix.shape)}"
        )
    if write_matrix.shape[1] != read_matrix.shape[0]:
        raise ValueError(
            "write/read dimensions do not align: "
            f"{tuple(write_matrix.shape)} vs {tuple(read_matrix.shape)}"
        )
    write_projected = project_write_matrix_for_composed_sketch(
        write_matrix,
        sketch_side=sketch_side,
    )
    read_projected = project_read_matrix_for_composed_sketch(
        read_matrix,
        sketch_side=sketch_side,
    )
    return sketch_composed_operator_from_projections(write_projected, read_projected)


def project_write_matrix_for_composed_sketch(
    write_matrix: torch.Tensor,
    *,
    sketch_side: int = OPERATOR_SKETCH_SIDE,
) -> torch.Tensor:
    """Project one writer matrix on its device for composed-operator reuse."""
    if write_matrix.ndim != 2:
        raise ValueError(f"Expected a 2D writer matrix, got shape {tuple(write_matrix.shape)}")
    write_matrix = write_matrix.detach().to(dtype=torch.float32)
    left = _projection(write_matrix.shape[0], sketch_side, "left", write_matrix.device)
    return left.transpose(0, 1) @ write_matrix


def project_read_matrix_for_composed_sketch(
    read_matrix: torch.Tensor,
    *,
    sketch_side: int = OPERATOR_SKETCH_SIDE,
) -> torch.Tensor:
    """Project one reader matrix on its device for composed-operator reuse."""
    if read_matrix.ndim != 2:
        raise ValueError(f"Expected a 2D reader matrix, got shape {tuple(read_matrix.shape)}")
    read_matrix = read_matrix.detach().to(dtype=torch.float32)
    right = _projection(read_matrix.shape[1], sketch_side, "right", read_matrix.device)
    return read_matrix @ right


def sketch_composed_operator_from_projections(
    write_projected: torch.Tensor,
    read_projected: torch.Tensor,
) -> torch.Tensor:
    """Combine projections on the writer projection's compute device."""
    if write_projected.ndim != 2 or read_projected.ndim != 2:
        raise ValueError(
            "Projected writer and reader matrices must both be 2D, "
            f"got {tuple(write_projected.shape)} and {tuple(read_projected.shape)}"
        )
    if write_projected.shape[1] != read_projected.shape[0]:
        raise ValueError(
            "Projected write/read dimensions do not align: "
            f"{tuple(write_projected.shape)} vs {tuple(read_projected.shape)}"
        )
    read_projected = read_projected.to(
        device=write_projected.device,
        dtype=write_projected.dtype,
    )
    return write_projected @ read_projected


def flatten_operator_sketch(sketch: torch.Tensor) -> torch.Tensor:
    """Flatten a square sketch without changing its compute device."""
    if sketch.ndim != 2:
        raise ValueError(f"Expected a 2D sketch, got shape {tuple(sketch.shape)}")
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
        raise TypeError(f"Resolved '{weight_name}' to {type(tensor).__name__}, not a tensor")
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
    """Resolve the writer matrix for an auto-circuit source node."""
    if getattr(node, "weight", None) is None:
        raise ValueError(f"Node {node} does not expose a writer weight")
    if str(node.weight) == "embed.W_E":
        return _resolve_auto_input_write_matrix(model)

    weight = _resolve_auto_weight_tensor(model, str(node.weight))
    if node.head_idx is not None and node.weight_head_dim is not None:
        weight = weight.select(int(node.weight_head_dim), int(node.head_idx))
    if weight.ndim != 2:
        raise ValueError(
            f"Resolved auto-circuit writer matrix for {node} has shape {tuple(weight.shape)}"
        )
    return weight.detach()


def resolve_auto_read_matrix(model, node) -> torch.Tensor:
    """Resolve the reader matrix for an auto-circuit destination node."""
    if getattr(node, "weight", None) is None:
        raise ValueError(f"Node {node} does not expose a reader weight")
    weight = _resolve_auto_weight_tensor(model, str(node.weight))
    if node.head_idx is not None and node.weight_head_dim is not None:
        weight = weight.select(int(node.weight_head_dim), int(node.head_idx))
    if weight.ndim != 2:
        raise ValueError(
            f"Resolved auto-circuit reader matrix for {node} has shape {tuple(weight.shape)}"
        )
    return weight.detach()


def _resolve_native_transformer(model: nn.Module) -> nn.Module:
    if hasattr(model, "transformer"):
        return model.transformer
    if hasattr(model, "model"):
        return model.model
    return model


def _parse_attn_name(name: str) -> Tuple[int, int, Optional[str]]:
    match = re.fullmatch(r"a(\d+)\.h(\d+)(?:\.(q|k|v))?", name)
    if match is None:
        raise ValueError(f"Unrecognized attention node name: {name}")
    layer = int(match.group(1))
    head = int(match.group(2))
    qkv = match.group(3)
    return layer, head, qkv


def _parse_mlp_name(name: str) -> Tuple[int, Optional[str]]:
    match = re.fullmatch(r"m(\d+)(?:\.(in|out))?", name)
    if match is None:
        raise ValueError(f"Unrecognized MLP node name: {name}")
    return int(match.group(1)), match.group(2)


def _native_layers_module(transformer: nn.Module):
    if hasattr(transformer, "h"):
        return transformer.h
    if hasattr(transformer, "layers"):
        return transformer.layers
    raise ValueError(f"Unsupported transformer container: {type(transformer).__name__}")


def _native_embed_weight(transformer: nn.Module) -> torch.Tensor:
    if hasattr(transformer, "wte"):
        return transformer.wte.weight.detach()
    if hasattr(transformer, "embed_tokens"):
        return transformer.embed_tokens.weight.detach()
    raise ValueError(f"Could not resolve token embedding weight from {type(transformer).__name__}")


def _native_pos_embed_weight(transformer: nn.Module) -> torch.Tensor:
    if hasattr(transformer, "wpe"):
        return transformer.wpe.weight.detach()
    raise ValueError(f"Model {type(transformer).__name__} does not expose position embeddings")


def _native_head_group_index(num_heads: int, num_key_value_heads: int, head_idx: int) -> int:
    if num_key_value_heads >= num_heads:
        return head_idx
    group_size = max(num_heads // num_key_value_heads, 1)
    return min(head_idx // group_size, num_key_value_heads - 1)


def resolve_native_write_matrix(model: nn.Module, model_name: str, node_name: str) -> torch.Tensor:
    """Resolve the writer matrix for a native graph node."""
    transformer = _resolve_native_transformer(model)
    layers = _native_layers_module(transformer)

    if node_name in {"tok_embeds", "embeds"}:
        return _native_embed_weight(transformer)
    if node_name == "pos_embeds":
        return _native_pos_embed_weight(transformer)

    if node_name.startswith("a"):
        layer, head, qkv = _parse_attn_name(node_name)
        if qkv is not None:
            raise ValueError(f"Reader node {node_name} does not expose a writer matrix")
        attn = layers[layer].attn if hasattr(layers[layer], "attn") else layers[layer].self_attn
        if model_name == "gpt2":
            weight = attn.c_proj.weight.view(attn.num_heads, attn.head_dim, attn.embed_dim)
            return weight[head].detach()
        weight = attn.o_proj.weight.view(attn.hidden_size, attn.num_heads, attn.head_dim)
        return weight[:, head, :].transpose(0, 1).detach()

    if node_name.startswith("m"):
        layer, role = _parse_mlp_name(node_name)
        if role == "in":
            raise ValueError(f"Reader node {node_name} does not expose a writer matrix")
        mlp = layers[layer].mlp
        if model_name == "gpt2":
            return mlp.c_proj.weight.detach()
        if hasattr(mlp, "down_proj"):
            return mlp.down_proj.weight.transpose(0, 1).detach()
        raise ValueError(f"Unsupported native MLP writer for {type(mlp).__name__}")

    raise ValueError(f"Unsupported native writer node: {node_name}")


def resolve_native_read_matrix(model: nn.Module, model_name: str, node_name: str) -> torch.Tensor:
    """Resolve the reader matrix for a native graph node."""
    transformer = _resolve_native_transformer(model)
    layers = _native_layers_module(transformer)
    config = transformer.config
    num_heads = getattr(config, "n_head", getattr(config, "num_attention_heads"))
    num_kv_heads = getattr(config, "num_key_value_heads", num_heads)

    if node_name == "resid_post":
        if not hasattr(model, "lm_head"):
            raise ValueError(f"Model {type(model).__name__} does not expose lm_head")
        return model.lm_head.weight.transpose(0, 1).detach()

    if node_name.startswith("a"):
        layer, head, qkv = _parse_attn_name(node_name)
        if qkv is None:
            raise ValueError(f"Writer node {node_name} does not expose a reader matrix")
        attn = layers[layer].attn if hasattr(layers[layer], "attn") else layers[layer].self_attn
        if model_name == "gpt2":
            weight = attn.c_attn.weight.view(attn.embed_dim, 3, attn.num_heads, attn.head_dim)
            qkv_idx = {"q": 0, "k": 1, "v": 2}[qkv]
            return weight[:, qkv_idx, head, :].detach()

        if qkv == "q":
            weight = attn.q_proj.weight.view(attn.num_heads, attn.head_dim, attn.hidden_size)
            return weight[head].transpose(0, 1).detach()

        kv_head = _native_head_group_index(num_heads, num_kv_heads, head)
        if qkv == "k":
            weight = attn.k_proj.weight.view(attn.num_key_value_heads, attn.head_dim, attn.hidden_size)
            return weight[kv_head].transpose(0, 1).detach()
        weight = attn.v_proj.weight.view(attn.num_key_value_heads, attn.head_dim, attn.hidden_size)
        return weight[kv_head].transpose(0, 1).detach()

    if node_name.startswith("m"):
        layer, role = _parse_mlp_name(node_name)
        if role == "out":
            raise ValueError(f"Writer node {node_name} does not expose a reader matrix")
        mlp = layers[layer].mlp
        if model_name == "gpt2":
            return mlp.c_fc.weight.detach()
        if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
            gate = mlp.gate_proj.weight.transpose(0, 1).detach()
            up = mlp.up_proj.weight.transpose(0, 1).detach()
            return torch.cat([gate, up], dim=1)
        raise ValueError(f"Unsupported native MLP reader for {type(mlp).__name__}")

    raise ValueError(f"Unsupported native reader node: {node_name}")


def build_read_edge_feature(
    write_matrix: torch.Tensor,
    read_matrix: torch.Tensor,
    *,
    sketch_side: int = OPERATOR_SKETCH_SIDE,
) -> torch.Tensor:
    """Build a flattened operator sketch for a writer->reader edge."""
    return flatten_operator_sketch(
        sketch_composed_operator(write_matrix, read_matrix, sketch_side=sketch_side)
    )


def build_read_edge_feature_from_projections(
    write_projected: torch.Tensor,
    read_projected: torch.Tensor,
) -> torch.Tensor:
    """Build a flattened operator sketch from cached writer and reader projections."""
    return flatten_operator_sketch(
        sketch_composed_operator_from_projections(write_projected, read_projected)
    )


def build_write_edge_feature(
    write_matrix: torch.Tensor,
    *,
    sketch_side: int = OPERATOR_SKETCH_SIDE,
) -> torch.Tensor:
    """Build a flattened operator sketch for a writer self-loop edge."""
    return flatten_operator_sketch(sketch_matrix(write_matrix, sketch_side=sketch_side))
