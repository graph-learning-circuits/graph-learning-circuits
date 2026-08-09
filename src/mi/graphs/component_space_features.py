"""Activations and gradients in each component's own space, not the residual's.

Reading every node at residual width discards the distinction between what a
component writes and what its reader consumes, which is exactly what the
edge-lift needs.
So each endpoint is read at its native hook: ``attn.hook_z`` for attention
writers, ``attn.hook_q``, ``attn.hook_k``, and ``attn.hook_v`` for attention
readers, ``mlp.hook_post`` and ``mlp.hook_pre`` for MLPs.
The input boundary and the output logit gradient both live in vocabulary
space.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, TypeAlias

import torch
from torch import Tensor

from eap.utils import tokenize_plus

from mi.graphs.from_auto_circuit import CircuitGraphData
from mi.graphs.operator_features import resolve_auto_write_matrix

if TYPE_CHECKING:
    from auto_circuit.utils.patchable_model import PatchableModel


_SRC_SUFFIX_TO_HOOK: dict[str, str] = {
    "attn.hook_result": "attn.hook_z",
    "hook_mlp_out": "mlp.hook_post",
}
_DST_SUFFIX_TO_HOOK: dict[str, str] = {
    "hook_q_input": "attn.hook_q",
    "hook_k_input": "attn.hook_k",
    "hook_v_input": "attn.hook_v",
    "hook_mlp_in": "mlp.hook_pre",
}


@dataclass(frozen=True)
class DenseComponentNodeState:
    """Dense per-position component state for one node."""

    values: Tensor


@dataclass(frozen=True)
class TokenPositionSourceState:
    """Exact sparse input-boundary state without dense one-hot materialization."""

    token_ids: Tensor
    attention_mask: Tensor
    vocab_size: int
    pos_size: int


ComponentNodeState: TypeAlias = DenseComponentNodeState | TokenPositionSourceState


def logit_diff(
    clean_logits: Tensor,
    corrupt_logits: Tensor,
    input_lengths: Tensor,
    labels: Tensor,
    *,
    loss: bool,
) -> Tensor:
    """Lazily dispatch to the MIB metric while keeping it injectable."""
    from MIB_circuit_track.metrics import logit_diff as _logit_diff

    return _logit_diff(clean_logits, corrupt_logits, input_lengths, labels, loss=loss)


def _mib_logit_diff_loss(
    logits: Tensor,
    input_lengths: Tensor,
    labels: Tensor,
) -> Tensor:
    return logit_diff(logits, logits, input_lengths, labels, loss=True)


@dataclass
class ComponentEdgeFeatures:
    """Per-node activations and gradients, keeping the position axis intact.

    Every list is indexed by PyG node index, from ``graph_data.node_to_idx``.
    Ordinary nodes hold dense ``[batch, position, feature_dim]`` tensors in
    each of the clean, corrupt, and gradient roles.
    The input boundary is the exception: its clean and corrupt states are
    sparse token-position coefficients, since a dense one-hot over the
    vocabulary would be far larger and carry no more information.
    Its gradient is dense in that same coefficient space.
    """

    clean_by_node: list[ComponentNodeState | None]
    corrupt_by_node: list[ComponentNodeState | None]
    grad_by_node: list[DenseComponentNodeState | None]
    position_mask: Tensor


def _prepare_batch(model, batch: Any, device: torch.device):
    """Normalize supported batch formats to token tensors."""
    if isinstance(batch, (tuple, list)):
        clean, corrupted = batch[0], batch[1]
    else:
        clean, corrupted = batch.clean, batch.corrupt

    if isinstance(clean, Tensor):
        clean_tokens = clean.to(device)
        corrupt_tokens = corrupted.to(device)
        pad_token_id = getattr(model.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            attention_mask = torch.ones_like(
                clean_tokens, dtype=torch.long, device=device
            )
        else:
            attention_mask = (clean_tokens != pad_token_id).long()
    else:
        clean_tokens, attention_mask, _, _ = tokenize_plus(model, clean)
        corrupt_tokens, _, _, _ = tokenize_plus(model, corrupted)
        clean_tokens = clean_tokens.to(device)
        corrupt_tokens = corrupt_tokens.to(device)
        attention_mask = attention_mask.to(device)

    if clean_tokens.ndim == 1:
        clean_tokens = clean_tokens.unsqueeze(0)
    if corrupt_tokens.ndim == 1:
        corrupt_tokens = corrupt_tokens.unsqueeze(0)
    if attention_mask.ndim == 1:
        attention_mask = attention_mask.unsqueeze(0)
    if clean_tokens.ndim != 2 or corrupt_tokens.ndim != 2 or attention_mask.ndim != 2:
        raise ValueError(
            "Expected token and attention-mask tensors with shape [batch, position] "
            f"after normalization, got clean={tuple(clean_tokens.shape)}, "
            f"corrupt={tuple(corrupt_tokens.shape)}, mask={tuple(attention_mask.shape)}."
        )

    return clean_tokens, corrupt_tokens, attention_mask, clean_tokens.shape[0]


def _input_boundary_features(
    tokens: Tensor,
    attention_mask: Tensor,
    *,
    vocab_size: int,
    pos_size: int = 0,
) -> TokenPositionSourceState:
    """Return exact sparse input-boundary coefficients for ``embed || pos``."""
    return TokenPositionSourceState(
        token_ids=tokens.detach().to(device="cpu", dtype=torch.long),
        attention_mask=attention_mask.detach().to(device="cpu", dtype=torch.long),
        vocab_size=int(vocab_size),
        pos_size=int(max(pos_size, 0)),
    )


def _component_hook_name(module_name: str, suffix_to_hook: dict[str, str]) -> str:
    """Resolve one auto-circuit module name to its component-space hook."""
    module_parts = module_name.split(".")
    if len(module_parts) < 3:
        raise ValueError(f"Unsupported component module name {module_name!r}.")
    suffix = ".".join(module_parts[2:])
    try:
        hook_suffix = suffix_to_hook[suffix]
    except KeyError as exc:
        raise ValueError(f"Unsupported component module suffix {suffix!r}.") from exc
    return f"{module_parts[0]}.{module_parts[1]}.{hook_suffix}"


def _align_logits_to_targets(
    logits: Tensor,
    attention_mask: Tensor,
    targets: Tensor | list[Tensor],
) -> Tensor:
    """Align model outputs to benchmark target shapes."""
    if isinstance(targets, Tensor):
        if logits.ndim >= 3 and targets.ndim >= 2 and targets.shape[1] == logits.shape[1] - 1:
            return logits[:, 1:]
        if logits.ndim >= 3:
            input_lengths = (attention_mask.sum(dim=1) - 1).to(device=logits.device)
            batch_idx = torch.arange(logits.shape[0], device=logits.device)
            return logits[batch_idx, input_lengths]
        return logits

    if targets and logits.ndim >= 3:
        first_target = targets[0]
        if first_target.ndim >= 1 and first_target.shape[0] == logits.shape[1] - 1:
            return logits[:, 1:]
        input_lengths = (attention_mask.sum(dim=1) - 1).to(device=logits.device)
        batch_idx = torch.arange(logits.shape[0], device=logits.device)
        return logits[batch_idx, input_lengths]
    return logits


def _answer_diff_loss(logits: Tensor, attention_mask: Tensor, batch: Any) -> Tensor:
    """Batch-mean answer-difference loss used for gradient extraction."""
    if hasattr(batch, "answers") and hasattr(batch, "wrong_answers"):
        answers = batch.answers
        aligned_logits = _align_logits_to_targets(logits, attention_mask, answers)
        if isinstance(answers, Tensor) and not torch.is_floating_point(answers):
            indexed_answers = answers.to(device=logits.device, dtype=torch.long)
            squeezed = indexed_answers.squeeze(dim=-1)
            if squeezed.shape == aligned_logits.shape:
                answer_targets = squeezed.to(dtype=logits.dtype)
            else:
                answer_targets = torch.nn.functional.one_hot(
                    squeezed,
                    num_classes=aligned_logits.shape[-1],
                ).to(dtype=logits.dtype)
            log_probs = torch.nn.functional.log_softmax(aligned_logits, dim=-1)
            return torch.nn.functional.kl_div(
                log_probs,
                answer_targets,
                reduction="batchmean",
                log_target=False,
            )
        if isinstance(answers, list) and answers and not torch.is_floating_point(answers[0]):
            indexed_answers = [
                answer.to(device=logits.device, dtype=torch.long)
                for answer in answers
            ]
            answer_targets = torch.nn.functional.one_hot(
                torch.stack([answer.squeeze(dim=-1) for answer in indexed_answers], dim=0),
                num_classes=aligned_logits.shape[-1],
            ).to(dtype=logits.dtype)
            log_probs = torch.nn.functional.log_softmax(aligned_logits, dim=-1)
            return torch.nn.functional.kl_div(
                log_probs,
                answer_targets,
                reduction="batchmean",
                log_target=False,
            )

        if isinstance(answers, Tensor):
            answer_targets = answers.to(device=logits.device, dtype=logits.dtype)
        else:
            answer_targets = torch.stack(
                [answer.to(device=logits.device, dtype=logits.dtype) for answer in answers],
                dim=0,
            )
        return torch.nn.functional.l1_loss(aligned_logits, answer_targets)

    labels = torch.as_tensor(batch[2], device=logits.device, dtype=torch.long)
    input_lengths = attention_mask.sum(dim=1).to(device=logits.device)
    return _mib_logit_diff_loss(logits, input_lengths, labels)


def _unpack_hook_tensor(
    tensor: Tensor,
    hook=None,
    *,
    node_idx: int,
    out: list[DenseComponentNodeState | None],
    head_idx: int | None = None,
    attention_mask: Tensor | None = None,
) -> None:
    """Preserve the full position axis and scatter by graph node index."""
    del hook
    del attention_mask
    unpacked = tensor.detach().to(dtype=torch.float32)
    if unpacked.ndim == 4:
        if head_idx is None:
            raise ValueError(
                "Head-indexed component tensors require head_idx to be specified; "
                f"got shape {tuple(unpacked.shape)} for node {node_idx}."
            )
        unpacked = unpacked[:, :, head_idx, :]
    elif unpacked.ndim == 3:
        pass
    elif unpacked.ndim == 2:
        unpacked = unpacked.unsqueeze(1)
    else:
        raise ValueError(
            "Unsupported component tensor rank for raw extraction: "
            f"shape {tuple(unpacked.shape)}."
        )
    out[node_idx] = DenseComponentNodeState(values=unpacked.to(device="cpu"))


def _unpack_input_boundary_grad(
    tensor: Tensor,
    hook=None,
    *,
    node_idx: int,
    out: list[DenseComponentNodeState | None],
    write_matrix: Tensor,
) -> None:
    """Project residual-stream input gradients into token-position coefficient space."""
    del hook
    unpacked = tensor.detach().to(dtype=torch.float32)
    if unpacked.ndim == 2:
        unpacked = unpacked.unsqueeze(1)
    if unpacked.ndim != 3:
        raise ValueError(
            "Input-boundary gradients require shape [batch, position, residual_dim], "
            f"got {tuple(unpacked.shape)}."
        )
    projection = write_matrix.detach().to(device=unpacked.device, dtype=unpacked.dtype)
    if int(unpacked.shape[-1]) != int(projection.shape[1]):
        raise ValueError(
            "Input-boundary gradient width does not match the input write matrix: "
            f"gradient={int(unpacked.shape[-1])} write={tuple(projection.shape)}."
        )
    values = torch.einsum("bps,ds->bpd", unpacked, projection)
    out[node_idx] = DenseComponentNodeState(values=values.to(device="cpu"))


def extract_component_features(
    patch_model: "PatchableModel",
    graph_data: CircuitGraphData,
    batch,
) -> ComponentEdgeFeatures:
    """Extract one batch of component-space source activations and gradients."""
    model = patch_model.wrapped_model
    device = next(model.parameters()).device
    d_vocab = int(model.cfg.d_vocab)

    clean_by_node: list[ComponentNodeState | None] = [None] * graph_data.num_nodes
    corrupt_by_node: list[ComponentNodeState | None] = [None] * graph_data.num_nodes
    grad_by_node: list[DenseComponentNodeState | None] = [None] * graph_data.num_nodes

    fwd_clean_hooks: list[tuple[str, Callable]] = []
    fwd_corrupt_hooks: list[tuple[str, Callable]] = []
    bwd_hooks: list[tuple[str, Callable]] = []
    input_node_idx: int | None = None
    input_node: Any | None = None
    input_write_matrix: Tensor | None = None
    output_node_idx: int | None = None

    clean_tokens, corrupt_tokens, attention_mask, _ = _prepare_batch(model, batch, device)

    for node in graph_data.src_nodes:
        node_idx = graph_data.node_to_idx[(node.module_name, node.head_idx)]
        if node.weight == "embed.W_E":
            input_node_idx = node_idx
            input_node = node
            continue

        hook_name = _component_hook_name(node.module_name, _SRC_SUFFIX_TO_HOOK)
        fwd_clean_hooks.append(
            (
                hook_name,
                partial(
                    _unpack_hook_tensor,
                    node_idx=node_idx,
                    out=clean_by_node,
                    head_idx=node.head_idx,
                    attention_mask=attention_mask,
                ),
            )
        )
        fwd_corrupt_hooks.append(
            (
                hook_name,
                partial(
                    _unpack_hook_tensor,
                    node_idx=node_idx,
                    out=corrupt_by_node,
                    head_idx=node.head_idx,
                    attention_mask=attention_mask,
                ),
            )
        )
        bwd_hooks.append(
            (
                hook_name,
                partial(
                    _unpack_hook_tensor,
                    node_idx=node_idx,
                    out=grad_by_node,
                    head_idx=node.head_idx,
                    attention_mask=attention_mask,
                ),
            )
        )

    for node in graph_data.dest_nodes:
        node_idx = graph_data.node_to_idx[(node.module_name, node.head_idx)]
        if node.weight == "unembed.W_U":
            output_node_idx = node_idx
            continue

        hook_name = _component_hook_name(node.module_name, _DST_SUFFIX_TO_HOOK)
        fwd_clean_hooks.append(
            (
                hook_name,
                partial(
                    _unpack_hook_tensor,
                    node_idx=node_idx,
                    out=clean_by_node,
                    head_idx=node.head_idx,
                    attention_mask=attention_mask,
                ),
            )
        )
        fwd_corrupt_hooks.append(
            (
                hook_name,
                partial(
                    _unpack_hook_tensor,
                    node_idx=node_idx,
                    out=corrupt_by_node,
                    head_idx=node.head_idx,
                    attention_mask=attention_mask,
                ),
            )
        )
        bwd_hooks.append(
            (
                hook_name,
                partial(
                    _unpack_hook_tensor,
                    node_idx=node_idx,
                    out=grad_by_node,
                    head_idx=node.head_idx,
                    attention_mask=attention_mask,
                ),
            )
        )

    if input_node_idx is not None:
        input_write_matrix = resolve_auto_write_matrix(patch_model, input_node)
        input_dim = int(input_write_matrix.shape[0])
        pos_dim = max(input_dim - d_vocab, 0)
        clean_by_node[input_node_idx] = _input_boundary_features(
            clean_tokens,
            attention_mask,
            vocab_size=d_vocab,
            pos_size=pos_dim,
        )
        corrupt_by_node[input_node_idx] = _input_boundary_features(
            corrupt_tokens,
            attention_mask,
            vocab_size=d_vocab,
            pos_size=pos_dim,
        )
        bwd_hooks.append(
            (
                input_node.module_name,
                partial(
                    _unpack_input_boundary_grad,
                    node_idx=input_node_idx,
                    out=grad_by_node,
                    write_matrix=input_write_matrix,
                ),
            )
        )

    with torch.inference_mode():
        with model.hooks(fwd_hooks=fwd_clean_hooks):
            clean_probe_logits = patch_model(clean_tokens, attention_mask=attention_mask)
        with model.hooks(fwd_hooks=fwd_corrupt_hooks):
            corrupt_probe_logits = patch_model(corrupt_tokens, attention_mask=attention_mask)

    if output_node_idx is not None:
        _unpack_hook_tensor(
            clean_probe_logits,
            node_idx=output_node_idx,
            out=clean_by_node,
            attention_mask=attention_mask,
        )
        _unpack_hook_tensor(
            corrupt_probe_logits,
            node_idx=output_node_idx,
            out=corrupt_by_node,
            attention_mask=attention_mask,
        )

    patch_model.zero_grad(set_to_none=True)
    with model.hooks(bwd_hooks=bwd_hooks):
        clean_logits = patch_model(clean_tokens, attention_mask=attention_mask)
        clean_logits.retain_grad()
        loss = _answer_diff_loss(clean_logits, attention_mask, batch)
        loss.backward()

    if output_node_idx is not None:
        _unpack_hook_tensor(
            clean_logits.grad,
            node_idx=output_node_idx,
            out=grad_by_node,
            attention_mask=attention_mask,
        )

    return ComponentEdgeFeatures(
        clean_by_node=clean_by_node,
        corrupt_by_node=corrupt_by_node,
        grad_by_node=grad_by_node,
        position_mask=attention_mask.detach().to(device="cpu", dtype=torch.bool),
    )


__all__ = [
    "ComponentEdgeFeatures",
    "ComponentNodeState",
    "DenseComponentNodeState",
    "TokenPositionSourceState",
    "extract_component_features",
]
