"""Differentiable edge masks for frozen auto-circuit models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from auto_circuit.prune import src_ablations
from auto_circuit.types import AblationType
from auto_circuit.utils.graph_utils import patch_mode
from auto_circuit.utils.patchable_model import PatchableModel
from torch import Tensor

from mi.graphs.from_auto_circuit import (
    CircuitGraphData,
    edge_labels_to_prune_scores,
)

MaskedForward = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class DifferentiableMaskBatch:
    """Clean logits and a masked forward function for one batch of inputs."""

    masked_forward: MaskedForward
    clean_logits: Tensor


def resolve_mask_parameter_names(
    patch_model: PatchableModel,
) -> dict[str, str]:
    """Map each destination module name to the full name of its patch mask parameter."""

    full_names = tuple(
        name
        for name, _ in patch_model.named_parameters()
        if name.endswith("patch_mask")
    )
    mapping: dict[str, str] = {}
    for destination in patch_model.dests:
        module_name = destination.module_name
        if module_name not in patch_model.patch_masks:
            continue
        matches = [
            name for name in full_names if name.endswith(f"{module_name}.patch_mask")
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Expected exactly one patch mask parameter for "
                f"{module_name!r}, got {matches}."
            )
        mapping[module_name] = matches[0]
    if not mapping:
        raise RuntimeError("PatchableModel has no patch mask parameters.")
    return mapping


def flatten_output_logits(logits: Tensor, *, output_slice: Any) -> Tensor:
    """Select logits with ``output_slice`` and flatten them to shape ``[N, V]``."""

    selected = logits[output_slice]
    if selected.ndim == 2:
        flattened = selected
    elif selected.ndim == 3:
        flattened = selected.reshape(-1, selected.shape[-1])
    else:
        raise ValueError(
            "PatchableModel output slice must produce [B, V] or [B, P, V], "
            f"got {tuple(selected.shape)}."
        )
    if flattened.shape[0] == 0 or flattened.shape[1] == 0:
        raise ValueError("PatchableModel output slice produced no prediction rows.")
    if not bool(torch.isfinite(flattened).all()):
        raise FloatingPointError("PatchableModel output logits are non-finite.")
    return flattened


def build_differentiable_mask_batch(
    *,
    patch_model: PatchableModel,
    graph_data: CircuitGraphData,
    clean_tokens: Tensor,
    corrupt_tokens: Tensor,
    ablation_type: AblationType = AblationType.RESAMPLE,
    output_slice: Any | None = None,
) -> DifferentiableMaskBatch:
    """Compute the clean logits and build a masked forward function for one batch.

    The masked forward function takes a keep mask with one value per edge of
    ``graph_data``. It ablates each edge in proportion to one minus its value,
    using activations computed from ``corrupt_tokens``.
    """

    if clean_tokens.ndim != 2 or corrupt_tokens.ndim != 2:
        raise ValueError("Clean and corrupted tokens must both have shape [B, L].")
    if clean_tokens.shape != corrupt_tokens.shape:
        raise ValueError("Clean and corrupted token batches must have the same shape.")
    if clean_tokens.device != corrupt_tokens.device:
        raise ValueError("Clean and corrupted token batches must share one device.")
    mask_parameter_names = resolve_mask_parameter_names(patch_model)
    selected_output_slice = (
        patch_model.out_slice if output_slice is None else output_slice
    )
    with torch.no_grad():
        patch_source_outputs = src_ablations(
            patch_model,
            corrupt_tokens,
            ablation_type,
        )
        clean_logits = flatten_output_logits(
            patch_model(clean_tokens),
            output_slice=selected_output_slice,
        ).detach()

    def masked_forward(keep_mask: Tensor) -> Tensor:
        if keep_mask.ndim != 1 or keep_mask.numel() != int(graph_data.num_edges):
            raise ValueError(
                f"Expected keep_mask of shape ({graph_data.num_edges},), "
                f"got {tuple(keep_mask.shape)}."
            )
        if keep_mask.device != clean_tokens.device:
            raise ValueError(
                "keep_mask and the token batches must be on the same device."
            )
        if not keep_mask.is_floating_point():
            raise TypeError("keep_mask must be floating point.")
        mask_dtypes = {mask.dtype for mask in patch_model.patch_masks.values()}
        if len(mask_dtypes) != 1:
            raise RuntimeError("PatchableModel patch masks do not share one dtype.")
        ablation_mask = (1.0 - keep_mask).to(dtype=mask_dtypes.pop())
        prune_scores = edge_labels_to_prune_scores(
            patch_model,
            graph_data,
            ablation_mask,
        )
        overrides = {
            mask_parameter_names[module_name]: mask
            for module_name, mask in prune_scores.items()
        }
        if set(overrides) != set(mask_parameter_names.values()):
            missing = sorted(set(mask_parameter_names.values()) - set(overrides))
            extra = sorted(set(overrides) - set(mask_parameter_names.values()))
            raise RuntimeError(
                "Edge mask does not match the patch mask parameters: "
                f"missing={missing}, extra={extra}."
            )
        with patch_mode(patch_model, patch_source_outputs):
            logits = torch.func.functional_call(
                patch_model,
                overrides,
                (clean_tokens,),
            )
        return flatten_output_logits(logits, output_slice=selected_output_slice)

    return DifferentiableMaskBatch(
        masked_forward=masked_forward,
        clean_logits=clean_logits,
    )
