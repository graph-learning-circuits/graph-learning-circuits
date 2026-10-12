"""Deep Sets pooling over token positions and support examples.

A context is one support example at one token position.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn


class DeepSetsPool(nn.Module):
    """Deep Sets pooling over the set axis of a ``[B, S, D]`` tensor."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.phi = nn.Linear(feature_dim, feature_dim)
        self.rho = nn.Linear(feature_dim, feature_dim)

    def forward(
        self,
        values: Tensor,
        *,
        mask: Tensor | None = None,
        reduce: str = "mean",
    ) -> Tensor:
        """Return ``rho(reduce(phi(values)))`` over the set axis, ignoring masked entries."""
        if values.ndim != 3:
            raise ValueError(
                "DeepSetsPool expects values with shape [B, S, D], "
                f"got {tuple(values.shape)}."
            )
        if mask is not None:
            if mask.ndim != 2 or tuple(mask.shape) != tuple(values.shape[:2]):
                raise ValueError(
                    "DeepSetsPool mask must have shape [B, S], "
                    f"got {tuple(mask.shape)} for values {tuple(values.shape)}."
                )
            broadcast_mask = mask.to(
                device=values.device,
                dtype=torch.bool,
            ).unsqueeze(-1)
            safe_values = torch.where(broadcast_mask, values, torch.zeros_like(values))
            transformed = self.phi(safe_values)
            mask_weights = broadcast_mask.to(dtype=transformed.dtype)
            transformed = transformed * mask_weights
            pooled = transformed.sum(dim=1)
            if reduce == "mean":
                denom = mask_weights.sum(dim=1).clamp_min_(1.0)
                pooled = pooled / denom
            elif reduce != "sum":
                raise ValueError(
                    f"Unsupported reduce {reduce!r}. Expected 'mean' or 'sum'."
                )
        else:
            transformed = self.phi(values)
            if reduce == "mean":
                pooled = transformed.mean(dim=1)
            elif reduce == "sum":
                pooled = transformed.sum(dim=1)
            else:
                raise ValueError(
                    f"Unsupported reduce {reduce!r}. Expected 'mean' or 'sum'."
                )
        return self.rho(pooled)


EncodeContextIndexBatch = Callable[[Tensor], tuple[Tensor, Sequence[Tensor]]]


@dataclass(frozen=True)
class PromptPoolDeepSetsReducer:
    """Deep Sets pooling over positions, then over support examples."""

    position_pool: DeepSetsPool
    support_pool: DeepSetsPool

    def pool_graph_slice_states(
        self,
        slice_states: Tensor,
        *,
        position_mask: Tensor | None,
        reduce: str,
    ) -> Tensor:
        """Pool node states over positions, then over support examples.

        For states of shape ``[B, N, D]``, the function pools over support examples only.
        """
        if slice_states.ndim == 3:
            support_inputs = slice_states.permute(1, 0, 2)
            support_mask = slice_states.new_ones(
                (support_inputs.shape[0], support_inputs.shape[1]),
                dtype=torch.bool,
            )
            return self.support_pool(
                support_inputs,
                mask=support_mask,
                reduce=reduce,
            )
        if slice_states.ndim != 4:
            raise ValueError(
                "Expected states of shape [B, N, D] or [B, P, N, D], "
                f"got {tuple(slice_states.shape)}."
            )
        if position_mask is None:
            raise ValueError(
                "position_mask is required for states of shape [B, P, N, D]."
            )
        if position_mask.ndim != 2 or tuple(position_mask.shape) != tuple(
            slice_states.shape[:2]
        ):
            raise ValueError(
                "position_mask must have shape [B, P] for states of shape [B, P, N, D], "
                f"got {tuple(position_mask.shape)} for {tuple(slice_states.shape)}."
            )
        batch_size, num_positions, num_nodes, hidden_dim = slice_states.shape
        resolved_position_mask = position_mask.to(
            device=slice_states.device, dtype=torch.bool
        )
        position_inputs = slice_states.permute(0, 2, 1, 3).reshape(
            batch_size * num_nodes,
            num_positions,
            hidden_dim,
        )
        expanded_position_mask = resolved_position_mask.unsqueeze(1).expand(
            batch_size,
            num_nodes,
            num_positions,
        )
        position_outputs = self.position_pool(
            position_inputs,
            mask=expanded_position_mask.reshape(batch_size * num_nodes, num_positions),
            reduce=reduce,
        ).reshape(batch_size, num_nodes, hidden_dim)
        support_inputs = position_outputs.permute(1, 0, 2)
        support_mask = (
            resolved_position_mask.any(dim=1).unsqueeze(0).expand(num_nodes, batch_size)
        )
        return self.support_pool(
            support_inputs,
            mask=support_mask,
            reduce=reduce,
        )

    def stream_context_indices(
        self,
        *,
        position_mask: Tensor,
        encode_context_indices: EncodeContextIndexBatch,
        chunk_size: int,
        target_device: torch.device | str,
        reduce: str,
        num_nodes: int,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode the valid contexts in chunks and pool them without keeping all states."""
        if reduce not in {"mean", "sum"}:
            raise ValueError(
                f"Unsupported reduce {reduce!r}. Expected 'mean' or 'sum'."
            )
        if position_mask.ndim != 2:
            raise ValueError(
                "position_mask must have shape [B, P], "
                f"got {tuple(position_mask.shape)}."
            )
        target = torch.device(target_device)
        batch_size, num_positions = map(int, position_mask.shape)
        mask = position_mask.detach().to(device="cpu", dtype=torch.bool)
        flat_mask = mask.reshape(batch_size * num_positions)
        valid_indices = flat_mask.nonzero(as_tuple=False).flatten()
        hidden_dim = int(self.position_pool.phi.out_features)
        support_phi_sums: Tensor | None = None
        support_count = 0
        current_example_index: int | None = None
        current_position_phi_sum: Tensor | None = None
        current_position_count = 0

        def _finalize_current_example() -> None:
            nonlocal current_example_index
            nonlocal current_position_phi_sum
            nonlocal current_position_count
            nonlocal support_phi_sums
            nonlocal support_count
            if current_example_index is None or current_position_phi_sum is None:
                return
            if reduce == "mean":
                position_pooled = current_position_phi_sum / max(
                    current_position_count, 1
                )
            else:
                position_pooled = current_position_phi_sum
            position_output = self.position_pool.rho(position_pooled)
            support_phi = self.support_pool.phi(position_output)
            if support_phi_sums is None:
                support_phi_sums = support_phi
            else:
                support_phi_sums = support_phi_sums + support_phi
            support_count += 1
            current_example_index = None
            current_position_phi_sum = None
            current_position_count = 0

        resolved_chunk_size = max(1, int(chunk_size))
        aggregated_outputs: list[Tensor] = []
        for start in range(0, int(valid_indices.numel()), resolved_chunk_size):
            end = min(start + resolved_chunk_size, int(valid_indices.numel()))
            chunk_contexts = int(end - start)
            context_indices = valid_indices[start:end]
            chunk_hidden, auxiliary_outputs = encode_context_indices(context_indices)
            aggregated_outputs.extend(auxiliary_outputs)
            chunk_examples = torch.div(
                context_indices,
                num_positions,
                rounding_mode="floor",
            )
            position_phi = self.position_pool.phi(chunk_hidden)
            chunk_example_ids = chunk_examples.tolist()
            group_start = 0
            while group_start < chunk_contexts:
                example_index = int(chunk_example_ids[group_start])
                group_end = group_start + 1
                while (
                    group_end < chunk_contexts
                    and int(chunk_example_ids[group_end]) == example_index
                ):
                    group_end += 1
                if (
                    current_example_index is not None
                    and current_example_index != example_index
                ):
                    _finalize_current_example()
                if current_example_index is None:
                    current_example_index = example_index
                group_phi_sum = position_phi[group_start:group_end].sum(dim=0)
                if current_position_phi_sum is None:
                    current_position_phi_sum = group_phi_sum
                else:
                    current_position_phi_sum = current_position_phi_sum + group_phi_sum
                current_position_count += int(group_end - group_start)
                group_start = group_end
        _finalize_current_example()
        if support_phi_sums is None:
            support_parameter = next(self.support_pool.parameters())
            support_phi_sums = torch.zeros(
                (int(num_nodes), hidden_dim),
                dtype=support_parameter.dtype,
                device=target,
            )
        if reduce == "mean":
            support_phi_sums = support_phi_sums / max(support_count, 1)
        pooled_hidden = self.support_pool.rho(support_phi_sums)
        return pooled_hidden, aggregated_outputs
