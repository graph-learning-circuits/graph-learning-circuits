"""Shared Deep Sets reducers for prompt-pool graph states."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from mi.utils.memory_profile import profile_mark, profiled_stage


class DeepSetsPool(nn.Module):
    """Deep Sets pooler over one explicit set axis."""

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
        """Pool one set of vectors with a learnable permutation-invariant map."""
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
                raise ValueError(f"Unsupported dense prompt-pool reduction {reduce!r}.")
        else:
            transformed = self.phi(values)
            if reduce == "mean":
                pooled = transformed.mean(dim=1)
            elif reduce == "sum":
                pooled = transformed.sum(dim=1)
            else:
                raise ValueError(f"Unsupported dense prompt-pool reduction {reduce!r}.")
        return self.rho(pooled)


EncodeContextBatch = Callable[[Tensor], tuple[Tensor, Sequence[Tensor]]]
EncodeContextIndexBatch = Callable[[Tensor], tuple[Tensor, Sequence[Tensor]]]


@dataclass(frozen=True)
class PromptPoolDeepSetsReducer:
    """Nested Deep Sets reducer over positions and support examples."""

    position_pool: DeepSetsPool
    support_pool: DeepSetsPool

    def pool_graph_slice_states(
        self,
        slice_states: Tensor,
        *,
        position_mask: Tensor | None,
        reduce: str,
    ) -> Tensor:
        """Pool graph-conditioned states over positions and support examples."""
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
                "Expected graph slice states with shape [B, N, D] or [B, P, N, D], "
                f"got {tuple(slice_states.shape)}."
            )
        if position_mask is None:
            raise ValueError("Explicit position_mask is required for [B, P, N, D] graph slice states.")
        if position_mask.ndim != 2 or tuple(position_mask.shape) != tuple(slice_states.shape[:2]):
            raise ValueError(
                "position_mask must have shape [B, P] for graph slice states [B, P, N, D], "
                f"got {tuple(position_mask.shape)} for {tuple(slice_states.shape)}."
            )
        batch_size, num_positions, num_nodes, hidden_dim = slice_states.shape
        resolved_position_mask = position_mask.to(device=slice_states.device, dtype=torch.bool)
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
        support_mask = resolved_position_mask.any(dim=1).unsqueeze(0).expand(num_nodes, batch_size)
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
        stage_prefix: str = "prompt_pool deepsets streamed eval",
        plan_fields: dict[str, object] | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode valid context indices and pool without materializing all states."""
        if reduce not in {"mean", "sum"}:
            raise ValueError(f"Unsupported dense prompt-pool reduction {reduce!r}.")
        if position_mask.ndim != 2:
            raise ValueError(
                "position_mask must have shape [B, P] for streamed context indices, "
                f"got {tuple(position_mask.shape)}."
            )
        target = torch.device(target_device)
        batch_size, num_positions = map(int, position_mask.shape)
        with profiled_stage(
            f"{stage_prefix} prepare indices",
            position_mask,
            fields={
                "batch_size": batch_size,
                "num_positions": num_positions,
                "num_nodes": int(num_nodes),
            },
        ):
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
                position_pooled = current_position_phi_sum / max(current_position_count, 1)
            else:
                position_pooled = current_position_phi_sum
            with profiled_stage(
                f"{stage_prefix} position rho",
                position_pooled,
                fields={
                    "example_index": current_example_index,
                    "valid_positions": current_position_count,
                    "num_nodes": int(num_nodes),
                    "hidden_channels": hidden_dim,
                },
            ):
                position_output = self.position_pool.rho(position_pooled)
            with profiled_stage(
                f"{stage_prefix} accumulate support",
                position_output,
                fields={
                    "example_index": current_example_index,
                    "support_examples_so_far": support_count + 1,
                    "num_nodes": int(num_nodes),
                    "hidden_channels": hidden_dim,
                },
            ):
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
        mark_fields = {
            "valid_contexts": int(valid_indices.numel()),
            "total_contexts": int(batch_size * num_positions),
            "num_nodes": int(num_nodes),
            "chunk_size": resolved_chunk_size,
        }
        if plan_fields is not None:
            mark_fields.update(plan_fields)
        profile_mark(f"{stage_prefix} plan", flat_mask, **mark_fields)
        aggregated_outputs: list[Tensor] = []
        for chunk_index, start in enumerate(range(0, int(valid_indices.numel()), resolved_chunk_size)):
            end = min(start + resolved_chunk_size, int(valid_indices.numel()))
            chunk_contexts = int(end - start)
            context_indices = valid_indices[start:end]
            with profiled_stage(
                f"{stage_prefix} encode chunk",
                context_indices,
                fields={
                    "chunk_index": chunk_index,
                    "start": start,
                    "end": end,
                    "chunk_contexts": chunk_contexts,
                    "num_nodes": int(num_nodes),
                },
            ):
                chunk_hidden, auxiliary_outputs = encode_context_indices(context_indices)
            aggregated_outputs.extend(auxiliary_outputs)
            chunk_examples = torch.div(
                context_indices,
                num_positions,
                rounding_mode="floor",
            )
            with profiled_stage(
                f"{stage_prefix} accumulate positions",
                chunk_hidden,
                fields={
                    "chunk_index": chunk_index,
                    "chunk_contexts": chunk_contexts,
                },
            ):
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
        with profiled_stage(
            f"{stage_prefix} support rho",
            support_phi_sums,
            fields={
                "num_nodes": int(num_nodes),
                "support_examples": support_count,
            },
        ):
            pooled_hidden = self.support_pool.rho(support_phi_sums)
        return pooled_hidden, aggregated_outputs

    def stream_4d_contexts(
        self,
        context_features: Tensor,
        *,
        position_mask: Tensor,
        encode_contexts: EncodeContextBatch,
        chunk_size: int,
        target_device: torch.device | str,
        reduce: str,
        stage_prefix: str = "prompt_pool deepsets streamed eval",
        plan_fields: dict[str, object] | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Encode and pool a 4D prompt pool without materializing all states."""
        if reduce not in {"mean", "sum"}:
            raise ValueError(f"Unsupported dense prompt-pool reduction {reduce!r}.")
        if context_features.ndim != 4:
            raise ValueError(
                "Expected context_features with shape [B, P, N, D], "
                f"got {tuple(context_features.shape)}."
            )
        batch_size, num_positions, num_nodes, input_dim = map(int, context_features.shape)
        if position_mask.ndim != 2 or tuple(position_mask.shape) != (batch_size, num_positions):
            raise ValueError(
                "position_mask must have shape [B, P] for context_features [B, P, N, D], "
                f"got {tuple(position_mask.shape)} for {tuple(context_features.shape)}."
            )
        target = torch.device(target_device)
        with profiled_stage(
            f"{stage_prefix} prepare 4d",
            context_features,
            position_mask,
            fields={
                "batch_size": batch_size,
                "num_positions": num_positions,
                "num_nodes": num_nodes,
                "input_dim": input_dim,
            },
        ):
            flat_context_features = context_features.reshape(
                batch_size * num_positions,
                num_nodes,
                input_dim,
            )
            feature_index_device = flat_context_features.device
        def _encode_context_indices(context_indices: Tensor) -> tuple[Tensor, Sequence[Tensor]]:
            with profiled_stage(
                f"{stage_prefix} select chunk",
                flat_context_features,
                context_indices,
                fields={
                    "chunk_contexts": int(context_indices.numel()),
                },
            ):
                context_chunk = flat_context_features.index_select(
                    0,
                    context_indices.to(device=feature_index_device),
                )
            return encode_contexts(context_chunk)

        return self.stream_context_indices(
            position_mask=position_mask,
            encode_context_indices=_encode_context_indices,
            chunk_size=chunk_size,
            target_device=target,
            reduce=reduce,
            num_nodes=num_nodes,
            stage_prefix=stage_prefix,
            plan_fields=plan_fields,
        )
