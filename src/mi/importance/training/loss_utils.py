"""The MIB loss formulation, shared by every adapter that has to match it.

Baseline adapters are only comparable if their KL term, sparsity term, and
mask initialization agree with mib-circuit-track's, so those live here rather
than in each adapter.
"""
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from edge_pruning.modeling.l0 import (
    cdf_stretched_concrete,
    LIMIT_LEFT,
    LIMIT_RIGHT,
)


def compute_kl_divergence(
    output_logits: torch.Tensor,
    target_logits: torch.Tensor,
) -> torch.Tensor:
    """Divergence of the masked model's logits from the clean model's.

    Both sides go through ``log_softmax`` and the result is averaged over the
    batch, following MIB's ``EPTrainer._kl_divergence()``.
    A model with a single output has no distribution to compare, so that case
    falls back to squared error.
    The two tensors must have the same shape, either ``[B, V]`` or
    ``[B, L, V]``.
    """
    if output_logits.shape[-1] == 1:
        return F.mse_loss(output_logits, target_logits)
    return F.kl_div(
        F.log_softmax(output_logits, dim=-1),
        F.log_softmax(target_logits, dim=-1),
        reduction="batchmean",
        log_target=True,
    )


def compute_model_sparsity(log_alpha: torch.Tensor) -> torch.Tensor:
    """Expected fraction of gates that are off, in ``[0, 1]``.

    This is the stretched-concrete CDF at zero, so it is a differentiable
    expectation over the gate distribution rather than a count of gates that
    happen to be closed.
    """
    p_zero = cdf_stretched_concrete(0.0, log_alpha)
    return p_zero.mean()


def scheduled_sparsity(
    step: int,
    start_value: float,
    target_value: float,
    warmup_steps: int,
    schedule_type: Literal["linear", "logarithmic"] = "linear",
) -> float:
    """Interpolate the sparsity target from ``start_value`` toward ``target_value``.

    Steps past ``warmup_steps`` clamp to the target, and a warmup of zero
    returns the target at every step.
    The logarithmic schedule interpolates in ``log(1 - sparsity)``, so it
    cannot represent a sparsity of exactly one and clamps immediately below.
    Raises ``ValueError`` on a negative warmup, or on an unknown schedule once
    the warmup is nonzero.
    """
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be >= 0")

    if schedule_type == "logarithmic":
        eps = 1e-7
        start_value = min(max(start_value, 0.0), 1.0 - eps)
        target_value = min(max(target_value, 0.0), 1.0 - eps)

    if warmup_steps == 0:
        return target_value

    step = min(step, warmup_steps)
    progress = step / warmup_steps

    if schedule_type == "linear":
        return start_value + (target_value - start_value) * progress
    elif schedule_type == "logarithmic":
        log_start = math.log1p(-start_value)
        log_target = math.log1p(-target_value)
        return 1.0 - math.exp(log_start + (log_target - log_start) * progress)

    raise ValueError(f"Unknown schedule_type: {schedule_type!r}")


def compute_init_log_alpha(mask_p: float = 0.9) -> float:
    """Invert the stretched-concrete gate so it opens with probability ``mask_p``."""
    p = (mask_p - LIMIT_LEFT) / (LIMIT_RIGHT - LIMIT_LEFT)
    return math.log(p / (1 - p))


class MIBLossAdapter(nn.Module):
    """Sparsity constraint as a Lagrangian dual, as in MIB's ``EPTrainer``.

    Each of the edge and node terms is ``lambda1 * (s - t) + lambda2 * (s - t)^2``
    in the sparsity ``s`` and its target ``t``.
    The multipliers are parameters like any other, but the optimizer ascends
    rather than descends them, which is what turns the penalty into a
    constraint.
    They therefore belong in a ``maximize=True`` parameter group; putting them
    in an ordinary one drives sparsity the wrong way.
    """

    def __init__(
        self,
        device: torch.device,
        disable_node_loss: bool = False,
        dtype: torch.dtype = torch.float32,
    ):
        """Allocate the multipliers, all starting at zero.

        With ``disable_node_loss`` the node multipliers become buffers rather
        than parameters, so they stay at zero and receive no gradient.
        """
        super().__init__()

        self.lambda1_edge = nn.Parameter(
            torch.tensor(0.0, device=device, dtype=dtype)
        )
        self.lambda2_edge = nn.Parameter(
            torch.tensor(0.0, device=device, dtype=dtype)
        )

        self.disable_node_loss = disable_node_loss
        if not disable_node_loss:
            self.lambda1_node = nn.Parameter(
                torch.tensor(0.0, device=device, dtype=dtype)
            )
            self.lambda2_node = nn.Parameter(
                torch.tensor(0.0, device=device, dtype=dtype)
            )
        else:
            self.register_buffer(
                "lambda1_node", torch.tensor(0.0, device=device, dtype=dtype)
            )
            self.register_buffer(
                "lambda2_node", torch.tensor(0.0, device=device, dtype=dtype)
            )

    def compute_sparsity_loss(
        self,
        model_sparsity: torch.Tensor,
        target_sparsity: float,
        lambda1: torch.Tensor,
        lambda2: torch.Tensor,
    ) -> torch.Tensor:
        diff = model_sparsity - target_sparsity
        return lambda1 * diff + lambda2 * (diff ** 2)

    def edge_regularization_params(self) -> list:
        return [self.lambda1_edge, self.lambda2_edge]

    def node_regularization_params(self) -> list:
        """Return the node multipliers, or nothing when node loss is disabled."""
        if self.disable_node_loss:
            return []
        return [self.lambda1_node, self.lambda2_node]

    def all_regularization_params(self) -> list:
        """Return every multiplier as one group.

        The graph learner predicts edge and node logits together, so there is
        nothing to gain from the separate edge and node groups that native
        edge pruning uses.
        """
        params = [self.lambda1_edge, self.lambda2_edge]
        if not self.disable_node_loss:
            params.extend([self.lambda1_node, self.lambda2_node])
        return params

    def forward(self, *args, **kwargs):
        """Always raises; call :meth:`compute_sparsity_loss` instead."""
        raise NotImplementedError("Use compute_sparsity_loss() directly")
