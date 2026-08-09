"""PyG PGExplainer adapted to a differentiably masked transformer circuit."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F
from torch_geometric.explain.algorithm import PGExplainer as _PyGPGExplainer


MaskedForward = Callable[[Tensor], Tensor]
KeepMaskFaithfulness = Callable[[Tensor], Tensor]
WeightedKeepMaskFaithfulness = tuple[int, KeepMaskFaithfulness]


@dataclass(frozen=True)
class CircuitLossMetrics:
    """Detached scalar diagnostics from one PGExplainer optimizer step."""

    loss: float
    faithfulness: float
    density_penalty: float
    entropy_penalty: float
    mean_density: float


def prediction_preservation_loss(
    masked_logits: Tensor,
    clean_logits: Tensor,
) -> Tensor:
    """Preserve clean predictions with KL or scalar-output MSE."""
    if masked_logits.shape != clean_logits.shape:
        raise ValueError(
            "masked and clean logits must have identical shapes, "
            f"got {tuple(masked_logits.shape)} and {tuple(clean_logits.shape)}."
        )
    if masked_logits.ndim != 2 or masked_logits.shape[0] == 0:
        raise ValueError(
            "masked and clean logits must be filtered non-empty [N, V] tensors, "
            f"got {tuple(masked_logits.shape)}."
        )
    if masked_logits.shape[1] == 0:
        raise ValueError("prediction-preservation loss requires output values.")
    if not masked_logits.is_floating_point() or not clean_logits.is_floating_point():
        raise TypeError("masked and clean logits must be floating point.")
    if masked_logits.device != clean_logits.device:
        raise ValueError(
            "masked and clean logits must be on the same device, "
            f"got {masked_logits.device} and {clean_logits.device}."
        )
    if not bool(torch.isfinite(masked_logits).all()) or not bool(
        torch.isfinite(clean_logits).all()
    ):
        raise ValueError("masked and clean logits must be finite.")
    if masked_logits.shape[1] == 1:
        return F.mse_loss(masked_logits, clean_logits)
    return F.kl_div(
        F.log_softmax(masked_logits, dim=-1),
        F.log_softmax(clean_logits, dim=-1),
        reduction="batchmean",
        log_target=True,
    )


class CircuitPGExplainer(_PyGPGExplainer):
    """PyG's PGExplainer, retargeted from a graph neural network onto a transformer.

    PyG explains a GNN by reading its node embeddings and masking its message
    passing, neither of which exists here.
    Both are replaced: edge features stand in for the embeddings, and an
    injected differentiable forward pass applies the mask.
    Everything else -- the concrete sampler, its temperature schedule, the
    scorer architecture, and the optimizer -- is PyG 2.6.1's.

    The size penalty is ``density_coefficient * mean(edge_mask)`` rather than a
    sum, so it does not grow with the graph and one coefficient can be shared
    across cases of different sizes.

    One instance is fitted per target case and explains only that case.
    """

    def __init__(
        self,
        epochs: int,
        *,
        density_coefficient: float,
        lr: float = 0.003,
        entropy_coefficient: float = 1.0,
        temperature: tuple[float, float] = (5.0, 2.0),
        sampling_bias: float = 0.01,
    ) -> None:
        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}.")
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError(f"lr must be finite and positive, got {lr}.")
        if not math.isfinite(density_coefficient) or density_coefficient < 0:
            raise ValueError(
                "density_coefficient must be finite and non-negative, "
                f"got {density_coefficient}."
            )
        if not math.isfinite(entropy_coefficient) or entropy_coefficient < 0:
            raise ValueError(
                "entropy_coefficient must be finite and non-negative, "
                f"got {entropy_coefficient}."
            )
        if len(temperature) != 2 or any(
            not math.isfinite(value) or value <= 0 for value in temperature
        ):
            raise ValueError(
                "temperature must contain two finite positive values, "
                f"got {temperature}."
            )
        if not math.isfinite(sampling_bias) or not 0 <= sampling_bias < 0.5:
            raise ValueError(
                "sampling_bias must satisfy 0 <= bias < 0.5, "
                f"got {sampling_bias}."
            )

        # Passing no coefficient overrides avoids PyG's class-level
        # ``coeffs.update(kwargs)`` mutation.  This instance owns its copy.
        super().__init__(epochs=epochs, lr=lr)
        self.coeffs = {
            "edge_density": float(density_coefficient),
            "edge_ent": float(entropy_coefficient),
            "temp": [float(temperature[0]), float(temperature[1])],
            "bias": float(sampling_bias),
        }

    def _get_inputs(  # type: ignore[override]
        self,
        edge_features: Tensor,
        edge_index: Tensor | None = None,
        index: int | None = None,
    ) -> Tensor:
        """Return one scorer input row per candidate circuit edge."""
        del edge_index, index
        if edge_features.ndim != 2:
            raise ValueError(
                "edge_features must have shape [E, D], "
                f"got {tuple(edge_features.shape)}."
            )
        if edge_features.shape[0] == 0 or edge_features.shape[1] == 0:
            raise ValueError(
                "edge_features must contain at least one edge and one feature, "
                f"got {tuple(edge_features.shape)}."
            )
        if not edge_features.is_floating_point():
            raise TypeError(
                "edge_features must be floating point, "
                f"got dtype {edge_features.dtype}."
            )
        return edge_features

    def edge_logits(self, edge_features: Tensor) -> Tensor:
        """Return deterministic pre-sigmoid logits in canonical edge order."""
        return self.mlp(self._get_inputs(edge_features)).view(-1)

    def _circuit_loss(
        self,
        faithfulness: Tensor,
        sampled_logits: Tensor,
    ) -> tuple[Tensor, CircuitLossMetrics]:
        """Add normalized PG size and entropy penalties to faithfulness."""
        if faithfulness.ndim != 0:
            raise ValueError(
                "faithfulness must be a scalar tensor, "
                f"got shape {tuple(faithfulness.shape)}."
            )
        if not bool(torch.isfinite(faithfulness)):
            raise FloatingPointError("PGExplainer faithfulness is non-finite.")

        edge_mask = sampled_logits.sigmoid()
        mean_density = edge_mask.mean()
        density_penalty = mean_density * self.coeffs["edge_density"]

        stable_mask = 0.99 * edge_mask + 0.005
        entropy = (
            -stable_mask * stable_mask.log()
            - (1.0 - stable_mask) * (1.0 - stable_mask).log()
        )
        entropy_penalty = entropy.mean() * self.coeffs["edge_ent"]
        loss = faithfulness + density_penalty + entropy_penalty
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("PGExplainer loss is non-finite.")

        metrics = CircuitLossMetrics(
            loss=float(loss.detach()),
            faithfulness=float(faithfulness.detach()),
            density_penalty=float(density_penalty.detach()),
            entropy_penalty=float(entropy_penalty.detach()),
            mean_density=float(mean_density.detach()),
        )
        return loss, metrics

    def fit_step(
        self,
        epoch: int,
        *,
        edge_features: Tensor,
        faithfulness_terms: Sequence[WeightedKeepMaskFaithfulness],
    ) -> CircuitLossMetrics:
        """Take one optimizer step against a single sampled keep mask.

        Faithfulness callables receive values in ``(0, 1)`` where one means
        keep the edge.
        auto-circuit's patch mask means the opposite, so an adapter over it
        must complement these values.

        All terms differentiate against the same sampled mask, taken one at a
        time; batching therefore trades memory against speed without changing
        the objective or the number of steps.
        """
        if not 0 <= epoch < self.epochs:
            raise ValueError(
                f"epoch must satisfy 0 <= epoch < {self.epochs}, got {epoch}."
            )
        if not faithfulness_terms:
            raise ValueError("faithfulness_terms must not be empty.")

        self.mlp.train()
        self.optimizer.zero_grad()

        temperature = self._get_temperature(epoch)
        logits = self.edge_logits(edge_features)
        sampled_logits = self._concrete_sample(logits, temperature)
        keep_mask = sampled_logits.sigmoid()

        weighted_value = torch.zeros((), device=keep_mask.device, dtype=keep_mask.dtype)
        weighted_mask_gradient = torch.zeros_like(keep_mask)
        total_weight = 0
        for term_index, (weight, evaluate) in enumerate(faithfulness_terms):
            if isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
                raise ValueError(
                    f"faithfulness term {term_index} weight must be a positive "
                    f"integer, got {weight!r}."
                )
            if not callable(evaluate):
                raise TypeError(
                    f"faithfulness term {term_index} evaluator must be callable."
                )
            term = evaluate(keep_mask)
            if not isinstance(term, Tensor):
                raise TypeError(
                    f"faithfulness term {term_index} evaluator must return a tensor."
                )
            if term.ndim != 0:
                raise ValueError(
                    f"faithfulness term {term_index} must be scalar, "
                    f"got shape {tuple(term.shape)}."
                )
            if not bool(torch.isfinite(term)):
                raise FloatingPointError(
                    f"faithfulness term {term_index} is non-finite."
                )
            if not term.requires_grad:
                raise ValueError(
                    f"faithfulness term {term_index} must remain differentiable "
                    "with respect to the sampled keep mask."
                )
            (mask_gradient,) = torch.autograd.grad(
                term,
                keep_mask,
                allow_unused=True,
            )
            if mask_gradient is None:
                raise ValueError(
                    f"faithfulness term {term_index} does not depend on the "
                    "sampled keep mask."
                )
            if not bool(torch.isfinite(mask_gradient).all()):
                raise FloatingPointError(
                    f"faithfulness term {term_index} has a non-finite mask "
                    "gradient."
                )
            weighted_value = weighted_value + weight * term.detach()
            weighted_mask_gradient = (
                weighted_mask_gradient + weight * mask_gradient.detach()
            )
            total_weight += weight

        mean_value = weighted_value / total_weight
        mean_mask_gradient = weighted_mask_gradient / total_weight
        gradient_carrier = (keep_mask * mean_mask_gradient).sum()
        faithfulness = mean_value + gradient_carrier - gradient_carrier.detach()
        loss, metrics = self._circuit_loss(
            faithfulness,
            sampled_logits,
        )

        parameters = tuple(self.mlp.parameters())
        gradients = torch.autograd.grad(loss, parameters)
        for parameter, gradient in zip(parameters, gradients):
            parameter.grad = gradient
        self.optimizer.step()
        self._curr_epoch = epoch
        return metrics

    def train(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
        """Disable PyG's GNN-specific training entrypoint."""
        del args, kwargs
        raise RuntimeError("Use fit_step() for circuit PGExplainer training.")

    def forward(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
        """Disable PyG's GNN-specific explanation entrypoint."""
        del args, kwargs
        raise RuntimeError("Use edge_scores() for circuit PGExplainer scoring.")

    @torch.no_grad()
    def edge_scores(self, edge_features: Tensor) -> Tensor:
        """Return the complete deterministic PG edge-probability vector."""
        if self._curr_epoch < self.epochs - 1:
            raise ValueError(
                "CircuitPGExplainer is not fully trained: "
                f"completed epoch {self._curr_epoch}, expected {self.epochs - 1}."
            )
        self.mlp.eval()
        scores = self.edge_logits(edge_features).sigmoid()
        if scores.ndim != 1 or scores.numel() != edge_features.shape[0]:
            raise RuntimeError(
                "PGExplainer produced an incomplete edge-score vector: "
                f"expected {edge_features.shape[0]}, got {tuple(scores.shape)}."
            )
        if not bool(torch.isfinite(scores).all()):
            raise FloatingPointError("PGExplainer edge scores are non-finite.")
        return scores
