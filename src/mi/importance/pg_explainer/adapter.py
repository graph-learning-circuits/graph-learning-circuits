"""PyG's PGExplainer adapted to edge masks on a transformer's computational graph."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.explain.algorithm import PGExplainer as _PyGPGExplainer

MaskedForward = Callable[[Tensor], Tensor]
KeepMaskFaithfulness = Callable[[Tensor], Tensor]
WeightedKeepMaskFaithfulness = tuple[int, KeepMaskFaithfulness]


@dataclass(frozen=True)
class CircuitLossMetrics:
    """Loss values from one PGExplainer optimizer step."""

    loss: float
    faithfulness: float
    density_penalty: float
    entropy_penalty: float
    mean_density: float


def prediction_preservation_loss(
    masked_logits: Tensor,
    clean_logits: Tensor,
) -> Tensor:
    """Return KL(clean || masked) over the output distributions, or the mean squared error for scalar outputs."""
    if masked_logits.shape != clean_logits.shape:
        raise ValueError(
            "Masked and clean logits must have identical shapes, "
            f"got {tuple(masked_logits.shape)} and {tuple(clean_logits.shape)}."
        )
    if masked_logits.ndim != 2 or masked_logits.shape[0] == 0:
        raise ValueError(
            "Masked and clean logits must be non-empty [N, V] tensors, "
            f"got {tuple(masked_logits.shape)}."
        )
    if masked_logits.shape[1] == 0:
        raise ValueError("The prediction preservation loss requires output values.")
    if not masked_logits.is_floating_point() or not clean_logits.is_floating_point():
        raise TypeError("Masked and clean logits must be floating point.")
    if masked_logits.device != clean_logits.device:
        raise ValueError(
            "Masked and clean logits must be on the same device, "
            f"got {masked_logits.device} and {clean_logits.device}."
        )
    if not bool(torch.isfinite(masked_logits).all()) or not bool(
        torch.isfinite(clean_logits).all()
    ):
        raise ValueError("Masked and clean logits must be finite.")
    if masked_logits.shape[1] == 1:
        return F.mse_loss(masked_logits, clean_logits)
    return F.kl_div(
        F.log_softmax(masked_logits, dim=-1),
        F.log_softmax(clean_logits, dim=-1),
        reduction="batchmean",
        log_target=True,
    )


class CircuitPGExplainer(_PyGPGExplainer):
    """PyG's PGExplainer for edge masks on a transformer's computational graph.

    The scoring MLP takes edge features in place of GNN node embeddings.
    A forward function supplied by the caller applies the mask to the model.
    The size penalty is the mean of the edge mask, so its coefficient does not depend on the number of edges.
    The sampling, temperature schedule, entropy penalty, and optimizer follow PyG 2.6.1.
    Each instance is fitted to one case.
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
                f"sampling_bias must satisfy 0 <= bias < 0.5, got {sampling_bias}."
            )

        # PyG's __init__ updates the class attribute ``coeffs`` in place, so pass no
        # coefficients to it and set a copy on the instance.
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
        """Return the edge features as the input of the scoring MLP."""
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
        """Return the raw edge logits in graph edge order."""
        return self.mlp(self._get_inputs(edge_features)).view(-1)

    def _circuit_loss(
        self,
        faithfulness: Tensor,
        sampled_logits: Tensor,
    ) -> tuple[Tensor, CircuitLossMetrics]:
        """Add the size and entropy penalties to the faithfulness loss."""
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
        """Take one optimizer step with one sampled keep mask.

        Each faithfulness term receives the keep mask, whose values lie in (0, 1),
        where 1 keeps an edge.
        The patch masks of auto-circuit use the opposite convention, so a term that
        sets them must pass ``1 - keep_mask``.
        The faithfulness loss is the weighted mean of the terms, which all use the same mask.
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
                    f"Faithfulness term {term_index} weight must be a positive "
                    f"integer, got {weight!r}."
                )
            if not callable(evaluate):
                raise TypeError(
                    f"Faithfulness term {term_index} evaluator must be callable."
                )
            term = evaluate(keep_mask)
            if not isinstance(term, Tensor):
                raise TypeError(
                    f"Faithfulness term {term_index} evaluator must return a tensor."
                )
            if term.ndim != 0:
                raise ValueError(
                    f"Faithfulness term {term_index} must be scalar, "
                    f"got shape {tuple(term.shape)}."
                )
            if not bool(torch.isfinite(term)):
                raise FloatingPointError(
                    f"Faithfulness term {term_index} is non-finite."
                )
            if not term.requires_grad:
                raise ValueError(
                    f"Faithfulness term {term_index} must remain differentiable "
                    "with respect to the sampled keep mask."
                )
            (mask_gradient,) = torch.autograd.grad(
                term,
                keep_mask,
                allow_unused=True,
            )
            if mask_gradient is None:
                raise ValueError(
                    f"Faithfulness term {term_index} does not depend on the "
                    "sampled keep mask."
                )
            if not bool(torch.isfinite(mask_gradient).all()):
                raise FloatingPointError(
                    f"Faithfulness term {term_index} has a non-finite mask gradient."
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
        """Raise RuntimeError, because PyG's GNN training method does not apply."""
        del args, kwargs
        raise RuntimeError("Use fit_step() to train CircuitPGExplainer.")

    def forward(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
        """Raise RuntimeError, because PyG's GNN explanation method does not apply."""
        del args, kwargs
        raise RuntimeError("Use edge_scores() to score edges with CircuitPGExplainer.")

    @torch.no_grad()
    def edge_scores(self, edge_features: Tensor) -> Tensor:
        """Return the edge probabilities of the trained explainer without sampling."""
        if self._curr_epoch < self.epochs - 1:
            raise ValueError(
                "CircuitPGExplainer is not fully trained. "
                f"Completed epoch {self._curr_epoch}, expected {self.epochs - 1}."
            )
        self.mlp.eval()
        scores = self.edge_logits(edge_features).sigmoid()
        if scores.ndim != 1 or scores.numel() != edge_features.shape[0]:
            raise RuntimeError(
                "PGExplainer returned the wrong number of edge scores. "
                f"Expected {edge_features.shape[0]}, got {tuple(scores.shape)}."
            )
        if not bool(torch.isfinite(scores).all()):
            raise FloatingPointError("PGExplainer edge scores are non-finite.")
        return scores
