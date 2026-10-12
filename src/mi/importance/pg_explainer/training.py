"""Train PGExplainer on one case."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from mi.importance.differentiable_masking import DifferentiableMaskBatch
from mi.importance.pg_explainer.adapter import (
    CircuitLossMetrics,
    CircuitPGExplainer,
    WeightedKeepMaskFaithfulness,
    prediction_preservation_loss,
)
from mi.importance.pg_explainer.config import PGExplainerConfig

PGTrainingBatch = DifferentiableMaskBatch


@dataclass(frozen=True)
class PGTrainingStep:
    """Loss values of one optimizer step."""

    epoch: int
    metrics: CircuitLossMetrics


@dataclass
class TargetLocalPGFit:
    """PGExplainer fitted to one case."""

    explainer: CircuitPGExplainer
    config: PGExplainerConfig
    training_seed: int
    edge_scores: Tensor
    steps: tuple[PGTrainingStep, ...]


def _validate_edge_features(edge_features: Tensor) -> None:
    if edge_features.ndim != 2:
        raise ValueError(
            f"edge_features must have shape [E, D], got {tuple(edge_features.shape)}."
        )
    if edge_features.shape[0] == 0 or edge_features.shape[1] == 0:
        raise ValueError("edge_features must contain edges and features.")
    if not edge_features.is_floating_point():
        raise TypeError("edge_features must be floating point.")
    if not bool(torch.isfinite(edge_features).all()):
        raise ValueError("edge_features must be finite.")


def _validate_batches(
    batches: Sequence[PGTrainingBatch],
    *,
    expected_device: torch.device,
) -> None:
    if not batches:
        raise ValueError("Expected at least one PGExplainer training batch.")
    output_size: int | None = None
    for batch_index, batch in enumerate(batches):
        if not callable(batch.masked_forward):
            raise TypeError(f"Batch {batch_index} masked_forward must be callable.")
        if not batch.clean_logits.is_floating_point():
            raise TypeError(f"Batch {batch_index} clean_logits must be floating point.")
        if batch.clean_logits.ndim != 2 or batch.clean_logits.shape[0] == 0:
            raise ValueError(
                f"Batch {batch_index} clean_logits must be a non-empty "
                f"[N, V] tensor, got {tuple(batch.clean_logits.shape)}."
            )
        if batch.clean_logits.shape[1] == 0:
            raise ValueError(
                f"Batch {batch_index} clean_logits must contain output values."
            )
        if batch.clean_logits.device != expected_device:
            raise ValueError(
                f"Batch {batch_index} clean_logits are on "
                f"{batch.clean_logits.device}, expected {expected_device}."
            )
        if not bool(torch.isfinite(batch.clean_logits).all()):
            raise ValueError(f"Batch {batch_index} clean_logits must be finite.")
        if output_size is None:
            output_size = batch.clean_logits.shape[1]
        elif batch.clean_logits.shape[1] != output_size:
            raise ValueError(
                "All PGExplainer training batches must have the same output size. "
                f"Batch {batch_index} has {batch.clean_logits.shape[1]}, "
                f"expected {output_size}."
            )


def fit_target_local_pgexplainer(
    *,
    edge_features: Tensor,
    batches: Sequence[PGTrainingBatch],
    config: PGExplainerConfig,
    training_seed: int,
) -> TargetLocalPGFit:
    """Train PGExplainer on the training batches of one case.

    Each epoch samples one keep mask and takes one optimizer step.
    The function weights the loss of each batch by its number of output rows, so the
    objective does not depend on how the examples are split into batches.
    """
    if isinstance(training_seed, bool) or not isinstance(training_seed, int):
        raise TypeError("training_seed must be an integer.")
    if training_seed < 0:
        raise ValueError("training_seed must be non-negative.")
    _validate_edge_features(edge_features)
    _validate_batches(batches, expected_device=edge_features.device)
    frozen_edge_features = edge_features.detach()

    cuda_devices: list[int] = []
    if edge_features.device.type == "cuda":
        device_index = edge_features.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        cuda_devices.append(device_index)

    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(training_seed)
        explainer = CircuitPGExplainer(
            epochs=config.epochs,
            density_coefficient=config.density_coefficient,
            lr=config.learning_rate,
            entropy_coefficient=config.entropy_coefficient,
            temperature=config.temperature,
            sampling_bias=config.sampling_bias,
        )
        explainer.to(device=edge_features.device, dtype=edge_features.dtype)

        faithfulness_terms: list[WeightedKeepMaskFaithfulness] = []
        for batch in batches:
            clean_logits = batch.clean_logits.detach()

            def evaluate(
                keep_mask: Tensor,
                *,
                batch: PGTrainingBatch = batch,
                clean_logits: Tensor = clean_logits,
            ) -> Tensor:
                masked_logits = batch.masked_forward(keep_mask)
                return prediction_preservation_loss(
                    masked_logits,
                    clean_logits,
                )

            faithfulness_terms.append((clean_logits.shape[0], evaluate))

        steps: list[PGTrainingStep] = []
        for epoch in range(config.epochs):
            metrics = explainer.fit_step(
                epoch,
                edge_features=frozen_edge_features,
                faithfulness_terms=faithfulness_terms,
            )
            steps.append(
                PGTrainingStep(
                    epoch=epoch,
                    metrics=metrics,
                )
            )

        scores = explainer.edge_scores(frozen_edge_features)
        if scores.shape != (edge_features.shape[0],):
            raise RuntimeError("PGExplainer fit did not return one score per edge.")
        if not bool(torch.isfinite(scores).all()):
            raise FloatingPointError("PGExplainer fit returned non-finite scores.")
        stored_scores = scores.detach().cpu().clone()

    return TargetLocalPGFit(
        explainer=explainer,
        config=config,
        training_seed=training_seed,
        edge_scores=stored_scores,
        steps=tuple(steps),
    )
