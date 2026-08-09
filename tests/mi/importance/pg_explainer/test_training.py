from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from mi.importance.pg_explainer.config import PGExplainerConfig  # noqa: E402
from mi.importance.pg_explainer.training import (  # noqa: E402
    PGTrainingBatch,
    fit_target_local_pgexplainer,
)


def _problem():
    edge_features = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
            [1.0, 1.1, 1.2],
        ],
        dtype=torch.float32,
    )
    signatures = torch.tensor(
        [
            [
                [1.0, 0.0, -0.5],
                [0.0, 1.0, -0.25],
                [0.5, -0.5, 0.25],
                [-0.25, 0.25, 0.5],
            ],
            [
                [0.5, -0.5, 0.0],
                [0.25, 0.5, -0.25],
                [-0.5, 0.0, 1.0],
                [0.0, 0.25, -0.5],
            ],
            [
                [0.0, 0.5, -0.25],
                [1.0, -0.5, 0.0],
                [0.25, 0.25, -0.5],
                [-0.5, 0.75, 0.25],
            ],
            [
                [-0.5, 0.0, 0.5],
                [0.0, 0.25, 0.75],
                [0.75, -0.25, 0.0],
                [0.25, 0.5, -0.5],
            ],
        ],
        dtype=torch.float32,
    )

    def make_batch(start, stop):
        batch_signatures = signatures[start:stop]

        def masked_forward(mask):
            return torch.einsum("e,nev->nv", mask, batch_signatures)

        return PGTrainingBatch(
            masked_forward=masked_forward,
            clean_logits=batch_signatures.sum(dim=1),
        )

    full_batch = make_batch(0, 4)
    partitioned_batches = (make_batch(0, 1), make_batch(1, 4))
    config = PGExplainerConfig(
        density_coefficient=0.2,
        entropy_coefficient=0.1,
        epochs=3,
        learning_rate=0.01,
    )
    return edge_features, full_batch, partitioned_batches, config


def test_fit_is_fresh_reproducible_and_complete():
    edge_features, batch, _, config = _problem()

    first = fit_target_local_pgexplainer(
        edge_features=edge_features,
        batches=[batch],
        config=config,
        training_seed=7,
    )
    second = fit_target_local_pgexplainer(
        edge_features=edge_features,
        batches=[batch],
        config=config,
        training_seed=7,
    )

    assert first.explainer is not second.explainer
    assert torch.equal(first.edge_scores, second.edge_scores)
    assert first.edge_scores.shape == (edge_features.shape[0],)
    assert torch.isfinite(first.edge_scores).all()
    assert len(first.steps) == config.epochs
    assert [step.epoch for step in first.steps] == list(range(config.epochs))


def test_batch_partition_does_not_change_updates_or_objective():
    edge_features, full_batch, partitioned_batches, config = _problem()
    full = fit_target_local_pgexplainer(
        edge_features=edge_features,
        batches=[full_batch],
        config=config,
        training_seed=3,
    )
    partitioned = fit_target_local_pgexplainer(
        edge_features=edge_features,
        batches=partitioned_batches,
        config=config,
        training_seed=3,
    )

    assert len(full.steps) == len(partitioned.steps) == config.epochs
    assert torch.allclose(full.edge_scores, partitioned.edge_scores, atol=1e-7)
    assert [step.metrics.faithfulness for step in full.steps] == pytest.approx(
        [step.metrics.faithfulness for step in partitioned.steps],
        abs=1e-7,
    )
    optimizer_steps = {
        int(state["step"].item())
        for state in partitioned.explainer.optimizer.state.values()
        if "step" in state
    }
    assert optimizer_steps == {config.epochs}


def test_fit_preserves_callers_cpu_rng_state():
    edge_features, batch, _, config = _problem()
    torch.manual_seed(123)
    before = torch.random.get_rng_state()

    fit_target_local_pgexplainer(
        edge_features=edge_features,
        batches=[batch],
        config=config,
        training_seed=9,
    )

    assert torch.equal(torch.random.get_rng_state(), before)


def test_fit_rejects_empty_or_non_finite_inputs():
    edge_features, batch, _, config = _problem()
    with pytest.raises(ValueError, match="at least one"):
        fit_target_local_pgexplainer(
            edge_features=edge_features,
            batches=[],
            config=config,
            training_seed=0,
        )

    invalid_features = edge_features.clone()
    invalid_features[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        fit_target_local_pgexplainer(
            edge_features=invalid_features,
            batches=[batch],
            config=config,
            training_seed=0,
        )

    invalid_batch = PGTrainingBatch(
        masked_forward=batch.masked_forward,
        clean_logits=torch.tensor([[float("inf"), 0.0]]),
    )
    with pytest.raises(ValueError, match="clean_logits"):
        fit_target_local_pgexplainer(
            edge_features=edge_features,
            batches=[invalid_batch],
            config=config,
            training_seed=0,
        )


def test_fit_rejects_unfiltered_position_dimensions():
    edge_features, batch, _, config = _problem()
    invalid_batch = PGTrainingBatch(
        masked_forward=batch.masked_forward,
        clean_logits=batch.clean_logits.unsqueeze(0),
    )
    with pytest.raises(ValueError, match=r"\[N, V\]"):
        fit_target_local_pgexplainer(
            edge_features=edge_features,
            batches=[invalid_batch],
            config=config,
            training_seed=0,
        )


def test_fit_does_not_accumulate_feature_or_target_parameter_gradients():
    edge_features, batch, _, config = _problem()
    differentiable_features = edge_features.clone().requires_grad_()
    target_scale = torch.nn.Parameter(torch.tensor(1.0))

    def masked_forward(keep_mask):
        return target_scale * batch.masked_forward(keep_mask)

    result = fit_target_local_pgexplainer(
        edge_features=differentiable_features,
        batches=[
            PGTrainingBatch(
                masked_forward=masked_forward,
                clean_logits=batch.clean_logits,
            )
        ],
        config=config,
        training_seed=4,
    )

    assert result.edge_scores.shape == (edge_features.shape[0],)
    assert differentiable_features.grad is None
    assert target_scale.grad is None
