"""Toy tests for the PyG PGExplainer circuit adapter."""

from __future__ import annotations

from dataclasses import astuple
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.explain.algorithm import PGExplainer as PyGPGExplainer  # noqa: E402

from mi.importance.pg_explainer.adapter import (  # noqa: E402
    CircuitPGExplainer,
    prediction_preservation_loss,
)


def _make_explainer(
    *,
    epochs: int = 8,
    density_coefficient: float = 0.5,
) -> CircuitPGExplainer:
    torch.manual_seed(0)
    return CircuitPGExplainer(
        epochs=epochs,
        density_coefficient=density_coefficient,
        lr=0.05,
    )


def test_pyg_defaults_and_class_coefficients_are_preserved():
    source_coefficients = dict(PyGPGExplainer.coeffs)
    explainer = _make_explainer()

    assert explainer.coeffs["temp"] == [5.0, 2.0]
    assert explainer.coeffs["bias"] == pytest.approx(0.01)
    assert len(explainer.mlp) == 3
    assert explainer.mlp[0].out_channels == 64
    assert dict(PyGPGExplainer.coeffs) == source_coefficients


def test_temperature_schedule_matches_pyg():
    explainer = _make_explainer(epochs=30)
    for epoch in (0, 1, 15, 29):
        expected = 5.0 * (2.0 / 5.0) ** (epoch / 30)
        assert explainer._get_temperature(epoch) == pytest.approx(expected)


def test_multilogit_loss_matches_pg_soft_target_cross_entropy_up_to_constant():
    clean_logits = torch.tensor([[1.0, -0.5, 0.25]])
    masked_logits = torch.tensor([[0.5, 0.0, -0.25]], requires_grad=True)
    target_probabilities = clean_logits.softmax(dim=-1)
    cross_entropy = -(
        target_probabilities * masked_logits.log_softmax(dim=-1)
    ).sum()
    clean_entropy = -(
        target_probabilities * clean_logits.log_softmax(dim=-1)
    ).sum()

    kl = prediction_preservation_loss(masked_logits, clean_logits)

    assert float(kl.detach()) == pytest.approx(
        float((cross_entropy - clean_entropy).detach())
    )
    kl.backward()
    assert masked_logits.grad is not None
    assert torch.any(masked_logits.grad != 0)


def test_prediction_preservation_loss_requires_filtered_rows():
    with pytest.raises(ValueError, match=r"\[N, V\]"):
        prediction_preservation_loss(
            torch.zeros(1, 2, 3),
            torch.zeros(1, 2, 3),
        )
    with pytest.raises(ValueError, match="output values"):
        prediction_preservation_loss(
            torch.zeros(2, 0),
            torch.zeros(2, 0),
        )


def test_scalar_output_loss_is_mse_and_remains_differentiable():
    clean_values = torch.tensor([[1.0], [-0.5]])
    masked_values = torch.tensor([[0.5], [0.5]], requires_grad=True)

    loss = prediction_preservation_loss(masked_values, clean_values)

    assert float(loss.detach()) == pytest.approx(0.625)
    loss.backward()
    assert masked_values.grad is not None
    assert torch.any(masked_values.grad != 0)


def test_concrete_sample_matches_bernoulli_probability():
    explainer = _make_explainer()
    logits = torch.tensor([-2.0, 0.0, 1.5])
    samples = torch.stack(
        [
            explainer._concrete_sample(logits, temperature=0.05).sigmoid()
            for _ in range(5_000)
        ]
    )
    assert torch.allclose(
        samples.mean(dim=0),
        logits.sigmoid(),
        atol=0.04,
    )


def test_get_inputs_rejects_invalid_edge_features():
    explainer = _make_explainer()
    with pytest.raises(ValueError, match="shape"):
        explainer._get_inputs(torch.randn(5))
    with pytest.raises(ValueError, match="at least one edge"):
        explainer._get_inputs(torch.empty(0, 5))
    with pytest.raises(TypeError, match="floating point"):
        explainer._get_inputs(torch.ones(2, 3, dtype=torch.int64))


def test_normalized_density_matches_source_sum_penalty_at_reference_size():
    num_edges = 10
    source_size_coefficient = 0.05
    explainer = _make_explainer(
        density_coefficient=num_edges * source_size_coefficient
    )
    sampled_logits = torch.linspace(-2.0, 2.0, num_edges)

    loss, metrics = explainer._circuit_loss(
        torch.zeros(()),
        sampled_logits,
    )
    edge_mask = sampled_logits.sigmoid()
    source_sum_penalty = source_size_coefficient * edge_mask.sum()

    assert metrics.faithfulness == pytest.approx(0.0)
    assert metrics.density_penalty == pytest.approx(float(source_sum_penalty))
    assert metrics.mean_density == pytest.approx(float(edge_mask.mean()))
    assert float(loss) == pytest.approx(
        metrics.faithfulness
        + metrics.density_penalty
        + metrics.entropy_penalty
    )


def test_entropy_penalty_is_largest_near_half_density():
    explainer = _make_explainer()

    _, saturated = explainer._circuit_loss(
        torch.zeros(()),
        torch.full((10,), 6.0),
    )
    _, uncertain = explainer._circuit_loss(
        torch.zeros(()),
        torch.zeros(10),
    )
    assert uncertain.entropy_penalty > saturated.entropy_penalty


def test_fit_step_backpropagates_and_final_scores_are_complete():
    explainer = _make_explainer(epochs=1)
    num_edges, feature_dim, vocab_size = 16, 5, 8
    edge_features = torch.randn(num_edges, feature_dim)
    signatures = torch.randn(num_edges, vocab_size)
    clean_logits = signatures.sum(dim=0, keepdim=True)

    def masked_forward(mask):
        return mask.unsqueeze(0) @ signatures

    def faithfulness_for_keep_mask(keep_mask):
        return prediction_preservation_loss(
            masked_forward(keep_mask),
            clean_logits,
        )

    explainer.edge_logits(edge_features)
    before = [parameter.detach().clone() for parameter in explainer.mlp.parameters()]
    metrics = explainer.fit_step(
        0,
        edge_features=edge_features,
        faithfulness_terms=[(1, faithfulness_for_keep_mask)],
    )

    gradients = [parameter.grad for parameter in explainer.mlp.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert any(torch.any(gradient != 0) for gradient in gradients)
    assert any(
        not torch.equal(previous, current.detach())
        for previous, current in zip(before, explainer.mlp.parameters())
    )
    assert all(math.isfinite(value) for value in astuple(metrics))

    scores_a = explainer.edge_scores(edge_features)
    scores_b = explainer.edge_scores(edge_features)
    assert scores_a.shape == (num_edges,)
    assert torch.equal(scores_a, scores_b)
    assert torch.all((scores_a > 0) & (scores_a < 1))
    assert torch.allclose(scores_a, explainer.edge_logits(edge_features).sigmoid())


def test_fit_step_passes_a_keep_mask_without_inverting_polarity(monkeypatch):
    explainer = _make_explainer(epochs=1)
    edge_features = torch.randn(5, 3)
    signatures = torch.randn(5, 4)
    clean_logits = signatures.sum(dim=0, keepdim=True)
    scorer_logits = explainer.edge_logits(edge_features).detach()
    observed_masks = []

    monkeypatch.setattr(
        explainer,
        "_concrete_sample",
        lambda logits, temperature: logits,
    )

    def faithfulness_for_keep_mask(keep_mask):
        observed_masks.append(keep_mask.detach().clone())
        return prediction_preservation_loss(
            keep_mask.unsqueeze(0) @ signatures,
            clean_logits,
        )

    explainer.fit_step(
        0,
        edge_features=edge_features,
        faithfulness_terms=[(1, faithfulness_for_keep_mask)],
    )

    assert len(observed_masks) == 1
    assert torch.allclose(observed_masks[0], scorer_logits.sigmoid())
    assert not torch.allclose(observed_masks[0], 1.0 - scorer_logits.sigmoid())


def test_fit_step_rejects_a_detached_faithfulness_path():
    explainer = _make_explainer(epochs=1)
    with pytest.raises(ValueError, match="differentiable"):
        explainer.fit_step(
            0,
            edge_features=torch.randn(4, 3),
            faithfulness_terms=[
                (1, lambda keep_mask: keep_mask.detach().mean())
            ],
        )


def test_inherited_gnn_entrypoints_are_disabled():
    explainer = _make_explainer()
    with pytest.raises(RuntimeError, match=r"fit_step\(\)"):
        explainer.train()
    with pytest.raises(RuntimeError, match=r"edge_scores\(\)"):
        explainer.forward()


def test_edge_scores_reject_incomplete_training():
    explainer = _make_explainer(epochs=2)
    with pytest.raises(ValueError, match="not fully trained"):
        explainer.edge_scores(torch.randn(4, 3))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"epochs": 0}, "epochs"),
        ({"density_coefficient": -1.0}, "density_coefficient"),
        ({"entropy_coefficient": -1.0}, "entropy_coefficient"),
        ({"temperature": (0.0, 2.0)}, "temperature"),
        ({"sampling_bias": 0.5}, "sampling_bias"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, message):
    parameters = {
        "epochs": 1,
        "density_coefficient": 1.0,
    }
    parameters.update(kwargs)
    with pytest.raises(ValueError, match=message):
        CircuitPGExplainer(**parameters)
