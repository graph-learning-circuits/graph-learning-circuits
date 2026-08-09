"""Gradient baselines that produce preview scores only.
No number this path computes reaches a reported result.
"""

from types import SimpleNamespace

import pytest
import torch

import mi.evaluation.gradient_baselines as gradient_baselines
from mi.evaluation.gradient_baselines import (
    GradientBaselineResult,
    compute_subnetwork_probing_scores,
    evaluate_subnetwork_probing_from_dataloader,
    evaluate_eap_from_dataloader,
    prune_scores_to_edge_tensor,
)


def test_private_compatibility_module_has_no_case_level_reporting_entrypoint():
    assert not hasattr(gradient_baselines, "evaluate_eap_on_interpbench")
    assert not hasattr(
        gradient_baselines,
        "evaluate_subnetwork_probing_on_interpbench",
    )


class TestGradientBaselineResult:

    def test_default_values(self):
        result = GradientBaselineResult(
            method="eap",
            prune_scores={"mod": torch.zeros(3)},
            edge_scores=torch.zeros(10),
        )
        assert result.method == "eap"
        assert result.timing_seconds == 0.0
        assert result.runtime_timing is None

    def test_with_timing(self):
        result = GradientBaselineResult(
            method="eap_ig",
            prune_scores={},
            edge_scores=torch.zeros(5),
            timing_seconds=1.23,
            runtime_timing={
                "schema_version": 1,
                "total_s": 1.23,
                "stages": {"prediction_s": 1.0, "metrics_s": 0.23},
                "metadata": {"method": "eap_ig"},
            },
        )
        assert result.timing_seconds == 1.23
        assert result.runtime_timing["stages"]["prediction_s"] == 1.0


class TestPruneScoresToEdgeTensor:

    @pytest.fixture
    def tracr_model(self):
        from auto_circuit.model_utils.tracr_model_utils import get_tracr_model
        from auto_circuit.utils.graph_utils import patchable_model

        model, _ = get_tracr_model("reverse", device="cpu")
        pm = patchable_model(
            model,
            factorized=True,
            slice_output="not_first_seq",
            seq_len=6,
            separate_qkv=True,
            device="cpu",
        )
        return pm

    def test_output_shape(self, tracr_model):
        n_edges = len(list(tracr_model.edges))

        # Create fake prune_scores
        prune_scores = {}
        for mod_name, mask in tracr_model.patch_masks.items():
            prune_scores[mod_name] = torch.rand_like(mask)

        edge_tensor = prune_scores_to_edge_tensor(prune_scores, tracr_model)

        assert edge_tensor.shape == (n_edges,)

    def test_values_are_finite(self, tracr_model):
        prune_scores = {}
        for mod_name, mask in tracr_model.patch_masks.items():
            prune_scores[mod_name] = torch.rand_like(mask)

        edge_tensor = prune_scores_to_edge_tensor(prune_scores, tracr_model)

        assert torch.isfinite(edge_tensor).all()

    def test_empty_scores_raises(self, tracr_model):
        """There is no fallback: absent scores raise rather than yielding a
        zero-filled tensor of the right length, which would score as a valid result.
        """
        with pytest.raises(KeyError):
            prune_scores_to_edge_tensor({}, tracr_model)


def test_evaluate_eap_from_dataloader_uses_mse_for_regression_targets(monkeypatch):
    calls: dict[str, object] = {}

    def fake_compute_eap_scores(**kwargs):
        calls.update(kwargs)
        return {"scores": torch.tensor(1.0)}

    monkeypatch.setattr(
        "mi.evaluation.gradient_baselines.compute_eap_scores",
        fake_compute_eap_scores,
    )
    monkeypatch.setattr(
        "mi.evaluation.gradient_baselines.prune_scores_to_edge_tensor",
        lambda *args, **kwargs: torch.tensor([1.0]),
    )

    result = evaluate_eap_from_dataloader(
        task=SimpleNamespace(config={"d_vocab_out": 1}),
        model=object(),
        dataloader=object(),
    )

    assert calls["answer_function"] == "mse"
    assert result.edge_scores.tolist() == [1.0]


def test_evaluate_eap_from_dataloader_accepts_string_regression_vocab(monkeypatch):
    calls: dict[str, object] = {}

    def fake_compute_eap_scores(**kwargs):
        calls.update(kwargs)
        return {"scores": torch.tensor(1.0)}

    monkeypatch.setattr(
        "mi.evaluation.gradient_baselines.compute_eap_scores",
        fake_compute_eap_scores,
    )
    monkeypatch.setattr(
        "mi.evaluation.gradient_baselines.prune_scores_to_edge_tensor",
        lambda *args, **kwargs: torch.tensor([1.0]),
    )

    evaluate_eap_from_dataloader(
        task=SimpleNamespace(config={"d_vocab_out": "1"}),
        model=object(),
        dataloader=object(),
    )

    assert calls["answer_function"] == "mse"


def test_compute_subnetwork_probing_scores_rejects_nonuniform_batches(monkeypatch):
    monkeypatch.setattr(
        "mi.evaluation.gradient_baselines.subnetwork_probing_prune_scores",
        lambda **kwargs: {},
    )
    dataloader = SimpleNamespace(
        batch_size=4,
        dataset=[object()] * 10,
        drop_last=False,
    )

    with pytest.raises(ValueError, match="requires uniform prompt batches"):
        compute_subnetwork_probing_scores(
            model=object(),
            dataloader=dataloader,
        )


def test_compute_subnetwork_probing_scores_accepts_uniform_batches(monkeypatch):
    calls: dict[str, object] = {}

    def fake_subnetwork_probing_prune_scores(**kwargs):
        calls.update(kwargs)
        return {"scores": torch.tensor(1.0)}

    monkeypatch.setattr(
        "mi.evaluation.gradient_baselines.subnetwork_probing_prune_scores",
        fake_subnetwork_probing_prune_scores,
    )
    dataloader = SimpleNamespace(
        batch_size=2,
        dataset=[object()] * 10,
        drop_last=False,
    )

    scores = compute_subnetwork_probing_scores(
        model=object(),
        dataloader=dataloader,
        epochs=3,
        learning_rate=0.2,
        regularize_lambda=0.4,
        faithfulness_target="mse",
    )

    assert scores["scores"].item() == 1.0
    assert calls["dataloader"] is dataloader
    assert calls["epochs"] == 3
    assert calls["faithfulness_target"] == "mse"


def test_evaluate_subnetwork_probing_from_dataloader_uses_mse_for_regression_task(monkeypatch):
    calls: dict[str, object] = {}

    def fake_compute_subnetwork_probing_scores(**kwargs):
        calls.update(kwargs)
        return {"scores": torch.tensor(1.0)}

    monkeypatch.setattr(
        "mi.evaluation.gradient_baselines.compute_subnetwork_probing_scores",
        fake_compute_subnetwork_probing_scores,
    )
    monkeypatch.setattr(
        "mi.evaluation.gradient_baselines.prune_scores_to_edge_tensor",
        lambda *args, **kwargs: torch.tensor([1.0]),
    )

    result = evaluate_subnetwork_probing_from_dataloader(
        task=SimpleNamespace(config={"d_vocab_out": "1"}),
        model=object(),
        dataloader=object(),
    )

    assert calls["faithfulness_target"] == "mse"
    assert result.edge_scores.tolist() == [1.0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
