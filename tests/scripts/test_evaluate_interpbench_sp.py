"""Tests for the Subnetwork Probing evaluation script."""

import json
from types import SimpleNamespace

import torch

from scripts import evaluate_interpbench_sp as evaluation


def test_sp_selects_regularization_per_transform(tmp_path, monkeypatch):
    native_root = tmp_path / "native"
    native_root.mkdir()
    (native_root / "result.json").write_text(
        json.dumps(
            {
                "method_id": "subnetwork_probing_edgewise",
                "case_id": "3",
                "seed": 0,
                "official_evaluation": {
                    "runs": [{"setting_index": 0}, {"setting_index": 1}]
                },
            }
        )
    )
    monkeypatch.setattr(evaluation, "PUBLISHED_SWEEP_VALUES", (0.1, 0.2))
    validation_loader, test_loader = object(), object()
    runtime = SimpleNamespace(
        task=SimpleNamespace(model=object()),
        behavior_splits=SimpleNamespace(
            validation=SimpleNamespace(dataloader=validation_loader),
            test=SimpleNamespace(dataloader=test_loader),
        ),
        metric=object(),
        context=object(),
        settings={},
    )
    monkeypatch.setattr(evaluation, "load_case_runtime", lambda **kwargs: runtime)

    def load(path, **kwargs):
        index = int(path.parent.name[-2:])
        return {
            "setting_index": index,
            "regularization_coefficient": (0.1, 0.2)[index],
            "method_id": "subnetwork_probing_edgewise",
            "training_losses": torch.ones(200, 2),
        }

    monkeypatch.setattr(evaluation.torch, "load", load)
    monkeypatch.setattr(evaluation, "load_sp_model", lambda model, saved: saved)

    def curve(masked, *, dataloader, metric, sampler, score_transform):
        index = masked["setting_index"]
        objective = index if score_transform == "identity" else 1 - index
        return {"cmd": objective, "cpr": 0.0, "score_transform": score_transform}

    monkeypatch.setattr(evaluation, "evaluate_sp_gate_curve", curve)
    monkeypatch.setattr(
        evaluation,
        "sp_structural_curve",
        lambda masked, context, *, sampler, score_transform: {
            "score_transform": score_transform
        },
    )
    monkeypatch.setattr(evaluation, "sp_validation_trajectory", lambda *a, **k: [])
    output = tmp_path / "evaluation"
    evaluation.evaluate_sweep(native_root, output, device="cpu", sampler="top_k")

    for transform, selected in (("identity", 0), ("absolute", 1)):
        root = output / transform / "top_k" / "subnetwork_probing_edgewise" / "3" / "s0"
        selection = json.loads((root / "selection.json").read_text())
        result = json.loads((root / "evaluation.json").read_text())
        assert selection["selected_setting_index"] == selected
        assert result["selected_setting_index"] == selected
        assert result["score_transform"] == transform
        assert result["score_semantics"] == "native_gate_logit"
