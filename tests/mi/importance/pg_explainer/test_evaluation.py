from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.pg_explainer.adapter import CircuitPGExplainer
from mi.importance.pg_explainer.config import PGExplainerConfig
from mi.importance.pg_explainer.evaluation import (
    build_official_interpbench_score_vector,
    load_pg_fit_checkpoint,
    replay_pg_edge_logits,
)


def _raw_graph() -> RawGraphArtifact:
    records = tuple(
        RawGraphEdgeRecord(
            edge_idx=index,
            src_idx=0,
            dst_idx=index + 1,
            src_name="source",
            dst_name=f"dest_{index}",
            src_module_name="source",
            dst_module_name=f"dest_{index}",
            src_head_idx=None,
            dst_head_idx=None,
            write_matrix=torch.eye(1),
            read_matrix=torch.eye(1),
        )
        for index in range(2)
    )
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 0], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=("source", "dest_0", "dest_1"),
        edge_records=records,
        num_nodes=3,
        num_edges=2,
    )


def test_official_vector_keeps_complete_raw_scores(monkeypatch):
    monkeypatch.setattr(
        "mi.importance.pg_explainer.evaluation.ordered_raw_edge_identities",
        lambda raw_graph: ({"edge_idx": 0}, {"edge_idx": 1}),
    )
    vector = build_official_interpbench_score_vector(
        case_id="3",
        scores=torch.tensor([0.9, 0.1]),
        raw_graph=_raw_graph(),
    )
    assert vector.case_id == "3"
    assert vector.scores.dtype == torch.float64
    assert vector.scores.tolist() == [0.8999999761581421, 0.10000000149011612]
    assert vector.ordered_edge_identities == ({"edge_idx": 0}, {"edge_idx": 1})


def test_checkpoint_replay_recovers_logits_even_when_probabilities_saturate():
    config = PGExplainerConfig(density_coefficient=1.0, entropy_coefficient=1.0)
    features = torch.randn(3, 4)
    scorer = CircuitPGExplainer(
        epochs=config.epochs,
        density_coefficient=config.density_coefficient,
        entropy_coefficient=config.entropy_coefficient,
    )
    scorer.edge_logits(features)
    with torch.no_grad():
        scorer.mlp[-1].bias.fill_(40.0)
        expected = scorer.edge_logits(features).detach()
    checkpoint = {
        "num_edges": features.shape[0],
        "config": asdict(config),
        "explainer_state_dict": scorer.state_dict(),
        "edge_scores": expected.sigmoid(),
    }
    assert checkpoint["edge_scores"].tolist() == [1.0] * 3
    assert torch.equal(replay_pg_edge_logits(checkpoint, features), expected)
    checkpoint["edge_scores"] = torch.zeros(3)
    with pytest.raises(ValueError, match="saved probabilities"):
        replay_pg_edge_logits(checkpoint, features)


@pytest.fixture(params=[("hpo", "3", 0), ("heldout_split_b", "2", 4)])
def saved_fit(tmp_path, request):
    from types import SimpleNamespace

    from mi.importance.pg_explainer.adapter import CircuitLossMetrics
    from mi.importance.pg_explainer.artifacts import (
        write_pg_checkpoint,
        write_pg_fit_result,
    )
    from mi.importance.pg_explainer.config import (
        build_pgexplainer_grid,
        serialize_pgexplainer_grid_point,
    )
    from mi.importance.pg_explainer.training import PGTrainingStep

    study, case_id, seed = request.param
    point = build_pgexplainer_grid(10.0)[2]
    fit = SimpleNamespace(
        explainer=torch.nn.Linear(2, 1),
        training_seed=seed,
        edge_scores=torch.tensor([0.25, 0.75]),
        steps=tuple(
            PGTrainingStep(
                epoch=epoch, metrics=CircuitLossMetrics(1.0, 0.5, 0.3, 0.2, 0.5)
            )
            for epoch in range(point.config.epochs)
        ),
    )
    path = write_pg_checkpoint(
        output_dir=tmp_path,
        study=study,
        case_id=case_id,
        grid_point=point,
        fit=fit,
        num_edges=2,
    )
    write_pg_fit_result(
        output_dir=tmp_path,
        study=study,
        case_id=case_id,
        grid_point=point,
        training_seed=seed,
        evaluation_metrics={},
        mean_density=0.5,
        num_edges=2,
        optimizer_example_count=1000,
        returned_example_count=1200,
        elapsed_seconds=1.0,
        peak_cuda_memory_bytes=None,
        checkpoint_path=path,
    )
    plan = {
        "case_ids": ["3"],
        "test_case_ids": ["2"],
        "edge_counts": {"3": 2},
        "reference_edge_count": 10.0,
        "grid": [
            serialize_pgexplainer_grid_point(item)
            for item in build_pgexplainer_grid(10.0)
        ],
    }
    return path, plan, study, case_id, seed


def test_fit_checkpoint_loader_preserves_fixed_fit_and_accepts_list_temperature(
    saved_fit,
):
    path, plan, study, case_id, seed = saved_fit
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["config"]["temperature"] = list(checkpoint["config"]["temperature"])
    torch.save(checkpoint, path)
    actual, result = load_pg_fit_checkpoint(
        path,
        plan=plan,
        study=study,
        case_id=case_id,
        config_index=2,
        seed=seed,
        num_edges=2,
    )
    assert len(actual["training_steps"]) == 30
    assert result["mean_density"] == 0.5
    assert torch.equal(actual["edge_scores"], checkpoint["edge_scores"])


@pytest.mark.parametrize(
    "mutation",
    [
        "recipe",
        "configuration",
        "reference_size",
        "epoch_history",
        "probabilities",
        "density",
        "edge_count",
        "missing_state",
    ],
)
def test_fit_checkpoint_loader_rejects_incompatible_or_incomplete_fit(
    saved_fit, mutation
):
    import json

    path, plan, study, case_id, seed = saved_fit
    checkpoint = torch.load(path, weights_only=True)
    if mutation == "recipe":
        checkpoint["grid_point"]["config_index"] = 1
    elif mutation == "configuration":
        checkpoint["config"]["learning_rate"] *= 2
    elif mutation == "reference_size":
        checkpoint["reference_edge_count"] += 1
    elif mutation == "epoch_history":
        checkpoint["training_steps"].pop()
    elif mutation == "probabilities":
        checkpoint["edge_scores"][0] = float("nan")
    elif mutation == "edge_count":
        checkpoint["num_edges"] += 1
    elif mutation == "missing_state":
        checkpoint.pop("explainer_state_dict")
    else:
        result_path = path.with_suffix(".json")
        row = json.loads(result_path.read_text())
        row["mean_density"] = 0.9
        result_path.write_text(json.dumps(row))
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        load_pg_fit_checkpoint(
            path,
            plan=plan,
            study=study,
            case_id=case_id,
            config_index=2,
            seed=seed,
            num_edges=2,
        )


@pytest.mark.parametrize("field", ["study", "case_id", "training_seed"])
def test_fit_checkpoint_loader_rejects_another_fit_identity(saved_fit, field):
    path, plan, study, case_id, seed = saved_fit
    checkpoint = torch.load(path, weights_only=True)
    checkpoint[field] = "other" if field != "training_seed" else 3
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="requested fit in the training plan"):
        load_pg_fit_checkpoint(
            path,
            plan=plan,
            study=study,
            case_id=case_id,
            config_index=2,
            seed=seed,
            num_edges=2,
        )


def test_fit_checkpoint_density_uses_float64_reduction(saved_fit):
    import json

    path, plan, study, case_id, seed = saved_fit
    checkpoint = torch.load(path, weights_only=True)
    probabilities = torch.tensor([0.1, 0.8], dtype=torch.float64)
    checkpoint["edge_scores"] = probabilities
    torch.save(checkpoint, path)
    result_path = path.with_suffix(".json")
    result = json.loads(result_path.read_text())
    result["mean_density"] = probabilities.mean().item()
    result_path.write_text(json.dumps(result))
    load_pg_fit_checkpoint(
        path,
        plan=plan,
        study=study,
        case_id=case_id,
        config_index=2,
        seed=seed,
        num_edges=2,
    )

    # A float32 reduction would accept this incorrect density within tolerance.
    result["mean_density"] = probabilities.float().mean().item() + 9.5e-8
    assert result["mean_density"] - probabilities.mean().item() > 1e-7
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="density differs"):
        load_pg_fit_checkpoint(
            path,
            plan=plan,
            study=study,
            case_id=case_id,
            config_index=2,
            seed=seed,
            num_edges=2,
        )
