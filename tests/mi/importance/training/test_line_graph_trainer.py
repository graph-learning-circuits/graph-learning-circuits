from __future__ import annotations

import copy
import gc
import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

import pytest
import torch
from torch import nn

from mi.data.feature_bank import FeatureBankPool
from mi.data.line_graph_feature_bank import (
    DensePromptPool,
    LineGraphEpisode,
    LineGraphSplit,
    RawPromptPool,
)
from mi.graphs.connectivity_controls import GRAPH_CONNECTIVITY_COMPLETE_DAG
from mi.graphs.edge_payload import EdgeShapeGroupPayload
from mi.graphs.line_graph import DirectedLineGraph
from mi.graphs.raw_graph_artifact import RawGraphArtifact
from mi.importance.feature_alignment import FeatureAttentionAlignmentSpec
from mi.importance.learned.backends.directed_graph_adapter import (
    DirGNNConfig,
    DirGNNLineGraphClassifier,
    DirectedGraphConvCore,
)
from mi.importance.training.line_graph_trainer import (
    LineGraphTrainer,
    LineGraphTrainerConfig,
    ValidationCaseSnapshot,
    build_line_graph_optimizer_param_groups,
)


def _make_dense_pool(
    *,
    pool: FeatureBankPool,
    positive_strength: float,
) -> DensePromptPool:
    line_graph = DirectedLineGraph(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        pivot_node_index=torch.tensor([1], dtype=torch.long),
        num_nodes=2,
    )
    dense_features = torch.tensor(
        [
            [
                [positive_strength, 0.0, 0.0, 0.0],
                [-positive_strength, 0.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    return DensePromptPool(
        pool=pool,
        line_graph=line_graph,
        dense_features=dense_features,
        node_labels=torch.tensor([1.0, 0.0], dtype=torch.float32),
        original_edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        position_mask=torch.ones(1, 1, dtype=torch.bool),
        clean_inputs=torch.arange(4, dtype=torch.long).reshape(1, 4),
        corrupt_inputs=torch.arange(4, 8, dtype=torch.long).reshape(1, 4),
    )


def _make_raw_pool(
    *,
    pool: FeatureBankPool,
    positive_strength: float,
) -> RawPromptPool:
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0], dtype=torch.float32),
        node_names=("n0", "n1", "n2"),
        edge_records=(),
        num_nodes=3,
        num_edges=2,
    )
    line_graph = DirectedLineGraph(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        pivot_node_index=torch.tensor([1], dtype=torch.long),
        num_nodes=2,
    )
    position_mask = torch.ones(1, 1, dtype=torch.bool)
    batch_size, num_positions = map(int, position_mask.shape)
    num_edges = int(line_graph.num_nodes)
    return RawPromptPool(
        pool=pool,
        raw_graph=raw_graph,
        line_graph=line_graph,
        node_labels=torch.tensor([1.0, 0.0], dtype=torch.float32),
        group_payloads=(
            EdgeShapeGroupPayload(
                group_index=0,
                edge_indices=torch.arange(num_edges, dtype=torch.long),
                edge_source_state_indices=torch.arange(num_edges, dtype=torch.long),
                edge_dest_state_indices=torch.arange(num_edges, dtype=torch.long),
                source_clean=torch.zeros(
                    batch_size,
                    num_positions,
                    num_edges,
                    1,
                    dtype=torch.float32,
                ),
                source_corrupt=torch.zeros(
                    batch_size,
                    num_positions,
                    num_edges,
                    1,
                    dtype=torch.float32,
                ),
                dest_grad=torch.zeros(
                    batch_size,
                    num_positions,
                    num_edges,
                    1,
                    dtype=torch.float32,
                ),
                position_mask=position_mask,
            ),
        ),
        position_mask=position_mask,
        clean_inputs=torch.tensor(
            [[positive_strength, positive_strength + 1.0]],
            dtype=torch.float32,
        ),
        corrupt_inputs=torch.zeros(1, 2, dtype=torch.float32),
    )


@dataclass
class _DummyBehaviorPool:
    pool: FeatureBankPool
    clean_inputs: torch.Tensor
    corrupt_inputs: torch.Tensor
    baseline_outputs: torch.Tensor

    @property
    def num_examples(self) -> int:
        return int(self.clean_inputs.shape[0])


class _DummyStore:
    def __init__(self, case_id: str, strength: float) -> None:
        self.case_id = case_id
        self.manifest = SimpleNamespace(benchmark="interpbench")
        self.train_episode = LineGraphEpisode(
            benchmark="interpbench",
            case_id=case_id,
            split=LineGraphSplit.TRAIN,
            support=_make_dense_pool(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                positive_strength=strength,
            ),
            query=_make_dense_pool(
                pool=FeatureBankPool.TRAIN_QUERY,
                positive_strength=strength,
            ),
            behavior=_DummyBehaviorPool(
                pool=FeatureBankPool.TRAIN_BEHAVIOR,
                clean_inputs=torch.zeros(1, 4, dtype=torch.long),
                corrupt_inputs=torch.ones(1, 4, dtype=torch.long),
                baseline_outputs=torch.zeros(1, 2, dtype=torch.float32),
            ),
        )
        self.val_episode = LineGraphEpisode(
            benchmark="interpbench",
            case_id=case_id,
            split=LineGraphSplit.VAL,
            support=_make_dense_pool(
                pool=FeatureBankPool.VAL_SUPPORT,
                positive_strength=strength,
            ),
            query=_make_dense_pool(
                pool=FeatureBankPool.VAL_QUERY,
                positive_strength=strength,
            ),
            behavior=_DummyBehaviorPool(
                pool=FeatureBankPool.VAL_BEHAVIOR,
                clean_inputs=torch.zeros(1, 4, dtype=torch.long),
                corrupt_inputs=torch.ones(1, 4, dtype=torch.long),
                baseline_outputs=torch.zeros(1, 2, dtype=torch.float32),
            ),
        )

    def load_episode(self, split: LineGraphSplit, *, top_k: int | None = None, device: str | torch.device = "cpu") -> LineGraphEpisode:
        del top_k
        episode = self.train_episode if split is LineGraphSplit.TRAIN else self.val_episode
        target = torch.device(device)

        def _move_pool(pool: DensePromptPool) -> DensePromptPool:
            return DensePromptPool(
                pool=pool.pool,
                line_graph=DirectedLineGraph(
                    edge_index=pool.line_graph.edge_index.to(target),
                    pivot_node_index=pool.line_graph.pivot_node_index.to(target),
                    num_nodes=pool.line_graph.num_nodes,
                ),
                dense_features=pool.dense_features.to(target),
                node_labels=None if pool.node_labels is None else pool.node_labels.to(target),
                original_edge_index=pool.original_edge_index.to(target),
                position_mask=pool.position_mask.to(target),
                clean_inputs=pool.clean_inputs.to(target),
                corrupt_inputs=pool.corrupt_inputs.to(target),
            )

        return LineGraphEpisode(
            benchmark=episode.benchmark,
            case_id=episode.case_id,
            split=episode.split,
            support=_move_pool(episode.support),
            query=_move_pool(episode.query),
            behavior=episode.behavior,
        )

    def load_support_episode(
        self,
        split: LineGraphSplit,
        *,
        alignment_spec=None,
        top_k: int | None = None,
        device: str | torch.device = "cpu",
        interpbench_eval_example_count: int | None = None,
        support_materialize_batch_size: int | None = None,
        graph_connectivity: str | None = None,
    ) -> LineGraphEpisode:
        del alignment_spec
        del top_k
        del interpbench_eval_example_count
        del support_materialize_batch_size
        del graph_connectivity
        episode = self.train_episode if split is LineGraphSplit.TRAIN else self.val_episode
        target = torch.device(device)
        support = _DummyStore.load_episode(self, split, device=device).support
        return LineGraphEpisode(
            benchmark=episode.benchmark,
            case_id=episode.case_id,
            split=episode.split,
            support=support,
            query=support,
            behavior=_DummyBehaviorPool(
                pool=episode.behavior.pool,
                clean_inputs=support.clean_inputs[:0].clone(),
                corrupt_inputs=support.corrupt_inputs[:0].clone(),
                baseline_outputs=torch.empty(0, dtype=torch.float32, device=target),
            ),
        )


class _ToyLineGraphModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 1)

    def forward_prompt_pool(self, prompt_pool: DensePromptPool, *, reduce: str = "mean"):
        if reduce != "mean":
            raise AssertionError(f"Unexpected reduce mode {reduce!r}")
        return self.linear(prompt_pool.dense_features.mean(dim=0)), []


class _DummyRawStore:
    def __init__(self, case_id: str, strength: float) -> None:
        self.case_id = case_id
        self.manifest = SimpleNamespace(benchmark="interpbench")
        self.train_episode = LineGraphEpisode(
            benchmark="interpbench",
            case_id=case_id,
            split=LineGraphSplit.TRAIN,
            support=_make_raw_pool(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                positive_strength=strength,
            ),
            query=_make_raw_pool(
                pool=FeatureBankPool.TRAIN_QUERY,
                positive_strength=strength,
            ),
            behavior=_DummyBehaviorPool(
                pool=FeatureBankPool.TRAIN_BEHAVIOR,
                clean_inputs=torch.zeros(1, 2, dtype=torch.float32),
                corrupt_inputs=torch.ones(1, 2, dtype=torch.float32),
                baseline_outputs=torch.zeros(1, 2, dtype=torch.float32),
            ),
        )
        self.val_episode = LineGraphEpisode(
            benchmark="interpbench",
            case_id=case_id,
            split=LineGraphSplit.VAL,
            support=_make_raw_pool(
                pool=FeatureBankPool.VAL_SUPPORT,
                positive_strength=strength,
            ),
            query=_make_raw_pool(
                pool=FeatureBankPool.VAL_QUERY,
                positive_strength=strength,
            ),
            behavior=_DummyBehaviorPool(
                pool=FeatureBankPool.VAL_BEHAVIOR,
                clean_inputs=torch.zeros(1, 2, dtype=torch.float32),
                corrupt_inputs=torch.ones(1, 2, dtype=torch.float32),
                baseline_outputs=torch.zeros(1, 2, dtype=torch.float32),
            ),
        )

    def load_support_episode(
        self,
        split: LineGraphSplit,
        *,
        alignment_spec=None,
        top_k: int | None = None,
        device: str | torch.device = "cpu",
        interpbench_eval_example_count: int | None = None,
        support_materialize_batch_size: int | None = None,
        graph_connectivity: str | None = None,
    ) -> LineGraphEpisode:
        del alignment_spec
        del top_k
        del interpbench_eval_example_count
        del support_materialize_batch_size
        del graph_connectivity
        target = torch.device(device)
        episode = self.train_episode if split is LineGraphSplit.TRAIN else self.val_episode
        support = episode.support
        assert isinstance(support, RawPromptPool)
        moved_support = RawPromptPool(
            pool=support.pool,
            raw_graph=support.raw_graph,
            line_graph=DirectedLineGraph(
                edge_index=support.line_graph.edge_index.to(target),
                pivot_node_index=support.line_graph.pivot_node_index.to(target),
                num_nodes=support.line_graph.num_nodes,
            ),
            node_labels=None if support.node_labels is None else support.node_labels.to(target),
            group_payloads=tuple(
                EdgeShapeGroupPayload(
                    group_index=payload.group_index,
                    edge_indices=payload.edge_indices.to(target),
                    edge_source_state_indices=payload.edge_source_state_indices.to(target),
                    edge_dest_state_indices=payload.edge_dest_state_indices.to(target),
                    source_clean=(
                        None if payload.source_clean is None else payload.source_clean.to(target)
                    ),
                    source_corrupt=(
                        None if payload.source_corrupt is None else payload.source_corrupt.to(target)
                    ),
                    dest_grad=payload.dest_grad.to(target),
                    position_mask=payload.position_mask.to(target),
                    source_clean_token_ids=(
                        None
                        if payload.source_clean_token_ids is None
                        else payload.source_clean_token_ids.to(target)
                    ),
                    source_corrupt_token_ids=(
                        None
                        if payload.source_corrupt_token_ids is None
                        else payload.source_corrupt_token_ids.to(target)
                    ),
                    source_vocab_size=payload.source_vocab_size,
                    source_pos_size=payload.source_pos_size,
                )
                for payload in support.group_payloads
            ),
            position_mask=support.position_mask.to(target),
            clean_inputs=support.clean_inputs.to(target),
            corrupt_inputs=support.corrupt_inputs.to(target),
        )
        return LineGraphEpisode(
            benchmark=episode.benchmark,
            case_id=episode.case_id,
            split=episode.split,
            support=moved_support,
            query=moved_support,
            behavior=_DummyBehaviorPool(
                pool=episode.behavior.pool,
                clean_inputs=moved_support.clean_inputs[:0].clone(),
                corrupt_inputs=moved_support.corrupt_inputs[:0].clone(),
                baseline_outputs=torch.empty(0, dtype=torch.float32, device=target),
            ),
        )


class _ToyRawLineGraphModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward_prompt_pool(self, prompt_pool: RawPromptPool, *, reduce: str = "mean"):
        if reduce != "mean":
            raise AssertionError(f"Unexpected reduce mode {reduce!r}")
        strength = prompt_pool.clean_inputs.mean()
        logits = self.scale * torch.stack([strength, -strength])
        return logits.unsqueeze(-1), []


class _TrackingValidationFns(dict[str, Callable[[torch.Tensor], dict[str, float]]]):
    def __init__(
        self,
        payload: dict[str, Callable[[torch.Tensor], dict[str, float]]],
        *,
        build_s_per_case: float,
    ) -> None:
        super().__init__(payload)
        self._build_s_per_case = float(build_s_per_case)
        self._built_cases: set[str] = set()

    def __getitem__(self, key: str):
        if key not in self._built_cases:
            self._built_cases.add(key)
        return super().__getitem__(key)

    def __iter__(self) -> Iterator[str]:
        return super().__iter__()

    def stats_snapshot(self) -> dict[str, float]:
        built = float(len(self._built_cases))
        return {
            "callbacks_built": built,
            "callback_build_s": built * self._build_s_per_case,
        }


def test_line_graph_trainer_config_preserves_maintained_stopping_defaults():
    config = LineGraphTrainerConfig()

    assert config.max_steps == 1000
    assert config.eval_every_steps == 50
    assert config.patience_evals == 10
    assert config.early_stopping_min_delta == 0.0


@pytest.mark.parametrize(
    "min_delta",
    [True, "0.1", -0.1, float("nan"), float("inf")],
)
def test_line_graph_trainer_rejects_invalid_early_stopping_min_delta(min_delta):
    with pytest.raises(ValueError, match="finite and non-negative"):
        LineGraphTrainer(
            _ToyLineGraphModel(),
            LineGraphTrainerConfig(early_stopping_min_delta=min_delta),
            device="cpu",
        )


def test_line_graph_trainer_applies_early_stopping_min_delta():
    class _ScriptedTrainer(LineGraphTrainer):
        def __init__(self) -> None:
            super().__init__(
                _ToyLineGraphModel(),
                LineGraphTrainerConfig(
                    max_steps=3,
                    eval_every_steps=1,
                    patience_evals=1,
                    early_stopping_min_delta=0.1,
                    selection_metric="auroc",
                    selection_higher_is_better=True,
                ),
                device="cpu",
            )
            self._validation_metrics = iter(
                [
                    {"auroc": 0.5, "val_bce": 0.8},
                    {"auroc": 0.55, "val_bce": 0.7},
                ]
            )

        def validate(self, val_stores, *, validation_fns=None, validation_group_ids=None):
            del val_stores, validation_fns, validation_group_ids
            return next(self._validation_metrics)

    stores = {"a": _DummyStore("a", strength=1.0)}

    result = _ScriptedTrainer().train(stores, val_stores=stores)

    assert result.best_step == 1
    assert result.best_metric == 0.5
    assert len(result.losses) == 2


def test_line_graph_trainer_learns_case_balanced_dense_masks():
    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=40,
            learning_rate=0.2,
            cases_per_step=2,
            top_k=1,
            eval_every_steps=5,
            patience_evals=6,
            selection_metric="cmd_minus_cpr",
            selection_higher_is_better=False,
            seed=7,
        ),
        device="cpu",
    )
    stores = {
        "a": _DummyStore("a", strength=2.0),
        "b": _DummyStore("b", strength=1.5),
    }
    validation_fns = _TrackingValidationFns(
        {
            case_id: (
                lambda labels: (
                    lambda logits: {
                        "cmd_minus_cpr": float(
                            -torch.sigmoid(logits)[labels > 0.5].mean().item()
                        )
                    }
                )
            )(store.val_episode.support.node_labels)
            for case_id, store in stores.items()
        },
        build_s_per_case=0.25,
    )

    validation_progress = []
    result = trainer.train(
        stores,
        val_stores=stores,
        validation_fns=validation_fns,
        validation_progress_callback=validation_progress.append,
    )

    assert result.losses
    assert result.train_history
    assert result.validation_history
    assert result.best_step > 0
    assert "cmd_minus_cpr" in result.final_metrics
    assert result.losses[-1] < result.losses[0]
    assert "train/step_s" in result.train_history[0].metrics
    assert "train/grad_norm" in result.train_history[0].metrics
    assert "train/auroc" in result.train_history[0].metrics
    assert "train/auprc" in result.train_history[0].metrics
    assert "train/f1" in result.train_history[0].metrics
    assert result.train_history[0].metrics["train/case_count"] == 2.0
    assert "val_runtime_s" in result.validation_history[0].metrics
    assert "val_case_count" in result.validation_history[0].metrics
    assert "val_support_load_s" in result.validation_history[0].metrics
    assert "val_predict_s" in result.validation_history[0].metrics
    assert "val_behavior_callback_wall_s" in result.validation_history[0].metrics
    assert "val_behavior_eval_s" in result.validation_history[0].metrics
    assert "val_selection_metric_std" in result.validation_history[0].metrics
    assert "val_cmd_minus_cpr_std" in result.validation_history[0].metrics
    assert result.validation_history[0].metrics["val_callbacks_built"] == 2.0
    assert result.validation_history[0].metrics["val_callback_build_s"] == 0.5
    assert (
        result.validation_history[0].metrics["val_behavior_callback_wall_s"]
        >= result.validation_history[0].metrics["val_behavior_eval_s"]
    )
    assert (
        result.validation_history[0].metrics["val_behavior_eval_s"]
        == pytest.approx(
            max(
                0.0,
                result.validation_history[0].metrics["val_behavior_callback_wall_s"]
                - result.validation_history[0].metrics["val_callback_build_s"],
            )
        )
    )
    assert [snapshot.step for snapshot in validation_progress] == [
        snapshot.step for snapshot in result.validation_history
    ]
    assert "val_runtime_s" in validation_progress[0].metrics

    model.eval()
    with torch.no_grad():
        episode = stores["a"].load_episode(LineGraphSplit.VAL, top_k=1, device="cpu")
        logits, _ = model.forward_prompt_pool(episode.support)
        assert logits[0, 0] > logits[1, 0]


def test_line_graph_trainer_casewise_backward_matches_batch_loss_update():
    stores = {
        "a": _DummyStore("a", strength=2.0),
        "b": _DummyStore("b", strength=1.5),
    }
    base_model = _ToyLineGraphModel()
    with torch.no_grad():
        base_model.linear.weight.copy_(torch.tensor([[0.1, -0.2, 0.3, -0.4]]))
        base_model.linear.bias.copy_(torch.tensor([0.05]))

    actual_model = copy.deepcopy(base_model)
    actual_config = LineGraphTrainerConfig(
        max_steps=1,
        learning_rate=0.05,
        weight_decay=0.0,
        max_grad_norm=1000.0,
        cases_per_step=2,
        top_k=1,
        eval_every_steps=0,
        patience_evals=1,
        seed=13,
    )
    actual_result = LineGraphTrainer(
        actual_model,
        actual_config,
        device="cpu",
    ).train(stores)

    expected_model = copy.deepcopy(base_model)
    expected_trainer = LineGraphTrainer(
        expected_model,
        actual_config,
        device="cpu",
    )
    optimizer = torch.optim.AdamW(
        expected_model.parameters(),
        lr=actual_config.learning_rate,
        weight_decay=actual_config.weight_decay,
    )
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for case_id in sorted(stores):
        episode = stores[case_id].load_support_episode(
            LineGraphSplit.TRAIN,
            top_k=1,
            device="cpu",
        )
        loss, _metrics = expected_trainer._compute_episode_loss(episode)
        losses.append(loss)
    expected_batch_loss = sum(losses) / len(losses)
    expected_batch_loss.backward()
    torch.nn.utils.clip_grad_norm_(
        expected_model.parameters(),
        actual_config.max_grad_norm,
    )
    optimizer.step()

    assert actual_result.losses == pytest.approx([float(expected_batch_loss.detach().item())])
    for actual, expected in zip(
        actual_model.state_dict().values(),
        expected_model.state_dict().values(),
        strict=True,
    ):
        assert torch.allclose(actual, expected)


def test_line_graph_optimizer_excludes_residual_scalars_from_weight_decay() -> None:
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=5, out_channels=1, num_layers=2, dropout=0.0),
    )
    configured_weight_decay = 0.123

    param_groups = build_line_graph_optimizer_param_groups(
        model,
        weight_decay=configured_weight_decay,
    )

    # The excluded set is exactly the alpha1/alpha2 scalars of every core,
    # collected by parameter identity.
    expected_residual_scalar_ids = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, DirectedGraphConvCore)
        for parameter in (module.alpha1, module.alpha2)
    }
    assert len(expected_residual_scalar_ids) == 2 * len(model.layers) == 4

    assert len(param_groups) == 2
    groups_by_decay = {group["weight_decay"]: group for group in param_groups}
    assert set(groups_by_decay) == {0.0, configured_weight_decay}

    residual_group_ids = {id(p) for p in groups_by_decay[0.0]["params"]}
    decayed_group_ids = {
        id(p) for p in groups_by_decay[configured_weight_decay]["params"]
    }
    all_ids = {id(p) for p in model.parameters()}

    assert residual_group_ids == expected_residual_scalar_ids
    assert decayed_group_ids == all_ids - expected_residual_scalar_ids
    assert residual_group_ids.isdisjoint(decayed_group_ids)
    assert residual_group_ids | decayed_group_ids == all_ids

    optimizer = torch.optim.AdamW(param_groups, lr=1e-3)
    assert {group["weight_decay"] for group in optimizer.param_groups} == {
        0.0,
        configured_weight_decay,
    }


def test_line_graph_optimizer_uses_single_group_without_residual_scalars() -> None:
    # A model without a DirectedGraphConvCore keeps a single configured-decay
    # group, equivalent to passing ``model.parameters()`` straight to AdamW.
    model = nn.Linear(4, 1)

    param_groups = build_line_graph_optimizer_param_groups(model, weight_decay=0.01)

    assert len(param_groups) == 1
    assert param_groups[0]["weight_decay"] == 0.01
    assert {id(p) for p in param_groups[0]["params"]} == {
        id(p) for p in model.parameters()
    }


class _NaNGradientFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        del ctx
        return value.new_zeros(())

    @staticmethod
    def backward(ctx, grad_output):
        del ctx
        return torch.full_like(grad_output, float("nan"))


class _NaNGradientLineGraphModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward_prompt_pool(self, prompt_pool: DensePromptPool, *, reduce: str = "mean"):
        del reduce
        value = _NaNGradientFunction.apply(self.scale)
        logits = value.expand(int(prompt_pool.line_graph.num_nodes))
        return logits.unsqueeze(-1), []


def test_line_graph_trainer_reports_nonfinite_parameter_gradient_names():
    trainer = LineGraphTrainer(
        _NaNGradientLineGraphModel(),
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=0,
            patience_evals=1,
            seed=3,
        ),
        device="cpu",
    )

    with pytest.raises(RuntimeError, match="Non-finite parameter gradients.*scale"):
        trainer.train({"a": _DummyStore("a", strength=1.0)})


def test_line_graph_trainer_accepts_raw_prompt_pool_support():
    model = _ToyRawLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=20,
            learning_rate=0.5,
            cases_per_step=1,
            feature_alignment_spec=FeatureAttentionAlignmentSpec(
                input_dim=12,
                feature_creation="raw_features",
                role_dim=2,
                role_slot_count=6,
            ),
            top_k=None,
            eval_every_steps=5,
            patience_evals=3,
            seed=11,
        ),
        device="cpu",
    )
    stores = {
        "raw_case": _DummyRawStore("raw_case", strength=2.0),
    }

    result = trainer.train(stores, val_stores=stores)

    assert result.losses
    assert result.validation_history
    assert result.best_step > 0
    assert result.losses[-1] < result.losses[0]
    assert "val_auroc" in result.final_metrics


def test_line_graph_trainer_tracks_best_metrics_separately_from_last_eval():
    class _ScriptedTrainer(LineGraphTrainer):
        def __init__(self) -> None:
            super().__init__(
                _ToyLineGraphModel(),
                LineGraphTrainerConfig(
                    max_steps=6,
                    learning_rate=0.05,
                    cases_per_step=1,
                    top_k=1,
                    eval_every_steps=2,
                    patience_evals=10,
                    selection_metric="cmd_minus_cpr",
                    selection_higher_is_better=False,
                    seed=0,
                ),
                device="cpu",
            )
            self._validation_metrics = iter(
                [
                    {"cmd_minus_cpr": 0.8, "val_bce": 0.8},
                    {"cmd_minus_cpr": 0.2, "val_bce": 0.2},
                    {"cmd_minus_cpr": 0.6, "val_bce": 0.6},
                ]
            )

        def validate(self, val_stores, *, validation_fns=None, validation_group_ids=None):
            del val_stores, validation_fns, validation_group_ids
            return next(self._validation_metrics)

    trainer = _ScriptedTrainer()
    stores = {"a": _DummyStore("a", strength=1.0)}

    result = trainer.train(stores, val_stores=stores)

    assert result.best_step == 4
    assert result.best_metric == 0.2
    assert result.best_metrics["cmd_minus_cpr"] == 0.2
    assert result.final_metrics["cmd_minus_cpr"] == 0.6


def test_line_graph_trainer_validates_at_max_step_when_not_on_eval_interval():
    class _ScriptedTrainer(LineGraphTrainer):
        def __init__(self) -> None:
            super().__init__(
                _ToyLineGraphModel(),
                LineGraphTrainerConfig(
                    max_steps=5,
                    learning_rate=0.05,
                    cases_per_step=1,
                    top_k=1,
                    eval_every_steps=2,
                    patience_evals=10,
                    selection_metric="cmd_minus_cpr",
                    selection_higher_is_better=False,
                    seed=0,
                ),
                device="cpu",
            )
            self._validation_metrics = iter(
                [
                    {"cmd_minus_cpr": 0.8, "val_bce": 0.8},
                    {"cmd_minus_cpr": 0.4, "val_bce": 0.4},
                    {"cmd_minus_cpr": 0.3, "val_bce": 0.3},
                ]
            )

        def validate(self, val_stores, *, validation_fns=None, validation_group_ids=None):
            del val_stores, validation_fns, validation_group_ids
            return next(self._validation_metrics)

    trainer = _ScriptedTrainer()
    stores = {"a": _DummyStore("a", strength=1.0)}

    result = trainer.train(stores, val_stores=stores)

    assert [snapshot.step for snapshot in result.validation_history] == [2, 4, 5]
    assert result.best_step == 5
    assert result.final_metrics["cmd_minus_cpr"] == 0.3


def test_line_graph_trainer_patience_zero_disables_early_stopping():
    class _ScriptedTrainer(LineGraphTrainer):
        def __init__(self) -> None:
            super().__init__(
                _ToyLineGraphModel(),
                LineGraphTrainerConfig(
                    max_steps=5,
                    learning_rate=0.05,
                    cases_per_step=1,
                    top_k=1,
                    eval_every_steps=2,
                    patience_evals=0,
                    selection_metric="cmd_minus_cpr",
                    selection_higher_is_better=False,
                    seed=0,
                ),
                device="cpu",
            )
            self._validation_metrics = iter(
                [
                    {"cmd_minus_cpr": 0.8, "val_bce": 0.8},
                    {"cmd_minus_cpr": 0.7, "val_bce": 0.7},
                    {"cmd_minus_cpr": 0.6, "val_bce": 0.6},
                ]
            )

        def validate(self, val_stores, *, validation_fns=None, validation_group_ids=None):
            del val_stores, validation_fns, validation_group_ids
            return next(self._validation_metrics)

    trainer = _ScriptedTrainer()
    stores = {"a": _DummyStore("a", strength=1.0)}

    result = trainer.train(stores, val_stores=stores)

    assert [snapshot.step for snapshot in result.validation_history] == [2, 4, 5]
    assert result.best_step == 5
    assert len(result.losses) == 5


def test_line_graph_trainer_resolves_auroc_selection_against_validation_aliases():
    class _ScriptedTrainer(LineGraphTrainer):
        def __init__(self) -> None:
            super().__init__(
                _ToyLineGraphModel(),
                LineGraphTrainerConfig(
                    max_steps=6,
                    learning_rate=0.05,
                    cases_per_step=1,
                    top_k=1,
                    eval_every_steps=2,
                    patience_evals=10,
                    selection_metric="auroc",
                    selection_higher_is_better=True,
                    seed=0,
                ),
                device="cpu",
            )
            self._validation_metrics = iter(
                [
                    {"val_auroc": 0.4, "val_bce": 0.8},
                    {"val_auroc": 0.9, "val_bce": 0.6},
                    {"val_auroc": 0.7, "val_bce": 0.4},
                ]
            )

        def validate(self, val_stores, *, validation_fns=None, validation_group_ids=None):
            del val_stores, validation_fns, validation_group_ids
            return next(self._validation_metrics)

    trainer = _ScriptedTrainer()
    stores = {"a": _DummyStore("a", strength=1.0)}

    result = trainer.train(stores, val_stores=stores)

    assert result.best_step == 4
    assert result.best_metric == 0.9
    assert result.best_metrics["val_auroc"] == 0.9
    assert result.final_metrics["val_selection_metric_missing"] == 0.0
    assert result.final_metrics["val_selection_metric_fallback_to_bce"] == 0.0
    assert result.validation_history[-1].metrics["val_selection_metric_missing"] == 0.0
    assert result.validation_history[-1].metrics["val_selection_metric_fallback_to_bce"] == 0.0


def test_line_graph_trainer_rejects_missing_selection_metric_instead_of_falling_back():
    class _ScriptedTrainer(LineGraphTrainer):
        def __init__(self) -> None:
            super().__init__(
                _ToyLineGraphModel(),
                LineGraphTrainerConfig(
                    max_steps=2,
                    learning_rate=0.05,
                    cases_per_step=1,
                    top_k=1,
                    eval_every_steps=1,
                    patience_evals=10,
                    selection_metric="cmd_minus_cpr",
                    selection_higher_is_better=False,
                    seed=0,
                ),
                device="cpu",
            )
            self._validation_metrics = iter(
                [
                    {"val_bce": 0.8},
                    {"val_bce": 0.4},
                ]
            )

        def validate(self, val_stores, *, validation_fns=None, validation_group_ids=None):
            del val_stores, validation_fns, validation_group_ids
            return next(self._validation_metrics)

    trainer = _ScriptedTrainer()
    stores = {"a": _DummyStore("a", strength=1.0)}

    with pytest.raises(RuntimeError, match="Refusing to fall back to val_bce"):
        trainer.train(stores, val_stores=stores)


def test_line_graph_trainer_validation_groups_macro_average_over_exact_classes():
    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=1,
            patience_evals=1,
            selection_metric="cmd_minus_cpr",
            selection_higher_is_better=False,
            seed=0,
        ),
        device="cpu",
    )
    stores = {
        "a": _DummyStore("a", strength=1.0),
        "b": _DummyStore("b", strength=1.0),
        "c": _DummyStore("c", strength=1.0),
    }
    validation_fns = {
        "a": lambda _logits: {"cmd_minus_cpr": 0.2},
        "b": lambda _logits: {"cmd_minus_cpr": 0.6},
        "c": lambda _logits: {"cmd_minus_cpr": 0.9},
    }

    metrics = trainer.validate(
        stores,
        validation_fns=validation_fns,
        validation_group_ids={"a": "rep1", "b": "rep1", "c": "rep2"},
    )

    assert metrics["cmd_minus_cpr"] == pytest.approx(0.65)
    assert metrics["val_group_count"] == 2.0
    assert metrics["val_selection_metric_std"] == pytest.approx(0.25)


def test_line_graph_trainer_emits_case_level_validation_progress():
    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            validation_interpbench_example_count=100,
        ),
        device="cpu",
    )
    events: list[ValidationCaseSnapshot] = []

    metrics = trainer.validate(
        {"a": _DummyStore("a", strength=1.0)},
        step=7,
        validation_case_progress_callback=events.append,
    )

    assert [event.phase for event in events] == [
        "start",
        "load_end",
        "predict_start",
        "predict_end",
        "end",
    ]
    assert all(event.step == 7 for event in events)
    assert events[0].diagnostics["support_scope"] == "sampled_eval"
    assert events[1].diagnostics["valid_contexts"] == 1
    assert events[2].diagnostics["planned_prediction_contexts"] == 1
    assert events[2].diagnostics["planned_prediction_line_nodes"] == 2
    assert events[2].diagnostics["planned_prediction_output_count"] == 2
    assert events[2].diagnostics["planned_prediction_items"] == 2
    assert events[-1].diagnostics["line_nodes"] == 2
    assert metrics["val_max_valid_contexts"] == 1.0
    assert metrics["val_max_line_nodes"] == 2.0


def test_line_graph_trainer_records_evaluation_context_batch_execution():
    model = DirGNNLineGraphClassifier(
        input_dim=4,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=1,
            dropout=0.0,
            max_context_edges_per_batch=1,
        ),
    )
    model.configure_evaluation_context_edge_budget(64)
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
        ),
        device="cpu",
    )
    events: list[ValidationCaseSnapshot] = []

    trainer.validate(
        {"a": _DummyStore("a", strength=1.0)},
        validation_case_progress_callback=events.append,
    )

    predict_end = next(event for event in events if event.phase == "predict_end")
    expected = {
        "evaluation_max_context_edges_per_batch_requested": 64,
        "evaluation_max_context_edges_per_batch_effective": 64,
        "evaluation_context_count": 1,
        "evaluation_budgeted_edges_per_context": 1,
        "evaluation_contexts_per_graph_batch": 1,
        "evaluation_graph_batch_count": 1,
        "evaluation_budgeted_edges_per_full_graph_batch": 1,
    }
    for key, value in expected.items():
        assert predict_end.diagnostics[key] == value


def test_line_graph_trainer_reports_complete_dag_repeated_edge_plan():
    class _CompleteDagStore:
        manifest = SimpleNamespace(benchmark="interpbench")

        def load_support_episode(self, split, **kwargs):
            del kwargs
            edge_index = torch.tensor(
                [[0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]],
                dtype=torch.long,
            )
            support = DensePromptPool(
                pool=FeatureBankPool.VAL_SUPPORT,
                line_graph=DirectedLineGraph(
                    edge_index=edge_index,
                    pivot_node_index=torch.arange(edge_index.shape[1]),
                    num_nodes=4,
                    graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
                ),
                dense_features=torch.zeros(3, 4, 4, dtype=torch.float32),
                node_labels=torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32),
                original_edge_index=torch.tensor(
                    [[0, 1, 2, 3], [1, 2, 3, 4]],
                    dtype=torch.long,
                ),
                position_mask=torch.ones(3, 1, dtype=torch.bool),
                clean_inputs=torch.zeros(3, 4, dtype=torch.long),
                corrupt_inputs=torch.ones(3, 4, dtype=torch.long),
            )
            return LineGraphEpisode(
                benchmark="interpbench",
                case_id="complete",
                split=split,
                support=support,
                query=support,
                behavior=None,
            )

    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(max_steps=1, top_k=1),
        device="cpu",
    )
    events: list[ValidationCaseSnapshot] = []

    metrics = trainer.validate(
        {"complete": _CompleteDagStore()},
        validation_case_progress_callback=events.append,
    )

    predict_start = next(event for event in events if event.phase == "predict_start")
    assert predict_start.diagnostics["graph_connectivity"] == GRAPH_CONNECTIVITY_COMPLETE_DAG
    assert (
        predict_start.diagnostics["planned_prediction_graph_connectivity"]
        == GRAPH_CONNECTIVITY_COMPLETE_DAG
    )
    assert predict_start.diagnostics["planned_prediction_line_nodes"] == 4
    assert predict_start.diagnostics["planned_prediction_line_edges"] == 6
    assert predict_start.diagnostics["planned_prediction_contexts"] == 3
    assert predict_start.diagnostics["estimated_repeated_line_edges"] == 18
    assert predict_start.diagnostics[
        "estimated_repeated_line_edges_with_self_loops"
    ] == 30
    assert metrics["val_max_line_edges"] == 6.0


def test_line_graph_trainer_forwards_implicit_complete_dag_to_prediction():
    topological_order = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    class _ImplicitCompleteDagStore:
        manifest = SimpleNamespace(benchmark="interpbench")

        def __init__(self) -> None:
            self.load_split = None
            self.load_kwargs = None
            self.returned_line_graph = None

        def load_support_episode(self, split, **kwargs):
            self.load_split = split
            self.load_kwargs = dict(kwargs)
            self.returned_line_graph = DirectedLineGraph(
                edge_index=torch.empty((2, 0), dtype=torch.long),
                pivot_node_index=torch.empty((0,), dtype=torch.long),
                num_nodes=4,
                graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
                topological_order=topological_order.clone(),
                complete_dag_materialized=False,
            )
            support = DensePromptPool(
                pool=FeatureBankPool.VAL_SUPPORT,
                line_graph=self.returned_line_graph,
                dense_features=torch.zeros(1, 4, 4, dtype=torch.float32),
                node_labels=torch.tensor(
                    [1.0, 0.0, 1.0, 0.0],
                    dtype=torch.float32,
                ),
                original_edge_index=torch.tensor(
                    [[0, 1, 2, 3], [1, 2, 3, 4]],
                    dtype=torch.long,
                ),
                position_mask=torch.ones(1, 1, dtype=torch.bool),
                clean_inputs=torch.zeros(1, 4, dtype=torch.long),
                corrupt_inputs=torch.ones(1, 4, dtype=torch.long),
            )
            return LineGraphEpisode(
                benchmark="interpbench",
                case_id="implicit-complete",
                split=split,
                support=support,
                query=support,
                behavior=None,
            )

    class _TopologyCapturingModel(_ToyLineGraphModel):
        def __init__(self) -> None:
            super().__init__()
            self.seen_line_graph = None

        def forward_prompt_pool(
            self,
            prompt_pool: DensePromptPool,
            *,
            reduce: str = "mean",
        ):
            self.seen_line_graph = prompt_pool.line_graph
            return super().forward_prompt_pool(prompt_pool, reduce=reduce)

    store = _ImplicitCompleteDagStore()
    model = _TopologyCapturingModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            top_k=1,
            graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
            materialize_complete_dag=False,
        ),
        device="cpu",
    )

    metrics = trainer.validate({"implicit-complete": store})

    assert store.load_split is LineGraphSplit.VAL
    assert store.load_kwargs is not None
    assert store.load_kwargs["graph_connectivity"] == GRAPH_CONNECTIVITY_COMPLETE_DAG
    assert store.load_kwargs["materialize_complete_dag"] is False
    assert store.returned_line_graph is not None
    assert model.seen_line_graph is store.returned_line_graph
    assert model.seen_line_graph.edge_index.shape == (2, 0)
    assert (
        model.seen_line_graph.graph_connectivity
        == GRAPH_CONNECTIVITY_COMPLETE_DAG
    )
    assert model.seen_line_graph.complete_dag_materialized is False
    assert model.seen_line_graph.topological_order is not None
    assert torch.equal(model.seen_line_graph.topological_order, topological_order)
    assert metrics["val_max_line_edges"] == 0.0


def test_line_graph_trainer_predict_start_reports_tiny_batch_plan():
    model = _ToyLineGraphModel()
    model.aligner = SimpleNamespace(config=SimpleNamespace(max_batch_size=1))
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
        ),
        device="cpu",
    )
    events: list[ValidationCaseSnapshot] = []

    trainer.validate(
        {"a": _DummyStore("a", strength=1.0)},
        validation_case_progress_callback=events.append,
    )

    predict_start = next(event for event in events if event.phase == "predict_start")
    assert predict_start.diagnostics["estimated_feature_attention_max_batch_size"] == 1
    assert predict_start.diagnostics["estimated_feature_attention_item_batches"] == 2
    assert "support-shape estimate" in str(
        predict_start.diagnostics["estimated_feature_attention_basis"]
    )


def test_line_graph_trainer_predict_start_separates_raw_prediction_and_attention_estimates():
    model = _ToyRawLineGraphModel()
    model.aligner = SimpleNamespace(config=SimpleNamespace(max_batch_size=2))
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            feature_alignment_spec=FeatureAttentionAlignmentSpec(
                input_dim=12,
                feature_creation="raw_features",
                role_dim=2,
                role_slot_count=6,
            ),
            top_k=None,
        ),
        device="cpu",
    )
    events: list[ValidationCaseSnapshot] = []

    trainer.validate(
        {"raw_case": _DummyRawStore("raw_case", strength=2.0)},
        validation_case_progress_callback=events.append,
    )

    predict_start = next(event for event in events if event.phase == "predict_start")
    assert predict_start.diagnostics["planned_prediction_contexts"] == 1
    assert predict_start.diagnostics["planned_prediction_output_count"] == 2
    assert predict_start.diagnostics["planned_prediction_items"] == 2
    assert predict_start.diagnostics["estimated_feature_attention_object_count"] == 5
    assert predict_start.diagnostics["estimated_feature_attention_group_count"] == 1
    assert predict_start.diagnostics["estimated_feature_attention_independent_items"] == 5
    assert predict_start.diagnostics["estimated_feature_attention_item_batches"] == 3


def test_line_graph_trainer_emits_validation_case_exception_progress():
    class _FailingStore(_DummyStore):
        def load_support_episode(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError("load failed")

    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(max_steps=1, top_k=1),
        device="cpu",
    )
    events: list[ValidationCaseSnapshot] = []

    with pytest.raises(RuntimeError, match="load failed"):
        trainer.validate(
            {"a": _FailingStore("a", strength=1.0)},
            step=11,
            validation_case_progress_callback=events.append,
        )

    assert [event.phase for event in events] == ["start", "exception"]
    assert events[-1].case_id == "a"
    assert events[-1].diagnostics["stage"] == "load_support"
    assert events[-1].diagnostics["error_type"] == "RuntimeError"


def test_line_graph_trainer_emits_predict_exception_with_support_diagnostics():
    class _FailingPredictTrainer(LineGraphTrainer):
        def _episode_logits(self, episode):
            del episode
            raise RuntimeError("predict failed")

    model = _ToyLineGraphModel()
    trainer = _FailingPredictTrainer(
        model,
        LineGraphTrainerConfig(max_steps=1, top_k=1),
        device="cpu",
    )
    events: list[ValidationCaseSnapshot] = []

    with pytest.raises(RuntimeError, match="predict failed"):
        trainer.validate(
            {"a": _DummyStore("a", strength=1.0)},
            step=13,
            validation_case_progress_callback=events.append,
        )

    assert [event.phase for event in events] == [
        "start",
        "load_end",
        "predict_start",
        "exception",
    ]
    exception = events[-1]
    assert exception.case_id == "a"
    assert exception.diagnostics["stage"] == "predict"
    assert exception.diagnostics["error_type"] == "RuntimeError"
    assert exception.diagnostics["valid_contexts"] == 1
    assert exception.diagnostics["line_nodes"] == 2
    assert exception.diagnostics["stage_diagnostics"]["load"]["stage"] == "load_support"
    assert exception.diagnostics["stage_diagnostics"]["predict_start"]["stage"] == "predict"
    assert "support_load_s" in exception.diagnostics["stage_diagnostics"]["load"]


def test_line_graph_trainer_without_validation_keeps_trained_weights():
    model = _ToyLineGraphModel()
    initial_weight = model.linear.weight.detach().clone()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=5,
            learning_rate=0.2,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=0,
            seed=3,
        ),
        device="cpu",
    )
    stores = {"a": _DummyStore("a", strength=2.0)}

    result = trainer.train(stores)

    assert result.validation_history == []
    assert torch.isnan(torch.tensor(result.best_metric))
    assert result.best_step == 5
    assert len(result.train_history) == 5
    assert not torch.allclose(model.linear.weight.detach(), initial_weight)


def test_line_graph_trainer_uses_support_only_loading_for_train_and_val():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength)
            self.support_calls: list[tuple[LineGraphSplit, int | None]] = []

        def load_episode(self, *args, **kwargs):
            raise AssertionError("train/validate should not load full episodes")

        def load_support_episode(
            self,
            split: LineGraphSplit,
            *,
            alignment_spec=None,
            top_k=None,
            device="cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            graph_connectivity: str | None = None,
        ):
            self.support_calls.append((split, interpbench_eval_example_count))
            del alignment_spec
            del interpbench_eval_example_count
            del support_materialize_batch_size
            del graph_connectivity
            return _DummyStore.load_support_episode(self, split, top_k=top_k, device=device)

    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=2,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=1,
            patience_evals=5,
            selection_metric="val_bce",
            selection_higher_is_better=False,
            seed=5,
        ),
        device="cpu",
    )
    store = _SupportOnlyStore("a", strength=2.0)

    trainer.train({"a": store}, val_stores={"a": store})

    assert store.support_calls.count((LineGraphSplit.TRAIN, None)) == 2
    assert store.support_calls.count((LineGraphSplit.VAL, None)) == 2


def test_line_graph_trainer_can_opt_into_sampled_interpbench_validation():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength)
            self.support_calls: list[tuple[LineGraphSplit, int | None]] = []

        def load_support_episode(
            self,
            split: LineGraphSplit,
            *,
            alignment_spec=None,
            top_k=None,
            device="cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            graph_connectivity: str | None = None,
        ):
            self.support_calls.append((split, interpbench_eval_example_count))
            del alignment_spec
            del support_materialize_batch_size
            del graph_connectivity
            return _DummyStore.load_support_episode(self, split, top_k=top_k, device=device)

    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=1,
            patience_evals=5,
            selection_metric="val_bce",
            selection_higher_is_better=False,
            seed=5,
            validation_interpbench_example_count=100,
        ),
        device="cpu",
    )
    store = _SupportOnlyStore("a", strength=2.0)

    trainer.train({"a": store}, val_stores={"a": store})

    assert (LineGraphSplit.VAL, 100) in store.support_calls


def test_line_graph_trainer_forwards_support_example_limit_to_support_loader():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength)
            self.support_limits: list[tuple[LineGraphSplit, int | None]] = []

        def load_support_episode(
            self,
            split: LineGraphSplit,
            *,
            alignment_spec=None,
            top_k=None,
            device="cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            support_example_limit: int | None = None,
            graph_connectivity: str | None = None,
        ):
            self.support_limits.append((split, support_example_limit))
            del alignment_spec
            del interpbench_eval_example_count
            del support_materialize_batch_size
            del graph_connectivity
            return _DummyStore.load_support_episode(self, split, top_k=top_k, device=device)

    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=1,
            patience_evals=5,
            selection_metric="val_bce",
            selection_higher_is_better=False,
            seed=5,
            support_example_limit=4,
        ),
        device="cpu",
    )
    store = _SupportOnlyStore("a", strength=2.0)

    trainer.train({"a": store}, val_stores={"a": store})

    assert (LineGraphSplit.TRAIN, 4) in store.support_limits
    assert (LineGraphSplit.VAL, 4) in store.support_limits


def test_line_graph_trainer_sampled_validation_ignores_support_example_limit():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength)
            self.support_calls: list[tuple[LineGraphSplit, int | None, int | None]] = []

        def load_support_episode(
            self,
            split: LineGraphSplit,
            *,
            alignment_spec=None,
            top_k=None,
            device="cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            support_example_limit: int | None = None,
            graph_connectivity: str | None = None,
        ):
            self.support_calls.append((split, interpbench_eval_example_count, support_example_limit))
            del alignment_spec
            del support_materialize_batch_size
            del graph_connectivity
            return _DummyStore.load_support_episode(self, split, top_k=top_k, device=device)

    model = _ToyLineGraphModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=1,
            patience_evals=5,
            selection_metric="val_bce",
            selection_higher_is_better=False,
            seed=5,
            support_example_limit=4,
            validation_interpbench_example_count=100,
        ),
        device="cpu",
    )
    store = _SupportOnlyStore("a", strength=2.0)

    trainer.train({"a": store}, val_stores={"a": store})

    assert (LineGraphSplit.TRAIN, None, 4) in store.support_calls
    assert (LineGraphSplit.VAL, 100, None) in store.support_calls


def test_line_graph_validation_releases_case_support_before_next_load():
    previous_support_ref: weakref.ReferenceType[DensePromptPool] | None = None

    class _EphemeralSupportStore:
        def __init__(self, case_id: str, strength: float) -> None:
            self.case_id = case_id
            self.strength = strength
            self.manifest = SimpleNamespace(benchmark="interpbench")

        def load_support_episode(
            self,
            split: LineGraphSplit,
            *,
            alignment_spec=None,
            top_k=None,
            device: str | torch.device = "cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            support_example_limit: int | None = None,
            graph_connectivity: str | None = None,
        ) -> LineGraphEpisode:
            nonlocal previous_support_ref
            del alignment_spec
            del top_k
            del interpbench_eval_example_count
            del support_materialize_batch_size
            del support_example_limit
            del graph_connectivity
            gc.collect()
            if previous_support_ref is not None:
                assert previous_support_ref() is None
            support = _make_dense_pool(
                pool=FeatureBankPool.VAL_SUPPORT,
                positive_strength=self.strength,
            )
            target = torch.device(device)
            previous_support_ref = weakref.ref(support)
            return LineGraphEpisode(
                benchmark="interpbench",
                case_id=self.case_id,
                split=split,
                support=support,
                query=support,
                behavior=_DummyBehaviorPool(
                    pool=FeatureBankPool.VAL_BEHAVIOR,
                    clean_inputs=support.clean_inputs[:0].clone(),
                    corrupt_inputs=support.corrupt_inputs[:0].clone(),
                    baseline_outputs=torch.empty(0, dtype=torch.float32, device=target),
                ),
            )

    trainer = LineGraphTrainer(
        _ToyLineGraphModel(),
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=1,
            patience_evals=5,
            selection_metric="val_bce",
            selection_higher_is_better=False,
            seed=5,
            validation_interpbench_example_count=100,
        ),
        device="cpu",
    )

    trainer.validate(
        {
            "a": _EphemeralSupportStore("a", 2.0),
            "b": _EphemeralSupportStore("b", 1.5),
        }
    )

    gc.collect()
    assert previous_support_ref is not None
    assert previous_support_ref() is None


def test_line_graph_trainer_drops_dense_top_k_for_modular_support_loading():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength)
            self.calls: list[tuple[LineGraphSplit, object | None, int | None]] = []

        def load_episode(self, *args, **kwargs):
            raise AssertionError("train/validate should not load full episodes")

        def load_support_episode(
            self,
            split: LineGraphSplit,
            *,
            alignment_spec=None,
            top_k=None,
            device="cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            graph_connectivity: str | None = None,
        ):
            self.calls.append((split, alignment_spec, top_k))
            del device
            del interpbench_eval_example_count
            del support_materialize_batch_size
            del graph_connectivity
            return _DummyStore.load_support_episode(self, split, top_k=None, device="cpu")

    model = _ToyLineGraphModel()
    alignment_spec = FeatureAttentionAlignmentSpec(
        input_dim=12,
        feature_creation="raw_features",
        role_dim=2,
        role_slot_count=6,
    )
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            feature_alignment_spec=alignment_spec,
            top_k=16,
            eval_every_steps=1,
            patience_evals=5,
            selection_metric="val_bce",
            selection_higher_is_better=False,
            seed=7,
        ),
        device="cpu",
    )
    store = _SupportOnlyStore("a", strength=2.0)

    trainer.train({"a": store}, val_stores={"a": store})

    assert store.calls
    assert all(call[1] == alignment_spec for call in store.calls)
    assert all(call[2] is None for call in store.calls)
