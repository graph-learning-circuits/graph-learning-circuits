from __future__ import annotations

import copy
import gc
import math
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mi.data.feature_bank import FeatureBankPool
from mi.data.feature_bank_dataset import (
    FeatureBankEpisode,
    FeatureBankSplit,
    RawPromptPool,
)
from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
    OfficialInterpBenchPromotedEdgeGroups,
)
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.edge_payload import EdgeShapeGroupPayload
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.feature_alignment import FeatureAttentionAlignmentSpec
from mi.importance.learned.backends.directed_graph_adapter import (
    DirectedGraphConvCore,
    DirGNNConfig,
    DirGNNLineGraphClassifier,
)
from mi.importance.training.graph_trainer import (
    LineGraphTrainer,
    LineGraphTrainerConfig,
    _clip_grad_norm_l2_with_float64_fallback,
    _largest_gradient_summaries,
    build_line_graph_optimizer_param_groups,
)


def _edge_records(
    node_names: tuple[str, ...],
    edge_index: torch.Tensor,
) -> tuple[RawGraphEdgeRecord, ...]:
    """Build edge records with residual stream hooks for the fixture edges."""
    return tuple(
        RawGraphEdgeRecord(
            edge_idx=edge_idx,
            src_idx=int(edge_index[0, edge_idx].item()),
            dst_idx=int(edge_index[1, edge_idx].item()),
            src_name=node_names[int(edge_index[0, edge_idx].item())],
            dst_name=node_names[int(edge_index[1, edge_idx].item())],
            src_module_name=f"blocks.{edge_idx}.hook_resid_post",
            dst_module_name=f"blocks.{edge_idx + 1}.hook_resid_pre",
            src_head_idx=None,
            dst_head_idx=None,
            write_matrix=torch.eye(2, dtype=torch.float32),
            read_matrix=torch.eye(2, dtype=torch.float32),
        )
        for edge_idx in range(int(edge_index.shape[1]))
    )


def _make_raw_pool(
    *,
    pool: FeatureBankPool,
    positive_strength: float,
    raw_graph: RawGraphArtifact | None = None,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    num_examples: int = 1,
) -> RawPromptPool:
    if raw_graph is None:
        node_names = ("n0", "n1", "n2")
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        raw_graph = RawGraphArtifact(
            edge_index=edge_index,
            ground_truth_mask=torch.tensor([1.0, 0.0], dtype=torch.float32),
            node_names=node_names,
            edge_records=_edge_records(node_names, edge_index),
            num_nodes=3,
            num_edges=2,
        )
    labels = raw_graph.ground_truth_mask
    num_edges = int(raw_graph.num_edges)
    position_mask = torch.ones(num_examples, 1, dtype=torch.bool)
    shape = (num_examples, 1, num_edges, 1)
    source_clean = ((2 * labels - 1) * positive_strength).reshape(1, 1, num_edges, 1)
    return RawPromptPool(
        pool=pool,
        raw_graph=raw_graph,
        graph_connectivity=graph_connectivity,
        node_labels=labels,
        group_payloads=(
            EdgeShapeGroupPayload(
                group_index=0,
                edge_indices=torch.arange(num_edges, dtype=torch.long),
                edge_source_state_indices=torch.arange(num_edges, dtype=torch.long),
                edge_dest_state_indices=torch.arange(num_edges, dtype=torch.long),
                source_clean=source_clean.expand(shape).clone(),
                source_corrupt=torch.zeros(shape),
                dest_grad=torch.zeros(shape),
                position_mask=position_mask,
            ),
        ),
        position_mask=position_mask,
        clean_inputs=torch.tensor(
            [[positive_strength, positive_strength + 1.0]]
        ).repeat(num_examples, 1),
        corrupt_inputs=torch.zeros(num_examples, 2),
    )


def _move_raw_pool(pool: RawPromptPool, target: torch.device) -> RawPromptPool:
    return RawPromptPool(
        pool=pool.pool,
        raw_graph=RawGraphArtifact(
            edge_index=pool.raw_graph.edge_index.to(target),
            ground_truth_mask=None
            if pool.raw_graph.ground_truth_mask is None
            else pool.raw_graph.ground_truth_mask.to(target),
            node_names=pool.raw_graph.node_names,
            edge_records=pool.raw_graph.edge_records,
            num_nodes=pool.raw_graph.num_nodes,
            num_edges=pool.raw_graph.num_edges,
        ),
        graph_connectivity=pool.graph_connectivity,
        node_labels=None if pool.node_labels is None else pool.node_labels.to(target),
        group_payloads=tuple(
            EdgeShapeGroupPayload(
                group_index=payload.group_index,
                edge_indices=payload.edge_indices.to(target),
                edge_source_state_indices=payload.edge_source_state_indices.to(target),
                edge_dest_state_indices=payload.edge_dest_state_indices.to(target),
                source_clean=None
                if payload.source_clean is None
                else payload.source_clean.to(target),
                source_corrupt=None
                if payload.source_corrupt is None
                else payload.source_corrupt.to(target),
                dest_grad=payload.dest_grad.to(target),
                position_mask=payload.position_mask.to(target),
                source_clean_token_ids=None
                if payload.source_clean_token_ids is None
                else payload.source_clean_token_ids.to(target),
                source_corrupt_token_ids=None
                if payload.source_corrupt_token_ids is None
                else payload.source_corrupt_token_ids.to(target),
                source_vocab_size=payload.source_vocab_size,
                source_pos_size=payload.source_pos_size,
            )
            for payload in pool.group_payloads
        ),
        position_mask=pool.position_mask.to(target),
        clean_inputs=pool.clean_inputs.to(target),
        corrupt_inputs=pool.corrupt_inputs.to(target),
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
    def __init__(
        self, case_id: str, strength: float, *, benchmark: str = "mib"
    ) -> None:
        self.case_id = case_id
        self.manifest = SimpleNamespace(benchmark=benchmark)
        self.train_episode = FeatureBankEpisode(
            benchmark=benchmark,
            case_id=case_id,
            split=FeatureBankSplit.TRAIN,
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
                clean_inputs=torch.zeros(1, 4, dtype=torch.long),
                corrupt_inputs=torch.ones(1, 4, dtype=torch.long),
                baseline_outputs=torch.zeros(1, 2, dtype=torch.float32),
            ),
        )
        self.val_episode = FeatureBankEpisode(
            benchmark=benchmark,
            case_id=case_id,
            split=FeatureBankSplit.VAL,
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
                clean_inputs=torch.zeros(1, 4, dtype=torch.long),
                corrupt_inputs=torch.ones(1, 4, dtype=torch.long),
                baseline_outputs=torch.zeros(1, 2, dtype=torch.float32),
            ),
        )

    def load_episode(
        self,
        split: FeatureBankSplit,
        *,
        alignment_spec=None,
        device: str | torch.device = "cpu",
        graph_connectivity: str | None = None,
    ) -> FeatureBankEpisode:
        del alignment_spec
        del graph_connectivity
        episode = (
            self.train_episode if split is FeatureBankSplit.TRAIN else self.val_episode
        )
        target = torch.device(device)

        return FeatureBankEpisode(
            benchmark=episode.benchmark,
            case_id=episode.case_id,
            split=episode.split,
            support=_move_raw_pool(episode.support, target),
            query=_move_raw_pool(episode.query, target),
            behavior=episode.behavior,
        )

    def load_support_episode(
        self,
        split: FeatureBankSplit,
        *,
        alignment_spec=None,
        device: str | torch.device = "cpu",
        interpbench_eval_example_count: int | None = None,
        support_materialize_batch_size: int | None = None,
        graph_connectivity: str | None = None,
    ) -> FeatureBankEpisode:
        del alignment_spec
        del interpbench_eval_example_count
        del support_materialize_batch_size
        del graph_connectivity
        episode = (
            self.train_episode if split is FeatureBankSplit.TRAIN else self.val_episode
        )
        target = torch.device(device)
        support = _DummyStore.load_episode(self, split, device=device).support
        return FeatureBankEpisode(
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

    def forward_prompt_pool(self, prompt_pool: RawPromptPool, *, reduce: str = "mean"):
        if reduce != "mean":
            raise AssertionError(f"Unexpected reduce mode {reduce!r}")
        return self.linear(
            torch.nn.functional.pad(
                prompt_pool.group_payloads[0].source_clean.mean(dim=(0, 1)), (0, 3)
            )
        ), []


class _DummyRawStore:
    def __init__(
        self, case_id: str, strength: float, *, benchmark: str = "mib"
    ) -> None:
        self.case_id = case_id
        self.manifest = SimpleNamespace(benchmark=benchmark)
        self.train_episode = FeatureBankEpisode(
            benchmark=benchmark,
            case_id=case_id,
            split=FeatureBankSplit.TRAIN,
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
        self.val_episode = FeatureBankEpisode(
            benchmark=benchmark,
            case_id=case_id,
            split=FeatureBankSplit.VAL,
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
        split: FeatureBankSplit,
        *,
        alignment_spec=None,
        device: str | torch.device = "cpu",
        interpbench_eval_example_count: int | None = None,
        support_materialize_batch_size: int | None = None,
        graph_connectivity: str | None = None,
    ) -> FeatureBankEpisode:
        del alignment_spec
        del interpbench_eval_example_count
        del support_materialize_batch_size
        del graph_connectivity
        target = torch.device(device)
        episode = (
            self.train_episode if split is FeatureBankSplit.TRAIN else self.val_episode
        )
        support = episode.support
        assert isinstance(support, RawPromptPool)
        moved_support = _move_raw_pool(support, target)
        return FeatureBankEpisode(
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


# Each promoted edge has one raw edge, so the tests in this file do not depend on
# InterpBench's head-promotion rule.
_TOY_PROMOTED_EDGE_GROUPS = OfficialInterpBenchPromotedEdgeGroups(
    raw_edge_count=2,
    promoted_edge_identities=(("src", None, "head0", 0), ("src", None, "head1", 1)),
    constituent_edge_indices=((0,), (1,)),
    dropped_edge_indices=(),
)


def _toy_official_promoted_edge_metrics(logits: torch.Tensor) -> dict[str, float]:
    """Replace the InterpBench evaluation callback in tests."""
    return {
        OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: float(
            torch.sigmoid(logits).mean().item()
        )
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

        def validate(
            self, val_stores, *, validation_fns=None, validation_group_ids=None
        ):
            del val_stores, validation_fns, validation_group_ids
            return next(self._validation_metrics)

    stores = {"a": _DummyStore("a", strength=1.0)}

    result = _ScriptedTrainer().train(stores, val_stores=stores)

    assert result.best_step == 1
    assert result.best_metric == 0.5
    assert len(result.losses) == 2


def test_line_graph_trainer_learns_case_balanced_masks():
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
    assert "train/auroc" not in result.train_history[0].metrics
    assert "train/f1" not in result.train_history[0].metrics
    assert result.train_history[0].metrics["train/case_count"] == 2.0
    assert "val_runtime_s" in result.validation_history[0].metrics
    assert "val_case_count" in result.validation_history[0].metrics
    assert "val_support_load_s" in result.validation_history[0].metrics
    assert "val_predict_s" in result.validation_history[0].metrics
    assert "val_official_evaluation_wall_s" in result.validation_history[0].metrics
    assert "val_official_evaluation_s" in result.validation_history[0].metrics
    assert "val_selection_metric_std" in result.validation_history[0].metrics
    assert "val_cmd_minus_cpr_std" in result.validation_history[0].metrics
    assert result.validation_history[0].metrics["val_callbacks_built"] == 2.0
    assert result.validation_history[0].metrics["val_callback_build_s"] == 0.5
    assert (
        result.validation_history[0].metrics["val_official_evaluation_wall_s"]
        >= result.validation_history[0].metrics["val_official_evaluation_s"]
    )
    assert result.validation_history[0].metrics[
        "val_official_evaluation_s"
    ] == pytest.approx(
        max(
            0.0,
            result.validation_history[0].metrics["val_official_evaluation_wall_s"]
            - result.validation_history[0].metrics["val_callback_build_s"],
        )
    )
    assert [snapshot.step for snapshot in validation_progress] == [
        snapshot.step for snapshot in result.validation_history
    ]
    assert "val_runtime_s" in validation_progress[0].metrics

    model.eval()
    with torch.no_grad():
        episode = stores["a"].load_episode(FeatureBankSplit.VAL, device="cpu")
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
            FeatureBankSplit.TRAIN,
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

    assert actual_result.losses == pytest.approx(
        [float(expected_batch_loss.detach().item())]
    )
    for actual, expected in zip(
        actual_model.state_dict().values(),
        expected_model.state_dict().values(),
        strict=True,
    ):
        assert torch.allclose(actual, expected)


def test_line_graph_optimizer_excludes_residual_scalars_from_weight_decay() -> None:
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=5, out_channels=1, num_layers=2, dropout=0.0
        ),
    )
    configured_weight_decay = 0.123

    param_groups = build_line_graph_optimizer_param_groups(
        model,
        weight_decay=configured_weight_decay,
    )

    # The excluded parameters are the alpha1 and alpha2 scalars of every
    # DirectedGraphConvCore.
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
    # A model without a DirectedGraphConvCore gets one group with the configured
    # weight decay, as if ``model.parameters()`` were passed to AdamW.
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

    def forward_prompt_pool(self, prompt_pool: RawPromptPool, *, reduce: str = "mean"):
        del reduce
        value = _NaNGradientFunction.apply(self.scale)
        logits = value.expand(int(prompt_pool.raw_graph.num_edges))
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


def test_gradient_clipping_preserves_native_path_for_ordinary_gradients() -> None:
    actual = nn.Linear(2, 1, bias=False)
    expected = copy.deepcopy(actual)
    actual.weight.grad = torch.tensor([[3.0, 4.0]])
    expected.weight.grad = actual.weight.grad.clone()

    expected_norm = torch.nn.utils.clip_grad_norm_(expected.parameters(), 1.0)
    actual_norm, used_float64 = _clip_grad_norm_l2_with_float64_fallback(
        tuple(actual.parameters()),
        1.0,
        largest_gradients=_largest_gradient_summaries(actual),
    )

    assert not used_float64
    assert actual_norm == float(expected_norm.item())
    assert torch.equal(actual.weight.grad, expected.weight.grad)


def test_gradient_clipping_uses_float64_for_finite_float32_norm_overflow() -> None:
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.full_like(model.weight, 1.75e19)

    grad_norm, used_float64 = _clip_grad_norm_l2_with_float64_fallback(
        tuple(model.parameters()),
        1.0,
        largest_gradients=_largest_gradient_summaries(model),
    )

    assert used_float64
    assert math.isfinite(grad_norm)
    assert grad_norm == pytest.approx(math.sqrt(2.0) * 1.75e19)
    assert torch.linalg.vector_norm(model.weight.grad).item() == pytest.approx(1.0)
    assert torch.count_nonzero(model.weight.grad).item() == 2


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
            selection_metric="val_bce",
            selection_higher_is_better=False,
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
    assert "val_bce" in result.final_metrics
    assert result.final_metrics["supervised_edge_count"] == 2.0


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

        def validate(
            self, val_stores, *, validation_fns=None, validation_group_ids=None
        ):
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

        def validate(
            self, val_stores, *, validation_fns=None, validation_group_ids=None
        ):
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

        def validate(
            self, val_stores, *, validation_fns=None, validation_group_ids=None
        ):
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

        def validate(
            self, val_stores, *, validation_fns=None, validation_group_ids=None
        ):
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
    assert (
        result.validation_history[-1].metrics["val_selection_metric_fallback_to_bce"]
        == 0.0
    )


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

        def validate(
            self, val_stores, *, validation_fns=None, validation_group_ids=None
        ):
            del val_stores, validation_fns, validation_group_ids
            return next(self._validation_metrics)

    trainer = _ScriptedTrainer()
    stores = {"a": _DummyStore("a", strength=1.0)}

    with pytest.raises(RuntimeError, match="do not contain the selection metric"):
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
    assert metrics.case_metrics["a"]["cmd_minus_cpr"] == pytest.approx(0.2)
    assert metrics.case_group_ids == {
        "a": "rep1",
        "b": "rep1",
        "c": "rep2",
    }


def test_line_graph_trainer_records_corrected_cases_through_the_ordinary_interface():
    trainer = LineGraphTrainer(
        _ToyRawLineGraphModel(),
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            top_k=1,
            eval_every_steps=1,
            patience_evals=1,
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            selection_higher_is_better=True,
            seed=0,
        ),
        device="cpu",
    )
    stores = {
        "3": _DummyRawStore("3", strength=1.0, benchmark="interpbench"),
        "138": _DummyRawStore("138", strength=1.0, benchmark="interpbench"),
    }
    trainer._interpbench_groups = lambda _episode: _TOY_PROMOTED_EDGE_GROUPS
    validation_fns = {
        case_id: _toy_official_promoted_edge_metrics for case_id in stores
    }

    result = trainer.train(
        stores,
        val_stores=stores,
        validation_fns=validation_fns,
    )

    assert set(result.best_case_metrics) == set(stores)
    assert set(result.final_case_metrics) == set(stores)
    assert result.validation_case_group_ids == {
        "3": "3",
        "138": "138",
    }
    assert set(result.validation_history[0].case_metrics) == set(stores)
    assert all(
        OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC in metrics
        and "auroc" not in metrics
        and "val_auroc" not in metrics
        for metrics in result.validation_history[0].case_metrics.values()
    )


@pytest.mark.parametrize(
    "validation_fns",
    [
        None,
        {"138": lambda _logits: {"auroc": 0.5}},
    ],
)
def test_interpbench_validation_rejects_missing_or_raw_metric_callbacks(
    validation_fns,
):
    trainer = LineGraphTrainer(
        _ToyRawLineGraphModel(),
        LineGraphTrainerConfig(
            max_steps=1,
            cases_per_step=1,
            eval_every_steps=1,
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        ),
        device="cpu",
    )
    trainer._interpbench_groups = lambda _episode: _TOY_PROMOTED_EDGE_GROUPS
    stores = {"138": _DummyRawStore("138", 1.0, benchmark="interpbench")}

    with pytest.raises(
        RuntimeError, match="requires an evaluation callback|did not return"
    ):
        trainer.train(
            stores,
            val_stores=stores,
            validation_fns=validation_fns,
        )


def test_line_graph_trainer_forwards_fully_connected_connectivity_to_prediction():
    node_names = ("n0", "n1", "n2", "n3", "n4")

    class _FullyConnectedStore:
        manifest = SimpleNamespace(benchmark="mib")

        def __init__(self) -> None:
            self.load_split = None
            self.load_kwargs = None
            self.returned_raw_graph = None

        def load_support_episode(self, split, **kwargs):
            self.load_split = split
            self.load_kwargs = dict(kwargs)
            original_edge_index = torch.tensor(
                [[2, 0, 3, 1], [0, 3, 1, 4]],
                dtype=torch.long,
            )
            self.returned_raw_graph = RawGraphArtifact(
                edge_index=original_edge_index,
                ground_truth_mask=torch.tensor(
                    [1.0, 0.0, 1.0, 0.0], dtype=torch.float32
                ),
                node_names=node_names,
                edge_records=_edge_records(node_names, original_edge_index),
                num_nodes=5,
                num_edges=4,
            )
            support = _make_raw_pool(
                pool=FeatureBankPool.VAL_SUPPORT,
                positive_strength=0.0,
                raw_graph=self.returned_raw_graph,
                graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
            )
            return FeatureBankEpisode(
                benchmark="mib",
                case_id="implicit-complete",
                split=split,
                support=support,
                query=support,
                behavior=None,
            )

    class _TopologyCapturingModel(_ToyLineGraphModel):
        def __init__(self) -> None:
            super().__init__()
            self.seen_raw_graph = None
            self.seen_graph_connectivity = None

        def forward_prompt_pool(
            self,
            prompt_pool: RawPromptPool,
            *,
            reduce: str = "mean",
        ):
            self.seen_raw_graph = prompt_pool.raw_graph
            self.seen_graph_connectivity = prompt_pool.graph_connectivity
            return super().forward_prompt_pool(prompt_pool, reduce=reduce)

    store = _FullyConnectedStore()
    model = _TopologyCapturingModel()
    trainer = LineGraphTrainer(
        model,
        LineGraphTrainerConfig(
            max_steps=1,
            top_k=1,
            graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
        ),
        device="cpu",
    )

    trainer.validate({"fully-connected": store})

    assert store.load_split is FeatureBankSplit.VAL
    assert store.load_kwargs is not None
    assert store.load_kwargs["graph_connectivity"] == GRAPH_CONNECTIVITY_FULLY_CONNECTED
    assert store.returned_raw_graph is not None
    assert model.seen_raw_graph is store.returned_raw_graph
    assert model.seen_graph_connectivity == GRAPH_CONNECTIVITY_FULLY_CONNECTED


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
            self.support_calls: list[tuple[FeatureBankSplit, int | None]] = []

        def load_episode(self, *args, **kwargs):
            raise AssertionError(
                "Training and validation should not load full episodes."
            )

        def load_support_episode(
            self,
            split: FeatureBankSplit,
            *,
            alignment_spec=None,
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
            return _DummyStore.load_support_episode(self, split, device=device)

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

    assert store.support_calls.count((FeatureBankSplit.TRAIN, None)) == 2
    assert store.support_calls.count((FeatureBankSplit.VAL, None)) == 2


def test_line_graph_trainer_can_opt_into_sampled_interpbench_validation():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength, benchmark="interpbench")
            self.support_calls: list[tuple[FeatureBankSplit, int | None]] = []

        def load_support_episode(
            self,
            split: FeatureBankSplit,
            *,
            alignment_spec=None,
            device="cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            graph_connectivity: str | None = None,
        ):
            self.support_calls.append((split, interpbench_eval_example_count))
            del alignment_spec
            del support_materialize_batch_size
            del graph_connectivity
            return _DummyStore.load_support_episode(self, split, device=device)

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
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            selection_higher_is_better=True,
            seed=5,
            validation_interpbench_example_count=100,
        ),
        device="cpu",
    )
    trainer._interpbench_groups = lambda _episode: _TOY_PROMOTED_EDGE_GROUPS
    store = _SupportOnlyStore("a", strength=2.0)

    trainer.train(
        {"a": store},
        val_stores={"a": store},
        validation_fns={"a": _toy_official_promoted_edge_metrics},
    )

    assert (FeatureBankSplit.VAL, 100) in store.support_calls


def test_line_graph_trainer_forwards_support_example_limit_to_support_loader():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength)
            self.support_limits: list[tuple[FeatureBankSplit, int | None]] = []

        def load_support_episode(
            self,
            split: FeatureBankSplit,
            *,
            alignment_spec=None,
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
            return _DummyStore.load_support_episode(self, split, device=device)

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

    assert (FeatureBankSplit.TRAIN, 4) in store.support_limits
    assert (FeatureBankSplit.VAL, 4) in store.support_limits


def test_line_graph_trainer_sampled_validation_ignores_support_example_limit():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength, benchmark="interpbench")
            self.support_calls: list[
                tuple[FeatureBankSplit, int | None, int | None]
            ] = []

        def load_support_episode(
            self,
            split: FeatureBankSplit,
            *,
            alignment_spec=None,
            device="cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            support_example_limit: int | None = None,
            graph_connectivity: str | None = None,
        ):
            self.support_calls.append(
                (split, interpbench_eval_example_count, support_example_limit)
            )
            del alignment_spec
            del support_materialize_batch_size
            del graph_connectivity
            return _DummyStore.load_support_episode(self, split, device=device)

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
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            selection_higher_is_better=True,
            seed=5,
            support_example_limit=4,
            validation_interpbench_example_count=100,
        ),
        device="cpu",
    )
    trainer._interpbench_groups = lambda _episode: _TOY_PROMOTED_EDGE_GROUPS
    store = _SupportOnlyStore("a", strength=2.0)

    trainer.train(
        {"a": store},
        val_stores={"a": store},
        validation_fns={"a": _toy_official_promoted_edge_metrics},
    )

    assert (FeatureBankSplit.TRAIN, None, 4) in store.support_calls
    assert (FeatureBankSplit.VAL, 100, None) in store.support_calls


def test_line_graph_validation_releases_case_support_before_next_load():
    previous_support_ref: weakref.ReferenceType[RawPromptPool] | None = None

    class _EphemeralSupportStore:
        def __init__(self, case_id: str, strength: float) -> None:
            self.case_id = case_id
            self.strength = strength
            self.manifest = SimpleNamespace(benchmark="interpbench")

        def load_support_episode(
            self,
            split: FeatureBankSplit,
            *,
            alignment_spec=None,
            device: str | torch.device = "cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            support_example_limit: int | None = None,
            graph_connectivity: str | None = None,
        ) -> FeatureBankEpisode:
            nonlocal previous_support_ref
            del alignment_spec
            del interpbench_eval_example_count
            del support_materialize_batch_size
            del support_example_limit
            del graph_connectivity
            gc.collect()
            if previous_support_ref is not None:
                assert previous_support_ref() is None
            support = _make_raw_pool(
                pool=FeatureBankPool.VAL_SUPPORT,
                positive_strength=self.strength,
            )
            target = torch.device(device)
            previous_support_ref = weakref.ref(support)
            return FeatureBankEpisode(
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
            selection_metric=OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            selection_higher_is_better=True,
            seed=5,
            validation_interpbench_example_count=100,
        ),
        device="cpu",
    )
    trainer._interpbench_groups = lambda _episode: _TOY_PROMOTED_EDGE_GROUPS

    trainer.validate(
        {
            "a": _EphemeralSupportStore("a", 2.0),
            "b": _EphemeralSupportStore("b", 1.5),
        },
        validation_fns={
            "a": _toy_official_promoted_edge_metrics,
            "b": _toy_official_promoted_edge_metrics,
        },
    )

    gc.collect()
    assert previous_support_ref is not None
    assert previous_support_ref() is None


def test_line_graph_trainer_passes_alignment_spec_to_support_loading():
    class _SupportOnlyStore(_DummyStore):
        def __init__(self, case_id: str, strength: float) -> None:
            super().__init__(case_id, strength)
            self.calls: list[tuple[FeatureBankSplit, object | None]] = []

        def load_episode(self, *args, **kwargs):
            raise AssertionError(
                "Training and validation should not load full episodes."
            )

        def load_support_episode(
            self,
            split: FeatureBankSplit,
            *,
            alignment_spec=None,
            device="cpu",
            interpbench_eval_example_count: int | None = None,
            support_materialize_batch_size: int | None = None,
            graph_connectivity: str | None = None,
        ):
            self.calls.append((split, alignment_spec))
            del device
            del interpbench_eval_example_count
            del support_materialize_batch_size
            del graph_connectivity
            return _DummyStore.load_support_episode(self, split, device="cpu")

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


# The graph has four raw edges, and the first three are the query, key, and value
# edges of one head. The three edges share the label of the promoted head edge.
_QKV_PROMOTED_EDGE_GROUPS = OfficialInterpBenchPromotedEdgeGroups(
    raw_edge_count=4,
    promoted_edge_identities=(("src", None, "head0", 0), ("src", None, "mlp0", None)),
    constituent_edge_indices=((0, 1, 2), (3,)),
    dropped_edge_indices=(),
)
_QKV_LOGITS = torch.tensor([-1.0, 2.0, 0.5, -3.0])
_QKV_LABELS = torch.tensor([1.0, 1.0, 1.0, 1.0])


def _qkv_targets_trainer(targets: str) -> LineGraphTrainer:
    trainer = LineGraphTrainer(
        _ToyRawLineGraphModel(),
        LineGraphTrainerConfig(
            max_steps=1,
            learning_rate=0.1,
            cases_per_step=1,
            training_qkv_targets=targets,
        ),
        device="cpu",
    )
    trainer._interpbench_groups = lambda _episode: _QKV_PROMOTED_EDGE_GROUPS
    return trainer


def test_training_qkv_targets_default_to_pooled() -> None:
    assert LineGraphTrainerConfig().training_qkv_targets == "pooled"


def test_separate_targets_supervise_the_raw_qkv_edges() -> None:
    trainer = _qkv_targets_trainer("separate")
    episode = SimpleNamespace(benchmark="interpbench", case_id="3")

    logits, labels, groups = trainer._supervised_logits_and_labels(
        episode,
        _QKV_LOGITS,
        _QKV_LABELS,
        qkv_targets=trainer.config.training_qkv_targets,
    )

    torch.testing.assert_close(logits, _QKV_LOGITS)
    torch.testing.assert_close(labels, _QKV_LABELS)
    assert int(logits.numel()) == _QKV_PROMOTED_EDGE_GROUPS.raw_edge_count
    assert groups is _QKV_PROMOTED_EDGE_GROUPS


def test_pooled_targets_supervise_the_promoted_head_edges() -> None:
    trainer = _qkv_targets_trainer("pooled")
    episode = SimpleNamespace(benchmark="interpbench", case_id="3")

    logits, labels, groups = trainer._supervised_logits_and_labels(
        episode,
        _QKV_LOGITS,
        _QKV_LABELS,
        qkv_targets=trainer.config.training_qkv_targets,
    )

    assert groups is _QKV_PROMOTED_EDGE_GROUPS
    # The promoted logit is the maximum of the query, key, and value logits.
    torch.testing.assert_close(logits, torch.tensor([2.0, -3.0]))
    torch.testing.assert_close(labels, torch.tensor([1.0, 1.0]))


def test_separate_targets_exclude_edges_dropped_by_official_preparation() -> None:
    groups = OfficialInterpBenchPromotedEdgeGroups(
        raw_edge_count=5,
        promoted_edge_identities=(
            ("src", None, "head0", 0),
            ("src", None, "mlp0", None),
        ),
        constituent_edge_indices=((0, 1, 2), (3,)),
        dropped_edge_indices=(4,),
    )
    trainer = _qkv_targets_trainer("separate")
    trainer._interpbench_groups = lambda _episode: groups

    logits, labels, observed_groups = trainer._supervised_logits_and_labels(
        SimpleNamespace(benchmark="interpbench", case_id="3"),
        torch.tensor([-1.0, 2.0, 0.5, -3.0, 20.0]),
        torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]),
        qkv_targets="separate",
    )

    torch.testing.assert_close(logits, torch.tensor([-1.0, 2.0, 0.5, -3.0]))
    torch.testing.assert_close(labels, torch.ones(4))
    assert observed_groups is groups


def test_validation_supervises_the_promoted_edges_whatever_training_uses() -> None:
    # LineGraphTrainer._validate_case calls _supervised_logits_and_labels without
    # qkv_targets, so a model trained on separate edges is still validated on the
    # promoted edges.
    trainer = _qkv_targets_trainer("separate")
    episode = SimpleNamespace(benchmark="interpbench", case_id="3")

    logits, labels, groups = trainer._supervised_logits_and_labels(
        episode,
        _QKV_LOGITS,
        _QKV_LABELS,
    )

    assert groups is _QKV_PROMOTED_EDGE_GROUPS
    torch.testing.assert_close(logits, torch.tensor([2.0, -3.0]))
    torch.testing.assert_close(labels, torch.tensor([1.0, 1.0]))


def test_unknown_training_qkv_targets_fail_closed() -> None:
    trainer = _qkv_targets_trainer("promoted")
    episode = SimpleNamespace(benchmark="interpbench", case_id="3")

    with pytest.raises(ValueError, match="training_qkv_targets must be one of"):
        trainer._supervised_logits_and_labels(
            episode,
            _QKV_LOGITS,
            _QKV_LABELS,
            qkv_targets=trainer.config.training_qkv_targets,
        )


def test_non_interpbench_episodes_ignore_the_target_choice() -> None:
    episode = SimpleNamespace(benchmark="mib", case_id="gpt2_ioi")

    for targets in ("pooled", "separate"):
        logits, labels, groups = _qkv_targets_trainer(
            targets
        )._supervised_logits_and_labels(
            episode,
            _QKV_LOGITS,
            _QKV_LABELS,
            qkv_targets=targets,
        )
        assert groups is None
        assert logits is _QKV_LOGITS
        assert labels is _QKV_LABELS
