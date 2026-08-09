from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.evaluation.evaluators import (
    MIBAUROCEvaluator,
    OfficialMIBBehaviorEvaluator,
)
from mi.evaluation.line_graph_validation import (
    build_cached_circuit_graph_data,
    load_interpbench_validation_context,
    load_mib_validation_context,
    load_mib_validation_contexts,
)
from mi.graphs.raw_graph_artifact import coerce_raw_graph_artifact


def test_load_interpbench_validation_context_fails_before_cached_label_use():
    raw_graph = SimpleNamespace(ground_truth_mask=torch.tensor([1.0]))

    with pytest.raises(RuntimeError, match="Local InterpBench validation is retired"):
        load_interpbench_validation_context(
            "3",
            raw_graph=raw_graph,
            device="cpu",
        )


def test_cached_graph_reconstruction_preserves_sequence_specific_parallel_edges():
    raw_graph = coerce_raw_graph_artifact(
        {
            "edge_index": torch.tensor([[0, 0], [1, 1]], dtype=torch.long),
            "ground_truth_mask": torch.tensor([1.0, 0.0]),
            "node_names": ["source", "destination"],
            "num_nodes": 2,
            "num_edges": 2,
            "edge_records": [
                {
                    "edge_idx": edge_idx,
                    "src_idx": 0,
                    "dst_idx": 1,
                    "src_name": "source",
                    "dst_name": "destination",
                    "src_module_name": "source.module",
                    "dst_module_name": "destination.module",
                    "src_head_idx": None,
                    "dst_head_idx": None,
                    "seq_idx": edge_idx,
                    "write_matrix": torch.eye(2),
                    "read_matrix": torch.eye(2),
                }
                for edge_idx in range(2)
            ],
        }
    )

    graph_data = build_cached_circuit_graph_data(raw_graph)

    assert len(graph_data.edge_to_idx) == 2
    assert [graph_data.idx_to_edge[index].seq_idx for index in range(2)] == [0, 1]


def test_load_behavior_context_defers_full_public_test_until_artifact_evaluation():
    task = SimpleNamespace(
        task_id="gpt2_ioi",
        task_name="ioi",
        model=object(),
        has_ground_truth=False,
        gt_graph=None,
    )
    population = SimpleNamespace(
        split="test",
        example_count=317,
        dataloader="official-test-dataloader",
    )
    graph_data = SimpleNamespace(num_edges=3)

    with patch(
        "mi.evaluation.line_graph_validation.load_mib_task",
        return_value=task,
    ) as load_task, patch(
        "mi.evaluation.line_graph_validation.patchable_model",
        return_value=object(),
    ), patch(
        "mi.evaluation.line_graph_validation.CircuitGraphBuilder"
    ) as builder_class, patch(
        "mi.evaluation.line_graph_validation.build_mib_official_evaluation_population",
        return_value=population,
    ) as build_population, patch(
        "mi.evaluation.line_graph_validation.EAPGraph.from_model",
        return_value="eap-graph",
    ), patch(
        "mi.evaluation.line_graph_validation.validate_mib_runtime_localization_identity",
    ):
        builder_class.return_value.build.return_value = graph_data
        context = load_mib_validation_context(
            "gpt2_ioi",
            expected_identity=object(),
            split=LineGraphSplit.TEST,
            batch_size=16,
            device="cpu",
            n_devices=2,
        )
        build_population.assert_not_called()
        assert context.evaluator.dataloader_factory() == (
            "official-test-dataloader"
        )
        build_population.assert_called_once_with(task, batch_size=16)

    assert context.case_id == "gpt2_ioi"
    assert context.graph_data is graph_data
    assert context.eap_graph == "eap-graph"
    assert isinstance(context.evaluator, OfficialMIBBehaviorEvaluator)
    load_task.assert_called_once_with("gpt2_ioi", device="cpu", n_devices=2)


def test_load_ground_truth_context_uses_auroc_without_evaluation_examples():
    task = SimpleNamespace(
        task_id="interpbench_ioi",
        task_name="ioi",
        model=object(),
        has_ground_truth=True,
        gt_graph="ground-truth-graph",
    )

    with patch(
        "mi.evaluation.line_graph_validation.load_mib_task",
        return_value=task,
    ), patch(
        "mi.evaluation.line_graph_validation.patchable_model",
        return_value=object(),
    ), patch(
        "mi.evaluation.line_graph_validation.CircuitGraphBuilder"
    ) as builder_class, patch(
        "mi.evaluation.line_graph_validation.build_mib_official_evaluation_population"
    ) as build_population, patch(
        "mi.evaluation.line_graph_validation.EAPGraph.from_model",
        return_value="eap-graph",
    ), patch(
        "mi.evaluation.line_graph_validation.validate_mib_runtime_localization_identity",
    ):
        builder_class.return_value.build.return_value = "graph-data"
        context = load_mib_validation_context(
            "interpbench_ioi",
            expected_identity=object(),
            split=LineGraphSplit.TEST,
            batch_size=16,
            device="cpu",
        )

    assert isinstance(context.evaluator, MIBAUROCEvaluator)
    assert context.evaluator.gt_graph == "ground-truth-graph"
    build_population.assert_not_called()


def test_build_cached_circuit_graph_data_reuses_cached_edge_names():
    raw_graph = SimpleNamespace(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=None,
        num_nodes=2,
        edge_records=(
            SimpleNamespace(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="blocks.0.hook_resid_pre",
                dst_name="blocks.0.hook_q_input[0]",
                src_module_name="blocks.0.hook_resid_pre",
                dst_module_name="blocks.0.hook_q_input",
                src_head_idx=None,
                dst_head_idx=0,
            ),
        ),
    )

    graph_data = build_cached_circuit_graph_data(raw_graph)

    edge = graph_data.idx_to_edge[0]
    assert edge.src.name == "blocks.0.hook_resid_pre"
    assert edge.dest.name == "blocks.0.hook_q_input[0]"
    assert graph_data.edge_to_idx[edge] == 0


def test_load_context_can_reuse_cached_graph_without_patchable_graph():
    task = SimpleNamespace(
        task_id="gpt2_ioi",
        task_name="ioi",
        model=object(),
        has_ground_truth=False,
        gt_graph=None,
    )
    cached_graph_data = SimpleNamespace(edge_to_idx={"edge": 0})
    population = SimpleNamespace(dataloader="official-test-dataloader")

    with patch(
        "mi.evaluation.line_graph_validation.load_mib_task",
        return_value=task,
    ), patch(
        "mi.evaluation.line_graph_validation.patchable_model"
    ) as patchable, patch(
        "mi.evaluation.line_graph_validation.CircuitGraphBuilder"
    ) as builder_class, patch(
        "mi.evaluation.line_graph_validation.build_mib_official_evaluation_population",
        return_value=population,
    ), patch(
        "mi.evaluation.line_graph_validation.EAPGraph.from_model",
        return_value="eap-graph",
    ), patch(
        "mi.evaluation.line_graph_validation.validate_mib_runtime_localization_identity",
    ):
        context = load_mib_validation_context(
            "gpt2_ioi",
            expected_identity=object(),
            split=LineGraphSplit.TEST,
            batch_size=2,
            device="cpu",
            graph_data=cached_graph_data,
        )

    assert context.graph_data is cached_graph_data
    assert isinstance(context.evaluator, OfficialMIBBehaviorEvaluator)
    patchable.assert_not_called()
    builder_class.assert_not_called()


@pytest.mark.parametrize(
    "splits",
    [
        [LineGraphSplit.VAL],
        [LineGraphSplit.TRAIN],
        [LineGraphSplit.TEST, LineGraphSplit.VAL],
    ],
)
def test_load_contexts_reject_noncanonical_split_selection_before_model_load(splits):
    with patch(
        "mi.evaluation.line_graph_validation.load_mib_task",
    ) as load_task:
        with pytest.raises(ValueError, match="exactly --splits=test"):
            load_mib_validation_contexts(
                "gpt2_ioi",
                expected_identity=object(),
                splits=splits,
                batch_size=2,
                device="cpu",
            )

    load_task.assert_not_called()


def test_load_context_validates_live_localization_identity_once():
    task = SimpleNamespace(
        task_id="gpt2_ioi",
        task_name="ioi",
        model=object(),
        has_ground_truth=False,
        gt_graph=None,
    )
    expected_identity = object()

    with patch(
        "mi.evaluation.line_graph_validation.load_mib_task",
        return_value=task,
    ), patch(
        "mi.evaluation.line_graph_validation.validate_mib_runtime_localization_identity",
        side_effect=ValueError("Live filtered MIB public-test identity drifted"),
    ) as validate, patch(
        "mi.evaluation.line_graph_validation.EAPGraph.from_model"
    ) as eap_graph:
        with pytest.raises(ValueError, match="public-test identity drifted"):
            load_mib_validation_contexts(
                "gpt2_ioi",
                expected_identity=expected_identity,
                splits=[LineGraphSplit.TEST],
                batch_size=2,
                device="cpu",
                graph_data="cached-graph",
            )

    validate.assert_called_once_with(
        task,
        expected_identity,
    )
    eap_graph.assert_not_called()
