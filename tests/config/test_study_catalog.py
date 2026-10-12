"""Tests for the GCL configurations declared in the study manifest."""

from __future__ import annotations

from config.graph_learning_hpo import (
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_FULLY_CONNECTED_MAX_CONTEXT_EDGES_PER_BATCH,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    STUDY_MANIFEST,
    enumerate_hpo_configs,
    line_graph_hpo_alignment_input_dim,
    require_line_graph_hpo_modular_selection,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DEFAULT_RESIDUAL_SCALE_INIT,
)
from mi.importance.modular_pipeline import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    GRAPH_REPRESENTATION_LINE_DIGRAPH,
    evaluate_modular_pipeline_selection,
)
from mi.importance.training.selection_metrics import (
    selection_metric_direction,
    selection_metric_higher_is_better,
)


def test_declared_arms_have_only_submitted_representation_connectivity_cells():
    cells = {
        (
            arm.grid,
            arm.modular_selection.graph_representation,
            arm.modular_selection.graph_connectivity,
        )
        for arm in STUDY_MANIFEST.arms
    }
    assert cells == {
        (GRAPH_LEARNING_DAGFORMER, GRAPH_REPRESENTATION_COMPONENT_GRAPH, connectivity)
        for connectivity in (
            GRAPH_CONNECTIVITY_OBSERVED,
            GRAPH_CONNECTIVITY_NO_EDGES,
            GRAPH_CONNECTIVITY_FULLY_CONNECTED,
        )
    } | {
        (GRAPH_LEARNING_DIRGNN, representation, connectivity)
        for representation in (GRAPH_REPRESENTATION_COMPONENT_GRAPH,)
        for connectivity in (
            GRAPH_CONNECTIVITY_OBSERVED,
            GRAPH_CONNECTIVITY_NO_EDGES,
            GRAPH_CONNECTIVITY_FULLY_CONNECTED,
        )
    } | {
        (GRAPH_LEARNING_DIRGNN, GRAPH_REPRESENTATION_LINE_DIGRAPH, connectivity)
        for connectivity in (GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES)
    }
    assert len(STUDY_MANIFEST.arms) == 46
    for arm in STUDY_MANIFEST.arms:
        assert evaluate_modular_pipeline_selection(arm.modular_selection).executable
        require_line_graph_hpo_modular_selection(arm.modular_selection)
        assert (
            line_graph_hpo_alignment_input_dim(arm.modular_selection)
            == 6 * LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM
        )


def test_declared_arm_configs_preserve_canonical_indices_and_screening_candidates():
    total = 0
    for arm in STUDY_MANIFEST.arms:
        configs = enumerate_hpo_configs(arm.name)
        assert configs == enumerate_hpo_configs(arm.name)
        assert len(configs) == 96
        assert len({tuple(sorted(config.items())) for config in configs}) == 96
        assert {config["study_arm_name"] for config in configs} == {arm.name}
        assert {config["backend"] for config in configs} == {arm.grid}
        assert {config["alignment_input_dim"] for config in configs} == {96}
        assert all(
            "top_k" not in config and not any("residual" in key for key in config)
            for config in configs
        )
        indices = STUDY_MANIFEST.selected_config_indices(arm.grid)
        assert len(indices) == 18
        assert all(0 <= index < len(configs) for index in indices)
        total += len(configs)
    assert total == 4416


def test_connectivity_controls_keep_the_same_primary_hyperparameter_grid():
    primary_keys = {
        backend: set(STUDY_MANIFEST.primary_grid(backend))
        for backend in (GRAPH_LEARNING_DAGFORMER, GRAPH_LEARNING_DIRGNN)
    }
    for arm in STUDY_MANIFEST.arms:
        configs = enumerate_hpo_configs(arm.name)
        primary_values = [
            {key: config[key] for key in sorted(primary_keys[arm.grid])}
            for config in configs
        ]
        assert primary_values == list(STUDY_MANIFEST.primary_configs(arm.grid))
        if arm.grid == GRAPH_LEARNING_DAGFORMER:
            assert {config["use_bn"] for config in configs} == {True}
        expected_budget = (
            LINE_GRAPH_FULLY_CONNECTED_MAX_CONTEXT_EDGES_PER_BATCH
            if arm.modular_selection.graph_connectivity
            == GRAPH_CONNECTIVITY_FULLY_CONNECTED
            else 0
        )
        assert {config["max_context_edges_per_batch"] for config in configs} == {
            expected_budget
        }


def test_selection_and_post_hpo_constants_match_the_study():
    metric = STUDY_MANIFEST.payload["protocol"]["selection_metric"]
    assert metric["direction"] == "max"
    assert selection_metric_direction(metric["name"]) == "max"
    assert selection_metric_higher_is_better(metric["name"])
    assert STUDY_MANIFEST.post_hpo_seeds == (0, 1, 2, 3, 4)
    assert LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT == 4
    assert DEFAULT_RESIDUAL_SCALE_INIT == 0.1
