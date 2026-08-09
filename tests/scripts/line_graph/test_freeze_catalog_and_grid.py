"""Locks the executable HPO catalog and the ``full`` search grid at the frozen commit.

The study runs once.
A later change to either would leave published results describing a grid the repository
can no longer produce, with nothing failing at the time it happened.

The frozen values below are transcribed by hand from the construction code rather than
recomputed from it, and are checked both for internal consistency and against a live
enumeration.
"""

from __future__ import annotations

import inspect
from collections import Counter, namedtuple

from config.line_graph_hpo import (
    LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE,
    LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_HPO_PROFILES,
    LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    LINE_GRAPH_POST_HPO_N_SEEDS,
    LINE_GRAPH_SHARED_GRIDS_BY_PROFILE,
    count_line_graph_hpo_configs,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DEFAULT_RESIDUAL_SCALE_INIT,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    evaluate_modular_pipeline_selection,
)
from mi.importance.training.selection_metrics import (
    selection_metric_aliases,
    selection_metric_direction,
    selection_metric_higher_is_better,
)
from scripts.line_graph.line_graph_grid_search import run_line_graph_grid_point


# Short axis aliases used only to keep the frozen snapshot readable. Each is the exact
# string value emitted by ``ModularPipelineSelection.to_dict()`` for that axis.
_FC_RAW = FEATURE_CREATION_RAW
_A_ATTN = FEATURE_ALIGNMENT_FEATURE_ATTENTION
_T_LINE = GRAPH_TRANSFORMATION_LINE_DIGRAPH
_T_HET = GRAPH_TRANSFORMATION_HETEROGRAPH
_L_DAG = GRAPH_LEARNING_DAGFORMER
_L_DIR = GRAPH_LEARNING_DIRGNN
_C_OBS = GRAPH_CONNECTIVITY_OBSERVED
_C_NOE = GRAPH_CONNECTIVITY_NO_EDGES
_C_CDAG = GRAPH_CONNECTIVITY_COMPLETE_DAG


FrozenCatalogRecord = namedtuple(
    "FrozenCatalogRecord",
    (
        "name",
        "feature_creation",
        "feature_alignment",
        "graph_transformation",
        "graph_learning",
        "graph_connectivity",
        "effective_full_config_count",
    ),
)


# The ordered executable HPO catalog.
#
# Construction order (config/line_graph_hpo.py): the DAGformer observed bases (line
# digraph, then component-edge incidence graph), each expanded over connectivity
# (observed, no_edges, complete_dag); then the DIRGNN bases expanded over connectivity
# (observed, no_edges).
#
# The seventh field is the EFFECTIVE full-profile config count for that selection:
#   feature attention (observed, no_edges): 96 = shared(6) * hidden(2)
#       * num_layers(dagformer 2 / dirgnn 4) * [num_heads(2) dagformer] * dropout(2),
#       with top_k dropped by the feature-attention path
#   feature-attention DAGformer complete_dag: 48  (96 with dropout collapsed to 0.0)
FROZEN_EXECUTABLE_CATALOG: tuple[FrozenCatalogRecord, ...] = (
    # --- DAGformer, feature attention, raw features line digraph ---
    FrozenCatalogRecord("feature_attention_raw_line_dagformer", _FC_RAW, _A_ATTN, _T_LINE, _L_DAG, _C_OBS, 96),
    FrozenCatalogRecord("feature_attention_raw_line_dagformer_no_edges", _FC_RAW, _A_ATTN, _T_LINE, _L_DAG, _C_NOE, 96),
    FrozenCatalogRecord("feature_attention_raw_line_dagformer_complete_dag", _FC_RAW, _A_ATTN, _T_LINE, _L_DAG, _C_CDAG, 48),
    # --- DAGformer, feature attention, raw features component-edge incidence graph ---
    FrozenCatalogRecord("feature_attention_raw_heterograph_dagformer", _FC_RAW, _A_ATTN, _T_HET, _L_DAG, _C_OBS, 96),
    FrozenCatalogRecord("feature_attention_raw_heterograph_dagformer_no_edges", _FC_RAW, _A_ATTN, _T_HET, _L_DAG, _C_NOE, 96),
    FrozenCatalogRecord("feature_attention_raw_heterograph_dagformer_complete_dag", _FC_RAW, _A_ATTN, _T_HET, _L_DAG, _C_CDAG, 48),
    # --- DIRGNN, feature attention, raw features line digraph ---
    FrozenCatalogRecord("feature_attention_raw_line_dirgnn", _FC_RAW, _A_ATTN, _T_LINE, _L_DIR, _C_OBS, 96),
    FrozenCatalogRecord("feature_attention_raw_line_dirgnn_no_edges", _FC_RAW, _A_ATTN, _T_LINE, _L_DIR, _C_NOE, 96),
    # --- DIRGNN, feature attention, raw features component-edge incidence graph ---
    FrozenCatalogRecord("feature_attention_raw_heterograph_dirgnn", _FC_RAW, _A_ATTN, _T_HET, _L_DIR, _C_OBS, 96),
    FrozenCatalogRecord("feature_attention_raw_heterograph_dirgnn_no_edges", _FC_RAW, _A_ATTN, _T_HET, _L_DIR, _C_NOE, 96),
)


# Aggregate anchors declared by the freeze (config/line_graph_hpo.py).
_FROZEN_TOTAL_SELECTIONS = 10
_FROZEN_DAGFORMER_SELECTIONS = 6
_FROZEN_DIRGNN_SELECTIONS = 4
# Sum of the effective full-profile config counts across all 10 selections.
_FROZEN_TOTAL_FULL_CONFIG_COUNT = 864


def _selection_axes(entry) -> tuple[str, str, str, str, str]:
    selection = entry.modular_selection
    return (
        selection.feature_creation,
        selection.feature_alignment,
        selection.graph_transformation,
        selection.graph_learning,
        selection.graph_connectivity,
    )


def _live_ordered_axes() -> list[tuple[str, ...]]:
    return [
        (entry.name, *_selection_axes(entry))
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ]


def _frozen_ordered_axes() -> list[tuple[str, ...]]:
    return [
        (
            record.name,
            record.feature_creation,
            record.feature_alignment,
            record.graph_transformation,
            record.graph_learning,
            record.graph_connectivity,
        )
        for record in FROZEN_EXECUTABLE_CATALOG
    ]


def test_frozen_catalog_snapshot_is_internally_consistent():
    # The snapshot itself must satisfy the declared aggregate anchors, so a transcription
    # error in the frozen tuple is caught independently of the live enumeration.
    assert len(FROZEN_EXECUTABLE_CATALOG) == _FROZEN_TOTAL_SELECTIONS
    names = [record.name for record in FROZEN_EXECUTABLE_CATALOG]
    assert len(names) == len(set(names)), "canonical catalog names must be unique"

    learning_axis = Counter(record.graph_learning for record in FROZEN_EXECUTABLE_CATALOG)
    assert learning_axis[_L_DAG] == _FROZEN_DAGFORMER_SELECTIONS
    assert learning_axis[_L_DIR] == _FROZEN_DIRGNN_SELECTIONS

    # Every selection is raw-feature feature attention; no other
    # feature-creation or feature-alignment option is available.
    assert {record.feature_creation for record in FROZEN_EXECUTABLE_CATALOG} == {_FC_RAW}
    assert {record.feature_alignment for record in FROZEN_EXECUTABLE_CATALOG} == {_A_ATTN}

    assert (
        sum(record.effective_full_config_count for record in FROZEN_EXECUTABLE_CATALOG)
        == _FROZEN_TOTAL_FULL_CONFIG_COUNT
    )


def test_executable_catalog_matches_frozen_ordered_records():
    # Every declared entry is executable, so the two catalogs hold the same entries in
    # the same order.
    assert (
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
        == LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES
    )
    for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES:
        assert evaluate_modular_pipeline_selection(entry.modular_selection).executable

    # The ordered (name, five-axis selection) records must match the frozen snapshot
    # exactly; a list comparison yields a readable per-record diff on drift.
    assert _live_ordered_axes() == _frozen_ordered_axes()


def test_backend_connectivity_breakdown_is_frozen():
    entries = LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    dagformer = [
        e for e in entries if e.modular_selection.graph_learning == _L_DAG
    ]
    dirgnn = [
        e for e in entries if e.modular_selection.graph_learning == _L_DIR
    ]

    assert len(entries) == _FROZEN_TOTAL_SELECTIONS
    assert len(dagformer) == _FROZEN_DAGFORMER_SELECTIONS
    assert len(dirgnn) == _FROZEN_DIRGNN_SELECTIONS

    # DAGformer carries all three connectivity controls; DIRGNN has no complete-DAG
    # relation semantics to carry.
    assert Counter(
        e.modular_selection.graph_connectivity for e in dagformer
    ) == {_C_OBS: 2, _C_NOE: 2, _C_CDAG: 2}
    assert Counter(
        e.modular_selection.graph_connectivity for e in dirgnn
    ) == {_C_OBS: 2, _C_NOE: 2}


def test_effective_full_profile_counts_match_frozen():
    live_counts = [
        count_line_graph_hpo_configs(
            entry.modular_selection.graph_learning,
            search_profile="full",
            modular_selection=entry.modular_selection,
        )
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ]
    frozen_counts = [
        record.effective_full_config_count for record in FROZEN_EXECUTABLE_CATALOG
    ]
    assert live_counts == frozen_counts
    assert sum(live_counts) == _FROZEN_TOTAL_FULL_CONFIG_COUNT

    # Anchors called out in the freeze plan: the feature-attention grid at 96 on both
    # backends, plus the complete-DAG dropout collapse (96 -> 48).
    by_name = {r.name: r.effective_full_config_count for r in FROZEN_EXECUTABLE_CATALOG}
    assert by_name["feature_attention_raw_line_dagformer"] == 96
    assert by_name["feature_attention_raw_line_dirgnn"] == 96
    assert by_name["feature_attention_raw_heterograph_dagformer"] == 96
    assert by_name["feature_attention_raw_line_dagformer_complete_dag"] == 48
    assert by_name["feature_attention_raw_heterograph_dagformer_complete_dag"] == 48


def test_full_trainer_and_backend_grids_are_frozen():
    assert LINE_GRAPH_SHARED_GRIDS_BY_PROFILE["full"] == {
        "learning_rate": (1e-4, 3e-4, 1e-3),
        "weight_decay": (0.0, 1e-4),
        "cases_per_step": (1,),
    }
    assert set(LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["full"]) == {_L_DAG, _L_DIR}
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["full"][_L_DAG] == {
        "top_k": (4, 8, 16),
        "hidden_dim": (64, 128),
        "num_layers": (2, 3),
        "num_heads": (4, 8),
        "dropout": (0.0, 0.1),
        "use_bn": (True,),
        "use_gumbel": (True,),
        "max_context_edges_per_batch": (0,),
    }
    assert LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["full"][_L_DIR] == {
        "top_k": (4, 8, 16),
        "hidden_dim": (64, 128),
        "num_layers": (2, 3, 4, 6),
        "dropout": (0.0, 0.1),
        "max_contexts_per_batch": (1,),
    }


def test_no_residual_scale_knob_in_any_profile_grid_and_default_is_point_one():
    assert DEFAULT_RESIDUAL_SCALE_INIT == 0.1
    for profile in LINE_GRAPH_HPO_PROFILES:
        grid_keys: set[str] = set(LINE_GRAPH_SHARED_GRIDS_BY_PROFILE[profile])
        for backend_grid in LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE[profile].values():
            grid_keys.update(backend_grid)
        assert "residual_scale_init" not in grid_keys
        assert not any("residual" in key for key in grid_keys), (
            f"profile {profile!r} exposes a residual-scale knob: {sorted(grid_keys)}"
        )


def test_selection_metric_is_auroc_with_max_direction():
    # Locks the current metric and direction; the tie-break is locked elsewhere.
    assert selection_metric_direction("auroc") == "max"
    assert selection_metric_higher_is_better("auroc") is True
    assert selection_metric_aliases("auroc") == ("val_auroc", "auroc")

    # The HPO worker hardcodes the selection metric to auroc.
    source = inspect.getsource(run_line_graph_grid_point)
    assert 'selection_metric = "auroc"' in source


def test_post_hpo_seeds_and_support_example_limit_are_frozen():
    assert LINE_GRAPH_POST_HPO_N_SEEDS == 5
    assert LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT == 4
