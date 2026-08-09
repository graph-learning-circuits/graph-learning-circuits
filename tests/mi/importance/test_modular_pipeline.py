from dataclasses import MISSING, fields

import pytest

from mi.importance.modular_pipeline import (
    ARCHIVED_TYPED_HETEROGRAPH_KEY,
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    PERSISTED_SVD_PROCESSING_FIELD,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    build_modular_pipeline_catalog,
    evaluate_modular_pipeline_selection,
    modular_pipeline_selection_from_mapping,
    modular_selection_uses_archived_typed_heterograph,
    parse_persisted_modular_pipeline_selection,
    reject_archived_typed_heterograph_graph_keys,
    reject_archived_typed_heterograph_selection,
    reject_persisted_svd_processing,
)


def _selection(
    feature_creation: str,
    feature_alignment: str,
    graph_transformation: str,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    graph_learning: str = GRAPH_LEARNING_DAGFORMER,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=feature_alignment,
        graph_transformation=graph_transformation,
        graph_learning=graph_learning,
        graph_connectivity=graph_connectivity,
    )


def test_catalog_lists_the_maintained_executable_paths() -> None:
    catalog = build_modular_pipeline_catalog()
    executable = [compatibility for compatibility in catalog.compatibilities if compatibility.executable]
    executable_selections = {compatibility.selection for compatibility in executable}

    assert tuple(executable) == catalog.compatibilities[: len(executable)]
    assert {option.option_id for option in catalog.feature_creation_options} == {
        FEATURE_CREATION_RAW,
    }
    assert {option.option_id for option in catalog.feature_alignment_options} == {
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    }
    assert {option.option_id for option in catalog.graph_learning_options} == {
        GRAPH_LEARNING_DAGFORMER,
        GRAPH_LEARNING_DIRGNN,
    }

    expected_executable_selections = set()
    # DAGformer carries the complete-DAG control; DirGNN does not.
    for graph_transformation in (
        GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        GRAPH_TRANSFORMATION_HETEROGRAPH,
    ):
        for graph_connectivity in (
            GRAPH_CONNECTIVITY_OBSERVED,
            GRAPH_CONNECTIVITY_NO_EDGES,
            GRAPH_CONNECTIVITY_COMPLETE_DAG,
        ):
            expected_executable_selections.add(
                _selection(
                    FEATURE_CREATION_RAW,
                    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                    graph_transformation,
                    graph_connectivity,
                    graph_learning=GRAPH_LEARNING_DAGFORMER,
                )
            )
        for graph_connectivity in (
            GRAPH_CONNECTIVITY_OBSERVED,
            GRAPH_CONNECTIVITY_NO_EDGES,
        ):
            expected_executable_selections.add(
                _selection(
                    FEATURE_CREATION_RAW,
                    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                    graph_transformation,
                    graph_connectivity,
                    graph_learning=GRAPH_LEARNING_DIRGNN,
                )
            )
    # The untransformed component graph is a DirGNN-only baseline.
    for graph_connectivity in (GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES):
        expected_executable_selections.add(
            _selection(
                FEATURE_CREATION_RAW,
                FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
                graph_connectivity=graph_connectivity,
                graph_learning=GRAPH_LEARNING_DIRGNN,
            )
        )
    assert executable_selections == expected_executable_selections


def test_component_dirgnn_observed_and_no_edges_are_executable() -> None:
    for graph_transformation in (
        GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
        GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        GRAPH_TRANSFORMATION_HETEROGRAPH,
    ):
        for graph_connectivity in (GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES):
            compatibility = evaluate_modular_pipeline_selection(
                _selection(
                    FEATURE_CREATION_RAW,
                    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                    graph_transformation,
                    graph_connectivity=graph_connectivity,
                    graph_learning=GRAPH_LEARNING_DIRGNN,
                )
            )

            assert compatibility.logically_valid
            assert compatibility.executable
            assert compatibility.reasons == ()


def test_component_graph_rejects_other_graph_learners() -> None:
    dagformer = evaluate_modular_pipeline_selection(
        _selection(
            FEATURE_CREATION_RAW,
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
        )
    )

    assert not dagformer.logically_valid
    assert any("requires graph_learning='dirgnn'" in reason for reason in dagformer.reasons)


def test_component_dirgnn_complete_dag_is_not_executable() -> None:
    for graph_transformation in (
        GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        GRAPH_TRANSFORMATION_HETEROGRAPH,
    ):
        compatibility = evaluate_modular_pipeline_selection(
            _selection(
                FEATURE_CREATION_RAW,
                FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                graph_transformation,
                graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
                graph_learning=GRAPH_LEARNING_DIRGNN,
            )
        )

        assert compatibility.logically_valid
        assert not compatibility.executable
        assert any(
            "complete-DAG relation semantics" in reason
            for reason in compatibility.reasons
        )


def test_feature_attention_rejects_unsupported_typed_feature_creation() -> None:
    compatibility = evaluate_modular_pipeline_selection(
        _selection(
            "node_edge_typed",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        )
    )

    assert not compatibility.logically_valid
    assert any("Unsupported feature-creation module" in reason for reason in compatibility.reasons)


def test_unknown_feature_alignment_is_not_executable() -> None:
    compatibility = evaluate_modular_pipeline_selection(
        _selection(
            FEATURE_CREATION_RAW,
            "tabpfn_feature_attention",
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        )
    )

    assert not compatibility.logically_valid
    assert any("Unsupported feature-alignment module" in reason for reason in compatibility.reasons)


def test_archived_typed_heterograph_token_is_rejected() -> None:
    with pytest.raises(ValueError, match="structural_heterograph"):
        modular_pipeline_selection_from_mapping(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_transformation": "typed_heterograph",
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
                "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
            }
        )


def test_archived_typed_heterograph_helpers_detect_and_reject_selection_tokens() -> None:
    payload = {
        "feature_creation": FEATURE_CREATION_RAW,
        "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        "graph_transformation": f" {ARCHIVED_TYPED_HETEROGRAPH_KEY} ",
        "graph_learning": GRAPH_LEARNING_DAGFORMER,
        "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
    }

    assert modular_selection_uses_archived_typed_heterograph(payload)
    with pytest.raises(ValueError, match="Modular launch requests"):
        reject_archived_typed_heterograph_selection(
            payload,
            surface="Modular launch requests",
        )


def test_archived_typed_heterograph_helpers_reject_graph_view_keys() -> None:
    with pytest.raises(ValueError, match="archived typed_heterograph graph keys"):
        reject_archived_typed_heterograph_graph_keys(
            {"raw_graph": {}, ARCHIVED_TYPED_HETEROGRAPH_KEY: {}},
            field_name="graph_payload.views.full",
        )


def test_modular_selection_mapping_requires_explicit_graph_connectivity() -> None:
    with pytest.raises(ValueError, match="missing graph_connectivity"):
        modular_pipeline_selection_from_mapping(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_transformation": GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
            }
        )


def test_modular_selection_constructor_requires_explicit_graph_connectivity() -> None:
    field_defaults = {field.name: field.default for field in fields(ModularPipelineSelection)}

    assert PERSISTED_SVD_PROCESSING_FIELD not in field_defaults
    assert field_defaults["graph_connectivity"] is MISSING


def test_modular_selection_constructor_rejects_graph_connectivity_aliases() -> None:
    with pytest.raises(ValueError, match="canonical graph_connectivity"):
        ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed",
        )


def test_persisted_neutral_svd_processing_is_accepted_and_discarded() -> None:
    """The neutral svd_processing token still arrives on persisted records."""
    selection = parse_persisted_modular_pipeline_selection(
        {
            "feature_creation": FEATURE_CREATION_RAW,
            PERSISTED_SVD_PROCESSING_FIELD: SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "graph_transformation": GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            "graph_learning": GRAPH_LEARNING_DAGFORMER,
            "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
        }
    )

    assert selection is not None
    assert not hasattr(selection, PERSISTED_SVD_PROCESSING_FIELD)


@pytest.mark.parametrize(
    "svd_processing",
    ("raw_svd_coordinates", "signnet", "spe", "bypass_svd_processing", ""),
)
def test_persisted_svd_bearing_processing_fails_closed(svd_processing: str) -> None:
    """An SVD-bearing record names a run this code cannot reproduce."""
    with pytest.raises(ValueError):
        reject_persisted_svd_processing(svd_processing)

    with pytest.raises(ValueError):
        parse_persisted_modular_pipeline_selection(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                PERSISTED_SVD_PROCESSING_FIELD: svd_processing,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_transformation": GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
                "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
            }
        )


def test_persisted_svd_processing_must_be_a_string() -> None:
    with pytest.raises(ValueError, match="canonical string"):
        reject_persisted_svd_processing(None)


def test_persisted_modular_selection_requires_explicit_graph_connectivity() -> None:
    with pytest.raises(ValueError, match="missing graph_connectivity"):
        parse_persisted_modular_pipeline_selection(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_transformation": GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
            }
        )


@pytest.mark.parametrize("graph_connectivity", ("", "observed"))
def test_persisted_modular_selection_rejects_noncanonical_graph_connectivity(
    graph_connectivity: str,
) -> None:
    with pytest.raises(ValueError, match="graph_connectivity"):
        parse_persisted_modular_pipeline_selection(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_transformation": GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
                "graph_connectivity": graph_connectivity,
            }
        )


@pytest.mark.parametrize(
    "graph_connectivity",
    (GRAPH_CONNECTIVITY_NO_EDGES, GRAPH_CONNECTIVITY_COMPLETE_DAG),
)
def test_graph_agnostic_connectivity_controls_are_executable(graph_connectivity: str) -> None:
    selection = _selection(
        FEATURE_CREATION_RAW,
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_connectivity,
    )

    compatibility = evaluate_modular_pipeline_selection(selection)

    assert compatibility.executable
    assert compatibility.selection.is_graph_agnostic_control
