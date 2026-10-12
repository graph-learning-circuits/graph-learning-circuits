from dataclasses import MISSING, fields

import pytest

from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    GRAPH_REPRESENTATION_LINE_DIGRAPH,
    PERSISTED_SVD_PROCESSING_FIELD,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
    evaluate_modular_pipeline_selection,
    parse_persisted_modular_pipeline_selection,
    reject_persisted_svd_processing,
)


def _selection(
    feature_creation: str,
    feature_alignment: str,
    graph_representation: str,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    graph_learning: str = GRAPH_LEARNING_DAGFORMER,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=feature_alignment,
        graph_representation=graph_representation,
        graph_learning=graph_learning,
        graph_connectivity=graph_connectivity,
    )


def test_component_dirgnn_observed_and_no_edges_are_executable() -> None:
    for graph_representation in (
        GRAPH_REPRESENTATION_COMPONENT_GRAPH,
        GRAPH_REPRESENTATION_LINE_DIGRAPH,
    ):
        for graph_connectivity in (
            GRAPH_CONNECTIVITY_OBSERVED,
            GRAPH_CONNECTIVITY_NO_EDGES,
        ):
            compatibility = evaluate_modular_pipeline_selection(
                _selection(
                    FEATURE_CREATION_RAW,
                    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                    graph_representation,
                    graph_connectivity=graph_connectivity,
                    graph_learning=GRAPH_LEARNING_DIRGNN,
                )
            )

            assert compatibility.logically_valid
            assert compatibility.executable
            assert compatibility.reasons == ()


def test_component_graph_accepts_dagformer_and_dirgnn() -> None:
    for graph_learning in (GRAPH_LEARNING_DAGFORMER, GRAPH_LEARNING_DIRGNN):
        for graph_connectivity in (
            GRAPH_CONNECTIVITY_OBSERVED,
            GRAPH_CONNECTIVITY_NO_EDGES,
        ):
            compatibility = evaluate_modular_pipeline_selection(
                _selection(
                    FEATURE_CREATION_RAW,
                    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                    GRAPH_REPRESENTATION_COMPONENT_GRAPH,
                    graph_connectivity=graph_connectivity,
                    graph_learning=graph_learning,
                )
            )

            assert compatibility.logically_valid
            assert compatibility.executable


@pytest.mark.parametrize(
    "graph_learning",
    (GRAPH_LEARNING_DAGFORMER, GRAPH_LEARNING_DIRGNN),
)
@pytest.mark.parametrize(
    "graph_representation",
    (GRAPH_REPRESENTATION_COMPONENT_GRAPH, GRAPH_REPRESENTATION_LINE_DIGRAPH),
)
def test_fully_connected_control_is_executable_for_both_graph_learners(
    graph_learning: str,
    graph_representation: str,
) -> None:
    compatibility = evaluate_modular_pipeline_selection(
        _selection(
            FEATURE_CREATION_RAW,
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation,
            graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
            graph_learning=graph_learning,
        )
    )

    assert compatibility.logically_valid
    assert compatibility.executable


def test_feature_attention_rejects_unsupported_typed_feature_creation() -> None:
    compatibility = evaluate_modular_pipeline_selection(
        _selection(
            "node_edge_typed",
            FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            GRAPH_REPRESENTATION_LINE_DIGRAPH,
        )
    )

    assert not compatibility.logically_valid
    assert any(
        "Unsupported feature_creation" in reason for reason in compatibility.reasons
    )


def test_unknown_feature_alignment_is_not_executable() -> None:
    compatibility = evaluate_modular_pipeline_selection(
        _selection(
            FEATURE_CREATION_RAW,
            "tabpfn_feature_attention",
            GRAPH_REPRESENTATION_LINE_DIGRAPH,
        )
    )

    assert not compatibility.logically_valid
    assert any(
        "Unsupported feature_alignment" in reason for reason in compatibility.reasons
    )


@pytest.mark.parametrize(
    "graph_representation", ("structural_heterograph", "typed_heterograph")
)
def test_persisted_unsupported_graph_representation_is_rejected(
    graph_representation: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported .*graph_representation"):
        parse_persisted_modular_pipeline_selection(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_representation": graph_representation,
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
                "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
            }
        )


def test_modular_selection_mapping_requires_explicit_graph_connectivity() -> None:
    with pytest.raises(ValueError, match="missing graph_connectivity"):
        parse_persisted_modular_pipeline_selection(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_representation": GRAPH_REPRESENTATION_LINE_DIGRAPH,
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
            }
        )


def test_modular_selection_constructor_requires_explicit_graph_connectivity() -> None:
    field_defaults = {
        field.name: field.default for field in fields(ModularPipelineSelection)
    }

    assert PERSISTED_SVD_PROCESSING_FIELD not in field_defaults
    assert field_defaults["graph_connectivity"] is MISSING


def test_modular_selection_constructor_rejects_graph_connectivity_aliases() -> None:
    with pytest.raises(ValueError, match="unsupported graph_connectivity"):
        ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed",
        )


def test_persisted_neutral_svd_processing_is_accepted_and_discarded() -> None:
    selection = parse_persisted_modular_pipeline_selection(
        {
            "feature_creation": FEATURE_CREATION_RAW,
            PERSISTED_SVD_PROCESSING_FIELD: SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "graph_representation": GRAPH_REPRESENTATION_LINE_DIGRAPH,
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
    with pytest.raises(ValueError):
        reject_persisted_svd_processing(svd_processing)

    with pytest.raises(ValueError):
        parse_persisted_modular_pipeline_selection(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                PERSISTED_SVD_PROCESSING_FIELD: svd_processing,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_representation": GRAPH_REPRESENTATION_LINE_DIGRAPH,
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
                "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
            }
        )


def test_persisted_svd_processing_must_be_a_string() -> None:
    with pytest.raises(ValueError, match="must be a string"):
        reject_persisted_svd_processing(None)


def test_persisted_modular_selection_requires_explicit_graph_connectivity() -> None:
    with pytest.raises(ValueError, match="missing graph_connectivity"):
        parse_persisted_modular_pipeline_selection(
            {
                "feature_creation": FEATURE_CREATION_RAW,
                "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                "graph_representation": GRAPH_REPRESENTATION_LINE_DIGRAPH,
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
                "graph_representation": GRAPH_REPRESENTATION_LINE_DIGRAPH,
                "graph_learning": GRAPH_LEARNING_DAGFORMER,
                "graph_connectivity": graph_connectivity,
            }
        )


@pytest.mark.parametrize(
    "graph_connectivity",
    (GRAPH_CONNECTIVITY_NO_EDGES, GRAPH_CONNECTIVITY_FULLY_CONNECTED),
)
def test_graph_agnostic_connectivity_controls_are_executable(
    graph_connectivity: str,
) -> None:
    selection = _selection(
        FEATURE_CREATION_RAW,
        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_connectivity,
    )

    compatibility = evaluate_modular_pipeline_selection(selection)

    assert compatibility.executable
    assert compatibility.selection.is_graph_agnostic_control
