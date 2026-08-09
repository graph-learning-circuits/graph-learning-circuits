"""Reading persisted records that carry an ``svd_processing`` field.

HPO records and checkpoints serialize ``"svd_processing": "no_svd"`` alongside
``"feature_creation": "raw_features"``.
Only the raw path is supported, so that neutral token is accepted and dropped while
any SVD-bearing token raises.
Coercing an SVD-bearing token instead would report a run that used SVD as a raw one.
"""

from __future__ import annotations

import pytest

from mi.importance.modular_pipeline import (
    UnsupportedPipelineOptionError,
    parse_persisted_modular_pipeline_selection,
)


def _persisted_record(**overrides: str) -> dict[str, str]:
    record = {
        "feature_creation": "raw_features",
        "svd_processing": "no_svd",
        "feature_alignment": "feature_attention",
        "graph_transformation": "line_digraph",
        "graph_learning": "dagformer",
        "graph_connectivity": "observed_connectivity",
    }
    record.update(overrides)
    return record


def test_persisted_neutral_svd_processing_parses_and_is_discarded() -> None:
    selection = parse_persisted_modular_pipeline_selection(_persisted_record())

    assert selection is not None
    assert selection.feature_creation == "raw_features"
    assert not hasattr(selection, "svd_processing")
    assert "svd_processing" not in selection.to_dict()


def test_persisted_svd_bearing_processing_is_rejected_by_name() -> None:
    record = _persisted_record(svd_processing="raw_svd_coordinates")

    with pytest.raises(UnsupportedPipelineOptionError) as excinfo:
        parse_persisted_modular_pipeline_selection(record)

    message = str(excinfo.value)
    assert "svd_processing" in message
    assert "raw_svd_coordinates" in message
    assert "Supported: 'no_svd'." in message


def test_persisted_svd_bearing_feature_creation_is_rejected_by_name() -> None:
    record = _persisted_record(feature_creation="raw_plus_svd_features")

    with pytest.raises(UnsupportedPipelineOptionError) as excinfo:
        parse_persisted_modular_pipeline_selection(record)

    message = str(excinfo.value)
    assert "feature_creation" in message
    assert "raw_plus_svd_features" in message
    assert "Supported: 'raw_features'." in message


def test_newly_written_record_omits_the_svd_processing_field() -> None:
    selection = parse_persisted_modular_pipeline_selection(_persisted_record())

    assert selection is not None
    written = selection.to_dict()

    assert "svd_processing" not in written
    assert written == {
        "feature_creation": "raw_features",
        "feature_alignment": "feature_attention",
        "graph_transformation": "line_digraph",
        "graph_learning": "dagformer",
        "graph_connectivity": "observed_connectivity",
    }
    assert parse_persisted_modular_pipeline_selection(written) == selection


def test_removed_pipeline_option_error_is_a_value_error() -> None:
    assert issubclass(UnsupportedPipelineOptionError, ValueError)
