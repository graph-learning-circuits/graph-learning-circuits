from __future__ import annotations

import json
import logging
from argparse import Namespace

import pytest

from scripts import run_pg_explainer


def _log_record(level: int, message: str) -> logging.LogRecord:
    return logging.LogRecord(
        name="absl",
        level=level,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )


def test_tracr_sequence_map_warning_filter_keeps_only_first_exact_warning() -> None:
    warning_filter = run_pg_explainer._KeepFirstTracrSequenceMapWarning()
    records = [
        _log_record(logging.WARNING, run_pg_explainer._TRACR_SEQUENCE_MAP_WARNING)
        for _ in range(2_401)
    ]

    retained = sum(warning_filter.filter(record) for record in records)

    assert retained == 1


@pytest.mark.parametrize(
    ("level", "message"),
    [
        (logging.ERROR, run_pg_explainer._TRACR_SEQUENCE_MAP_WARNING),
        (logging.CRITICAL, run_pg_explainer._TRACR_SEQUENCE_MAP_WARNING),
        (logging.WARNING, run_pg_explainer._TRACR_SEQUENCE_MAP_WARNING + " extra"),
        (logging.WARNING, "A different warning."),
    ],
)
def test_tracr_sequence_map_warning_filter_preserves_other_records(
    level: int,
    message: str,
) -> None:
    warning_filter = run_pg_explainer._KeepFirstTracrSequenceMapWarning()

    assert warning_filter.filter(_log_record(level, message)) is True
    assert warning_filter.filter(_log_record(level, message)) is True


def test_tracr_sequence_map_warning_filter_installer_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = logging.getLogger("test_tracr_warning_filter")

    class Logging:
        @staticmethod
        def getLogger(name: str) -> logging.Logger:
            assert name == "absl"
            return logger

    monkeypatch.setattr(run_pg_explainer, "logging", Logging)

    run_pg_explainer._install_tracr_sequence_map_warning_filter()
    run_pg_explainer._install_tracr_sequence_map_warning_filter()

    matching_filters = [
        filter_
        for filter_ in logger.filters
        if isinstance(filter_, run_pg_explainer._KeepFirstTracrSequenceMapWarning)
    ]
    assert len(matching_filters) == 1


def test_fit_installs_tracr_warning_filter_before_loading_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InstalledFilter(RuntimeError):
        pass

    def install_filter() -> None:
        raise InstalledFilter

    monkeypatch.setattr(
        run_pg_explainer,
        "_install_tracr_sequence_map_warning_filter",
        install_filter,
    )

    with pytest.raises(InstalledFilter):
        run_pg_explainer._fit_one(Namespace())


def test_parser_exposes_the_job_commands() -> None:
    parser = run_pg_explainer.build_parser()
    args = parser.parse_args(
        [
            "fit-many",
            "--study",
            "hpo",
            "--plan",
            "plan.json",
            "--case-id",
            "3",
        ]
    )
    assert args.handler is run_pg_explainer._fit_many
    assert args.output_dir is None

    with pytest.raises(SystemExit):
        parser.parse_args(["fit-many", "--study", "unknown_study", "--case-id", "3"])


def test_heldout_summary_uses_both_samplers_and_requires_complete_fits(
    monkeypatch, tmp_path
):
    from mi.data import interpbench_program_analysis
    from mi.importance.pg_explainer import study
    from mi.importance.pg_explainer.config import (
        build_pgexplainer_grid,
        serialize_pgexplainer_grid_point,
    )
    from scripts import summarize_evaluations

    point = build_pgexplainer_grid(10)[3]
    grid_point = serialize_pgexplainer_grid_point(point)
    results = {
        ("2", 3, seed): {
            "grid_point": grid_point,
            "checkpoint_filename": "checkpoint.pt",
            "evaluations": {
                transform: {
                    sampler: {
                        "case_id": "2",
                        "seed": seed,
                        "sampler": sampler,
                        "score_transform": transform,
                        "score_semantics": "keep_logit",
                        "producer": {
                            "grid_point": grid_point,
                            "checkpoint_name": "checkpoint.pt",
                        },
                    }
                    for sampler in ("top_k", "greedy")
                }
                for transform in ("identity", "absolute")
            },
        }
        for seed in study.PG_FINAL_SEEDS
    }
    monkeypatch.setattr(study, "load_hpo_plan", lambda path: {"test_case_ids": ["2"]})
    monkeypatch.setattr(
        study,
        "load_hpo_selection",
        lambda path: {
            "selected_config_index": 3,
            "selected_grid_point": grid_point,
            "selected_score_transform": "absolute",
            "selected_sampler": "greedy",
        },
    )
    monkeypatch.setattr(study, "load_study_results", lambda *args, **kwargs: results)
    monkeypatch.setattr(study, "grid_point_from_plan", lambda *args: point)
    monkeypatch.setattr(
        interpbench_program_analysis, "heldout_case_ids", lambda: ("2",)
    )
    observed = []

    def summarize(records, *, method, cases, seeds):
        observed.append((method, cases, seeds, records))
        return {
            "sampler": records[0]["sampler"],
            "score_transform": records[0]["score_transform"],
        }

    monkeypatch.setattr(summarize_evaluations, "summarize_records", summarize)
    args = Namespace(
        split=run_pg_explainer.active_structural_split_name(),
        plan="plan.json",
        selection="selection.json",
        results_root=str(tmp_path),
        output=str(tmp_path / "summary.json"),
    )
    assert run_pg_explainer._aggregate_heldout(args) == 0
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert [(row["score_transform"], row["sampler"]) for row in saved["summaries"]] == [
        (transform, sampler)
        for transform in ("identity", "absolute")
        for sampler in ("top_k", "greedy")
    ]
    assert all(
        call[:3] == (study.PG_METHOD, ["2"], list(study.PG_FINAL_SEEDS))
        for call in observed
    )
    assert all(
        (row["selected_score_transform"], row["selected_sampler"])
        == ("absolute", "greedy")
        for row in saved["summaries"]
    )
    results.pop(("2", 3, 4))
    with pytest.raises(ValueError, match="all cases and five seeds"):
        run_pg_explainer._aggregate_heldout(args)
