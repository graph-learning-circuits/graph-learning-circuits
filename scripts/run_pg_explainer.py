#!/usr/bin/env python3
"""Run the hyperparameter search and final training of PGExplainer and evaluate it on the held-out cases."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    active_structural_split_name,
    check_structural_split_name,
    heldout_set_name,
    select_structural_split,
    split_run_id,
)

PLAN_RUN_ID = "pg-plan"
AGGREGATE_RUN_ID = "pg-aggregate"
PLAN_FILENAME = "hpo_plan.json"
SELECTION_FILENAME = "hpo_selection.json"
HELDOUT_SUMMARY_FILENAME = "heldout_summary.json"

PG_STUDY_CHOICES = ("hpo", "heldout")
SAMPLERS = ("top_k", "greedy")
SCORE_TRANSFORMS = ("identity", "absolute")

_TRACR_SEQUENCE_MAP_WARNING = (
    "Creating a SequenceMap with both inputs being the same SOp is discouraged. "
    "You should use a Map instead."
)


class _KeepFirstTracrSequenceMapWarning(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self._seen = False

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            record.levelno != logging.WARNING
            or record.getMessage() != _TRACR_SEQUENCE_MAP_WARNING
        ):
            return True
        if self._seen:
            return False
        self._seen = True
        return True


def _install_tracr_sequence_map_warning_filter() -> None:
    logger = logging.getLogger("absl")
    if not any(
        isinstance(filter_, _KeepFirstTracrSequenceMapWarning)
        for filter_ in logger.filters
    ):
        logger.addFilter(_KeepFirstTracrSequenceMapWarning())


def _resolve_output_dir(value: str | None) -> Path:
    from mi.utils.paths import get_result_dir

    return Path(value) if value else get_result_dir()


def _resolve_plan_path(value: str | None, split_name: str) -> Path:
    from mi.utils.paths import get_data_dir

    if value:
        return Path(value)
    return get_data_dir() / split_run_id(PLAN_RUN_ID, split_name) / PLAN_FILENAME


def _resolve_selection_path(value: str | None, split_name: str) -> Path:
    from mi.utils.paths import get_data_dir

    if value:
        return Path(value)
    return (
        get_data_dir() / split_run_id(AGGREGATE_RUN_ID, split_name) / SELECTION_FILENAME
    )


def _select_split_of(args: argparse.Namespace) -> str:
    return select_structural_split(str(args.split))


def _resolve_results_root(value: str | None) -> Path:
    from mi.utils.paths import get_data_dir

    return Path(value) if value else get_data_dir()


def _evaluate_heldout_scores(
    score_vector,
    *,
    runtime,
    grid_point,
    checkpoint_name: str,
    seed: int,
) -> dict[str, object]:
    """Evaluate the edge logits with raw and absolute scores and with top-k and backward greedy sampling."""
    from mi.importance.pg_explainer.config import serialize_pgexplainer_grid_point
    from mi.importance.pg_explainer.study import PG_METHOD
    from scripts.evaluate_interpbench_secondary_metrics import evaluate_score_record

    payload = {
        "case_id": score_vector.case_id,
        "scores": score_vector.scores.tolist(),
        "ordered_edge_identities": list(score_vector.ordered_edge_identities),
        "producer": {
            "selected_config_index": grid_point.config_index,
            "grid_point": serialize_pgexplainer_grid_point(grid_point),
            "checkpoint_name": checkpoint_name,
            "study": heldout_set_name(),
            "split_name": active_structural_split_name(),
        },
    }
    return {
        transform: {
            sampler: evaluate_score_record(
                payload,
                runtime=runtime,
                method_id=PG_METHOD,
                seed=seed,
                semantics="keep_logit",
                sampler=sampler,
                score_transform=transform,
            )
            for sampler in SAMPLERS
        }
        for transform in SCORE_TRANSFORMS
    }


def _fit_case_config_seed(
    *,
    plan: dict[str, object],
    study: str,
    case_id: str,
    config_index: int,
    seed: int,
    output_dir: Path,
    batch_size: int,
    device: object,
    case: object | None = None,
) -> dict[str, object]:
    """Run one PGExplainer fit and write its checkpoint and result record."""
    import torch

    from mi.importance.pg_explainer.artifacts import (
        write_pg_checkpoint,
        write_pg_fit_result,
    )
    from mi.importance.pg_explainer.data import (
        build_edge_features,
        build_pg_training_batches,
        load_interpbench_pg_case,
    )
    from mi.importance.pg_explainer.evaluation import (
        build_official_interpbench_score_vector,
    )
    from mi.importance.pg_explainer.study import HPO_STUDY, grid_point_from_plan
    from mi.importance.pg_explainer.training import fit_target_local_pgexplainer

    grid_point = grid_point_from_plan(plan, config_index)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    resolved_case = case
    if resolved_case is None:
        resolved_case = load_interpbench_pg_case(
            case_id,
            device=str(device),
            batch_size=int(batch_size),
        )
    edge_features = build_edge_features(resolved_case.graph_data, device=device)
    batches = build_pg_training_batches(resolved_case)
    fit = fit_target_local_pgexplainer(
        edge_features=edge_features,
        batches=batches,
        config=grid_point.config,
        training_seed=int(seed),
    )
    checkpoint_path = write_pg_checkpoint(
        output_dir=output_dir,
        study=study,
        case_id=case_id,
        grid_point=grid_point,
        fit=fit,
        num_edges=resolved_case.raw_graph.num_edges,
    )

    mean_density = float(fit.edge_scores.detach().cpu().double().mean().item())
    extra_result_fields: dict[str, object] = {}
    if study == HPO_STUDY:
        from mi.evaluation.structural_selection import (
            SAMPLED_STRUCTURAL_METRIC_SPEC,
            evaluate_structural_pipelines,
        )
        from mi.utils.structural_splits import structural_split_record_identity

        with torch.no_grad():
            raw_logits = fit.explainer.edge_logits(edge_features)
        evaluation_metrics = evaluate_structural_pipelines(
            resolved_case.official_evaluation_context, raw_logits
        )
        extra_result_fields = {
            "validation_metric_spec": dict(SAMPLED_STRUCTURAL_METRIC_SPEC),
            "split_identity_sha256": structural_split_record_identity(),
            "score_semantics": "keep_logit",
        }
    else:
        from mi.evaluation.interpbench_behavior import load_case_runtime

        with torch.no_grad():
            raw_logits = fit.explainer.edge_logits(edge_features)
        score_vector = build_official_interpbench_score_vector(
            case_id=case_id,
            scores=raw_logits,
            raw_graph=resolved_case.raw_graph,
        )
        runtime = load_case_runtime(case_id=str(case_id), device=str(device))
        evaluation_metrics = {}
        extra_result_fields = {
            "evaluations": _evaluate_heldout_scores(
                score_vector,
                runtime=runtime,
                grid_point=grid_point,
                checkpoint_name=checkpoint_path.name,
                seed=seed,
            )
        }

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_memory = int(torch.cuda.max_memory_allocated(device))
    result_path, _ = write_pg_fit_result(
        output_dir=output_dir,
        study=study,
        case_id=case_id,
        grid_point=grid_point,
        training_seed=int(seed),
        evaluation_metrics=evaluation_metrics,
        mean_density=mean_density,
        num_edges=resolved_case.raw_graph.num_edges,
        optimizer_example_count=resolved_case.optimizer_example_count,
        returned_example_count=resolved_case.returned_example_count,
        elapsed_seconds=elapsed,
        peak_cuda_memory_bytes=peak_memory,
        checkpoint_path=checkpoint_path,
        extra_result_fields=extra_result_fields,
    )
    return {
        "study": study,
        "case_id": case_id,
        "config_index": int(config_index),
        "seed": int(seed),
        "result_path": str(result_path),
        "elapsed_seconds": elapsed,
        "peak_cuda_memory_bytes": peak_memory,
    }


def _require_cuda(device_name: str) -> object:
    import torch

    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("PGExplainer fits require a CUDA device.")
    torch.cuda.set_device(device)
    return device


def _fit_one(args: argparse.Namespace) -> int:
    _install_tracr_sequence_map_warning_filter()
    from mi.importance.pg_explainer.study import (
        HELDOUT_STUDY,
        HPO_STUDY,
        load_hpo_plan,
        require_development_case,
        require_heldout_case,
    )

    split_name = _select_split_of(args)
    plan = load_hpo_plan(_resolve_plan_path(args.plan, split_name))
    requested_study = str(args.study)
    case_id = str(args.case_id)
    if requested_study == HPO_STUDY:
        study = HPO_STUDY
        require_development_case(plan, case_id)
    elif requested_study == HELDOUT_STUDY:
        study = heldout_set_name()
        require_heldout_case(plan, case_id)
    else:
        raise ValueError(f"Unsupported PGExplainer study {requested_study!r}.")
    device = _require_cuda(args.device)
    record = _fit_case_config_seed(
        plan=plan,
        study=study,
        case_id=case_id,
        config_index=int(args.config_index),
        seed=int(args.seed),
        output_dir=_resolve_output_dir(args.output_dir),
        batch_size=int(args.batch_size),
        device=device,
    )
    print(json.dumps({"status": "complete", **record}, sort_keys=True), flush=True)
    return 0


def _fit_many(args: argparse.Namespace) -> int:
    """Run all hyperparameter settings, or the final training seeds of the selected setting, on one case."""
    _install_tracr_sequence_map_warning_filter()
    from mi.importance.pg_explainer.data import load_interpbench_pg_case
    from mi.importance.pg_explainer.study import (
        HELDOUT_STUDY,
        HPO_STUDY,
        PG_FINAL_SEEDS,
        PG_HPO_SEED,
        load_hpo_plan,
        load_hpo_selection,
        plan_config_indices,
        require_development_case,
        require_heldout_case,
    )

    split_name = _select_split_of(args)
    plan = load_hpo_plan(_resolve_plan_path(args.plan, split_name))
    requested_study = str(args.study)
    case_id = str(args.case_id)
    if requested_study == HPO_STUDY:
        study = HPO_STUDY
        require_development_case(plan, case_id)
        cells = [
            (config_index, PG_HPO_SEED) for config_index in plan_config_indices(plan)
        ]
    elif requested_study == HELDOUT_STUDY:
        study = heldout_set_name()
        require_heldout_case(plan, case_id)
        selection = load_hpo_selection(
            _resolve_selection_path(args.selection, split_name)
        )
        selected_config_index = int(selection["selected_config_index"])
        cells = [(selected_config_index, seed) for seed in PG_FINAL_SEEDS]
    else:
        raise ValueError(f"Unsupported PGExplainer study {requested_study!r}.")

    device = _require_cuda(args.device)
    output_dir = _resolve_output_dir(args.output_dir)
    case = load_interpbench_pg_case(
        case_id,
        device=str(device),
        batch_size=int(args.batch_size),
    )
    records = []
    for config_index, seed in cells:
        record = _fit_case_config_seed(
            plan=plan,
            study=study,
            case_id=case_id,
            config_index=int(config_index),
            seed=int(seed),
            output_dir=output_dir,
            batch_size=int(args.batch_size),
            device=device,
            case=case,
        )
        records.append(record)
        print(json.dumps({"status": "cell", **record}, sort_keys=True), flush=True)
    print(
        json.dumps(
            {
                "status": "complete",
                "study": study,
                "case_id": case_id,
                "cell_count": len(records),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def _plan_hpo(args: argparse.Namespace) -> int:
    from mi.data.interpbench_program_analysis import (
        load_structural_program_split_record,
    )
    from mi.importance.pg_explainer.study import (
        build_hpo_plan,
        runtime_case_edge_counts,
        write_hpo_plan,
    )
    from mi.utils.paths import get_result_dir

    _select_split_of(args)
    split = load_structural_program_split_record()
    edge_counts = runtime_case_edge_counts(split.trainval_case_ids, device="cpu")
    plan = build_hpo_plan(split_record=split.to_dict(), edge_counts=edge_counts)
    output = Path(args.output) if args.output else get_result_dir() / PLAN_FILENAME
    write_hpo_plan(output, plan)
    print(json.dumps({"status": "complete", "plan_path": str(output)}, sort_keys=True))
    return 0


def _aggregate_hpo(args: argparse.Namespace) -> int:
    from mi.data.interpbench_program_analysis import (
        load_structural_program_split_record,
    )
    from mi.file_io import atomic_write_json
    from mi.importance.pg_explainer.study import aggregate_hpo_results, load_hpo_plan
    from mi.utils.paths import get_result_dir

    split_name = _select_split_of(args)
    split = load_structural_program_split_record(split_name)
    plan = load_hpo_plan(_resolve_plan_path(args.plan, split_name))
    expected_folds = {
        str(case): int(fold.fold_index)
        for fold in split.folds
        for case in fold.val_case_ids
    }
    if (
        list(map(str, plan["case_ids"])) != list(split.trainval_case_ids)
        or list(map(str, plan["test_case_ids"])) != list(split.test_case_ids)
        or plan["fold_by_case"] != expected_folds
        or plan["case_to_leakage_group"]
        != {item: split.case_to_leakage_group[item] for item in split.trainval_case_ids}
    ):
        raise ValueError(
            "The PGExplainer hyperparameter search plan does not match the active split."
        )
    selection, observations = aggregate_hpo_results(
        plan=plan,
        results_root=_resolve_results_root(args.results_root),
    )
    output = Path(args.output) if args.output else get_result_dir() / SELECTION_FILENAME
    atomic_write_json(output, selection, indent=2, sort_keys=True, allow_nan=False)
    atomic_write_json(
        output.with_name("validation_observations.json"), observations, allow_nan=False
    )
    print(json.dumps(selection, indent=2, sort_keys=True))
    return 0


def _aggregate_heldout(args: argparse.Namespace) -> int:
    from mi.data.interpbench_program_analysis import heldout_case_ids
    from mi.file_io import atomic_write_json
    from mi.importance.pg_explainer.config import serialize_pgexplainer_grid_point
    from mi.importance.pg_explainer.study import (
        PG_FINAL_SEEDS,
        PG_METHOD,
        grid_point_from_plan,
        load_hpo_plan,
        load_hpo_selection,
        load_study_results,
    )
    from mi.utils.paths import get_result_dir
    from scripts.summarize_evaluations import summarize_records

    split_name = _select_split_of(args)
    plan = load_hpo_plan(_resolve_plan_path(args.plan, split_name))
    selection = load_hpo_selection(_resolve_selection_path(args.selection, split_name))
    results = load_study_results(
        _resolve_results_root(args.results_root),
        study=heldout_set_name(),
    )
    config = int(selection["selected_config_index"])
    grid_point = serialize_pgexplainer_grid_point(grid_point_from_plan(plan, config))
    if selection["selected_grid_point"] != grid_point:
        raise ValueError(
            "The PGExplainer hyperparameter selection does not match the plan."
        )
    if set(map(str, plan["test_case_ids"])) != set(heldout_case_ids()):
        raise ValueError(
            "The held-out cases of the PGExplainer plan differ from those of the active split."
        )
    expected = {
        (str(case), config, seed)
        for case in plan["test_case_ids"]
        for seed in PG_FINAL_SEEDS
    }
    if set(results) != expected:
        raise ValueError(
            "PGExplainer held-out fits must contain exactly the selected hyperparameter setting for all cases and five seeds."
        )
    for (case, _, seed), result in results.items():
        if result["grid_point"] != grid_point:
            raise ValueError(
                "A PGExplainer held-out fit used a hyperparameter setting other than the selected one."
            )
        if set(result.get("evaluations", {})) != set(SCORE_TRANSFORMS):
            raise ValueError(
                "PGExplainer held-out fits must include raw and absolute scores."
            )
        for transform, samplers in result["evaluations"].items():
            if set(samplers) != set(SAMPLERS):
                raise ValueError(
                    "PGExplainer held-out fits must include top-k and backward greedy sampling."
                )
            for sampler, evaluation in samplers.items():
                producer = evaluation["producer"]
                if (
                    producer["grid_point"] != grid_point
                    or producer["checkpoint_name"] != result["checkpoint_filename"]
                ):
                    raise ValueError(
                        "A PGExplainer evaluation does not match the checkpoint or hyperparameter setting of its fit."
                    )
                identity = (
                    str(evaluation["case_id"]),
                    evaluation["seed"],
                    evaluation["sampler"],
                    evaluation["score_transform"],
                    evaluation["score_semantics"],
                )
                if identity != (case, seed, sampler, transform, "keep_logit"):
                    raise ValueError(
                        "A PGExplainer evaluation does not match the case, seed, or evaluation settings of its fit."
                    )
    summary = {
        "selected_config_index": config,
        "selected_grid_point": selection["selected_grid_point"],
        "summaries": [
            {
                **summarize_records(
                    [
                        result["evaluations"][transform][sampler]
                        for result in results.values()
                    ],
                    method=PG_METHOD,
                    cases=[str(case) for case in plan["test_case_ids"]],
                    seeds=list(PG_FINAL_SEEDS),
                ),
                "selected_score_transform": selection["selected_score_transform"],
                "selected_sampler": selection["selected_sampler"],
            }
            for transform in SCORE_TRANSFORMS
            for sampler in SAMPLERS
        ],
    }
    output = (
        Path(args.output)
        if args.output
        else get_result_dir() / HELDOUT_SUMMARY_FILENAME
    )
    atomic_write_json(output, summary, indent=2, sort_keys=True, allow_nan=False)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_split(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--split",
            default=DEFAULT_STRUCTURAL_SPLIT_NAME,
            type=check_structural_split_name,
            help="Name of the evaluation split (default split_b).",
        )

    plan = subparsers.add_parser("plan-hpo")
    plan.add_argument("--output")
    add_split(plan)
    plan.set_defaults(handler=_plan_hpo)

    fit = subparsers.add_parser("fit")
    fit.add_argument("--study", choices=PG_STUDY_CHOICES, required=True)
    fit.add_argument("--plan")
    fit.add_argument("--case-id", required=True)
    fit.add_argument("--config-index", required=True, type=int)
    fit.add_argument("--seed", required=True, type=int)
    fit.add_argument("--output-dir")
    fit.add_argument("--batch-size", type=int, default=32)
    fit.add_argument("--device", default="cuda:0")
    add_split(fit)
    fit.set_defaults(handler=_fit_one)

    fit_many = subparsers.add_parser("fit-many")
    fit_many.add_argument("--study", choices=PG_STUDY_CHOICES, required=True)
    fit_many.add_argument("--plan")
    fit_many.add_argument("--case-id", required=True)
    fit_many.add_argument("--selection")
    fit_many.add_argument("--output-dir")
    fit_many.add_argument("--batch-size", type=int, default=32)
    fit_many.add_argument("--device", default="cuda:0")
    add_split(fit_many)
    fit_many.set_defaults(handler=_fit_many)

    aggregate = subparsers.add_parser("aggregate-hpo")
    aggregate.add_argument("--plan")
    aggregate.add_argument("--results-root")
    aggregate.add_argument("--output")
    add_split(aggregate)
    aggregate.set_defaults(handler=_aggregate_hpo)

    heldout = subparsers.add_parser("aggregate-heldout")
    heldout.add_argument("--plan")
    heldout.add_argument("--selection")
    heldout.add_argument("--results-root")
    heldout.add_argument("--output")
    add_split(heldout)
    heldout.set_defaults(handler=_aggregate_heldout)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
