#!/usr/bin/env python3
"""Summarize the held-out evaluations of the final training runs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

from config.study import HPO_PROFILE_NAMES, load_study_manifest
from mi.data.interpbench_program_analysis import heldout_case_ids
from mi.file_io import atomic_write_json
from mi.utils.paths import get_data_dir, get_result_dir
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    check_structural_split_name,
    select_structural_split,
    structural_split_record_identity,
)
from scripts.evaluate_interpbench_checkpoint import SAMPLERS
from scripts.post_hpo_plan import (
    PostHPOPlanError,
    load_plan,
    plan_selection_rule,
    validate_post_hpo_arm_binding,
    validate_post_hpo_plan,
)
from scripts.summarize_evaluations import SCORE_TRANSFORMS, summarize_records

RESULT_SCHEMA_VERSION = 3
RESULT_FILENAME = "result.json"
DEFAULT_OUTPUT_FILENAME = "post_hpo_results.json"
CONFIGURATION_FIELDS = (
    "arm_name",
    "backend",
    "operator",
    "modular_selection",
    "selected_config_idx",
    "selected_config",
    "selected_common_step",
    "selected_score_transform",
    "selected_sampler",
)


class PostHPOAggregationError(RuntimeError):
    """Raised when final training results cannot be combined."""


def _mapping(value: object, *, surface: str) -> dict:
    if not isinstance(value, Mapping):
        raise PostHPOAggregationError(f"{surface} must be an object.")
    return dict(value)


@lru_cache(maxsize=len(HPO_PROFILE_NAMES))
def _current_manifest(hpo_profile: str):
    return load_study_manifest(hpo_profile=hpo_profile)


def _validate_promotion_result(result: Mapping, *, surface: str) -> None:
    if result.get("schema_version") != RESULT_SCHEMA_VERSION:
        raise PostHPOAggregationError(
            f"{surface} requires result schema_version {RESULT_SCHEMA_VERSION}."
        )
    profile = result.get("hpo_profile")
    if profile not in HPO_PROFILE_NAMES:
        raise PostHPOAggregationError(
            f"{surface} names unknown hyperparameter search profile {profile!r}."
        )
    manifest = _current_manifest(str(profile))
    if result.get("manifest_id") != manifest.manifest_id:
        raise PostHPOAggregationError(
            f"{surface} does not name the current study manifest."
        )
    try:
        validate_post_hpo_arm_binding(result, manifest=manifest, surface=surface)
    except PostHPOPlanError as error:
        raise PostHPOAggregationError(str(error)) from error
    if type(result.get("seed")) is not int:
        raise PostHPOAggregationError(f"{surface} is missing an integer training seed.")
    producer = _mapping(result.get("producer"), surface=f"{surface} producer")
    selection = _mapping(
        producer.get("selection"), surface=f"{surface} producer selection"
    )
    fields = (
        *CONFIGURATION_FIELDS,
        "manifest_id",
        "hpo_profile",
        "seed",
        "selection_rule",
        "split_name",
        "split_identity_sha256",
    )
    if any(selection.get(field) != result.get(field) for field in fields):
        raise PostHPOAggregationError(
            f"{surface} differs from its recorded checkpoint selection."
        )


def load_promotion_results(results_root: str | Path) -> list[dict]:
    """Read every ``result.json`` and the evaluation files it lists."""
    root = Path(results_root).expanduser().resolve()
    if not root.is_dir():
        raise PostHPOAggregationError(f"No final training results directory at {root}.")
    results = []
    for path in sorted(root.rglob(RESULT_FILENAME)):
        result = _mapping(
            json.loads(path.read_text(encoding="utf-8")), surface=str(path)
        )
        if result.get("schema_version") != RESULT_SCHEMA_VERSION:
            raise PostHPOAggregationError(
                f"Unsupported final training result at {path}."
            )
        references = _mapping(
            result.get("evaluation_relative_paths"), surface="Evaluation paths"
        )
        if set(references) != set(SCORE_TRANSFORMS):
            raise PostHPOAggregationError(
                "Each checkpoint must report raw and absolute scores."
            )
        result["evaluations"] = {}
        for transform, samplers in references.items():
            samplers = _mapping(samplers, surface=f"{transform} evaluation paths")
            if set(samplers) != set(SAMPLERS):
                raise PostHPOAggregationError(
                    "Raw and absolute scores must each report top-k and backward greedy sampling."
                )
            result["evaluations"][transform] = {}
            for sampler, paths in samplers.items():
                paths = _mapping(
                    paths, surface=f"{transform}/{sampler} evaluation paths"
                )
                if set(paths) != set(result["case_ids"]):
                    raise PostHPOAggregationError(
                        "Evaluation paths differ from the recorded cases."
                    )
                result["evaluations"][transform][sampler] = [
                    _mapping(
                        json.loads(
                            (path.parent / relative).read_text(encoding="utf-8")
                        ),
                        surface=f"Evaluation {relative}",
                    )
                    for relative in paths.values()
                ]
        results.append(result)
    if not results:
        raise PostHPOAggregationError(f"No final training results found below {root}.")
    return results


def _split_identity(
    results: Sequence[Mapping], plans: Sequence[Mapping], split_name: str
) -> str:
    identity = structural_split_record_identity(split_name)
    if any(item.get("split_name") != split_name for item in (*results, *plans)):
        raise PostHPOAggregationError(
            "Final training results or plans differ from the requested split."
        )
    if any(
        item.get("split_identity_sha256") != identity for item in (*results, *plans)
    ):
        raise PostHPOAggregationError(
            "Final training results or plans do not match the SHA-256 identifier of the split record."
        )
    return identity


def _shared_metadata(
    results: Sequence[Mapping], plans: Sequence[Mapping], split_name: str
) -> dict:
    identity = _split_identity(results, plans, split_name)
    fields = (
        "manifest_id",
        "hpo_profile",
        "split_name",
        "evaluation_contract",
        "case_ids",
    )
    metadata = {field: results[0][field] for field in fields}
    if any(result[field] != metadata[field] for result in results for field in fields):
        raise PostHPOAggregationError(
            "Final training results differ in manifest, profile, split, evaluation settings, or cases."
        )
    metadata["split_identity_sha256"] = identity
    cases = metadata["case_ids"]
    if not cases or len(set(cases)) != len(cases):
        raise PostHPOAggregationError(
            "Final training result cases must be nonempty and distinct."
        )
    return metadata


def _configuration(results: Sequence[Mapping]) -> dict:
    metadata = {field: results[0].get(field) for field in CONFIGURATION_FIELDS}
    if any(
        any(result.get(field) != value for field, value in metadata.items())
        for result in results
    ):
        raise PostHPOAggregationError(
            "Seeds of one GCL configuration record different hyperparameter settings or training durations."
        )
    return metadata


def _evaluation_records(result: Mapping, transform: str, sampler: str) -> list[dict]:
    evaluations = _mapping(result.get("evaluations"), surface="Sampled evaluations")
    if set(evaluations) != set(SCORE_TRANSFORMS) or any(
        set(_mapping(samplers, surface=f"{name} evaluations")) != set(SAMPLERS)
        for name, samplers in evaluations.items()
    ):
        raise PostHPOAggregationError(
            "Raw and absolute scores must each report top-k and backward greedy sampling."
        )
    records = evaluations[transform][sampler]
    for record in records:
        expected = {
            "method_id": result["arm_name"],
            "seed": result["seed"],
            "sampler": sampler,
            "score_transform": transform,
            "score_semantics": "keep_logit",
            "producer": result["producer"],
        }
        if any(record.get(key) != value for key, value in expected.items()):
            raise PostHPOAggregationError(
                "Evaluation record does not match its result."
            )
    return records


def _plan_binding(row: Mapping, plan: Mapping, configurations: Mapping) -> dict:
    key = str(row["arm_name"]), int(row["selected_config_idx"])
    if key not in configurations:
        raise PostHPOAggregationError(
            f"No final training results for planned GCL configuration and setting {key}."
        )
    block = configurations[key]
    if row["selected_hpo_row"]["config"] != block["selected_config"]:
        raise PostHPOAggregationError(
            f"Plan and final training results differ in the selected hyperparameter setting for {key}."
        )
    if (
        "selected_common_step" in row
        and row["selected_common_step"] != block["selected_common_step"]
    ):
        raise PostHPOAggregationError(
            f"Plan and final training results differ in the selected training duration for {key}."
        )
    for field in ("selected_score_transform", "selected_sampler"):
        if row[field] != block[field]:
            raise PostHPOAggregationError(
                "Final training results differ from the plan in selected_score_transform or selected_sampler."
            )
    if "post_hpo_seeds" in plan and sorted(plan["post_hpo_seeds"]) != block["seeds"]:
        raise PostHPOAggregationError(
            f"Final training seeds do not cover the plan for {key}."
        )
    return {"arm_name": key[0], "selected_config_idx": key[1], "seeds": block["seeds"]}


def _selection_plans(plans: Sequence[Mapping], configurations: Mapping) -> list[dict]:
    return [
        {
            "selection_rule": plan_selection_rule(plan),
            "arms": [
                _plan_binding(row, plan, configurations)
                for row in plan["rows"]
                if row.get("promotion_eligible", True)
            ],
        }
        for plan in plans
    ]


def _expected_seeds(seeds: Sequence[int] | None, plans: Sequence[Mapping]) -> list[int]:
    if seeds is None:
        planned = {
            tuple(sorted(plan["post_hpo_seeds"]))
            for plan in plans
            if "post_hpo_seeds" in plan
        }
        if len(planned) != 1:
            raise PostHPOAggregationError(
                "Supply explicit seeds or plans that declare one set of seeds."
            )
        seeds = next(iter(planned))
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int for seed in seeds)
    ):
        raise PostHPOAggregationError(
            "Expected seeds must be nonempty distinct integers."
        )
    return sorted(seeds)


def _group_results(results: Sequence[Mapping]) -> dict[str, list[Mapping]]:
    by_arm, selected, seen = {}, {}, set()
    for index, result in enumerate(results):
        _validate_promotion_result(result, surface=f"Final training result {index}")
        arm, config, seed = (
            result["arm_name"],
            result["selected_config_idx"],
            result["seed"],
        )
        if (arm, config, seed) in seen:
            raise PostHPOAggregationError(
                f"Two final training results describe GCL configuration, setting, and seed {(arm, config, seed)}."
            )
        if selected.setdefault(arm, config) != config:
            raise PostHPOAggregationError(
                f"GCL configuration {arm!r} has more than one selected hyperparameter setting."
            )
        seen.add((arm, config, seed))
        by_arm.setdefault(arm, []).append(result)
    return by_arm


def aggregate(
    results: Sequence[Mapping],
    *,
    plans: Sequence[Mapping] = (),
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
    seeds: Sequence[int] | None = None,
    expected_case_ids: Sequence[str] | None = None,
) -> dict:
    """Return summaries of the final training results over all held-out cases and seeds."""
    if not results:
        raise PostHPOAggregationError("No final training results to aggregate.")
    for index, plan in enumerate(plans):
        try:
            validate_post_hpo_plan(plan, surface=f"Aggregation plan {index}")
            plan_selection_rule(plan)
        except PostHPOPlanError as error:
            raise PostHPOAggregationError(str(error)) from error
    seeds = _expected_seeds(seeds, plans)
    by_arm = _group_results(results)
    metadata = _shared_metadata(results, plans, split_name)
    if expected_case_ids is None:
        select_structural_split(split_name)
        expected_case_ids = heldout_case_ids()
    if set(metadata["case_ids"]) != set(expected_case_ids):
        raise PostHPOAggregationError(
            "Final training results do not cover the expected held-out cases exactly."
        )
    metadata["case_ids"] = list(expected_case_ids)
    summaries, configurations = [], {}
    for arm, rows in sorted(by_arm.items()):
        rows = sorted(rows, key=lambda result: result["seed"])
        configuration = _configuration(rows)
        key = arm, configuration["selected_config_idx"]
        configurations[key] = {**configuration, "seeds": seeds}
        for transform in SCORE_TRANSFORMS:
            for sampler in SAMPLERS:
                records = [
                    record
                    for result in rows
                    for record in _evaluation_records(result, transform, sampler)
                ]
                summary = summarize_records(
                    records, method=key[0], cases=metadata["case_ids"], seeds=seeds
                )
                summaries.append({**summary, **configuration})
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        **metadata,
        "summaries": summaries,
        "selection_plans": _selection_plans(plans, configurations),
    }


def _resolve_plan_path(plan: str) -> Path:
    candidate = Path(plan)
    if candidate.is_file():
        return candidate.resolve()
    staged = get_data_dir() / plan
    if staged.is_file():
        return staged.resolve()
    raise PostHPOAggregationError(
        f"No final training plan at {plan!r} or below {get_data_dir()}."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        default="",
        help="Directory with the final training results (default MI_DATA_ROOT).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output file (default MI_RESULT_ROOT/post_hpo_results.json).",
    )
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_FILENAME)
    parser.add_argument(
        "--plans",
        nargs="*",
        default=[],
        help="Final training plans with the selected hyperparameter settings and seeds.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Seeds to require when no plan lists them.",
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_STRUCTURAL_SPLIT_NAME,
        type=check_structural_split_name,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_root = Path(args.results_root) if args.results_root else get_data_dir()
    output_path = (
        Path(args.output) if args.output else get_result_dir() / args.output_name
    )
    tables = aggregate(
        load_promotion_results(results_root),
        plans=[load_plan(_resolve_plan_path(plan)) for plan in args.plans],
        split_name=args.split,
        seeds=args.seeds,
    )
    atomic_write_json(output_path, tables, allow_nan=False)
    print(
        f"Saved {len(tables['summaries'])} configuration and sampling method summaries: {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
