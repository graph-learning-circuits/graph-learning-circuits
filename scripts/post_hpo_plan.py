#!/usr/bin/env python3
"""Write the final training plan from the hyperparameter search results.

For each GCL configuration, the script selects the hyperparameter setting with the
highest validation AUROC, averaged with equal weight per group of related cases.
Ties go to the lower setting index.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from config.study import (
    DEFAULT_STUDY_MANIFEST_PATH,
    HPO_PROFILE_NAMES,
    load_study_manifest,
)
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.evaluation.structural_selection import PIPELINES, pipeline_metric
from mi.file_io import atomic_write_json
from mi.importance.dagformer_config import (
    require_no_removed_dagformer_config_fields,
)
from mi.importance.hpo.selection_rules import (
    DEFAULT_SELECTION_RULE,
    case_scores,
    fold_weighted_mean,
    select_configuration,
)
from mi.utils.paths import get_data_dir, get_result_dir
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    check_structural_split_name,
    structural_split_record_identity,
)

PLAN_SCHEMA_VERSION = 1
DEFAULT_PLAN_FILENAME = "post_hpo_plan.json"
SUMMARY_FILENAME = "summary.json"


class PostHPOPlanError(RuntimeError):
    """Raised when the final training plan cannot be built or read."""


def _mapping(value: object, *, surface: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PostHPOPlanError(f"{surface} must be an object.")
    return dict(value)


def load_candidate_summaries(results_root: str | Path) -> list[dict[str, object]]:
    """Read every ``summary.json`` below a result directory."""
    root = Path(results_root).expanduser().resolve()
    if not root.is_dir():
        raise PostHPOPlanError(f"No results directory at {root}.")
    summaries: list[dict[str, object]] = []
    seen: set[tuple[str, int, int]] = set()
    for path in sorted(root.rglob(SUMMARY_FILENAME)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = _mapping(payload, surface=f"Summary at {path}")
        if summary.get("schema_version") != PLAN_SCHEMA_VERSION:
            raise PostHPOPlanError(f"Unsupported summary schema_version at {path}.")
        identity = _candidate_identity(summary)
        if identity in seen:
            raise PostHPOPlanError(
                f"Two summaries describe GCL configuration {identity[0]!r}, "
                f"hyperparameter setting {identity[1]}, seed {identity[2]}."
            )
        seen.add(identity)
        summary["result_dir"] = str(path.parent.relative_to(root).as_posix())
        summaries.append(summary)
    if not summaries:
        raise PostHPOPlanError(f"No summaries found below {root}.")
    return summaries


def _candidate_row(summary: Mapping[str, object]) -> dict[str, object]:
    row = _mapping(summary.get("row"), surface="Summary row")
    try:
        require_no_removed_dagformer_config_fields(
            row,
            backend=summary.get("backend"),
            surface="Summary row",
        )
    except ValueError as error:
        raise PostHPOPlanError(str(error)) from error
    if row.get("selection_metric_contract_ok") is not True:
        raise PostHPOPlanError(
            f"Summary for {summary['arm_name']!r}, hyperparameter setting "
            f"{summary['config_idx']} did not use AUROC on InterpBench's promoted edges "
            "as the selection metric."
        )
    if summary.get("selection_metric") != OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC:
        raise PostHPOPlanError(
            f"Summary for {summary['arm_name']!r}, hyperparameter setting "
            f"{summary['config_idx']} did not use AUROC on InterpBench's promoted edges "
            "as the selection metric."
        )
    return row


def validate_current_study_arm_identity(
    record: Mapping[str, object],
    *,
    manifest,
    surface: str,
):
    """Return the GCL configuration of a record after checking the record against it."""
    arm_name = record.get("arm_name")
    if not isinstance(arm_name, str) or not arm_name:
        raise PostHPOPlanError(f"{surface} is missing arm_name.")
    try:
        arm = manifest.arm(arm_name)
    except ValueError as error:
        raise PostHPOPlanError(
            f"{surface} names unknown GCL configuration {arm_name!r}."
        ) from error
    expected_fields = {
        "backend": arm.grid,
        "operator": arm.operator,
        "modular_selection": arm.modular_selection.to_dict(),
    }
    mismatches = {
        field: {"expected": expected, "observed": record.get(field)}
        for field, expected in expected_fields.items()
        if record.get(field) != expected
    }
    if mismatches:
        raise PostHPOPlanError(
            f"{surface} does not match GCL configuration {arm_name!r}: {mismatches}."
        )
    return arm


def validate_post_hpo_arm_binding(
    record: Mapping[str, object],
    *,
    manifest,
    surface: str,
) -> None:
    """Check a final training plan row or result against its GCL configuration."""
    arm = validate_current_study_arm_identity(
        record,
        manifest=manifest,
        surface=surface,
    )
    arm_name = arm.name
    raw_config_idx = record.get("selected_config_idx")
    if type(raw_config_idx) is not int:
        raise PostHPOPlanError(f"{surface} is missing an integer selected_config_idx.")
    config_idx = raw_config_idx
    if config_idx not in manifest.selected_config_indices(arm.grid):
        raise PostHPOPlanError(
            f"{surface} selects hyperparameter setting {config_idx}, which is not "
            f"in the {manifest.hpo_profile_name!r} profile for {arm.grid!r}."
        )
    selected_hpo_row = record.get("selected_hpo_row")
    selected_config = record.get("selected_config")
    if selected_hpo_row is not None:
        if not isinstance(selected_hpo_row, Mapping):
            raise PostHPOPlanError(f"{surface} selected_hpo_row must be an object.")
        for key in ("selected_score_transform", "selected_sampler"):
            if record.get(key) != selected_hpo_row.get(key):
                raise PostHPOPlanError(
                    f"{surface} {key} differs from selected_hpo_row."
                )
        selected_row_idx = selected_hpo_row.get("config_idx")
        if type(selected_row_idx) is not int or selected_row_idx != config_idx:
            raise PostHPOPlanError(
                f"{surface} selected_config_idx disagrees with selected_hpo_row."
            )
        selected_row_backend = selected_hpo_row.get("backend")
        if selected_row_backend != arm.grid:
            raise PostHPOPlanError(
                f"{surface} selected_hpo_row backend disagrees with GCL "
                f"configuration {arm_name!r}."
            )
        selected_config = selected_hpo_row.get("config")
    if not isinstance(selected_config, Mapping):
        raise PostHPOPlanError(
            f"{surface} is missing its selected hyperparameter setting."
        )
    for carrier_name, carrier in (
        ("record", record),
        ("selected hyperparameter setting", selected_config),
    ):
        carrier_backend = carrier.get("backend")
        if carrier_backend != arm.grid:
            raise PostHPOPlanError(
                f"{surface} {carrier_name} backend disagrees with GCL "
                f"configuration {arm_name!r}."
            )
    configured_arm = selected_config.get("study_arm_name")
    if configured_arm != arm_name:
        raise PostHPOPlanError(
            f"{surface} selected hyperparameter setting names GCL configuration "
            f"{configured_arm!r}, not {arm_name!r}."
        )
    try:
        require_no_removed_dagformer_config_fields(
            record,
            backend=arm.grid,
            surface=surface,
        )
    except ValueError as error:
        raise PostHPOPlanError(str(error)) from error


def candidate_case_scores(summary: Mapping[str, object]) -> list[dict[str, object]]:
    """Return the validation AUROC of each case in one summary."""
    row = _candidate_row(summary)
    runs = row.get("runs")
    if not isinstance(runs, list) or len(runs) != 1:
        raise PostHPOPlanError(
            f"Summary for {summary['arm_name']!r}, hyperparameter setting "
            f"{summary['config_idx']} records "
            f"{0 if not isinstance(runs, list) else len(runs)} runs. "
            "Expected exactly one."
        )
    run = _mapping(runs[0], surface="Summary run")
    results = run.get("validation_case_results")
    if not isinstance(results, list) or not results:
        raise PostHPOPlanError(
            f"Summary for {summary['arm_name']!r}, hyperparameter setting "
            f"{summary['config_idx']} records no per-case validation results."
        )
    return case_scores(results)


def select_arm_winner(
    summaries: Sequence[Mapping[str, object]],
) -> tuple[dict[str, object], float]:
    """Return the summary of the selected hyperparameter setting and its selection value."""
    if not summaries:
        raise PostHPOPlanError("Expected at least one summary for a GCL configuration.")
    by_config: dict[int, dict[str, object]] = {}
    for summary in summaries:
        config_idx = int(_candidate_row(summary)["config_idx"])
        if config_idx in by_config:
            raise PostHPOPlanError(
                f"GCL configuration {summary['arm_name']!r} has two summaries for "
                f"hyperparameter setting {config_idx}."
            )
        by_config[config_idx] = dict(summary)
    config_idx, value = select_configuration(
        {idx: candidate_case_scores(summary) for idx, summary in by_config.items()},
    )
    return by_config[config_idx], value


def candidate_split(summary: Mapping[str, object]) -> tuple[str, str]:
    """Return the split name and SHA-256 identifier recorded in one summary."""
    name = summary.get("split_name")
    if not isinstance(name, str) or not name:
        raise PostHPOPlanError("Summary does not record split_name.")
    name = check_structural_split_name(name)
    row = _candidate_row(summary)
    protocol = row.get("protocol")
    protocol_identity = (
        protocol.get("split_identity_sha256") if isinstance(protocol, Mapping) else None
    )
    identity = summary.get("split_identity_sha256")
    if identity is None:
        identity = protocol_identity
    if not isinstance(identity, str) or not identity:
        raise PostHPOPlanError(
            f"Summary for {summary['arm_name']!r}, hyperparameter setting "
            f"{summary['config_idx']} does not record split_identity_sha256."
        )
    if identity != protocol_identity:
        raise PostHPOPlanError(
            "Summary and protocol disagree on split_identity_sha256."
        )
    return name, identity


def _shared_split(
    summaries: Sequence[Mapping[str, object]], *, split_name: str
) -> tuple[str, str]:
    """Return the split of all summaries after checking that it is the requested split."""
    if not summaries:
        raise PostHPOPlanError(
            "No summaries cover the requested hyperparameter settings."
        )
    splits = {candidate_split(summary) for summary in summaries}
    if len(splits) != 1:
        raise PostHPOPlanError(
            "The summaries come from more than one split: "
            f"{sorted(splits)}. Use the results of one split only."
        )
    name, identity = next(iter(splits))
    if name != str(split_name):
        raise PostHPOPlanError(
            f"The summaries ran on split {name!r}, not on the requested "
            f"split {split_name!r}."
        )
    if identity != structural_split_record_identity(name):
        raise PostHPOPlanError(
            "The summaries do not match the SHA-256 identifier of the split record."
        )
    return name, identity


def _candidate_identity(summary: Mapping[str, object]) -> tuple[str, int, int]:
    row = _candidate_row(summary)
    runs = row.get("runs")
    if not isinstance(runs, list) or len(runs) != 1:
        raise PostHPOPlanError("Summary must record exactly one run.")
    run = _mapping(runs[0], surface="Summary run")
    index, seed = summary.get("config_idx"), summary.get("seed")
    values = (index, seed, row.get("config_idx"), run.get("seed"))
    if (
        any(type(value) is not int for value in values)
        or row["config_idx"] != index
        or run["seed"] != seed
    ):
        raise PostHPOPlanError("Summary and run disagree on config_idx or seed.")
    return str(summary["arm_name"]), index, seed


def _declared_candidate_inventory(manifest, candidate_indices_by_arm):
    inventory = (
        {
            arm.name: manifest.selected_config_indices(arm.grid)
            for arm in manifest.promotion_eligible_arms
        }
        if candidate_indices_by_arm is None
        else candidate_indices_by_arm
    )
    if not inventory:
        raise PostHPOPlanError(
            "The list of requested hyperparameter settings is empty."
        )
    for arm_name, indices in inventory.items():
        allowed = manifest.selected_config_indices(manifest.arm(arm_name).grid)
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(type(index) is not int or index not in allowed for index in indices)
        ):
            raise PostHPOPlanError(
                f"Requested hyperparameter settings for GCL configuration {arm_name!r} "
                "are empty, repeated, or outside its profile."
            )
    return {arm_name: list(indices) for arm_name, indices in inventory.items()}


def _require_candidate_coverage(manifest, summaries, candidate_indices_by_arm):
    inventory = _declared_candidate_inventory(manifest, candidate_indices_by_arm)
    expected = {
        (arm_name, index, seed)
        for arm_name, indices in inventory.items()
        for index in indices
        for seed in manifest.hpo_seeds
    }
    observed = [_candidate_identity(summary) for summary in summaries]
    if len(set(observed)) != len(observed):
        raise PostHPOPlanError("The hyperparameter search results contain duplicates.")
    missing, unexpected = (
        sorted(expected - set(observed)),
        sorted(set(observed) - expected),
    )
    if missing or unexpected:
        raise PostHPOPlanError(
            f"Hyperparameter search results do not match the requested settings: missing={missing}, unexpected={unexpected}."
        )
    return inventory


def build_plan(
    manifest,
    summaries: Sequence[Mapping[str, object]],
    *,
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
    candidate_indices_by_arm: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, object]:
    """Return the final training plan with one selected setting per GCL configuration."""
    split_name = check_structural_split_name(split_name)
    memory_checks = sorted(
        f"{summary['arm_name']} c{int(summary['config_idx']):02d}"
        for summary in summaries
        if summary.get("memory_check") is True
    )
    if memory_checks:
        raise PostHPOPlanError(
            "These summaries come from a --memory-check run, which stops after two "
            "validation evaluations and cannot be used for selection: "
            f"{memory_checks}. Use the results of full runs instead."
        )
    resolved_split_name, split_identity = _shared_split(
        summaries, split_name=split_name
    )
    by_arm: dict[str, list[Mapping[str, object]]] = {}
    for summary in summaries:
        arm_name = str(summary["arm_name"])
        validate_current_study_arm_identity(
            summary,
            manifest=manifest,
            surface=f"Summary for GCL configuration {arm_name!r}",
        )
        if summary.get("manifest_id") != manifest.manifest_id:
            raise PostHPOPlanError(
                f"Summary for GCL configuration {arm_name!r} does not name the "
                "current study manifest."
            )
        if str(summary["hpo_profile"]) != manifest.hpo_profile_name:
            raise PostHPOPlanError(
                f"Summary for GCL configuration {arm_name!r} ran under profile "
                f"{summary['hpo_profile']!r}, not {manifest.hpo_profile_name!r}."
            )
        by_arm.setdefault(arm_name, []).append(summary)
    candidate_inventory = _require_candidate_coverage(
        manifest, summaries, candidate_indices_by_arm
    )
    rows: list[dict[str, object]] = []
    for row_index, arm_name in enumerate(sorted(by_arm)):
        arm = manifest.arm(arm_name)
        arm_summaries = by_arm[arm_name]
        winner, selection_value = select_arm_winner(arm_summaries)
        selected_row = _candidate_row(winner)
        plan_row_payload = {
            "row_index": row_index,
            "arm_name": arm_name,
            "backend": arm.grid,
            "operator": arm.operator,
            "promotion_eligible": arm.promotion_eligible,
            "modular_selection": arm.modular_selection.to_dict(),
            "selected_config_idx": int(selected_row["config_idx"]),
            "selected_common_step": selected_row.get("selected_common_step"),
            "selected_score_transform": selected_row["selected_score_transform"],
            "selected_sampler": selected_row["selected_sampler"],
            "selected_hpo_row": selected_row,
            "selection_value": selection_value,
            "mean_best_metric": float(selected_row["mean_best_metric"]),
            "candidate_count": len(arm_summaries),
            "candidates": [
                {
                    "config_idx": int(_candidate_row(summary)["config_idx"]),
                    "selection_value": fold_weighted_mean(
                        candidate_case_scores(summary)
                    ),
                    "mean_best_metric": float(
                        _candidate_row(summary)["mean_best_metric"]
                    ),
                    "mean_best_step": float(_candidate_row(summary)["mean_best_step"]),
                    "selected_common_step": _candidate_row(summary).get(
                        "selected_common_step"
                    ),
                    "result_dir": summary.get("result_dir", ""),
                }
                for summary in sorted(
                    arm_summaries,
                    key=lambda item: int(_candidate_row(item)["config_idx"]),
                )
            ],
        }
        validate_post_hpo_arm_binding(
            plan_row_payload,
            manifest=manifest,
            surface=f"Final training plan row for GCL configuration {arm_name!r}",
        )
        rows.append(plan_row_payload)
    if not rows:
        raise PostHPOPlanError("The results cover no GCL configuration.")
    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "manifest_id": manifest.manifest_id,
        "hpo_profile": manifest.hpo_profile_name,
        "hpo_candidate_inventory": candidate_inventory,
        "selection_metric": {
            "name": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
            "direction": "max",
        },
        "selection_rule": DEFAULT_SELECTION_RULE,
        # The name selects the split record, and the SHA-256 identifier fixes
        # its content.
        "split_name": resolved_split_name,
        "split_identity_sha256": split_identity,
        "fold_count": manifest.fold_count,
        "post_hpo_seeds": list(manifest.post_hpo_seeds),
        "evaluation_inventory": dict(manifest.payload["evaluation_inventory"]),
        "rows": rows,
    }


def validate_post_hpo_plan(
    plan: Mapping[str, object],
    *,
    surface: str,
) -> None:
    """Check a final training plan and each of its rows against the study manifest."""
    if plan.get("schema_version") != PLAN_SCHEMA_VERSION:
        raise PostHPOPlanError(f"Unsupported final training plan schema at {surface}.")
    rows = plan.get("rows")
    if not isinstance(rows, list) or not rows:
        raise PostHPOPlanError(f"Final training plan at {surface} has no rows.")
    profile = plan.get("hpo_profile")
    if profile not in HPO_PROFILE_NAMES:
        raise PostHPOPlanError(
            f"Final training plan at {surface} names unknown hyperparameter "
            f"search profile {profile!r}."
        )
    try:
        manifest = load_study_manifest(hpo_profile=str(profile))
    except ValueError as error:
        raise PostHPOPlanError(
            f"Final training plan at {surface} cannot load the study manifest."
        ) from error
    if plan.get("manifest_id") != manifest.manifest_id:
        raise PostHPOPlanError(
            f"Final training plan at {surface} does not name the current study manifest."
        )
    plan_selection_rule(plan)
    identity = plan.get("split_identity_sha256")
    if identity != structural_split_record_identity(plan_split_name(plan)):
        raise PostHPOPlanError(
            f"Final training plan at {surface} does not match the SHA-256 "
            "identifier of the split record."
        )
    for index, row in enumerate(rows):
        validate_post_hpo_arm_binding(
            _mapping(row, surface=f"Final training plan row {index}"),
            manifest=manifest,
            surface=f"{surface} row {index}",
        )
        selected = row.get("selected_hpo_row")
        protocol = selected.get("protocol") if isinstance(selected, Mapping) else None
        if (
            not isinstance(protocol, Mapping)
            or protocol.get("split_identity_sha256") != identity
        ):
            raise PostHPOPlanError(
                f"Final training plan at {surface} row {index} does not match the "
                "plan's split_identity_sha256."
            )


def load_plan(path: str | Path) -> dict[str, object]:
    """Load a final training plan and check it against the study manifest."""
    resolved = Path(path).expanduser().resolve(strict=True)
    plan = _mapping(
        json.loads(resolved.read_text(encoding="utf-8")),
        surface=f"Final training plan at {resolved}",
    )
    validate_post_hpo_plan(plan, surface=str(resolved))
    return plan


def plan_selection_rule(plan: Mapping[str, object]) -> str:
    """Return the plan's validation selection rule."""
    rule = plan.get("selection_rule", DEFAULT_SELECTION_RULE)
    if rule != DEFAULT_SELECTION_RULE:
        raise PostHPOPlanError(
            f"Final training plan names an unsupported selection rule {rule!r}."
        )
    return str(rule)


def plan_split_name(plan: Mapping[str, object]) -> str:
    """Return the split name recorded in a plan."""
    name = plan.get("split_name")
    if not isinstance(name, str) or not name:
        raise PostHPOPlanError("Final training plan does not record split_name.")
    return check_structural_split_name(name)


def plan_row(plan: Mapping[str, object], row_index: int) -> dict[str, object]:
    """Return one plan row by its position in the plan."""
    rows = plan.get("rows")
    if not isinstance(rows, list):
        raise PostHPOPlanError("Final training plan rows must be a list.")
    matches = [
        _mapping(row, surface="Final training plan row")
        for row in rows
        if isinstance(row, Mapping) and row.get("row_index") == int(row_index)
    ]
    if len(matches) != 1:
        raise PostHPOPlanError(
            f"Row index {row_index} does not identify exactly one row of the "
            "final training plan."
        )
    return matches[0]


def plan_row_for_arm(plan: Mapping[str, object], arm_name: str) -> dict[str, object]:
    """Return the plan row for one GCL configuration."""
    rows = plan.get("rows")
    if not isinstance(rows, list):
        raise PostHPOPlanError("Final training plan rows must be a list.")
    matches = [
        _mapping(row, surface="Final training plan row")
        for row in rows
        if isinstance(row, Mapping) and row.get("arm_name") == str(arm_name)
    ]
    if len(matches) != 1:
        raise PostHPOPlanError(
            f"Final training plan does not contain exactly one row for GCL "
            f"configuration {arm_name!r}."
        )
    return matches[0]


def validation_observations(plan: Mapping[str, object]) -> list[dict[str, object]]:
    """Return the validation AUROC of each selected setting for every case, choice of raw or absolute scores, and sampling method."""
    observations = []
    for row in plan["rows"]:
        selected = row["selected_hpo_row"]
        records = selected["runs"][0]["validation_case_results"]
        if {record["case_id"] for record in records} != set(selected["case_ids"]):
            raise PostHPOPlanError(
                "Validation results of a selected setting do not cover every case."
            )
        for record in records:
            if record["step"] != row["selected_common_step"]:
                raise PostHPOPlanError(
                    "A validation result of a selected setting is not at "
                    "selected_common_step."
                )
            producer = {
                "selected_config_idx": row["selected_config_idx"],
                "selected_common_step": row["selected_common_step"],
                "selected_score_transform": row["selected_score_transform"],
                "selected_sampler": row["selected_sampler"],
                "fold_index": record["fold_index"],
                "validation_group_id": record["validation_group_id"],
                "split_identity_sha256": plan["split_identity_sha256"],
            }
            for transform, sampler in PIPELINES:
                observations.append(
                    {
                        "method_id": row["arm_name"],
                        "case_id": record["case_id"],
                        "seed": 0,
                        "score_transform": transform,
                        "sampler": sampler,
                        "evaluation_split": "validation",
                        "criterion": "auroc",
                        "score_semantics": "keep_logit",
                        "producer": producer,
                        "value": record["metrics"][pipeline_metric(transform, sampler)],
                    }
                )
    return observations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", default=str(DEFAULT_STUDY_MANIFEST_PATH))
    parser.add_argument("--hpo-profile", choices=HPO_PROFILE_NAMES, default=None)
    parser.add_argument(
        "--arms",
        nargs="+",
        help="GCL configurations to include. Defaults to every configuration "
        "selected for final training.",
    )
    parser.add_argument(
        "--config-indices",
        nargs="+",
        type=int,
        help="Hyperparameter setting indices to require for each GCL configuration. "
        "Defaults to the indices of the hyperparameter search profile.",
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_STRUCTURAL_SPLIT_NAME,
        help="Name of the evaluation split.",
    )
    parser.add_argument(
        "--results-root",
        default="",
        help="Directory with the hyperparameter search results (default MI_DATA_ROOT).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Where to write the plan (default MI_RESULT_ROOT/post_hpo_plan.json).",
    )
    parser.add_argument(
        "--output-name",
        default=DEFAULT_PLAN_FILENAME,
        help="Plan file name below MI_RESULT_ROOT when --output is not given.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = load_study_manifest(args.manifest, hpo_profile=args.hpo_profile)
    results_root = Path(args.results_root) if args.results_root else get_data_dir()
    output_path = (
        Path(args.output) if args.output else get_result_dir() / args.output_name
    )
    split_name = check_structural_split_name(args.split)
    plan = build_plan(
        manifest,
        load_candidate_summaries(results_root),
        split_name=split_name,
        candidate_indices_by_arm={
            arm_name: (
                args.config_indices
                if args.config_indices is not None
                else manifest.selected_config_indices(manifest.arm(arm_name).grid)
            )
            for arm_name in (
                args.arms
                if args.arms is not None
                else manifest.promotion_eligible_arm_names
            )
        },
    )
    atomic_write_json(output_path, plan)
    atomic_write_json(
        output_path.with_name("validation_observations.json"),
        validation_observations(plan),
        allow_nan=False,
    )
    for row in plan["rows"]:
        print(
            f"{row['arm_name']}: config_idx={row['selected_config_idx']} "
            f"{DEFAULT_SELECTION_RULE}={row['selection_value']:.6f} "
            f"mean_best_metric={row['mean_best_metric']:.6f} "
            f"of {row['candidate_count']} hyperparameter settings"
        )
    print(
        f"plan: {output_path} (selection rule {DEFAULT_SELECTION_RULE}, "
        f"split {plan['split_name']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
