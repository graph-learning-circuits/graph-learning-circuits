#!/usr/bin/env python3
"""Train one selected hyperparameter setting with one seed and evaluate it on the held-out cases."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from mi.file_io import atomic_write_json
from mi.utils.paths import get_data_dir, get_output_dir, get_result_dir
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    active_structural_split_name,
    select_structural_split,
)
from scripts.evaluate_interpbench_checkpoint import (
    DEFAULT_RUNTIME_FEATURE_BATCH_SIZE,
    evaluate_checkpoint,
    resolve_case_ids,
)
from scripts.post_hpo_plan import (
    load_plan,
    plan_row_for_arm,
    plan_selection_rule,
    plan_split_name,
)

RESULT_FILENAME = "result.json"
CHECKPOINT_FILENAME = "checkpoint.pt"


class PostHPOWorkerError(RuntimeError):
    """Raised when one final training task fails."""


def seed_result_dir(
    result_root: Path, *, arm_name: str, config_idx: int, seed: int
) -> Path:
    """Return the result directory of one GCL configuration, hyperparameter setting, and seed."""
    return result_root / str(arm_name) / f"c{int(config_idx):02d}" / f"s{int(seed)}"


def training_argv(
    row: Mapping[str, object],
    *,
    plan_path: Path,
    output_dir: Path,
    seed: int,
    runtime_feature_batch_size: int,
    split_name: str | None = None,
) -> list[str]:
    """Return the command that trains the selected hyperparameter setting of one GCL configuration with one seed."""
    argv = [
        sys.executable,
        "-u",
        "-m",
        "scripts.train_graph_learner",
        "--feature-source",
        "runtime",
        "--runtime-feature-device",
        "cuda:0",
        "--runtime-feature-batch-size",
        str(int(runtime_feature_batch_size)),
        "--output-dir",
        str(output_dir),
        "--device",
        "cuda:0",
        "--post-hpo-plan",
        str(plan_path),
        "--post-hpo-row-index",
        str(int(row["row_index"])),
        "--seed",
        str(int(seed)),
        "--split",
        active_structural_split_name() if split_name is None else str(split_name),
    ]
    return argv


def _selected_config(row: Mapping[str, object]) -> dict[str, object]:
    selected = row.get("selected_hpo_row")
    if not isinstance(selected, Mapping):
        raise PostHPOWorkerError("The plan row is missing selected_hpo_row.")
    config = selected.get("config")
    if not isinstance(config, Mapping):
        raise PostHPOWorkerError("selected_hpo_row is missing its config.")
    return dict(config)


def _trained_checkpoint(train_dir: Path) -> Path:
    checkpoints = sorted(train_dir.glob("*.pt"))
    if len(checkpoints) != 1:
        raise PostHPOWorkerError(
            f"Training wrote {len(checkpoints)} checkpoints in {train_dir}. Expected one."
        )
    return checkpoints[0]


def _resolve_plan_path(plan: str | Path) -> Path:
    """Return the plan path, searching the data root if ``plan`` is not a file."""
    candidate = Path(plan)
    if candidate.is_file():
        return candidate.resolve()
    data_root = get_data_dir()
    staged = sorted(data_root.rglob(candidate.name))
    if len(staged) == 1:
        return staged[0].resolve()
    if not staged:
        raise PostHPOWorkerError(
            f"No final training plan named {candidate.name!r} below {data_root}."
        )
    raise PostHPOWorkerError(
        f"More than one file below the data root is named {candidate.name!r}: {staged}."
    )


def run_post_hpo_task(
    *,
    plan: str | Path,
    arm_name: str,
    seed: int,
    raw_case_ids: str = "",
    runtime_feature_batch_size: int = DEFAULT_RUNTIME_FEATURE_BATCH_SIZE,
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
) -> dict[str, object]:
    """Run one final training task and return its result record."""
    plan_path = _resolve_plan_path(plan)
    plan_payload = load_plan(plan_path)
    if plan_split_name(plan_payload) != str(split_name):
        raise PostHPOWorkerError(
            f"The plan was built on split {plan_split_name(plan_payload)!r}, not on "
            f"the requested split {split_name!r}."
        )
    select_structural_split(split_name)
    case_ids = resolve_case_ids(raw_case_ids)
    row = plan_row_for_arm(plan_payload, arm_name)
    row_selection = row.get("modular_selection")
    if not isinstance(row_selection, Mapping):
        raise PostHPOWorkerError("The plan row is missing modular_selection.")
    if row.get("promotion_eligible") is not True:
        raise PostHPOWorkerError(
            f"GCL configuration {arm_name!r} is not selected for final training."
        )
    if int(seed) not in [int(value) for value in plan_payload["post_hpo_seeds"]]:
        raise PostHPOWorkerError(
            f"Seed {seed} is not one of the plan's post_hpo_seeds."
        )
    config_idx = int(row["selected_config_idx"])
    destination = seed_result_dir(
        get_result_dir(), arm_name=arm_name, config_idx=config_idx, seed=seed
    )
    destination.mkdir(parents=True, exist_ok=True)
    train_dir = (
        get_output_dir()
        / "post_hpo"
        / str(arm_name)
        / f"c{config_idx:02d}"
        / f"s{int(seed)}"
    )
    subprocess.run(
        training_argv(
            row,
            plan_path=plan_path,
            output_dir=train_dir,
            seed=seed,
            runtime_feature_batch_size=runtime_feature_batch_size,
            split_name=split_name,
        ),
        check=True,
    )
    checkpoint = _trained_checkpoint(train_dir)
    published_checkpoint = destination / CHECKPOINT_FILENAME
    shutil.copyfile(checkpoint, published_checkpoint)
    published_train_dir = destination / "train"
    published_train_dir.mkdir(parents=True, exist_ok=True)
    for metrics_path in sorted(train_dir.glob("*.json")):
        shutil.copyfile(metrics_path, published_train_dir / metrics_path.name)
    selection = {
        "manifest_id": plan_payload["manifest_id"],
        "hpo_profile": plan_payload["hpo_profile"],
        "arm_name": str(arm_name),
        "backend": row["backend"],
        "operator": row["operator"],
        "modular_selection": row["modular_selection"],
        "seed": int(seed),
        "selected_config_idx": config_idx,
        "selected_config": _selected_config(row),
        "selected_common_step": row.get("selected_common_step"),
        "selected_score_transform": row["selected_score_transform"],
        "selected_sampler": row["selected_sampler"],
        "selection_rule": plan_selection_rule(plan_payload),
        "split_name": plan_split_name(plan_payload),
        "split_identity_sha256": plan_payload.get("split_identity_sha256"),
    }
    evaluation = evaluate_checkpoint(
        checkpoint=published_checkpoint,
        output_dir=destination / "evaluation",
        case_ids=case_ids,
        method_id=str(arm_name),
        seed=int(seed),
        selection=selection,
        support_materialize_batch_size=runtime_feature_batch_size,
    )
    result = {
        "schema_version": 3,
        **selection,
        "evaluation_contract": evaluation["evaluation_contract"],
        "case_ids": evaluation["case_ids"],
        "producer": evaluation["producer"],
        "evaluation_relative_paths": {
            transform: {
                sampler: {case: f"evaluation/{path}" for case, path in paths.items()}
                for sampler, paths in samplers.items()
            }
            for transform, samplers in evaluation["evaluation_relative_paths"].items()
        },
        "checkpoint_relative_path": CHECKPOINT_FILENAME,
    }
    atomic_write_json(destination / RESULT_FILENAME, result, allow_nan=False)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--plan",
        default="post_hpo_plan.json",
        help="Final training plan. If the path is not a file, the script searches "
        "MI_DATA_ROOT for a file with the same name.",
    )
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--split",
        default=DEFAULT_STRUCTURAL_SPLIT_NAME,
        help="Name of the evaluation split.",
    )
    parser.add_argument(
        "--case-ids",
        default="",
        help="Comma-separated held-out case IDs. Defaults to all held-out cases of the split.",
    )
    parser.add_argument(
        "--runtime-feature-batch-size",
        type=int,
        default=DEFAULT_RUNTIME_FEATURE_BATCH_SIZE,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_post_hpo_task(
        plan=args.plan,
        arm_name=args.arm,
        seed=args.seed,
        raw_case_ids=args.case_ids,
        runtime_feature_batch_size=args.runtime_feature_batch_size,
        split_name=args.split,
    )
    print(
        f"final training configuration={result['arm_name']} config_idx={result['selected_config_idx']} "
        f"seed={result['seed']} split={result['split_name']} "
        f"score_transforms={','.join(result['evaluation_relative_paths'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
