"""Compute the feature bank for every InterpBench-style case that is not yet cached.

One scheduler task per missing case.
Without --case-id this covers the staged non-IOI InterpBench and ATB cases.
"""

from __future__ import annotations

import argparse
import textwrap

from mi.data.feature_bank import (
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    INTERPBENCH_RAW_FEATURE_VERSION,
    canonicalize_feature_version,
)
from mi.data.interpbench_program_analysis import (
    default_staged_structural_case_bank_ids,
)
from scripts.line_graph.orchestration import (
    run_interpbench_feature_bank_phase,
    submit_interpbench_feature_bank_phase,
)


def _resolve_case_ids(
    requested_case_ids: list[str] | None,
    *,
    include_ioi: bool,
) -> list[str]:
    maintained_case_ids = default_staged_structural_case_bank_ids(include_ioi=include_ioi)
    if not requested_case_ids:
        return maintained_case_ids
    case_ids = list(dict.fromkeys(str(case_id).strip() for case_id in requested_case_ids if str(case_id).strip()))
    if not case_ids:
        raise ValueError("Expected at least one InterpBench case ID in --case-id.")
    allowed_case_ids = set(maintained_case_ids)
    rejected_case_ids = [case_id for case_id in case_ids if case_id not in allowed_case_ids]
    if rejected_case_ids:
        raise ValueError(
            "Explicit InterpBench feature-bank --case-id values must come from the "
            "maintained staged structural bank. Rejected case IDs: "
            f"{rejected_case_ids}."
        )
    return case_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Root directory for the feature-bank cache.",
    )
    parser.add_argument(
        "--case-id",
        dest="case_ids",
        action="append",
        help="Case to compute. Repeat for several; omit to cover every missing case.",
    )
    parser.add_argument(
        "--include-ioi",
        action="store_true",
        help="Include the IOI cases when --case-id is omitted.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--train-query-size",
        type=int,
        default=INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
        help="Query prompts per training case.",
    )
    parser.add_argument(
        "--val-query-size",
        type=int,
        default=INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
        help="Query prompts per validation case.",
    )
    parser.add_argument(
        "--train-support-size",
        type=int,
        default=INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
        help="Support prompts per training case.",
    )
    parser.add_argument(
        "--val-support-size",
        type=int,
        default=INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
        help="Support prompts per validation case.",
    )
    parser.add_argument(
        "--feature-version",
        default=INTERPBENCH_RAW_FEATURE_VERSION,
        help="Feature-bank contract name to write into the manifests.",
    )
    parser.add_argument(
        "--time-limit",
        default=None,
        help="Wall-clock limit per task, in scheduler format.",
    )
    parser.add_argument(
        "--mem",
        default=None,
        help="Memory to request per task.",
    )
    parser.add_argument(
        "--dependency-job-id",
        dest="dependency_job_ids",
        action="append",
        help="Job this array must wait for. Repeat for several.",
    )
    parser.add_argument(
        "--qos",
        default="normal",
        help="Scheduler quality-of-service to request.",
    )
    parser.add_argument(
        "--partition",
        default=None,
        help="Scheduler partition to submit to.",
    )
    parser.add_argument(
        "--phase-name",
        default="interpbench_feature_bank",
        help="Label for the submitted jobs and their logs.",
    )
    parser.add_argument(
        "--max-parallel-tasks",
        type=int,
        default=8,
        help="Maximum array tasks to keep running at once.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Block until the submitted jobs finish.",
    )
    parser.add_argument(
        "--check-interval",
        type=int,
        default=60,
        help="Seconds between scheduler polls while waiting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and submit nothing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_version = canonicalize_feature_version(args.feature_version)
    case_ids = _resolve_case_ids(args.case_ids, include_ioi=args.include_ioi)
    common_kwargs = dict(
        phase_name=args.phase_name,
        output_dir=args.output_dir,
        case_ids=list(case_ids),
        device=args.device,
        batch_size=args.batch_size,
        train_query_size=args.train_query_size,
        val_query_size=args.val_query_size,
        train_support_size=args.train_support_size,
        val_support_size=args.val_support_size,
        feature_version=feature_version,
        time_limit=args.time_limit,
        mem=args.mem,
        dependency_job_ids=list(args.dependency_job_ids or []),
        qos=args.qos,
        partition=args.partition,
        max_parallel_tasks=args.max_parallel_tasks,
    )
    if args.wait:
        ok = run_interpbench_feature_bank_phase(
            **common_kwargs,
            check_interval=args.check_interval,
        )
        print(f"[interpbench-feature-bank-phase] complete={ok}")
        if not ok:
            raise SystemExit(1)
        return

    job_id, n_tasks = submit_interpbench_feature_bank_phase(
        **common_kwargs,
        dry_run=args.dry_run,
    )
    if job_id is None:
        print("[interpbench-feature-bank-phase] nothing to submit")
        return
    print(f"[interpbench-feature-bank-phase] job_id={job_id} tasks={n_tasks}")


if __name__ == "__main__":
    main()
