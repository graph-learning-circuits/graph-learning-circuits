"""Compute and cache the raw feature bank for InterpBench-style cases.

Without --case-id this covers the whole staged InterpBench and ATB bank.

Run it as a module, for example: python -m scripts.line_graph.precompute_interpbench_feature_bank --case-id 3 --device cuda:0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mi.data.feature_bank import (
    FeatureBankLayout,
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    INTERPBENCH_RAW_FEATURE_VERSION,
    canonicalize_feature_version,
)
from mi.data.interpbench_feature_bank import materialize_interpbench_case_feature_bank
from mi.data.interpbench_program_analysis import (
    default_staged_structural_case_bank_ids,
)
from mi.utils.paths import get_cache_dir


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
        description=__doc__,
    )
    parser.add_argument(
        "--case-id",
        dest="case_ids",
        action="append",
        help=(
            "InterpBench-style case ID to materialize. Repeat to process multiple cases."
        ),
    )
    parser.add_argument(
        "--include-ioi",
        action="store_true",
        help="Include InterpBench IOI cases when --case-id is omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_cache_dir() / "raw_feature_bank",
        help="Root directory for the feature-bank cache.",
    )
    parser.add_argument("--device", default="cpu", help="Device for raw-feature extraction.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-query-size", type=int, default=INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE)
    parser.add_argument("--val-query-size", type=int, default=INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE)
    parser.add_argument("--train-support-size", type=int, default=INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE)
    parser.add_argument("--val-support-size", type=int, default=INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE)
    parser.add_argument(
        "--feature-version",
        default=INTERPBENCH_RAW_FEATURE_VERSION,
        help="Semantic feature-bank contract name to write into manifests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_version = canonicalize_feature_version(args.feature_version)
    case_ids = _resolve_case_ids(args.case_ids, include_ioi=args.include_ioi)

    layout = FeatureBankLayout(args.output_dir)
    print(f"Writing InterpBench feature bank to {layout.root}")
    for case_id in case_ids:
        manifest = materialize_interpbench_case_feature_bank(
            case_id,
            layout=layout,
            batch_size=args.batch_size,
            train_query_size=args.train_query_size,
            val_query_size=args.val_query_size,
            train_support_size=args.train_support_size,
            val_support_size=args.val_support_size,
            device=args.device,
            feature_version=feature_version,
        )
        print(
            f"Materialized {manifest.benchmark}/{manifest.case_id}: "
            f"nodes={manifest.graph.num_nodes} edges={manifest.graph.num_edges} "
            f"shards={len(manifest.shards)}"
        )


if __name__ == "__main__":
    main()
