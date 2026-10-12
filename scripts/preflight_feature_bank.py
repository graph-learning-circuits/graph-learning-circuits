"""Check that a feature bank can provide the support pools of the selected cases.

The command also checks the directed line graph built without edges and prints a JSON report.
It exits with an error if a case is missing or fails a check.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from contextlib import redirect_stdout
from pathlib import Path

from mi.data.feature_bank import FeatureBankLayout, list_feature_bank_manifests
from mi.data.feature_bank_dataset import FeatureBankSplit
from mi.data.interpbench_program_analysis import default_staged_structural_case_bank_ids
from mi.importance.training.graph_learner import (
    preflight_support_pool_contracts,
    select_case_stores,
)


def _parse_case_ids(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_splits(raw: str) -> tuple[FeatureBankSplit, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("Expected at least one split.")
    return tuple(FeatureBankSplit(value) for value in values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--feature-bank-root",
        type=str,
        required=True,
        help="Feature bank root directory.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="interpbench",
        help="Benchmark whose cases to check.",
    )
    parser.add_argument(
        "--case-ids",
        type=str,
        default="",
        help="Comma-separated case IDs. Omit to check all cross-validation and held-out cases.",
    )
    parser.add_argument(
        "--include-ioi",
        action="store_true",
        help="Include the IOI cases when --case-ids is omitted.",
    )
    parser.add_argument(
        "--require-curated-atb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if a cross-validation or held-out case is missing from the feature bank.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="train,val",
        help="Comma-separated splits to check.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Path to write the JSON payload to. Omit to print it.",
    )
    return parser.parse_args()


def _build_preflight_payload(args: argparse.Namespace) -> dict[str, object]:
    layout = FeatureBankLayout(Path(args.feature_bank_root))
    splits = _parse_splits(args.splits)
    manifests = list_feature_bank_manifests(layout, benchmark=args.benchmark)
    available_case_ids = [manifest.case_id for manifest in manifests]
    available_case_id_set = set(available_case_ids)
    stores = select_case_stores(
        layout,
        benchmark=args.benchmark,
        case_ids=(
            _parse_case_ids(args.case_ids)
            if args.case_ids
            else (
                [
                    case_id
                    for case_id in default_staged_structural_case_bank_ids(
                        include_ioi=args.include_ioi,
                    )
                    if case_id in available_case_id_set
                ]
                if args.benchmark == "interpbench"
                else list(available_case_ids)
            )
        ),
    )
    selected_case_ids = list(stores)
    expected_case_ids: list[str] = []
    missing_expected_case_ids: list[str] = []
    required_curated_atb_error = ""
    if args.benchmark == "interpbench" and not args.case_ids:
        expected_case_ids = default_staged_structural_case_bank_ids(
            include_ioi=args.include_ioi,
        )
        missing_expected_case_ids = [
            case_id
            for case_id in expected_case_ids
            if case_id not in available_case_id_set
        ]
        if args.require_curated_atb and missing_expected_case_ids:
            required_curated_atb_error = (
                "The feature bank must contain all cross-validation and held-out "
                "cases. Missing case IDs: " + ",".join(missing_expected_case_ids)
            )

    graph_hash_present = 0
    bad_cases: list[dict[str, str]] = []
    for case_id, store in sorted(stores.items()):
        if store.manifest.graph.graph_hash:
            graph_hash_present += 1
        try:
            preflight_support_pool_contracts(
                {case_id: store},
                splits=splits,
                require_no_edge_topology=True,
            )
        except Exception as exc:
            bad_cases.append(
                {
                    "case_id": case_id,
                    "error": str(exc),
                }
            )

    payload: dict[str, object] = {
        "feature_bank_root": str(Path(args.feature_bank_root)),
        "benchmark": args.benchmark,
        "splits": [split.value for split in splits],
        "n_cases": len(selected_case_ids),
        "expected_case_ids": expected_case_ids,
        "n_expected_cases": len(expected_case_ids),
        "missing_expected_case_ids": missing_expected_case_ids,
        "n_missing_expected_cases": len(missing_expected_case_ids),
        "require_curated_atb": bool(args.require_curated_atb),
        "required_curated_atb_error": required_curated_atb_error,
        "n_graph_hash_present": graph_hash_present,
        "n_bad_cases": len(bad_cases),
        "bad_cases": bad_cases,
    }
    preflight_errors = []
    if required_curated_atb_error:
        preflight_errors.append(required_curated_atb_error)
    if bad_cases:
        preflight_errors.append(
            "Support pool checks failed for "
            f"{len(bad_cases)} case(s): {[item['case_id'] for item in bad_cases]}."
        )
    payload["preflight_error"] = " ".join(preflight_errors)
    return payload


def main() -> None:
    args = parse_args()
    with redirect_stdout(sys.stderr):
        payload = _build_preflight_payload(args)
    output = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n")
    print(output)
    if payload["preflight_error"]:
        raise SystemExit(payload["preflight_error"])


if __name__ == "__main__":
    main()
