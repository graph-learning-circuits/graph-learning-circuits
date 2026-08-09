"""Merge per-case discrepancy-analysis shards into one combined JSON artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mi.data.exact_circuit_classes import case_sort_key
from mi.evaluation.interpbench_discrepancy_analysis import (
    case_discrepancy_analysis_from_dict,
    summarize_case_discrepancy_analyses,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing per-case JSON shards.",
    )
    parser.add_argument(
        "--input-jsons",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit JSON shard paths. When omitted, all *.json files in --input-dir are used.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Path for the merged JSON artifact.",
    )
    return parser


def resolve_input_paths(args: argparse.Namespace) -> list[Path]:
    if args.input_jsons:
        return [path.resolve() for path in args.input_jsons]
    if args.input_dir is None:
        raise ValueError("Provide either --input-jsons or --input-dir.")
    return sorted(args.input_dir.glob("*.json"))


def main() -> None:
    args = build_parser().parse_args()
    input_paths = resolve_input_paths(args)
    if not input_paths:
        raise ValueError("No discrepancy-analysis JSON shards were found.")

    analysis_contract: dict[str, object] | None = None
    selected_case_index_by_id: dict[str, dict[str, object]] = {}
    results_by_case_id: dict[str, dict[str, object]] = {}

    for path in input_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        shard_contract = dict(payload.get("analysis_contract", {}))
        if analysis_contract is None:
            analysis_contract = shard_contract
        elif shard_contract != analysis_contract:
            raise ValueError(
                "Input shards use inconsistent analysis contracts: "
                f"{path}"
            )
        for case_summary in payload.get("selected_case_index", []):
            case_id = str(case_summary["case_id"])
            selected_case_index_by_id[case_id] = dict(case_summary)
        for result in payload.get("results", []):
            case_id = str(result["case_id"])
            if case_id in results_by_case_id:
                raise ValueError(
                    "Duplicate discrepancy-analysis result for case "
                    f"{case_id!r}: {path}"
                )
            results_by_case_id[case_id] = dict(result)

    ordered_case_ids = sorted(results_by_case_id, key=case_sort_key)
    ordered_results = [results_by_case_id[case_id] for case_id in ordered_case_ids]
    ordered_analyses = [
        case_discrepancy_analysis_from_dict(result)
        for result in ordered_results
    ]
    merged_payload = {
        "analysis_contract": analysis_contract or {},
        "selected_case_ids": ordered_case_ids,
        "progress": {
            "n_selected_cases": len(ordered_case_ids),
            "n_completed_cases": len(ordered_case_ids),
            "completed_case_ids": ordered_case_ids,
        },
        "selected_case_index": [
            selected_case_index_by_id[case_id]
            for case_id in ordered_case_ids
            if case_id in selected_case_index_by_id
        ],
        "summary": summarize_case_discrepancy_analyses(ordered_analyses),
        "results": ordered_results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(merged_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
