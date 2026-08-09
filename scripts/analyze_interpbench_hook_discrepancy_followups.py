"""Run full-model hook-level discrepancy follow-ups for staged InterpBench cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mi.data.exact_circuit_classes import load_staged_circuit_cases
from mi.data.interpbench_circuit_provenance import build_case_ground_truth_provenances
from mi.evaluation.interpbench_discrepancy_analysis import (
    build_case_index_summary,
    score_case_hook_discrepancy_followup,
    summarize_case_hook_discrepancy_followups,
    suppress_expected_tracr_warnings,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure full-model hook-group ablations for the released-only and "
            "rebuilt-only discrepancy nodes of selected staged InterpBench cases."
        )
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        required=True,
        help="Case IDs to score.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--no-mean-cache",
        action="store_true",
        help="Use zero ablations instead of mean-cache ablations.",
    )
    parser.add_argument(
        "--absolute-change",
        action="store_true",
        help="Use the absolute change metric instead of the default relative change.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the JSON payload in addition to stdout.",
    )
    return parser


def build_payload(
    *,
    case_ids: list[str],
    cases_by_id: dict[str, object],
    provenances_by_case: dict[str, object],
    followups: list[object],
    args: argparse.Namespace,
) -> dict[str, object]:
    return {
        "analysis_contract": {
            "graph_surface": "released-only and rebuilt-only discrepancy nodes from released-versus-rebuilt provenance",
            "behavior_surface": (
                "full-model hook-group ablations on the low-level model, leaving all "
                "non-selected supported hooks untouched"
            ),
            "score_name": "retained_behavior_after_ablation",
            "grouping_rule": (
                "score the full discrepancy side set, then the per-head bundles, "
                "per-layer scalar bundles, and global scalar singletons induced by "
                "the supported discrepancy nodes on that side"
            ),
            "use_mean_cache": not bool(args.no_mean_cache),
            "relative_change": not bool(args.absolute_change),
            "device": str(args.device),
            "max_samples": int(args.max_samples),
            "batch_size": int(args.batch_size),
        },
        "selected_case_ids": case_ids,
        "selected_case_index": [
            build_case_index_summary(
                cases_by_id[case_id],
                provenance=provenances_by_case[case_id],
            )
            for case_id in case_ids
        ],
        "summary": summarize_case_hook_discrepancy_followups(followups),
        "results": [followup.to_dict() for followup in followups],
    }


def write_payload_json(output_json: Path, payload: dict[str, object]) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    suppress_expected_tracr_warnings()
    args = build_parser().parse_args()
    case_ids = [str(case_id) for case_id in args.case_ids]
    cases = load_staged_circuit_cases(include_case_ids=case_ids)
    cases_by_id = {case.case_id: case for case in cases}
    provenances = build_case_ground_truth_provenances(cases)
    provenances_by_case = {provenance.case_id: provenance for provenance in provenances}
    followups = [
        score_case_hook_discrepancy_followup(
            case=cases_by_id[case_id],
            provenance=provenances_by_case[case_id],
            device=str(args.device),
            max_samples=int(args.max_samples),
            batch_size=int(args.batch_size),
            use_mean_cache=not bool(args.no_mean_cache),
            relative_change=not bool(args.absolute_change),
        )
        for case_id in case_ids
    ]
    payload = build_payload(
        case_ids=case_ids,
        cases_by_id=cases_by_id,
        provenances_by_case=provenances_by_case,
        followups=followups,
        args=args,
    )
    payload_json = json.dumps(payload, indent=2, sort_keys=True)
    print(payload_json)
    if args.output_json is not None:
        write_payload_json(args.output_json, payload)


if __name__ == "__main__":
    main()
