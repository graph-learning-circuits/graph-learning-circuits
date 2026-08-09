"""Analyze released-versus-rebuilt circuit discrepancies for staged InterpBench cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from mi.data.exact_circuit_classes import CircuitCase, load_staged_circuit_cases
from mi.data.interpbench_circuit_provenance import (
    CaseGroundTruthProvenance,
    build_case_ground_truth_provenances,
)
from mi.evaluation.interpbench_discrepancy_analysis import (
    analyze_case_discrepancies,
    build_case_index_summary,
    default_ablation_surface_difference_case_ids,
    default_discrepancy_case_ids,
    suppress_expected_tracr_warnings,
    summarize_case_discrepancy_analyses,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the released staged edges.pkl graphs against graphs rebuilt from "
            "the current benchmark source."
        )
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Explicit case IDs to analyze. Defaults to the original released-vs-rebuilt discrepancy set.",
    )
    parser.add_argument(
        "--include-atb",
        action="store_true",
        help="When auto-selecting cases, include ATB cases as well as original InterpBench cases.",
    )
    parser.add_argument(
        "--only-surface-differences",
        action="store_true",
        help=(
            "When auto-selecting cases, restrict to cases whose released-versus-rebuilt "
            "difference changes which nodes are ablated."
        ),
    )
    parser.add_argument(
        "--skip-behavior",
        action="store_true",
        help="Only build the structural discrepancy analysis without running retained-behavior scoring.",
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
    analyses: list[Any],
    selected_case_ids: list[str],
    args: argparse.Namespace,
    case_by_id: dict[str, CircuitCase],
    provenance_by_case: dict[str, CaseGroundTruthProvenance],
) -> dict[str, object]:
    return {
        "analysis_contract": {
            "graph_surface": "released edges.pkl versus graph rebuilt from current benchmark source",
            "behavior_surface": (
                "benchmark node-ablation surface over attention-result and MLP-output nodes only"
            ),
            "node_intervention_surface": (
                "for each discrepancy-only benchmark-ablatable node, add-to-shared "
                "and remove-from-parent retained-behavior tests on that same node-ablation surface"
            ),
            "score_name": "retained_behavior",
            "use_mean_cache": not bool(args.no_mean_cache),
            "relative_change": not bool(args.absolute_change),
            "device": str(args.device),
            "max_samples": int(args.max_samples),
            "batch_size": int(args.batch_size),
        },
        "selected_case_ids": selected_case_ids,
        "progress": {
            "n_selected_cases": len(selected_case_ids),
            "n_completed_cases": len(analyses),
            "completed_case_ids": [analysis.case_id for analysis in analyses],
        },
        "selected_case_index": [
            build_case_index_summary(case_by_id[case_id], provenance=provenance_by_case[case_id])
            for case_id in selected_case_ids
        ],
        "summary": summarize_case_discrepancy_analyses(analyses),
        "results": [analysis.to_dict() for analysis in analyses],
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
    requested_case_ids = (
        [str(case_id) for case_id in args.case_ids]
        if args.case_ids is not None
        else None
    )
    cases = load_staged_circuit_cases(include_case_ids=requested_case_ids)
    provenances = build_case_ground_truth_provenances(cases)
    selected_case_ids = (
        list(requested_case_ids)
        if requested_case_ids is not None
        else (
            default_ablation_surface_difference_case_ids(
                cases=cases,
                provenances=provenances,
                include_atb=bool(args.include_atb),
            )
            if bool(args.only_surface_differences)
            else default_discrepancy_case_ids(
                cases=cases,
                provenances=provenances,
                include_atb=bool(args.include_atb),
            )
        )
    )
    provenance_by_case = {provenance.case_id: provenance for provenance in provenances}
    case_by_id = {case.case_id: case for case in cases}
    analyses = []
    for index, case_id in enumerate(selected_case_ids, start=1):
        print(
            f"[discrepancy-analysis] case {index}/{len(selected_case_ids)}: {case_id}",
            file=sys.stderr,
            flush=True,
        )
        analyses.extend(
            analyze_case_discrepancies(
                cases=cases,
                provenances=provenances,
                case_ids=[case_id],
                score_behavior=not args.skip_behavior,
                device=str(args.device),
                max_samples=int(args.max_samples),
                batch_size=int(args.batch_size),
                use_mean_cache=not bool(args.no_mean_cache),
                relative_change=not bool(args.absolute_change),
            )
        )
        if args.output_json is not None:
            write_payload_json(
                args.output_json,
                build_payload(
                    analyses=analyses,
                    selected_case_ids=selected_case_ids,
                    args=args,
                    case_by_id=case_by_id,
                    provenance_by_case=provenance_by_case,
                ),
            )
    payload = build_payload(
        analyses=analyses,
        selected_case_ids=selected_case_ids,
        args=args,
        case_by_id=case_by_id,
        provenance_by_case=provenance_by_case,
    )
    payload_json = json.dumps(payload, indent=2, sort_keys=True)
    print(payload_json)
    if args.output_json is not None:
        write_payload_json(args.output_json, payload)


if __name__ == "__main__":
    main()
