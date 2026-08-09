"""Score discrepancy-node subset landscapes for selected InterpBench cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from mi.data.exact_circuit_classes import load_staged_circuit_cases
from mi.data.interpbench_circuit_provenance import build_case_ground_truth_provenances
from mi.evaluation.interpbench_discrepancy_analysis import (
    analyze_case_discrepancies,
    build_case_index_summary,
    score_case_discrepancy_subset_landscape,
    suppress_expected_tracr_warnings,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Score every subset of the nodes that differ between the released and "
            "rebuilt InterpBench graphs, under node ablation."
        )
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        required=True,
        help="Case IDs to analyze.",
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


def write_payload_json(output_json: Path, payload: dict[str, object]) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    suppress_expected_tracr_warnings()
    args = build_parser().parse_args()
    selected_case_ids = [str(case_id) for case_id in args.case_ids]
    cases = load_staged_circuit_cases(include_case_ids=selected_case_ids)
    provenances = build_case_ground_truth_provenances(cases)
    analyses = analyze_case_discrepancies(
        cases=cases,
        provenances=provenances,
        case_ids=selected_case_ids,
        score_behavior=False,
    )
    case_by_id = {case.case_id: case for case in cases}
    provenance_by_case = {provenance.case_id: provenance for provenance in provenances}
    landscapes = []
    for index, analysis in enumerate(analyses, start=1):
        print(
            f"[subset-landscape] case {index}/{len(analyses)}: {analysis.case_id}",
            file=sys.stderr,
            flush=True,
        )
        landscapes.append(
            score_case_discrepancy_subset_landscape(
                analysis,
                device=str(args.device),
                max_samples=int(args.max_samples),
                batch_size=int(args.batch_size),
                use_mean_cache=not bool(args.no_mean_cache),
                relative_change=not bool(args.absolute_change),
            )
        )
    payload = {
        "analysis_contract": {
            "graph_surface": "released edges.pkl versus graph rebuilt from current benchmark source",
            "behavior_surface": (
                "benchmark node-ablation surface over attention-result and MLP-output nodes only"
            ),
            "subset_surface": (
                "all subsets of the discrepancy-only benchmark-ablatable nodes "
                "added on top of the shared kept-node set"
            ),
            "score_name": "retained_behavior",
            "use_mean_cache": not bool(args.no_mean_cache),
            "relative_change": not bool(args.absolute_change),
            "device": str(args.device),
            "max_samples": int(args.max_samples),
            "batch_size": int(args.batch_size),
        },
        "selected_case_ids": selected_case_ids,
        "selected_case_index": [
            build_case_index_summary(case_by_id[case_id], provenance=provenance_by_case[case_id])
            for case_id in selected_case_ids
        ],
        "results": [landscape.to_dict() for landscape in landscapes],
    }
    payload_json = json.dumps(payload, indent=2, sort_keys=True)
    print(payload_json)
    if args.output_json is not None:
        write_payload_json(args.output_json, payload)


if __name__ == "__main__":
    main()
