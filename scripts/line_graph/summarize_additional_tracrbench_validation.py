"""Summarize artifact-only AdditionalTracrBench validation manifests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize an AdditionalTracrBench artifact-only validation manifest "
            "into validated coverage and top failed candidate families."
        )
    )
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def build_summary(payload: dict[str, object], *, top_k: int) -> dict[str, object]:
    results = payload.get("results", {})
    failed_candidate_counter: Counter[str] = Counter()
    failed_case_top_candidates: dict[str, list[dict[str, object]]] = {}
    if isinstance(results, dict):
        for case_id, result in results.items():
            if not isinstance(result, dict):
                continue
            top_candidates = result.get("top_candidates")
            if not isinstance(top_candidates, list):
                continue
            filtered_top_candidates = [
                candidate for candidate in top_candidates if isinstance(candidate, dict)
            ]
            if not filtered_top_candidates:
                continue
            failed_case_top_candidates[str(case_id)] = filtered_top_candidates
            first_task_name = filtered_top_candidates[0].get("task_name")
            if isinstance(first_task_name, str) and first_task_name:
                failed_candidate_counter[first_task_name] += 1

    return {
        "n_expected": int(payload.get("n_expected", 0) or 0),
        "n_validated": int(payload.get("n_validated", 0) or 0),
        "n_failed": int(payload.get("n_failed", 0) or 0),
        "validated_case_ids": list(payload.get("validated_case_ids", []) or []),
        "failed_case_ids": list(payload.get("failed_case_ids", []) or []),
        "top_failed_candidates": [
            {"task_name": task_name, "count": int(count)}
            for task_name, count in failed_candidate_counter.most_common(max(0, int(top_k)))
        ],
        "failed_case_top_candidates": failed_case_top_candidates,
    }


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input_path.read_text())
    summary = build_summary(payload, top_k=args.top_k)
    if args.output_path is not None:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        args.output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
