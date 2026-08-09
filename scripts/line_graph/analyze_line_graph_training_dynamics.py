"""Analyze training dynamics for line-graph runs and HPO sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mi.importance.training.dynamics_analysis import (
    load_json,
    render_hpo_dynamics_markdown,
    summarize_hpo_dynamics,
    summarize_training_runs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-path", action="append", default=[])
    parser.add_argument("--hpo-summary", type=str, default="")
    parser.add_argument("--selection-metric", type=str, default="auroc")
    parser.add_argument("--tail-points", type=int, default=3)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--min-dominance-groups", type=int, default=2)
    parser.add_argument("--output-json", type=str, default="")
    parser.add_argument("--output-md", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.metrics_path) == bool(args.hpo_summary):
        raise SystemExit("Pass either --metrics-path or --hpo-summary, but not both.")
    if args.hpo_summary:
        summary = summarize_hpo_dynamics(
            load_json(args.hpo_summary),
            top_n=args.top_n,
            tail_points=args.tail_points,
            min_dominance_groups=args.min_dominance_groups,
        )
        markdown = render_hpo_dynamics_markdown(summary)
    else:
        summary = summarize_training_runs(
            args.metrics_path,
            selection_metric=args.selection_metric,
            tail_points=args.tail_points,
        )
        markdown = ""
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.output_md:
        if not markdown:
            raise SystemExit("--output-md is only supported with --hpo-summary.")
        Path(args.output_md).write_text(markdown)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
