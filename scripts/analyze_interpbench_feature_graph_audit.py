"""Audit the cached InterpBench feature bank against its contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mi.data.interpbench_feature_graph_audit import (
    build_interpbench_feature_graph_audit,
    write_interpbench_feature_graph_audit,
)
from mi.data.interpbench_program_analysis import load_structural_split_spec
from mi.utils.paths import get_cache_dir, get_output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the cached InterpBench raw feature bank, including graph extraction, "
            "operator and node feature dimensions, how many operator groups reach each "
            "--top-k rank bound, prompt-pool tensor contracts, and upstream "
            "graph-equivalence checks."
        )
    )
    parser.add_argument(
        "--feature-bank-root",
        type=Path,
        default=get_cache_dir() / "raw_feature_bank_interpbench_non_ioi_support8_query1",
        help="Root of the InterpBench raw feature bank to audit.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for the audit artifacts. "
            "Defaults to <data>/output/interpbench_feature_graph_audit_<timestamp>."
        ),
    )
    parser.add_argument(
        "--case-id",
        dest="case_ids",
        action="append",
        help="Explicit case ID to audit. Repeat to restrict to a subset.",
    )
    parser.add_argument(
        "--top-k",
        dest="top_ks",
        type=int,
        action="append",
        help="Top-k values to summarize dense rank coverage for. Repeat to add values.",
    )
    parser.add_argument(
        "--structural-split-spec",
        type=Path,
        default=None,
        help="Optional structural split spec JSON to use for role annotations.",
    )
    parser.add_argument(
        "--skip-upstream-compare",
        action="store_true",
        help="Skip the expensive per-case patchable_model and Graph.from_model equivalence checks.",
    )
    parser.add_argument(
        "--include-dynamic-prompt-audit",
        action="store_true",
        help=(
            "Also rebuild each cached benchmark-native prompt pool and record exact clean/corrupt "
            "prompt equivalence plus grouped tensor-shape checks."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_spec = (
        load_structural_split_spec(args.structural_split_spec)
        if args.structural_split_spec is not None
        else load_structural_split_spec()
    )
    top_ks = tuple(sorted(set(args.top_ks or [4, 8, 16])))
    payload = build_interpbench_feature_graph_audit(
        feature_bank_root=args.feature_bank_root,
        case_ids=args.case_ids,
        structural_split_spec=split_spec,
        top_ks=top_ks,
        compare_upstream=not args.skip_upstream_compare,
        include_dynamic_prompt_audit=bool(args.include_dynamic_prompt_audit),
    )
    output_dir = write_interpbench_feature_graph_audit(
        payload,
        output_dir=args.output_dir,
    )
    summary = dict(payload["summary"])
    summary["output_dir"] = str(output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
