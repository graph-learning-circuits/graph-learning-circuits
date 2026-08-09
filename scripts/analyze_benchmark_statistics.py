"""Analyze cached benchmark, model, raw-circuit, and ground-truth statistics."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from mi.data.benchmark_statistics import (
    BenchmarkCaseStatistics,
    benchmark_statistics_from_feature_bank,
    benchmark_statistics_payload,
    default_quick_mib_statistics_task_ids,
    load_graph_statistics_sidecar,
    render_benchmark_statistics_markdown,
)
from mi.data.feature_bank import FeatureBankLayout, load_feature_bank_manifest
from mi.data.mib import list_mib_task_ids
from scripts.line_graph.interpbench_case_selection import (
    resolve_maintained_interpbench_eval_contract,
)
from scripts.line_graph.line_graph_eval_utils import canonical_mib_task_ids
from mi.file_io import atomic_write_json


@dataclass(frozen=True)
class InterpBenchStatisticsSelection:
    """Resolved InterpBench statistics inventory and artifact metadata."""

    case_ids: list[str]
    target_set: str
    metadata: dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write deterministic statistics for cached InterpBench and MIB "
            "feature-bank cases."
        )
    )
    parser.add_argument("--feature-bank-root", type=str, required=True)
    parser.add_argument(
        "--benchmark",
        choices=["interpbench", "mib", "all"],
        default="all",
    )
    parser.add_argument(
        "--interpbench-eval-contract",
        type=str,
        default="paper_16",
        help="Named InterpBench eval contract for default case selection.",
    )
    parser.add_argument("--interpbench-case-ids", type=str, default="")
    parser.add_argument(
        "--require-curated-atb",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--mib-target-set",
        choices=["quick", "full"],
        default="quick",
        help="Default MIB target inventory when --mib-task-ids is omitted.",
    )
    parser.add_argument("--mib-task-ids", type=str, default="")
    parser.add_argument(
        "--require-graph-statistics-sidecars",
        action="store_true",
        help=(
            "Fail before writing outputs if any selected case is missing a "
            "validated graph_statistics sidecar."
        ),
    )
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--markdown-output", type=str, default="")
    return parser.parse_args()


def resolve_interpbench_statistics_case_ids(
    layout: FeatureBankLayout,
    *,
    raw_case_ids: str,
    eval_contract: str,
    require_curated_atb: bool,
) -> InterpBenchStatisticsSelection:
    """Resolve InterpBench paper-contract case IDs for statistics."""
    resolution = resolve_maintained_interpbench_eval_contract(
        layout,
        raw_case_ids=raw_case_ids,
        eval_contract=eval_contract,
        require_curated_atb=require_curated_atb,
    )
    return InterpBenchStatisticsSelection(
        case_ids=list(resolution.case_ids),
        target_set=str(resolution.name),
        metadata=resolution.metadata_fields(split_name="test"),
    )


def resolve_mib_statistics_task_ids(
    *,
    raw_task_ids: str,
    target_set: str,
) -> tuple[list[str], str]:
    """Resolve MIB statistics targets while preserving explicit broad support."""
    supported_task_ids = list_mib_task_ids()
    if raw_task_ids.strip():
        return (
            canonical_mib_task_ids(
                raw_task_ids=raw_task_ids,
                benchmark_task_ids=supported_task_ids,
                surface="Benchmark statistics explicit MIB task selection",
            ),
            "explicit_mib",
        )
    if target_set == "full":
        return (
            canonical_mib_task_ids(
                benchmark_task_ids=supported_task_ids,
                surface="Benchmark statistics full MIB target set",
            ),
            "mib_full",
        )
    return default_quick_mib_statistics_task_ids(), "mib_quick"


def collect_statistics(
    *,
    layout: FeatureBankLayout,
    benchmark: str,
    interpbench_case_ids: Sequence[str],
    interpbench_target_set: str,
    mib_task_ids: Sequence[str],
    mib_target_set: str,
    progress_callback: Callable[[str], None] | None = None,
    require_graph_statistics_sidecars: bool = False,
) -> list[BenchmarkCaseStatistics]:
    """Collect selected benchmark statistics in stable output order."""
    rows: list[BenchmarkCaseStatistics] = []
    if benchmark in {"interpbench", "all"}:
        rows.extend(
            benchmark_statistics_from_feature_bank(
                layout,
                benchmark="interpbench",
                case_ids=interpbench_case_ids,
                target_set=interpbench_target_set,
                progress_callback=progress_callback,
                require_graph_statistics_sidecars=require_graph_statistics_sidecars,
            )
        )
    if benchmark in {"mib", "all"}:
        rows.extend(
            benchmark_statistics_from_feature_bank(
                layout,
                benchmark="mib",
                case_ids=mib_task_ids,
                target_set=mib_target_set,
                progress_callback=progress_callback,
                require_graph_statistics_sidecars=require_graph_statistics_sidecars,
            )
        )
    return rows


def selected_statistics_cases(
    *,
    benchmark: str,
    interpbench_case_ids: Sequence[str],
    mib_task_ids: Sequence[str],
) -> list[tuple[str, str]]:
    """Return selected benchmark/case pairs in analysis order."""
    selected: list[tuple[str, str]] = []
    if benchmark in {"interpbench", "all"}:
        selected.extend(
            ("interpbench", str(case_id)) for case_id in interpbench_case_ids
        )
    if benchmark in {"mib", "all"}:
        selected.extend(("mib", str(case_id)) for case_id in mib_task_ids)
    return selected


def require_selected_graph_statistics_sidecars(
    layout: FeatureBankLayout,
    selected_cases: Sequence[tuple[str, str]],
) -> None:
    """Fail if a selected case would need the legacy graph.pt statistics path."""
    missing: list[str] = []
    for benchmark, case_id in selected_cases:
        manifest = load_feature_bank_manifest(layout, benchmark, case_id)
        sidecar = load_graph_statistics_sidecar(layout, manifest)
        if sidecar is None:
            missing.append(f"{benchmark}/{case_id}")
    if missing:
        formatted = ", ".join(missing)
        raise ValueError(
            "Missing graph_statistics sidecars for selected cases: "
            f"{formatted}. Re-run without --require-graph-statistics-sidecars to "
            "permit the legacy graph.pt fallback."
        )


def graph_statistics_source_metadata(
    rows: Sequence[BenchmarkCaseStatistics],
) -> dict[str, object]:
    """Return source-provenance metadata for graph-statistics extraction."""
    counts: Counter[str] = Counter()
    source_rows: list[dict[str, str]] = []
    for row in rows:
        source = ""
        if row.feature_bank is not None:
            source = row.feature_bank.graph_statistics_source
        if source:
            counts.update([source])
        source_rows.append(
            {
                "benchmark": row.benchmark,
                "case_id": row.case_id,
                "graph_statistics_source": source,
            }
        )
    return {
        "graph_statistics_source_counts": dict(sorted(counts.items())),
        "graph_statistics_source_rows": source_rows,
    }


def render_markdown(rows: Sequence[BenchmarkCaseStatistics]) -> str:
    """Render a compact Markdown table for paper-table inspection."""
    return render_benchmark_statistics_markdown(rows)


def _progress(message: str) -> None:
    print(f"[benchmark-statistics] {message}", file=sys.stderr, flush=True)


def main() -> None:
    args = parse_args()
    layout = FeatureBankLayout(Path(args.feature_bank_root))
    require_graph_statistics_sidecars = bool(
        getattr(args, "require_graph_statistics_sidecars", False)
    )
    interpbench_case_ids: list[str] = []
    interpbench_target_set = ""
    interpbench_metadata: dict[str, object] = {}
    if args.benchmark in {"interpbench", "all"}:
        interpbench_selection = resolve_interpbench_statistics_case_ids(
            layout,
            raw_case_ids=args.interpbench_case_ids,
            eval_contract=args.interpbench_eval_contract,
            require_curated_atb=bool(args.require_curated_atb),
        )
        interpbench_case_ids = interpbench_selection.case_ids
        interpbench_target_set = interpbench_selection.target_set
        interpbench_metadata = interpbench_selection.metadata
    mib_task_ids: list[str] = []
    mib_target_set = ""
    if args.benchmark in {"mib", "all"}:
        mib_task_ids, mib_target_set = resolve_mib_statistics_task_ids(
            raw_task_ids=args.mib_task_ids,
            target_set=args.mib_target_set,
        )
    selected_cases = selected_statistics_cases(
        benchmark=args.benchmark,
        interpbench_case_ids=interpbench_case_ids,
        mib_task_ids=mib_task_ids,
    )
    if require_graph_statistics_sidecars:
        try:
            require_selected_graph_statistics_sidecars(layout, selected_cases)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    rows = collect_statistics(
        layout=layout,
        benchmark=args.benchmark,
        interpbench_case_ids=interpbench_case_ids,
        interpbench_target_set=interpbench_target_set,
        mib_task_ids=mib_task_ids,
        mib_target_set=mib_target_set,
        progress_callback=_progress,
        require_graph_statistics_sidecars=require_graph_statistics_sidecars,
    )
    source = {
        "feature_bank_root_name": layout.root.name,
        "benchmark": args.benchmark,
        "interpbench_eval_contract": interpbench_target_set,
        "interpbench_case_ids": interpbench_case_ids,
        "interpbench_eval_contract_metadata": interpbench_metadata,
        "mib_target_set": mib_target_set,
        "mib_task_ids": mib_task_ids,
        "require_graph_statistics_sidecars": require_graph_statistics_sidecars,
    }
    source.update(graph_statistics_source_metadata(rows))
    payload = benchmark_statistics_payload(
        rows,
        source=source,
    )
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        atomic_write_json(Path(args.output), payload)
    else:
        print(rendered, end="")
    if args.markdown_output:
        markdown_path = Path(args.markdown_output)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
