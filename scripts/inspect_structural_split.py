"""Read the structural InterpBench data split and print what it holds out.

Audits the frozen split spec against the staged case bank and reports the held-out test cases, any program overlap back into the train and validation pool, and the staged ATB cases excluded for resolving to a held-out skeleton.
It reads the staged data; nothing is trained or evaluated.
"""

from __future__ import annotations

import argparse
import textwrap
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from mi.data.exact_circuit_classes import (
    CircuitCase,
    ExactCircuitClass,
    build_exact_circuit_classes,
    case_sort_key,
    load_staged_circuit_cases,
)
from mi.data.interpbench_program_analysis import (
    ProgramCaseAnalysis,
    StructuralProgramSplitManifest,
    build_case_program_analyses,
    build_structural_program_split_manifest,
    default_structural_split_spec_path,
    find_same_skeleton_case_ids,
    find_same_template_case_ids,
    find_shared_subroutine_case_ids,
    load_structural_split_spec,
)
from mi.utils.paths import get_data_dir


def _support_shift_case_ids(
    analyses: Sequence[ProgramCaseAnalysis],
) -> dict[str, tuple[str, ...]]:
    by_template: dict[str, list[ProgramCaseAnalysis]] = defaultdict(list)
    for analysis in analyses:
        by_template[analysis.template_hash].append(analysis)
    related: dict[str, tuple[str, ...]] = {}
    for analysis in analyses:
        related[analysis.case_id] = tuple(
            sorted(
                [
                    other.case_id
                    for other in by_template[analysis.template_hash]
                    if other.case_id != analysis.case_id
                    and bool(other.support_hash)
                    and bool(analysis.support_hash)
                    and other.support_hash != analysis.support_hash
                ],
                key=case_sort_key,
            )
        )
    return related


def _exact_class_representatives(
    exact_classes: Sequence[ExactCircuitClass],
) -> tuple[dict[str, str], dict[str, int]]:
    case_to_rep: dict[str, str] = {}
    rep_to_size: dict[str, int] = {}
    for exact_class in exact_classes:
        rep_to_size[exact_class.representative_case_id] = int(exact_class.n_members)
        for member in exact_class.members:
            case_to_rep[member.case_id] = exact_class.representative_case_id
    return case_to_rep, rep_to_size


def build_structural_split_audit(
    *,
    cases: Sequence[CircuitCase],
    analyses: Sequence[ProgramCaseAnalysis],
    exact_classes: Sequence[ExactCircuitClass],
    split_manifest: StructuralProgramSplitManifest,
    split_spec: Mapping[str, object],
) -> dict[str, Any]:
    """Build a serializable audit summary for the split."""
    cases_by_id = {case.case_id: case for case in cases}
    analyses_by_id = {analysis.case_id: analysis for analysis in analyses}
    trainval_pool = set(split_manifest.trainval_case_ids)
    test_pool = set(split_manifest.test_case_ids)
    same_template = find_same_template_case_ids(analyses)
    same_skeleton = find_same_skeleton_case_ids(analyses)
    shared_subroutine = find_shared_subroutine_case_ids(analyses)
    support_shift = _support_shift_case_ids(analyses)
    case_to_exact_rep, exact_rep_sizes = _exact_class_representatives(exact_classes)

    def sorted_subset(case_ids: Sequence[str], allowed: set[str]) -> list[str]:
        return sorted(
            [case_id for case_id in case_ids if case_id in allowed],
            key=case_sort_key,
        )

    test_case_entries: list[dict[str, Any]] = []
    for case_id in split_manifest.test_case_ids:
        analysis = analyses_by_id[case_id]
        case = cases_by_id[case_id]
        exact_rep = case_to_exact_rep[case_id]
        train_exact_class_case_ids = sorted(
            [
                other_case_id
                for other_case_id in split_manifest.trainval_case_ids
                if case_to_exact_rep[other_case_id] == exact_rep
            ],
            key=case_sort_key,
        )
        train_leakage_group_case_ids = sorted(
            [
                other_case_id
                for other_case_id in split_manifest.trainval_case_ids
                if split_manifest.case_to_leakage_group[other_case_id]
                == split_manifest.case_to_leakage_group[case_id]
            ],
            key=case_sort_key,
        )
        test_case_entries.append(
            {
                "case_id": case_id,
                "program_name": case.program_name,
                "source_label": case.label,
                "root_operator": analysis.root_operator,
                "main_function_name": analysis.main_function_name,
                "template_hash": analysis.template_hash,
                "skeleton_hash": analysis.skeleton_hash,
                "primitive_tags": list(analysis.primitive_tags),
                "primitive_seen_in_train": bool(
                    split_manifest.case_to_primitive_seen[case_id]
                ),
                "primitive_seen_in_trainval_pool": bool(
                    split_manifest.case_to_primitive_seen[case_id]
                ),
                "exact_class_representative": exact_rep,
                "exact_class_size": int(exact_rep_sizes[exact_rep]),
                "train_exact_class_case_ids": train_exact_class_case_ids,
                "train_leakage_group_case_ids": train_leakage_group_case_ids,
                "train_same_template_case_ids": sorted_subset(
                    same_template.get(case_id, ()),
                    trainval_pool,
                ),
                "train_same_skeleton_case_ids": sorted_subset(
                    same_skeleton.get(case_id, ()),
                    trainval_pool,
                ),
                "train_shared_subroutine_case_ids": sorted_subset(
                    shared_subroutine.get(case_id, ()),
                    trainval_pool,
                ),
                "train_support_shift_case_ids": sorted_subset(
                    support_shift.get(case_id, ()),
                    trainval_pool,
                ),
                "test_same_template_case_ids": sorted_subset(
                    same_template.get(case_id, ()),
                    test_pool,
                ),
                "test_same_skeleton_case_ids": sorted_subset(
                    same_skeleton.get(case_id, ()),
                    test_pool,
                ),
                "source_path": analysis.source_path,
            }
        )

    excluded_atb_case_ids = sorted(
        [
            case_id
            for case_id in getattr(split_manifest, "excluded_case_ids", ())
            if analyses_by_id[case_id].source == "new"
        ],
        key=case_sort_key,
    )

    summary = {
        "split_spec_name": str(split_spec.get("name", "")),
        "split_spec_version": int(split_spec.get("version", 0) or 0),
        "held_out_family_names": list(
            split_manifest.diagnostics.get("held_out_family_names", [])
        ),
        "held_out_selector_case_ids": list(
            split_manifest.diagnostics.get("held_out_selector_case_ids", [])
        ),
        "held_out_skeleton_ids": list(split_manifest.held_out_skeleton_ids),
        "n_total_cases": len(cases),
        "n_trainval_cases": len(split_manifest.trainval_case_ids),
        "n_test_cases": len(split_manifest.test_case_ids),
        "n_excluded_cases": len(getattr(split_manifest, "excluded_case_ids", ())),
        "n_excluded_atb_cases": len(excluded_atb_case_ids),
        "n_test_cases_with_unseen_primitives": int(
            sum(
                1
                for case_entry in test_case_entries
                if not case_entry["primitive_seen_in_trainval_pool"]
            )
        ),
        "n_test_cases_with_train_exact_class_overlap": int(
            sum(1 for case_entry in test_case_entries if case_entry["train_exact_class_case_ids"])
        ),
        "n_test_cases_with_train_leakage_group_overlap": int(
            sum(1 for case_entry in test_case_entries if case_entry["train_leakage_group_case_ids"])
        ),
        "n_test_cases_with_train_template_overlap": int(
            sum(1 for case_entry in test_case_entries if case_entry["train_same_template_case_ids"])
        ),
        "n_test_cases_with_train_skeleton_overlap": int(
            sum(1 for case_entry in test_case_entries if case_entry["train_same_skeleton_case_ids"])
        ),
        "n_test_cases_with_train_shared_subroutine_overlap": int(
            sum(
                1
                for case_entry in test_case_entries
                if case_entry["train_shared_subroutine_case_ids"]
            )
        ),
        "n_test_cases_with_train_support_shift_overlap": int(
            sum(1 for case_entry in test_case_entries if case_entry["train_support_shift_case_ids"])
        ),
    }
    return {
        "summary": summary,
        "excluded_atb_case_ids": excluded_atb_case_ids,
        "test_cases": test_case_entries,
    }


def _format_case_line(case_entry: Mapping[str, Any]) -> str:
    overlap_parts = [
        f"template={len(case_entry['train_same_template_case_ids'])}",
        f"skeleton={len(case_entry['train_same_skeleton_case_ids'])}",
        f"exact={len(case_entry['train_exact_class_case_ids'])}",
        f"leakage={len(case_entry['train_leakage_group_case_ids'])}",
        f"shared_subroutine={len(case_entry['train_shared_subroutine_case_ids'])}",
        f"support_shift={len(case_entry['train_support_shift_case_ids'])}",
    ]
    primitive_seen = "seen" if case_entry["primitive_seen_in_trainval_pool"] else "unseen"
    return (
        f"{case_entry['case_id']} {case_entry['program_name']} "
        f"[{case_entry['root_operator'] or case_entry['main_function_name']}] "
        f"primitive:{primitive_seen} "
        f"overlaps({', '.join(overlap_parts)})"
    )


def format_structural_split_audit(audit: Mapping[str, Any]) -> str:
    """Render the audit summary as human-readable plain text."""
    summary = audit["summary"]
    lines = [
        f"split_spec={summary['split_spec_name']} v{summary['split_spec_version']}",
        "held_out_families=" + ", ".join(summary["held_out_family_names"]),
        "held_out_selector_case_ids=" + ", ".join(summary["held_out_selector_case_ids"]),
        (
            "counts="
            f"total:{summary['n_total_cases']} "
            f"trainval:{summary['n_trainval_cases']} "
            f"test:{summary['n_test_cases']} "
            f"excluded:{summary['n_excluded_cases']} "
            f"excluded_atb:{summary['n_excluded_atb_cases']}"
        ),
        (
            "test_overlap_counts="
            f"exact:{summary['n_test_cases_with_train_exact_class_overlap']} "
            f"leakage:{summary['n_test_cases_with_train_leakage_group_overlap']} "
            f"template:{summary['n_test_cases_with_train_template_overlap']} "
            f"skeleton:{summary['n_test_cases_with_train_skeleton_overlap']} "
            f"shared_subroutine:{summary['n_test_cases_with_train_shared_subroutine_overlap']} "
            f"support_shift:{summary['n_test_cases_with_train_support_shift_overlap']}"
        ),
        "test_cases:",
    ]
    lines.extend(
        "  - " + _format_case_line(case_entry)
        for case_entry in audit["test_cases"]
    )
    lines.append(
        "excluded_atb_case_ids=" + ", ".join(audit["excluded_atb_case_ids"])
        if audit["excluded_atb_case_ids"]
        else "excluded_atb_case_ids="
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=get_data_dir(),
        help="Shared data root containing staged InterpBench and ATB cases.",
    )
    parser.add_argument(
        "--split-spec",
        type=Path,
        default=default_structural_split_spec_path(),
        help="Path to the structural split JSON spec.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the audit payload as JSON instead of plain text.",
    )
    return parser.parse_args()


def main() -> None:
    """Build and print the structural split audit."""
    args = parse_args()
    cases = load_staged_circuit_cases(
        data_root=args.data_root,
        recover_exact_nodes=True,
    )
    analyses = build_case_program_analyses(cases)
    exact_classes = build_exact_circuit_classes(cases)
    split_spec = load_structural_split_spec(args.split_spec)
    split_manifest = build_structural_program_split_manifest(
        analyses,
        exact_classes=exact_classes,
        split_spec=split_spec,
    )
    audit = build_structural_split_audit(
        cases=cases,
        analyses=analyses,
        exact_classes=exact_classes,
        split_manifest=split_manifest,
        split_spec=split_spec,
    )
    if args.json:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return
    print(format_structural_split_audit(audit))


if __name__ == "__main__":
    main()
