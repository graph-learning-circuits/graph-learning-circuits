"""Inspect the split record of the evaluation split, or build it from the split specification.

Building the record evaluates 8,192 sampled inputs per case and should run as a cluster job.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mi.data.interpbench_program_analysis import (
    StructuralProgramSplitManifest,
    build_staged_structural_program_split_manifest,
    load_structural_program_split_record,
    load_structural_split_spec,
    validate_structural_program_split_record,
)
from mi.file_io import atomic_write_json
from mi.utils.paths import RESULT_ROOT_ENV_VAR, get_result_dir
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    check_structural_split_name,
    select_structural_split,
    structural_split_paths,
)

SPLIT_RECORD_FILENAME = "interpbench_structural_split_record.json"


def default_record_output_path() -> Path:
    """Return the record path in the result directory when MI_RESULT_ROOT is set.

    Otherwise, return the record path of the evaluation split under ``config/splits``.
    """
    if os.environ.get(RESULT_ROOT_ENV_VAR, "").strip():
        return get_result_dir() / SPLIT_RECORD_FILENAME
    return structural_split_paths()[1]


def write_split_record(
    split_manifest: StructuralProgramSplitManifest,
    destination: Path,
) -> StructuralProgramSplitManifest:
    """Validate and write a split record, then read it back and validate it again."""
    payload = split_manifest.to_dict()
    validate_structural_program_split_record(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        destination,
        payload,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    return validate_structural_program_split_record(
        json.loads(destination.read_text(encoding="utf-8"))
    )


def build_structural_split_audit(
    split_manifest: StructuralProgramSplitManifest,
    *,
    split_spec: Mapping[str, object],
) -> dict[str, Any]:
    """Return a summary of the split record with link counts for each relation between cases."""
    relation_counts = Counter(
        edge["relation"] for edge in split_manifest.hard_link_edges
    )
    behavior = split_manifest.behavior_distance
    return {
        "split_identity_sha256": split_manifest.split_identity_sha256,
        "split_spec_name": str(split_spec.get("name", "")),
        "split_spec_version": int(split_spec.get("version", 0)),
        "held_out_case_ids": list(split_manifest.test_case_ids),
        "held_out_skeleton_ids": list(split_manifest.held_out_skeleton_ids),
        "trainval_case_ids": list(split_manifest.trainval_case_ids),
        "excluded_case_ids": list(split_manifest.excluded_case_ids),
        "dropped_case_ids": list(split_manifest.dropped_case_ids),
        "dropped_case_reason": split_manifest.dropped_case_reason,
        "hard_link_relation_counts": dict(sorted(relation_counts.items())),
        "behavior_distance": {
            "version": behavior["version"],
            "seed": behavior["seed"],
            "sample_size": behavior["sample_size"],
            "stability_prefix_size": behavior["stability_prefix_size"],
            "family_wise_alpha": behavior["family_wise_alpha"],
            "empirical_pair_count": behavior["empirical_pair_count"],
        },
        "folds": [
            {
                "fold_index": fold.fold_index,
                "val_case_ids": list(fold.val_case_ids),
                "val_group_ids": list(fold.val_group_ids),
            }
            for fold in split_manifest.folds
        ],
    }


def format_structural_split_audit(audit: Mapping[str, Any]) -> str:
    """Format a split summary as plain text with one field per line."""
    lines = [
        f"split_identity_sha256={audit['split_identity_sha256']}",
        f"split_spec={audit['split_spec_name']} v{audit['split_spec_version']}",
        "held_out_case_ids=" + ", ".join(audit["held_out_case_ids"]),
        "excluded_case_ids=" + ", ".join(audit["excluded_case_ids"]),
        "dropped_case_ids=" + ", ".join(audit["dropped_case_ids"]),
        f"dropped_case_reason={audit['dropped_case_reason']}",
        "counts="
        f"trainval:{len(audit['trainval_case_ids'])} "
        f"test:{len(audit['held_out_case_ids'])} "
        f"excluded:{len(audit['excluded_case_ids'])} "
        f"dropped:{len(audit['dropped_case_ids'])}",
        "hard_links="
        + ", ".join(
            f"{relation}:{count}"
            for relation, count in audit["hard_link_relation_counts"].items()
        ),
    ]
    for fold in audit["folds"]:
        lines.append(
            f"fold_{fold['fold_index']}_val_case_ids=" + ", ".join(fold["val_case_ids"])
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        default=DEFAULT_STRUCTURAL_SPLIT_NAME,
        type=check_structural_split_name,
        help="Name of the evaluation split (default split_b).",
    )
    parser.add_argument(
        "--build-record",
        action="store_true",
        help=(
            "Build and write the split record instead of reading the existing "
            "one. Building evaluates 8,192 sampled inputs per case."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output path for --build-record (default "
            f"MI_RESULT_ROOT/{SPLIT_RECORD_FILENAME} if MI_RESULT_ROOT is set, "
            "otherwise the record path of the split under config/splits)."
        ),
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    select_structural_split(args.split)
    split_spec = load_structural_split_spec()
    if args.build_record:
        destination = (
            default_record_output_path()
            if args.output is None
            else Path(args.output).expanduser().resolve()
        )
        split_manifest = write_split_record(
            build_staged_structural_program_split_manifest(),
            destination,
        )
        print(f"Wrote {destination}")
    else:
        split_manifest = load_structural_program_split_record()
    audit = build_structural_split_audit(split_manifest, split_spec=split_spec)
    if args.json:
        print(json.dumps(audit, indent=2, sort_keys=True))
    else:
        print(format_structural_split_audit(audit))


if __name__ == "__main__":
    main()
