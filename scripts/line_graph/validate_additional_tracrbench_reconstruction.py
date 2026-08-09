"""Rebuild AdditionalTracrBench cases from their staged artifacts and check them against the published models.

Writes a manifest of what reconstructed successfully.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

from mi.data.interpbench import (
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    load_interpbench_task,
)
from mi.data.feature_bank import (
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
)
from mi.data.interpbench_case_adapter import (
    validate_artifact_only_additional_tracrbench_case,
)
from mi.utils.paths import get_additional_tracrbench_validation_manifest_path


def _default_output_path_for_resolution_mode(resolution_mode: str) -> Path:
    maintained_manifest_path = get_additional_tracrbench_validation_manifest_path()
    if resolution_mode == "strict":
        return maintained_manifest_path
    if resolution_mode == "canonical":
        suffix = maintained_manifest_path.suffix
        canonical_name = (
            f"{maintained_manifest_path.stem}_canonical{suffix}"
            if suffix
            else f"{maintained_manifest_path.name}_canonical"
        )
        return maintained_manifest_path.with_name(canonical_name)
    raise ValueError(f"Unsupported ATB validation resolution mode {resolution_mode!r}.")


def _resolve_output_path(args: argparse.Namespace) -> Path:
    maintained_manifest_path = get_additional_tracrbench_validation_manifest_path()
    output_path = (
        Path(args.output_path)
        if args.output_path is not None
        else _default_output_path_for_resolution_mode(args.resolution_mode)
    )
    if (
        args.resolution_mode == "canonical"
        and output_path.expanduser().resolve(strict=False)
        == maintained_manifest_path.expanduser().resolve(strict=False)
    ):
        raise SystemExit(
            "Canonical ATB validation must not write to the maintained strict manifest "
            f"{maintained_manifest_path}."
        )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument("--case-id", dest="case_ids", action="append")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--resolution-mode",
        choices=("strict", "canonical"),
        default="strict",
        help=(
            "How a case resolves to a task: 'strict' disambiguates by behaviour, "
            "'canonical' follows the curated mapping."
        ),
    )
    parser.add_argument("--train-support-size", type=int, default=INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE)
    parser.add_argument("--train-query-size", type=int, default=INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE)
    parser.add_argument("--val-support-size", type=int, default=INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE)
    parser.add_argument("--val-query-size", type=int, default=INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help=(
            "Manifest output path. "
            "Defaults to the strict manifest, or a sibling *_canonical.json in canonical mode."
        ),
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Return success even when some curated cases fail validation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = _resolve_output_path(args)
    case_ids = list(args.case_ids or ADDITIONAL_TRACRBENCH_CASE_IDS)
    results: dict[str, dict[str, object]] = {}
    validated_case_ids: list[str] = []
    failed_case_ids: list[str] = []

    for case_id in case_ids:
        try:
            task = load_interpbench_task(case_id, device=args.device)
            result = validate_artifact_only_additional_tracrbench_case(
                case_id,
                task=task,
                train_support_size=args.train_support_size,
                train_query_size=args.train_query_size,
                val_support_size=args.val_support_size,
                val_query_size=args.val_query_size,
                resolution_mode=args.resolution_mode,
            )
        except Exception as exc:
            failed_case_ids.append(case_id)
            error_payload = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            top_candidates = getattr(exc, "top_candidates", None)
            if isinstance(top_candidates, list) and top_candidates:
                error_payload["top_candidates"] = top_candidates
            results[case_id] = error_payload
            continue

        validated_case_ids.append(case_id)
        result_payload = asdict(result) if is_dataclass(result) else dict(vars(result))
        results[case_id] = {
            "status": "validated",
            **result_payload,
        }

    payload = {
        "case_ids": case_ids,
        "validated_case_ids": validated_case_ids,
        "failed_case_ids": failed_case_ids,
        "n_expected": len(case_ids),
        "n_validated": len(validated_case_ids),
        "n_failed": len(failed_case_ids),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if failed_case_ids and not args.allow_partial:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
