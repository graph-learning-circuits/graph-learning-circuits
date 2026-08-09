"""Merge benchmark-statistics JSON shards into one payload."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from mi.data.benchmark_statistics import (
    BENCHMARK_STATISTICS_SCHEMA_VERSION,
    BenchmarkCaseStatistics,
    benchmark_case_statistics_from_dict,
    benchmark_statistics_payload,
    render_benchmark_statistics_markdown,
)
from mi.file_io import sha256_file
from mi.file_io import atomic_write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge one or more benchmark-statistics JSON artifacts into a single "
            f"schema-version {BENCHMARK_STATISTICS_SCHEMA_VERSION} payload."
        )
    )
    parser.add_argument(
        "input_jsons",
        nargs="+",
        type=Path,
        help=(
            "Benchmark-statistics JSON artifacts produced by "
            "analyze_benchmark_statistics.py."
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument(
        "--source-key",
        type=str,
        default="",
        help="Optional extra source metadata key for the merged artifact.",
    )
    parser.add_argument(
        "--source-value",
        type=str,
        default="",
        help="Optional extra source metadata value for the merged artifact.",
    )
    parser.add_argument(
        "--target-set",
        type=str,
        default="",
        help=(
            "Override the per-case target_set, for shards that together cover "
            "one target set."
        ),
    )
    return parser.parse_args()


def merge_benchmark_statistics_rows(
    input_paths: Sequence[Path],
    *,
    target_set: str = "",
) -> list[BenchmarkCaseStatistics]:
    """Load, validate, de-duplicate, and order benchmark-statistics rows."""
    paths = [Path(path) for path in input_paths]
    canonical_target_set = target_set.strip()
    if not paths:
        raise ValueError("At least one benchmark-statistics JSON artifact is required.")

    rows_by_key: dict[tuple[str, str], BenchmarkCaseStatistics] = {}
    first_path_by_key: dict[tuple[str, str], Path] = {}
    source_benchmarks: set[str] = set()
    source_target_sets: set[str] = set()
    for path in paths:
        for row in _load_rows(path):
            source_benchmarks.add(row.benchmark)
            source_target_sets.add(row.target_set)
            if canonical_target_set:
                row = replace(row, target_set=canonical_target_set)
            key = (row.benchmark, row.case_id)
            if key in rows_by_key:
                first_path = first_path_by_key[key]
                raise ValueError(
                    "Duplicate benchmark statistics case "
                    f"{row.benchmark}/{row.case_id!r} in {path}; "
                    f"first seen in {first_path}."
                )
            rows_by_key[key] = row
            first_path_by_key[key] = path

    if canonical_target_set:
        if len(source_benchmarks) != 1:
            raise ValueError(
                "--target-set can only override shards from one benchmark; "
                f"found {sorted(source_benchmarks)}."
            )
        if len(source_target_sets) != 1:
            raise ValueError(
                "--target-set can only override shards with one original "
                f"target_set; found {sorted(source_target_sets)}."
            )

    return sorted(rows_by_key.values(), key=_row_sort_key)


def build_source_metadata(
    input_paths: Sequence[Path],
    *,
    source_key: str = "",
    source_value: str = "",
    target_set_override: str = "",
) -> dict[str, object]:
    """Return path-safe merge metadata for the canonical payload source field."""
    paths = [Path(path) for path in input_paths]
    key = source_key.strip()
    value = source_value.strip()
    if bool(key) != bool(value):
        raise ValueError("--source-key and --source-value must be provided together.")
    source: dict[str, object] = {
        "merge_script": "scripts/merge_benchmark_statistics.py",
        "input_artifact_count": len(paths),
        "input_artifacts": [
            {
                "input_index": index,
                "filename": path.name,
                "sha256": sha256_file(path),
            }
            for index, path in enumerate(paths)
        ],
    }
    shared_feature_bank_root_name = _shared_input_source_value(
        paths,
        "feature_bank_root_name",
    )
    if shared_feature_bank_root_name:
        source["feature_bank_root_name"] = shared_feature_bank_root_name
    interpbench_metadata = _merged_interpbench_source_metadata(paths)
    if interpbench_metadata:
        source.update(interpbench_metadata)
    override = target_set_override.strip()
    if override:
        source["target_set_override"] = override
    if key:
        if key in source:
            if key == "feature_bank_root_name" and str(source[key]) == value:
                return source
            raise ValueError(f"Source metadata key {key!r} is reserved.")
        source[key] = value
    return source


def merge_benchmark_statistics_payload(
    input_paths: Sequence[Path],
    *,
    source_key: str = "",
    source_value: str = "",
    target_set: str = "",
) -> dict[str, object]:
    """Return the canonical merged benchmark-statistics payload."""
    paths = [Path(path) for path in input_paths]
    rows = merge_benchmark_statistics_rows(paths, target_set=target_set)
    return benchmark_statistics_payload(
        rows,
        source=build_source_metadata(
            paths,
            source_key=source_key,
            source_value=source_value,
            target_set_override=target_set,
        ),
    )


def render_markdown(rows: Sequence[BenchmarkCaseStatistics]) -> str:
    """Render a compact Markdown table for merged statistics."""
    return render_benchmark_statistics_markdown(rows)


def _load_rows(path: Path) -> list[BenchmarkCaseStatistics]:
    payload = _load_payload(path)
    _require_schema_version(payload, context=f"top-level payload at {path}")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError(f"Benchmark statistics payload at {path} is missing cases.")
    rows: list[BenchmarkCaseStatistics] = []
    for index, raw_case in enumerate(raw_cases):
        rows.append(
            benchmark_case_statistics_from_dict(
                _as_mapping(raw_case, context=f"case {index} at {path}"),
                context=f"case {index} at {path}",
            )
        )
    return rows


def _load_payload(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid benchmark-statistics JSON at {path}.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected benchmark-statistics JSON object at {path}.")
    return payload


def _row_sort_key(row: BenchmarkCaseStatistics) -> tuple[str, tuple[int, int | str]]:
    return (row.benchmark, _case_id_sort_key(row.case_id))


def _case_id_sort_key(case_id: str) -> tuple[int, int | str]:
    if str(case_id).isdigit():
        return (0, int(case_id))
    return (1, str(case_id))


def _require_schema_version(
    payload: Mapping[str, object],
    *,
    context: str,
) -> None:
    observed = payload.get("schema_version")
    if observed != BENCHMARK_STATISTICS_SCHEMA_VERSION:
        raise ValueError(
            f"Expected {context} schema_version "
            f"{BENCHMARK_STATISTICS_SCHEMA_VERSION}, got {observed!r}."
        )


def _as_mapping(value: object, *, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected object for {context}.")
    return value


def _shared_input_source_value(paths: Sequence[Path], key: str) -> str:
    values: list[str] = []
    for path in paths:
        payload = _load_payload(path)
        source = payload.get("source")
        if not isinstance(source, Mapping):
            continue
        if key in source and source[key] is not None:
            values.append(str(source[key]))
    if not values:
        return ""
    if len(values) != len(paths):
        raise ValueError(
            f"Cannot infer shared source metadata {key!r}; only some inputs provide it."
        )
    unique_values = set(values)
    if len(unique_values) != 1:
        raise ValueError(
            f"Cannot infer shared source metadata {key!r}; inputs disagree."
        )
    return values[0]


def _merged_interpbench_source_metadata(paths: Sequence[Path]) -> dict[str, object]:
    sources: list[Mapping[str, object]] = []
    for path in paths:
        payload = _load_payload(path)
        source = payload.get("source")
        if not isinstance(source, Mapping):
            return {}
        if source.get("benchmark") != "interpbench":
            return {}
        metadata = source.get("interpbench_eval_contract_metadata")
        if not isinstance(metadata, Mapping):
            return {}
        sources.append(source)
    if not sources:
        return {}
    contracts = {str(source.get("interpbench_eval_contract") or "") for source in sources}
    contracts.discard("")
    if len(contracts) != 1:
        raise ValueError(
            "Cannot merge InterpBench eval-contract metadata; input contracts disagree."
        )
    metadata_rows = [
        _as_mapping(
            source["interpbench_eval_contract_metadata"],
            context="source.interpbench_eval_contract_metadata",
        )
        for source in sources
    ]
    contract_case_ids = _shared_metadata_sequence(
        metadata_rows,
        "interpbench_eval_contract_case_ids",
    )
    _require_shared_metadata_sequence(
        metadata_rows,
        "benchmark_case_ids",
        expected=contract_case_ids,
    )
    _require_shared_metadata_sequence(
        metadata_rows,
        "interpbench_structural_holdout_case_ids",
        expected=contract_case_ids,
    )
    selected_case_ids: set[str] = set()
    availability_dependent = False
    for source in sources:
        selected_case_ids.update(
            str(case_id)
            for case_id in _as_sequence(
                source.get("interpbench_case_ids"),
                context="source.interpbench_case_ids",
            )
        )
        metadata = _as_mapping(
            source["interpbench_eval_contract_metadata"],
            context="source.interpbench_eval_contract_metadata",
        )
        availability_dependent = availability_dependent or bool(
            metadata.get("availability_dependent")
        )
    requested_case_ids = [
        case_id for case_id in contract_case_ids if case_id in selected_case_ids
    ]
    unexpected = sorted(selected_case_ids.difference(contract_case_ids))
    if unexpected:
        requested_case_ids.extend(unexpected)
    is_full_benchmark = requested_case_ids == contract_case_ids
    merged_metadata = dict(metadata_rows[0])
    merged_metadata.update(
        {
            "benchmark_scope": (
                "benchmark" if is_full_benchmark else "partial_non_benchmark"
            ),
            "is_full_benchmark_eval": is_full_benchmark,
            "is_partial_non_benchmark": not is_full_benchmark,
            "availability_dependent": availability_dependent,
            "benchmark_case_ids": contract_case_ids,
            "requested_case_ids": requested_case_ids,
            "interpbench_eval_contract_case_ids": contract_case_ids,
            "interpbench_structural_holdout_case_ids": contract_case_ids,
        }
    )
    return {
        "benchmark": "interpbench",
        "interpbench_eval_contract": contracts.pop(),
        "interpbench_case_ids": requested_case_ids,
        "interpbench_eval_contract_metadata": merged_metadata,
    }


def _shared_metadata_sequence(
    metadata_rows: Sequence[Mapping[str, object]],
    key: str,
) -> list[str]:
    values = [
        [
            str(item)
            for item in _as_sequence(
                metadata.get(key),
                context=f"source.interpbench_eval_contract_metadata.{key}",
            )
        ]
        for metadata in metadata_rows
    ]
    first = values[0]
    if any(value != first for value in values[1:]):
        raise ValueError(
            f"Cannot merge InterpBench eval-contract metadata; {key} disagrees."
        )
    return first


def _require_shared_metadata_sequence(
    metadata_rows: Sequence[Mapping[str, object]],
    key: str,
    *,
    expected: Sequence[str],
) -> None:
    observed = _shared_metadata_sequence(metadata_rows, key)
    if observed != list(expected):
        raise ValueError(
            f"Cannot merge InterpBench eval-contract metadata; {key} does not "
            "match the contract case IDs."
        )


def _as_sequence(value: object, *, context: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"Expected array for {context}.")
    return value


def main() -> None:
    args = parse_args()
    rows = merge_benchmark_statistics_rows(
        args.input_jsons,
        target_set=args.target_set,
    )
    payload = benchmark_statistics_payload(
        rows,
        source=build_source_metadata(
            args.input_jsons,
            source_key=args.source_key,
            source_value=args.source_value,
            target_set_override=args.target_set,
        ),
    )
    if args.output is None:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        atomic_write_json(args.output, payload)
    if args.markdown_output is not None:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
