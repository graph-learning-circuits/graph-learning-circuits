"""Shared helpers for held-out line-graph evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, MutableMapping, Sequence

from mi.artifact_lock import artifact_lock_is_valid_or_absent
from mi.data.feature_bank import (
    FeatureBankLayout,
    INTERPBENCH_CLEAN_SAMPLE_SEED,
    INTERPBENCH_CORRUPT_SAMPLE_SEED,
    INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT,
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    feature_bank_case_content_hash,
)
from mi.data.interpbench import resolve_interpbench_case_paths
from mi.file_io import atomic_write_json, sha256_file
from mi.evaluation.official_interpbench_evaluation import (
    require_official_interpbench_evaluation_artifact,
)
from mi.utils.paths import get_data_dir
from scripts.line_graph.interpbench_case_selection import (
    load_interpbench_eval_contract_specs,
    maintained_interpbench_structural_holdout_case_ids,
    resolve_staged_maintained_interpbench_eval_contract,
    unique_case_ids,
)
from scripts.line_graph.utils import safe_task_name


_RUNTIME_INTERPBENCH_CODE_IDENTITY_PATHS = (
    "src/mi/data/interpbench.py",
    "src/mi/data/runtime_interpbench_feature_store.py",
    "src/mi/data/line_graph_feature_bank.py",
    "src/mi/data/interpbench_feature_bank.py",
    "src/mi/data/interpbench_case_adapter.py",
    "src/mi/data/interpbench_training_labels.py",
    "src/mi/graphs/raw_graph_payload.py",
    "src/mi/graphs/from_auto_circuit.py",
)


def _default_mib_task_ids() -> list[str]:
    """Return the MIB task inventory without importing MIB at module load."""
    from mi.data import list_mib_task_ids

    return list_mib_task_ids()


@dataclass(frozen=True)
class CheckpointEvalSpec:
    """One checkpoint plus its stable output label."""

    label: str
    checkpoint_path: Path


def checkpoint_eval_label(
    checkpoint_path: str | Path,
    *,
    explicit_label: str | None = None,
) -> str:
    """Return a filesystem-safe stable label for one checkpoint."""
    checkpoint = Path(checkpoint_path)
    raw_label = explicit_label or f"{checkpoint.parent.name}__{checkpoint.stem}"
    return safe_task_name(raw_label).replace(" ", "_").replace("+", "_").replace("-", "_")


def normalize_checkpoint_specs(
    checkpoint_paths: Sequence[str | Path],
    checkpoint_labels: Sequence[str] | None = None,
) -> tuple[CheckpointEvalSpec, ...]:
    """Normalize repeated checkpoint/label CLI inputs into stable specs."""
    paths = tuple(Path(path) for path in checkpoint_paths)
    if checkpoint_labels and len(checkpoint_labels) != len(paths):
        raise ValueError(
            "Expected the same number of --checkpoint-label and --checkpoint arguments."
        )
    labels = tuple(checkpoint_labels or ())
    base_labels = [
        checkpoint_eval_label(
            checkpoint_path,
            explicit_label=(labels[idx] if idx < len(labels) else None),
        )
        for idx, checkpoint_path in enumerate(paths)
    ]
    label_counts: dict[str, int] = {}
    for label in base_labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    label_occurrences: dict[str, int] = {}
    specs: list[CheckpointEvalSpec] = []
    for idx, checkpoint_path in enumerate(paths):
        base_label = base_labels[idx]
        label = base_label
        if label_counts[base_label] > 1:
            occurrence = label_occurrences.get(base_label, 0) + 1
            label_occurrences[base_label] = occurrence
            path_digest = hashlib.sha256(
                str(checkpoint_path.resolve(strict=False)).encode("utf-8")
            ).hexdigest()[:8]
            label = f"{base_label}__{path_digest}_{occurrence:02d}"
        specs.append(
            CheckpointEvalSpec(
                label=label,
                checkpoint_path=checkpoint_path,
            )
        )
    return tuple(specs)


def checkpoint_task_eval_output_path(
    output_root: str | Path,
    spec: CheckpointEvalSpec,
    task_id: str,
) -> Path:
    """Return the per-task evaluation JSON path for one checkpoint."""
    return Path(output_root) / spec.label / f"{safe_task_name(task_id)}.json"


def checkpoint_eval_summary_path(
    output_root: str | Path,
    spec: CheckpointEvalSpec,
) -> Path:
    """Return the aggregated evaluation JSON path for one checkpoint."""
    return Path(output_root) / spec.label / "mib_eval.json"


def task_eval_in_progress_path(
    output_root: str | Path,
    task_id: str,
) -> Path:
    """Return the per-task in-progress marker path."""
    return Path(output_root) / "_in_progress" / f"{safe_task_name(task_id)}.json"


def write_task_eval_in_progress_marker(
    output_root: str | Path,
    task_id: str,
    **fields: object,
) -> Path:
    """Atomically write one per-task in-progress marker."""
    marker_path = task_eval_in_progress_path(output_root, task_id)
    atomic_write_json(
        marker_path,
        {
            "task_id": task_id,
            **fields,
        },
    )
    return marker_path


def infer_requested_task_ids(output_root: str | Path) -> list[str]:
    """Infer the requested task subset from phase task-mapping manifests."""
    root = Path(output_root)
    task_ids: set[str] = set()
    for path in sorted(root.glob("*_task_mapping.json")):
        payload = json.loads(path.read_text())
        tasks = payload.get("tasks", {})
        for task in tasks.values():
            task_id = task.get("task_id")
            if task_id:
                task_ids.add(str(task_id))
    return sorted(task_ids)


def canonical_mib_task_ids(
    task_ids: Sequence[str] | None = None,
    *,
    raw_task_ids: str | None = None,
    benchmark_task_ids: Sequence[str] | None = None,
    surface: str,
    allow_empty: bool = False,
) -> list[str]:
    """Return one validated MIB task list in canonical benchmark order."""
    if task_ids is not None and raw_task_ids is not None:
        raise ValueError(
            "Pass explicit MIB task IDs either as a sequence or as one raw CSV string, not both."
        )
    if raw_task_ids is not None:
        requested_task_ids = unique_case_ids(raw_task_ids)
    else:
        seen: set[str] = set()
        requested_task_ids = []
        for raw_task_id in task_ids or ():
            task_id = str(raw_task_id).strip()
            if not task_id or task_id in seen:
                continue
            seen.add(task_id)
            requested_task_ids.append(task_id)
    benchmark_task_ids = [
        str(task_id) for task_id in (benchmark_task_ids or _default_mib_task_ids())
    ]
    if task_ids is None and raw_task_ids is None:
        requested_task_ids = list(benchmark_task_ids)
    if not requested_task_ids:
        if allow_empty:
            return []
        raise ValueError(f"{surface} requires at least one explicit MIB task ID.")
    benchmark_task_id_set = set(benchmark_task_ids)
    unknown_task_ids = [
        task_id for task_id in requested_task_ids if task_id not in benchmark_task_id_set
    ]
    if unknown_task_ids:
        raise ValueError(
            f"{surface} received unknown MIB task IDs: {unknown_task_ids}. "
            "Use only official maintained MIB model-task IDs."
        )
    requested_task_id_set = set(requested_task_ids)
    return [
        task_id for task_id in benchmark_task_ids if task_id in requested_task_id_set
    ]


def mib_task_schema_fields(
    *,
    requested_task_ids: Sequence[str],
    benchmark_task_ids: Sequence[str],
) -> dict[str, object]:
    """Return canonical MIB task-coverage metadata for complete eval payloads."""
    resolved_requested_task_ids = [str(task_id) for task_id in requested_task_ids]
    resolved_benchmark_task_ids = [str(task_id) for task_id in benchmark_task_ids]
    return {
        "benchmark_task_ids": resolved_benchmark_task_ids,
        "benchmark_case_ids": resolved_benchmark_task_ids,
        "expected_task_ids": resolved_requested_task_ids,
        "completed_task_ids": resolved_requested_task_ids,
        "missing_task_ids": [],
        "invalid_task_ids": [],
        "num_completed_tasks": len(resolved_requested_task_ids),
        "num_expected_tasks": len(resolved_requested_task_ids),
        "num_invalid_tasks": 0,
        "is_complete": True,
    }


def resolve_interpbench_benchmark_metadata(
    layout: FeatureBankLayout,
    *,
    case_ids: Sequence[str],
    surface: str,
) -> tuple[list[str], bool]:
    """Return the sealed held-out InterpBench inventory and whether ``case_ids`` cover it."""
    try:
        benchmark_case_ids = maintained_interpbench_structural_holdout_case_ids(layout)
    except Exception as exc:  # pragma: no cover - exercised through callers
        raise ValueError(
            f"{surface} could not resolve the staged sealed InterpBench benchmark inventory. "
            "Refusing to fall back to the selected held-out cases because that would produce "
            "contradictory benchmark metadata."
        ) from exc
    full_benchmark = set(case_ids) == set(benchmark_case_ids) and len(case_ids) == len(
        benchmark_case_ids
    )
    return list(benchmark_case_ids), full_benchmark


def _normalized_str_list(payload: object) -> list[str] | None:
    if not isinstance(payload, list):
        return None
    return sorted(str(item) for item in payload)


def _normalized_case_id_list(payload: object) -> list[str] | None:
    return _normalized_str_list(payload)


def _result_mapping(payload: Mapping[str, object]) -> Mapping[str, object] | None:
    results = payload.get("results")
    if not isinstance(results, Mapping):
        return None
    return results


def _normalized_result_case_ids(payload: Mapping[str, object]) -> list[str] | None:
    results = _result_mapping(payload)
    if results is None:
        return None
    return sorted(str(case_id) for case_id in results)


def _normalized_case_result_splits(
    payload: Mapping[str, object],
    case_id: str,
) -> list[str] | None:
    results = _result_mapping(payload)
    if results is None:
        return None
    case_results = results.get(case_id)
    if not isinstance(case_results, Mapping):
        return None
    return sorted(
        str(getattr(split_name, "value", split_name))
        for split_name in case_results
    )


def normalized_split_names(split_names: Sequence[object]) -> tuple[str, ...]:
    """Return stable string names for requested evaluation splits."""
    return tuple(
        str(getattr(split_name, "value", split_name))
        for split_name in split_names
    )


def filter_case_results_by_splits(
    case_results: Mapping[object, object],
    required_splits: Sequence[object],
) -> dict[str, dict[str, float]]:
    """Return one case-result mapping restricted to the requested splits."""
    requested = set(normalized_split_names(required_splits))
    filtered: dict[str, dict[str, float]] = {}
    for split_name, split_metrics in case_results.items():
        split_key = str(getattr(split_name, "value", split_name))
        if split_key not in requested or not isinstance(split_metrics, Mapping):
            continue
        filtered[split_key] = {
            str(metric): float(value)
            for metric, value in split_metrics.items()
        }
    return filtered


def filter_runtime_timings_by_splits(
    runtime_timings: Mapping[object, object],
    required_splits: Sequence[object],
) -> dict[str, dict[str, object]]:
    """Return runtime timing payloads restricted to the requested splits."""
    requested = set(normalized_split_names(required_splits))
    filtered: dict[str, dict[str, object]] = {}
    for split_name, timing in runtime_timings.items():
        split_key = str(getattr(split_name, "value", split_name))
        if split_key not in requested or not isinstance(timing, Mapping):
            continue
        filtered[split_key] = dict(timing)
    return filtered


def recorded_feature_bank_root(
    payload: Mapping[str, object],
) -> Path | None:
    """Return the feature-bank root recorded in one evaluation payload when present."""
    direct_root = payload.get("feature_bank_root")
    if isinstance(direct_root, str) and direct_root.strip():
        return Path(direct_root)
    feature_bank_identity = payload.get("feature_bank_identity")
    if isinstance(feature_bank_identity, Mapping):
        identity_root = feature_bank_identity.get("feature_bank_root")
        if isinstance(identity_root, str) and identity_root.strip():
            return Path(identity_root)
    return None


def build_feature_bank_content_identity(
    layout: FeatureBankLayout,
    *,
    benchmark: str,
    case_ids: Sequence[str],
) -> dict[str, object]:
    """Return one stable feature-bank identity payload for the selected cases."""
    ordered_case_ids = [str(case_id) for case_id in case_ids]
    per_case_hashes: dict[str, str] = {}
    per_case_content_hashes: dict[str, str] = {}
    combined = hashlib.sha256()
    combined.update(str(layout.root).encode("utf-8"))
    combined.update(b"\0")
    combined.update(str(benchmark).encode("utf-8"))
    for case_id in ordered_case_ids:
        case_hashes = feature_bank_case_content_hash(layout, str(benchmark), case_id)
        manifest_hash = str(case_hashes["manifest_sha256"])
        content_hash = str(case_hashes["content_sha256"])
        per_case_hashes[case_id] = manifest_hash
        per_case_content_hashes[case_id] = content_hash
        combined.update(b"\0")
        combined.update(case_id.encode("utf-8"))
        combined.update(b"\0")
        combined.update(content_hash.encode("utf-8"))
    return {
        "identity_schema_version": 2,
        "feature_bank_root": str(layout.root),
        "benchmark": str(benchmark),
        "case_ids": ordered_case_ids,
        "case_manifest_hashes": per_case_hashes,
        "case_content_hashes": per_case_content_hashes,
        "combined_sha256": combined.hexdigest(),
    }


def build_runtime_interpbench_content_identity(
    *,
    case_ids: Sequence[str],
    train_support_size: int | None = None,
    train_query_size: int | None = None,
    val_support_size: int | None = None,
    val_query_size: int | None = None,
    validation_example_count: int | None = None,
) -> dict[str, object]:
    """Return one stable identity payload for staged runtime InterpBench artifacts."""
    ordered_case_ids = [str(case_id) for case_id in case_ids]
    runtime_pool_sizes = {
        "train_support_size": (
            INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE
            if train_support_size is None
            else int(train_support_size)
        ),
        "train_query_size": (
            INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE
            if train_query_size is None
            else int(train_query_size)
        ),
    }
    runtime_support_contract = {
        "train_support_scope": "support_example_limit",
        "validation_support_scope": (
            "sampled_eval"
            if validation_example_count is not None
            else "support_example_limit"
        ),
    }
    if validation_example_count is not None:
        resolved_validation_example_count = int(validation_example_count)
        if resolved_validation_example_count <= 0:
            raise ValueError(
                "Runtime InterpBench content identity requires a positive "
                f"validation_example_count, got {validation_example_count!r}."
            )
        runtime_support_contract.update(
            {
                "validation_example_count": resolved_validation_example_count,
                "validation_sampling": "interpbench_get_clean_data_max_samples",
                "clean_sample_seed": INTERPBENCH_CLEAN_SAMPLE_SEED,
                "corrupt_sample_seed": INTERPBENCH_CORRUPT_SAMPLE_SEED,
            }
        )
        if val_support_size is not None or val_query_size is not None:
            raise ValueError(
                "Runtime InterpBench sampled validation identity cannot be "
                "combined with fixed validation pool sizes."
            )
    else:
        runtime_pool_sizes.update(
            {
                "val_support_size": (
                    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE
                    if val_support_size is None
                    else int(val_support_size)
                ),
                "val_query_size": (
                    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE
                    if val_query_size is None
                    else int(val_query_size)
                ),
            }
        )
    non_positive = {
        key: value for key, value in runtime_pool_sizes.items() if int(value) <= 0
    }
    if non_positive:
        raise ValueError(
            "Runtime InterpBench content identity requires positive pool sizes, "
            f"got {non_positive}."
        )
    per_case_content_hashes, per_case_file_hashes = _runtime_interpbench_case_hashes(
        ordered_case_ids
    )
    runtime_code_hashes = _runtime_interpbench_code_hashes()
    data_root = get_data_dir()
    combined = hashlib.sha256()
    combined.update(str(data_root).encode("utf-8"))
    combined.update(b"\0")
    combined.update(b"interpbench")
    combined.update(b"\0")
    combined.update(b"runtime")
    combined.update(b"\0")
    combined.update(json.dumps(runtime_pool_sizes, sort_keys=True).encode("utf-8"))
    combined.update(b"\0")
    combined.update(json.dumps(runtime_support_contract, sort_keys=True).encode("utf-8"))
    combined.update(b"\0")
    combined.update(json.dumps(runtime_code_hashes, sort_keys=True).encode("utf-8"))
    for case_id in ordered_case_ids:
        combined.update(b"\0")
        combined.update(case_id.encode("utf-8"))
        combined.update(b"\0")
        combined.update(per_case_content_hashes[case_id].encode("utf-8"))
    return {
        "identity_schema_version": 2,
        "feature_source": "runtime_interpbench",
        "data_root": str(data_root),
        "benchmark": "interpbench",
        "runtime_pool_sizes": runtime_pool_sizes,
        "runtime_support_contract": runtime_support_contract,
        "runtime_code_hashes": runtime_code_hashes,
        "case_ids": ordered_case_ids,
        "case_content_hashes": per_case_content_hashes,
        "case_file_hashes": per_case_file_hashes,
        "combined_sha256": combined.hexdigest(),
    }


def _runtime_interpbench_case_hashes(
    ordered_case_ids: Sequence[str],
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Return staged InterpBench file hashes used by runtime identities."""
    per_case_content_hashes: dict[str, str] = {}
    per_case_file_hashes: dict[str, dict[str, str]] = {}
    for case_id in ordered_case_ids:
        paths = resolve_interpbench_case_paths(case_id)
        case_hasher = hashlib.sha256()
        file_hashes: dict[str, str] = {}
        for label, path in (
            ("model", paths.model_path),
            ("config", paths.config_path),
            ("edges", paths.edges_path),
            ("meta", paths.meta_path),
            ("manifest", paths.manifest_path),
        ):
            if path is None:
                continue
            digest = sha256_file(path)
            file_hashes[label] = digest
            case_hasher.update(str(label).encode("utf-8"))
            case_hasher.update(b"\0")
            case_hasher.update(str(path.relative_to(paths.case_dir)).encode("utf-8"))
            case_hasher.update(b"\0")
            case_hasher.update(digest.encode("utf-8"))
            case_hasher.update(b"\0")
        per_case_content_hashes[case_id] = case_hasher.hexdigest()
        per_case_file_hashes[case_id] = file_hashes
    return per_case_content_hashes, per_case_file_hashes


def _runtime_interpbench_code_hashes() -> dict[str, str]:
    """Return hashes for repo code that defines runtime InterpBench payloads."""
    repo_root = Path(__file__).resolve().parents[2]
    code_hashes: dict[str, str] = {}
    for relative_path in _RUNTIME_INTERPBENCH_CODE_IDENTITY_PATHS:
        path = repo_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(
                "Runtime InterpBench identity source file is missing: "
                f"{relative_path}"
            )
        code_hashes[relative_path] = sha256_file(path)
    return code_hashes


def build_runtime_interpbench_sampled_eval_identity(
    *,
    case_ids: Sequence[str],
    example_count: int = INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT,
    support_splits: Sequence[str] = ("val",),
) -> dict[str, object]:
    """Return the staged-runtime identity for sampled InterpBench eval."""
    ordered_case_ids = [str(case_id) for case_id in case_ids]
    ordered_splits = [str(split) for split in support_splits]
    if not ordered_splits:
        raise ValueError("Runtime InterpBench sampled eval identity needs splits.")
    resolved_example_count = int(example_count)
    if resolved_example_count <= 0:
        raise ValueError(
            "Runtime InterpBench sampled eval identity requires a positive "
            f"example_count, got {example_count!r}."
        )
    per_case_content_hashes, per_case_file_hashes = _runtime_interpbench_case_hashes(
        ordered_case_ids
    )
    runtime_code_hashes = _runtime_interpbench_code_hashes()
    data_root = get_data_dir()
    eval_contract = {
        "runtime_eval_contract": "sampled_eval",
        "support_set_scope": "sampled_examples",
        "support_example_count": resolved_example_count,
        "support_sampling": "interpbench_get_clean_data_max_samples",
        "clean_sample_seed": INTERPBENCH_CLEAN_SAMPLE_SEED,
        "corrupt_sample_seed": INTERPBENCH_CORRUPT_SAMPLE_SEED,
        "support_chunking_semantics": "sampled_chunked_materialization",
        "support_splits": ordered_splits,
    }
    combined = hashlib.sha256()
    combined.update(str(data_root).encode("utf-8"))
    combined.update(b"\0")
    combined.update(b"interpbench")
    combined.update(b"\0")
    combined.update(b"runtime")
    combined.update(b"\0")
    combined.update(b"sampled_eval")
    combined.update(b"\0")
    combined.update(json.dumps(eval_contract, sort_keys=True).encode("utf-8"))
    combined.update(b"\0")
    combined.update(json.dumps(runtime_code_hashes, sort_keys=True).encode("utf-8"))
    for case_id in ordered_case_ids:
        combined.update(b"\0")
        combined.update(case_id.encode("utf-8"))
        combined.update(b"\0")
        combined.update(per_case_content_hashes[case_id].encode("utf-8"))
    return {
        "identity_schema_version": 4,
        "feature_source": "runtime_interpbench",
        "data_root": str(data_root),
        "benchmark": "interpbench",
        **eval_contract,
        "runtime_code_hashes": runtime_code_hashes,
        "case_ids": ordered_case_ids,
        "case_content_hashes": per_case_content_hashes,
        "case_file_hashes": per_case_file_hashes,
        "combined_sha256": combined.hexdigest(),
    }


def build_checkpoint_content_identity(
    checkpoint_path: str | Path,
    *,
    artifact_lock_verification_cache: (
        MutableMapping[tuple[str, bool], bool] | None
    ) = None,
) -> dict[str, object]:
    """Return one stable file-content identity payload for a checkpoint."""
    resolved_checkpoint_path = Path(checkpoint_path)
    if not resolved_checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint while building content identity: {resolved_checkpoint_path}"
        )
    if not artifact_lock_is_valid_or_absent(
        resolved_checkpoint_path,
        verification_cache=artifact_lock_verification_cache,
    ):
        raise ValueError(
            f"Checkpoint artifact lock is stale: {resolved_checkpoint_path}"
        )
    return {
        "identity_schema_version": 1,
        "file_sha256": sha256_file(resolved_checkpoint_path),
        "num_bytes": int(resolved_checkpoint_path.stat().st_size),
    }


def combine_feature_bank_content_identities(
    identities: Sequence[Mapping[str, object]],
    *,
    expected_case_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    """Combine per-case feature-bank identities into one aggregate identity payload."""
    resolved_identities = [dict(identity) for identity in identities]
    if not resolved_identities:
        raise ValueError("Expected at least one feature-bank identity payload to combine.")
    benchmark = str(resolved_identities[0].get("benchmark", ""))
    feature_bank_root = str(resolved_identities[0].get("feature_bank_root", ""))
    case_manifest_hashes: dict[str, str] = {}
    case_content_hashes: dict[str, str] = {}
    identity_schema_version = 2
    for identity in resolved_identities:
        if str(identity.get("benchmark", "")) != benchmark:
            raise ValueError("Cannot combine feature-bank identities with different benchmarks.")
        if str(identity.get("feature_bank_root", "")) != feature_bank_root:
            raise ValueError(
                "Cannot combine feature-bank identities from different feature-bank roots."
            )
        raw_hashes = identity.get("case_manifest_hashes")
        if not isinstance(raw_hashes, Mapping):
            raise ValueError("Feature-bank identity is missing case_manifest_hashes.")
        raw_content_hashes = identity.get("case_content_hashes")
        if not isinstance(raw_content_hashes, Mapping):
            raw_content_hashes = raw_hashes
            identity_schema_version = 1
        for raw_case_id, raw_hash in raw_hashes.items():
            case_id = str(raw_case_id)
            manifest_hash = str(raw_hash)
            existing = case_manifest_hashes.get(case_id)
            if existing is not None and existing != manifest_hash:
                raise ValueError(
                    "Cannot combine feature-bank identities with conflicting manifest hashes "
                    f"for case {case_id!r}."
                )
            case_manifest_hashes[case_id] = manifest_hash
        for raw_case_id, raw_hash in raw_content_hashes.items():
            case_id = str(raw_case_id)
            content_hash = str(raw_hash)
            existing = case_content_hashes.get(case_id)
            if existing is not None and existing != content_hash:
                raise ValueError(
                    "Cannot combine feature-bank identities with conflicting content hashes "
                    f"for case {case_id!r}."
                )
            case_content_hashes[case_id] = content_hash
    ordered_case_ids = (
        [str(case_id) for case_id in expected_case_ids]
        if expected_case_ids is not None
        else sorted(case_manifest_hashes)
    )
    missing_case_ids = [
        case_id for case_id in ordered_case_ids
        if case_id not in case_manifest_hashes
    ]
    if missing_case_ids:
        raise ValueError(
            "Cannot combine feature-bank identities because the aggregate is missing "
            f"cases: {missing_case_ids}."
        )
    combined = hashlib.sha256()
    combined.update(feature_bank_root.encode("utf-8"))
    combined.update(b"\0")
    combined.update(benchmark.encode("utf-8"))
    for case_id in ordered_case_ids:
        combined.update(b"\0")
        combined.update(case_id.encode("utf-8"))
        combined.update(b"\0")
        if case_id not in case_content_hashes:
            raise ValueError(
                "Cannot combine feature-bank identities because the aggregate is missing "
                f"content hashes for case {case_id!r}."
            )
        combined.update(case_content_hashes[case_id].encode("utf-8"))
    return {
        "identity_schema_version": identity_schema_version,
        "feature_bank_root": feature_bank_root,
        "benchmark": benchmark,
        "case_ids": ordered_case_ids,
        "case_manifest_hashes": {
            case_id: case_manifest_hashes[case_id]
            for case_id in ordered_case_ids
        },
        "case_content_hashes": {
            case_id: case_content_hashes[case_id]
            for case_id in ordered_case_ids
        },
        "combined_sha256": combined.hexdigest(),
    }


def evaluation_artifact_matches(
    path: str | Path,
    *,
    benchmark: str,
    checkpoint_path: str | Path,
    case_ids: Sequence[str],
    feature_bank_identity: Mapping[str, object] | None = None,
    checkpoint_identity: Mapping[str, object] | None = None,
    require_complete: bool = False,
    required_splits: Sequence[object] | None = None,
    artifact_lock_verification_cache: (
        MutableMapping[tuple[str, bool], bool] | None
    ) = None,
) -> bool:
    """Return whether one evaluation artifact matches the expected identity contract."""
    artifact_path = Path(path)
    if not artifact_path.exists():
        return False
    if not artifact_lock_is_valid_or_absent(
        artifact_path,
        verification_cache=artifact_lock_verification_cache,
    ):
        return False
    try:
        payload = json.loads(artifact_path.read_text())
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, Mapping):
        return False
    if str(payload.get("benchmark", "")) != str(benchmark):
        return False
    if benchmark == "interpbench":
        try:
            require_official_interpbench_evaluation_artifact(
                payload,
                artifact_path=artifact_path,
            )
        except ValueError:
            return False
    if str(payload.get("checkpoint", "")) != str(Path(checkpoint_path)):
        return False
    if checkpoint_identity is not None:
        observed_checkpoint_identity = payload.get("checkpoint_identity")
        if not isinstance(observed_checkpoint_identity, Mapping):
            return False
        if dict(observed_checkpoint_identity) != dict(checkpoint_identity):
            return False
    if feature_bank_identity is not None:
        observed_feature_bank_identity = payload.get("feature_bank_identity")
        if not isinstance(observed_feature_bank_identity, Mapping):
            return False
        if dict(observed_feature_bank_identity) != dict(feature_bank_identity):
            return False
    expected_case_ids = sorted(str(case_id) for case_id in case_ids)
    actual_case_ids = _normalized_case_id_list(payload.get("case_ids"))
    actual_result_case_ids = _normalized_result_case_ids(payload)
    if actual_case_ids is None or actual_result_case_ids is None:
        return False
    completed_task_ids = _normalized_case_id_list(payload.get("completed_task_ids"))
    if completed_task_ids is not None and completed_task_ids != actual_case_ids:
        return False
    if require_complete:
        expected_task_ids = _normalized_case_id_list(payload.get("expected_task_ids"))
        if expected_task_ids is not None:
            if expected_task_ids != expected_case_ids:
                return False
        if actual_case_ids != expected_case_ids:
            return False
        if actual_result_case_ids != expected_case_ids:
            return False
        missing_task_ids = _normalized_case_id_list(payload.get("missing_task_ids"))
        if missing_task_ids not in (None, []):
            return False
        invalid_task_ids = _normalized_case_id_list(payload.get("invalid_task_ids"))
        if invalid_task_ids not in (None, []):
            return False
        if payload.get("is_complete") is not True:
            return False
    elif actual_case_ids != expected_case_ids or actual_result_case_ids != expected_case_ids:
        return False
    if required_splits is not None:
        expected_splits = set(normalized_split_names(required_splits))
        for case_id in expected_case_ids:
            actual_case_splits = _normalized_case_result_splits(payload, case_id)
            if actual_case_splits is None:
                return False
            if not expected_splits.issubset(set(actual_case_splits)):
                return False
    return True


def _contract_expected_value(
    contract: Mapping[str, object],
    *keys: str,
) -> object | None:
    for key in keys:
        value = contract.get(key)
        if value is not None and value != "":
            return value
    return None


def _normalized_contract_case_ids(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    return sorted(str(case_id) for case_id in value)


def interpbench_eval_contract_artifact_matches(
    payload: Mapping[str, object],
    *,
    contract: Mapping[str, object],
) -> bool:
    """Return whether an InterpBench eval payload matches a named contract identity."""
    expected_name = _contract_expected_value(
        contract,
        "name",
        "interpbench_eval_contract_name",
    )
    if expected_name is None:
        return False
    if str(payload.get("interpbench_eval_contract_name", "")) != str(expected_name):
        return False

    expected_version = _contract_expected_value(
        contract,
        "version",
        "interpbench_eval_contract_version",
    )
    if expected_version is None:
        return False
    try:
        if int(payload.get("interpbench_eval_contract_version", -1)) != int(
            expected_version
        ):
            return False
    except (TypeError, ValueError):
        return False

    for contract_key, payload_key in (
        ("scope", "interpbench_eval_contract_scope"),
        ("kind", "interpbench_eval_contract_kind"),
    ):
        expected = _contract_expected_value(
            contract,
            contract_key,
            payload_key,
        )
        if expected is None:
            return False
        if str(payload.get(payload_key, "")) != str(expected):
            return False

    expected_case_ids = _normalized_contract_case_ids(
        _contract_expected_value(
            contract,
            "case_ids",
            "interpbench_eval_contract_case_ids",
        )
    )
    if expected_case_ids is None:
        return False
    if (
        _normalized_contract_case_ids(
            payload.get("interpbench_eval_contract_case_ids")
        )
        != expected_case_ids
    ):
        return False

    expected_structural_case_ids = _normalized_contract_case_ids(
        _contract_expected_value(
            contract,
            "structural_holdout_case_ids",
            "interpbench_structural_holdout_case_ids",
        )
    )
    if expected_structural_case_ids is not None:
        if (
            _normalized_contract_case_ids(
                payload.get("interpbench_structural_holdout_case_ids")
            )
            != expected_structural_case_ids
        ):
            return False
    for contract_key in ("support_set_scope", "support_chunking_semantics"):
        expected_support_field = _contract_expected_value(contract, contract_key)
        if expected_support_field is not None and str(
            payload.get(contract_key, "")
        ) != str(expected_support_field):
            return False
    expected_support_example_count = _contract_expected_value(
        contract,
        "support_example_count",
    )
    if expected_support_example_count is not None:
        try:
            if int(payload.get("support_example_count", -1)) != int(
                expected_support_example_count
            ):
                return False
        except (TypeError, ValueError):
            return False
    return True


def official_interpbench_eval_contract_from_payload(
    payload: Mapping[str, object],
) -> dict[str, object] | None:
    """Return the maintained eval contract named by an artifact, or ``None``."""
    requested_name = str(payload.get("interpbench_eval_contract_name", "")).strip()
    if not requested_name:
        return None
    try:
        specs_payload = load_interpbench_eval_contract_specs()
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    contracts = specs_payload.get("contracts")
    if not isinstance(contracts, list):
        return None
    matching_specs = [
        dict(spec)
        for spec in contracts
        if isinstance(spec, Mapping)
        and str(spec.get("name", "")).strip() == requested_name
    ]
    if not matching_specs:
        return None
    spec = matching_specs[0]
    for spec_key, payload_key in (
        ("version", "interpbench_eval_contract_version"),
        ("scope", "interpbench_eval_contract_scope"),
        ("kind", "interpbench_eval_contract_kind"),
    ):
        expected = spec.get(spec_key)
        if expected is None:
            return None
        if str(payload.get(payload_key, "")) != str(expected):
            return None

    kind = str(spec.get("kind", ""))
    contract: dict[str, object] = {
        "name": requested_name,
        "version": spec.get("version"),
        "scope": spec.get("scope"),
        "kind": kind,
    }
    if kind == "explicit_case_ids":
        raw_case_ids = spec.get("case_ids")
        if not isinstance(raw_case_ids, list):
            return None
        case_ids = [str(case_id) for case_id in raw_case_ids]
        contract["case_ids"] = case_ids
        try:
            resolution = resolve_staged_maintained_interpbench_eval_contract(
                raw_case_ids="",
                eval_contract=requested_name,
                require_curated_atb=False,
            )
        except (OSError, TypeError, ValueError):
            resolution = None
        if resolution is not None:
            contract["structural_holdout_case_ids"] = list(
                resolution.structural_holdout_case_ids
            )
        return contract

    if kind == "structural_test_case_ids":
        structural_case_ids = _normalized_contract_case_ids(
            payload.get("interpbench_structural_holdout_case_ids")
        )
        benchmark_case_ids = _normalized_contract_case_ids(
            payload.get("benchmark_case_ids")
        )
        if structural_case_ids is None or benchmark_case_ids != structural_case_ids:
            return None
        contract["case_ids"] = structural_case_ids
        contract["structural_holdout_case_ids"] = structural_case_ids
        return contract

    return None


def task_evaluation_artifact_matches(
    path: str | Path,
    *,
    benchmark: str,
    checkpoint_path: str | Path,
    task_id: str,
    feature_bank_identity: Mapping[str, object] | None = None,
    checkpoint_identity: Mapping[str, object] | None = None,
    required_splits: Sequence[object] | None = None,
    artifact_lock_verification_cache: (
        MutableMapping[tuple[str, bool], bool] | None
    ) = None,
) -> bool:
    """Return whether one per-task evaluation artifact matches the expected contract."""
    return evaluation_artifact_matches(
        path,
        benchmark=benchmark,
        checkpoint_path=checkpoint_path,
        case_ids=[task_id],
        feature_bank_identity=feature_bank_identity,
        checkpoint_identity=checkpoint_identity,
        required_splits=required_splits,
        artifact_lock_verification_cache=artifact_lock_verification_cache,
    )


def load_evaluation_payload(path: str | Path) -> dict[str, object] | None:
    """Return one decoded evaluation payload mapping, or ``None`` when invalid."""
    try:
        payload = json.loads(Path(path).read_text())
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    if payload.get("benchmark") == "interpbench":
        try:
            require_official_interpbench_evaluation_artifact(
                payload,
                artifact_path=Path(path),
            )
        except ValueError:
            return None
    return dict(payload)


__all__ = [
    "build_checkpoint_content_identity",
    "build_feature_bank_content_identity",
    "build_runtime_interpbench_sampled_eval_identity",
    "build_runtime_interpbench_content_identity",
    "combine_feature_bank_content_identities",
    "canonical_mib_task_ids",
    "CheckpointEvalSpec",
    "checkpoint_eval_label",
    "checkpoint_eval_summary_path",
    "checkpoint_task_eval_output_path",
    "evaluation_artifact_matches",
    "filter_case_results_by_splits",
    "filter_runtime_timings_by_splits",
    "infer_requested_task_ids",
    "interpbench_eval_contract_artifact_matches",
    "mib_task_schema_fields",
    "official_interpbench_eval_contract_from_payload",
    "load_evaluation_payload",
    "normalized_split_names",
    "normalize_checkpoint_specs",
    "recorded_feature_bank_root",
    "resolve_interpbench_benchmark_metadata",
    "task_evaluation_artifact_matches",
    "task_eval_in_progress_path",
    "write_task_eval_in_progress_marker",
]
