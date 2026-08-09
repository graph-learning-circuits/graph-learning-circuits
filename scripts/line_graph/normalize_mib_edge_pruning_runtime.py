"""Convert MIB Edge Pruning evaluation pickles and a timing manifest into a runtime-comparison artifact.

Reads outputs that already exist; it runs no MIB code of its own.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
from typing import Mapping, Sequence

from mi.data.mib import list_mib_task_ids, list_quick_mib_task_ids, parse_task_id
from mi.data.mib_protocol import (
    MIB_CANONICAL_SUPPORT_DEFINITION,
    MIB_CIRCUIT_DISCOVERY_BUDGET,
    MIB_PRIMARY_METRICS,
    MIB_SECONDARY_METRICS,
    validate_canonical_mib_evaluation_splits,
    validate_mib_reported_metrics,
)
from mi.evaluation.runtime_timing import (
    LOAD_STAGE,
    METRICS_STAGE,
    PREDICTION_STAGE,
    PREPROCESS_STAGE,
    RUNTIME_TIMING_SCHEMA_VERSION,
    SUPPORT_FEATURE_STAGE,
    RuntimeTimingRecorder,
    runtime_environment_metadata,
    summarize_runtime_timings,
)
from mi.file_io import atomic_write_json, sha256_file
from scripts.line_graph.line_graph_eval_utils import canonical_mib_task_ids
from scripts.line_graph.run_mib_edge_pruning_train_discovery import (
    DISCOVERY_ADAPTER_ID,
    DISCOVERY_SPLIT,
    EXPECTED_NATIVE_MIB_COMMIT,
    EXPECTED_RUN_EP_SHA256,
    NATIVE_MIB_REPOSITORY,
)
from scripts.line_graph.utils import build_source_checkout_provenance


MIB_EDGE_PRUNING_RUNTIME_SCHEMA_VERSION = 2
TIMING_MANIFEST_SCHEMA_VERSION = 2
METHOD_ID = "mib_edge_pruning_native"
METHOD_LABEL = "MIB Edge Pruning (native)"
NATIVE_RESULT_FORMAT = "mib_run_evaluation_pickle"
TIMING_MANIFEST_SCOPE = "native_mib_edge_pruning_runtime"
TIMING_RECORD_SCOPE = "native_mib_edge_pruning_case"
DEFAULT_NATIVE_METHOD_NAME = "edge-pruning"
DEFAULT_NATIVE_METHOD_DIR = "edge-pruning_patching_edge"
NATIVE_EDGE_PRUNING_SUPPORTED_MODELS = ("gpt2", "qwen2.5")
NATIVE_METRIC_ABSOLUTE_MODES = (False, True)
REQUIRED_RUNTIME_PROTOCOL_FIELDS = (
    "comparison_target_prediction_support_scope",
    "comparison_target_prediction_support_size",
    "comparison_target_metrics_query_scope",
    "native_prediction_example_scope",
    "native_prediction_num_examples",
    "native_discovery_internal_evaluation_split",
    "native_discovery_internal_cmd_cpr_split",
    "native_discovery_internal_num_examples",
    "native_discovery_adapter",
    "native_dependency_commit",
    "native_run_ep_sha256",
    "native_metrics_split_names",
    "native_metrics_num_examples",
    "native_prediction_support_split_exact",
    "native_metrics_filter_excludes_support_exact",
    "native_evaluation_device_cli_exact",
    "native_metrics_absolute_modes",
    "native_supported_models",
    "native_api_limitation",
)
NATIVE_REPO_REQUIRED_FILES = (
    "scripts/run_ep.py",
    "scripts/run_evaluation.py",
)

_SAFE_NATIVE_LABEL = re.compile(r"^[A-Za-z0-9_.+=-]+$")
_ABSOLUTE_PATH_PATTERNS = (
    re.compile(r"(?i)(?:^|[\s\"'=])(?:[A-Z]:[\\/])"),
    re.compile(r"(?:^|[\s\"'=])\\\\[^\\/]"),
    re.compile(r"(?i)file://"),
    re.compile(
        r"(?i)/(?:data|home|tmp|var|mnt|scratch|work|workspace|project|"
        r"projects|net|users|opt)(?:/|$)"
    ),
)

_DIRECT_STAGE_NAMES = {
    LOAD_STAGE,
    PREPROCESS_STAGE,
    SUPPORT_FEATURE_STAGE,
    PREDICTION_STAGE,
    METRICS_STAGE,
}
_STAGE_ALIASES = {
    "load_s": LOAD_STAGE,
    "setup_s": LOAD_STAGE,
    "conversion_s": PREPROCESS_STAGE,
    "mask_conversion_s": PREPROCESS_STAGE,
    "support_feature_construction_s": SUPPORT_FEATURE_STAGE,
    "attribution_s": PREDICTION_STAGE,
    "edge_pruning_s": PREDICTION_STAGE,
    "native_edge_pruning_s": PREDICTION_STAGE,
    "prediction_s": PREDICTION_STAGE,
    "evaluation_s": METRICS_STAGE,
    "native_evaluation_s": METRICS_STAGE,
    "metrics_s": METRICS_STAGE,
}


@dataclass(frozen=True)
class NativeSplit:
    """Repository and native MIB names for one requested split."""

    name: str
    native_name: str


@dataclass(frozen=True)
class NativeTimingRecord:
    """One validated runtime timing record from the external manifest."""

    task_id: str
    split: NativeSplit
    stages: Mapping[str, float]
    artifacts: Mapping[str, object]


@dataclass(frozen=True)
class MIBEdgePruningNormalizationConfig:
    """Configuration for native MIB Edge Pruning runtime normalization."""

    native_results_root: Path
    native_method_dir: str
    native_repo: Path
    task_ids: tuple[str, ...]
    splits: tuple[NativeSplit, ...]
    trust_native_pickle: bool


@dataclass(frozen=True)
class NativeCaseResult:
    """JSON-ready result for one native MIB task and split."""

    task_id: str
    model_name: str
    task_name: str
    split: str
    native_split: str
    metrics: Mapping[str, float]
    runtime_timing: Mapping[str, object]
    artifact: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": MIB_EDGE_PRUNING_RUNTIME_SCHEMA_VERSION,
            "method_id": METHOD_ID,
            "method_label": METHOD_LABEL,
            "benchmark": "mib",
            "task_id": self.task_id,
            "model_name": self.model_name,
            "task_name": self.task_name,
            "split": self.split,
            "native_split": self.native_split,
            "metrics": dict(self.metrics),
            "runtime_timing": dict(self.runtime_timing),
            "artifact": dict(self.artifact),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument("--native-results-root", required=True)
    parser.add_argument("--native-method-dir", required=True)
    parser.add_argument(
        "--native-repo",
        default="submodules/mib-circuit-track",
        help="MIB checkout that produced the outputs.",
    )
    parser.add_argument("--runtime-manifest", required=True)
    parser.add_argument("--task-id", dest="task_ids", action="append")
    parser.add_argument("--splits", default="val")
    parser.add_argument(
        "--absolute",
        action="store_true",
        help=(
            "Rejected. Faithful normalization combines CPR at abs-False with "
            "CMD at abs-True, so this flag cannot be honoured."
        ),
    )
    parser.add_argument(
        "--trust-native-pickle",
        action="store_true",
        help=(
            "Allow loading the selected result files, acknowledging that MIB's "
            "run_evaluation.py writes pickles."
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output", default="")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> MIBEdgePruningNormalizationConfig:
    """Build a validated normalization config from CLI arguments."""
    if not bool(args.trust_native_pickle):
        raise ValueError(
            "Native MIB evaluation outputs are pickle files. Re-run with "
            "--trust-native-pickle after verifying the selected artifact source."
        )
    if bool(args.absolute):
        raise ValueError(
            "--absolute is not a valid native MIB Edge Pruning runtime "
            "normalization mode. The benchmark-faithful artifact requires both "
            "abs-False and abs-True native evaluation pickles."
        )
    native_results_root = Path(args.native_results_root).resolve()
    if not native_results_root.is_dir():
        raise FileNotFoundError(
            f"Native results root does not exist: {native_results_root}"
        )
    native_method_dir = validate_native_method_dir(args.native_method_dir)
    native_repo = validate_native_mib_repo(Path(args.native_repo))
    splits = parse_splits(args.splits)
    task_ids = tuple(
        validate_native_edge_pruning_task_ids(
            canonical_mib_task_ids(
                task_ids=args.task_ids
                or default_native_edge_pruning_task_ids(list_quick_mib_task_ids()),
                benchmark_task_ids=list_mib_task_ids(),
                surface="Normalize native MIB Edge Pruning runtime",
            ),
            surface="Normalize native MIB Edge Pruning runtime",
        )
    )
    return validate_normalization_config(
        MIBEdgePruningNormalizationConfig(
            native_results_root=native_results_root,
            native_method_dir=native_method_dir,
            native_repo=native_repo,
            task_ids=task_ids,
            splits=splits,
            trust_native_pickle=True,
        )
    )


def validate_normalization_config(
    config: MIBEdgePruningNormalizationConfig,
) -> MIBEdgePruningNormalizationConfig:
    """Return a normalized config for CLI and programmatic callers."""
    if not config.trust_native_pickle:
        raise ValueError("Native pickle loading requires trust_native_pickle=True.")
    if not config.native_results_root.is_dir():
        raise FileNotFoundError(
            f"Native results root does not exist: {config.native_results_root}"
        )
    native_method_dir = validate_native_method_dir(config.native_method_dir)
    native_repo = validate_native_mib_repo(config.native_repo)
    task_ids = tuple(
        validate_native_edge_pruning_task_ids(
            canonical_mib_task_ids(
                task_ids=config.task_ids,
                benchmark_task_ids=list_mib_task_ids(),
                surface="Normalize native MIB Edge Pruning runtime",
            ),
            surface="Normalize native MIB Edge Pruning runtime",
        )
    )
    splits = parse_splits(
        [str(getattr(split, "name", split)) for split in config.splits]
    )
    validate_canonical_mib_evaluation_splits(
        tuple(split.name for split in splits)
    )
    return MIBEdgePruningNormalizationConfig(
        native_results_root=config.native_results_root.resolve(),
        native_method_dir=native_method_dir,
        native_repo=native_repo,
        task_ids=task_ids,
        splits=splits,
        trust_native_pickle=True,
    )


def validate_native_method_dir(raw_value: str) -> str:
    """Return a safe native method directory label."""
    value = str(raw_value).strip()
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or ":" in value
        or not _SAFE_NATIVE_LABEL.fullmatch(value)
    ):
        raise ValueError(
            "--native-method-dir must be one safe directory label, not a path."
        )
    return value


def validate_native_mib_repo(native_repo: Path) -> Path:
    """Require the native MIB scripts this normalizer claims to consume."""
    native_repo = native_repo.resolve()
    missing = [
        relative_path
        for relative_path in NATIVE_REPO_REQUIRED_FILES
        if not (native_repo / relative_path).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Native MIB checkout is missing required scripts: "
            f"{missing}. Initialize submodules or point --native-repo at the "
            "checkout used to produce the native outputs."
        )
    return native_repo


def parse_splits(raw_splits: str | Sequence[str]) -> tuple[NativeSplit, ...]:
    """Return ordered unique split names with native MIB aliases."""
    if isinstance(raw_splits, str):
        raw_items = raw_splits.split(",")
    else:
        raw_items = list(raw_splits)
    splits: list[NativeSplit] = []
    seen: set[str] = set()
    for raw_item in raw_items:
        item = str(raw_item).strip()
        if not item:
            continue
        split = _normalize_split(item)
        if split.name in seen:
            continue
        seen.add(split.name)
        splits.append(split)
    if not splits:
        raise ValueError("At least one MIB split must be requested.")
    return tuple(splits)


def load_runtime_manifest(path: Path) -> Mapping[str, object]:
    """Load a JSON timing manifest."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected a JSON object in runtime manifest {path}.")
    return payload


def normalize_timing_manifest(
    payload: Mapping[str, object],
    *,
    task_ids: Sequence[str],
    splits: Sequence[NativeSplit],
    native_method_dir: str,
) -> dict[str, dict[str, dict[str, object]]]:
    """Normalize external timing records into RuntimeTimingRecorder payloads."""
    records = _normalize_timing_manifest_records(
        payload,
        task_ids=task_ids,
        splits=splits,
        native_method_dir=native_method_dir,
    )
    return {
        task_id: {
            split_name: _timing_payload(record)
            for split_name, record in split_records.items()
        }
        for task_id, split_records in records.items()
    }


def _normalize_timing_manifest_records(
    payload: Mapping[str, object],
    *,
    task_ids: Sequence[str],
    splits: Sequence[NativeSplit],
    native_method_dir: str,
) -> dict[str, dict[str, NativeTimingRecord]]:
    """Normalize external timing records and keep artifact identities."""
    _validate_timing_manifest_identity(
        payload,
        native_method_dir=native_method_dir,
    )
    expected_pairs = {
        (str(task_id), split.name)
        for task_id in task_ids
        for split in splits
    }
    records = _manifest_records(payload)
    observed_pairs: set[tuple[str, str]] = set()
    timings: dict[str, dict[str, NativeTimingRecord]] = {}
    split_by_name = {split.name: split for split in splits}
    for raw_record in records:
        record = _normalize_timing_record(
            raw_record,
            split_by_name=split_by_name,
            native_method_dir=native_method_dir,
        )
        pair = (record.task_id, record.split.name)
        if pair not in expected_pairs:
            raise ValueError(
                "Runtime manifest contains an unexpected task/split record: "
                f"{pair}."
            )
        if pair in observed_pairs:
            raise ValueError(f"Runtime manifest contains duplicate record: {pair}.")
        observed_pairs.add(pair)
        timings.setdefault(record.task_id, {})[record.split.name] = record
    missing = sorted(expected_pairs - observed_pairs)
    if missing:
        raise ValueError(f"Runtime manifest is missing task/split timings: {missing}.")
    return timings


def load_native_case_result(
    config: MIBEdgePruningNormalizationConfig,
    *,
    task_id: str,
    split: NativeSplit,
    runtime_timing: Mapping[str, object],
    manifest_artifacts: Mapping[str, object],
) -> NativeCaseResult:
    """Load one native result pickle and return a normalized case result."""
    config = validate_normalization_config(config)
    result_path = native_result_path(
        config.native_results_root,
        native_method_dir=config.native_method_dir,
        task_id=task_id,
        split=split,
        absolute=False,
    )
    absolute_result_path = native_result_path(
        config.native_results_root,
        native_method_dir=config.native_method_dir,
        task_id=task_id,
        split=split,
        absolute=True,
    )
    relative_identity = _native_result_identity(result_path)
    absolute_identity = _native_result_identity(absolute_result_path)
    _require_manifest_result_identity_matches(
        manifest_artifacts,
        mode="relative",
        observed=relative_identity,
    )
    _require_manifest_result_identity_matches(
        manifest_artifacts,
        mode="absolute",
        observed=absolute_identity,
    )
    relative_payload = _load_native_pickle_mapping(result_path)
    absolute_payload = _load_native_pickle_mapping(absolute_result_path)
    model_name, task_name = parse_task_id(task_id)
    return NativeCaseResult(
        task_id=task_id,
        model_name=model_name,
        task_name=task_name,
        split=split.name,
        native_split=split.native_name,
        metrics=native_metrics_from_payloads(
            relative_payload,
            absolute_payload,
            task_id=task_id,
        ),
        runtime_timing=runtime_timing,
        artifact={
            "format": NATIVE_RESULT_FORMAT,
            "native_method_dir": config.native_method_dir,
            "result_files": {
                "relative": relative_identity,
                "absolute": absolute_identity,
            },
        },
    )


def _load_native_pickle_mapping(path: Path) -> Mapping[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing native MIB result pickle: {path}")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected a mapping payload in native result {path}.")
    return payload


def native_result_path(
    native_results_root: Path,
    *,
    native_method_dir: str,
    task_id: str,
    split: NativeSplit,
    absolute: bool,
) -> Path:
    """Return the expected native MIB run_evaluation.py pickle path."""
    model_name, task_name = parse_task_id(task_id)
    task_label = task_name.replace("_", "-")
    filename = (
        f"{task_label}_{model_name}_{split.native_name}_abs-{bool(absolute)}.pkl"
    )
    return native_results_root / native_method_dir / filename


def native_metrics_from_payloads(
    relative_payload: Mapping[str, object],
    absolute_payload: Mapping[str, object],
    *,
    task_id: str,
) -> dict[str, float]:
    """Return benchmark-faithful CPR and CMD from native MIB evaluation pickles."""
    model_name, _task_name = parse_task_id(task_id)
    if model_name == "interpbench":
        raise ValueError(
            "Native MIB Edge Pruning normalization does not support "
            "interpbench_ioi. The upstream InterpBench evaluation path reports "
            "reference-graph ROC rather than candidate Edge Pruning performance."
        )
    _validate_behavior_metric_payload(relative_payload, label="relative")
    _validate_behavior_metric_payload(absolute_payload, label="absolute")
    metrics: dict[str, float] = {}
    metrics["cpr"] = _finite_float(relative_payload["area_under"], "relative.area_under")
    metrics["cmd"] = _finite_float(absolute_payload["area_from_1"], "absolute.area_from_1")
    metrics["cmd_minus_cpr"] = float(metrics["cmd"] - metrics["cpr"])
    return dict(sorted(metrics.items()))


def _validate_behavior_metric_payload(
    payload: Mapping[str, object],
    *,
    label: str,
) -> None:
    if "FPR" in payload or "TPR" in payload:
        raise ValueError(
            f"Native {label} behavior-task MIB result payload must use CMD/CPR "
            "fields, not ROC fields."
        )
    required_fields = ("area_under", "area_from_1", "average")
    missing = [field for field in required_fields if field not in payload]
    if missing:
        raise ValueError(
            f"Native {label} behavior-task MIB result payload is missing "
            f"required metric fields: {missing}."
        )


def build_payload(
    config: MIBEdgePruningNormalizationConfig,
    *,
    runtime_manifest: Mapping[str, object],
    runtime_manifest_path: Path | None = None,
    source_checkout: Mapping[str, object] | None = None,
    environment: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build the path-safe native MIB runtime artifact."""
    config = validate_normalization_config(config)
    runtime_protocol = _validated_runtime_protocol(runtime_manifest)
    timing_records = _normalize_timing_manifest_records(
        runtime_manifest,
        task_ids=config.task_ids,
        splits=config.splits,
        native_method_dir=config.native_method_dir,
    )
    runtime_timings = {
        task_id: {
            split_name: _timing_payload(record)
            for split_name, record in split_records.items()
        }
        for task_id, split_records in timing_records.items()
    }
    case_results: list[NativeCaseResult] = []
    for task_id in config.task_ids:
        for split in config.splits:
            timing_record = timing_records[task_id][split.name]
            case_results.append(
                load_native_case_result(
                    config,
                    task_id=task_id,
                    split=split,
                    runtime_timing=runtime_timings[task_id][split.name],
                    manifest_artifacts=timing_record.artifacts,
                )
            )
    cases = [case_result.to_dict() for case_result in case_results]
    results: dict[str, dict[str, dict[str, float]]] = {}
    for case_result in case_results:
        validate_mib_reported_metrics(
            case_result.metrics,
            surface=f"Native MIB Edge Pruning {case_result.task_id}/{case_result.split}",
        )
        results.setdefault(case_result.task_id, {})[case_result.split] = dict(
            case_result.metrics
        )
    runtime_summary = summarize_runtime_timings(
        runtime_timings,
        case_ids=config.task_ids,
        split_names=[split.name for split in config.splits],
    )
    benchmark_task_ids = list_mib_task_ids()
    full_benchmark = (
        sorted(config.task_ids) == sorted(benchmark_task_ids)
        and len(config.task_ids) == len(benchmark_task_ids)
    )
    normalizer_source_checkout = dict(
        source_checkout
        if source_checkout is not None
        else build_source_checkout_provenance()
    )
    payload = {
        "schema_version": MIB_EDGE_PRUNING_RUNTIME_SCHEMA_VERSION,
        "benchmark": "mib",
        "benchmark_scope": "benchmark" if full_benchmark else "partial_non_benchmark",
        "is_full_benchmark_eval": full_benchmark,
        "is_partial_non_benchmark": not full_benchmark,
        "benchmark_task_ids": benchmark_task_ids,
        "expected_task_ids": list(config.task_ids),
        "completed_task_ids": list(config.task_ids),
        "missing_task_ids": [],
        "invalid_task_ids": [],
        "num_expected_tasks": len(config.task_ids),
        "num_completed_tasks": len(config.task_ids),
        "num_invalid_tasks": 0,
        "is_complete": True,
        "method_id": METHOD_ID,
        "method_label": METHOD_LABEL,
        "native_result_format": NATIVE_RESULT_FORMAT,
        "native_method_dir": config.native_method_dir,
        "task_ids": list(config.task_ids),
        "splits": [split.name for split in config.splits],
        "native_split_names": {
            split.name: split.native_name for split in config.splits
        },
        "native_metric_absolute_modes": list(NATIVE_METRIC_ABSOLUTE_MODES),
        "metric_roles": {
            "primary": list(MIB_PRIMARY_METRICS),
            "secondary": list(MIB_SECONDARY_METRICS),
        },
        "cases": cases,
        "results": results,
        "runtime_timings": runtime_timings,
        "runtime_summary": runtime_summary,
        "runtime_protocol": runtime_protocol,
        "runtime_manifest_identity": runtime_manifest_identity(
            runtime_manifest,
            path=runtime_manifest_path,
        ),
        "native_repo_identity": native_repo_identity(config.native_repo),
        "normalization_environment": dict(
            environment
            if environment is not None
            else runtime_environment_metadata(
                extra={
                    "method_id": METHOD_ID,
                    "benchmark": "mib",
                    "normalizer_schema_version": (
                        MIB_EDGE_PRUNING_RUNTIME_SCHEMA_VERSION
                    ),
                }
            )
        ),
        "source_checkout_role": "normalizer_repo",
        "source_checkout": normalizer_source_checkout,
    }
    _assert_path_free_payload(payload, context="$")
    return payload


def render_markdown(payload: Mapping[str, object]) -> str:
    """Render a compact native MIB runtime summary."""
    lines = [
        "# MIB Native Edge Pruning Runtime",
        "",
        "| Task | Split | AUROC | CPR | CMD | CMD-CPR | Runtime (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    runtime_timings = payload.get("runtime_timings", {})
    assert isinstance(runtime_timings, Mapping)
    for case_payload in payload.get("cases", []):
        assert isinstance(case_payload, Mapping)
        task_id = str(case_payload["task_id"])
        split = str(case_payload["split"])
        metrics = case_payload.get("metrics", {})
        assert isinstance(metrics, Mapping)
        timing = runtime_timings.get(task_id, {})
        split_timing = timing.get(split, {}) if isinstance(timing, Mapping) else {}
        total_s = (
            float(split_timing.get("total_s", 0.0))
            if isinstance(split_timing, Mapping)
            else 0.0
        )
        lines.append(
            "| "
            f"{task_id} | "
            f"{split} | "
            f"{_format_metric(metrics.get('auroc'))} | "
            f"{_format_metric(metrics.get('cpr'))} | "
            f"{_format_metric(metrics.get('cmd'))} | "
            f"{_format_metric(metrics.get('cmd_minus_cpr'))} | "
            f"{total_s:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    runtime_manifest_path = Path(args.runtime_manifest)
    runtime_manifest = load_runtime_manifest(runtime_manifest_path)
    payload = build_payload(
        config,
        runtime_manifest=runtime_manifest,
        runtime_manifest_path=runtime_manifest_path,
    )
    atomic_write_json(args.output, payload, sort_keys=True)
    if args.markdown_output:
        markdown_path = Path(args.markdown_output)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown(payload), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _normalize_split(raw_split: str) -> NativeSplit:
    split = str(raw_split).strip()
    if split in {"val", "validation"}:
        return NativeSplit(name="val", native_name="validation")
    if split in {"test", "train"}:
        return NativeSplit(name=split, native_name=split)
    raise ValueError(
        f"Unsupported MIB split {raw_split!r}. Use train, val, validation, or test."
    )


def default_native_edge_pruning_task_ids(
    quick_task_ids: Sequence[str] | None = None,
) -> list[str]:
    """Return quick-MIB task IDs supported by native Edge Pruning scripts."""
    candidate_task_ids = (
        list_quick_mib_task_ids() if quick_task_ids is None else list(quick_task_ids)
    )
    return [
        task_id
        for task_id in candidate_task_ids
        if parse_task_id(task_id)[0] in NATIVE_EDGE_PRUNING_SUPPORTED_MODELS
    ]


def validate_native_edge_pruning_task_ids(
    task_ids: Sequence[str],
    *,
    surface: str,
) -> list[str]:
    """Return task IDs after checking native Edge Pruning model support."""
    unsupported = [
        task_id
        for task_id in task_ids
        if parse_task_id(task_id)[0] not in NATIVE_EDGE_PRUNING_SUPPORTED_MODELS
    ]
    if unsupported:
        supported = ", ".join(NATIVE_EDGE_PRUNING_SUPPORTED_MODELS)
        raise ValueError(
            f"{surface} cannot use the requested MIB task IDs {unsupported}. "
            "The upstream native Edge Pruning scripts support only models: "
            f"{supported}."
        )
    return list(task_ids)


def _manifest_records(payload: Mapping[str, object]) -> list[Mapping[str, object]]:
    records = payload.get("records")
    if isinstance(records, list):
        normalized: list[Mapping[str, object]] = []
        for record in records:
            if not isinstance(record, Mapping):
                raise TypeError("Runtime manifest records must be JSON objects.")
            normalized.append(record)
        return normalized
    raise ValueError("Runtime manifest must contain a list field named 'records'.")


def _validate_timing_manifest_identity(
    payload: Mapping[str, object],
    *,
    native_method_dir: str,
) -> None:
    expected = {
        "schema_version": TIMING_MANIFEST_SCHEMA_VERSION,
        "method_id": METHOD_ID,
        "benchmark": "mib",
        "native_method_dir": native_method_dir,
        "timing_scope": TIMING_MANIFEST_SCOPE,
        "native_metric_absolute_modes": list(NATIVE_METRIC_ABSOLUTE_MODES),
        "native_dependency": {
            "repository": NATIVE_MIB_REPOSITORY,
            "git_commit": EXPECTED_NATIVE_MIB_COMMIT,
            "run_ep_sha256": EXPECTED_RUN_EP_SHA256,
        },
        "native_discovery_adapter": DISCOVERY_ADAPTER_ID,
    }
    for key, expected_value in expected.items():
        if payload.get(key) != expected_value:
            raise ValueError(
                "Runtime manifest identity does not match native MIB Edge "
                f"Pruning normalization contract: key={key} "
                f"expected={expected_value!r} observed={payload.get(key)!r}."
            )


def _normalize_timing_record(
    record: Mapping[str, object],
    *,
    split_by_name: Mapping[str, NativeSplit],
    native_method_dir: str,
) -> NativeTimingRecord:
    _validate_timing_record_identity(
        record,
        native_method_dir=native_method_dir,
    )
    status = str(record.get("status", "")).strip()
    if status != "success":
        raise ValueError(
            "Runtime manifest records must carry status='success' so failed "
            "native MIB runs cannot be normalized."
        )
    task_id = str(record.get("task_id", "")).strip()
    if not task_id:
        raise ValueError("Runtime manifest record is missing task_id.")
    split = _normalize_split(str(record.get("split", "")))
    if split.name not in split_by_name:
        raise ValueError(
            "Runtime manifest record uses a split outside the requested scope: "
            f"{split.name!r}."
        )
    stages = _record_stage_seconds(record)
    return NativeTimingRecord(
        task_id=task_id,
        split=split_by_name[split.name],
        stages=stages,
        artifacts=_normalize_record_artifacts(record),
    )


def _validate_timing_record_identity(
    record: Mapping[str, object],
    *,
    native_method_dir: str,
) -> None:
    expected = {
        "method_id": METHOD_ID,
        "benchmark": "mib",
        "native_method_dir": native_method_dir,
        "timing_scope": TIMING_RECORD_SCOPE,
        "native_metric_absolute_modes": list(NATIVE_METRIC_ABSOLUTE_MODES),
        "native_dependency_commit": EXPECTED_NATIVE_MIB_COMMIT,
        "native_discovery_adapter": DISCOVERY_ADAPTER_ID,
        "native_run_ep_sha256": EXPECTED_RUN_EP_SHA256,
    }
    for key, expected_value in expected.items():
        if record.get(key) != expected_value:
            raise ValueError(
                "Runtime manifest record identity does not match native MIB "
                f"Edge Pruning normalization contract: key={key} "
                f"expected={expected_value!r} observed={record.get(key)!r}."
            )


def _record_stage_seconds(record: Mapping[str, object]) -> dict[str, float]:
    raw_stages = record.get("stages")
    if isinstance(raw_stages, Mapping):
        return _normalize_stage_mapping(raw_stages)
    runtime_timing = record.get("runtime_timing")
    if isinstance(runtime_timing, Mapping):
        nested_stages = runtime_timing.get("stages")
        if not isinstance(nested_stages, Mapping):
            raise ValueError("runtime_timing records must contain stages.")
        return _normalize_stage_mapping(nested_stages)
    aliased: dict[str, float] = {}
    for raw_key, stage_name in _STAGE_ALIASES.items():
        if raw_key not in record:
            continue
        aliased[stage_name] = aliased.get(stage_name, 0.0) + _finite_float(
            record[raw_key],
            raw_key,
        )
    if not aliased:
        raise ValueError(
            "Runtime manifest records must provide stages, runtime_timing.stages, "
            "or recognized stage aliases."
        )
    return dict(sorted(aliased.items()))


def _normalize_stage_mapping(stages: Mapping[object, object]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for raw_key, raw_value in stages.items():
        key = str(raw_key)
        stage_name = _STAGE_ALIASES.get(key, key)
        if stage_name not in _DIRECT_STAGE_NAMES:
            raise ValueError(f"Unsupported runtime stage name {key!r}.")
        normalized[stage_name] = normalized.get(stage_name, 0.0) + _finite_float(
            raw_value,
            key,
        )
    if not normalized:
        raise ValueError("Runtime stage mapping must not be empty.")
    return dict(sorted(normalized.items()))


def _normalize_record_artifacts(record: Mapping[str, object]) -> Mapping[str, object]:
    artifacts = record.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError(
            "Runtime manifest records must carry artifact identities for native "
            "result pickles."
        )
    result_files = artifacts.get("result_files")
    if not isinstance(result_files, Mapping):
        raise ValueError("Runtime manifest record artifacts must contain result_files.")
    for mode in ("relative", "absolute"):
        identity = result_files.get(mode)
        if not isinstance(identity, Mapping):
            raise ValueError(
                "Runtime manifest record artifacts must contain relative and "
                "absolute result file identities."
            )
        _validate_manifest_file_identity(
            identity,
            context=f"artifacts.result_files.{mode}",
        )
    return artifacts


def _validate_manifest_file_identity(
    identity: Mapping[str, object],
    *,
    context: str,
) -> None:
    filename = identity.get("filename")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(f"Runtime manifest {context} is missing filename.")
    validate_native_method_dir(filename)
    sha256 = identity.get("sha256")
    if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError(f"Runtime manifest {context} is missing a sha256 digest.")
    num_bytes = identity.get("num_bytes")
    if not isinstance(num_bytes, int) or num_bytes < 0:
        raise ValueError(f"Runtime manifest {context} is missing num_bytes.")


def _native_result_identity(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing native MIB result pickle: {path}")
    return {
        "filename": path.name,
        "sha256": sha256_file(path),
        "num_bytes": int(path.stat().st_size),
    }


def _require_manifest_result_identity_matches(
    manifest_artifacts: Mapping[str, object],
    *,
    mode: str,
    observed: Mapping[str, object],
) -> None:
    result_files = manifest_artifacts.get("result_files")
    if not isinstance(result_files, Mapping):
        raise ValueError("Runtime manifest record artifacts must contain result_files.")
    expected = result_files.get(mode)
    if not isinstance(expected, Mapping):
        raise ValueError(f"Runtime manifest is missing {mode} result file identity.")
    _validate_manifest_file_identity(
        expected,
        context=f"artifacts.result_files.{mode}",
    )
    comparable_expected = {
        "filename": expected.get("filename"),
        "sha256": expected.get("sha256"),
        "num_bytes": expected.get("num_bytes"),
    }
    if comparable_expected != dict(observed):
        raise ValueError(
            "Native result file identity does not match the runtime manifest "
            f"for {mode}: expected={comparable_expected!r} observed={dict(observed)!r}."
        )


def _timing_payload(record: NativeTimingRecord) -> dict[str, object]:
    metadata = {
        "method_id": METHOD_ID,
        "method_label": METHOD_LABEL,
        "benchmark": "mib",
        "task_id": record.task_id,
        "split": record.split.name,
        "native_split": record.split.native_name,
        "stage_scope": "native_mib_edge_pruning_case",
        "metric_source": NATIVE_RESULT_FORMAT,
    }
    recorder = RuntimeTimingRecorder(metadata=metadata)
    for stage_name, elapsed_s in sorted(record.stages.items()):
        recorder.add(stage_name, elapsed_s)
    payload = recorder.to_dict()
    if payload["schema_version"] != RUNTIME_TIMING_SCHEMA_VERSION:
        raise RuntimeError("Unexpected runtime timing schema version.")
    return payload


def _finite_float(value: object, field_name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric.") from exc
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative.")
    return result


def runtime_manifest_identity(
    payload: Mapping[str, object],
    *,
    path: Path | None = None,
) -> dict[str, object]:
    """Return path-safe identity metadata for the external timing manifest."""
    stable_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    identity: dict[str, object] = {
        "schema_version": 1,
        "stable_json_sha256": hashlib.sha256(stable_json).hexdigest(),
        "manifest_schema_version": payload.get("schema_version"),
        "method_id": payload.get("method_id"),
        "benchmark": payload.get("benchmark"),
        "native_method_dir": payload.get("native_method_dir"),
        "native_metric_absolute_modes": payload.get("native_metric_absolute_modes"),
        "native_dependency": payload.get("native_dependency"),
        "native_discovery_adapter": payload.get("native_discovery_adapter"),
        "timing_scope": payload.get("timing_scope"),
    }
    if path is not None:
        identity["filename"] = path.name
        identity["file_sha256"] = sha256_file(path)
        identity["num_bytes"] = int(path.stat().st_size)
    return identity


def native_repo_identity(native_repo: Path) -> dict[str, object]:
    """Return path-safe identity metadata for the native MIB checkout."""
    return {
        "schema_version": 1,
        "required_file_sha256": {
            relative_path: sha256_file(native_repo / relative_path)
            for relative_path in NATIVE_REPO_REQUIRED_FILES
        },
    }


def _assert_path_free_payload(value: object, *, context: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_path_free_payload(str(key), context=f"{context}.<key>")
            _assert_path_free_payload(item, context=f"{context}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_path_free_payload(item, context=f"{context}[{index}]")
        return
    if isinstance(value, str) and any(
        pattern.search(value) for pattern in _ABSOLUTE_PATH_PATTERNS
    ):
        raise ValueError(
            "Native MIB runtime payload contains an absolute path-like string "
            f"at {context}: {value!r}."
        )


def _validated_runtime_protocol(payload: Mapping[str, object]) -> dict[str, object]:
    protocol = payload.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError("Runtime manifest is missing required protocol metadata.")
    missing = [
        field for field in REQUIRED_RUNTIME_PROTOCOL_FIELDS if field not in protocol
    ]
    if missing:
        raise ValueError(
            "Runtime manifest protocol metadata is missing required fields: "
            f"{missing}."
        )
    modes = protocol.get("native_metrics_absolute_modes")
    if modes != list(NATIVE_METRIC_ABSOLUTE_MODES):
        raise ValueError(
            "Runtime manifest protocol native_metrics_absolute_modes must be "
            f"{list(NATIVE_METRIC_ABSOLUTE_MODES)}."
        )
    expected_fields = {
        "comparison_target_prediction_support_scope": (
            MIB_CANONICAL_SUPPORT_DEFINITION
        ),
        "comparison_target_prediction_support_size": (
            MIB_CIRCUIT_DISCOVERY_BUDGET
        ),
        "comparison_target_metrics_query_scope": (
            "full_filtered_validation_query_behavior"
        ),
        "native_prediction_example_scope": (
            "first_min_100_filtered_train_examples_only"
        ),
        "native_prediction_num_examples": MIB_CIRCUIT_DISCOVERY_BUDGET,
        "native_discovery_internal_evaluation_split": DISCOVERY_SPLIT,
        "native_discovery_internal_cmd_cpr_split": DISCOVERY_SPLIT,
        "native_discovery_internal_num_examples": MIB_CIRCUIT_DISCOVERY_BUDGET,
        "native_discovery_adapter": DISCOVERY_ADAPTER_ID,
        "native_dependency_commit": EXPECTED_NATIVE_MIB_COMMIT,
        "native_run_ep_sha256": EXPECTED_RUN_EP_SHA256,
        "native_metrics_split_names": ["val"],
        "native_metrics_num_examples": "full",
        "native_supported_models": list(NATIVE_EDGE_PRUNING_SUPPORTED_MODELS),
    }
    for key, expected in expected_fields.items():
        if type(protocol.get(key)) is not type(expected) or protocol.get(key) != expected:
            raise ValueError(
                f"Runtime manifest protocol {key} must be {expected!r} for the "
                "organizer-native MIB protocol."
            )
    expected_boolean_fields = {
        "native_prediction_support_split_exact": True,
        "native_metrics_filter_excludes_support_exact": True,
        "native_evaluation_device_cli_exact": False,
    }
    for key, expected in expected_boolean_fields.items():
        if protocol.get(key) is not expected:
            raise ValueError(
                f"Runtime manifest protocol {key} must be {expected!r} for the native "
                "MIB Edge Pruning adapter."
            )
    native_api_limitation = protocol.get("native_api_limitation")
    if not isinstance(native_api_limitation, str) or not native_api_limitation.strip():
        raise ValueError(
            "Runtime manifest protocol native_api_limitation must be a non-empty "
            "string."
        )
    return dict(protocol)


def _format_metric(value: object) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "-"


if __name__ == "__main__":
    main()
