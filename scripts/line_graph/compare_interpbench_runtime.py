"""Compare the learned predictor's InterpBench runtime artifacts against the baselines'."""

from __future__ import annotations

import argparse
from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Mapping, Sequence

from mi.evaluation.runtime_timing import (
    RUNTIME_TIMING_SCHEMA_VERSION,
    runtime_timing_summary_delta,
    runtime_timing_total,
    summarize_runtime_timings,
)
from mi.evaluation.interpbench_runtime_contract import (
    DEFAULT_INTERPBENCH_EVAL_CONTRACT,
    OFFICIAL_BASELINE_METHOD_LABELS,
    OFFICIAL_BASELINE_REPORTED_VARIANTS,
    OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION,
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
    OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION,
    OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY,
    OFFICIAL_INTERPBENCH_MODEL_FILES,
    OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
    OFFICIAL_INTERPBENCH_MODEL_REVISION,
    OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE,
    OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_PACKAGES,
    OFFICIAL_RUNNER_CLASS_BY_METHOD,
    OFFICIAL_RUNNER_CONFIG_CLASS_BY_METHOD,
    require_clean_official_source_checkout,
)
from mi.file_io import sha256_file
from mi.file_io import atomic_write_json


COMPARE_INTERPBENCH_RUNTIME_SCHEMA_VERSION = 3
_CONFUSION_SET_FIELDS = (
    "true_positive",
    "false_positive",
    "false_negative",
    "true_negative",
)
_LOCAL_SUPPORT_CONTRACT_FIELDS = {
    "support_set_scope",
    "support_example_count",
    "support_chunking_semantics",
}
_OFFICIAL_ARTIFACT_FIELDS = {
    "schema_version",
    "artifact_kind",
    "benchmark",
    "official_runner_contract",
    "methods",
    "method_labels",
    "case_ids",
    "eval_contract",
    "config",
    "environment",
    "source_checkout",
    "cases",
    "runtime_timings_by_method",
    "runtime_summary_by_method",
}
_OFFICIAL_CONFIG_FIELDS = {
    "example_count",
    "official_data_size",
    "seed",
    "seed_scope",
    "device",
    "runner_output_root",
    "model_cache_dir",
    "threshold",
    "integrated_grad_steps",
    "sp_epochs",
    "sp_learning_rate",
    "sp_regularization",
}
_OFFICIAL_EVAL_CONTRACT_FIELDS = {
    "evaluation_stage",
    "split_aliases",
    "benchmark_case_ids",
    "requested_case_ids",
    "availability_dependent",
    "benchmark_scope",
    "is_full_benchmark_eval",
    "is_partial_non_benchmark",
    "interpbench_eval_contract_name",
    "interpbench_eval_contract_version",
    "interpbench_eval_contract_scope",
    "interpbench_eval_contract_kind",
    "interpbench_eval_contract_case_ids",
    "interpbench_structural_holdout_case_ids",
}
_RUNTIME_ENVIRONMENT_FIELDS = {
    "schema_version",
    "hostname",
    "platform",
    "python_version",
    "torch_version",
    "cuda_available",
    "cuda_device_count",
    "cuda_version",
    "cudnn_version",
    "requested_device",
    "cuda_visible_devices",
    "slurm_job_id",
    "slurm_array_job_id",
    "slurm_array_task_id",
    "cache_env_keys_present",
    "cuda_devices",
}


@dataclass(frozen=True)
class RuntimeArtifactSpec:
    """One loaded runtime artifact with a display label."""

    path: Path
    label: str
    payload: Mapping[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the learned predictor's InterpBench runtime artifacts "
            "against the baselines' on the cases both cover."
        )
    )
    parser.add_argument("--line-graph-eval", action="append", default=[])
    parser.add_argument("--line-graph-label", action="append", default=[])
    parser.add_argument("--baseline-runtime", action="append", default=[])
    parser.add_argument("--baseline-label", action="append", default=[])
    parser.add_argument("--reference-label", type=str, default="")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--markdown-output", type=str, default="")
    return parser.parse_args()


def load_artifact_specs(
    paths: Sequence[str],
    labels: Sequence[str],
    *,
    default_prefix: str,
) -> list[RuntimeArtifactSpec]:
    """Load JSON runtime artifacts and assign stable labels."""
    if len(labels) > len(paths):
        raise ValueError(f"Too many labels supplied for {default_prefix} artifacts.")
    specs: list[RuntimeArtifactSpec] = []
    for index, raw_path in enumerate(paths):
        path = Path(raw_path)
        label = labels[index] if index < len(labels) else f"{default_prefix}_{index + 1}"
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, Mapping):
            raise TypeError(f"Expected a JSON object in {path}.")
        specs.append(RuntimeArtifactSpec(path=path, label=str(label), payload=payload))
    return specs


def build_comparison(
    *,
    line_graph_specs: Sequence[RuntimeArtifactSpec],
    baseline_specs: Sequence[RuntimeArtifactSpec],
    reference_label: str = "",
) -> dict[str, object]:
    """Build a normalized runtime comparison payload."""
    entries: list[dict[str, object]] = []
    for spec in line_graph_specs:
        entries.append(_line_graph_entry(spec))
    for spec in baseline_specs:
        entries.extend(_baseline_entries(spec))
    if not entries:
        raise ValueError("At least one runtime artifact is required.")
    benchmarks = {str(entry["benchmark"]) for entry in entries}
    if benchmarks != {"interpbench"}:
        raise ValueError(f"Expected only InterpBench artifacts, got {sorted(benchmarks)}.")
    contract_signatures = {
        json.dumps(entry["interpbench_eval_contract"], sort_keys=True)
        for entry in entries
    }
    if len(contract_signatures) != 1:
        raise ValueError("Runtime artifacts must use the same InterpBench eval contract.")
    semantic_split_signatures = {
        json.dumps(entry["semantic_split_names"], sort_keys=True)
        for entry in entries
    }
    if len(semantic_split_signatures) != 1:
        raise ValueError("Runtime artifacts must use the same semantic split scope.")
    example_counts = {
        int(entry["example_count"])
        for entry in entries
        if entry.get("example_count") is not None
    }
    if len(example_counts) > 1:
        raise ValueError(
            "Runtime artifacts must declare the same base example count; native "
            "baseline sampling differences remain method-specific. "
            f"Got {sorted(example_counts)}."
        )
    common_case_ids = _common_case_ids(entries)
    if not common_case_ids:
        raise ValueError("Runtime artifacts share no common case IDs.")
    _require_consistent_baseline_model_artifacts(
        entries,
        case_ids=common_case_ids,
    )
    for entry in entries:
        _require_complete_timing_coverage(
            entry,
            case_ids=common_case_ids,
        )
    by_label = {str(entry["label"]): entry for entry in entries}
    if len(by_label) != len(entries):
        raise ValueError("Runtime comparison labels must be unique.")
    resolved_reference = reference_label or str(entries[0]["label"])
    if resolved_reference not in by_label:
        raise ValueError(f"Unknown reference label {resolved_reference!r}.")
    for entry in entries:
        entry["runtime_summary_on_common_cases"] = _entry_runtime_summary(
            entry,
            case_ids=common_case_ids,
        )
    reference_summary = by_label[resolved_reference]["runtime_summary_on_common_cases"]
    deltas = {
        str(entry["label"]): runtime_timing_summary_delta(
            entry["runtime_summary_on_common_cases"],
            reference_summary,
        )
        for entry in entries
        if str(entry["label"]) != resolved_reference
    }
    comparison = {
        "schema_version": COMPARE_INTERPBENCH_RUNTIME_SCHEMA_VERSION,
        "benchmark": "interpbench",
        "reference_label": resolved_reference,
        "common_case_ids": common_case_ids,
        "example_count": next(iter(example_counts)) if example_counts else None,
        "interpbench_eval_contract": entries[0]["interpbench_eval_contract"],
        "semantic_split_names": entries[0]["semantic_split_names"],
        "checkpoint_load_statuses": {
            str(entry["label"]): str(entry["checkpoint_load_status"])
            for entry in entries
        },
        "entries": entries,
        "runtime_deltas_vs_reference": deltas,
    }
    _assert_path_free_payload(comparison, context="$")
    return comparison


def _require_consistent_baseline_model_artifacts(
    entries: Sequence[Mapping[str, object]],
    *,
    case_ids: Sequence[str],
) -> None:
    """Require separate baseline artifacts to identify identical pinned files."""
    baseline_entries = [
        entry for entry in entries if entry.get("method_family") == "Baseline"
    ]
    for case_id in case_ids:
        expected_identity: Mapping[str, object] | None = None
        for entry in baseline_entries:
            artifacts_by_case = entry.get("model_artifacts_by_case")
            if not isinstance(artifacts_by_case, Mapping):
                raise ValueError(
                    "Runtime comparison baseline entry lacks pinned model artifacts."
                )
            identity = artifacts_by_case.get(case_id)
            if not isinstance(identity, Mapping):
                raise ValueError(
                    f"Runtime comparison baseline entry lacks pinned model artifacts "
                    f"for common case {case_id!r}."
                )
            if expected_identity is None:
                expected_identity = identity
            elif dict(identity) != dict(expected_identity):
                raise ValueError(
                    "Runtime comparison uses inconsistent pinned model artifacts "
                    f"across baseline entries for case {case_id!r}."
                )


def render_markdown(payload: Mapping[str, object]) -> str:
    """Render a compact runtime comparison table."""
    lines = [
        "# InterpBench Runtime Comparison",
        "",
        f"Reference: {payload['reference_label']}.",
        f"Common cases: {len(payload['common_case_ids'])}.",
        "",
        (
            "| Label | Family | Cases | Evaluation Runtime (s) | "
            "Separate Checkpoint Load | Comparable Runtime (s) | Speedup vs Reference |"
        ),
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    deltas = payload.get("runtime_deltas_vs_reference", {})
    assert isinstance(deltas, Mapping)
    for entry in payload["entries"]:
        assert isinstance(entry, Mapping)
        summary = entry["runtime_summary_on_common_cases"]
        assert isinstance(summary, Mapping)
        label = str(entry["label"])
        comparable = float(summary.get("checkpoint_comparable_total_s", 0.0) or 0.0)
        eval_total = float(summary.get("evaluation_split_total_s", 0.0) or 0.0)
        checkpoint_load = float(summary.get("checkpoint_load_total_s", 0.0) or 0.0)
        checkpoint_status = str(summary.get("checkpoint_load_status", "not_recorded"))
        if checkpoint_status == "recorded":
            checkpoint_text = f"{checkpoint_load:.6f}"
        elif checkpoint_status == "included_in_case_runtime":
            checkpoint_text = "included in case runtime"
        else:
            checkpoint_text = "not recorded"
        speedup = 1.0 if label == payload["reference_label"] else None
        if speedup is None:
            delta = deltas.get(label, {})
            if isinstance(delta, Mapping):
                comparable_delta = delta.get("checkpoint_comparable_total_s", {})
                if isinstance(comparable_delta, Mapping):
                    raw_speedup = comparable_delta.get("speedup_vs_baseline")
                    speedup = None if raw_speedup is None else float(raw_speedup)
        speedup_text = "-" if speedup is None else f"{speedup:.3f}"
        lines.append(
            "| "
            f"{label} | "
            f"{entry['method_family']} | "
            f"{int(summary.get('timed_case_count', 0) or 0)} | "
            f"{eval_total:.6f} | "
            f"{checkpoint_text} | "
            f"{comparable:.6f} | "
            f"{speedup_text} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    line_graph_specs = load_artifact_specs(
        args.line_graph_eval,
        args.line_graph_label,
        default_prefix="circuit_learning",
    )
    baseline_specs = load_artifact_specs(
        args.baseline_runtime,
        args.baseline_label,
        default_prefix="baseline",
    )
    payload = build_comparison(
        line_graph_specs=line_graph_specs,
        baseline_specs=baseline_specs,
        reference_label=args.reference_label,
    )
    output_path = Path(args.output)
    atomic_write_json(output_path, payload)
    if args.markdown_output:
        markdown_path = Path(args.markdown_output)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown(payload), encoding="utf-8")


def _line_graph_entry(spec: RuntimeArtifactSpec) -> dict[str, object]:
    payload = spec.payload
    runtime_timings, recovered_runtime_sources = _line_graph_runtime_timings(
        payload,
        spec.path,
    )
    split_names = _runtime_split_names(runtime_timings)
    checkpoint_load_timing = _optional_mapping(
        payload.get("checkpoint_load_runtime_timing")
    )
    artifact = _artifact_reference(spec.path)
    if recovered_runtime_sources:
        artifact["recovered_runtime_sources"] = recovered_runtime_sources
    return {
        "label": spec.label,
        "method_family": "Circuit Learning",
        "method_id": str(payload.get("backend", "line_graph")),
        "method_label": str(payload.get("backend", "Circuit Learning")),
        "artifact": artifact,
        "benchmark": str(payload.get("benchmark", "")),
        "case_ids": [str(case_id) for case_id in payload.get("case_ids", [])],
        "split_names": split_names,
        "semantic_split_names": _semantic_split_names(payload, split_names),
        "example_count": _optional_int(payload.get("support_example_count")),
        "interpbench_eval_contract": _interpbench_eval_contract_signature(
            payload,
            spec.path,
        ),
        "runtime_timings": _path_free_runtime_timings(runtime_timings),
        "checkpoint_load_runtime_timing": _path_free_timing_payload(
            checkpoint_load_timing
        )
        if checkpoint_load_timing
        else None,
        "checkpoint_load_status": (
            "recorded" if checkpoint_load_timing else "not_recorded"
        ),
    }


def _baseline_entries(spec: RuntimeArtifactSpec) -> list[dict[str, object]]:
    payload = spec.payload
    _require_official_interpbench_baseline_artifact(payload, spec.path)
    runtime_timings_by_method = _required_mapping(
        payload.get("runtime_timings_by_method"),
        spec.path,
    )
    labels = payload.get("method_labels", {})
    if not isinstance(labels, Mapping):
        labels = {}
    method_ids = _baseline_method_ids(payload, runtime_timings_by_method, spec.path)
    entries: list[dict[str, object]] = []
    method_count = len(method_ids)
    contract = _interpbench_eval_contract_signature(
        _required_mapping(payload.get("eval_contract"), spec.path),
        spec.path,
    )
    for method_id in method_ids:
        runtime_timings = runtime_timings_by_method.get(method_id)
        if not isinstance(runtime_timings, Mapping):
            raise ValueError(
                f"Runtime artifact {spec.path} has malformed timings for "
                f"baseline method {method_id!r}."
            )
        split_names = _runtime_split_names(runtime_timings)
        method_key = method_id
        method_label = str(labels.get(method_key, method_key))
        label = _baseline_entry_label(
            spec.label,
            method_key=method_key,
            method_label=method_label,
            method_count=method_count,
        )
        entries.append(
            {
                "label": label,
                "method_family": "Baseline",
                "method_id": method_key,
                "method_label": method_label,
                "reported_variant": OFFICIAL_BASELINE_REPORTED_VARIANTS[method_key],
                "artifact": _artifact_reference(spec.path),
                "benchmark": str(payload.get("benchmark", "")),
                "case_ids": [str(case_id) for case_id in payload.get("case_ids", [])],
                "split_names": split_names,
                "semantic_split_names": _semantic_split_names(
                    payload.get("eval_contract"),
                    split_names,
                ),
                "example_count": _optional_int(
                    _optional_mapping(payload.get("config")).get("example_count")
                ),
                "native_sampling_by_case": _official_sampling_by_case(
                    payload,
                    method_id=method_key,
                    path=spec.path,
                ),
                "model_artifacts_by_case": _official_model_artifacts_by_case(
                    payload,
                    method_id=method_key,
                    path=spec.path,
                ),
                "interpbench_eval_contract": contract,
                "runtime_timings": _path_free_runtime_timings(runtime_timings),
                "checkpoint_load_runtime_timing": None,
                "checkpoint_load_status": "included_in_case_runtime",
            }
        )
    return entries


def _official_model_artifacts_by_case(
    payload: Mapping[str, object],
    *,
    method_id: str,
    path: Path,
) -> dict[str, object]:
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"Baseline runtime artifact {path} has malformed cases.")
    artifacts: dict[str, object] = {}
    for raw_case in cases:
        if not isinstance(raw_case, Mapping) or raw_case.get("method_id") != method_id:
            continue
        case_id = raw_case.get("case_id")
        model_artifacts = raw_case.get("model_artifacts")
        if not isinstance(case_id, str) or not isinstance(model_artifacts, Mapping):
            raise ValueError(
                f"Baseline runtime artifact {path} has malformed model provenance "
                f"for method {method_id!r}."
            )
        artifacts[case_id] = {
            key: value
            for key, value in model_artifacts.items()
            if key != "prematerialization_seconds"
        }
    return artifacts


def _official_sampling_by_case(
    payload: Mapping[str, object],
    *,
    method_id: str,
    path: Path,
) -> dict[str, dict[str, object]]:
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"Baseline runtime artifact {path} has malformed cases.")
    sampling_by_case: dict[str, dict[str, object]] = {}
    for raw_case in cases:
        if not isinstance(raw_case, Mapping) or raw_case.get("method_id") != method_id:
            continue
        case_id = str(raw_case.get("case_id", ""))
        sampling = raw_case.get("sampling")
        if not case_id or not isinstance(sampling, Mapping):
            raise ValueError(
                f"Baseline runtime artifact {path} has malformed native sampling "
                f"metadata for method {method_id!r}."
            )
        if case_id in sampling_by_case:
            raise ValueError(
                f"Baseline runtime artifact {path} repeats method/case pair "
                f"{method_id!r}/{case_id!r}."
            )
        sampling_by_case[case_id] = dict(sampling)
    expected_cases = {str(case_id) for case_id in payload.get("case_ids", [])}
    missing = sorted(expected_cases - sampling_by_case.keys())
    unexpected = sorted(sampling_by_case.keys() - expected_cases)
    if missing or unexpected:
        raise ValueError(
            f"Baseline runtime artifact {path} has incomplete native sampling "
            f"metadata for method {method_id!r}: missing={missing}, "
            f"unexpected={unexpected}."
        )
    return dict(sorted(sampling_by_case.items()))


def _require_official_interpbench_baseline_artifact(
    payload: Mapping[str, object],
    path: Path,
) -> None:
    """Reject superseded locally scored baseline artifacts."""
    if payload.get("schema_version") != 3:
        raise ValueError(
            f"Baseline runtime artifact {path} is not schema version 3 from the "
            "official InterpBench runner pipeline."
        )
    if payload.get("artifact_kind") != "official_interpbench_baseline_runtime":
        raise ValueError(
            f"Baseline runtime artifact {path} is not an official InterpBench "
            "baseline runtime artifact."
        )
    if payload.get("benchmark") != "interpbench":
        raise ValueError(
            f"Baseline runtime artifact {path} does not name the InterpBench "
            "benchmark."
        )
    if set(payload) != _OFFICIAL_ARTIFACT_FIELDS:
        raise ValueError(
            f"Baseline runtime artifact {path} does not match the canonical "
            "top-level official artifact schema."
        )
    contract = _required_mapping(payload.get("official_runner_contract"), path)
    required_contract = {
        "implementation": "submodules/interpbench",
        "entrypoint": "run_using_model_loader",
        "evaluation": "CircuitEvalResult",
        "reported_metrics": "official_discrete_circuit_confusion_sets",
        "runtime_scope": "official_runner.run_using_model_loader",
        "synchronized_cuda": True,
    }
    if any(contract.get(key) != value for key, value in required_contract.items()):
        raise ValueError(
            f"Baseline runtime artifact {path} does not satisfy the official "
            "InterpBench runner contract."
        )
    dependency_gitlinks = contract.get("dependency_gitlinks")
    if not isinstance(dependency_gitlinks, Mapping) or dict(
        dependency_gitlinks
    ) != dict(OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS):
        raise ValueError(
            f"Baseline runtime artifact {path} does not record the pinned official "
            "InterpBench dependency gitlinks."
        )
    runtime_overlay_packages = contract.get("runtime_overlay_packages")
    if not isinstance(runtime_overlay_packages, Mapping) or dict(
        runtime_overlay_packages
    ) != dict(OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_PACKAGES):
        raise ValueError(
            f"Baseline runtime artifact {path} does not record the isolated official "
            "runtime dependency overlay."
        )
    if (
        contract.get("model_repository") != OFFICIAL_INTERPBENCH_MODEL_REPOSITORY
        or contract.get("model_revision") != OFFICIAL_INTERPBENCH_MODEL_REVISION
        or contract.get("hub_client_version")
        != OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION
        or contract.get("model_cache_policy")
        != dict(OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY)
        or contract.get("model_file_hashes") != "pinned_paper_16_sha256"
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} does not record the pinned model "
            "revision, Hub client, cache policy, and file-hash contract."
        )
    if set(contract) != {
        *required_contract,
        "dependency_gitlinks",
        "runtime_overlay_packages",
        "model_repository",
        "model_revision",
        "hub_client_version",
        "model_cache_policy",
        "model_file_hashes",
    }:
        raise ValueError(
            f"Baseline runtime artifact {path} does not satisfy the canonical "
            "official InterpBench runner contract schema."
        )
    require_clean_official_source_checkout(
        payload.get("source_checkout"),
        context=f"Baseline runtime artifact {path}",
    )
    config = _required_mapping(payload.get("config"), path)
    example_count, configured_seed = _require_official_config(config, path=path)
    environment_device_names = _require_official_runtime_environment(
        payload.get("environment"),
        path=path,
    )
    raw_methods = payload.get("methods")
    raw_case_ids = payload.get("case_ids")
    if (
        not isinstance(raw_methods, list)
        or not isinstance(raw_case_ids, list)
        or any(not isinstance(method_id, str) or not method_id for method_id in raw_methods)
        or any(not isinstance(case_id, str) or not case_id for case_id in raw_case_ids)
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has an invalid method/case grid."
        )
    methods = list(raw_methods)
    case_ids = list(raw_case_ids)
    if not methods or not case_ids or len(methods) != len(set(methods)):
        raise ValueError(
            f"Baseline runtime artifact {path} has an invalid method/case grid."
        )
    if any(method_id not in OFFICIAL_RUNNER_CLASS_BY_METHOD for method_id in methods):
        raise ValueError(
            f"Baseline runtime artifact {path} names an unsupported official method."
        )
    if any(method_id.startswith("subnetwork_probing_") for method_id in methods) and example_count < 5:
        raise ValueError(
            f"Baseline runtime artifact {path} has too few examples for the "
            "official Subnetwork Probing holdout."
        )
    if len(case_ids) != len(set(case_ids)):
        raise ValueError(
            f"Baseline runtime artifact {path} repeats a configured case ID."
        )
    method_labels = payload.get("method_labels")
    expected_method_labels = {
        method_id: OFFICIAL_BASELINE_METHOD_LABELS[method_id]
        for method_id in methods
    }
    if not isinstance(method_labels, Mapping) or dict(method_labels) != (
        expected_method_labels
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has noncanonical official method "
            "labels."
        )
    eval_contract = _required_mapping(payload.get("eval_contract"), path)
    inherited_support_fields = _LOCAL_SUPPORT_CONTRACT_FIELDS.intersection(
        eval_contract
    )
    if inherited_support_fields:
        raise ValueError(
            f"Baseline runtime artifact {path} falsely claims local Circuit Learning "
            f"support semantics: {sorted(inherited_support_fields)}."
        )
    _require_official_eval_contract(
        eval_contract,
        configured_case_ids=case_ids,
        path=path,
    )
    timings_by_method = _required_mapping(
        payload.get("runtime_timings_by_method"), path
    )
    expected_timing_pairs = {
        (method_id, case_id) for method_id in methods for case_id in case_ids
    }
    actual_timing_pairs: set[tuple[str, str]] = set()
    for method_id, raw_method_timings in timings_by_method.items():
        if not isinstance(raw_method_timings, Mapping):
            raise ValueError(
                f"Baseline runtime artifact {path} has malformed timings for "
                f"method {method_id!r}."
            )
        actual_timing_pairs.update(
            (str(method_id), str(case_id)) for case_id in raw_method_timings
        )
    if actual_timing_pairs != expected_timing_pairs:
        missing = sorted(expected_timing_pairs - actual_timing_pairs)
        unexpected = sorted(actual_timing_pairs - expected_timing_pairs)
        raise ValueError(
            f"Baseline runtime artifact {path} has missing timings or unexpected "
            f"timings: missing={missing}, unexpected={unexpected}."
        )
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(
            f"Baseline runtime artifact {path} must contain official per-case results."
        )
    actual_pairs: list[tuple[str, str]] = []
    output_roots: list[str] = []
    model_identity_by_case: dict[str, dict[str, object]] = {}
    for index, raw_case in enumerate(cases):
        if not isinstance(raw_case, Mapping):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} is malformed."
            )
        expected_case_fields = {
            "schema_version",
            "method_id",
            "method_label",
            "reported_variant",
            "benchmark",
            "case_id",
            "official_runner",
            "output_root",
            "device",
            "runtime",
            "model_artifacts",
            "sampling",
            "official_evaluation",
        }
        if {"metrics", "edge_scores", "prune_scores"}.intersection(raw_case):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} contains retired "
                "locally reconstructed scores or metrics."
            )
        method_id = raw_case.get("method_id")
        case_id = raw_case.get("case_id")
        if not isinstance(method_id, str) or not isinstance(case_id, str):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} has malformed "
                "method/case identity."
            )
        if (
            raw_case.get("schema_version")
            != OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION
            or raw_case.get("benchmark") != "interpbench"
            or raw_case.get("method_label")
            != OFFICIAL_BASELINE_METHOD_LABELS.get(method_id)
            or raw_case.get("reported_variant")
            != OFFICIAL_BASELINE_REPORTED_VARIANTS.get(method_id)
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} has noncanonical "
                "official result identity."
            )
        output_root = raw_case.get("output_root")
        if not isinstance(output_root, str) or not output_root.strip():
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} lacks its official "
                "runner output identity."
            )
        if set(raw_case) != expected_case_fields:
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} does not match the "
                "official per-case result schema."
            )
        output_roots.append(output_root)
        actual_pairs.append((method_id, case_id))
        runner = raw_case.get("official_runner")
        device = raw_case.get("device")
        runtime = raw_case.get("runtime")
        sampling = raw_case.get("sampling")
        model_artifacts = raw_case.get("model_artifacts")
        evaluation = raw_case.get("official_evaluation")
        if not isinstance(runner, Mapping):
            raise ValueError(
                f"Baseline runtime artifact {path} lacks official runner provenance."
            )
        expected_runner = OFFICIAL_RUNNER_CLASS_BY_METHOD.get(method_id)
        expected_config = OFFICIAL_RUNNER_CONFIG_CLASS_BY_METHOD.get(method_id)
        if dict(runner) != {
            "class": expected_runner,
            "config_class": expected_config,
            "model_loader_class": "InterpBenchModelLoader",
            "entrypoint": "run_using_model_loader",
            "variant_config": (
                {
                    "edgewise": method_id == "subnetwork_probing_edgewise",
                }
                if method_id.startswith("subnetwork_probing_")
                else {}
            ),
        }:
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} has incorrect "
                "official runner provenance."
            )
        if (
            not isinstance(device, Mapping)
            or set(device) != {"torch_device", "cuda_device_name"}
            or device.get("torch_device") != "cuda:0"
            or not isinstance(device.get("cuda_device_name"), str)
            or not str(device.get("cuda_device_name", "")).strip()
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} lacks CUDA device "
                "provenance."
            )
        if str(device.get("cuda_device_name")) not in environment_device_names:
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} names a CUDA device "
                "that is absent from its runtime environment."
            )
        if (
            not isinstance(runtime, Mapping)
            or set(runtime) != {"scope", "synchronized_cuda", "seconds"}
            or runtime.get("scope") != "official_runner.run_using_model_loader"
            or runtime.get("synchronized_cuda") is not True
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} lacks official runtime provenance."
            )
        runtime_seconds = _required_nonnegative_float(
            runtime.get("seconds"),
            f"cases[{index}].runtime.seconds",
        )
        model_identity = _require_model_artifacts(
            model_artifacts,
            case_id=case_id,
            path=path,
            index=index,
        )
        previous_model_identity = model_identity_by_case.setdefault(
            case_id,
            model_identity,
        )
        if previous_model_identity != model_identity:
            raise ValueError(
                f"Baseline runtime artifact {path} uses inconsistent model "
                f"artifacts across methods for case {case_id!r}."
            )
        _require_native_sampling(
            sampling,
            method_id=method_id,
            example_count=example_count,
            configured_seed=configured_seed,
            path=path,
            index=index,
        )
        if not isinstance(evaluation, Mapping) or set(evaluation) != {
            "nodes",
            "edges",
        }:
            raise ValueError(
                f"Baseline runtime artifact {path} lacks CircuitEvalResult data."
            )
        for item_kind in ("nodes", "edges"):
            _require_confusion_partition(
                evaluation.get(item_kind),
                path=path,
                case_index=index,
                item_kind=item_kind,
            )
        _require_matching_runtime_timing(
            payload,
            method_id=method_id,
            case_id=case_id,
            runtime_seconds=runtime_seconds,
            path=path,
        )
    expected_pairs = {
        (method_id, case_id) for method_id in methods for case_id in case_ids
    }
    if len(actual_pairs) != len(set(actual_pairs)) or set(actual_pairs) != expected_pairs:
        raise ValueError(
            f"Baseline runtime artifact {path} does not contain exactly one official "
            "result for every configured method/case pair."
        )
    if len(output_roots) != len(set(output_roots)):
        raise ValueError(
            f"Baseline runtime artifact {path} reuses an official runner output root."
        )
    _require_matching_runtime_summaries(
        payload,
        methods=methods,
        case_ids=case_ids,
        path=path,
    )


def _require_model_artifacts(
    model_artifacts: object,
    *,
    case_id: str,
    path: Path,
    index: int,
) -> dict[str, object]:
    expected_fields = {
        "repository_id",
        "declared_revision",
        "resolved_revision",
        "hub_client_version",
        "cache_policy",
        "prematerialization_seconds",
        "files",
        "post_runner_hash_verification",
    }
    if not isinstance(model_artifacts, Mapping) or set(model_artifacts) != expected_fields:
        raise ValueError(
            f"Baseline runtime artifact {path} case {index} has malformed model "
            "provenance."
        )
    if (
        model_artifacts.get("repository_id")
        != OFFICIAL_INTERPBENCH_MODEL_REPOSITORY
        or model_artifacts.get("declared_revision")
        != OFFICIAL_INTERPBENCH_MODEL_REVISION
        or model_artifacts.get("resolved_revision")
        != OFFICIAL_INTERPBENCH_MODEL_REVISION
        or model_artifacts.get("hub_client_version")
        != OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION
        or model_artifacts.get("cache_policy")
        != dict(OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY)
        or model_artifacts.get("post_runner_hash_verification") is not True
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} case {index} has unpinned model "
            "provenance."
        )
    _required_nonnegative_float(
        model_artifacts.get("prematerialization_seconds"),
        f"cases[{index}].model_artifacts.prematerialization_seconds",
    )
    files = model_artifacts.get("files")
    expected_hashes = OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE.get(case_id)
    if (
        not isinstance(files, Mapping)
        or set(files) != set(OFFICIAL_INTERPBENCH_MODEL_FILES)
        or expected_hashes is None
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} case {index} has malformed model-file "
            "provenance."
        )
    for role, filename in OFFICIAL_INTERPBENCH_MODEL_FILES.items():
        file_provenance = files.get(role)
        if (
            not isinstance(file_provenance, Mapping)
            or set(file_provenance)
            != {"filename", "relative_path", "sha256", "size_bytes"}
            or file_provenance.get("filename") != filename
            or file_provenance.get("relative_path") != f"{case_id}/{filename}"
            or file_provenance.get("sha256") != expected_hashes[role]
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} has incorrect "
                f"{role} file provenance."
            )
        _required_positive_int(
            file_provenance.get("size_bytes"),
            f"cases[{index}].model_artifacts.files.{role}.size_bytes",
        )
    return {
        key: value
        for key, value in model_artifacts.items()
        if key != "prematerialization_seconds"
    }


def _require_native_sampling(
    sampling: object,
    *,
    method_id: str,
    example_count: int,
    configured_seed: int,
    path: Path,
    index: int,
) -> None:
    if not isinstance(sampling, Mapping):
        raise ValueError(
            f"Baseline runtime artifact {path} case {index} lacks native sampling "
            "metadata."
        )
    base_keys = {
        "official_data_size",
        "runner_config_seed",
        "case_sampling_seed_scope",
    }
    is_subnetwork_probing = method_id.startswith("subnetwork_probing_")
    expected_keys = set(base_keys)
    if is_subnetwork_probing:
        expected_keys.update(
            {
                "observed_clean_request",
                "observed_corrupted_request",
                "observed_native_sp_slices",
            }
        )
    else:
        expected_keys.update(
            {"requested_clean_examples", "requested_corrupted_examples"}
        )
    if set(sampling) != expected_keys:
        raise ValueError(
            f"Baseline runtime artifact {path} case {index} has malformed native "
            "sampling fields."
        )
    if (
        sampling.get("official_data_size") != example_count
        or sampling.get("runner_config_seed") != configured_seed
        or sampling.get("case_sampling_seed_scope") != "official_case_defaults"
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} case {index} has inconsistent native "
            "sampling metadata."
        )
    if not is_subnetwork_probing:
        if (
            sampling.get("requested_clean_examples") != example_count
            or sampling.get("requested_corrupted_examples") != example_count
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} has inconsistent "
                "native sampling metadata."
            )
        return

    observed_requests: dict[str, Mapping[str, object]] = {}
    expected_request_count = int(1.2 * example_count)
    for kind in ("clean", "corrupted"):
        observed = sampling.get(f"observed_{kind}_request")
        if (
            not isinstance(observed, Mapping)
            or set(observed)
            != {
                "requested_max_samples",
                "dataset_examples",
                "input_examples",
                "target_examples",
            }
            or observed.get("requested_max_samples") != expected_request_count
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} has malformed "
                f"observed {kind} sampling metadata."
            )
        dataset_examples = _required_positive_int(
            observed.get("dataset_examples"),
            f"cases[{index}].sampling.observed_{kind}_request.dataset_examples",
        )
        if (
            observed.get("input_examples") != dataset_examples
            or observed.get("target_examples") != dataset_examples
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} case {index} has inconsistent "
                f"observed {kind} dataset cardinalities."
            )
        observed_requests[kind] = observed
    clean_total = int(observed_requests["clean"]["dataset_examples"])
    corrupted_total = int(observed_requests["corrupted"]["dataset_examples"])
    if clean_total != corrupted_total or clean_total <= example_count:
        raise ValueError(
            f"Baseline runtime artifact {path} case {index} has invalid observed "
            "Subnetwork Probing train/holdout cardinalities."
        )
    observed_slices = sampling.get("observed_native_sp_slices")
    if not isinstance(observed_slices, Mapping) or dict(observed_slices) != {
        "training_clean_examples": example_count,
        "training_corrupted_examples": example_count,
        "heldout_clean_examples": clean_total - example_count,
        "heldout_corrupted_examples": corrupted_total - example_count,
    }:
        raise ValueError(
            f"Baseline runtime artifact {path} case {index} has malformed native "
            "Subnetwork Probing observed slice metadata."
        )


def _require_official_config(
    config: Mapping[str, object],
    *,
    path: Path,
) -> tuple[int, int]:
    if set(config) != _OFFICIAL_CONFIG_FIELDS:
        raise ValueError(
            f"Baseline runtime artifact {path} has a malformed official config."
        )
    example_count = _required_positive_int(config.get("example_count"), "example_count")
    official_data_size = _required_positive_int(
        config.get("official_data_size"),
        "official_data_size",
    )
    if official_data_size != example_count:
        raise ValueError(
            f"Baseline runtime artifact {path} has inconsistent official data size."
        )
    configured_seed = _required_int(config.get("seed"), "seed")
    if (
        config.get("seed_scope") != "official_runner_config_not_case_sampling"
        or config.get("device") != "cuda:0"
        or not isinstance(config.get("runner_output_root"), str)
        or not str(config.get("runner_output_root", "")).strip()
        or not isinstance(config.get("model_cache_dir"), str)
        or not str(config.get("model_cache_dir", "")).strip()
        or config.get("runner_output_root") == config.get("model_cache_dir")
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has a malformed official config."
        )
    _required_nonnegative_float(config.get("threshold"), "threshold")
    _required_positive_int(
        config.get("integrated_grad_steps"),
        "integrated_grad_steps",
    )
    _required_positive_int(config.get("sp_epochs"), "sp_epochs")
    if _required_nonnegative_float(
        config.get("sp_learning_rate"),
        "sp_learning_rate",
    ) <= 0.0:
        raise ValueError(
            "Official baseline field 'sp_learning_rate' must be finite and positive."
        )
    _required_nonnegative_float(config.get("sp_regularization"), "sp_regularization")
    return example_count, configured_seed


def _require_official_eval_contract(
    contract: Mapping[str, object],
    *,
    configured_case_ids: Sequence[str],
    path: Path,
) -> None:
    if set(contract) != _OFFICIAL_EVAL_CONTRACT_FIELDS:
        raise ValueError(
            f"Baseline runtime artifact {path} has a malformed shared InterpBench "
            "evaluation contract."
        )
    split_aliases = contract.get("split_aliases")
    if (
        not isinstance(split_aliases, Mapping)
        or set(split_aliases) != {"test"}
        or not isinstance(split_aliases.get("test"), str)
        or not str(split_aliases.get("test", "")).strip()
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has malformed official split aliases."
        )
    list_fields: dict[str, list[str]] = {}
    for field_name in (
        "benchmark_case_ids",
        "requested_case_ids",
        "interpbench_eval_contract_case_ids",
        "interpbench_structural_holdout_case_ids",
    ):
        value = contract.get(field_name)
        if (
            not isinstance(value, list)
            or any(not isinstance(item, str) or not item for item in value)
            or len(value) != len(set(value))
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} has malformed contract field "
                f"{field_name!r}."
            )
        list_fields[field_name] = list(value)
    benchmark_case_ids = list_fields["benchmark_case_ids"]
    requested_case_ids = list_fields["requested_case_ids"]
    if (
        benchmark_case_ids
        != list_fields["interpbench_eval_contract_case_ids"]
        or not set(requested_case_ids).issubset(benchmark_case_ids)
        or not set(configured_case_ids).issubset(requested_case_ids)
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has inconsistent InterpBench contract "
            "case IDs."
        )
    for field_name in (
        "evaluation_stage",
        "interpbench_eval_contract_name",
        "interpbench_eval_contract_scope",
        "interpbench_eval_contract_kind",
    ):
        if not isinstance(contract.get(field_name), str) or not str(
            contract.get(field_name, "")
        ).strip():
            raise ValueError(
                f"Baseline runtime artifact {path} has malformed contract field "
                f"{field_name!r}."
            )
    _required_positive_int(
        contract.get("interpbench_eval_contract_version"),
        "interpbench_eval_contract_version",
    )
    full_benchmark = contract.get("is_full_benchmark_eval")
    partial_benchmark = contract.get("is_partial_non_benchmark")
    availability_dependent = contract.get("availability_dependent")
    if (
        not isinstance(full_benchmark, bool)
        or not isinstance(partial_benchmark, bool)
        or partial_benchmark is full_benchmark
        or not isinstance(availability_dependent, bool)
        or contract.get("benchmark_scope")
        != ("benchmark" if full_benchmark else "partial_non_benchmark")
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has inconsistent InterpBench contract "
            "scope."
        )
    configured_case_set = set(configured_case_ids)
    benchmark_case_set = set(benchmark_case_ids)
    expected_full_benchmark = (
        contract.get("interpbench_eval_contract_name")
        == DEFAULT_INTERPBENCH_EVAL_CONTRACT
        and configured_case_set == benchmark_case_set
    )
    if full_benchmark is not expected_full_benchmark:
        raise ValueError(
            f"Baseline runtime artifact {path} has inconsistent InterpBench "
            "benchmark coverage."
        )
    if not availability_dependent and list(configured_case_ids) != requested_case_ids:
        raise ValueError(
            f"Baseline runtime artifact {path} has inconsistent explicit "
            "InterpBench case selection."
        )


def _require_official_runtime_environment(
    environment: object,
    *,
    path: Path,
) -> set[str]:
    if not isinstance(environment, Mapping) or set(environment) != (
        _RUNTIME_ENVIRONMENT_FIELDS
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has malformed runtime environment "
            "provenance."
        )
    device_count = environment.get("cuda_device_count")
    devices = environment.get("cuda_devices")
    if (
        environment.get("schema_version") != 1
        or environment.get("cuda_available") is not True
        or isinstance(device_count, bool)
        or not isinstance(device_count, int)
        or device_count <= 0
        or environment.get("requested_device") != "cuda:0"
        or not isinstance(devices, list)
        or len(devices) != device_count
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has malformed CUDA environment "
            "provenance."
        )
    for field_name in (
        "hostname",
        "platform",
        "python_version",
        "torch_version",
    ):
        if not isinstance(environment.get(field_name), str) or not str(
            environment.get(field_name, "")
        ).strip():
            raise ValueError(
                f"Baseline runtime artifact {path} has malformed runtime "
                "environment provenance."
            )
    device_names: set[str] = set()
    device_indices: set[int] = set()
    expected_device_fields = {
        "index",
        "name",
        "total_memory_bytes",
        "major",
        "minor",
        "multi_processor_count",
    }
    for device in devices:
        if not isinstance(device, Mapping) or set(device) != expected_device_fields:
            raise ValueError(
                f"Baseline runtime artifact {path} has malformed CUDA device "
                "provenance."
            )
        index = device.get("index")
        name = device.get("name")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or not isinstance(name, str)
            or not name.strip()
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} has malformed CUDA device "
                "provenance."
            )
        device_indices.add(index)
        device_names.add(name)
    if device_indices != set(range(device_count)):
        raise ValueError(
            f"Baseline runtime artifact {path} has inconsistent CUDA device "
            "provenance."
        )
    return device_names


def _require_matching_runtime_summaries(
    payload: Mapping[str, object],
    *,
    methods: Sequence[str],
    case_ids: Sequence[str],
    path: Path,
) -> None:
    summaries = _required_mapping(payload.get("runtime_summary_by_method"), path)
    timings_by_method = _required_mapping(
        payload.get("runtime_timings_by_method"),
        path,
    )
    if set(summaries) != set(methods):
        raise ValueError(
            f"Baseline runtime artifact {path} has incomplete runtime summaries."
        )
    for method_id in methods:
        timings = _required_mapping(timings_by_method.get(method_id), path)
        expected = summarize_runtime_timings(
            timings,
            case_ids=case_ids,
            split_names=["test"],
        )
        observed = summaries.get(method_id)
        if not isinstance(observed, Mapping) or dict(observed) != expected:
            raise ValueError(
                f"Baseline runtime artifact {path} has an inconsistent runtime "
                f"summary for method {method_id!r}."
            )


def _require_confusion_partition(
    partition: object,
    *,
    path: Path,
    case_index: int,
    item_kind: str,
) -> None:
    if not isinstance(partition, Mapping):
        raise ValueError(
            f"Baseline runtime artifact {path} case {case_index} lacks the official "
            f"{item_kind} confusion partition."
        )
    expected_keys = {"tpr", "fpr"}
    for field_name in _CONFUSION_SET_FIELDS:
        expected_keys.update({field_name, f"{field_name}_count"})
    if set(partition) != expected_keys:
        raise ValueError(
            f"Baseline runtime artifact {path} case {case_index} has malformed "
            f"{item_kind} confusion-partition fields."
        )
    item_sets: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for field_name in _CONFUSION_SET_FIELDS:
        items = partition.get(field_name)
        count = partition.get(f"{field_name}_count")
        if (
            not isinstance(items, list)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count != len(items)
        ):
            raise ValueError(
                f"Baseline runtime artifact {path} case {case_index} has malformed "
                f"{item_kind}.{field_name} data."
            )
        for item_index, item in enumerate(items):
            if item_kind == "nodes":
                _require_official_node_item(
                    item,
                    path=path,
                    case_index=case_index,
                    field_name=field_name,
                    item_index=item_index,
                )
            else:
                _require_official_edge_item(
                    item,
                    path=path,
                    case_index=case_index,
                    field_name=field_name,
                    item_index=item_index,
                )
        canonical_items = {
            json.dumps(item, sort_keys=True, separators=(",", ":")) for item in items
        }
        if len(canonical_items) != len(items):
            raise ValueError(
                f"Baseline runtime artifact {path} case {case_index} has duplicate "
                f"items in {item_kind}.{field_name}."
            )
        item_sets[field_name] = canonical_items
        counts[field_name] = len(items)
    unique_item_count = len(set().union(*item_sets.values()))
    partition_item_count = sum(len(items) for items in item_sets.values())
    if unique_item_count != partition_item_count:
        raise ValueError(
            f"Baseline runtime artifact {path} case {case_index} has overlapping "
            f"{item_kind} confusion sets."
        )
    _require_exact_confusion_rate(
        partition.get("tpr"),
        numerator=counts["true_positive"],
        denominator=counts["true_positive"] + counts["false_negative"],
        path=path,
        case_index=case_index,
        item_kind=item_kind,
        rate_name="tpr",
    )
    _require_exact_confusion_rate(
        partition.get("fpr"),
        numerator=counts["false_positive"],
        denominator=counts["false_positive"] + counts["true_negative"],
        path=path,
        case_index=case_index,
        item_kind=item_kind,
        rate_name="fpr",
    )


def _require_exact_confusion_rate(
    value: object,
    *,
    numerator: int,
    denominator: int,
    path: Path,
    case_index: int,
    item_kind: str,
    rate_name: str,
) -> None:
    if denominator == 0:
        valid = value == "N/A"
    else:
        expected = numerator / denominator
        valid = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
            and math.isclose(
                float(value),
                expected,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        )
    if not valid:
        raise ValueError(
            f"Baseline runtime artifact {path} case {case_index} has inconsistent "
            f"{item_kind}.{rate_name} data."
        )


def _require_official_node_item(
    item: object,
    *,
    path: Path,
    case_index: int,
    field_name: str,
    item_index: int,
) -> None:
    if not isinstance(item, Mapping) or set(item) != {"name", "index"}:
        raise ValueError(
            f"Baseline runtime artifact {path} case {case_index} has malformed "
            f"node item {field_name}[{item_index}]."
        )
    name = item.get("name")
    node_index = item.get("index")
    if (
        not isinstance(name, str)
        or not name
        or (
            node_index is not None
            and (isinstance(node_index, bool) or not isinstance(node_index, int))
        )
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} case {case_index} has malformed "
            f"node item {field_name}[{item_index}]."
        )


def _require_official_edge_item(
    item: object,
    *,
    path: Path,
    case_index: int,
    field_name: str,
    item_index: int,
) -> None:
    if not isinstance(item, Mapping) or set(item) != {"source", "target"}:
        raise ValueError(
            f"Baseline runtime artifact {path} case {case_index} has malformed "
            f"edge item {field_name}[{item_index}]."
        )
    for endpoint in ("source", "target"):
        _require_official_node_item(
            item.get(endpoint),
            path=path,
            case_index=case_index,
            field_name=f"{field_name}[{item_index}].{endpoint}",
            item_index=0,
        )


def _require_matching_runtime_timing(
    payload: Mapping[str, object],
    *,
    method_id: str,
    case_id: str,
    runtime_seconds: float,
    path: Path,
) -> None:
    timings_by_method = _required_mapping(
        payload.get("runtime_timings_by_method"), path
    )
    method_timings = _required_mapping(timings_by_method.get(method_id), path)
    case_timings = _required_mapping(method_timings.get(case_id), path)
    if set(case_timings) != {"test"}:
        raise ValueError(
            f"Baseline runtime artifact {path} must contain exactly the official "
            f"test timing for method/case pair {method_id!r}/{case_id!r}."
        )
    timing = _required_mapping(case_timings.get("test"), path)
    if set(timing) != {"schema_version", "total_s", "stages", "metadata"} or (
        timing.get("schema_version") != RUNTIME_TIMING_SCHEMA_VERSION
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has a malformed official timing "
            "envelope."
        )
    total_seconds = _required_nonnegative_float(
        timing.get("total_s"),
        f"runtime_timings_by_method.{method_id}.{case_id}.test.total_s",
    )
    stages = _required_mapping(timing.get("stages"), path)
    if set(stages) != {"official_runner_run_using_model_loader_s"}:
        raise ValueError(
            f"Baseline runtime artifact {path} has unexpected official timing stages."
        )
    stage_seconds = _required_nonnegative_float(
        stages.get("official_runner_run_using_model_loader_s"),
        "official_runner_run_using_model_loader_s",
    )
    metadata = _required_mapping(timing.get("metadata"), path)
    if dict(metadata) != {
        "split": "test",
        "scope": "official_runner.run_using_model_loader",
        "synchronized_cuda": True,
    }:
        raise ValueError(
            f"Baseline runtime artifact {path} has malformed official timing "
            "metadata."
        )
    if not (
        math.isclose(total_seconds, runtime_seconds, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(stage_seconds, runtime_seconds, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError(
            f"Baseline runtime artifact {path} has inconsistent official runtime "
            f"values for method/case pair {method_id!r}/{case_id!r}."
        )


def _required_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Official baseline field {field_name!r} must be an integer.")
    return value


def _required_positive_int(value: object, field_name: str) -> int:
    resolved = _required_int(value, field_name)
    if resolved <= 0:
        raise ValueError(f"Official baseline field {field_name!r} must be positive.")
    return resolved


def _required_nonnegative_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Official baseline field {field_name!r} must be numeric.")
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(
            f"Official baseline field {field_name!r} must be finite and nonnegative."
        )
    return resolved


def _baseline_entry_label(
    artifact_label: str,
    *,
    method_key: str,
    method_label: str,
    method_count: int,
) -> str:
    if method_count <= 1 and artifact_label in {method_key, method_label}:
        return artifact_label
    return f"{artifact_label}:{method_key}"


def _entry_runtime_summary(
    entry: Mapping[str, object],
    *,
    case_ids: Sequence[str],
) -> dict[str, object]:
    runtime_timings = _required_mapping(entry.get("runtime_timings"), Path(""))
    split_names = [str(split) for split in entry.get("split_names", [])]
    summary = summarize_runtime_timings(
        runtime_timings,
        case_ids=case_ids,
        split_names=split_names,
    )
    checkpoint_load = runtime_timing_total(
        _optional_mapping(entry.get("checkpoint_load_runtime_timing"))
    )
    checkpoint_load_status = str(entry.get("checkpoint_load_status", "not_recorded"))
    summary["checkpoint_load_total_s"] = checkpoint_load
    summary["checkpoint_load_status"] = checkpoint_load_status
    summary["checkpoint_comparable_total_s"] = (
        float(summary.get("evaluation_split_total_s", 0.0) or 0.0) + checkpoint_load
    )
    summary["checkpoint_comparable_scope"] = (
        "evaluation_plus_recorded_checkpoint_load"
        if checkpoint_load_status == "recorded"
        else "evaluation_only_with_no_separate_checkpoint_load"
    )
    summary["end_to_end_total_s"] = (
        float(summary.get("checkpoint_comparable_total_s", 0.0) or 0.0)
        + float(summary.get("shared_context_total_s", 0.0) or 0.0)
    )
    return summary


def _line_graph_runtime_timings(
    payload: Mapping[str, object],
    artifact_path: Path,
) -> tuple[Mapping[str, object], list[dict[str, object]]]:
    runtime_timings = payload.get("runtime_timings")
    if isinstance(runtime_timings, Mapping):
        return runtime_timings, []
    raw_input_paths = payload.get("case_eval_input_paths")
    if not isinstance(raw_input_paths, Mapping):
        raise ValueError(
            f"Line-graph runtime artifact {artifact_path} is missing runtime_timings. "
            "Merged artifacts must include case_eval_input_paths so per-case "
            "runtime timings can be recovered."
        )
    recovered: dict[str, object] = {}
    source_artifacts: list[dict[str, object]] = []
    for case_id, raw_path in sorted(
        raw_input_paths.items(),
        key=lambda item: str(item[0]),
    ):
        path = _resolve_case_eval_input_path(raw_path, artifact_path)
        case_payload = _load_json_mapping(path)
        case_timings = _required_mapping(case_payload.get("runtime_timings"), path)
        case_key = str(case_id)
        source_artifacts.append(
            {
                "case_id": case_key,
                **_artifact_reference(path),
            }
        )
        split_timings = case_timings.get(case_key)
        if not isinstance(split_timings, Mapping):
            raise ValueError(
                f"Per-case line-graph eval artifact {path} is missing runtime "
                f"timings for case {case_key!r}."
            )
        recovered[case_key] = dict(split_timings)
    return recovered, source_artifacts


def _artifact_reference(path: Path) -> dict[str, object]:
    """Return path-free artifact identity fields for comparison outputs."""
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot compute artifact identity for missing file {path}."
        )
    return {
        "filename": path.name,
        "sha256": sha256_file(path),
    }


def _path_free_runtime_timings(
    runtime_timings: Mapping[str, object],
) -> dict[str, dict[str, dict[str, object]]]:
    """Copy per-case timings without source-local metadata fields."""
    copied: dict[str, dict[str, dict[str, object]]] = {}
    for case_id, split_payloads in sorted(
        runtime_timings.items(),
        key=lambda item: str(item[0]),
    ):
        if not isinstance(split_payloads, Mapping):
            raise ValueError(f"Malformed runtime timings for case {case_id!r}.")
        case_key = str(case_id)
        copied[case_key] = {}
        for split_name, timing in sorted(
            split_payloads.items(),
            key=lambda item: str(item[0]),
        ):
            copied[case_key][str(split_name)] = _path_free_timing_payload(timing)
    return copied


def _path_free_timing_payload(timing: object) -> dict[str, object]:
    if not isinstance(timing, Mapping):
        raise ValueError("Runtime timing entries must be JSON objects.")
    stages = timing.get("stages")
    copied: dict[str, object] = {
        "total_s": runtime_timing_total(timing),
        "stages": {
            str(stage): float(seconds)
            for stage, seconds in sorted(
                (stages if isinstance(stages, Mapping) else {}).items(),
                key=lambda item: str(item[0]),
            )
        },
    }
    if "schema_version" in timing:
        copied["schema_version"] = timing["schema_version"]
    return copied


_ABSOLUTE_PATH_PATTERNS = (
    re.compile(r"(?i)(?:^|[\s\"'=])(?:[A-Z]:[\\/])"),
    re.compile(r"(?:^|[\s\"'=])\\\\[^\\/]"),
    re.compile(r"(?i)file://"),
    re.compile(
        r"(?i)/(?:data|home|tmp|var|mnt|scratch|work|workspace|project|"
        r"projects|net|users|opt)(?:/|$)"
    ),
)


def _assert_path_free_payload(value: object, *, context: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_path_free_payload(str(key), context=f"{context}.<key>")
            _assert_path_free_payload(item, context=f"{context}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_path_free_payload(item, context=f"{context}[{index}]")
        return
    if isinstance(value, str) and any(
        pattern.search(value) for pattern in _ABSOLUTE_PATH_PATTERNS
    ):
        raise ValueError(
            "Runtime comparison output contains an absolute path-like string "
            f"at {context}: {value!r}."
        )


def _resolve_case_eval_input_path(raw_path: object, artifact_path: Path) -> Path:
    path = Path(str(raw_path))
    archive_candidates = [artifact_path.parent / path.name]
    if path.parent.name not in {"", "."}:
        archive_candidates.append(artifact_path.parent / path.parent.name / path.name)
        archive_candidates.append(
            artifact_path.parent / "_cases" / path.parent.name / path.name
        )
    archive_candidates.append(artifact_path.parent / "_cases" / path.name)
    if not path.is_absolute():
        candidate = artifact_path.parent / path
        if candidate.exists():
            return candidate
    for candidate in archive_candidates:
        if candidate.exists():
            return candidate
    if path.is_absolute() and path.exists():
        return path
    raise FileNotFoundError(
        f"Could not resolve per-case eval artifact {raw_path!r} referenced by "
        f"{artifact_path}."
    )


def _load_json_mapping(path: Path) -> Mapping[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected a JSON object in {path}.")
    return payload


def _baseline_method_ids(
    payload: Mapping[str, object],
    runtime_timings_by_method: Mapping[str, object],
    path: Path,
) -> list[str]:
    raw_methods = payload.get("methods")
    if isinstance(raw_methods, SequenceABC) and not isinstance(raw_methods, (str, bytes)):
        method_ids = [str(method_id) for method_id in raw_methods]
    else:
        method_ids = sorted(str(method_id) for method_id in runtime_timings_by_method)
    timing_keys = {str(method_id) for method_id in runtime_timings_by_method}
    missing = sorted(set(method_ids) - timing_keys)
    extra = sorted(timing_keys - set(method_ids))
    if missing or extra:
        raise ValueError(
            f"Runtime artifact {path} has inconsistent baseline method timings; "
            f"missing={missing}, extra={extra}."
        )
    return method_ids


def _interpbench_eval_contract_signature(
    payload: Mapping[str, object],
    path: Path,
) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key in (
        "evaluation_stage",
        "benchmark_scope",
        "is_full_benchmark_eval",
        "is_partial_non_benchmark",
        "interpbench_eval_contract_name",
        "interpbench_eval_contract_version",
        "interpbench_eval_contract_scope",
        "interpbench_eval_contract_kind",
    ):
        if key not in payload:
            raise ValueError(f"Runtime artifact {path} is missing contract field {key!r}.")
        fields[key] = payload[key]
    for key in (
        "benchmark_case_ids",
        "interpbench_eval_contract_case_ids",
        "interpbench_structural_holdout_case_ids",
    ):
        value = payload.get(key)
        if not isinstance(value, list):
            raise ValueError(
                f"Runtime artifact {path} is missing list contract field {key!r}."
            )
        fields[key] = sorted(str(item) for item in value)
    return fields


def _semantic_split_names(
    payload: object,
    split_names: Sequence[str],
) -> list[str]:
    mapping_payload = payload if isinstance(payload, Mapping) else {}
    split_aliases = mapping_payload.get("split_aliases")
    if not isinstance(split_aliases, Mapping):
        return sorted(str(split_name) for split_name in split_names)
    return sorted(
        str(split_aliases.get(str(split_name), str(split_name)))
        for split_name in split_names
    )


def _require_complete_timing_coverage(
    entry: Mapping[str, object],
    *,
    case_ids: Sequence[str],
) -> None:
    label = str(entry.get("label", ""))
    runtime_timings = _required_mapping(entry.get("runtime_timings"), Path(label))
    split_names = [str(split_name) for split_name in entry.get("split_names", [])]
    if not split_names:
        raise ValueError(f"Runtime artifact {label} has no recorded timing splits.")
    missing: list[str] = []
    for case_id in case_ids:
        split_payloads = runtime_timings.get(str(case_id))
        if not isinstance(split_payloads, Mapping):
            missing.append(f"{case_id}:<all>")
            continue
        for split_name in split_names:
            if split_name not in split_payloads:
                missing.append(f"{case_id}:{split_name}")
    if missing:
        raise ValueError(
            f"Runtime artifact {label} is missing timings on common cases: {missing}."
        )


def _common_case_ids(entries: Sequence[Mapping[str, object]]) -> list[str]:
    case_sets = [
        {str(case_id) for case_id in entry.get("case_ids", [])}
        for entry in entries
    ]
    if not case_sets:
        return []
    return sorted(set.intersection(*case_sets))


def _runtime_split_names(
    runtime_timings: Mapping[str, object],
) -> list[str]:
    split_names = {
        str(split_name)
        for split_payloads in runtime_timings.values()
        if isinstance(split_payloads, Mapping)
        for split_name in split_payloads
    }
    return sorted(split_names)


def _required_mapping(value: object, path: Path) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Runtime artifact {path} is missing a mapping payload.")
    return value


def _optional_mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


if __name__ == "__main__":
    main()
