"""Run official InterpBench baselines and record their native evaluations."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from mi.data.feature_bank import (
    INTERPBENCH_CLEAN_SAMPLE_SEED,
    INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT,
)
from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case
from mi.evaluation.official_interpbench_baselines import (
    OfficialInterpBenchBaselineConfig,
    OfficialInterpBenchBaselineResult,
    run_official_interpbench_baseline,
)
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_BASELINE_METHOD_LABELS,
    OFFICIAL_BASELINE_REPORTED_VARIANTS,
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
    OFFICIAL_RUNNER_ENTRYPOINT,
    SUPPORTED_OFFICIAL_BASELINE_METHODS,
    require_clean_official_source_checkout,
)
from mi.evaluation.runtime_timing import (
    RUNTIME_TIMING_SCHEMA_VERSION,
    runtime_environment_metadata,
    summarize_runtime_timings,
)
from mi.evaluation.official_source_checkout import (
    build_official_source_checkout_provenance,
    git_text as _shared_git_text,
)
from mi.file_io import atomic_write_json
from mi.utils.paths import get_repo_root
from scripts.line_graph.interpbench_case_selection import (
    DEFAULT_INTERPBENCH_EVAL_CONTRACT,
    InterpBenchEvalContractResolution,
    resolve_staged_maintained_interpbench_eval_contract,
)
from scripts.line_graph.utils import build_source_checkout_provenance


BASELINE_RUNTIME_SCHEMA_VERSION = 3
SPLIT_NAME = "test"
OFFICIAL_RUNTIME_STAGE = "official_runner_run_using_model_loader_s"
OFFICIAL_RUNNER_CONTRACT = {
    "implementation": "submodules/interpbench",
    "entrypoint": OFFICIAL_RUNNER_ENTRYPOINT,
    "evaluation": "CircuitEvalResult",
    "reported_metrics": "official_discrete_circuit_confusion_sets",
    "runtime_scope": f"official_runner.{OFFICIAL_RUNNER_ENTRYPOINT}",
    "synchronized_cuda": True,
    "dependency_gitlinks": dict(OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS),
    "runtime_overlay_packages": dict(
        OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_PACKAGES
    ),
    "model_repository": OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
    "model_revision": OFFICIAL_INTERPBENCH_MODEL_REVISION,
    "hub_client_version": OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION,
    "model_cache_policy": dict(OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY),
    "model_file_hashes": "pinned_paper_16_sha256",
}
_LOCAL_SUPPORT_CONTRACT_FIELDS = {
    "support_set_scope",
    "support_example_count",
    "support_chunking_semantics",
}


@dataclass(frozen=True)
class InterpBenchBaselineRuntimeConfig:
    """Configuration for official InterpBench baseline invocations."""

    methods: tuple[str, ...]
    case_ids: tuple[str, ...]
    eval_contract: str
    data_size: int
    seed: int
    device: str
    runner_output_root: Path
    model_cache_dir: Path
    threshold: float
    integrated_grad_steps: int
    sp_epochs: int
    sp_learning_rate: float
    sp_regularization: float


def normalize_methods(raw_methods: str | Sequence[str]) -> tuple[str, ...]:
    """Return ordered unique official baseline method IDs."""
    raw_items = raw_methods.split(",") if isinstance(raw_methods, str) else raw_methods
    methods: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        method_id = str(item).strip()
        if not method_id or method_id in seen:
            continue
        if method_id not in OFFICIAL_BASELINE_METHOD_LABELS:
            raise ValueError(
                f"Unsupported official baseline method {method_id!r}. "
                f"Supported methods: {', '.join(SUPPORTED_OFFICIAL_BASELINE_METHODS)}."
            )
        methods.append(method_id)
        seen.add(method_id)
    if not methods:
        raise ValueError("At least one official baseline method must be selected.")
    return tuple(methods)


def run_baseline_case(
    *,
    method_id: str,
    case_id: str,
    config: InterpBenchBaselineRuntimeConfig,
) -> OfficialInterpBenchBaselineResult:
    """Run one case only through the official InterpBench runner adapter."""
    case = load_interpbench_benchmark_case(case_id)
    result = run_official_interpbench_baseline(
        case=case,
        config=OfficialInterpBenchBaselineConfig(
            method_id=method_id,
            output_root=config.runner_output_root / method_id / case_id,
            model_cache_dir=config.model_cache_dir,
            device=config.device,
            data_size=config.data_size,
            seed=config.seed,
            threshold=config.threshold,
            integrated_grad_steps=config.integrated_grad_steps,
            sp_epochs=config.sp_epochs,
            sp_learning_rate=config.sp_learning_rate,
            sp_regularization=config.sp_regularization,
        ),
    )
    if result.method_id != method_id or result.case_id != case_id:
        raise ValueError(
            "Official runner result identity does not match the requested "
            f"method/case pair {method_id!r}/{case_id!r}."
        )
    return result


def _git_text(root: Path, *args: str) -> str:
    return _shared_git_text(root, *args)


def _build_official_source_checkout_provenance() -> dict[str, object]:
    repo_root = get_repo_root().resolve()
    return build_official_source_checkout_provenance(
        repo_root,
        base_source_checkout=build_source_checkout_provenance,
        git_query=_git_text,
    )


def _official_eval_contract_metadata(
    eval_resolution: InterpBenchEvalContractResolution,
    *,
    data_size: int,
) -> dict[str, object]:
    """Keep shared case selection separate from runner-native data sampling."""
    metadata = eval_resolution.metadata_fields(
        split_name=SPLIT_NAME,
        eval_example_count=data_size,
    )
    return {
        key: value
        for key, value in metadata.items()
        if key not in _LOCAL_SUPPORT_CONTRACT_FIELDS
    }


def build_payload(
    *,
    config: InterpBenchBaselineRuntimeConfig,
    eval_resolution: InterpBenchEvalContractResolution,
    results: Sequence[OfficialInterpBenchBaselineResult],
    source_checkout: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build the canonical official-baseline runtime artifact."""
    _validate_result_coverage(config=config, results=results)
    resolved_source_checkout = dict(
        source_checkout
        if source_checkout is not None
        else _build_official_source_checkout_provenance()
    )
    require_clean_official_source_checkout(
        resolved_source_checkout,
        context="Official InterpBench baseline artifact",
    )
    cases = [result.to_dict() for result in results]
    runtime_timings_by_method: dict[str, dict[str, dict[str, object]]] = {}
    model_identity_by_case: dict[str, dict[str, object]] = {}
    for result, case_payload in zip(results, cases, strict=True):
        _validate_result_contract(result)
        model_identity = {
            key: value
            for key, value in result.model_artifacts.items()
            if key != "prematerialization_seconds"
        }
        previous_identity = model_identity_by_case.setdefault(
            result.case_id,
            model_identity,
        )
        if previous_identity != model_identity:
            raise ValueError(
                f"Official runners used inconsistent model artifacts for case "
                f"{result.case_id!r}."
            )
        runtime_timings_by_method.setdefault(result.method_id, {})[result.case_id] = {
            SPLIT_NAME: _official_runtime_timing(case_payload)
        }
    runtime_summary_by_method = {
        method_id: summarize_runtime_timings(
            timings,
            case_ids=config.case_ids,
            split_names=[SPLIT_NAME],
        )
        for method_id, timings in sorted(runtime_timings_by_method.items())
    }
    return {
        "schema_version": BASELINE_RUNTIME_SCHEMA_VERSION,
        "artifact_kind": "official_interpbench_baseline_runtime",
        "benchmark": "interpbench",
        "official_runner_contract": dict(OFFICIAL_RUNNER_CONTRACT),
        "methods": list(config.methods),
        "method_labels": {
            method_id: OFFICIAL_BASELINE_METHOD_LABELS[method_id]
            for method_id in config.methods
        },
        "case_ids": list(config.case_ids),
        "eval_contract": _official_eval_contract_metadata(
            eval_resolution,
            data_size=config.data_size,
        ),
        "config": {
            "example_count": config.data_size,
            "official_data_size": config.data_size,
            "seed": config.seed,
            "seed_scope": "official_runner_config_not_case_sampling",
            "device": config.device,
            "runner_output_root": str(config.runner_output_root),
            "model_cache_dir": str(config.model_cache_dir),
            "threshold": config.threshold,
            "integrated_grad_steps": config.integrated_grad_steps,
            "sp_epochs": config.sp_epochs,
            "sp_learning_rate": config.sp_learning_rate,
            "sp_regularization": config.sp_regularization,
        },
        "environment": runtime_environment_metadata(device=config.device),
        "source_checkout": resolved_source_checkout,
        "cases": cases,
        "runtime_timings_by_method": runtime_timings_by_method,
        "runtime_summary_by_method": runtime_summary_by_method,
    }


def _validate_result_coverage(
    *,
    config: InterpBenchBaselineRuntimeConfig,
    results: Sequence[OfficialInterpBenchBaselineResult],
) -> None:
    expected = {
        (method_id, case_id)
        for method_id in config.methods
        for case_id in config.case_ids
    }
    actual_pairs = [(result.method_id, result.case_id) for result in results]
    actual = set(actual_pairs)
    if len(actual) != len(actual_pairs):
        raise ValueError("Official runner results contain duplicate method/case pairs.")
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            "Official runner results do not exactly cover the configured grid: "
            f"missing={missing}, unexpected={unexpected}."
        )


def _validate_result_contract(result: OfficialInterpBenchBaselineResult) -> None:
    expected_runner = OFFICIAL_RUNNER_CLASS_BY_METHOD[result.method_id]
    expected_config = OFFICIAL_RUNNER_CONFIG_CLASS_BY_METHOD[result.method_id]
    if result.runner_class != expected_runner:
        raise ValueError(
            f"Method {result.method_id!r} must use {expected_runner}, "
            f"not {result.runner_class}."
        )
    if result.runner_config_class != expected_config:
        raise ValueError(
            f"Method {result.method_id!r} must use {expected_config}, "
            f"not {result.runner_config_class}."
        )
    if result.model_loader_class != "InterpBenchModelLoader":
        raise ValueError(
            "Official baseline results must use InterpBenchModelLoader, "
            f"not {result.model_loader_class}."
        )
    if result.device != "cuda:0":
        raise ValueError("Official baseline results must come from CUDA device 'cuda:0'.")
    expected_variant = OFFICIAL_BASELINE_REPORTED_VARIANTS[result.method_id]
    if result.reported_variant != expected_variant:
        raise ValueError(
            f"Method {result.method_id!r} must report variant {expected_variant!r}."
        )
    _validate_model_artifacts(result)


def _validate_model_artifacts(result: OfficialInterpBenchBaselineResult) -> None:
    artifacts = result.model_artifacts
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
    if set(artifacts) != expected_fields:
        raise ValueError("Official baseline result has malformed model provenance.")
    if (
        artifacts.get("repository_id") != OFFICIAL_INTERPBENCH_MODEL_REPOSITORY
        or artifacts.get("declared_revision")
        != OFFICIAL_INTERPBENCH_MODEL_REVISION
        or artifacts.get("resolved_revision")
        != OFFICIAL_INTERPBENCH_MODEL_REVISION
        or artifacts.get("hub_client_version")
        != OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION
        or artifacts.get("cache_policy")
        != dict(OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY)
        or artifacts.get("post_runner_hash_verification") is not True
    ):
        raise ValueError("Official baseline result has unpinned model provenance.")
    prematerialization_seconds = artifacts.get("prematerialization_seconds")
    if (
        isinstance(prematerialization_seconds, bool)
        or not isinstance(prematerialization_seconds, (int, float))
        or not math.isfinite(float(prematerialization_seconds))
        or float(prematerialization_seconds) < 0.0
    ):
        raise ValueError(
            "Official baseline result has invalid model prematerialization timing."
        )
    files = artifacts.get("files")
    expected_hashes = OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE.get(result.case_id)
    if not isinstance(files, Mapping) or set(files) != set(
        OFFICIAL_INTERPBENCH_MODEL_FILES
    ) or expected_hashes is None:
        raise ValueError("Official baseline result has malformed model-file provenance.")
    for role, filename in OFFICIAL_INTERPBENCH_MODEL_FILES.items():
        file_provenance = files.get(role)
        if (
            not isinstance(file_provenance, Mapping)
            or set(file_provenance)
            != {"filename", "relative_path", "sha256", "size_bytes"}
            or file_provenance.get("filename") != filename
            or file_provenance.get("relative_path")
            != f"{result.case_id}/{filename}"
            or file_provenance.get("sha256") != expected_hashes[role]
        ):
            raise ValueError(
                "Official baseline result has incorrect model-file provenance."
            )
        size_bytes = file_provenance.get("size_bytes")
        if (
            isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes <= 0
        ):
            raise ValueError(
                "Official baseline result has invalid model-file size provenance."
            )


def _official_runtime_timing(case_payload: Mapping[str, object]) -> dict[str, object]:
    """Convert one official result runtime into the shared timing envelope."""
    runner = _required_mapping(case_payload.get("official_runner"), "official_runner")
    if runner.get("entrypoint") != OFFICIAL_RUNNER_ENTRYPOINT:
        raise ValueError("Baseline results must use the official model-loader entrypoint.")
    device = _required_mapping(case_payload.get("device"), "device")
    if device.get("torch_device") != "cuda:0":
        raise ValueError("Official baseline results must come from CUDA device 'cuda:0'.")
    runtime = _required_mapping(case_payload.get("runtime"), "runtime")
    if runtime.get("scope") != OFFICIAL_RUNNER_CONTRACT["runtime_scope"]:
        raise ValueError("Official baseline runtime has an unexpected measurement scope.")
    if runtime.get("synchronized_cuda") is not True:
        raise ValueError("Official baseline runtime must synchronize CUDA around the runner.")
    seconds = float(runtime.get("seconds", -1.0))
    if not math.isfinite(seconds) or seconds < 0.0:
        raise ValueError("Official baseline runtime seconds must be finite and nonnegative.")
    return {
        "schema_version": RUNTIME_TIMING_SCHEMA_VERSION,
        "total_s": seconds,
        "stages": {OFFICIAL_RUNTIME_STAGE: seconds},
        "metadata": {
            "split": SPLIT_NAME,
            "scope": OFFICIAL_RUNNER_CONTRACT["runtime_scope"],
            "synchronized_cuda": True,
        },
    }


def _required_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"Official baseline result field {field_name!r} must be a mapping.")
    return value


def render_markdown(payload: Mapping[str, object]) -> str:
    """Render a compact official-runner runtime summary."""
    lines = [
        "# Official InterpBench Baseline Runtime",
        "",
        "| Method | Cases | Timed Cases | Official Runner Runtime (s) | Mean Case Runtime (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    summaries = _required_mapping(
        payload.get("runtime_summary_by_method"), "runtime_summary_by_method"
    )
    labels = _required_mapping(payload.get("method_labels"), "method_labels")
    for method_id, raw_summary in sorted(summaries.items()):
        summary = _required_mapping(raw_summary, f"runtime_summary_by_method.{method_id}")
        timed = int(summary.get("timed_case_count", 0) or 0)
        total = float(summary.get("evaluation_split_total_s", 0.0) or 0.0)
        mean = 0.0 if timed == 0 else total / timed
        lines.append(
            f"| {labels.get(method_id, method_id)} | "
            f"{int(summary.get('case_count', 0) or 0)} | {timed} | "
            f"{total:.6f} | {mean:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run InterpBench baselines through their official runners."
    )
    parser.add_argument(
        "--methods",
        default=",".join(SUPPORTED_OFFICIAL_BASELINE_METHODS),
        help=f"Comma-separated methods from: {', '.join(SUPPORTED_OFFICIAL_BASELINE_METHODS)}.",
    )
    parser.add_argument("--case-ids", default="")
    parser.add_argument(
        "--interpbench-eval-contract",
        default=DEFAULT_INTERPBENCH_EVAL_CONTRACT,
    )
    parser.add_argument(
        "--require-curated-atb",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--data-size", type=int, default=INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT
    )
    parser.add_argument("--seed", type=int, default=INTERPBENCH_CLEAN_SAMPLE_SEED)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runner-output-root", required=True)
    parser.add_argument("--model-cache-dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.025)
    parser.add_argument("--integrated-grad-steps", type=int, default=5)
    parser.add_argument("--sp-epochs", type=int, default=300)
    parser.add_argument("--sp-learning-rate", type=float, default=0.01)
    parser.add_argument("--sp-regularization", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output", default="")
    return parser.parse_args()


def config_from_args(
    args: argparse.Namespace,
    eval_resolution: InterpBenchEvalContractResolution,
) -> InterpBenchBaselineRuntimeConfig:
    """Build and validate one official-baseline runtime configuration."""
    methods = normalize_methods(args.methods)
    if args.device != "cuda:0":
        raise ValueError("Official InterpBench baselines require --device=cuda:0.")
    if int(args.data_size) <= 0:
        raise ValueError("--data-size must be positive.")
    if any(
        method_id.startswith("subnetwork_probing_") for method_id in methods
    ) and int(args.data_size) < 5:
        raise ValueError(
            "--data-size must be at least 5 when Subnetwork Probing is selected."
        )
    if int(args.integrated_grad_steps) <= 0:
        raise ValueError("--integrated-grad-steps must be positive.")
    if int(args.sp_epochs) <= 0:
        raise ValueError("--sp-epochs must be positive.")
    if not math.isfinite(float(args.threshold)) or args.threshold < 0:
        raise ValueError("--threshold must be finite and nonnegative.")
    if not math.isfinite(float(args.sp_learning_rate)) or args.sp_learning_rate <= 0:
        raise ValueError("--sp-learning-rate must be finite and positive.")
    if not math.isfinite(float(args.sp_regularization)) or args.sp_regularization < 0:
        raise ValueError("--sp-regularization must be finite and nonnegative.")
    return InterpBenchBaselineRuntimeConfig(
        methods=methods,
        case_ids=tuple(eval_resolution.case_ids),
        eval_contract=str(eval_resolution.name),
        data_size=int(args.data_size),
        seed=int(args.seed),
        device=str(args.device),
        runner_output_root=Path(args.runner_output_root),
        model_cache_dir=Path(args.model_cache_dir),
        threshold=float(args.threshold),
        integrated_grad_steps=int(args.integrated_grad_steps),
        sp_epochs=int(args.sp_epochs),
        sp_learning_rate=float(args.sp_learning_rate),
        sp_regularization=float(args.sp_regularization),
    )


def run_config(
    config: InterpBenchBaselineRuntimeConfig,
    *,
    eval_resolution: InterpBenchEvalContractResolution,
) -> dict[str, object]:
    """Run every configured method/case pair through the official adapter."""
    preflight_source_checkout = _build_official_source_checkout_provenance()
    require_clean_official_source_checkout(
        preflight_source_checkout,
        context="Official InterpBench baseline preflight",
    )
    try:
        results = [
            run_baseline_case(method_id=method_id, case_id=case_id, config=config)
            for method_id in config.methods
            for case_id in config.case_ids
        ]
    finally:
        postflight_source_checkout = _build_official_source_checkout_provenance()
        require_clean_official_source_checkout(
            postflight_source_checkout,
            context="Official InterpBench baseline postflight",
        )
        if postflight_source_checkout != preflight_source_checkout:
            raise ValueError(
                "Official InterpBench source checkout changed during runner execution."
            )
    return build_payload(
        config=config,
        eval_resolution=eval_resolution,
        results=results,
        source_checkout=postflight_source_checkout,
    )


def main() -> None:
    args = parse_args()
    eval_resolution = resolve_staged_maintained_interpbench_eval_contract(
        raw_case_ids=args.case_ids,
        eval_contract=args.interpbench_eval_contract,
        require_curated_atb=bool(args.require_curated_atb),
    )
    config = config_from_args(args, eval_resolution)
    payload = run_config(config, eval_resolution=eval_resolution)
    atomic_write_json(Path(args.output), payload)
    if args.markdown_output:
        markdown_path = Path(args.markdown_output)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown(payload), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
