"""Thin adapters for InterpBench's official circuit-discovery implementations.

All methods retain the official runners' natural discrete-circuit path.
For the final runtime comparison, EAP and EAP-IG may instead omit a threshold
to stop immediately after the official ``mask_gradient_prune_scores`` call and
expose its complete raw score vector before structural evaluation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib
from importlib import metadata as importlib_metadata
import inspect
import math
from numbers import Integral, Real
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Iterator, Literal, Mapping

import mi.compat  # noqa: F401  -- patch dependencies before InterpBench/IIT imports
import torch

from mi.file_io import sha256_file
from mi.evaluation.official_interpbench_api import (
    OfficialInterpBenchApi,
    load_official_interpbench_api,
)
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_BASELINE_METHOD_LABELS,
    OFFICIAL_BASELINE_REPORTED_VARIANTS,
    OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION,
    OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY,
    OFFICIAL_INTERPBENCH_MODEL_FILES,
    OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
    OFFICIAL_INTERPBENCH_MODEL_REVISION,
    OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE,
    OFFICIAL_RUNNER_ENTRYPOINT,
    SUPPORTED_OFFICIAL_BASELINE_METHODS,
)
from mi.utils.paths import get_repo_root


OFFICIAL_INTERPBENCH_BASELINE_SCHEMA_VERSION = (
    OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION
)
OfficialBaselineMethod = Literal[
    "eap",
    "eap_ig",
    "acdc",
    "subnetwork_probing_nodewise",
    "subnetwork_probing_edgewise",
]
_SUBNETWORK_PROBING_METHODS = frozenset(
    {"subnetwork_probing_nodewise", "subnetwork_probing_edgewise"}
)


@dataclass(frozen=True, kw_only=True)
class OfficialInterpBenchBaselineConfig:
    """Configuration for one invocation of an official InterpBench runner."""

    method_id: OfficialBaselineMethod
    output_root: str | Path
    model_cache_dir: str | Path
    device: str
    data_size: int
    seed: int
    threshold: float | None
    integrated_grad_steps: int
    sp_epochs: int
    sp_learning_rate: float
    sp_regularization: float


@dataclass(frozen=True)
class OfficialInterpBenchBaselineResult:
    """JSON-ready scientific result from one official runner invocation."""

    method_id: str
    method_label: str
    reported_variant: str
    case_id: str
    runner_class: str
    runner_config_class: str
    model_loader_class: str
    output_root: str
    device: str
    cuda_device_name: str
    runtime_seconds: float
    model_artifacts: dict[str, object]
    sampling: dict[str, object]
    official_evaluation: dict[str, object]
    method_runtime_seconds: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the stable artifact representation of this result."""
        payload: dict[str, object] = {
            "schema_version": OFFICIAL_INTERPBENCH_BASELINE_SCHEMA_VERSION,
            "method_id": self.method_id,
            "method_label": self.method_label,
            "reported_variant": self.reported_variant,
            "benchmark": "interpbench",
            "case_id": self.case_id,
            "official_runner": {
                "class": self.runner_class,
                "config_class": self.runner_config_class,
                "model_loader_class": self.model_loader_class,
                "entrypoint": OFFICIAL_RUNNER_ENTRYPOINT,
                "variant_config": {
                    "edgewise": self.reported_variant == "edgewise"
                }
                if self.method_id in _SUBNETWORK_PROBING_METHODS
                else {},
            },
            "output_root": self.output_root,
            "device": {
                "torch_device": self.device,
                "cuda_device_name": self.cuda_device_name,
            },
            "runtime": {
                "scope": f"official_runner.{OFFICIAL_RUNNER_ENTRYPOINT}",
                "synchronized_cuda": True,
                "seconds": self.runtime_seconds,
            },
            "model_artifacts": self.model_artifacts,
            "sampling": self.sampling,
            "official_evaluation": self.official_evaluation,
        }
        if self.method_runtime_seconds is not None:
            payload["method_runtime"] = {
                "scope": "official_runner.run",
                "synchronized_cuda": True,
                "seconds": self.method_runtime_seconds,
                "prepared_inputs_outside_timed_interval": True,
                "official_evaluation_outside_timed_interval": True,
            }
        return payload


@dataclass(frozen=True)
class OfficialInterpBenchAttributionResult:
    """Ephemeral complete EAP scores produced by the official implementation."""

    method_id: str
    method_label: str
    reported_variant: str
    case_id: str
    runner_class: str
    runner_config_class: str
    model_loader_class: str
    output_root: str
    device: str
    cuda_device_name: str
    method_runtime_seconds: float
    model_artifacts: dict[str, object]
    sampling: dict[str, object]
    raw_graph: Any
    scores: torch.Tensor

    def to_dict(self) -> dict[str, object]:
        """Return metadata for the threshold-free attribution output."""
        return {
            "schema_version": OFFICIAL_INTERPBENCH_BASELINE_SCHEMA_VERSION,
            "method_id": self.method_id,
            "method_label": self.method_label,
            "reported_variant": self.reported_variant,
            "benchmark": "interpbench",
            "case_id": self.case_id,
            "official_runner": {
                "class": self.runner_class,
                "config_class": self.runner_config_class,
                "model_loader_class": self.model_loader_class,
                "entrypoint": OFFICIAL_RUNNER_ENTRYPOINT,
                "attribution_callable": (
                    "auto_circuit.prune_algos.mask_gradient."
                    "mask_gradient_prune_scores"
                ),
            },
            "output_root": self.output_root,
            "device": {
                "torch_device": self.device,
                "cuda_device_name": self.cuda_device_name,
            },
            "method_runtime": {
                "scope": "official_eap.mask_gradient_prune_scores",
                "synchronized_cuda": True,
                "seconds": self.method_runtime_seconds,
                "prepared_inputs_outside_timed_interval": True,
                "thresholding_outside_timed_interval": True,
                "official_evaluation_outside_timed_interval": True,
            },
            "method_output": {
                "kind": "complete_raw_edge_score_vector",
                "edge_count": int(self.scores.numel()),
                "threshold": None,
                "edge_count_selection": None,
            },
            "model_artifacts": self.model_artifacts,
            "sampling": self.sampling,
        }


_OfficialInterpBenchApi = OfficialInterpBenchApi
_load_official_interpbench_api = load_official_interpbench_api


@dataclass(frozen=True)
class _MaterializedModelArtifacts:
    """Pinned Hub files materialized before the official runner timer starts."""

    case_id: str
    cache_dir: Path
    resolved_revision: str
    paths: Mapping[str, Path]
    hashes: Mapping[str, str]
    sizes: Mapping[str, int]
    prematerialization_seconds: float
    hub_client_version: str

    def provenance(self) -> dict[str, object]:
        return {
            "repository_id": OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
            "declared_revision": OFFICIAL_INTERPBENCH_MODEL_REVISION,
            "resolved_revision": self.resolved_revision,
            "hub_client_version": self.hub_client_version,
            "cache_policy": dict(OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY),
            "prematerialization_seconds": self.prematerialization_seconds,
            "files": {
                role: {
                    "filename": OFFICIAL_INTERPBENCH_MODEL_FILES[role],
                    "relative_path": (
                        f"{self.case_id}/{OFFICIAL_INTERPBENCH_MODEL_FILES[role]}"
                    ),
                    "sha256": self.hashes[role],
                    "size_bytes": self.sizes[role],
                }
                for role in OFFICIAL_INTERPBENCH_MODEL_FILES
            },
            "post_runner_hash_verification": True,
        }


class _ObservedCaseProxy:
    """Delegate a benchmark case while recording returned dataset cardinalities."""

    def __init__(self, case: Any, *, data_size: int) -> None:
        self._case = case
        self._data_size = int(data_size)
        self._expected_max_samples = int(1.2 * self._data_size)
        self.observations: dict[str, list[dict[str, int]]] = {
            "clean": [],
            "corrupted": [],
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._case, name)

    def get_clean_data(self, *args: Any, **kwargs: Any) -> Any:
        self._validate_request("clean", args=args, kwargs=kwargs)
        dataset = self._case.get_clean_data(*args, **kwargs)
        self._record_dataset("clean", dataset, kwargs=kwargs)
        return dataset

    def get_corrupted_data(self, *args: Any, **kwargs: Any) -> Any:
        self._validate_request("corrupted", args=args, kwargs=kwargs)
        dataset = self._case.get_corrupted_data(*args, **kwargs)
        self._record_dataset("corrupted", dataset, kwargs=kwargs)
        return dataset

    def _validate_request(
        self,
        kind: Literal["clean", "corrupted"],
        *,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> None:
        if args or set(kwargs) != {"max_samples"}:
            raise RuntimeError(
                "The official Subnetwork Probing runner must request its "
                f"{kind} dataset with only the max_samples keyword."
            )
        requested = kwargs["max_samples"]
        if (
            isinstance(requested, bool)
            or not isinstance(requested, Integral)
            or int(requested) != self._expected_max_samples
        ):
            raise RuntimeError(
                "The official Subnetwork Probing runner used an unexpected "
                f"max_samples request for its {kind} dataset."
            )
        if self.observations[kind]:
            raise RuntimeError(
                "The official Subnetwork Probing runner requested its "
                f"{kind} dataset more than once."
            )
        if kind == "corrupted" and len(self.observations["clean"]) != 1:
            raise RuntimeError(
                "The official Subnetwork Probing runner requested its corrupted "
                "dataset before one validated clean dataset."
            )

    def _record_dataset(
        self,
        kind: Literal["clean", "corrupted"],
        dataset: Any,
        *,
        kwargs: Mapping[str, Any],
    ) -> None:
        requested = int(kwargs["max_samples"])
        get_inputs = getattr(dataset, "get_inputs", None)
        get_targets = getattr(dataset, "get_targets", None)
        if not callable(get_inputs) or not callable(get_targets):
            raise RuntimeError(
                "The official Subnetwork Probing dataset does not expose inputs and "
                "targets for observed sample-count validation."
            )
        try:
            dataset_examples = len(dataset)
            input_examples = len(get_inputs())
            target_examples = len(get_targets())
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "The official Subnetwork Probing dataset cardinality is unavailable."
            ) from error
        counts = (dataset_examples, input_examples, target_examples)
        if any(isinstance(value, bool) or value <= 0 for value in counts):
            raise RuntimeError(
                "The official Subnetwork Probing dataset has invalid cardinality."
            )
        if len(set(counts)) != 1:
            raise RuntimeError(
                "The official Subnetwork Probing dataset, input, and target counts "
                "do not agree."
            )
        if dataset_examples > self._expected_max_samples:
            raise RuntimeError(
                "The official Subnetwork Probing "
                f"{kind} dataset exceeds the requested maximum: expected at most "
                f"{self._expected_max_samples} examples, observed {dataset_examples}."
            )
        if kind == "corrupted":
            clean_examples = self.observations["clean"][0]["dataset_examples"]
            if dataset_examples != clean_examples:
                raise RuntimeError(
                    "The official Subnetwork Probing clean and corrupted dataset "
                    "counts do not agree."
                )
        self.observations[kind].append(
            {
                "requested_max_samples": requested,
                "dataset_examples": int(dataset_examples),
                "input_examples": int(input_examples),
                "target_examples": int(target_examples),
            }
        )


def _prematerialize_official_model_artifacts(
    *,
    case_id: str,
    cache_dir: Path,
) -> _MaterializedModelArtifacts:
    """Materialize and hash the pinned model files before reported timing."""
    huggingface_hub = importlib.import_module("huggingface_hub")
    hf_hub_download = getattr(huggingface_hub, "hf_hub_download", None)
    if not callable(hf_hub_download):
        raise RuntimeError("huggingface_hub.hf_hub_download is unavailable.")
    hub_client_version = _require_huggingface_hub_origins(
        module=huggingface_hub,
        hf_hub_download=hf_hub_download,
    )
    started_at = time.perf_counter()
    expected_hashes = OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE.get(case_id)
    if expected_hashes is None:
        raise ValueError(
            f"Case {case_id!r} has no pinned InterpBench model-file hashes and cannot "
            "produce a reported runtime artifact."
        )
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    sizes: dict[str, int] = {}
    resolved_revisions: set[str] = set()
    for role, filename in OFFICIAL_INTERPBENCH_MODEL_FILES.items():
        downloaded = Path(
            hf_hub_download(
                repo_id=OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
                subfolder=case_id,
                filename=filename,
                revision=OFFICIAL_INTERPBENCH_MODEL_REVISION,
                cache_dir=str(cache_dir),
                force_download=False,
            )
        )
        resolved_revision = _snapshot_revision_from_download_path(
            downloaded,
            cache_dir=cache_dir,
        )
        resolved_revisions.add(resolved_revision)
        resolved_path = downloaded.resolve(strict=True)
        try:
            resolved_path.relative_to(cache_dir)
        except ValueError as error:
            raise RuntimeError(
                "The pinned InterpBench model file resolved outside the declared "
                "model cache."
            ) from error
        paths[role] = resolved_path
        hashes[role] = sha256_file(resolved_path)
        if hashes[role] != expected_hashes[role]:
            raise RuntimeError(
                f"The pinned InterpBench {role} file for case {case_id!r} does not "
                "match its declared SHA256 digest."
            )
        sizes[role] = resolved_path.stat().st_size
    prematerialization_seconds = time.perf_counter() - started_at
    if resolved_revisions != {OFFICIAL_INTERPBENCH_MODEL_REVISION}:
        raise RuntimeError(
            "The InterpBench model cache did not resolve the declared Hub revision."
        )
    return _MaterializedModelArtifacts(
        case_id=case_id,
        cache_dir=cache_dir,
        resolved_revision=OFFICIAL_INTERPBENCH_MODEL_REVISION,
        paths=paths,
        hashes=hashes,
        sizes=sizes,
        prematerialization_seconds=float(prematerialization_seconds),
        hub_client_version=hub_client_version,
    )


def _require_huggingface_hub_origins(
    *,
    module: Any,
    hf_hub_download: Callable[..., Any],
) -> str:
    """Require the Hub module and captured download callable from one install."""
    try:
        distribution = importlib_metadata.distribution("huggingface-hub")
        package_root = Path(
            distribution.locate_file("huggingface_hub")
        ).resolve(strict=True)
        raw_module_origin = getattr(module, "__file__", None)
        raw_callable_origin = inspect.getsourcefile(hf_hub_download)
        if not isinstance(raw_module_origin, str) or not raw_module_origin:
            raise ValueError("module origin is unavailable")
        if not isinstance(raw_callable_origin, str) or not raw_callable_origin:
            raise ValueError("callable origin is unavailable")
        module_origin = Path(raw_module_origin).resolve(strict=True)
        callable_origin = Path(raw_callable_origin).resolve(strict=True)
        module_origin.relative_to(package_root)
        callable_origin.relative_to(package_root)
    except (
        AttributeError,
        ImportError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        raise RuntimeError(
            "The huggingface_hub module and captured hf_hub_download callable "
            "must originate from the installed huggingface-hub distribution."
        ) from error
    return distribution.version


def _snapshot_revision_from_download_path(
    path: Path,
    *,
    cache_dir: Path,
) -> str:
    cache_root = Path(os.path.abspath(cache_dir.expanduser()))
    download_path = Path(os.path.abspath(path.expanduser()))
    try:
        relative_path = download_path.relative_to(cache_root)
    except ValueError as error:
        raise RuntimeError(
            "The InterpBench Hub download path resolved outside the declared "
            "cache root."
        ) from error
    expected_repository_dir = (
        f"models--{OFFICIAL_INTERPBENCH_MODEL_REPOSITORY.replace('/', '--')}"
    )
    parts = relative_path.parts
    if (
        len(parts) < 3
        or parts[0] != expected_repository_dir
        or parts[1] != "snapshots"
    ):
        raise RuntimeError(
            "The InterpBench Hub download path does not use the expected repository "
            "snapshot root under the declared cache."
        )
    revision = parts[2]
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise RuntimeError(
            "The InterpBench Hub download path has a malformed resolved revision."
        )
    return revision


@contextmanager
def _pinned_timed_hub_access(
    materialized: _MaterializedModelArtifacts,
) -> Iterator[None]:
    """Force the official loader to use the pinned, pre-materialized local files."""
    loader_module = importlib.import_module(
        "circuits_benchmark.utils.ll_model_loader.interp_bench_model_loader"
    )
    original_download = getattr(loader_module, "hf_hub_download", None)
    if not callable(original_download):
        raise RuntimeError("The official InterpBench Hub loader is unavailable.")
    observed_filenames: list[str] = []

    def pinned_download(
        repo_id: str,
        *,
        subfolder: str,
        filename: str,
        cache_dir: str,
        force_download: bool = False,
        **kwargs: Any,
    ) -> str:
        if kwargs:
            raise RuntimeError(
                "The official InterpBench loader supplied unexpected Hub options."
            )
        if (
            repo_id != OFFICIAL_INTERPBENCH_MODEL_REPOSITORY
            or subfolder != materialized.case_id
            or filename not in OFFICIAL_INTERPBENCH_MODEL_FILES.values()
            or Path(cache_dir).expanduser().resolve() != materialized.cache_dir
            or force_download is not False
        ):
            raise RuntimeError(
                "The official InterpBench loader requested a model artifact outside "
                "the declared pinned-cache contract."
            )
        returned = Path(
            original_download(
                repo_id=repo_id,
                subfolder=subfolder,
                filename=filename,
                cache_dir=cache_dir,
                force_download=False,
                revision=OFFICIAL_INTERPBENCH_MODEL_REVISION,
                local_files_only=True,
            )
        ).resolve(strict=True)
        role = next(
            role
            for role, expected_filename in OFFICIAL_INTERPBENCH_MODEL_FILES.items()
            if expected_filename == filename
        )
        if returned != materialized.paths[role]:
            raise RuntimeError(
                "The timed InterpBench loader resolved a different cached model file."
            )
        observed_filenames.append(filename)
        return str(returned)

    loader_module.hf_hub_download = pinned_download
    try:
        yield
    finally:
        loader_module.hf_hub_download = original_download
    if observed_filenames != list(OFFICIAL_INTERPBENCH_MODEL_FILES.values()):
        raise RuntimeError(
            "The official InterpBench loader did not consume exactly the declared "
            "model and configuration files during the timed call."
        )


def _verify_materialized_model_artifacts_unchanged(
    materialized: _MaterializedModelArtifacts,
) -> None:
    for role, path in materialized.paths.items():
        if path.stat().st_size != materialized.sizes[role]:
            raise RuntimeError(
                "An InterpBench model artifact changed size during runner execution."
            )
        if sha256_file(path) != materialized.hashes[role]:
            raise RuntimeError(
                "An InterpBench model artifact changed content during runner execution."
            )


class _OfficialAttributionScoresReady(Exception):
    """Internal non-error control flow after official EAP score production."""


def run_official_interpbench_baseline(
    *,
    case: Any,
    config: OfficialInterpBenchBaselineConfig,
) -> OfficialInterpBenchBaselineResult | OfficialInterpBenchAttributionResult:
    """Run one baseline through InterpBench's official model-loader entrypoint."""
    _validate_config(config)
    device = _require_exact_cuda_device(config.device)
    case_id = _case_id(case)
    if case_id not in OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE:
        raise ValueError(
            f"Case {case_id!r} has no pinned InterpBench model-file hashes and cannot "
            "produce a reported runtime artifact."
        )
    output_root = Path(config.output_root).expanduser().resolve()
    model_cache_dir = Path(config.model_cache_dir).expanduser().resolve()
    _require_disjoint_roots(output_root=output_root, model_cache_dir=model_cache_dir)
    _require_runtime_roots_outside_superproject(
        output_root=output_root,
        model_cache_dir=model_cache_dir,
    )
    output_root = _create_unique_output_root(output_root)
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    api = _load_official_interpbench_api()
    materialized_model = _prematerialize_official_model_artifacts(
        case_id=case_id,
        cache_dir=model_cache_dir,
    )
    if config.method_id in {"eap", "eap_ig"} and config.threshold is None:
        return _run_official_eap_attribution_scores(
            api=api,
            case=case,
            config=config,
            output_root=output_root,
            model_cache_dir=model_cache_dir,
            materialized_model=materialized_model,
            device=device,
        )
    official_config, runner_class = _build_official_runner_config(
        api=api,
        config=config,
        output_root=output_root,
        case=case,
    )
    reported_variant = _reported_variant_from_official_config(
        method_id=config.method_id,
        official_config=official_config,
    )
    observed_case = (
        _ObservedCaseProxy(case, data_size=int(config.data_size))
        if config.method_id in _SUBNETWORK_PROBING_METHODS
        else None
    )
    runner_case = observed_case if observed_case is not None else case
    runner = runner_class(runner_case, config=official_config)
    model_loader = _build_data_root_model_loader(
        api=api,
        case=runner_case,
        cache_dir=model_cache_dir,
    )

    method_runtime_seconds: float | None = None
    method_call_count = 0
    original_run = runner.run
    had_instance_run = "run" in vars(runner)
    previous_instance_run = vars(runner).get("run")

    def timed_official_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal method_call_count, method_runtime_seconds
        method_call_count += 1
        if method_call_count != 1:
            raise RuntimeError(
                "The official model-loader entrypoint invoked runner.run more than once."
            )
        torch.cuda.synchronize(device)
        started_at = time.perf_counter()
        try:
            return original_run(*args, **kwargs)
        finally:
            torch.cuda.synchronize(device)
            method_runtime_seconds = time.perf_counter() - started_at

    runner.run = timed_official_run
    try:
        with (
            _official_runner_process_context(
                output_root=output_root,
                edgewise_subnetwork_probing=reported_variant == "edgewise",
            ),
            _pinned_timed_hub_access(materialized_model),
        ):
            torch.cuda.synchronize(device)
            entrypoint_started_at = time.perf_counter()
            _circuit, evaluation = getattr(runner, OFFICIAL_RUNNER_ENTRYPOINT)(
                model_loader
            )
            torch.cuda.synchronize(device)
            runtime_seconds = time.perf_counter() - entrypoint_started_at
    finally:
        if had_instance_run:
            runner.run = previous_instance_run
        else:
            del runner.run
    if method_call_count != 1 or method_runtime_seconds is None:
        raise RuntimeError(
            "The official model-loader entrypoint did not invoke runner.run exactly once."
        )
    _verify_materialized_model_artifacts_unchanged(materialized_model)

    return OfficialInterpBenchBaselineResult(
        method_id=config.method_id,
        method_label=OFFICIAL_BASELINE_METHOD_LABELS[config.method_id],
        reported_variant=reported_variant,
        case_id=case_id,
        runner_class=runner_class.__name__,
        runner_config_class=type(official_config).__name__,
        model_loader_class=api.model_loader_class.__name__,
        output_root=str(output_root),
        device=str(device),
        cuda_device_name=torch.cuda.get_device_name(device),
        runtime_seconds=float(runtime_seconds),
        method_runtime_seconds=float(method_runtime_seconds),
        model_artifacts=materialized_model.provenance(),
        sampling=_sampling_metadata(config, observed_case=observed_case),
        official_evaluation=serialize_official_circuit_eval_result(evaluation),
    )


def _run_official_eap_attribution_scores(
    *,
    api: _OfficialInterpBenchApi,
    case: Any,
    config: OfficialInterpBenchBaselineConfig,
    output_root: Path,
    model_cache_dir: Path,
    materialized_model: _MaterializedModelArtifacts,
    device: torch.device,
) -> OfficialInterpBenchAttributionResult:
    """Capture the official EAP score output before thresholding."""
    official_config = api.eap_config_class(
        seed=int(config.seed),
        data_size=int(config.data_size),
        device="cuda:0",
        output_dir=str(output_root),
        using_wandb=False,
        same_size=False,
        threshold=None,
        edge_count=None,
        integrated_grad_steps=(
            int(config.integrated_grad_steps)
            if config.method_id == "eap_ig"
            else None
        ),
    )
    runner_class = api.eap_runner_class
    runner = runner_class.__new__(runner_class)
    runner.case = case
    runner.config = official_config
    runner.args = None
    runner.data_size = official_config.data_size
    runner.edge_count = None
    runner.threshold = None
    runner.integrated_grad_steps = official_config.integrated_grad_steps
    runner.regression_loss_fn = getattr(
        official_config,
        "regression_loss_fn",
        "mae",
    )
    runner.classification_loss_fn = getattr(
        official_config,
        "classification_loss_fn",
        "kl_div",
    )
    runner.normalize_scores = getattr(
        official_config,
        "normalize_scores",
        False,
    )
    model_loader = _build_data_root_model_loader(
        api=api,
        case=case,
        cache_dir=model_cache_dir,
    )

    runner_module = inspect.getmodule(runner_class)
    original_score_callable = (
        None
        if runner_module is None
        else getattr(runner_module, "mask_gradient_prune_scores", None)
    )
    if runner_module is None or not callable(original_score_callable):
        raise RuntimeError(
            "The official EAP runner does not expose its pinned attribution "
            "callable."
        )
    call_count = 0
    method_runtime_seconds: float | None = None
    captured_scores: Any = None
    captured_model: Any = None

    def timed_score_callable(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count, method_runtime_seconds, captured_scores, captured_model
        call_count += 1
        if call_count != 1:
            raise RuntimeError(
                "The official EAP runner invoked its attribution callable more "
                "than once."
            )
        model = kwargs.get("model")
        if model is None:
            raise RuntimeError(
                "The official EAP attribution call did not expose its PatchableModel."
            )
        torch.cuda.synchronize(device)
        started_at = time.perf_counter()
        scores = original_score_callable(*args, **kwargs)
        torch.cuda.synchronize(device)
        method_runtime_seconds = time.perf_counter() - started_at
        captured_scores = scores
        captured_model = model
        raise _OfficialAttributionScoresReady

    setattr(runner_module, "mask_gradient_prune_scores", timed_score_callable)
    try:
        with _pinned_timed_hub_access(materialized_model):
            try:
                getattr(runner, OFFICIAL_RUNNER_ENTRYPOINT)(model_loader)
            except _OfficialAttributionScoresReady:
                pass
            else:
                raise RuntimeError(
                    "The official EAP runner reached thresholding without exposing "
                    "its attribution scores."
                )
    finally:
        setattr(runner_module, "mask_gradient_prune_scores", original_score_callable)
    if (
        call_count != 1
        or method_runtime_seconds is None
        or captured_scores is None
        or captured_model is None
    ):
        raise RuntimeError(
            "The official EAP runner did not produce one complete attribution output."
        )
    _verify_materialized_model_artifacts_unchanged(materialized_model)

    raw_graph, scores = _materialize_official_attribution_output(
        patch_model=captured_model,
        prune_scores=captured_scores,
    )
    return OfficialInterpBenchAttributionResult(
        method_id=config.method_id,
        method_label=OFFICIAL_BASELINE_METHOD_LABELS[config.method_id],
        reported_variant=OFFICIAL_BASELINE_REPORTED_VARIANTS[config.method_id],
        case_id=_case_id(case),
        runner_class=runner_class.__name__,
        runner_config_class=type(official_config).__name__,
        model_loader_class=api.model_loader_class.__name__,
        output_root=str(output_root),
        device=str(device),
        cuda_device_name=torch.cuda.get_device_name(device),
        method_runtime_seconds=float(method_runtime_seconds),
        model_artifacts=materialized_model.provenance(),
        sampling=_sampling_metadata(config, observed_case=None),
        raw_graph=raw_graph,
        scores=scores,
    )


def _materialize_official_attribution_output(
    *,
    patch_model: Any,
    prune_scores: Any,
) -> tuple[Any, torch.Tensor]:
    """Convert the official EAP score mapping to canonical edge order."""
    from mi.graphs.from_auto_circuit import CircuitGraphBuilder
    from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload
    from mi.graphs.raw_graph_artifact import coerce_raw_graph_artifact

    graph_data = CircuitGraphBuilder().build(patch_model)
    score_values: list[torch.Tensor] = []
    for edge_index in range(int(graph_data.num_edges)):
        edge_score = graph_data.idx_to_edge[edge_index].prune_score(prune_scores)
        if not torch.is_tensor(edge_score) or edge_score.numel() != 1:
            raise RuntimeError(
                "Official EAP attribution output is not scalar for every raw edge."
            )
        score_values.append(edge_score.detach().reshape(()).to(device="cpu"))
    scores = torch.stack(score_values)
    if not torch.is_floating_point(scores) or not bool(torch.isfinite(scores).all()):
        raise RuntimeError(
            "Official EAP attribution output contains nonfinite edge scores."
        )
    raw_graph = coerce_raw_graph_artifact(
        build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=graph_data,
        )
    )
    if int(scores.numel()) != int(raw_graph.num_edges):
        raise RuntimeError(
            "Official EAP attribution output does not cover the complete raw graph."
        )
    return raw_graph, scores


def serialize_official_circuit_eval_result(result: Any) -> dict[str, object]:
    """Serialize InterpBench's discrete node and edge confusion sets."""
    return {
        "nodes": _serialize_confusion_partition(result.nodes, item_kind="node"),
        "edges": _serialize_confusion_partition(result.edges, item_kind="edge"),
    }


def _validate_config(config: OfficialInterpBenchBaselineConfig) -> None:
    if config.method_id not in OFFICIAL_BASELINE_METHOD_LABELS:
        raise ValueError(
            f"Unsupported official baseline method {config.method_id!r}. "
            f"Supported methods: {', '.join(SUPPORTED_OFFICIAL_BASELINE_METHODS)}."
        )
    if isinstance(config.data_size, bool) or int(config.data_size) != config.data_size:
        raise ValueError("data_size must be a positive integer.")
    if config.data_size <= 0:
        raise ValueError("data_size must be a positive integer.")
    if config.method_id in _SUBNETWORK_PROBING_METHODS and config.data_size < 5:
        raise ValueError(
            "data_size must be at least 5 for Subnetwork Probing so the official "
            "1.2x sampling split contains a held-out example."
        )
    if isinstance(config.seed, bool) or int(config.seed) != config.seed:
        raise ValueError("seed must be an integer.")
    if config.threshold is None:
        if config.method_id == "acdc":
            raise ValueError("ACDC runtime requires a threshold.")
    elif (
        isinstance(config.threshold, bool)
        or not isinstance(config.threshold, Real)
        or not math.isfinite(float(config.threshold))
        or config.threshold < 0
    ):
        raise ValueError("threshold must be finite and nonnegative.")
    if config.method_id == "eap_ig" and (
        isinstance(config.integrated_grad_steps, bool)
        or int(config.integrated_grad_steps) != config.integrated_grad_steps
        or config.integrated_grad_steps <= 0
    ):
        raise ValueError(
            "integrated_grad_steps must be a positive integer for EAP-IG."
        )
    if isinstance(config.sp_epochs, bool) or int(config.sp_epochs) != config.sp_epochs:
        raise ValueError("sp_epochs must be a positive integer.")
    if config.sp_epochs <= 0:
        raise ValueError("sp_epochs must be a positive integer.")
    if (
        isinstance(config.sp_learning_rate, bool)
        or not isinstance(config.sp_learning_rate, Real)
        or not math.isfinite(float(config.sp_learning_rate))
        or config.sp_learning_rate <= 0
    ):
        raise ValueError("sp_learning_rate must be finite and positive.")
    if (
        isinstance(config.sp_regularization, bool)
        or not isinstance(config.sp_regularization, Real)
        or not math.isfinite(float(config.sp_regularization))
        or config.sp_regularization < 0
    ):
        raise ValueError("sp_regularization must be finite and nonnegative.")


def _require_exact_cuda_device(device_text: str) -> torch.device:
    try:
        device = torch.device(device_text)
    except (RuntimeError, ValueError, TypeError) as error:
        raise ValueError(f"Invalid device {device_text!r}.") from error
    if device != torch.device("cuda:0"):
        raise ValueError(
            "Official InterpBench baselines require the exact allocated device "
            "'cuda:0'."
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Official InterpBench baselines require exactly one visible CUDA GPU."
        )
    return device


def _create_unique_output_root(raw_output_root: str | Path) -> Path:
    output_root = Path(raw_output_root).expanduser().resolve()
    try:
        output_root.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(
            f"Official InterpBench output root already exists: {output_root}. "
            "Each runner invocation requires a new output root because the official "
            "runners replace method-specific output directories."
        ) from error
    return output_root


def _require_disjoint_roots(*, output_root: Path, model_cache_dir: Path) -> None:
    if (
        output_root == model_cache_dir
        or output_root in model_cache_dir.parents
        or model_cache_dir in output_root.parents
    ):
        raise ValueError(
            "output_root and model_cache_dir must be disjoint paths so an official "
            "runner cannot replace or mix with the reusable model cache."
        )


def _require_runtime_roots_outside_superproject(
    *,
    output_root: Path,
    model_cache_dir: Path,
) -> None:
    repo_root = get_repo_root().resolve()
    for field_name, path in (
        ("output_root", output_root),
        ("model_cache_dir", model_cache_dir),
    ):
        if path == repo_root or repo_root in path.parents:
            raise ValueError(
                f"{field_name} must be outside the superproject so official runner "
                "state cannot bypass whole-worktree cleanliness checks."
            )


def _case_id(case: Any) -> str:
    get_name = getattr(case, "get_name", None)
    if not callable(get_name):
        raise TypeError("case must provide the official BenchmarkCase.get_name() method.")
    case_id = str(get_name())
    if not case_id:
        raise ValueError("The official InterpBench case name must not be empty.")
    return case_id


def _build_data_root_model_loader(
    *,
    api: _OfficialInterpBenchApi,
    case: Any,
    cache_dir: Path,
) -> Any:
    # The pinned InterpBenchModelLoader.__init__ only initializes LLModelLoader and
    # creates results/hf_cache inside the dependency checkout. Preserve its official
    # loading methods while redirecting that one repository-specific storage choice.
    model_loader = api.model_loader_class.__new__(api.model_loader_class)
    api.base_model_loader_class.__init__(model_loader, case)
    model_loader.cache_dir = str(cache_dir)
    return model_loader


@contextmanager
def _official_runner_process_context(
    *,
    output_root: Path,
    edgewise_subnetwork_probing: bool,
) -> Iterator[None]:
    """Contain the pinned edgewise runner's temporary file in its output root."""
    if not edgewise_subnetwork_probing:
        yield
        return

    previous_cwd = Path.cwd()
    previous_wandb_dir = os.environ.get("WANDB_DIR")
    os.environ["WANDB_DIR"] = str(output_root)
    os.chdir(output_root)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        if previous_wandb_dir is None:
            os.environ.pop("WANDB_DIR", None)
        else:
            os.environ["WANDB_DIR"] = previous_wandb_dir


def _build_official_runner_config(
    *,
    api: _OfficialInterpBenchApi,
    config: OfficialInterpBenchBaselineConfig,
    output_root: Path,
    case: Any,
) -> tuple[Any, type]:
    common = {
        "seed": int(config.seed),
        "data_size": int(config.data_size),
        "device": "cuda:0",
        "output_dir": str(output_root),
        "using_wandb": False,
        "same_size": False,
    }
    if config.method_id in {"eap", "eap_ig"}:
        if config.threshold is None:
            raise ValueError(
                "Threshold-free EAP must use the attribution-output path."
            )
        official_config = api.eap_config_class(
            **common,
            threshold=float(config.threshold),
            edge_count=None,
            integrated_grad_steps=(
                int(config.integrated_grad_steps)
                if config.method_id == "eap_ig"
                else None
            ),
        )
        return official_config, api.eap_runner_class
    if config.method_id == "acdc":
        official_config = api.acdc_config_class(
            **common,
            threshold=float(config.threshold),
        )
        return official_config, api.acdc_runner_class

    official_config = api.sp_config_class(
        **common,
        edgewise=config.method_id == "subnetwork_probing_edgewise",
        epochs=int(config.sp_epochs),
        lr=float(config.sp_learning_rate),
        lambda_reg=float(config.sp_regularization),
        metric="kl" if bool(case.is_categorical()) else "l2",
        wandb_mode="disabled",
        wandb_dir=str(output_root / "wandb"),
    )
    return official_config, api.sp_runner_class


def _reported_variant_from_official_config(
    *,
    method_id: str,
    official_config: Any,
) -> str:
    expected_variant = OFFICIAL_BASELINE_REPORTED_VARIANTS[method_id]
    if method_id not in _SUBNETWORK_PROBING_METHODS:
        return expected_variant
    observed_edgewise = getattr(official_config, "edgewise", None)
    expected_edgewise = method_id == "subnetwork_probing_edgewise"
    if not isinstance(observed_edgewise, bool) or observed_edgewise != expected_edgewise:
        raise RuntimeError(
            f"Official {method_id!r} configuration does not expose the required "
            f"edgewise={expected_edgewise} variant."
        )
    return expected_variant


def _sampling_metadata(
    config: OfficialInterpBenchBaselineConfig,
    *,
    observed_case: _ObservedCaseProxy | None,
) -> dict[str, object]:
    data_size = int(config.data_size)
    sampling: dict[str, object] = {
        "official_data_size": data_size,
        "runner_config_seed": int(config.seed),
        "case_sampling_seed_scope": "official_case_defaults",
    }
    if config.method_id not in _SUBNETWORK_PROBING_METHODS:
        sampling.update(
            {
                "requested_clean_examples": data_size,
                "requested_corrupted_examples": data_size,
            }
        )
        return sampling

    if observed_case is None:
        raise RuntimeError(
            "Subnetwork Probing sample counts were not observed from the official "
            "runner."
        )
    clean_observations = observed_case.observations["clean"]
    corrupted_observations = observed_case.observations["corrupted"]
    if len(clean_observations) != 1 or len(corrupted_observations) != 1:
        raise RuntimeError(
            "The official Subnetwork Probing runner must make exactly one clean and "
            "one corrupted dataset request."
        )
    clean = clean_observations[0]
    corrupted = corrupted_observations[0]
    requested_total = int(1.2 * data_size)
    if (
        clean["requested_max_samples"] != requested_total
        or corrupted["requested_max_samples"] != requested_total
    ):
        raise RuntimeError(
            "The official Subnetwork Probing runner used an unexpected max_samples "
            "request."
        )
    clean_total = clean["dataset_examples"]
    corrupted_total = corrupted["dataset_examples"]
    if clean_total != corrupted_total:
        raise RuntimeError(
            "The official Subnetwork Probing clean and corrupted dataset counts do "
            "not agree."
        )
    if clean_total <= 0 or clean_total > requested_total:
        raise RuntimeError(
            "The official Subnetwork Probing runner returned an invalid observed "
            "dataset pool."
        )
    training_examples = min(data_size, clean_total)
    heldout_examples = max(clean_total - data_size, 0)
    sampling.update(
        {
            "observed_clean_request": dict(clean),
            "observed_corrupted_request": dict(corrupted),
            "observed_native_sp_slices": {
                "training_clean_examples": training_examples,
                "training_corrupted_examples": training_examples,
                "heldout_clean_examples": heldout_examples,
                "heldout_corrupted_examples": heldout_examples,
            },
        }
    )
    return sampling


def _serialize_confusion_partition(
    partition: Any,
    *,
    item_kind: Literal["node", "edge"],
) -> dict[str, object]:
    serialized: dict[str, object] = {}
    serializer: Callable[[Any], dict[str, object]] = (
        _serialize_node if item_kind == "node" else _serialize_edge
    )
    for field_name in (
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    ):
        raw_items = getattr(partition, field_name)
        items = sorted((serializer(item) for item in raw_items), key=_json_sort_key)
        serialized[field_name] = items
        serialized[f"{field_name}_count"] = len(items)
    serialized["tpr"] = _serialize_rate(getattr(partition, "tpr"))
    serialized["fpr"] = _serialize_rate(getattr(partition, "fpr"))
    return serialized


def _serialize_node(node: Any) -> dict[str, object]:
    name = getattr(node, "name", None)
    index = getattr(node, "index", None)
    if not isinstance(name, str) or not name:
        raise TypeError("Official circuit nodes must provide a non-empty string name.")
    if index is not None:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("Official circuit node indices must be integers or None.")
        index = int(index)
    return {"name": name, "index": index}


def _serialize_edge(edge: Any) -> dict[str, object]:
    if not isinstance(edge, tuple) or len(edge) != 2:
        raise TypeError("Official circuit edges must be (source, target) node tuples.")
    return {
        "source": _serialize_node(edge[0]),
        "target": _serialize_node(edge[1]),
    }


def _serialize_rate(value: Any) -> float | str:
    if isinstance(value, str):
        if value != "N/A":
            raise ValueError(f"Unsupported official evaluation rate {value!r}.")
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("Official evaluation rates must be finite numbers or 'N/A'.")
    rate = float(value)
    if not math.isfinite(rate):
        raise ValueError("Official evaluation rates must be finite numbers or 'N/A'.")
    return rate


def _json_sort_key(value: dict[str, object]) -> str:
    return repr(value)
