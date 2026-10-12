"""Run InterpBench's baseline methods on InterpBench case models."""

from __future__ import annotations

import hashlib
import inspect
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import torch

# Patch dependencies before importing InterpBench and IIT.
import mi.compat  # noqa: F401
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_BASELINE_METHOD_LABELS,
    OFFICIAL_BASELINE_REPORTED_VARIANTS,
    OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION,
    OFFICIAL_INTERPBENCH_MODEL_SOURCE,
    OFFICIAL_RUNNER_ENTRYPOINT,
    SUPPORTED_OFFICIAL_BASELINE_METHODS,
)
from mi.evaluation.official_interpbench_api import (
    OfficialInterpBenchApi,
    load_official_interpbench_api,
)

OFFICIAL_INTERPBENCH_BASELINE_SCHEMA_VERSION = OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION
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
    """Settings for one run of an InterpBench baseline runner."""

    method_id: OfficialBaselineMethod
    output_root: str | Path
    device: str
    data_size: int
    seed: int
    threshold: float | None
    # Number of integration steps for EAP-IG. Other methods ignore it.
    integrated_grad_steps: int | None
    sp_epochs: int
    sp_learning_rate: float
    sp_regularization: float
    clean_data_seed: int | None = None
    corrupted_data_seed: int | None = None


@dataclass(frozen=True)
class OfficialInterpBenchBaselineResult:
    """Result of one InterpBench runner call that returns a thresholded circuit."""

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
    sampling: dict[str, object]
    official_evaluation: dict[str, object]
    method_runtime_seconds: float | None = None

    def to_dict(self) -> dict[str, object]:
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
                "model_source": OFFICIAL_INTERPBENCH_MODEL_SOURCE,
                "variant_config": {"edgewise": self.reported_variant == "edgewise"}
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
    """EAP or EAP-IG scores for every edge, computed by InterpBench's EAP runner."""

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
    sampling: dict[str, object]
    raw_graph: Any
    scores: torch.Tensor

    def to_dict(self) -> dict[str, object]:
        """Return the metadata of the scores as a JSON-compatible dictionary."""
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
                "model_source": OFFICIAL_INTERPBENCH_MODEL_SOURCE,
                "attribution_callable": (
                    "auto_circuit.prune_algos.mask_gradient.mask_gradient_prune_scores"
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
            "sampling": self.sampling,
        }


_OfficialInterpBenchApi = OfficialInterpBenchApi
_load_official_interpbench_api = load_official_interpbench_api


class StagedInterpBenchModelLoader:
    """Model loader that gives InterpBench runners the local case models.

    The class implements the interface of InterpBench's model loaders and loads
    models with ``load_interpbench_task``.
    """

    def __init__(self, case: Any) -> None:
        self.case = case

    def get_output_suffix(self) -> str:
        return str(self)

    def __repr__(self) -> str:
        return str(self)

    def __str__(self) -> str:
        return "interp_bench"

    def load_ll_model_and_correspondence(
        self,
        device: str,
        output_dir: str | None = None,
        same_size: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """Return the case's correspondence and its low-level model."""
        from mi.data.interpbench import load_interpbench_task

        del output_dir
        if same_size:
            raise ValueError(
                "Expected same_size=False, because InterpBench models differ in size "
                "from their high-level models."
            )
        task = load_interpbench_task(_case_id(self.case), device=str(device))
        hl_ll_corr = self.case.get_correspondence(*args, **kwargs)
        return hl_ll_corr, task.model


class _ObservedCaseProxy:
    """Wrap a benchmark case and record the size of each dataset that it returns."""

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
                "InterpBench's Subnetwork Probing runner must request its "
                f"{kind} dataset with only the max_samples keyword."
            )
        requested = kwargs["max_samples"]
        if (
            isinstance(requested, bool)
            or not isinstance(requested, Integral)
            or int(requested) != self._expected_max_samples
        ):
            raise RuntimeError(
                "InterpBench's Subnetwork Probing runner used an unexpected "
                f"max_samples request for its {kind} dataset."
            )
        if self.observations[kind]:
            raise RuntimeError(
                "InterpBench's Subnetwork Probing runner requested its "
                f"{kind} dataset more than once."
            )
        if kind == "corrupted" and len(self.observations["clean"]) != 1:
            raise RuntimeError(
                "InterpBench's Subnetwork Probing runner requested its corrupted "
                "dataset before its clean dataset."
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
                "The Subnetwork Probing dataset does not provide "
                "get_inputs() and get_targets()."
            )
        try:
            dataset_examples = len(dataset)
            input_examples = len(get_inputs())
            target_examples = len(get_targets())
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "The size of the Subnetwork Probing dataset is unavailable."
            ) from error
        counts = (dataset_examples, input_examples, target_examples)
        if any(isinstance(value, bool) or value <= 0 for value in counts):
            raise RuntimeError("The Subnetwork Probing dataset has an invalid size.")
        if len(set(counts)) != 1:
            raise RuntimeError(
                "The Subnetwork Probing dataset, input, and target counts do not agree."
            )
        if dataset_examples > self._expected_max_samples:
            raise RuntimeError(
                "The Subnetwork Probing "
                f"{kind} dataset exceeds the requested maximum: expected at most "
                f"{self._expected_max_samples} examples, observed {dataset_examples}."
            )
        if kind == "corrupted":
            clean_examples = self.observations["clean"][0]["dataset_examples"]
            if dataset_examples != clean_examples:
                raise RuntimeError(
                    "The Subnetwork Probing clean and corrupted dataset "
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


def _tensor_content_sha256(value: Any, *, field: str) -> str:
    """Return the SHA-256 hash of a dense tensor's dtype, shape, and bytes."""
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise RuntimeError(f"ACDC {field} must be one dense tensor.")
    tensor = value.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(int(size) for size in tensor.shape)).encode("ascii"))
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class _SeededACDCCaseProxy:
    """Wrap a benchmark case so that ACDC uses ``clean_seed`` and ``corrupted_seed`` for its data."""

    def __init__(self, case: Any, *, clean_seed: int, corrupted_seed: int) -> None:
        self._case = case
        self.clean_seed = int(clean_seed)
        self.corrupted_seed = int(corrupted_seed)
        self.observations: dict[str, dict[str, object]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._case, name)

    def get_clean_data(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_data("clean", self.clean_seed, args=args, kwargs=kwargs)

    def get_corrupted_data(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_data(
            "corrupted", self.corrupted_seed, args=args, kwargs=kwargs
        )

    def _get_data(
        self,
        kind: Literal["clean", "corrupted"],
        seed: int,
        *,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if args or set(kwargs) != {"max_samples"}:
            raise RuntimeError(
                f"InterpBench's ACDC runner used an unexpected {kind} data request."
            )
        if kind in self.observations:
            raise RuntimeError(
                f"InterpBench's ACDC runner requested {kind} data more than once."
            )
        fetch = getattr(self._case, f"get_{kind}_data")
        dataset = fetch(max_samples=kwargs["max_samples"], seed=seed)
        inputs = dataset.get_inputs()
        targets = dataset.get_targets()
        self.observations[kind] = {
            "seed": seed,
            "requested_max_samples": int(kwargs["max_samples"]),
            "dataset_examples": len(dataset),
            "inputs_sha256": _tensor_content_sha256(inputs, field=f"{kind} inputs"),
            "targets_sha256": _tensor_content_sha256(targets, field=f"{kind} targets"),
        }
        return dataset


class _OfficialCategoricalDatasetProxy:
    """Wrap a dataset so that ``get_targets`` returns one-hot targets."""

    def __init__(self, dataset: Any, targets: torch.Tensor) -> None:
        self._dataset = dataset
        self._targets = targets

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def __len__(self) -> int:
        return len(self._dataset)

    def get_targets(self) -> torch.Tensor:
        return self._targets


class _OfficialCategoricalCaseProxy:
    """Wrap a benchmark case so that its categorical datasets return one-hot targets."""

    def __init__(self, case: Any) -> None:
        self._case = case
        self._categorical = bool(case.is_categorical())
        self._num_classes: int | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._case, name)

    def get_clean_data(self, *args: Any, **kwargs: Any) -> Any:
        return self._prepare_dataset(self._case.get_clean_data(*args, **kwargs))

    def get_corrupted_data(self, *args: Any, **kwargs: Any) -> Any:
        return self._prepare_dataset(self._case.get_corrupted_data(*args, **kwargs))

    def _prepare_dataset(self, dataset: Any) -> Any:
        if not self._categorical:
            return dataset
        targets = dataset.get_targets()
        if isinstance(targets, list):
            return dataset
        if not isinstance(targets, torch.Tensor):
            raise TypeError("Categorical targets must be a tensor.")
        if targets.ndim == 3:
            return dataset
        integer_dtypes = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        if targets.ndim != 2 or targets.dtype not in integer_dtypes:
            raise ValueError(
                "Categorical targets must contain integer class IDs or one-hot vectors."
            )
        if targets.shape[1] == 0:
            raise ValueError("Categorical targets have no sequence positions.")
        target_ids = targets.to(dtype=torch.long).clone()
        target_ids[:, 0] = 0
        if torch.any(target_ids[:, 1:] < 0):
            raise ValueError(
                "InterpBench baselines do not support masked categorical targets "
                "after BOS."
            )
        num_classes = self._output_class_count()
        if torch.any(target_ids >= num_classes):
            raise ValueError("Categorical target IDs exceed the model output classes.")
        one_hot = torch.nn.functional.one_hot(
            target_ids,
            num_classes=num_classes,
        ).float()
        return _OfficialCategoricalDatasetProxy(dataset, one_hot)

    def _output_class_count(self) -> int:
        if self._num_classes is None:
            high_level_model = self._case.get_hl_model(device="cpu")
            self._num_classes = int(high_level_model.cfg.d_vocab_out)
            if self._num_classes <= 0:
                raise ValueError(
                    "Categorical baselines require a positive output class count."
                )
        return self._num_classes


class _OfficialAttributionScoresReady(Exception):
    """Raised to stop the EAP runner after it computes the edge scores."""


def run_official_interpbench_baseline(
    *,
    case: Any,
    config: OfficialInterpBenchBaselineConfig,
) -> OfficialInterpBenchBaselineResult | OfficialInterpBenchAttributionResult:
    """Run one baseline method on one case with InterpBench's runner.

    If EAP or EAP-IG has no threshold, the function returns the score of every edge
    as an ``OfficialInterpBenchAttributionResult``.
    Otherwise, the function writes the circuit to ``native_circuit.json`` and
    returns an ``OfficialInterpBenchBaselineResult``.
    """
    _validate_config(config)
    device = _require_exact_cuda_device(config.device)
    case_id = _case_id(case)
    output_root = _create_unique_output_root(config.output_root)

    api = _load_official_interpbench_api(config.method_id)
    if config.method_id in {"eap", "eap_ig"} and config.threshold is None:
        return _run_official_eap_attribution_scores(
            api=api,
            case=case,
            config=config,
            output_root=output_root,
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
    categorical_case = _OfficialCategoricalCaseProxy(case)
    observed_case = (
        _ObservedCaseProxy(categorical_case, data_size=int(config.data_size))
        if config.method_id in _SUBNETWORK_PROBING_METHODS
        else None
    )
    seeded_acdc_case = (
        _SeededACDCCaseProxy(
            categorical_case,
            clean_seed=int(config.clean_data_seed),
            corrupted_seed=int(config.corrupted_data_seed),
        )
        if config.method_id == "acdc" and config.clean_data_seed is not None
        else None
    )
    runner_case = observed_case or seeded_acdc_case or categorical_case
    runner = runner_class(runner_case, config=official_config)
    model_loader = StagedInterpBenchModelLoader(runner_case)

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
                "run_using_model_loader called runner.run more than once."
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
            _retain_sp_training(runner_class, config.method_id, output_root),
        ):
            torch.cuda.synchronize(device)
            entrypoint_started_at = time.perf_counter()
            circuit, evaluation = getattr(runner, OFFICIAL_RUNNER_ENTRYPOINT)(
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
            "run_using_model_loader did not call runner.run exactly once."
        )

    from mi.file_io import atomic_write_json

    atomic_write_json(
        output_root / "native_circuit.json",
        {
            "nodes": sorted(map(_serialize_node, circuit.nodes), key=_json_sort_key),
            "edges": sorted(map(_serialize_edge, circuit.edges), key=_json_sort_key),
        },
    )

    return OfficialInterpBenchBaselineResult(
        method_id=config.method_id,
        method_label=OFFICIAL_BASELINE_METHOD_LABELS[config.method_id],
        reported_variant=reported_variant,
        case_id=case_id,
        runner_class=runner_class.__name__,
        runner_config_class=type(official_config).__name__,
        model_loader_class=type(model_loader).__name__,
        output_root=str(output_root),
        device=str(device),
        cuda_device_name=torch.cuda.get_device_name(device),
        runtime_seconds=float(runtime_seconds),
        method_runtime_seconds=float(method_runtime_seconds),
        sampling=_sampling_metadata(
            config,
            observed_case=observed_case,
            seeded_acdc_case=seeded_acdc_case,
        ),
        official_evaluation=serialize_official_circuit_eval_result(evaluation),
    )


@contextmanager
def _retain_sp_training(
    runner_class: type, method_id: str, output_root: Path
) -> Iterator[None]:
    """Save Subnetwork Probing gate logits and training losses to ``native_gates.pt``.

    The file also holds the gate logits every 100 epochs.
    """
    if method_id not in _SUBNETWORK_PROBING_METHODS:
        yield
        return
    module = inspect.getmodule(runner_class)
    edgewise = method_id == "subnetwork_probing_edgewise"
    name = "train_edge_sp" if edgewise else "train_sp"
    original_train = getattr(module, name)
    retained: dict[str, Any] | None = None

    def train_and_retain(*args: Any, **kwargs: Any) -> Any:
        nonlocal retained
        model = kwargs["masked_model"]
        data = kwargs["all_task_things"]
        config = kwargs["args"]
        original_metric = data.validation_metric
        original_regularizer = model.regularization_loss
        losses: list[torch.Tensor] = []
        trajectory: dict[int, dict[str, torch.Tensor]] = {}
        last_metric: torch.Tensor | None = None
        parameters = model._mask_parameter_dict if edgewise else model._mask_logits_dict

        def observe_metric(*metric_args: Any, **metric_kwargs: Any) -> torch.Tensor:
            nonlocal last_metric
            value = original_metric(*metric_args, **metric_kwargs)
            last_metric = value.detach()
            return value

        def observe_regularizer() -> torch.Tensor:
            value = original_regularizer()
            if last_metric is None:
                raise RuntimeError(
                    "Subnetwork Probing computed the regularization loss before the task loss."
                )
            if len(losses) % 100 == 0:
                trajectory[len(losses)] = {
                    key: parameter.detach().clone()
                    for key, parameter in parameters.items()
                }
            losses.append(torch.stack((last_metric, value.detach())))
            return value

        data.validation_metric = observe_metric
        model.regularization_loss = observe_regularizer
        try:
            trained, diagnostics = original_train(*args, **kwargs)
        finally:
            data.validation_metric = original_metric
            del model.regularization_loss
        parameters = (
            trained._mask_parameter_dict if edgewise else trained._mask_logits_dict
        )
        if len(losses) != int(config.epochs):
            raise RuntimeError(
                "Expected one Subnetwork Probing training loss per epoch."
            )
        trajectory[len(losses)] = {
            key: parameter.detach().clone() for key, parameter in parameters.items()
        }
        retained = {
            "method_id": method_id,
            "logits": {key: value.detach() for key, value in parameters.items()},
            "beta": float(trained.beta),
            "gamma": float(trained.gamma),
            "zeta": float(trained.zeta),
            "parents": trained.hook_point_to_parents if edgewise else {},
            "training_losses": losses,
            "training_loss_columns": ["task_target_loss", "regularization"],
            "regularization_coefficient": float(config.lambda_reg),
            "trajectory": trajectory,
        }
        return trained, diagnostics

    setattr(module, name, train_and_retain)
    try:
        yield
    finally:
        setattr(module, name, original_train)
    if retained is None:
        raise RuntimeError(
            "InterpBench's Subnetwork Probing runner did not return trained gates."
        )
    retained["logits"] = {key: value.cpu() for key, value in retained["logits"].items()}
    retained["training_losses"] = torch.stack(retained["training_losses"]).cpu()
    retained["trajectory"] = {
        epoch: {key: value.cpu() for key, value in logits.items()}
        for epoch, logits in retained["trajectory"].items()
    }
    torch.save(retained, output_root / "native_gates.pt")


def _run_official_eap_attribution_scores(
    *,
    api: _OfficialInterpBenchApi,
    case: Any,
    config: OfficialInterpBenchBaselineConfig,
    output_root: Path,
    device: torch.device,
) -> OfficialInterpBenchAttributionResult:
    """Run InterpBench's EAP runner and return its edge scores before thresholding.

    The runtime covers only the call to ``mask_gradient_prune_scores``.
    """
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
            int(config.integrated_grad_steps) if config.method_id == "eap_ig" else None
        ),
    )
    runner_case = _OfficialCategoricalCaseProxy(case)
    runner_class = api.eap_runner_class
    runner = runner_class.__new__(runner_class)
    runner.case = runner_case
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
    model_loader = StagedInterpBenchModelLoader(runner_case)

    runner_module = inspect.getmodule(runner_class)
    original_score_callable = (
        None
        if runner_module is None
        else getattr(runner_module, "mask_gradient_prune_scores", None)
    )
    if runner_module is None or not callable(original_score_callable):
        raise RuntimeError(
            "The module of InterpBench's EAP runner has no mask_gradient_prune_scores function."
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
                "InterpBench's EAP runner called mask_gradient_prune_scores more "
                "than once."
            )
        model = kwargs.get("model")
        if model is None:
            raise RuntimeError(
                "InterpBench's EAP runner did not pass a model to "
                "mask_gradient_prune_scores."
            )
        torch.cuda.synchronize(device)
        started_at = time.perf_counter()
        scores = original_score_callable(*args, **kwargs)
        torch.cuda.synchronize(device)
        method_runtime_seconds = time.perf_counter() - started_at
        captured_scores = scores
        captured_model = model
        raise _OfficialAttributionScoresReady

    runner_module.mask_gradient_prune_scores = timed_score_callable
    try:
        try:
            getattr(runner, OFFICIAL_RUNNER_ENTRYPOINT)(model_loader)
        except _OfficialAttributionScoresReady:
            pass
        else:
            raise RuntimeError(
                "InterpBench's EAP runner finished without computing edge scores."
            )
    finally:
        runner_module.mask_gradient_prune_scores = original_score_callable
    if (
        call_count != 1
        or method_runtime_seconds is None
        or captured_scores is None
        or captured_model is None
    ):
        raise RuntimeError("InterpBench's EAP runner did not return edge scores.")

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
        model_loader_class=type(model_loader).__name__,
        output_root=str(output_root),
        device=str(device),
        cuda_device_name=torch.cuda.get_device_name(device),
        method_runtime_seconds=float(method_runtime_seconds),
        sampling=_sampling_metadata(config, observed_case=None),
        raw_graph=raw_graph,
        scores=scores,
    )


def _materialize_official_attribution_output(
    *,
    patch_model: Any,
    prune_scores: Any,
) -> tuple[Any, torch.Tensor]:
    """Return the raw graph and its EAP edge scores in raw graph edge order."""
    from mi.graphs.from_auto_circuit import CircuitGraphBuilder
    from mi.graphs.raw_graph_artifact import coerce_raw_graph_artifact
    from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload

    graph_data = CircuitGraphBuilder().build(patch_model)
    score_values: list[torch.Tensor] = []
    for edge_index in range(int(graph_data.num_edges)):
        edge_score = graph_data.idx_to_edge[edge_index].prune_score(prune_scores)
        if not torch.is_tensor(edge_score) or edge_score.numel() != 1:
            raise RuntimeError("Expected one scalar EAP score per raw edge.")
        score_values.append(edge_score.detach().reshape(()).to(device="cpu"))
    scores = torch.stack(score_values)
    if not torch.is_floating_point(scores) or not bool(torch.isfinite(scores).all()):
        raise RuntimeError("EAP edge scores must be finite.")
    raw_graph = coerce_raw_graph_artifact(
        build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=graph_data,
        )
    )
    if int(scores.numel()) != int(raw_graph.num_edges):
        raise RuntimeError(
            "The number of EAP scores does not match the number of raw edges."
        )
    return raw_graph, scores


def serialize_official_circuit_eval_result(result: Any) -> dict[str, object]:
    """Return InterpBench's node and edge confusion sets and rates as a dictionary."""
    return {
        "nodes": _serialize_confusion_partition(result.nodes, item_kind="node"),
        "edges": _serialize_confusion_partition(result.edges, item_kind="edge"),
    }


def _validate_config(config: OfficialInterpBenchBaselineConfig) -> None:
    if config.method_id not in OFFICIAL_BASELINE_METHOD_LABELS:
        raise ValueError(
            f"Unknown baseline method {config.method_id!r}. "
            f"Expected one of: {', '.join(SUPPORTED_OFFICIAL_BASELINE_METHODS)}."
        )
    if isinstance(config.data_size, bool) or int(config.data_size) != config.data_size:
        raise ValueError("data_size must be a positive integer.")
    if config.data_size <= 0:
        raise ValueError("data_size must be a positive integer.")
    if config.method_id in _SUBNETWORK_PROBING_METHODS and config.data_size < 5:
        raise ValueError(
            "data_size must be at least 5 for Subnetwork Probing, so that InterpBench's "
            "test split of its sampled examples is not empty."
        )
    data_seeds = (config.clean_data_seed, config.corrupted_data_seed)
    if (data_seeds[0] is None) != (data_seeds[1] is None):
        raise ValueError(
            "clean_data_seed and corrupted_data_seed must be set together."
        )
    if any(
        seed is not None and (isinstance(seed, bool) or int(seed) != seed)
        for seed in data_seeds
    ):
        raise ValueError("ACDC data seeds must be integers.")
    if config.method_id != "acdc" and any(seed is not None for seed in data_seeds):
        raise ValueError("Explicit data seeds are supported only for ACDC.")
    if isinstance(config.seed, bool) or int(config.seed) != config.seed:
        raise ValueError("seed must be an integer.")
    if config.threshold is None:
        if config.method_id == "acdc":
            raise ValueError("ACDC requires a threshold.")
    elif (
        isinstance(config.threshold, bool)
        or not isinstance(config.threshold, Real)
        or not math.isfinite(float(config.threshold))
        or config.threshold < 0
    ):
        raise ValueError("threshold must be finite and nonnegative.")
    if config.method_id == "eap_ig" and (
        config.integrated_grad_steps is None
        or isinstance(config.integrated_grad_steps, bool)
        or int(config.integrated_grad_steps) != config.integrated_grad_steps
        or config.integrated_grad_steps <= 0
    ):
        raise ValueError("integrated_grad_steps must be a positive integer for EAP-IG.")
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
        raise ValueError("InterpBench baselines require device 'cuda:0'.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "InterpBench baselines require exactly one visible CUDA GPU."
        )
    return device


def _create_unique_output_root(raw_output_root: str | Path) -> Path:
    output_root = Path(raw_output_root).expanduser().resolve()
    try:
        output_root.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(
            f"Output directory already exists: {output_root}. "
            "Use a new directory for each run, because InterpBench's runners "
            "overwrite their output directories."
        ) from error
    return output_root


def _case_id(case: Any) -> str:
    get_name = getattr(case, "get_name", None)
    if not callable(get_name):
        raise TypeError("case must provide BenchmarkCase.get_name().")
    case_id = str(get_name())
    if not case_id:
        raise ValueError("The InterpBench case name must not be empty.")
    return case_id


@contextmanager
def _official_runner_process_context(
    *,
    output_root: Path,
    edgewise_subnetwork_probing: bool,
) -> Iterator[None]:
    """Run edgewise Subnetwork Probing inside ``output_root`` so that its files stay there."""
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
                "EAP without a threshold must use _run_official_eap_attribution_scores."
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
    if (
        not isinstance(observed_edgewise, bool)
        or observed_edgewise != expected_edgewise
    ):
        raise RuntimeError(
            f"InterpBench's {method_id!r} configuration does not expose the required "
            f"edgewise={expected_edgewise} variant."
        )
    return expected_variant


def _sampling_metadata(
    config: OfficialInterpBenchBaselineConfig,
    *,
    observed_case: _ObservedCaseProxy | None,
    seeded_acdc_case: _SeededACDCCaseProxy | None = None,
) -> dict[str, object]:
    data_size = int(config.data_size)
    sampling: dict[str, object] = {
        "official_data_size": data_size,
        "runner_config_seed": int(config.seed),
        "case_sampling_seed_scope": (
            "explicit_acdc_data_seed_pair"
            if seeded_acdc_case is not None
            else "official_case_defaults"
        ),
    }
    if config.method_id not in _SUBNETWORK_PROBING_METHODS:
        sampling.update(
            {
                "requested_clean_examples": data_size,
                "requested_corrupted_examples": data_size,
            }
        )
        if seeded_acdc_case is not None:
            if set(seeded_acdc_case.observations) != {"clean", "corrupted"}:
                raise RuntimeError(
                    "ACDC with fixed data seeds must request one clean and one corrupted dataset."
                )
            sampling["explicit_data_seeds"] = {
                "clean": int(config.clean_data_seed),
                "corrupted": int(config.corrupted_data_seed),
            }
            sampling["observed_seeded_datasets"] = seeded_acdc_case.observations
        return sampling

    if observed_case is None:
        raise RuntimeError(
            "The sample counts of InterpBench's Subnetwork Probing runner were not "
            "recorded."
        )
    clean_observations = observed_case.observations["clean"]
    corrupted_observations = observed_case.observations["corrupted"]
    if len(clean_observations) != 1 or len(corrupted_observations) != 1:
        raise RuntimeError(
            "InterpBench's Subnetwork Probing runner must make exactly one clean and "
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
            "InterpBench's Subnetwork Probing runner used an unexpected max_samples "
            "request."
        )
    clean_total = clean["dataset_examples"]
    corrupted_total = corrupted["dataset_examples"]
    if clean_total != corrupted_total:
        raise RuntimeError(
            "The Subnetwork Probing clean and corrupted dataset counts do not agree."
        )
    if clean_total <= 0 or clean_total > requested_total:
        raise RuntimeError(
            "InterpBench's Subnetwork Probing runner returned a dataset of invalid size."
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
    serialized["tpr"] = _serialize_rate(partition.tpr)
    serialized["fpr"] = _serialize_rate(partition.fpr)
    return serialized


def _serialize_node(node: Any) -> dict[str, object]:
    name = getattr(node, "name", None)
    index = getattr(node, "index", None)
    if not isinstance(name, str) or not name:
        raise TypeError("Circuit nodes must provide a non-empty string name.")
    if index is not None:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("Circuit node indices must be integers or None.")
        index = int(index)
    return {"name": name, "index": index}


def _serialize_edge(edge: Any) -> dict[str, object]:
    if not isinstance(edge, tuple) or len(edge) != 2:
        raise TypeError("Circuit edges must be (source, target) node tuples.")
    return {
        "source": _serialize_node(edge[0]),
        "target": _serialize_node(edge[1]),
    }


def _serialize_rate(value: Any) -> float | str:
    if isinstance(value, str):
        if value != "N/A":
            raise ValueError(f"Unknown evaluation rate {value!r}.")
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("Evaluation rates must be finite numbers or 'N/A'.")
    rate = float(value)
    if not math.isfinite(rate):
        raise ValueError("Evaluation rates must be finite numbers or 'N/A'.")
    return rate


def _json_sort_key(value: dict[str, object]) -> str:
    return repr(value)
