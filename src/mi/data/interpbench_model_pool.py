"""How many InterpBench models can stay resident, and where they should live.

Residency is a separate question from how training is organized.
Model weights are small enough that the whole suite often fits on one GPU, but
that does not argue for training from live models: the clean, corrupt, and
gradient tensors extracted per case dominate runtime memory, not the weights.
Keeping the two apart lets the pool serve preprocessing without committing the
training loop to anything.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

import torch

from mi.data.interpbench import (
    summarize_additional_tracrbench_staging,
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    InterpBenchTask,
    list_interpbench_case_ids_on_disk,
    load_interpbench_task,
    resolve_interpbench_case_paths,
    STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS,
)
from mi.data.interpbench_case_adapter import interpbench_uses_last_seq_output


def _case_sort_key(case_id: str) -> tuple[int, int | str]:
    if case_id.isdigit():
        return (0, int(case_id))
    return (1, case_id)


def list_interpbench_case_ids(*, include_ioi: bool = True) -> list[str]:
    """List the staged case IDs, optionally including named ones.

    ``list_interpbench_cases()`` returns only the numeric IDs; the named cases
    such as ``ioi`` and ``ioi_next_token`` appear here on request.
    """
    case_ids = list_interpbench_case_ids_on_disk(include_ioi=True)
    if not include_ioi:
        case_ids = [case_id for case_id in case_ids if not interpbench_uses_last_seq_output(case_id)]
    return case_ids


def resolve_interpbench_training_case_ids(
    *,
    include_ioi: bool = False,
    require_curated_additional_tracrbench: bool = False,
) -> list[str]:
    """Return the training case IDs, optionally demanding the ATB extension.

    With ``require_curated_additional_tracrbench`` set, every case in the
    stable AdditionalTracrBench subset must be staged -- as a generated
    benchmark-case module or as an already validated artifact-only
    reconstruction -- or this raises rather than training on a smaller suite
    than intended.
    """
    maintained_expected_case_ids = list(STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS)
    if require_curated_additional_tracrbench:
        staging = summarize_additional_tracrbench_staging()
        maintained_n_ready = int(
            staging.get("maintained_n_ready", staging.get("n_ready", 0))
        )
        maintained_n_expected = int(
            staging.get("maintained_n_expected", len(maintained_expected_case_ids))
        )
        if maintained_n_ready != maintained_n_expected:
            missing_artifacts = list(
                staging.get(
                    "maintained_missing_artifact_case_ids",
                    staging.get("missing_artifact_case_ids", []),
                )
            )
            missing_trusted_case_implementations = list(
                staging.get(
                    "maintained_missing_trusted_case_implementation_ids",
                    staging.get("missing_trusted_case_implementation_ids", []),
                )
            )
            missing_tracrbench_task_assets = list(
                staging.get(
                    "maintained_missing_tracrbench_task_asset_case_ids",
                    staging.get("missing_tracrbench_task_asset_case_ids", []),
                )
            )
            validated_artifact_only_case_ids = list(
                staging.get(
                    "maintained_validated_artifact_only_case_ids",
                    staging.get("validated_artifact_only_case_ids", []),
                )
            )
            unvalidated_artifact_only_case_ids = list(
                staging.get(
                    "maintained_unvalidated_artifact_only_case_ids",
                    staging.get("unvalidated_artifact_only_case_ids", []),
                )
            )
            raise ValueError(
                "Maintained stable AdditionalTracrBench staging is incomplete: "
                f"{len(missing_artifacts)} artifact directories and "
                f"{len(missing_trusted_case_implementations)} stable ATB cases still lack "
                "either a staged benchmark-case module or a validated artifact-only "
                "reconstruction. "
                f"{len(validated_artifact_only_case_ids)} stable ATB cases already have "
                "a validated artifact-only reconstruction. "
                f"{len(unvalidated_artifact_only_case_ids)} stable ATB cases still need "
                "artifact-only validation. "
                f"{len(missing_tracrbench_task_assets)} stable ATB cases also still lack "
                "the corresponding vendored raw TracrBench task specs. "
                "Run scripts/line_graph/preflight_additional_tracrbench.py and, "
                "when raw artifacts are staged, validate the artifact-only reconstruction "
                "before omitting --case-id/--case-ids."
            )
    staged_case_ids = list_interpbench_case_ids(include_ioi=include_ioi)
    official_case_ids = [
        case_id
        for case_id in staged_case_ids
        if case_id not in ADDITIONAL_TRACRBENCH_CASE_IDS
    ]
    staged_stable_atb_case_ids = [
        case_id
        for case_id in maintained_expected_case_ids
        if case_id in staged_case_ids
    ]
    return official_case_ids + staged_stable_atb_case_ids


@dataclass(frozen=True)
class InterpBenchCaseProfile:
    """Static size/profile information for one InterpBench case."""

    case_id: str
    checkpoint_bytes: int
    parameter_count: int
    parameter_bytes: int
    d_model: int
    n_layers: int
    n_heads: int
    d_head: int
    d_mlp: int
    n_ctx: int
    d_vocab: int
    is_ioi_case: bool

    @property
    def checkpoint_mebibytes(self) -> float:
        return float(self.checkpoint_bytes) / (1024.0 * 1024.0)

    @property
    def parameter_mebibytes(self) -> float:
        return float(self.parameter_bytes) / (1024.0 * 1024.0)


@dataclass(frozen=True)
class InterpBenchProfileSummary:
    """Aggregate size statistics over a set of InterpBench cases."""

    case_count: int
    total_checkpoint_bytes: int
    total_parameter_count: int
    total_parameter_bytes: int
    largest_case_id: str
    largest_checkpoint_bytes: int
    largest_parameter_bytes: int

    @property
    def total_checkpoint_mebibytes(self) -> float:
        return float(self.total_checkpoint_bytes) / (1024.0 * 1024.0)

    @property
    def total_parameter_mebibytes(self) -> float:
        return float(self.total_parameter_bytes) / (1024.0 * 1024.0)


class InterpBenchTrainingMode(str, Enum):
    """High-level optimization regime for InterpBench training."""

    OFFLINE_FEATURE_BANK = "offline_feature_bank"
    ONLINE_MULTI_CASE = "online_multi_case"


class InterpBenchResidencyPolicy(str, Enum):
    """How the model pool should keep InterpBench tasks resident."""

    CPU_LAZY = "cpu_lazy"
    CPU_PRELOAD = "cpu_preload"
    GPU_PRELOAD = "gpu_preload"


@dataclass(frozen=True)
class InterpBenchTrainingRecommendation:
    """Recommended training/residency plan for a set of InterpBench cases."""

    summary: InterpBenchProfileSummary
    available_gpu_bytes: Optional[int]
    fits_on_single_gpu_by_weights: Optional[bool]
    recommended_training_mode: InterpBenchTrainingMode
    recommended_residency_policy: InterpBenchResidencyPolicy
    rationale: str


def _load_state_dict(path: Path) -> Mapping[str, torch.Tensor]:
    try:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location="cpu")
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"Expected a state_dict mapping in {path}, got {type(state_dict).__name__}")
    return state_dict


def _parameter_bytes_and_count(state_dict: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    total_bytes = 0
    total_count = 0
    for value in state_dict.values():
        if torch.is_tensor(value):
            total_bytes += value.numel() * value.element_size()
            total_count += value.numel()
    return total_bytes, total_count


def load_interpbench_case_profile(case_id: str) -> InterpBenchCaseProfile:
    """Read a case's parameter count and shape without instantiating the model."""
    case_paths = resolve_interpbench_case_paths(case_id)
    model_path = case_paths.model_path
    config_path = case_paths.config_path

    with open(config_path, "rb") as f:
        config = pickle.load(f)
    state_dict = _load_state_dict(model_path)
    parameter_bytes, parameter_count = _parameter_bytes_and_count(state_dict)

    return InterpBenchCaseProfile(
        case_id=case_id,
        checkpoint_bytes=model_path.stat().st_size,
        parameter_count=parameter_count,
        parameter_bytes=parameter_bytes,
        d_model=int(config.get("d_model", 0) or 0),
        n_layers=int(config.get("n_layers", 0) or 0),
        n_heads=int(config.get("n_heads", 0) or 0),
        d_head=int(config.get("d_head", 0) or 0),
        d_mlp=int(config.get("d_mlp", 0) or 0),
        n_ctx=int(config.get("n_ctx", 0) or 0),
        d_vocab=int(config.get("d_vocab", 0) or 0),
        is_ioi_case=interpbench_uses_last_seq_output(case_id),
    )


def collect_interpbench_case_profiles(
    case_ids: Optional[Iterable[str]] = None,
    *,
    include_ioi: bool = True,
) -> list[InterpBenchCaseProfile]:
    """Collect static profiles for a set of InterpBench cases."""
    selected_case_ids = (
        list_interpbench_case_ids(include_ioi=include_ioi)
        if case_ids is None
        else sorted(list(case_ids), key=_case_sort_key)
    )
    if not include_ioi:
        selected_case_ids = [case_id for case_id in selected_case_ids if not interpbench_uses_last_seq_output(case_id)]
    return [load_interpbench_case_profile(case_id) for case_id in selected_case_ids]


def summarize_interpbench_case_profiles(
    profiles: Iterable[InterpBenchCaseProfile],
) -> InterpBenchProfileSummary:
    """Aggregate static profile statistics."""
    profile_list = list(profiles)
    if not profile_list:
        raise ValueError("Cannot summarize an empty InterpBench profile set.")

    largest = max(profile_list, key=lambda profile: (profile.parameter_bytes, profile.checkpoint_bytes))
    return InterpBenchProfileSummary(
        case_count=len(profile_list),
        total_checkpoint_bytes=sum(profile.checkpoint_bytes for profile in profile_list),
        total_parameter_count=sum(profile.parameter_count for profile in profile_list),
        total_parameter_bytes=sum(profile.parameter_bytes for profile in profile_list),
        largest_case_id=largest.case_id,
        largest_checkpoint_bytes=max(profile.checkpoint_bytes for profile in profile_list),
        largest_parameter_bytes=max(profile.parameter_bytes for profile in profile_list),
    )


def recommend_interpbench_training_layout(
    profiles: Iterable[InterpBenchCaseProfile],
    *,
    available_gpu_bytes: Optional[int] = None,
) -> InterpBenchTrainingRecommendation:
    """Choose a residency policy from measured case sizes and available memory.

    The training mode returned is always offline feature-bank training.
    Fitting the weights on one GPU only changes whether they are preloaded to
    speed up feature extraction; it does not make live-model training cheaper,
    because the extracted features are what dominate memory.
    """
    summary = summarize_interpbench_case_profiles(profiles)
    fits_by_weights = None
    residency = InterpBenchResidencyPolicy.CPU_LAZY
    if available_gpu_bytes is not None:
        fits_by_weights = summary.total_parameter_bytes <= int(available_gpu_bytes)
        if fits_by_weights:
            residency = InterpBenchResidencyPolicy.GPU_PRELOAD

    rationale = (
        "Use offline feature-bank training for InterpBench. "
        "Model-weight residency is cheap, but simultaneous clean/corrupt/gradient "
        "feature extraction dominates runtime memory and couples optimization to "
        "case-blocked scheduling. Preload on GPU only to accelerate offline "
        "feature extraction when the weights fit comfortably."
    )
    return InterpBenchTrainingRecommendation(
        summary=summary,
        available_gpu_bytes=available_gpu_bytes,
        fits_on_single_gpu_by_weights=fits_by_weights,
        recommended_training_mode=InterpBenchTrainingMode.OFFLINE_FEATURE_BANK,
        recommended_residency_policy=residency,
        rationale=rationale,
    )


def round_robin_interpbench_device_map(
    case_ids: Iterable[str],
    devices: Iterable[str],
) -> dict[str, str]:
    """Assign cases to devices in round-robin order."""
    case_list = list(case_ids)
    device_list = list(devices)
    if not device_list:
        raise ValueError("Expected at least one device for round-robin placement.")
    return {
        case_id: device_list[idx % len(device_list)]
        for idx, case_id in enumerate(case_list)
    }


@dataclass(frozen=True)
class InterpBenchModelPoolConfig:
    """Configuration for ``InterpBenchModelPool``."""

    residency_policy: InterpBenchResidencyPolicy = InterpBenchResidencyPolicy.CPU_LAZY
    default_device: str = "cpu"
    device_map: Optional[Mapping[str, str]] = None


class InterpBenchModelPool:
    """Holds InterpBench tasks for preprocessing, loading them lazily or up front.

    Device placement is explicit and per case, so a caller can spread a suite
    across several GPUs without the loader assuming anything about how the
    models will be used.
    """

    def __init__(
        self,
        case_ids: Iterable[str],
        *,
        config: Optional[InterpBenchModelPoolConfig] = None,
        loader: Callable[[str, str], InterpBenchTask] = load_interpbench_task,
    ) -> None:
        self.case_ids = tuple(sorted(case_ids, key=_case_sort_key))
        self.config = config or InterpBenchModelPoolConfig()
        self._loader = loader
        self._tasks: dict[str, InterpBenchTask] = {}
        self._task_devices: dict[str, str] = {}

        if self.config.residency_policy in {
            InterpBenchResidencyPolicy.CPU_PRELOAD,
            InterpBenchResidencyPolicy.GPU_PRELOAD,
        }:
            self.preload()

    def placement_for(self, case_id: str) -> str:
        if case_id not in self.case_ids:
            raise KeyError(f"Unknown InterpBench case_id {case_id!r}")
        if self.config.device_map is not None and case_id in self.config.device_map:
            return self.config.device_map[case_id]
        if self.config.residency_policy is InterpBenchResidencyPolicy.GPU_PRELOAD:
            return self.config.default_device
        return self.config.default_device

    def preload(self, case_ids: Optional[Iterable[str]] = None) -> None:
        for case_id in (self.case_ids if case_ids is None else case_ids):
            self.get(case_id)

    def get(self, case_id: str) -> InterpBenchTask:
        if case_id not in self._tasks:
            device = self.placement_for(case_id)
            self._tasks[case_id] = self._loader(case_id, device=device)
            self._task_devices[case_id] = device
        return self._tasks[case_id]

    def release(self, case_id: str) -> None:
        task = self._tasks.pop(case_id, None)
        device = self._task_devices.pop(case_id, None)
        del task
        if device is not None and device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def clear(self) -> None:
        devices = list(self._task_devices.values())
        self._tasks.clear()
        self._task_devices.clear()
        if any(device.startswith("cuda") for device in devices) and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @property
    def loaded_case_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._tasks.keys(), key=_case_sort_key))

    def __contains__(self, case_id: str) -> bool:
        return case_id in self._tasks

    def __len__(self) -> int:
        return len(self._tasks)


__all__ = [
    "InterpBenchCaseProfile",
    "InterpBenchModelPool",
    "InterpBenchModelPoolConfig",
    "InterpBenchProfileSummary",
    "InterpBenchResidencyPolicy",
    "InterpBenchTrainingMode",
    "InterpBenchTrainingRecommendation",
    "collect_interpbench_case_profiles",
    "list_interpbench_case_ids",
    "load_interpbench_case_profile",
    "recommend_interpbench_training_layout",
    "round_robin_interpbench_device_map",
    "summarize_interpbench_case_profiles",
]
