"""Cluster profiles, read from outside the repository and authenticated on load.

A profile supplies the values a scheduler needs that no repository can know:
partitions, accounts, quality-of-service names, storage roots, and the
environment bootstrap.
Keeping them external is what lets the same workflow run at a different site,
and keeps site details out of the archive.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping


CLUSTER_PROFILE_ENVIRONMENT_VARIABLE = "MI_CLUSTER_PROFILE"
DEFAULT_CLUSTER_PROFILE_NAME = ".cluster.json"
CLUSTER_PROFILE_SCHEMA_VERSION = 1
REQUIRED_CLUSTER_ROLES = frozenset(
    {
        "canary_gpu",
        "hpo_gpu",
        "promotion_gpu",
        "heldout_eval_gpu",
        "merge_cpu",
    }
)
GPU_CLUSTER_ROLES = frozenset(
    {"canary_gpu", "hpo_gpu", "promotion_gpu", "heldout_eval_gpu"}
)

_PROFILE_KEYS = frozenset({"schema_version", "environment", "storage", "roles"})
_ENVIRONMENT_KEYS = frozenset(
    {
        "python_executable",
        "bootstrap_script",
    }
)
_GPU_REQUEST_KEYS = frozenset({"option", "count", "gpu_type"})
_STORAGE_KEYS = frozenset(
    {
        "data_root",
        "persistent_root",
    }
)
_OPTIONAL_STORAGE_KEYS = frozenset(
    {"scratch_environment_variable", "scratch_minimum_free_gib"}
)
_ROLE_KEYS = frozenset(
    {
        "gpu_request",
        "cpus_per_task",
        "memory",
        "time_limit",
        "max_parallel_tasks",
        "array_chunk_size",
        "partition",
        "qos",
        "account",
        "constraint",
        "reservation",
        "exclusive",
        "temporary_disk",
    }
)
_ROLE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ENVIRONMENT_VARIABLE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SLURM_RESOURCE_ATOM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_MEMORY_RE = re.compile(r"^[1-9][0-9]*(?:[KMGTP])?$", re.IGNORECASE)
_SLURM_DURATION_RE = re.compile(
    r"^(?:(?P<days>[0-9]+)-)?(?P<head>[0-9]+)(?::(?P<middle>[0-9]{1,2}))?(?::(?P<tail>[0-9]{1,2}))?$"
)
_FORBIDDEN_SCRATCH_ENVIRONMENT_VARIABLES = frozenset({"HOME", "PATH", "PWD"})


class ClusterProfileError(ValueError):
    """Raised when an external cluster profile is absent or invalid."""


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class _GPURequest:
    """One structured SLURM NVIDIA GPU allocation request."""

    option: str
    count: int
    gpu_type: str | None

    def scheduler_argument(self) -> str:
        """Render the request without interpreting site-specific GPU type names."""
        typed_count = (
            f"{self.gpu_type}:{self.count}"
            if self.gpu_type is not None
            else str(self.count)
        )
        if self.option == "gres":
            return f"--gres=gpu:{typed_count}"
        return f"--{self.option}={typed_count}"


@dataclass(frozen=True)
class _BootstrapScript:
    """One sourceable site bootstrap script bound by content digest."""

    path: str
    sha256: str | None


@dataclass(frozen=True)
class _ClusterEnvironment:
    """Runtime-environment activation selected by one site profile."""

    python_executable: str
    bootstrap_script: _BootstrapScript | None


@dataclass(frozen=True)
class _ClusterStorage:
    """Persistent and job-local storage selected outside the codebase."""

    data_root: str
    persistent_root: str
    scratch_environment_variable: str | None
    scratch_minimum_free_gib: int | None


@dataclass(frozen=True)
class _ClusterRole:
    """Finite SLURM resources for one semantic experiment role."""

    name: str
    gpu_request: _GPURequest | None
    cpus_per_task: int
    memory: str
    time_limit: str | None
    max_parallel_tasks: int
    array_chunk_size: int
    partition: str | None
    qos: str | None
    account: str | None
    constraint: str | None
    reservation: str | None
    exclusive: bool
    temporary_disk: str | None

    @property
    def gpu_count(self) -> int:
        """Return the structured request count, or zero for CPU roles."""
        return 0 if self.gpu_request is None else self.gpu_request.count

    def scheduler_resource_argv(self) -> list[str]:
        """Return deterministic site-resource arguments for ``sbatch``."""
        arguments: list[str] = []
        for option, value in (
            ("partition", self.partition),
            ("qos", self.qos),
            ("account", self.account),
            ("constraint", self.constraint),
            ("reservation", self.reservation),
        ):
            if value is not None:
                arguments.append(f"--{option}={value}")
        arguments.extend(
            [
                f"--cpus-per-task={self.cpus_per_task}",
                f"--mem={self.memory}",
            ]
        )
        if self.time_limit is not None:
            arguments.append(f"--time={self.time_limit}")
        if self.gpu_request is not None:
            arguments.append(self.gpu_request.scheduler_argument())
        if self.temporary_disk is not None:
            arguments.append(f"--tmp={self.temporary_disk}")
        if self.exclusive:
            arguments.append("--exclusive")
        return arguments


@dataclass(frozen=True, init=False)
class _ClusterProfile:
    """Validated external site profile plus exact-byte provenance."""

    path: Path
    sha256: str
    environment: _ClusterEnvironment
    storage: _ClusterStorage
    roles: Mapping[str, _ClusterRole]
    payload: Mapping[str, Any]

    def __new__(cls) -> _ClusterProfile:
        raise ClusterProfileError(
            "Cluster profiles must be constructed by load_cluster_profile."
        )

    @classmethod
    def _from_validated_payload(
        cls,
        *,
        path: Path,
        sha256: str,
        environment: _ClusterEnvironment,
        storage: _ClusterStorage,
        roles: Mapping[str, _ClusterRole],
        payload: Mapping[str, Any],
    ) -> _ClusterProfile:
        """Construct one instance after internal validation and authentication."""
        profile = object.__new__(cls)
        object.__setattr__(profile, "path", path)
        object.__setattr__(profile, "sha256", sha256)
        object.__setattr__(profile, "environment", environment)
        object.__setattr__(profile, "storage", storage)
        object.__setattr__(profile, "roles", roles)
        object.__setattr__(profile, "payload", payload)
        return profile

    def role(self, name: str) -> _ClusterRole:
        """Return a configured role or fail with an actionable error."""
        try:
            return self.roles[name]
        except KeyError as exc:
            raise ClusterProfileError(
                f"Cluster profile {self.path} does not define role {name!r}."
            ) from exc

    def snapshot(self) -> dict[str, Any]:
        """Return the authenticated profile payload stored in launch records."""
        bootstrap = self.environment.bootstrap_script
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "payload": _thaw_json(self.payload),
            "bootstrap_script": (
                None
                if bootstrap is None
                else {"path": bootstrap.path, "sha256": bootstrap.sha256}
            ),
        }

    def role_binding(self, name: str) -> dict[str, Any]:
        """Return execution provenance for one resolved semantic role."""
        role = self.role(name)
        raw_roles = self.payload.get("roles")
        if not isinstance(raw_roles, Mapping) or not isinstance(raw_roles.get(name), Mapping):
            raise ClusterProfileError(
                f"Cluster profile {self.path} lacks raw payload for role {name!r}."
            )
        role_payload = _thaw_json(raw_roles[name])
        role_sha256 = hashlib.sha256(
            json.dumps(
                role_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        return {
            "profile_sha256": self.sha256,
            "role_name": name,
            "role_sha256": role_sha256,
            "scheduler_resource_argv": role.scheduler_resource_argv(),
            "payload": role_payload,
        }

    def resolve_persistent_path(self, value: object, *, context: str) -> str:
        """Validate one run path within this profile's persistent root."""
        return _resolve_profile_persistent_path(self, value, context=context)

    def environment_exports(
        self,
        *,
        role_name: str,
        output_root: str,
        launch_state_root: str,
    ) -> dict[str, str]:
        """Return deterministic authenticated exports for one role."""
        return _cluster_profile_environment_exports(
            self,
            role_name=role_name,
            output_root=output_root,
            launch_state_root=launch_state_root,
        )

    def sbatch_export_argument(
        self,
        *,
        role_name: str,
        output_root: str,
        launch_state_root: str,
    ) -> str:
        """Render one explicit SLURM export argument for a role."""
        return _cluster_profile_sbatch_export_argument(
            self,
            role_name=role_name,
            output_root=output_root,
            launch_state_root=launch_state_root,
        )

    def validate_job_environment(
        self,
        *,
        environment: Mapping[str, str] | None = None,
    ) -> Path | None:
        """Validate configured job scratch for this profile."""
        return _validate_cluster_profile_job_environment(
            self,
            environment=environment,
        )


def _cluster_profile_environment_exports(
    profile: _ClusterProfile,
    *,
    role_name: str,
    output_root: str,
    launch_state_root: str,
) -> dict[str, str]:
    """Return deterministic job exports for one authenticated profile role."""
    role_binding = profile.role_binding(role_name)
    environment = profile.environment
    bootstrap = environment.bootstrap_script
    if bootstrap is not None and bootstrap.sha256 is None:
        raise ClusterProfileError(
            "Cannot construct execution exports for an unverified bootstrap script."
        )
    exports = {
        "MI_CLUSTER_PROFILE": str(profile.path),
        "MI_CLUSTER_PROFILE_SHA256": profile.sha256,
        "MI_CLUSTER_ROLE": role_name,
        "MI_CLUSTER_ROLE_SHA256": str(role_binding["role_sha256"]),
        "MI_CLUSTER_PYTHON_EXECUTABLE": environment.python_executable,
        "MI_CLUSTER_BOOTSTRAP_SCRIPT": "" if bootstrap is None else bootstrap.path,
        "MI_CLUSTER_BOOTSTRAP_SHA256": "" if bootstrap is None else bootstrap.sha256,
        "MI_DATA_ROOT": profile.storage.data_root,
        "MI_PERSISTENT_ROOT": profile.storage.persistent_root,
        "MI_OUTPUT_ROOT": _resolve_profile_persistent_path(
            profile, output_root, context="output root"
        ),
        "MI_LAUNCH_STATE_ROOT": _resolve_profile_persistent_path(
            profile, launch_state_root, context="launch-state root"
        ),
        "MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE": (
            ""
            if profile.storage.scratch_environment_variable is None
            else profile.storage.scratch_environment_variable
        ),
        "MI_CLUSTER_SCRATCH_MINIMUM_FREE_GIB": (
            ""
            if profile.storage.scratch_minimum_free_gib is None
            else str(profile.storage.scratch_minimum_free_gib)
        ),
    }
    for name, value in exports.items():
        if any(character in value for character in (",", "\x00", "\n", "\r")):
            raise ClusterProfileError(
                f"Cluster-profile export {name} contains a value unsafe for sbatch --export."
            )
    return exports


def _cluster_profile_sbatch_export_argument(
    profile: _ClusterProfile,
    *,
    role_name: str,
    output_root: str,
    launch_state_root: str,
) -> str:
    """Render one explicit SLURM export argument for a profile role."""
    exports = _cluster_profile_environment_exports(
        profile,
        role_name=role_name,
        output_root=output_root,
        launch_state_root=launch_state_root,
    )
    assignments = [f"{name}={value}" for name, value in exports.items()]
    return "--export=" + ",".join(assignments)


def _reject_unknown_keys(
    payload: Mapping[str, Any],
    *,
    allowed: frozenset[str],
    context: str,
) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ClusterProfileError(
            f"{context} contains unsupported field(s): {', '.join(unknown)}."
        )


def _require_mapping(value: object, *, context: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ClusterProfileError(f"{context} must be a JSON object.")
    return value


def _require_string(value: object, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ClusterProfileError(f"{context} must be a non-empty string.")
    if any(character in value for character in ("\x00", "\n", "\r")):
        raise ClusterProfileError(f"{context} contains a forbidden control character.")
    return value


def _require_positive_integer(value: object, *, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ClusterProfileError(f"{context} must be a positive integer.")
    return value


def _require_optional_scheduler_value(value: object, *, context: str) -> str | None:
    if value is None:
        return None
    resolved = _require_string(value, context=context)
    if any(character.isspace() for character in resolved) or resolved.startswith("-"):
        raise ClusterProfileError(
            f"{context} must be one opaque scheduler value without whitespace."
        )
    return resolved


def _require_optional_resource_atom(value: object, *, context: str) -> str | None:
    if value is None:
        return None
    resolved = _require_string(value, context=context)
    if _SLURM_RESOURCE_ATOM_RE.fullmatch(resolved) is None:
        raise ClusterProfileError(
            f"{context} must be one atomic SLURM resource name."
        )
    return resolved


def _require_absolute_posix_path(value: object, *, context: str) -> str:
    resolved = _require_string(value, context=context)
    path = PurePosixPath(resolved)
    if (
        not path.is_absolute()
        or resolved.startswith("//")
        or path == PurePosixPath("/")
        or ".." in path.parts
        or "," in resolved
        or str(path) != resolved
    ):
        raise ClusterProfileError(
            f"{context} must be an absolute non-root normalized POSIX path without commas."
        )
    return str(path)


def _resolve_profile_persistent_path(
    profile: _ClusterProfile,
    value: object,
    *,
    context: str,
) -> str:
    """Validate one run path within the profile-selected persistent root."""
    resolved = _require_absolute_posix_path(value, context=context)
    candidate = PurePosixPath(resolved)
    persistent_root = PurePosixPath(profile.storage.persistent_root)
    if candidate != persistent_root and persistent_root not in candidate.parents:
        raise ClusterProfileError(
            f"{context} must resolve within storage.persistent_root."
        )
    return resolved


def _reject_persistent_workload_paths_under_home(
    profile: _ClusterProfile,
    *,
    environment: Mapping[str, str],
) -> None:
    """Reject persistent data, cache, output, and launch roots below job HOME."""
    home_raw = environment.get("HOME", "").strip()
    if not home_raw:
        return
    home = PurePosixPath(
        _require_absolute_posix_path(home_raw, context="job HOME")
    )
    candidates = {
        "storage.data_root": profile.storage.data_root,
        "storage.persistent_root": profile.storage.persistent_root,
    }
    for variable, context in (
        ("MI_OUTPUT_ROOT", "output root"),
        ("MI_LAUNCH_STATE_ROOT", "launch-state root"),
        ("MI_CACHE_ROOT", "cache root"),
    ):
        raw = environment.get(variable, "").strip()
        if raw:
            candidates[context] = _require_absolute_posix_path(
                raw,
                context=context,
            )
    for context, raw in candidates.items():
        path = PurePosixPath(raw)
        if path == home or home in path.parents:
            raise ClusterProfileError(
                f"{context} must remain outside the cluster home directory."
            )


def _paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    """Return whether either normalized path contains the other."""
    return left == right or left in right.parents or right in left.parents


def _reject_job_scratch_overlapping_persistent_storage(
    profile: _ClusterProfile,
    *,
    scratch_path: str,
    environment: Mapping[str, str],
) -> None:
    """Reject scratch that could overwrite or alias persistent workload state."""
    scratch = PurePosixPath(scratch_path)
    candidates = {
        "storage.data_root": profile.storage.data_root,
        "storage.persistent_root": profile.storage.persistent_root,
    }
    for variable, context in (
        ("MI_OUTPUT_ROOT", "output root"),
        ("MI_LAUNCH_STATE_ROOT", "launch-state root"),
        ("MI_CACHE_ROOT", "cache root"),
        ("HOME", "job HOME"),
    ):
        raw = environment.get(variable, "").strip()
        if raw:
            candidates[context] = _require_absolute_posix_path(
                raw,
                context=context,
            )
    for context, raw in candidates.items():
        if _paths_overlap(scratch, PurePosixPath(raw)):
            raise ClusterProfileError(
                f"Job scratch must not overlap {context}: {raw}"
            )


def _reject_job_scratch_on_persistent_filesystem(
    profile: _ClusterProfile,
    *,
    scratch: Path,
) -> None:
    """Reject an existing scratch directory on a persistent filesystem."""
    if not scratch.exists():
        return
    scratch_device = scratch.stat().st_dev
    for context, raw in (
        ("storage.data_root", profile.storage.data_root),
        ("storage.persistent_root", profile.storage.persistent_root),
    ):
        persistent = Path(raw).resolve()
        if persistent.exists() and persistent.stat().st_dev == scratch_device:
            raise ClusterProfileError(
                "Job scratch must use a filesystem distinct from "
                f"{context}: {raw}"
            )


def slurm_duration_seconds(value: str) -> int:
    """Parse one finite SLURM duration and return its positive length."""
    match = _SLURM_DURATION_RE.fullmatch(value)
    if match is None:
        raise ClusterProfileError(
            f"Invalid finite SLURM time limit {value!r}."
        )
    days = int(match.group("days") or 0)
    head = int(match.group("head"))
    middle_raw = match.group("middle")
    tail_raw = match.group("tail")
    if match.group("days") is not None:
        hours = head
        minutes = int(middle_raw or 0)
        seconds = int(tail_raw or 0)
        if minutes >= 60 or seconds >= 60:
            raise ClusterProfileError(f"Invalid finite SLURM time limit {value!r}.")
    elif tail_raw is not None:
        hours, minutes, seconds = head, int(middle_raw or 0), int(tail_raw)
        if minutes >= 60 or seconds >= 60:
            raise ClusterProfileError(f"Invalid finite SLURM time limit {value!r}.")
    elif middle_raw is not None:
        hours, minutes, seconds = 0, head, int(middle_raw)
        if seconds >= 60:
            raise ClusterProfileError(f"Invalid finite SLURM time limit {value!r}.")
    else:
        hours, minutes, seconds = 0, head, 0
    total = days * 86_400 + hours * 3_600 + minutes * 60 + seconds
    if total <= 0:
        raise ClusterProfileError("SLURM time limits must be positive.")
    return total


def _validate_bootstrap_script(
    value: object,
    *,
    verify_content: bool,
) -> _BootstrapScript | None:
    if value is None:
        return None
    path = _require_absolute_posix_path(
        value, context="environment.bootstrap_script"
    )
    digest: str | None = None
    if verify_content:
        script_path = Path(path)
        if not script_path.is_file():
            raise ClusterProfileError(f"Bootstrap script does not exist: {path}")
        digest = hashlib.sha256(script_path.read_bytes()).hexdigest()
    return _BootstrapScript(path=path, sha256=digest)


def _validate_environment(
    value: object,
    *,
    verify_bootstrap: bool,
) -> _ClusterEnvironment:
    payload = _require_mapping(value, context="environment")
    _reject_unknown_keys(payload, allowed=_ENVIRONMENT_KEYS, context="environment")
    python_executable = _require_absolute_posix_path(
        payload.get("python_executable"), context="environment.python_executable"
    )
    bootstrap_script = _validate_bootstrap_script(
        payload.get("bootstrap_script"), verify_content=verify_bootstrap
    )
    return _ClusterEnvironment(
        python_executable=python_executable,
        bootstrap_script=bootstrap_script,
    )


def _validate_storage(value: object) -> _ClusterStorage:
    payload = _require_mapping(value, context="storage")
    _reject_unknown_keys(
        payload,
        allowed=_STORAGE_KEYS | _OPTIONAL_STORAGE_KEYS,
        context="storage",
    )
    missing = sorted(_STORAGE_KEYS - set(payload))
    if missing:
        raise ClusterProfileError(
            f"storage is missing required field(s): {', '.join(missing)}."
        )
    scratch_environment_variable_raw = payload.get("scratch_environment_variable")
    scratch_minimum_free_gib_raw = payload.get("scratch_minimum_free_gib")
    if scratch_environment_variable_raw is None:
        if scratch_minimum_free_gib_raw is not None:
            raise ClusterProfileError(
                "storage.scratch_minimum_free_gib requires scratch_environment_variable."
            )
        scratch_environment_variable = None
        scratch_minimum_free_gib = None
    else:
        scratch_environment_variable = _require_string(
            scratch_environment_variable_raw,
            context="storage.scratch_environment_variable",
        )
        if _ENVIRONMENT_VARIABLE_RE.fullmatch(scratch_environment_variable) is None:
            raise ClusterProfileError(
                "storage.scratch_environment_variable must be a valid environment variable name."
            )
        if scratch_environment_variable in _FORBIDDEN_SCRATCH_ENVIRONMENT_VARIABLES:
            raise ClusterProfileError(
                "storage.scratch_environment_variable names a process or home variable, "
                "not scheduler-provided job scratch."
            )
        scratch_minimum_free_gib = _require_positive_integer(
            scratch_minimum_free_gib_raw,
            context="storage.scratch_minimum_free_gib",
        )
    return _ClusterStorage(
        data_root=_require_absolute_posix_path(
            payload["data_root"], context="storage.data_root"
        ),
        persistent_root=_require_absolute_posix_path(
            payload["persistent_root"], context="storage.persistent_root"
        ),
        scratch_environment_variable=scratch_environment_variable,
        scratch_minimum_free_gib=scratch_minimum_free_gib,
    )


def _validate_gpu_request(value: object, *, context: str) -> _GPURequest | None:
    if value is None:
        return None
    payload = _require_mapping(value, context=context)
    _reject_unknown_keys(payload, allowed=_GPU_REQUEST_KEYS, context=context)
    if "option" not in payload or "count" not in payload:
        raise ClusterProfileError(f"{context} requires option and count.")
    option = _require_string(payload["option"], context=f"{context}.option")
    if option not in {"gres", "gpus", "gpus-per-task"}:
        raise ClusterProfileError(
            f"{context}.option must be 'gres', 'gpus', or 'gpus-per-task'."
        )
    count = _require_positive_integer(payload["count"], context=f"{context}.count")
    gpu_type = _require_optional_resource_atom(
        payload.get("gpu_type"), context=f"{context}.gpu_type"
    )
    return _GPURequest(
        option=option,
        count=count,
        gpu_type=gpu_type,
    )


def _validate_role(name: str, value: object) -> _ClusterRole:
    payload = _require_mapping(value, context=f"roles.{name}")
    _reject_unknown_keys(payload, allowed=_ROLE_KEYS, context=f"roles.{name}")
    required = {
        "gpu_request",
        "cpus_per_task",
        "memory",
        "max_parallel_tasks",
        "array_chunk_size",
        "exclusive",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ClusterProfileError(
            f"roles.{name} is missing required field(s): {', '.join(missing)}."
        )
    gpu_request = _validate_gpu_request(
        payload["gpu_request"], context=f"roles.{name}.gpu_request"
    )
    if name in GPU_CLUSTER_ROLES and (gpu_request is None or gpu_request.count != 1):
        raise ClusterProfileError(
            f"roles.{name}.gpu_request must allocate exactly one GPU."
        )
    if name == "merge_cpu" and gpu_request is not None:
        raise ClusterProfileError(
            f"roles.{name}.gpu_request must be null for the CPU merge role."
        )
    memory = _require_string(payload["memory"], context=f"roles.{name}.memory")
    if _MEMORY_RE.fullmatch(memory) is None:
        raise ClusterProfileError(
            f"roles.{name}.memory must be a positive SLURM memory quantity."
        )
    raw_time_limit = payload.get("time_limit")
    if raw_time_limit is None:
        time_limit = None
    else:
        time_limit = _require_string(
            raw_time_limit,
            context=f"roles.{name}.time_limit",
        )
        slurm_duration_seconds(time_limit)
    max_parallel_tasks = _require_positive_integer(
        payload["max_parallel_tasks"], context=f"roles.{name}.max_parallel_tasks"
    )
    array_chunk_size = _require_positive_integer(
        payload["array_chunk_size"], context=f"roles.{name}.array_chunk_size"
    )
    if max_parallel_tasks > array_chunk_size:
        raise ClusterProfileError(
            f"roles.{name}.max_parallel_tasks must not exceed array_chunk_size."
        )
    if name in {"canary_gpu", "merge_cpu"} and (
        max_parallel_tasks != 1 or array_chunk_size != 1
    ):
        raise ClusterProfileError(
            f"roles.{name} must use max_parallel_tasks=1 and array_chunk_size=1."
        )
    exclusive = payload["exclusive"]
    if not isinstance(exclusive, bool):
        raise ClusterProfileError(f"roles.{name}.exclusive must be boolean.")
    temporary_disk_raw = payload.get("temporary_disk")
    if temporary_disk_raw is None:
        temporary_disk = None
    else:
        temporary_disk = _require_string(
            temporary_disk_raw, context=f"roles.{name}.temporary_disk"
        )
        if _MEMORY_RE.fullmatch(temporary_disk) is None:
            raise ClusterProfileError(
                f"roles.{name}.temporary_disk must be a positive SLURM quantity."
            )
    return _ClusterRole(
        name=name,
        gpu_request=gpu_request,
        cpus_per_task=_require_positive_integer(
            payload["cpus_per_task"], context=f"roles.{name}.cpus_per_task"
        ),
        memory=memory,
        time_limit=time_limit,
        max_parallel_tasks=max_parallel_tasks,
        array_chunk_size=array_chunk_size,
        partition=_require_optional_scheduler_value(
            payload.get("partition"), context=f"roles.{name}.partition"
        ),
        qos=_require_optional_scheduler_value(
            payload.get("qos"), context=f"roles.{name}.qos"
        ),
        account=_require_optional_scheduler_value(
            payload.get("account"), context=f"roles.{name}.account"
        ),
        constraint=_require_optional_scheduler_value(
            payload.get("constraint"), context=f"roles.{name}.constraint"
        ),
        reservation=_require_optional_scheduler_value(
            payload.get("reservation"), context=f"roles.{name}.reservation"
        ),
        exclusive=exclusive,
        temporary_disk=temporary_disk,
    )


def _validate_cluster_profile_payload(
    payload: object,
    *,
    profile_path: Path,
    profile_sha256: str,
    verify_bootstrap: bool = True,
) -> _ClusterProfile:
    """Validate one decoded cluster profile without importing scheduler libraries."""
    root = _require_mapping(payload, context="cluster profile")
    _reject_unknown_keys(root, allowed=_PROFILE_KEYS, context="cluster profile")
    missing = sorted(_PROFILE_KEYS - set(root))
    if missing:
        raise ClusterProfileError(
            f"Cluster profile is missing required field(s): {', '.join(missing)}."
        )
    schema_version = root["schema_version"]
    if (
        type(schema_version) is not int
        or schema_version != CLUSTER_PROFILE_SCHEMA_VERSION
    ):
        raise ClusterProfileError(
            f"schema_version must equal {CLUSTER_PROFILE_SCHEMA_VERSION}."
        )
    roles_payload = _require_mapping(root["roles"], context="roles")
    configured_roles = set(roles_payload)
    missing_roles = sorted(REQUIRED_CLUSTER_ROLES - configured_roles)
    extra_roles = sorted(configured_roles - REQUIRED_CLUSTER_ROLES)
    if missing_roles or extra_roles:
        details = []
        if missing_roles:
            details.append(f"missing: {', '.join(missing_roles)}")
        if extra_roles:
            details.append(f"unsupported: {', '.join(extra_roles)}")
        raise ClusterProfileError(
            "Cluster-profile roles must exactly match the maintained semantic roles "
            f"({'; '.join(details)})."
        )
    invalid_role_names = sorted(
        name for name in roles_payload if _ROLE_NAME_RE.fullmatch(name) is None
    )
    if invalid_role_names:
        raise ClusterProfileError(
            f"Invalid cluster role name(s): {', '.join(invalid_role_names)}."
        )
    roles = {name: _validate_role(name, role) for name, role in roles_payload.items()}
    return _ClusterProfile._from_validated_payload(
        path=profile_path,
        sha256=profile_sha256,
        environment=_validate_environment(
            root["environment"], verify_bootstrap=verify_bootstrap
        ),
        storage=_validate_storage(root["storage"]),
        roles=MappingProxyType(roles),
        payload=_freeze_json(root),
    )


def _decode_json_without_duplicate_keys(raw: bytes, *, path: Path) -> object:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ClusterProfileError(f"Cluster profile is not UTF-8: {path}") from exc

    def object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ClusterProfileError(
                    f"Cluster profile contains duplicate JSON key {key!r}: {path}"
                )
            result[key] = value
        return result

    try:
        return json.loads(text, object_pairs_hook=object_pairs_hook)
    except json.JSONDecodeError as exc:
        raise ClusterProfileError(f"Invalid cluster profile JSON at {path}: {exc}") from exc


def resolve_cluster_profile_path(
    explicit_path: str | os.PathLike[str] | None,
    *,
    repository_root: Path,
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Resolve CLI, environment, then ignored repository-local profile paths."""
    environ = os.environ if environment is None else environment
    candidate: str | os.PathLike[str]
    if explicit_path is not None and str(explicit_path).strip():
        candidate = explicit_path
    elif environ.get(CLUSTER_PROFILE_ENVIRONMENT_VARIABLE, "").strip():
        candidate = environ[CLUSTER_PROFILE_ENVIRONMENT_VARIABLE]
    else:
        candidate = repository_root / DEFAULT_CLUSTER_PROFILE_NAME
    path = Path(candidate).expanduser()
    if not path.is_absolute():
        path = repository_root / path
    return path.resolve()


def load_cluster_profile(
    explicit_path: str | os.PathLike[str] | None = None,
    *,
    repository_root: Path,
    environment: Mapping[str, str] | None = None,
    verify_bootstrap: bool = True,
) -> _ClusterProfile:
    """Load, authenticate, and validate one external cluster profile."""
    path = resolve_cluster_profile_path(
        explicit_path, repository_root=repository_root, environment=environment
    )
    if not path.is_file():
        raise ClusterProfileError(
            "Cluster profile not found. Pass --cluster-profile, set "
            f"{CLUSTER_PROFILE_ENVIRONMENT_VARIABLE}, or create the ignored file "
            f"{repository_root / DEFAULT_CLUSTER_PROFILE_NAME}."
        )
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = _decode_json_without_duplicate_keys(raw, path=path)
    return _validate_cluster_profile_payload(
        payload,
        profile_path=path,
        profile_sha256=digest,
        verify_bootstrap=verify_bootstrap,
    )


def _validate_cluster_profile_job_environment(
    profile: _ClusterProfile,
    *,
    environment: Mapping[str, str] | None = None,
) -> Path | None:
    """Validate profile-bound or isolated fallback job scratch."""
    environ = os.environ if environment is None else environment
    _reject_persistent_workload_paths_under_home(profile, environment=environ)
    scratch_environment_variable = profile.storage.scratch_environment_variable
    if scratch_environment_variable is None:
        scratch_raw = environ.get("MI_SCRATCH_ROOT", "").strip()
        if not scratch_raw:
            return None
    else:
        scratch_raw = environ.get("MI_SCRATCH_ROOT", "").strip()
        scheduler_scratch_raw = environ.get(
            scratch_environment_variable,
            "",
        ).strip()
        if not scheduler_scratch_raw:
            raise ClusterProfileError(
                "Configured job-scratch environment variable "
                f"{scratch_environment_variable} is unset or empty."
            )
        if not scratch_raw:
            scratch_raw = scheduler_scratch_raw
        scratch_path = PurePosixPath(
            _require_absolute_posix_path(scratch_raw, context="job scratch")
        )
        scheduler_scratch = PurePosixPath(
            _require_absolute_posix_path(
                scheduler_scratch_raw,
                context=f"scheduler scratch {scratch_environment_variable}",
            )
        )
        if scratch_path != scheduler_scratch and scheduler_scratch != (
            scratch_path / "tmp"
        ):
            raise ClusterProfileError(
                "Resolved MI_SCRATCH_ROOT does not match scheduler-provided "
                "job scratch."
            )
    job_id = environ.get("SLURM_JOB_ID", "").strip()
    if not job_id or not job_id.isdigit():
        raise ClusterProfileError(
            "Job scratch validation requires a numeric SLURM_JOB_ID "
            "allocation binding."
        )
    scratch_path = _require_absolute_posix_path(scratch_raw, context="job scratch")
    _reject_job_scratch_overlapping_persistent_storage(
        profile,
        scratch_path=scratch_path,
        environment=environ,
    )
    if scratch_environment_variable is None:
        fallback = PurePosixPath(scratch_path)
        job_component = re.compile(
            rf"(?:^|[-_.]){re.escape(job_id)}(?:$|[-_.])"
        )
        if (
            PurePosixPath("/tmp") not in fallback.parents
            or job_component.search(fallback.name) is None
        ):
            raise ClusterProfileError(
                "Omitted profile scratch must use an isolated job path under /tmp."
            )
    scratch = Path(scratch_path).resolve()
    if scratch.parent == scratch:
        raise ClusterProfileError("Job scratch resolves to a filesystem root.")
    if not scratch.is_dir() or not os.access(scratch, os.W_OK):
        raise ClusterProfileError(
            f"Job scratch is not a writable directory: {scratch_raw}"
        )
    _reject_job_scratch_on_persistent_filesystem(profile, scratch=scratch)
    minimum_free_gib = profile.storage.scratch_minimum_free_gib
    if scratch_environment_variable is not None and minimum_free_gib is None:
        raise ClusterProfileError(
            "Configured job scratch is missing its minimum-free-space requirement."
        )
    if minimum_free_gib is not None:
        minimum_free_bytes = minimum_free_gib * 1024**3
        available = shutil.disk_usage(scratch).free
        if available < minimum_free_bytes:
            raise ClusterProfileError(
                "Job scratch has insufficient free space: "
                f"required {minimum_free_bytes} bytes, found {available}."
            )
    return scratch


__all__ = [
    "CLUSTER_PROFILE_ENVIRONMENT_VARIABLE",
    "ClusterProfileError",
    "DEFAULT_CLUSTER_PROFILE_NAME",
    "load_cluster_profile",
]
