"""Submit the SLURM job arrays that run the line-graph hyperparameter search."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from config.line_graph_hpo import (
    LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_MAINTAINED_BACKENDS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    LineGraphHPOSelectionEntry,
    count_line_graph_hpo_configs,
    default_line_graph_backends_csv,
    get_line_graph_hpo_config,
    line_graph_hpo_requires_complete_dag_memory_contract,
    line_graph_hpo_modular_selection_for_backend,
    parse_line_graph_backends,
    require_line_graph_maintained_grouped_cv_schedule,
    require_line_graph_hpo_modular_selection,
)
from mi.cluster import slurm_job_is_active
from mi.data.feature_bank import INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_ALIGNMENT_TOP_K,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_CHOICES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    feature_alignment_uses_feature_attention,
    require_maintained_modular_pipeline_selection,
)
from mi.file_io import atomic_write_json
from mi.utils.paths import ensure_output_dir_allowed
from scripts.line_graph.line_graph_grid_search import (
    _cli_modular_selection,
    _resolve_maintained_hpo_counts,
    _resolve_requested_alignment_input_dim,
    build_line_graph_hpo_protocol,
    line_graph_hpo_fold_in_progress_path,
    line_graph_hpo_fold_result_matches_contract,
    line_graph_hpo_fold_result_path,
    get_line_graph_hpo_paths,
    line_graph_hpo_in_progress_path,
    line_graph_hpo_result_path,
    line_graph_hpo_result_matches_contract,
    resolve_line_graph_hpo_case_ids,
    select_line_graph_hpo_config_indices,
    write_line_graph_hpo_fold_in_progress_marker,
    write_line_graph_hpo_in_progress_marker,
)
from scripts.line_graph.feature_source import (
    FEATURE_SOURCE_CHOICES,
    FEATURE_SOURCE_FEATURE_BANK,
    FEATURE_SOURCE_RUNTIME,
    normalize_feature_source,
)
from scripts.slurm_array import submit_slurm_array
from scripts.line_graph.utils import (
    build_source_checkout_provenance,
    require_frozen_source_checkout,
)


# Placeholder partition names for the ``--partition``, ``--high-memory-partition``,
# and ``--oom-retry-partition`` defaults. Partition names are site inputs. Pass the
# local names on the command line. The generic resource requests below carry the
# accelerator contract the campaign needs.
DEFAULT_GPU_PARTITION = "gpu_primary,gpu_secondary"
DEFAULT_GPU_GRES = "gpu:1"
DEFAULT_HIGH_MEMORY_PARTITION = "gpu_highmem"
DEFAULT_HIGH_MEMORY_GRES = "gpu:H100:1"
DEFAULT_OOM_RETRY_PARTITION = "gpu_highmem"
DEFAULT_OOM_RETRY_GRES = "gpu:H100:1"
LAUNCH_SOURCE_CHECKOUT_FILENAME = "line_graph_hpo_launch_source_checkout.json"
FREEZE_CONTRACT_RELATIVE_PATH = "config/line_graph_freeze.json"
FREEZE_CONTRACT_SUBMODULE_PIN_MAP_KEY = "submodule_pin_map"

RESOURCE_ROUTING_SINGLE = "single"
RESOURCE_ROUTING_AUTO = "auto"
RESOURCE_ROUTING_CHOICES = (RESOURCE_ROUTING_SINGLE, RESOURCE_ROUTING_AUTO)
RESOURCE_CLASS_REGULAR = "regular"
RESOURCE_CLASS_HIGH_MEMORY = "high_memory"
RESOURCE_CLASS_OOM_RETRY = "oom_retry"


def _load_source_checkout_contract(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected source-checkout JSON at {path} to be an object.")
    return dict(payload)


def _write_launch_source_checkout_contract(
    path: Path,
    *,
    source_checkout: Mapping[str, object],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = _load_source_checkout_contract(path)
        if existing != dict(source_checkout):
            raise ValueError(
                "Existing HPO launch source-checkout contract differs from the "
                f"requested frozen contract at {path}."
            )
        return path
    atomic_write_json(path, dict(source_checkout))
    return path


def _resolve_launch_source_checkout_contract(
    output_dir: str | Path,
    args: argparse.Namespace,
) -> tuple[dict[str, object], Path]:
    inherited = getattr(args, "_launch_source_checkout", None)
    inherited_path = str(getattr(args, "_launch_source_checkout_path", "")).strip()
    path = (
        Path(inherited_path)
        if inherited_path
        else Path(output_dir) / LAUNCH_SOURCE_CHECKOUT_FILENAME
    )
    if inherited is not None:
        if not isinstance(inherited, Mapping):
            raise ValueError("Inherited HPO launch source_checkout must be an object.")
        source_checkout = dict(inherited)
        _write_launch_source_checkout_contract(path, source_checkout=source_checkout)
        return source_checkout, path
    if path.exists():
        return _load_source_checkout_contract(path), path
    source_checkout = build_source_checkout_provenance()
    _write_launch_source_checkout_contract(path, source_checkout=source_checkout)
    return source_checkout, path


def _repo_root() -> Path:
    """Return the repository root that hosts this orchestration script."""
    return Path(__file__).resolve().parents[2]


def _resolve_freeze_contract_path(args: argparse.Namespace) -> Path:
    """Return the freeze-contract path, honoring the ``--freeze-contract-path`` override."""
    override = str(getattr(args, "freeze_contract_path", "") or "").strip()
    if override:
        return Path(override)
    return _repo_root() / FREEZE_CONTRACT_RELATIVE_PATH


def _load_freeze_contract_submodule_pin_map(path: Path) -> list[object]:
    """Load the submodule pin map from the committed freeze contract at ``path``."""
    if not path.is_file():
        raise ValueError(
            "A frozen launch (--frozen-commit) requires the committed freeze "
            f"contract, but none exists at {path}. Restore "
            f"{FREEZE_CONTRACT_RELATIVE_PATH} or pass --freeze-contract-path."
        )
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping):
        raise ValueError(f"Freeze contract at {path} must be a JSON object.")
    pin_map = payload.get(FREEZE_CONTRACT_SUBMODULE_PIN_MAP_KEY)
    if not isinstance(pin_map, Sequence) or isinstance(pin_map, (str, bytes)):
        raise ValueError(
            f"Freeze contract at {path} must contain a "
            f"'{FREEZE_CONTRACT_SUBMODULE_PIN_MAP_KEY}' list of pin entries."
        )
    return list(pin_map)


def _require_frozen_checkout_if_requested(args: argparse.Namespace) -> None:
    """Enforce the frozen-checkout gate for a frozen launch, once per invocation.

    A launch is "frozen" when ``--frozen-commit`` is set. The gate loads the
    committed freeze contract, extracts its submodule pin map, and verifies the
    checkout against the externally supplied frozen commit and manifest digest
    before any SLURM submission. Children of an all-maintained fan-out inherit a
    verified marker, so the gate runs exactly once per launch invocation. When
    ``--frozen-commit`` is absent (a development sweep), the gate is a no-op.
    """
    if getattr(args, "_frozen_checkout_verified", False):
        return
    frozen_commit = str(getattr(args, "frozen_commit", "") or "").strip()
    if not frozen_commit:
        return
    contract_path = _resolve_freeze_contract_path(args)
    submodule_pin_map = _load_freeze_contract_submodule_pin_map(contract_path)
    manifest_digest = (
        str(getattr(args, "freeze_manifest_digest", "") or "").strip() or None
    )
    require_frozen_source_checkout(
        root=_repo_root(),
        frozen_commit=frozen_commit,
        submodule_pin_map=submodule_pin_map,
        expected_manifest_digest=manifest_digest,
        freeze_contract_path=contract_path,
    )


def _require_frozen_launch_contract_commit(
    args: argparse.Namespace,
    *,
    source_checkout: Mapping[str, object],
    source_checkout_path: Path,
) -> None:
    """Reject a frozen launch whose resolved source contract is stale.

    The launch source-checkout contract is reused verbatim when it already
    exists on the output root, so a frozen launch retried on that root can
    submit a whole array of workers carrying a stale contract, every one of
    which then fails the worker-side identity gate. A frozen launch
    (``--frozen-commit`` set) therefore requires, against fresh provenance built
    from the launching checkout: the resolved contract's recorded commit equals
    the frozen commit, and its full source-tree digest equals the fresh digest.
    The digest is checked as well as the commit because a contract recorded at
    the same commit but a different tree state -- before submodule
    initialization, for one -- fails the same gate. Children of an
    all-maintained fan-out inherit the parent's verified marker and skip the
    re-check. Development sweeps are unaffected.
    """
    frozen_commit = str(getattr(args, "frozen_commit", "") or "").strip()
    if not frozen_commit:
        return
    if getattr(args, "_frozen_checkout_verified", False):
        return
    git_payload = source_checkout.get("git")
    recorded_commit = (
        str(git_payload.get("commit", "")).strip().lower()
        if isinstance(git_payload, Mapping)
        else ""
    )
    if recorded_commit != frozen_commit.lower():
        raise ValueError(
            "Frozen launch source-checkout contract is stale: "
            f"{source_checkout_path} records commit {recorded_commit or None!r} "
            f"but the launch requires frozen commit {frozen_commit!r}. Use a "
            "fresh output root and relaunch from the frozen checkout."
        )
    fresh_source_checkout = build_source_checkout_provenance()
    recorded_digest = source_checkout.get("source_tree_digest")
    fresh_digest = fresh_source_checkout.get("source_tree_digest")
    if recorded_digest != fresh_digest:
        raise ValueError(
            "Frozen launch source-checkout contract is stale: "
            f"{source_checkout_path} records a source-tree digest that differs "
            "from the launching checkout's fresh provenance at the same commit "
            "(for example, the contract was written before submodule "
            "initialization). Workers would reject the stale contract, so use "
            "a fresh output root and relaunch from the frozen checkout. "
            f"recorded={recorded_digest!r} fresh={fresh_digest!r}."
        )


@dataclass(frozen=True)
class HPOSelectionLaunch:
    """Resolved maintained HPO selection plus per-selection worker knobs."""

    name: str
    modular_selection: ModularPipelineSelection
    alignment_input_dim: int | None
    feature_attention_max_batch_size: int | None


def _require_normal_qos(qos: str, *, option: str) -> str:
    """Enforce the current maintained-HPO cluster policy."""
    if str(qos).strip() != "normal":
        raise ValueError(f"{option} must be normal for maintained HPO launches.")
    return "normal"


def _validate_qos(qos: str, *, option: str) -> str:
    """Return one explicit scheduler QoS without changing generic launch policy."""
    resolved = str(qos).strip()
    if not resolved or any(character.isspace() for character in resolved):
        raise ValueError(f"{option} must be one non-empty scheduler QoS name.")
    return resolved


def _normalize_partition_request(partitions: str, *, option: str) -> str:
    """Return one canonical comma-separated scheduler partition request."""
    raw_parts = str(partitions).split(",")
    resolved = [part.strip() for part in raw_parts]
    if (
        not resolved
        or any(not part for part in resolved)
        or any(re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None for part in resolved)
        or len(set(resolved)) != len(resolved)
    ):
        raise ValueError(
            f"{option} must be a comma-separated list of unique scheduler partition names."
        )
    return ",".join(resolved)


def _reject_maintained_walltime(value: str | None, *, option: str) -> None:
    if value is None or not str(value).strip():
        return
    raise ValueError(
        f"{option} is not supported for maintained launches; rely on the cluster default walltime."
    )


def _reject_maintained_array_cap(value: int, *, option: str) -> None:
    if int(value) <= 0:
        return
    raise ValueError(
        f"{option} is not supported for maintained launches; submit uncapped SLURM arrays."
    )


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _modular_selection_for_backend(
    modular_selection: ModularPipelineSelection
    | Mapping[str, ModularPipelineSelection]
    | None,
    *,
    backend: str,
) -> ModularPipelineSelection:
    if isinstance(modular_selection, Mapping):
        try:
            return modular_selection[backend]
        except KeyError as exc:
            raise ValueError(
                f"Missing modular selection for backend {backend!r}."
            ) from exc
    return line_graph_hpo_modular_selection_for_backend(
        modular_selection,
        backend=backend,
    )


def _config_int(config: Mapping[str, object], key: str) -> int:
    value = config.get(key, 0)
    if isinstance(value, bool):
        return int(value)
    return int(value)


def _line_graph_hpo_config_needs_high_memory(
    config: Mapping[str, object],
    *,
    modular_selection,
) -> bool:
    """Return whether one config should avoid the generic GPU pool."""
    if line_graph_hpo_requires_complete_dag_memory_contract(modular_selection):
        return True
    return (
        feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        and modular_selection.feature_creation == FEATURE_CREATION_RAW
        and _config_int(config, "hidden_dim") >= 128
        and _config_int(config, "num_layers") >= 3
    )


def _hpo_task_resource_class(
    task: Sequence[object],
    *,
    output_dir: str | Path,
    search_profile: str,
    modular_selection,
    retry_cuda_oom: bool,
) -> str:
    if retry_cuda_oom and _hpo_task_has_retryable_cuda_oom_result(
        output_dir,
        task,
        search_profile=search_profile,
        modular_selection=modular_selection,
    ):
        return RESOURCE_CLASS_OOM_RETRY
    backend = str(task[0])
    config_idx = int(task[1])
    backend_selection = _modular_selection_for_backend(
        modular_selection,
        backend=backend,
    )
    config = get_line_graph_hpo_config(
        backend,
        config_idx,
        search_profile=search_profile,
        modular_selection=backend_selection,
    )
    if _line_graph_hpo_config_needs_high_memory(
        config,
        modular_selection=backend_selection,
    ):
        return RESOURCE_CLASS_HIGH_MEMORY
    return RESOURCE_CLASS_REGULAR


def _bucket_hpo_tasks_by_resource(
    tasks: Sequence[tuple],
    *,
    output_dir: str | Path,
    search_profile: str,
    modular_selection,
    resource_routing: str,
    retry_cuda_oom: bool,
) -> dict[str, list[tuple]]:
    if resource_routing == RESOURCE_ROUTING_SINGLE:
        return {RESOURCE_CLASS_REGULAR: list(tasks)}
    if resource_routing != RESOURCE_ROUTING_AUTO:
        raise ValueError(
            f"--resource-routing must be one of {RESOURCE_ROUTING_CHOICES}."
        )
    buckets = {
        RESOURCE_CLASS_REGULAR: [],
        RESOURCE_CLASS_HIGH_MEMORY: [],
        RESOURCE_CLASS_OOM_RETRY: [],
    }
    for task in tasks:
        buckets[
            _hpo_task_resource_class(
                task,
                output_dir=output_dir,
                search_profile=search_profile,
                modular_selection=modular_selection,
                retry_cuda_oom=retry_cuda_oom,
            )
        ].append(task)
    return {name: bucket for name, bucket in buckets.items() if bucket}


def _resource_class_phase(phase: str, resource_class: str) -> str:
    if resource_class == RESOURCE_CLASS_REGULAR:
        return phase
    return f"{phase}_{resource_class}"


def _resource_class_partition_and_gres(
    args: argparse.Namespace,
    resource_class: str,
    *,
    oom_retry: bool = False,
) -> tuple[str, str]:
    if oom_retry or resource_class == RESOURCE_CLASS_OOM_RETRY:
        return str(args.oom_retry_partition), str(args.oom_retry_gres)
    if resource_class == RESOURCE_CLASS_HIGH_MEMORY:
        return str(args.high_memory_partition), str(args.high_memory_gres)
    if resource_class == RESOURCE_CLASS_REGULAR:
        return str(args.partition), str(args.gres)
    raise ValueError(f"Unknown HPO resource class {resource_class!r}.")


def _resource_class_mem_and_cpus(
    args: argparse.Namespace,
    resource_class: str,
    *,
    oom_retry: bool = False,
) -> tuple[str, str]:
    if oom_retry or resource_class == RESOURCE_CLASS_OOM_RETRY:
        return str(args.oom_retry_mem), str(args.oom_retry_cpus)
    if resource_class == RESOURCE_CLASS_HIGH_MEMORY:
        return str(args.high_memory_mem), str(args.high_memory_cpus)
    if resource_class == RESOURCE_CLASS_REGULAR:
        return str(args.mem), str(args.cpus)
    raise ValueError(f"Unknown HPO resource class {resource_class!r}.")


def _resource_worker_cli_args(
    *,
    resource_class: str,
    partition: str,
    gres: str,
    mem: str,
    cpus: str,
) -> list[str]:
    return [
        "--resource-class",
        resource_class,
        "--resource-partition",
        partition,
        "--resource-gres",
        gres,
        "--resource-mem",
        mem,
        "--resource-cpus",
        cpus,
    ]


def _hpo_selection_launch_from_entry(
    entry: LineGraphHPOSelectionEntry,
    *,
    requested_feature_attention_max_batch_size: int | None,
) -> HPOSelectionLaunch:
    require_maintained_modular_pipeline_selection(
        entry.modular_selection,
        surface="maintained HPO selection catalog",
    )
    feature_attention_max_batch_size = (
        requested_feature_attention_max_batch_size
        if feature_alignment_uses_feature_attention(entry.modular_selection.feature_alignment)
        else None
    )
    return HPOSelectionLaunch(
        name=entry.name,
        modular_selection=entry.modular_selection,
        alignment_input_dim=entry.alignment_input_dim,
        feature_attention_max_batch_size=feature_attention_max_batch_size,
    )


def _load_all_maintained_selection_name_filter(path: str | Path) -> tuple[str, ...]:
    filter_path = Path(path)
    try:
        payload = json.loads(filter_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            "--all-maintained-selection-names-json must contain a JSON array "
            f"of maintained HPO selection names: {filter_path}."
        ) from exc
    if not isinstance(payload, list):
        raise ValueError(
            "--all-maintained-selection-names-json must contain a JSON array "
            f"of maintained HPO selection names: {filter_path}."
        )
    if not payload:
        raise ValueError(
            "--all-maintained-selection-names-json must contain at least one "
            "maintained HPO selection name."
        )
    names: list[str] = []
    for index, item in enumerate(payload):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                "--all-maintained-selection-names-json entries must be "
                f"non-empty strings; item {index} is invalid."
            )
        names.append(item)
    seen: set[str] = set()
    duplicates: list[str] = []
    for name in names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(
            "Duplicate maintained HPO selection names in "
            "--all-maintained-selection-names-json: "
            f"{tuple(duplicates)}."
        )
    maintained_names = {
        entry.name for entry in LINE_GRAPH_MAINTAINED_HPO_SELECTION_ENTRIES
    }
    unknown_names = tuple(name for name in names if name not in maintained_names)
    if unknown_names:
        raise ValueError(
            "Unknown maintained HPO selection names in "
            "--all-maintained-selection-names-json: "
            f"{unknown_names}. Expected names from the maintained HPO selection catalog."
        )
    return tuple(names)


def _maintained_hpo_selection_entries_for_filter(
    selection_names: Sequence[str] | None,
) -> tuple[LineGraphHPOSelectionEntry, ...]:
    if selection_names is None:
        return LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    selected_names = set(selection_names)
    executable_names = {
        entry.name for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    }
    non_executable_names = tuple(
        name for name in selection_names if name not in executable_names
    )
    if non_executable_names:
        raise ValueError(
            "Selected maintained HPO rows are not executable on the line-graph "
            "HPO runtime: "
            f"{non_executable_names}."
        )
    return tuple(
        entry
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
        if entry.name in selected_names
    )


def _maintained_hpo_selection_launches(
    *,
    requested_feature_attention_max_batch_size: int | None,
    selection_entries: Sequence[LineGraphHPOSelectionEntry] = (
        LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ),
) -> tuple[HPOSelectionLaunch, ...]:
    return tuple(
        _hpo_selection_launch_from_entry(
            entry,
            requested_feature_attention_max_batch_size=(
                requested_feature_attention_max_batch_size
            ),
        )
        for entry in selection_entries
    )


def _selection_child_output_dir(parent_output_dir: str | Path, selection_name: str) -> Path:
    return Path(parent_output_dir) / str(selection_name)


def _stable_sequence_sha256(values: Sequence[str]) -> str:
    """Return a stable SHA256 digest for one ordered string sequence."""
    return hashlib.sha256(
        json.dumps(list(values), separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _stable_json_sha256(payload: object) -> str:
    """Return a stable SHA256 digest for one JSON-compatible payload."""
    return hashlib.sha256(
        json.dumps(
            payload,
            separators=(",", ":"),
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _selection_subset_names_by_selection() -> dict[str, tuple[str, ...]]:
    """Return the named reproducibility subsets each maintained selection belongs to.

    No subset is defined here. The launch rows and the manifest still carry the
    field, so a site can define its own subsets without changing the launch
    contract.
    """
    return {}


def _selection_subset_manifest() -> dict[str, dict[str, object]]:
    """Return the manifest entry for each named reproducibility subset."""
    return {}


def _backend_hpo_artifact_paths(
    child_output_dir: str | Path,
    backend: str,
    *,
    search_profile: str,
    modular_selection: ModularPipelineSelection,
) -> dict[str, str]:
    paths = get_line_graph_hpo_paths(
        Path(child_output_dir),
        backend,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    return {
        "grid_dir": str(paths["grid_dir"]),
        "results_dir": str(paths["results_dir"]),
        "fold_results_dir": str(paths["fold_results_dir"]),
        "runs_dir": str(paths["runs_dir"]),
        "summary": str(paths["summary"]),
        "best_config": str(paths["best_config"]),
    }


def _payload_has_cuda_oom(payload: Mapping[str, object]) -> bool:
    cuda_oom = payload.get("cuda_oom")
    if isinstance(cuda_oom, Mapping) and bool(cuda_oom.get("is_cuda_oom")):
        return True
    failed_folds = payload.get("failed_folds")
    if isinstance(failed_folds, Sequence) and not isinstance(
        failed_folds,
        (str, bytes),
    ):
        return any(
            isinstance(fold_payload, Mapping)
            and _payload_has_cuda_oom(fold_payload)
            for fold_payload in failed_folds
        )
    error_text = "\n".join(
        str(payload.get(key, ""))
        for key in ("error_type", "error", "traceback", "traceback_tail")
    )
    return "CUDA out of memory" in error_text or "OutOfMemoryError" in error_text


def _payload_resource_class(payload: Mapping[str, object]) -> str:
    resource_request = payload.get("resource_request")
    if isinstance(resource_request, Mapping):
        return str(resource_request.get("resource_class", "")).strip()
    return str(payload.get("resource_class", "")).strip()


def _payload_has_retryable_cuda_oom(payload: Mapping[str, object]) -> bool:
    if not _payload_has_cuda_oom(payload):
        return False
    return _payload_resource_class(payload) != RESOURCE_CLASS_OOM_RETRY


def _load_hpo_task_result_payload(
    output_dir: str | Path,
    task: Sequence[object],
    *,
    search_profile: str,
    modular_selection,
) -> Mapping[str, object] | None:
    backend = str(task[0])
    backend_selection = _modular_selection_for_backend(
        modular_selection,
        backend=backend,
    )
    if len(task) == 4:
        result_path = line_graph_hpo_fold_result_path(
            output_dir,
            backend,
            int(task[1]),
            int(task[2]),
            int(task[3]),
            search_profile=search_profile,
            modular_selection=backend_selection,
        )
    else:
        result_path = line_graph_hpo_result_path(
            output_dir,
            backend,
            int(task[1]),
            int(task[2]),
            search_profile=search_profile,
            modular_selection=backend_selection,
        )
    try:
        payload = json.loads(result_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, Mapping) else None


def _hpo_task_has_retryable_cuda_oom_result(
    output_dir: str | Path,
    task: Sequence[object],
    *,
    search_profile: str,
    modular_selection,
) -> bool:
    payload = _load_hpo_task_result_payload(
        output_dir,
        task,
        search_profile=search_profile,
        modular_selection=modular_selection,
    )
    return payload is not None and _payload_has_retryable_cuda_oom(payload)


def _load_allowed_config_indices(path: str | Path) -> dict[str, set[int]]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError("Expected config-indices JSON to be a backend->indices mapping.")
    allowed: dict[str, set[int]] = {}
    for backend, indices in payload.items():
        if not isinstance(backend, str):
            raise ValueError("Config-indices JSON keys must be backend names.")
        if not isinstance(indices, list):
            raise ValueError(
                f"Config-indices JSON for backend {backend!r} must be a list of integers."
            )
        allowed[backend] = {int(index) for index in indices}
    return allowed


def _result_payload_matches_requested_selection(
    payload: Mapping[str, object],
    *,
    backend: str,
    config_idx: int,
    seed: int,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
) -> bool:
    return line_graph_hpo_result_matches_contract(
        payload,
        backend=backend,
        config_idx=config_idx,
        seed=seed,
        protocol=protocol,
        config=config,
    )


def _error_payload_matches_requested_selection(
    payload: Mapping[str, object],
    *,
    backend: str,
    config_idx: int,
    seed: int,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
) -> bool:
    if str(payload.get("backend", "")) != backend:
        return False
    for key, expected in (("config_idx", config_idx), ("seed", seed)):
        try:
            observed = int(payload.get(key, -1))
        except (TypeError, ValueError):
            return False
        if observed != int(expected):
            return False
    observed_protocol = payload.get("protocol")
    if not isinstance(observed_protocol, Mapping) or dict(observed_protocol) != dict(protocol):
        return False
    return payload.get("config") == dict(config)


def _fold_error_payload_matches_requested_selection(
    payload: Mapping[str, object],
    *,
    backend: str,
    config_idx: int,
    seed: int,
    fold_index: int,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
) -> bool:
    if not _error_payload_matches_requested_selection(
        payload,
        backend=backend,
        config_idx=config_idx,
        seed=seed,
        protocol=protocol,
        config=config,
    ):
        return False
    try:
        observed_fold_index = int(payload.get("fold_index", -1))
    except (TypeError, ValueError):
        return False
    return observed_fold_index == int(fold_index)


def _payload_matches_requested_study_contract(
    payload: Mapping[str, object],
    *,
    backend: str,
    protocol: Mapping[str, object],
) -> bool:
    if str(payload.get("backend", "")) != backend:
        return False
    observed_protocol = payload.get("protocol")
    return isinstance(observed_protocol, Mapping) and dict(observed_protocol) == dict(protocol)


def _marker_contract_payload(
    *,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
) -> dict[str, object]:
    return {
        "protocol": dict(protocol),
        "protocol_sha256": _stable_json_sha256(protocol),
        "config": dict(config),
        "config_sha256": _stable_json_sha256(config),
    }


def _marker_matches_requested_contract(
    marker: Mapping[str, object],
    *,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
) -> bool:
    observed_protocol = marker.get("protocol")
    observed_config = marker.get("config")
    if isinstance(observed_protocol, Mapping) and isinstance(observed_config, Mapping):
        return dict(observed_protocol) == dict(protocol) and dict(observed_config) == dict(config)
    return (
        marker.get("protocol_sha256") == _stable_json_sha256(protocol)
        and marker.get("config_sha256") == _stable_json_sha256(config)
    )


def _handle_existing_hpo_marker(
    marker_path: Path,
    *,
    protocol: Mapping[str, object],
    config: Mapping[str, object],
) -> bool:
    """Return whether an active matching marker should suppress submission."""
    if not marker_path.exists():
        return False
    try:
        marker = json.loads(marker_path.read_text())
    except json.JSONDecodeError:
        marker = {}
    job_id = str(marker.get("job_id", "")) if isinstance(marker, Mapping) else ""
    if slurm_job_is_active(job_id):
        if isinstance(marker, Mapping) and _marker_matches_requested_contract(
            marker,
            protocol=protocol,
            config=config,
        ):
            return True
        raise ValueError(
            "Active line-graph HPO marker does not match the requested study "
            f"contract at {marker_path}. "
            "Use a clean HPO root or cancel the stale active job before relaunching."
        )
    marker_path.unlink(missing_ok=True)
    return False


def _hpo_marker_job_is_active(marker_path: Path) -> bool:
    try:
        marker = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(marker, Mapping):
        return False
    job_id = str(marker.get("job_id", ""))
    return slurm_job_is_active(job_id)


def get_incomplete_line_graph_hpo_tasks(
    output_dir: str,
    backends: list[str],
    *,
    search_profile: str,
    n_seeds: int,
    feature_bank_root: str | None = None,
    train_case_ids: list[str] | None = None,
    val_case_ids: list[str] | None = None,
    modular_selection=None,
    alignment_input_dim: int | None = None,
    feature_attention_max_batch_size: int | None = None,
    max_steps: int | None = None,
    eval_every_steps: int | None = None,
    patience_evals: int | None = None,
    early_stopping_min_delta: float = LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    prewarm_support_cache: bool | None = None,
    support_example_limit: int | None = None,
    validation_example_count: int = INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    structural_split_spec: str = "",
    feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    require_curated_atb: bool = True,
    allowed_config_indices: dict[str, set[int]] | None = None,
    source_checkout: Mapping[str, object] | None = None,
) -> list[tuple[str, int, int]]:
    """Return backend/config/seed tuples still missing successful results."""
    resolved_feature_source = normalize_feature_source(feature_source)
    required_contract_values = [
        ("train_case_ids", train_case_ids),
        ("val_case_ids", val_case_ids),
        ("max_steps", max_steps),
        ("eval_every_steps", eval_every_steps),
        ("patience_evals", patience_evals),
        ("prewarm_support_cache", prewarm_support_cache),
    ]
    if resolved_feature_source == FEATURE_SOURCE_FEATURE_BANK:
        required_contract_values.append(("feature_bank_root", feature_bank_root))
    missing_args = [name for name, value in required_contract_values if value is None]
    if missing_args:
        raise ValueError(
            "Need the requested study contract to validate existing HPO results. "
            f"Missing: {', '.join(missing_args)}."
        )
    assert max_steps is not None
    assert eval_every_steps is not None
    assert patience_evals is not None
    require_line_graph_maintained_grouped_cv_schedule(
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        early_stopping_min_delta=early_stopping_min_delta,
        surface="Maintained HPO task scan",
    )
    (
        resolved_support_example_limit,
        resolved_validation_example_count,
    ) = _resolve_maintained_hpo_counts(
        support_example_limit=support_example_limit,
        validation_example_count=validation_example_count,
        surface="maintained HPO task scan",
    )
    if allowed_config_indices is not None:
        missing_backends = [
            backend for backend in backends if backend not in allowed_config_indices
        ]
        if missing_backends:
            raise ValueError(
                "Config-index allowlist is missing requested backends: "
                + ", ".join(sorted(missing_backends))
            )
    incomplete: list[tuple[str, int, int]] = []
    output_path = Path(output_dir)
    protocol_cache: dict[str, dict[str, object]] = {}

    def _protocol_for_backend(backend: str) -> dict[str, object]:
        if backend not in protocol_cache:
            protocol_cache[backend] = build_line_graph_hpo_protocol(
                backend=backend,
                search_profile=search_profile,
                feature_bank_root=(
                    str(feature_bank_root or "")
                    if resolved_feature_source == FEATURE_SOURCE_FEATURE_BANK
                    else ""
                ),
                feature_source=resolved_feature_source,
                train_case_ids=list(train_case_ids or []),
                val_case_ids=list(val_case_ids or []),
                modular_selection=_modular_selection_for_backend(
                    modular_selection,
                    backend=backend,
                ),
                alignment_input_dim=alignment_input_dim,
                feature_attention_max_batch_size=feature_attention_max_batch_size,
                max_steps=max_steps,
                eval_every_steps=eval_every_steps,
                patience_evals=patience_evals,
                early_stopping_min_delta=early_stopping_min_delta,
                prewarm_support_cache=bool(prewarm_support_cache),
                support_example_limit=resolved_support_example_limit,
                validation_example_count=resolved_validation_example_count,
                structural_split_spec=structural_split_spec,
                require_curated_atb=bool(require_curated_atb),
                source_checkout=source_checkout,
            )
        return protocol_cache[backend]

    n_configs_by_backend = {
        backend: count_line_graph_hpo_configs(
            backend,
            search_profile=search_profile,
            modular_selection=_modular_selection_for_backend(
                modular_selection,
                backend=backend,
            ),
        )
        for backend in backends
    }
    if allowed_config_indices is not None:
        for backend in backends:
            invalid_indices = sorted(
                int(index)
                for index in allowed_config_indices[backend]
                if int(index) < 0 or int(index) >= int(n_configs_by_backend[backend])
            )
            if invalid_indices:
                raise ValueError(
                    "Config-index allowlist contains out-of-range indices for "
                    f"backend {backend!r}: {invalid_indices}. "
                    f"Valid indices are 0 through {int(n_configs_by_backend[backend]) - 1}."
                )
    max_configs = max(n_configs_by_backend.values(), default=0)
    for config_idx in range(max_configs):
        for backend in backends:
            backend_selection = _modular_selection_for_backend(
                modular_selection,
                backend=backend,
            )
            if config_idx >= n_configs_by_backend[backend]:
                continue
            if (
                allowed_config_indices is not None
                and backend in allowed_config_indices
                and config_idx not in allowed_config_indices[backend]
            ):
                continue
            for seed in range(n_seeds):
                result_path = line_graph_hpo_result_path(
                    output_path,
                    backend,
                    config_idx,
                    seed,
                    search_profile=search_profile,
                    modular_selection=backend_selection,
                )
                if not result_path.exists():
                    marker_path = line_graph_hpo_in_progress_path(
                        output_path,
                        backend,
                        config_idx,
                        seed,
                        search_profile=search_profile,
                        modular_selection=backend_selection,
                    )
                    if marker_path.exists():
                        if not _hpo_marker_job_is_active(marker_path):
                            marker_path.unlink(missing_ok=True)
                        else:
                            config = get_line_graph_hpo_config(
                                backend,
                                config_idx,
                                search_profile=search_profile,
                                modular_selection=backend_selection,
                            )
                            protocol = _protocol_for_backend(backend)
                            if _handle_existing_hpo_marker(
                                marker_path,
                                protocol=protocol,
                                config=config,
                            ):
                                continue
                    incomplete.append((backend, config_idx, seed))
                    continue
                try:
                    payload = json.loads(result_path.read_text())
                except json.JSONDecodeError:
                    incomplete.append((backend, config_idx, seed))
                    continue
                config = get_line_graph_hpo_config(
                    backend,
                    config_idx,
                    search_profile=search_profile,
                    modular_selection=backend_selection,
                )
                protocol = _protocol_for_backend(backend)
                if (
                    isinstance(payload, Mapping)
                    and "error" not in payload
                    and not _payload_matches_requested_study_contract(
                        payload,
                        backend=backend,
                        protocol=protocol,
                    )
                ):
                    raise ValueError(
                        "Output directory already contains successful line-graph HPO results "
                        "for a different study contract. "
                        f"Use a clean HPO root before launching backend {backend!r} "
                        f"for search_profile={search_profile!r}."
                    )
                if (
                    isinstance(payload, Mapping)
                    and "error" in payload
                    and not _error_payload_matches_requested_selection(
                        payload,
                        backend=backend,
                        config_idx=config_idx,
                        seed=seed,
                        protocol=protocol,
                        config=config,
                    )
                ):
                    raise ValueError(
                        "Output directory already contains failed line-graph HPO results "
                        "for a different study contract. "
                        f"Use a clean HPO root before launching backend {backend!r} "
                        f"for search_profile={search_profile!r}."
                    )
                if (
                    not isinstance(payload, Mapping)
                    or "error" in payload
                    or not _result_payload_matches_requested_selection(
                        payload,
                        backend=backend,
                        config_idx=config_idx,
                        seed=seed,
                        protocol=protocol,
                        config=config,
                    )
                ):
                    marker_path = line_graph_hpo_in_progress_path(
                        output_path,
                        backend,
                        config_idx,
                        seed,
                        search_profile=search_profile,
                        modular_selection=backend_selection,
                    )
                    if marker_path.exists():
                        if not _hpo_marker_job_is_active(marker_path):
                            marker_path.unlink(missing_ok=True)
                        elif _handle_existing_hpo_marker(
                            marker_path,
                            protocol=protocol,
                            config=config,
                        ):
                            continue
                    incomplete.append((backend, config_idx, seed))
    return incomplete


def get_incomplete_line_graph_hpo_fold_tasks(
    output_dir: str,
    backends: list[str],
    *,
    search_profile: str,
    n_seeds: int,
    feature_bank_root: str | None = None,
    train_case_ids: list[str] | None = None,
    val_case_ids: list[str] | None = None,
    modular_selection=None,
    alignment_input_dim: int | None = None,
    feature_attention_max_batch_size: int | None = None,
    max_steps: int | None = None,
    eval_every_steps: int | None = None,
    patience_evals: int | None = None,
    early_stopping_min_delta: float = LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    prewarm_support_cache: bool | None = None,
    support_example_limit: int | None = None,
    validation_example_count: int = INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    structural_split_spec: str = "",
    feature_source: str = FEATURE_SOURCE_FEATURE_BANK,
    require_curated_atb: bool = True,
    allowed_config_indices: dict[str, set[int]] | None = None,
    source_checkout: Mapping[str, object] | None = None,
) -> list[tuple[str, int, int, int]]:
    """Return backend/config/seed/fold tuples still missing successful fold shards."""
    aggregate_tasks = get_incomplete_line_graph_hpo_tasks(
        output_dir,
        backends,
        search_profile=search_profile,
        n_seeds=n_seeds,
        feature_bank_root=feature_bank_root,
        train_case_ids=train_case_ids,
        val_case_ids=val_case_ids,
        modular_selection=modular_selection,
        alignment_input_dim=alignment_input_dim,
        feature_attention_max_batch_size=feature_attention_max_batch_size,
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=patience_evals,
        early_stopping_min_delta=early_stopping_min_delta,
        prewarm_support_cache=prewarm_support_cache,
        support_example_limit=support_example_limit,
        validation_example_count=validation_example_count,
        structural_split_spec=structural_split_spec,
        feature_source=feature_source,
        require_curated_atb=bool(require_curated_atb),
        allowed_config_indices=allowed_config_indices,
        source_checkout=source_checkout,
    )
    if not aggregate_tasks:
        return []

    resolved_feature_source = normalize_feature_source(feature_source)
    required_contract_values = [
        ("train_case_ids", train_case_ids),
        ("val_case_ids", val_case_ids),
        ("max_steps", max_steps),
        ("eval_every_steps", eval_every_steps),
        ("patience_evals", patience_evals),
        ("prewarm_support_cache", prewarm_support_cache),
    ]
    if resolved_feature_source == FEATURE_SOURCE_FEATURE_BANK:
        required_contract_values.append(("feature_bank_root", feature_bank_root))
    missing_args = [name for name, value in required_contract_values if value is None]
    if missing_args:
        raise ValueError(
            "Need the requested study contract to validate existing HPO fold results. "
            f"Missing: {', '.join(missing_args)}."
        )
    assert max_steps is not None
    assert eval_every_steps is not None
    assert patience_evals is not None

    output_path = Path(output_dir)
    protocol_cache: dict[str, dict[str, object]] = {}

    def _protocol_for_backend(backend: str) -> dict[str, object]:
        if backend not in protocol_cache:
            (
                resolved_support_example_limit,
                resolved_validation_example_count,
            ) = _resolve_maintained_hpo_counts(
                support_example_limit=support_example_limit,
                validation_example_count=validation_example_count,
                surface="maintained HPO fold-task scan",
            )
            protocol_cache[backend] = build_line_graph_hpo_protocol(
                backend=backend,
                search_profile=search_profile,
                feature_bank_root=(
                    str(feature_bank_root or "")
                    if resolved_feature_source == FEATURE_SOURCE_FEATURE_BANK
                    else ""
                ),
                feature_source=resolved_feature_source,
                train_case_ids=list(train_case_ids or []),
                val_case_ids=list(val_case_ids or []),
                modular_selection=_modular_selection_for_backend(
                    modular_selection,
                    backend=backend,
                ),
                alignment_input_dim=alignment_input_dim,
                feature_attention_max_batch_size=feature_attention_max_batch_size,
                max_steps=max_steps,
                eval_every_steps=eval_every_steps,
                patience_evals=patience_evals,
                early_stopping_min_delta=early_stopping_min_delta,
                prewarm_support_cache=bool(prewarm_support_cache),
                support_example_limit=resolved_support_example_limit,
                validation_example_count=resolved_validation_example_count,
                structural_split_spec=structural_split_spec,
                require_curated_atb=bool(require_curated_atb),
                source_checkout=source_checkout,
            )
        return protocol_cache[backend]

    incomplete: list[tuple[str, int, int, int]] = []
    for backend, config_idx, seed in aggregate_tasks:
        backend_selection = _modular_selection_for_backend(
            modular_selection,
            backend=backend,
        )
        protocol = _protocol_for_backend(backend)
        n_folds = int(protocol.get("n_folds", 0))
        if n_folds <= 0:
            raise ValueError(
                f"Requested HPO protocol for backend {backend!r} has invalid n_folds={n_folds}."
            )
        config = get_line_graph_hpo_config(
            backend,
            config_idx,
            search_profile=search_profile,
            modular_selection=backend_selection,
        )
        for fold_index in range(n_folds):
            result_path = line_graph_hpo_fold_result_path(
                output_path,
                backend,
                config_idx,
                seed,
                fold_index,
                search_profile=search_profile,
                modular_selection=backend_selection,
            )
            if result_path.exists():
                try:
                    payload = json.loads(result_path.read_text())
                except json.JSONDecodeError:
                    payload = None
                if (
                    isinstance(payload, Mapping)
                    and "error" not in payload
                    and line_graph_hpo_fold_result_matches_contract(
                        payload,
                        backend=backend,
                        config_idx=config_idx,
                        seed=seed,
                        fold_index=fold_index,
                        protocol=protocol,
                        config=config,
                    )
                ):
                    continue
                if isinstance(payload, Mapping) and "error" not in payload:
                    raise ValueError(
                        "Output directory already contains a successful fold-shard "
                        "HPO result for a different study contract. "
                        f"Use a clean HPO root before launching backend {backend!r} "
                        f"config_idx={config_idx} seed={seed} fold={fold_index}."
                    )
                if (
                    isinstance(payload, Mapping)
                    and "error" in payload
                    and not _fold_error_payload_matches_requested_selection(
                        payload,
                        backend=backend,
                        config_idx=config_idx,
                        seed=seed,
                        fold_index=fold_index,
                        protocol=protocol,
                        config=config,
                    )
                ):
                    raise ValueError(
                        "Output directory already contains a failed fold-shard "
                        "HPO result for a different study contract. "
                        f"Use a clean HPO root before launching backend {backend!r} "
                        f"config_idx={config_idx} seed={seed} fold={fold_index}."
                    )
            marker_path = line_graph_hpo_fold_in_progress_path(
                output_path,
                backend,
                config_idx,
                seed,
                fold_index,
                search_profile=search_profile,
                modular_selection=backend_selection,
            )
            if marker_path.exists():
                if _handle_existing_hpo_marker(
                    marker_path,
                    protocol=protocol,
                    config=config,
                ):
                    continue
            incomplete.append((backend, int(config_idx), int(seed), fold_index))
    return incomplete


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-bank-root", type=str, default="")
    parser.add_argument(
        "--feature-source",
        type=str,
        choices=FEATURE_SOURCE_CHOICES,
        default=FEATURE_SOURCE_RUNTIME,
        help=(
            "Feature source for HPO support episodes. "
            "'feature_bank' reads cached banks; 'runtime' materializes staged "
            "InterpBench artifacts in memory."
        ),
    )
    parser.add_argument(
        "--runtime-feature-device",
        type=str,
        default="cpu",
        help=(
            "Device used for runtime feature materialization when --feature-source=runtime. "
            "Defaults to CPU outside the explicit LoG launch path."
        ),
    )
    parser.add_argument(
        "--runtime-feature-batch-size",
        type=int,
        default=8,
        help="Prompt-pool batch size for runtime feature materialization.",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--backends", type=str, default=default_line_graph_backends_csv())
    parser.add_argument("--search-profile", type=str, default="coarse")
    parser.add_argument("--train-case-ids", type=str, default="")
    parser.add_argument("--val-case-ids", type=str, default="")
    parser.add_argument(
        "--require-curated-atb",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--selection-summary", type=str, default="")
    parser.add_argument("--top-k-configs", type=int, default=0)
    parser.add_argument("--config-indices-json", type=str, default="")
    parser.add_argument(
        "--all-maintained-selections",
        action="store_true",
        help=(
            "Launch one task space covering every modular selection. "
            "Selections whose resource requests differ still go to separate arrays."
        ),
    )
    parser.add_argument(
        "--all-maintained-selection-names-json",
        type=str,
        default="",
        help=(
            "Path to a JSON array of selection names to launch with "
            "--all-maintained-selections. They run in catalog order."
        ),
    )
    parser.add_argument(
        "--require-complete-selection",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--feature-alignment",
        type=str,
        choices=(FEATURE_ALIGNMENT_FEATURE_ATTENTION,),
        default=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    )
    parser.add_argument("--alignment-input-dim", type=int, default=0)
    parser.add_argument(
        "--feature-attention-max-batch-size",
        type=int,
        default=0,
        help=(
            "Batch size for feature-attention chunking. "
            "Zero uses the built-in default."
        ),
    )
    parser.add_argument(
        "--feature-creation",
        type=str,
        choices=(FEATURE_CREATION_RAW,),
        default=FEATURE_CREATION_RAW,
    )
    parser.add_argument(
        "--graph-transformation",
        type=str,
        choices=(
            GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        ),
        default=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    )
    parser.add_argument(
        "--graph-connectivity",
        type=str,
        choices=GRAPH_CONNECTIVITY_CHOICES,
        default=GRAPH_CONNECTIVITY_OBSERVED,
        help=(
            "Which edges the graph learner sees. "
            "Observed is the benchmark's own graph; no_edges and complete_dag are controls."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    )
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    )
    parser.add_argument(
        "--patience-evals",
        type=int,
        default=LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    )
    parser.add_argument("--telemetry-every-steps", type=int, default=0)
    parser.add_argument(
        "--prewarm-support-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--support-example-limit",
        type=int,
        default=LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
        help=(
            "Cap on support examples loaded by each search worker."
        ),
    )
    parser.add_argument(
        "--validation-example-count",
        type=int,
        default=INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
        help=(
            "Examples sampled per validation case, with a fixed seed."
        ),
    )
    parser.add_argument(
        "--structural-split-spec",
        type=str,
        default="",
    )
    parser.add_argument("--wandb-mode", type=str, default="disabled")
    parser.add_argument("--wandb-project", type=str, default="line-graph-circuit-learning")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-group", type=str, default="line-graph-hpo")
    parser.add_argument("--wandb-tags", type=str, default="")
    parser.add_argument(
        "--profile-events",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Forward deterministic structured profile JSONL artifact capture to HPO workers.",
    )
    parser.add_argument(
        "--profile-stage-interval-s",
        type=float,
        default=0.0,
        help="Optional periodic structured-profile sample interval for long worker stages.",
    )
    parser.add_argument("--partition", type=str, default=DEFAULT_GPU_PARTITION)
    parser.add_argument("--qos", type=str, default="normal")
    parser.add_argument(
        "--gres",
        type=str,
        default=DEFAULT_GPU_GRES,
        help=(
            "SLURM GRES request for the regular GPU workers. "
            "The default leaves them eligible for any compatible GPU in the "
            "selected partitions."
        ),
    )
    parser.add_argument(
        "--resource-routing",
        choices=RESOURCE_ROUTING_CHOICES,
        default=RESOURCE_ROUTING_AUTO,
        help=(
            "How tasks are routed to resources. "
            "'auto' sends complete_dag DAGformer selections, and feature-attention "
            "configs with hidden_dim >= 128 and num_layers >= 3, to the high-memory "
            "request; 'single' submits one array using --partition and --gres."
        ),
    )
    parser.add_argument(
        "--high-memory-partition",
        type=str,
        default=DEFAULT_HIGH_MEMORY_PARTITION,
        help=(
            "Partition request for tasks auto-routed to high memory. "
            "This sends only those tasks to the larger-GPU partition, leaving "
            "the rest of the grid where it is."
        ),
    )
    parser.add_argument(
        "--high-memory-gres",
        type=str,
        default=DEFAULT_HIGH_MEMORY_GRES,
        help="GRES request for automatically routed high-memory HPO tasks.",
    )
    parser.add_argument("--high-memory-mem", type=str, default="128G")
    parser.add_argument("--high-memory-cpus", type=str, default="16")
    parser.add_argument(
        "--retry-cuda-oom",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When auto routing is enabled, resubmit incomplete tasks with a CUDA-OOM "
            "failure payload on the OOM-retry resource request unless they already "
            "failed there."
        ),
    )
    parser.add_argument(
        "--oom-retry-only",
        action="store_true",
        help=(
            "Resubmit only incomplete tasks whose existing result payload records "
            "a CUDA OOM, using --oom-retry-partition and --oom-retry-gres."
        ),
    )
    parser.add_argument(
        "--oom-retry-partition",
        type=str,
        default=DEFAULT_OOM_RETRY_PARTITION,
        help="Partition request for explicit CUDA-OOM retry submissions.",
    )
    parser.add_argument(
        "--oom-retry-gres",
        type=str,
        default=DEFAULT_OOM_RETRY_GRES,
        help="GRES request for explicit CUDA-OOM retry submissions.",
    )
    parser.add_argument("--oom-retry-mem", type=str, default="128G")
    parser.add_argument("--oom-retry-cpus", type=str, default="16")
    parser.add_argument("--time-limit", type=str, default=None)
    parser.add_argument("--mem", type=str, default="128G")
    parser.add_argument("--cpus", type=str, default="16")
    parser.add_argument("--max-parallel-tasks", type=int, default=0)
    parser.add_argument(
        "--split-folds",
        action="store_true",
        help="Submit each grouped-CV fold as its own GPU task, then aggregate on CPU.",
    )
    parser.add_argument("--aggregate-partition", type=str, default="cpu_partition")
    parser.add_argument("--aggregate-time-limit", type=str, default=None)
    parser.add_argument("--aggregate-mem", type=str, default="16G")
    parser.add_argument("--aggregate-cpus", type=str, default="4")
    parser.add_argument(
        "--aggregate-gres",
        type=str,
        default="",
        help=(
            "GRES request for split-fold aggregate jobs. "
            "Aggregation is CPU-light, so set this only where a GPU is required to submit at all."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--frozen-commit",
        type=str,
        default=None,
        help=(
            "Full 40-hex top-level commit the launch must run from. When set, "
            "this is a frozen launch: the checkout is verified against the "
            "committed freeze contract (clean tree, matching HEAD, pinned "
            "submodule gitlinks, initialized code submodules) before any "
            "submission. Omit for development sweeps to skip the gate."
        ),
    )
    parser.add_argument(
        "--freeze-manifest-digest",
        type=str,
        default=None,
        help=(
            "Optional 64-hex SHA-256 the on-disk freeze contract bytes must hash "
            "to, binding this launch to the externally signed freeze manifest."
        ),
    )
    parser.add_argument(
        "--freeze-contract-path",
        type=str,
        default=None,
        help=(
            "Override for the freeze-contract path (default: "
            f"{FREEZE_CONTRACT_RELATIVE_PATH} under the repository root)."
        ),
    )
    return parser.parse_args(argv)


def _launch_one_selection(args: argparse.Namespace) -> None:
    require_line_graph_maintained_grouped_cv_schedule(
        max_steps=args.max_steps,
        eval_every_steps=args.eval_every_steps,
        patience_evals=args.patience_evals,
        early_stopping_min_delta=args.early_stopping_min_delta,
        surface="Maintained HPO orchestration",
    )
    # The frozen gate runs before any launch state is created or reused, so a
    # rejected frozen launch writes no output directory and no source-checkout
    # contract at all.
    _require_frozen_checkout_if_requested(args)
    args.output_dir = str(
        ensure_output_dir_allowed(
            args.output_dir,
            surface="Maintained HPO orchestration",
        )
    )
    frozen_source_checkout, source_checkout_path = _resolve_launch_source_checkout_contract(
        args.output_dir,
        args,
    )
    _require_frozen_launch_contract_commit(
        args,
        source_checkout=frozen_source_checkout,
        source_checkout_path=source_checkout_path,
    )
    args.qos = _require_normal_qos(args.qos, option="--qos")
    feature_source = normalize_feature_source(args.feature_source)
    if feature_source == FEATURE_SOURCE_FEATURE_BANK and not str(args.feature_bank_root).strip():
        raise ValueError("--feature-bank-root is required when --feature-source=feature_bank.")
    protocol_feature_bank_root = (
        str(args.feature_bank_root)
        if feature_source == FEATURE_SOURCE_FEATURE_BANK
        else ""
    )
    backends = parse_line_graph_backends(
        args.backends,
        surface="maintained HPO orchestration",
        allow_disabled=True,
    )
    if not backends:
        raise ValueError("Expected at least one backend.")
    modular_selection = _cli_modular_selection(args)
    backend_modular_selections = {
        backend: line_graph_hpo_modular_selection_for_backend(
            modular_selection,
            backend=backend,
        )
        for backend in backends
    }
    for backend_selection in backend_modular_selections.values():
        require_line_graph_hpo_modular_selection(
            backend_selection,
        )
    resolved_alignment_input_dim = _resolve_requested_alignment_input_dim(
        modular_selection=modular_selection,
        alignment_input_dim=int(args.alignment_input_dim),
    )
    if int(args.feature_attention_max_batch_size) < 0:
        raise ValueError("--feature-attention-max-batch-size must be non-negative.")
    resolved_feature_attention_max_batch_size = (
        int(args.feature_attention_max_batch_size)
        if int(args.feature_attention_max_batch_size) > 0
        else LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    )
    if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
        resolved_feature_attention_max_batch_size = None
    if int(args.support_example_limit) <= 0:
        raise ValueError(
            "--support-example-limit must be positive for maintained line-graph HPO."
        )
    if int(args.validation_example_count) <= 0:
        raise ValueError("--validation-example-count must be positive.")
    if int(args.validation_example_count) != INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT:
        raise ValueError(
            "--validation-example-count must equal "
            f"{INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT} for maintained line-graph HPO."
        )
    support_example_limit = int(args.support_example_limit)
    if args.selection_summary and args.config_indices_json:
        raise ValueError(
            "Pass either --selection-summary or --config-indices-json, not both."
        )
    train_case_ids, val_case_ids = resolve_line_graph_hpo_case_ids(
        args.feature_bank_root,
        train_case_ids=_parse_csv(args.train_case_ids),
        val_case_ids=_parse_csv(args.val_case_ids),
        require_curated_additional_tracrbench=args.require_curated_atb,
        feature_source=feature_source,
        structural_split_spec=args.structural_split_spec,
    )
    allowed_config_indices: dict[str, set[int]] | None = None
    if args.config_indices_json:
        allowed_config_indices = _load_allowed_config_indices(args.config_indices_json)
    elif args.selection_summary:
        if args.top_k_configs <= 0:
            raise ValueError("Expected --top-k-configs > 0 when --selection-summary is provided.")
        allowed_config_indices = {
            backend: set(
                select_line_graph_hpo_config_indices(
                    args.selection_summary,
                    backend=backend,
                    top_k=args.top_k_configs,
                    require_complete=args.require_complete_selection,
                    modular_selection=_modular_selection_for_backend(
                        backend_modular_selections,
                        backend=backend,
                    ),
                    expected_protocol=build_line_graph_hpo_protocol(
                        backend=backend,
                        search_profile=args.search_profile,
                        feature_bank_root=protocol_feature_bank_root,
                        feature_source=feature_source,
                        train_case_ids=train_case_ids,
                        val_case_ids=val_case_ids,
                        modular_selection=_modular_selection_for_backend(
                            backend_modular_selections,
                            backend=backend,
                        ),
                        alignment_input_dim=resolved_alignment_input_dim,
                        feature_attention_max_batch_size=(
                            resolved_feature_attention_max_batch_size
                        ),
                        max_steps=args.max_steps,
                        eval_every_steps=args.eval_every_steps,
                        patience_evals=args.patience_evals,
                        early_stopping_min_delta=args.early_stopping_min_delta,
                        prewarm_support_cache=args.prewarm_support_cache,
                        support_example_limit=support_example_limit,
                        validation_example_count=int(args.validation_example_count),
                        structural_split_spec=args.structural_split_spec,
                        require_curated_atb=args.require_curated_atb,
                        source_checkout=frozen_source_checkout,
                    ),
                )
            )
            for backend in backends
        }
    tasks = get_incomplete_line_graph_hpo_tasks(
        args.output_dir,
        backends,
        search_profile=args.search_profile,
        n_seeds=args.n_seeds,
        feature_bank_root=args.feature_bank_root,
        train_case_ids=train_case_ids,
        val_case_ids=val_case_ids,
        modular_selection=backend_modular_selections,
        alignment_input_dim=resolved_alignment_input_dim,
        feature_attention_max_batch_size=resolved_feature_attention_max_batch_size,
        max_steps=args.max_steps,
        eval_every_steps=args.eval_every_steps,
        patience_evals=args.patience_evals,
        early_stopping_min_delta=args.early_stopping_min_delta,
        prewarm_support_cache=args.prewarm_support_cache,
        support_example_limit=support_example_limit,
        validation_example_count=int(args.validation_example_count),
        structural_split_spec=args.structural_split_spec,
        feature_source=feature_source,
        require_curated_atb=bool(args.require_curated_atb),
        allowed_config_indices=allowed_config_indices,
        source_checkout=frozen_source_checkout,
    )
    if args.oom_retry_only and not args.split_folds:
        tasks = [
            task
            for task in tasks
            if _hpo_task_has_retryable_cuda_oom_result(
                args.output_dir,
                task,
                search_profile=args.search_profile,
                modular_selection=backend_modular_selections,
            )
        ]
    if not tasks:
        if args.oom_retry_only:
            print("No incomplete line-graph HPO tasks have a CUDA-OOM result payload.")
        else:
            print("All line-graph HPO tasks already complete.")
        return
    counts_by_backend = {
        backend: count_line_graph_hpo_configs(
            backend,
            search_profile=args.search_profile,
            modular_selection=_modular_selection_for_backend(
                backend_modular_selections,
                backend=backend,
            ),
        )
        for backend in backends
    }
    if allowed_config_indices is None:
        selected_counts_by_backend = counts_by_backend
    else:
        selected_counts_by_backend = {
            backend: len(allowed_config_indices.get(backend, set()))
            for backend in backends
        }
    total_trials = sum(selected_counts_by_backend.values()) * args.n_seeds
    print(
        "[line-graph-hpo] "
        f"profile={args.search_profile} "
        f"backends={selected_counts_by_backend} n_seeds={args.n_seeds} "
        f"feature_source={feature_source} "
        f"total_trials={total_trials} incomplete={len(tasks)} "
        f"n_train_cases={len(train_case_ids)} n_val_cases={len(val_case_ids)}",
        flush=True,
    )
    extra_cli_args = [
        "--feature-source",
        feature_source,
        "--source-checkout-json",
        str(source_checkout_path),
        *(
            ["--feature-bank-root", args.feature_bank_root]
            if feature_source == FEATURE_SOURCE_FEATURE_BANK
            else []
        ),
        *(
            [
                "--runtime-feature-device",
                str(args.runtime_feature_device),
                "--runtime-feature-batch-size",
                str(int(args.runtime_feature_batch_size)),
            ]
            if feature_source == FEATURE_SOURCE_RUNTIME
            else []
        ),
        "--require-curated-atb" if args.require_curated_atb else "--no-require-curated-atb",
        "--search-profile",
        args.search_profile,
        "--device",
        args.device,
        "--feature-alignment",
        args.feature_alignment,
        "--alignment-input-dim",
        str(args.alignment_input_dim),
        *(
            [
                "--feature-attention-max-batch-size",
                str(int(resolved_feature_attention_max_batch_size)),
            ]
            if resolved_feature_attention_max_batch_size is not None
            else []
        ),
        "--feature-creation",
        args.feature_creation,
        "--graph-transformation",
        args.graph_transformation,
        "--graph-connectivity",
        args.graph_connectivity,
        "--max-steps",
        str(args.max_steps),
        "--eval-every-steps",
        str(args.eval_every_steps),
        "--patience-evals",
        str(args.patience_evals),
        "--early-stopping-min-delta",
        str(args.early_stopping_min_delta),
        "--telemetry-every-steps",
        str(args.telemetry_every_steps),
        "--expected-seeds",
        str(args.n_seeds),
        "--prewarm-support-cache" if args.prewarm_support_cache else "--no-prewarm-support-cache",
        "--support-example-limit",
        str(int(args.support_example_limit)),
        "--validation-example-count",
        str(int(args.validation_example_count)),
        *(
            ["--structural-split-spec", args.structural_split_spec]
            if args.structural_split_spec
            else []
        ),
        "--wandb-mode",
        args.wandb_mode,
        "--wandb-project",
        args.wandb_project,
        "--wandb-entity",
        args.wandb_entity,
        "--wandb-group",
        args.wandb_group,
        "--wandb-tags",
        args.wandb_tags,
        *(["--profile-events"] if args.profile_events else []),
        *(
            ["--profile-stage-interval-s", str(float(args.profile_stage_interval_s))]
            if float(args.profile_stage_interval_s) > 0.0
            else []
        ),
    ]
    max_parallel_tasks = args.max_parallel_tasks if args.max_parallel_tasks > 0 else None
    marker_protocol_cache: dict[str, dict[str, object]] = {}

    def _submission_marker_extra(backend: str, config_idx: int) -> dict[str, object]:
        config = get_line_graph_hpo_config(
            backend,
            int(config_idx),
            search_profile=args.search_profile,
            modular_selection=_modular_selection_for_backend(
                backend_modular_selections,
                backend=backend,
            ),
        )
        if backend not in marker_protocol_cache:
            marker_protocol_cache[backend] = build_line_graph_hpo_protocol(
                backend=backend,
                search_profile=args.search_profile,
                feature_bank_root=protocol_feature_bank_root,
                feature_source=feature_source,
                train_case_ids=train_case_ids,
                val_case_ids=val_case_ids,
                modular_selection=_modular_selection_for_backend(
                    backend_modular_selections,
                    backend=backend,
                ),
                alignment_input_dim=resolved_alignment_input_dim,
                feature_attention_max_batch_size=(
                    resolved_feature_attention_max_batch_size
                ),
                max_steps=args.max_steps,
                eval_every_steps=args.eval_every_steps,
                patience_evals=args.patience_evals,
                early_stopping_min_delta=args.early_stopping_min_delta,
                prewarm_support_cache=args.prewarm_support_cache,
                support_example_limit=support_example_limit,
                validation_example_count=int(args.validation_example_count),
                structural_split_spec=args.structural_split_spec,
                require_curated_atb=args.require_curated_atb,
                source_checkout=frozen_source_checkout,
            )
        return _marker_contract_payload(
            protocol=marker_protocol_cache[backend],
            config=config,
        )

    if args.split_folds:
        fold_tasks = get_incomplete_line_graph_hpo_fold_tasks(
            args.output_dir,
            backends,
            search_profile=args.search_profile,
            n_seeds=args.n_seeds,
            feature_bank_root=args.feature_bank_root,
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
            modular_selection=backend_modular_selections,
            alignment_input_dim=resolved_alignment_input_dim,
            feature_attention_max_batch_size=resolved_feature_attention_max_batch_size,
            max_steps=args.max_steps,
            eval_every_steps=args.eval_every_steps,
            patience_evals=args.patience_evals,
            early_stopping_min_delta=args.early_stopping_min_delta,
            prewarm_support_cache=args.prewarm_support_cache,
            support_example_limit=support_example_limit,
            validation_example_count=int(args.validation_example_count),
            structural_split_spec=args.structural_split_spec,
            feature_source=feature_source,
            require_curated_atb=bool(args.require_curated_atb),
            allowed_config_indices=allowed_config_indices,
            source_checkout=frozen_source_checkout,
        )
        if args.oom_retry_only:
            fold_tasks = [
                task
                for task in fold_tasks
                if _hpo_task_has_retryable_cuda_oom_result(
                    args.output_dir,
                    task,
                    search_profile=args.search_profile,
                    modular_selection=backend_modular_selections,
                )
            ]
            if not fold_tasks:
                print(
                    "No incomplete line-graph HPO fold tasks have a CUDA-OOM "
                    "result payload."
                )
                return
        fold_job_ids: list[str] = []
        if fold_tasks:
            fold_buckets = (
                {RESOURCE_CLASS_REGULAR: list(fold_tasks)}
                if args.oom_retry_only
                else _bucket_hpo_tasks_by_resource(
                    fold_tasks,
                    output_dir=args.output_dir,
                    search_profile=args.search_profile,
                    modular_selection=backend_modular_selections,
                    resource_routing=args.resource_routing,
                    retry_cuda_oom=bool(args.retry_cuda_oom),
                )
            )
            for resource_class, bucket in fold_buckets.items():
                partition, gres = _resource_class_partition_and_gres(
                    args,
                    resource_class,
                    oom_retry=args.oom_retry_only,
                )
                mem, cpus = _resource_class_mem_and_cpus(
                    args,
                    resource_class,
                    oom_retry=args.oom_retry_only,
                )
                resolved_resource_class = (
                    RESOURCE_CLASS_OOM_RETRY
                    if args.oom_retry_only
                    else resource_class
                )
                phase = (
                    "line_graph_hpo_fold_oom_retry"
                    if args.oom_retry_only
                    else _resource_class_phase("line_graph_hpo_fold", resource_class)
                )
                fold_job_id, _n_fold_tasks = submit_slurm_array(
                    output_dir=args.output_dir,
                    tasks=bucket,
                    field_names=["backend", "config_idx", "seed", "fold_index"],
                    phase=phase,
                    extra_cli_args=[
                        *extra_cli_args,
                        *_resource_worker_cli_args(
                            resource_class=resolved_resource_class,
                            partition=partition,
                            gres=gres,
                            mem=mem,
                            cpus=cpus,
                        ),
                    ],
                    time_limit=args.time_limit,
                    dry_run=args.dry_run,
                    qos=args.qos,
                    partition=partition,
                    gres=gres,
                    mem=mem,
                    cpus=cpus,
                    max_parallel_tasks=max_parallel_tasks,
                    script_module="scripts.line_graph.line_graph_grid_search",
                )
                if fold_job_id:
                    fold_job_ids.append(fold_job_id)
                if not args.dry_run and fold_job_id:
                    for backend, config_idx, seed, fold_index in bucket:
                        marker_extra = _submission_marker_extra(
                            backend,
                            int(config_idx),
                        )
                        marker_extra.update(
                            {
                                "resource_class": resolved_resource_class,
                                "resource_partition": partition,
                                "resource_gres": gres,
                                "resource_mem": mem,
                                "resource_cpus": cpus,
                            }
                        )
                        write_line_graph_hpo_fold_in_progress_marker(
                            args.output_dir,
                            backend=backend,
                            search_profile=args.search_profile,
                            config_idx=int(config_idx),
                            seed=int(seed),
                            fold_index=int(fold_index),
                            modular_selection=_modular_selection_for_backend(
                                backend_modular_selections,
                                backend=backend,
                            ),
                            job_id=fold_job_id,
                            status="submitted",
                            extra=marker_extra,
                        )
        aggregate_tasks = tasks
        if args.oom_retry_only:
            retried_keys = {
                (str(backend), int(config_idx), int(seed))
                for backend, config_idx, seed, _fold_index in fold_tasks
            }
            aggregate_tasks = [
                task
                for task in tasks
                if (str(task[0]), int(task[1]), int(task[2])) in retried_keys
            ]
            if not aggregate_tasks:
                print("No aggregate tasks correspond to CUDA-OOM fold retries.")
                return
        aggregate_extra_cli_args = list(extra_cli_args) + ["--aggregate-fold-results"]
        aggregate_job_id, _n_aggregate_tasks = submit_slurm_array(
            output_dir=args.output_dir,
            tasks=aggregate_tasks,
            field_names=["backend", "config_idx", "seed"],
            phase="line_graph_hpo_fold_aggregate",
            extra_cli_args=aggregate_extra_cli_args,
            time_limit=args.aggregate_time_limit,
            dry_run=args.dry_run,
            dependency_job_ids=fold_job_ids,
            dependency_type="afterany",
            qos=args.qos,
            partition=args.aggregate_partition,
            gres=args.aggregate_gres,
            mem=args.aggregate_mem,
            cpus=args.aggregate_cpus,
            script_module="scripts.line_graph.line_graph_grid_search",
        )
        if not args.dry_run and aggregate_job_id:
            for backend, config_idx, seed in aggregate_tasks:
                write_line_graph_hpo_in_progress_marker(
                    args.output_dir,
                    backend=backend,
                    search_profile=args.search_profile,
                    config_idx=int(config_idx),
                    seed=int(seed),
                    modular_selection=_modular_selection_for_backend(
                        backend_modular_selections,
                        backend=backend,
                    ),
                    job_id=aggregate_job_id,
                    status="submitted",
                    extra=_submission_marker_extra(backend, int(config_idx)),
                )
        return

    task_buckets = (
        {RESOURCE_CLASS_REGULAR: list(tasks)}
        if args.oom_retry_only
        else _bucket_hpo_tasks_by_resource(
            tasks,
            output_dir=args.output_dir,
            search_profile=args.search_profile,
            modular_selection=backend_modular_selections,
            resource_routing=args.resource_routing,
            retry_cuda_oom=bool(args.retry_cuda_oom),
        )
    )
    for resource_class, bucket in task_buckets.items():
        partition, gres = _resource_class_partition_and_gres(
            args,
            resource_class,
            oom_retry=args.oom_retry_only,
        )
        mem, cpus = _resource_class_mem_and_cpus(
            args,
            resource_class,
            oom_retry=args.oom_retry_only,
        )
        resolved_resource_class = (
            RESOURCE_CLASS_OOM_RETRY
            if args.oom_retry_only
            else resource_class
        )
        phase = (
            "line_graph_hpo_oom_retry"
            if args.oom_retry_only
            else _resource_class_phase("line_graph_hpo", resource_class)
        )
        job_id, _n_tasks = submit_slurm_array(
            output_dir=args.output_dir,
            tasks=bucket,
            field_names=["backend", "config_idx", "seed"],
            phase=phase,
            extra_cli_args=[
                *extra_cli_args,
                *_resource_worker_cli_args(
                    resource_class=resolved_resource_class,
                    partition=partition,
                    gres=gres,
                    mem=mem,
                    cpus=cpus,
                ),
            ],
            time_limit=args.time_limit,
            dry_run=args.dry_run,
            qos=args.qos,
            partition=partition,
            gres=gres,
            mem=mem,
            cpus=cpus,
            max_parallel_tasks=max_parallel_tasks,
            script_module="scripts.line_graph.line_graph_grid_search",
        )
        if args.dry_run or not job_id:
            continue
        for backend, config_idx, seed in bucket:
            marker_extra = _submission_marker_extra(backend, int(config_idx))
            marker_extra.update(
                {
                    "resource_class": resolved_resource_class,
                    "resource_partition": partition,
                    "resource_gres": gres,
                    "resource_mem": mem,
                    "resource_cpus": cpus,
                }
            )
            write_line_graph_hpo_in_progress_marker(
                args.output_dir,
                backend=backend,
                search_profile=args.search_profile,
                config_idx=int(config_idx),
                seed=int(seed),
                modular_selection=_modular_selection_for_backend(
                    backend_modular_selections,
                    backend=backend,
                ),
                job_id=job_id,
                status="submitted",
                extra=marker_extra,
            )


def _launch_all_maintained_selections(args: argparse.Namespace) -> None:
    if args.selection_summary or args.config_indices_json or int(args.top_k_configs) > 0:
        raise ValueError(
            "--all-maintained-selections does not accept selection-specific "
            "--selection-summary, --config-indices-json, or --top-k-configs inputs."
        )
    non_default_selection_flags: list[str] = []
    if args.feature_creation != FEATURE_CREATION_RAW:
        non_default_selection_flags.append("--feature-creation")
    if args.feature_alignment != FEATURE_ALIGNMENT_FEATURE_ATTENTION:
        non_default_selection_flags.append("--feature-alignment")
    if args.graph_transformation != GRAPH_TRANSFORMATION_LINE_DIGRAPH:
        non_default_selection_flags.append("--graph-transformation")
    if args.graph_connectivity != GRAPH_CONNECTIVITY_OBSERVED:
        non_default_selection_flags.append("--graph-connectivity")
    if int(args.alignment_input_dim) != 0:
        non_default_selection_flags.append("--alignment-input-dim")
    if non_default_selection_flags:
        raise ValueError(
            "--all-maintained-selections owns the modular-selection grid and does "
            "not accept explicit selection flags: "
            f"{', '.join(non_default_selection_flags)}."
        )
    selection_names_filter_path = str(args.all_maintained_selection_names_json).strip()
    selection_names_filter = (
        _load_all_maintained_selection_name_filter(selection_names_filter_path)
        if selection_names_filter_path
        else None
    )
    selection_entries = _maintained_hpo_selection_entries_for_filter(
        selection_names_filter
    )
    # The frozen gate runs before any launch state is created or reused, so a
    # rejected frozen launch writes no output directory and no source-checkout
    # contract at all.
    _require_frozen_checkout_if_requested(args)
    parent_output_dir = Path(
        ensure_output_dir_allowed(
            args.output_dir,
            surface="Maintained all-selection HPO orchestration",
        )
    )
    parent_output_dir.mkdir(parents=True, exist_ok=True)
    frozen_source_checkout, source_checkout_path = _resolve_launch_source_checkout_contract(
        parent_output_dir,
        args,
    )
    _require_frozen_launch_contract_commit(
        args,
        source_checkout=frozen_source_checkout,
        source_checkout_path=source_checkout_path,
    )
    requested_backends = parse_line_graph_backends(
        args.backends,
        surface="maintained all-selection HPO orchestration",
        allow_disabled=True,
    )
    if not requested_backends:
        raise ValueError("Expected at least one backend.")
    selected_backends = tuple(
        sorted(
            {
                entry.modular_selection.graph_learning
                for entry in selection_entries
            }
        )
    )
    if tuple(requested_backends) != tuple(LINE_GRAPH_MAINTAINED_BACKENDS):
        if (
            selection_names_filter is None
            or tuple(sorted(requested_backends)) != selected_backends
        ):
            raise ValueError(
                "--all-maintained-selections owns the backend for each maintained "
                "selection row. Do not pass a custom --backends list in this mode "
                "unless it exactly matches a selection-name-filtered executable "
                "row set."
            )
    if not selection_entries:
        raise ValueError(
            "--all-maintained-selections did not resolve any executable maintained "
            "selection rows."
        )
    requested_feature_attention_max_batch_size = (
        int(args.feature_attention_max_batch_size)
        if int(args.feature_attention_max_batch_size) > 0
        else LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
    )
    launch_rows: list[dict[str, object]] = []
    subset_names_by_selection = _selection_subset_names_by_selection()
    for launch in _maintained_hpo_selection_launches(
        requested_feature_attention_max_batch_size=(
            requested_feature_attention_max_batch_size
        ),
        selection_entries=selection_entries,
    ):
        child_args = argparse.Namespace(**vars(args))
        child_args.all_maintained_selections = False
        child_args.output_dir = str(
            _selection_child_output_dir(parent_output_dir, launch.name)
        )
        child_args.feature_creation = launch.modular_selection.feature_creation
        child_args.feature_alignment = launch.modular_selection.feature_alignment
        child_args.graph_transformation = launch.modular_selection.graph_transformation
        child_args.graph_connectivity = launch.modular_selection.graph_connectivity
        child_args.backends = launch.modular_selection.graph_learning
        child_args.alignment_input_dim = int(launch.alignment_input_dim or 0)
        child_args._launch_source_checkout = frozen_source_checkout
        child_args._launch_source_checkout_path = str(source_checkout_path)
        child_args._frozen_checkout_verified = True
        _launch_one_selection(child_args)
        child_output_dir = Path(child_args.output_dir)
        selection_backend = str(launch.modular_selection.graph_learning)
        backend_paths = {
            selection_backend: _backend_hpo_artifact_paths(
                child_output_dir,
                selection_backend,
                search_profile=args.search_profile,
                modular_selection=launch.modular_selection,
            )
        }
        launch_rows.append(
            {
                "name": launch.name,
                "output_dir": str(child_output_dir),
                "backend": selection_backend,
                "modular_selection": launch.modular_selection.to_dict(),
                "alignment_input_dim": launch.alignment_input_dim,
                "feature_attention_max_batch_size": (
                    launch.feature_attention_max_batch_size
                ),
                "selection_subsets": list(
                    subset_names_by_selection.get(launch.name, ())
                ),
                "backend_paths": backend_paths,
                "backend_summaries": {
                    backend: paths["summary"]
                    for backend, paths in backend_paths.items()
                },
                "fold_results_dirs": {
                    backend: paths["fold_results_dir"]
                    for backend, paths in backend_paths.items()
                },
                "result_dirs": {
                    backend: paths["results_dir"]
                    for backend, paths in backend_paths.items()
                },
            }
        )
    manifest = {
        "mode": "all_maintained_selections",
        "output_dir": str(parent_output_dir),
        "search_profile": args.search_profile,
        "backends": sorted(
            {
                str(row["backend"])
                for row in launch_rows
            }
        ),
        "n_seeds": int(args.n_seeds),
        "feature_source": normalize_feature_source(args.feature_source),
        "walltime_policy": "cluster_default",
        "array_concurrency_policy": "uncapped",
        "preemption_policy": "slurm_requeue_retryable",
        "source_checkout": frozen_source_checkout,
        "source_checkout_path": str(source_checkout_path),
        "resource_routing": {
            "mode": str(args.resource_routing),
            "regular": {
                "partition": str(args.partition),
                "gres": str(args.gres),
                "mem": str(args.mem),
                "cpus": str(args.cpus),
            },
            "high_memory": {
                "partition": str(args.high_memory_partition),
                "gres": str(args.high_memory_gres),
                "mem": str(args.high_memory_mem),
                "cpus": str(args.high_memory_cpus),
            },
            "oom_retry": {
                "partition": str(args.oom_retry_partition),
                "gres": str(args.oom_retry_gres),
                "mem": str(args.oom_retry_mem),
                "cpus": str(args.oom_retry_cpus),
            },
        },
        "selection_count": len(launch_rows),
        "selection_subsets": _selection_subset_manifest(),
        "selections": launch_rows,
    }
    if selection_names_filter is not None:
        selected_names = [str(row["name"]) for row in launch_rows]
        manifest["selection_name_filter"] = {
            "source_path": selection_names_filter_path,
            "requested_selection_names": list(selection_names_filter),
            "selected_selection_names": selected_names,
            "selected_selection_name_sha256": _stable_sequence_sha256(selected_names),
        }
    atomic_write_json(parent_output_dir / "maintained_hpo_launch.json", manifest)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if (
        str(args.all_maintained_selection_names_json).strip()
        and not args.all_maintained_selections
    ):
        raise ValueError(
            "--all-maintained-selection-names-json requires "
            "--all-maintained-selections."
        )
    _reject_maintained_walltime(args.time_limit, option="--time-limit")
    _reject_maintained_walltime(
        args.aggregate_time_limit,
        option="--aggregate-time-limit",
    )
    _reject_maintained_array_cap(
        args.max_parallel_tasks,
        option="--max-parallel-tasks",
    )
    if args.all_maintained_selections:
        _launch_all_maintained_selections(args)
        return
    _launch_one_selection(args)


if __name__ == "__main__":
    main()
