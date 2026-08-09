"""Loading benchmark tasks together with their ground-truth circuits.

Two families are supported.
Tracr tasks (``reverse`` and ``xproportion``) are compiled through
auto-circuit.
InterpBench-style tasks are staged on disk and cover both the base InterpBench
suite and the AdditionalTracrBench extension cases when those are present.

Both families carry ground-truth edges, which is what makes them usable for
supervised training and not only for evaluation.
The two spell those edges differently: Tracr tasks return auto-circuit ``Edge``
objects, InterpBench-style tasks return pairs of hook names.
"""

from __future__ import annotations

import json
import inspect
import pickle
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Set, Tuple, Union

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from mi.utils.paths import (
    get_additional_tracrbench_cases_dir,
    get_additional_tracrbench_dir,
    get_additional_tracrbench_validation_manifest_path,
    get_interpbench_dir,
    get_repo_root,
    get_tracrbench_dir,
)


class PassthroughTokenizer:
    """Stands in for a tokenizer where the inputs are already token tensors.

    InterpBench models are fed token ids directly, but callers still reach for
    ``model.to_tokens()``, so this passes tensors through untouched.
    ``encode`` and ``decode`` have no meaning here and raise.
    """

    bos_token_id = 0
    # No real token id is negative, so nothing is ever treated as padding and
    # the attention mask comes out all ones.
    pad_token_id = -1
    padding_side = "right"

    def __call__(
        self,
        inputs,
        return_tensors="pt",
        padding=True,
        truncation=False,
        max_length=None,
        **kwargs,
    ):
        if isinstance(inputs, torch.Tensor):
            return {"input_ids": inputs}
        elif isinstance(inputs, list) and len(inputs) > 0:
            if isinstance(inputs[0], torch.Tensor):
                return {"input_ids": torch.stack(inputs)}

        raise ValueError(
            f"PassthroughTokenizer expects tensor inputs, got {type(inputs)}"
        )

    def encode(self, text, **kwargs):
        raise NotImplementedError(
            "PassthroughTokenizer does not support text encoding"
        )

    def decode(self, token_ids, **kwargs):
        raise NotImplementedError("PassthroughTokenizer does not support decoding")


# Add dependency submodules to path for standalone task-loading calls.
AUTO_CIRCUIT_PATH = get_repo_root() / "submodules" / "auto-circuit"
if str(AUTO_CIRCUIT_PATH) not in sys.path:
    sys.path.insert(0, str(AUTO_CIRCUIT_PATH))

TRACR_PATH = get_repo_root() / "submodules" / "tracr"
if str(TRACR_PATH) not in sys.path:
    sys.path.insert(0, str(TRACR_PATH))

from auto_circuit.types import Edge
from auto_circuit.utils.patchable_model import PatchableModel
from auto_circuit.utils.graph_utils import patchable_model
from auto_circuit.model_utils.tracr_model_utils import get_tracr_model, TRACR_TASK_KEY
from auto_circuit.metrics.official_circuits.circuits.tracr.reverse_official import (
    tracr_reverse_true_edges,
)
from auto_circuit.metrics.official_circuits.circuits.tracr.xproportion_official import (
    tracr_xproportion_official_edges,
)


def _load_state_dict(
    path: Path | str,
    *,
    map_location: str | torch.device,
) -> Mapping[str, torch.Tensor]:
    """Load a plain state dict while preferring weights-only deserialization."""
    try:
        state_dict = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location=map_location)
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"Expected a state dict mapping from {path}, got {type(state_dict)!r}")
    return state_dict


def _normalize_hooked_transformer_config_dict(config_dict: Mapping[str, object]) -> dict[str, object]:
    """Drop unsupported HookedTransformerConfig keys while keeping explicit overrides."""
    supported_keys = set(inspect.signature(HookedTransformerConfig.__init__).parameters)
    supported_keys.discard("self")
    return {key: value for key, value in config_dict.items() if key in supported_keys}


def _configure_native_ioi_config_dict(
    case_id: str,
    config_dict: dict[str, object],
) -> None:
    if "ioi" not in str(case_id).lower():
        return
    config_dict["use_hook_mlp_in"] = True
    config_dict["use_attn_result"] = True
    config_dict["use_split_qkv_input"] = True


TRACR_TASKS = ["reverse", "xproportion"]

# AdditionalTracrBench extension cases: TracrBench programs compiled and then
# trained to InterpBench's SIIT contract, so they carry ground-truth circuits
# in the same form as the base suite. Each entry maps a case ID to the
# TracrBench task it was built from.
ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME: dict[str, str] = {
    "132": "make_alternate_elements",
    "133": "make_average_first_last",
    "135": "make_check_descending",
    "136": "make_check_divisibility",
    "138": "make_check_last_two_equal",
    "141": "make_check_power_of_n",
    "143": "make_count_frequency",
    "144": "make_count_prime_factors",
    "147": "make_element_second",
    "148": "make_first_element",
    "150": "make_histogram",
    "151": "make_increment_by_index",
    "153": "make_interleave_reverse",
    "154": "make_mask_sequence",
    "155": "make_negation",
    "157": "make_pairwise_max",
    "161": "make_product_with_next",
    "162": "make_rank",
    "163": "make_reflect",
    "164": "make_remove_duplicates",
    "165": "make_rotate_left",
    "169": "make_sum_digits",
    "172": "make_sum_with_next",
    "173": "make_swap_elements",
    "174": "make_swap_first_last",
    "175": "make_swap_min_max",
    "176": "make_swap_odd_index",
    "178": "make_wrap",
    "179": "make_zero_even_indices",
    "180": "make_test_at_least_two_equal",
}

ADDITIONAL_TRACRBENCH_CASE_IDS: tuple[str, ...] = tuple(
    ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME
)

# The AdditionalTracrBench subset that reconstructed identically across
# repeated artifact-only probes, and the default training suite.
STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS: tuple[str, ...] = (
    "136",
    "141",
    "144",
    "148",
    "163",
    "165",
    "169",
    "178",
)

@dataclass(frozen=True)
class AdditionalTracrBenchTaskAssets:
    """Resolved raw TracrBench assets for one curated ATB case."""

    case_id: str
    task_name: str
    task_spec: dict[str, object]
    task_dir: Path
    encoder_path: Path
    tl_model_path: Path


def list_tracrbench_task_names(
    *,
    tracrbench_dir: Path | None = None,
) -> list[str]:
    """List raw TracrBench task names present in ``eval_data.json`` order."""
    return list(load_tracrbench_eval_data(tracrbench_dir=tracrbench_dir))


def load_tracrbench_eval_data(
    *,
    tracrbench_dir: Path | None = None,
) -> dict[str, dict[str, object]]:
    """Load TracrBench task specs from the vendored repository."""
    root = get_tracrbench_dir() if tracrbench_dir is None else Path(tracrbench_dir)
    eval_data_path = root / "eval_data.json"
    if not eval_data_path.exists():
        raise FileNotFoundError(
            f"Expected vendored TracrBench task specs at {eval_data_path}."
        )
    with open(eval_data_path, "r") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected TracrBench eval_data.json to decode to a dict, got {type(payload)!r}."
        )
    return payload


def resolve_additional_tracrbench_task_name(
    case_id: str,
    *,
    tracrbench_dir: Path | None = None,
) -> str:
    """Resolve the raw TracrBench task name behind one curated ATB case ID."""
    task_name = ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME.get(case_id)
    if task_name is None:
        raise FileNotFoundError(
            f"{case_id!r} is not one of the curated AdditionalTracrBench case IDs."
        )
    eval_data = load_tracrbench_eval_data(tracrbench_dir=tracrbench_dir)
    if task_name not in eval_data:
        raise FileNotFoundError(
            f"Expected curated AdditionalTracrBench task {task_name!r} for case {case_id!r} "
            f"to be present in {(get_tracrbench_dir() if tracrbench_dir is None else Path(tracrbench_dir)) / 'eval_data.json'}."
        )
    task_dir = (get_tracrbench_dir() if tracrbench_dir is None else Path(tracrbench_dir)) / "dataset" / task_name
    if not task_dir.exists():
        raise FileNotFoundError(
            f"Expected TracrBench dataset directory for {case_id!r} at {task_dir}."
        )
    return task_name


def resolve_tracrbench_task_assets(
    task_name: str,
    *,
    tracrbench_dir: Path | None = None,
) -> AdditionalTracrBenchTaskAssets:
    root = get_tracrbench_dir() if tracrbench_dir is None else Path(tracrbench_dir)
    eval_data = load_tracrbench_eval_data(tracrbench_dir=root)
    if task_name not in eval_data:
        raise FileNotFoundError(
            f"TracrBench task {task_name!r} not found in {root / 'eval_data.json'}."
        )
    task_spec = eval_data[task_name]
    task_dir = root / "dataset" / task_name
    encoder_path = task_dir / "input&output_encoder.pkl"
    tl_model_path = task_dir / "tl_model.pt"
    if not encoder_path.exists() or not tl_model_path.exists():
        missing = []
        if not encoder_path.exists():
            missing.append(str(encoder_path))
        if not tl_model_path.exists():
            missing.append(str(tl_model_path))
        raise FileNotFoundError(
            "Missing required vendored TracrBench task assets for "
            f"{task_name!r}: {', '.join(missing)}"
        )
    return AdditionalTracrBenchTaskAssets(
        case_id="",
        task_name=task_name,
        task_spec=task_spec,
        task_dir=task_dir,
        encoder_path=encoder_path,
        tl_model_path=tl_model_path,
    )


def resolve_additional_tracrbench_task_assets(
    case_id: str,
    *,
    tracrbench_dir: Path | None = None,
) -> AdditionalTracrBenchTaskAssets:
    """Resolve raw TracrBench task assets for one curated ATB case."""
    task_assets = resolve_tracrbench_task_assets(
        resolve_additional_tracrbench_task_name(case_id, tracrbench_dir=tracrbench_dir),
        tracrbench_dir=tracrbench_dir,
    )
    return AdditionalTracrBenchTaskAssets(
        case_id=case_id,
        task_name=task_assets.task_name,
        task_spec=task_assets.task_spec,
        task_dir=task_assets.task_dir,
        encoder_path=task_assets.encoder_path,
        tl_model_path=task_assets.tl_model_path,
    )


# =============================================================================
# Tracr Tasks (from auto-circuit)
# =============================================================================


@dataclass
class TracrTask:
    """One compiled Tracr task, its patchable graph, and its true edge set."""
    task_name: str
    model: HookedTransformer
    patchable_model: PatchableModel
    gt_edges: set[Edge]
    seq_len: int


def load_tracr_task(
    task: TRACR_TASK_KEY,
    device: str = "cpu",
    factorized: bool = True,
    separate_qkv: bool = True,
) -> TracrTask:
    """Compile one Tracr program and recover its ground-truth edges.

    A factorized graph resolves importance per edge rather than per component,
    and separating the Q, K, and V inputs resolves it per attention role.
    Both are on by default and both change what an edge means, so a circuit
    from one setting cannot be compared against a circuit from another.
    """
    model, tracr_model = get_tracr_model(task, device=device)

    # Tracr models use max_seq_len=5, plus one position for BOS.
    seq_len = 6

    patch_model = patchable_model(
        model,
        factorized=factorized,
        slice_output="not_first_seq",  # Tracr needs this for proper evaluation
        seq_len=seq_len,
        separate_qkv=separate_qkv,
        device=device,
    )

    if task == "reverse":
        gt_edges = tracr_reverse_true_edges(patch_model)
    elif task == "xproportion":
        gt_edges = tracr_xproportion_official_edges(patch_model)
    else:
        raise ValueError(f"Unknown Tracr task: {task}")

    return TracrTask(
        task_name=task,
        model=model,
        patchable_model=patch_model,
        gt_edges=gt_edges,
        seq_len=seq_len,
    )


def load_all_tracr_tasks(
    device: str = "cpu",
    factorized: bool = True,
    separate_qkv: bool = True,
) -> list[TracrTask]:
    circuits = []
    for task in TRACR_TASKS:
        try:
            circuit = load_tracr_task(
                task,
                device=device,
                factorized=factorized,
                separate_qkv=separate_qkv,
            )
            circuits.append(circuit)
        except Exception as e:
            print(f"Warning: Failed to load Tracr task '{task}': {e}")
            continue
    return circuits


# =============================================================================
# InterpBench Tasks (from HuggingFace)
# =============================================================================


@dataclass
class InterpBenchTask:
    """One staged InterpBench case, its model, and its true edge set.

    Ground-truth edges are ``(source hook, destination hook)`` pairs in
    InterpBench's own hook-name spelling, not auto-circuit's.
    """
    case_id: str
    model: HookedTransformer
    gt_edges: List[Tuple[str, str]]
    task_description: str = ""
    task_type: str = "classification"
    config: Dict = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)

    @property
    def n_edges(self) -> int:
        return len(self.gt_edges)

    @property
    def n_layers(self) -> int:
        return self.config.get("n_layers", 0)

    @property
    def n_heads(self) -> int:
        return self.config.get("n_heads", 0)


@dataclass(frozen=True)
class InterpBenchCasePaths:
    """Resolved file paths for one InterpBench-style case."""

    case_id: str
    source_root: Path
    case_dir: Path
    model_path: Path
    config_path: Path
    edges_path: Path
    meta_path: Path | None
    manifest_path: Path | None


def _case_sort_key(case_id: str) -> tuple[int, int | str]:
    if case_id.isdigit():
        return (0, int(case_id))
    return (1, case_id)


def _iter_interpbench_case_roots() -> tuple[Path, ...]:
    roots: list[Path] = [get_interpbench_dir()]
    additional_root = get_additional_tracrbench_dir()
    if additional_root != roots[0]:
        roots.append(additional_root)
    return tuple(roots)


def _resolve_case_file(
    case_dir: Path,
    primary_name: str,
    pattern: str,
) -> Path | None:
    primary = case_dir / primary_name
    if primary.exists():
        return primary
    matches = sorted(path for path in case_dir.glob(pattern) if path.is_file())
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(
            f"Expected exactly one {pattern} file in {case_dir}, found {len(matches)}."
        )
    return matches[0]


def resolve_additional_tracrbench_case_module_path(case_id: str) -> Path | None:
    """Resolve a staged benchmark-case module for one ATB case ID."""
    staged_root = get_additional_tracrbench_cases_dir()
    candidates = (
        staged_root / f"case_{case_id}.py",
        staged_root / "circuits_benchmark" / "benchmark" / "cases" / f"case_{case_id}.py",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_additional_tracrbench_validation_manifest() -> dict[str, object]:
    """Load the ATB validation manifest, preferring a full-coverage sidecar."""
    maintained_manifest_path = get_additional_tracrbench_validation_manifest_path()
    suffix = maintained_manifest_path.suffix
    canonical_name = (
        f"{maintained_manifest_path.stem}_canonical{suffix}"
        if suffix
        else f"{maintained_manifest_path.name}_canonical"
    )
    canonical_manifest_path = maintained_manifest_path.with_name(canonical_name)
    if canonical_manifest_path.exists():
        manifest_path = canonical_manifest_path
    else:
        manifest_path = maintained_manifest_path
    if not manifest_path.exists():
        return {
            "manifest_path": str(manifest_path),
            "is_canonical_manifest": bool(manifest_path == canonical_manifest_path),
            "validated_case_ids": [],
            "failed_case_ids": [],
            "results": {},
        }
    with open(manifest_path, "r") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected ATB validation manifest at {manifest_path} to decode to a dict, "
            f"got {type(payload)!r}."
        )
    results = payload.get("results", {})
    if not isinstance(results, dict):
        raise TypeError(
            f"Expected ATB validation manifest results at {manifest_path} to be a dict, "
            f"got {type(results)!r}."
        )
    validated_case_ids = payload.get("validated_case_ids", [])
    failed_case_ids = payload.get("failed_case_ids", [])
    if not isinstance(validated_case_ids, list) or not isinstance(failed_case_ids, list):
        raise TypeError(
            f"Expected ATB validation manifest at {manifest_path} to contain list-valued "
            "'validated_case_ids' and 'failed_case_ids'."
        )
    return {
        **payload,
        "manifest_path": str(manifest_path),
        "is_canonical_manifest": bool(manifest_path == canonical_manifest_path),
        "validated_case_ids": [str(case_id) for case_id in validated_case_ids],
        "failed_case_ids": [str(case_id) for case_id in failed_case_ids],
        "results": results,
    }


def resolve_interpbench_case_paths(case_id: str) -> InterpBenchCasePaths:
    """Resolve one case's files, taking the first root that holds all of them.

    A root whose case directory is missing any of the model, config, or edge
    file is skipped rather than reported, and exhausting every root raises
    ``FileNotFoundError``.
    A directory holding two candidates for one file is ambiguous and raises
    ``ValueError``.
    """
    for root in _iter_interpbench_case_roots():
        case_dir = root / case_id
        if not case_dir.exists():
            continue
        model_path = _resolve_case_file(case_dir, "ll_model.pth", "ll_model*.pth")
        config_path = _resolve_case_file(case_dir, "ll_model_cfg.pkl", "ll_model_cfg*.pkl")
        edges_path = case_dir / "edges.pkl"
        if model_path is None or config_path is None or not edges_path.exists():
            continue
        meta_path = _resolve_case_file(case_dir, "meta.json", "meta*.json")
        manifest_path = case_dir / "manifest.json"
        return InterpBenchCasePaths(
            case_id=case_id,
            source_root=root,
            case_dir=case_dir,
            model_path=model_path,
            config_path=config_path,
            edges_path=edges_path,
            meta_path=meta_path,
            manifest_path=manifest_path if manifest_path.exists() else None,
        )
    raise FileNotFoundError(f"InterpBench-style case {case_id} not found in any configured root.")


def list_interpbench_case_ids_on_disk(*, include_ioi: bool = True) -> list[str]:
    """List all InterpBench-style case IDs currently staged on disk."""
    ordered_case_ids: list[str] = []
    seen_case_ids: set[str] = set()
    for root in _iter_interpbench_case_roots():
        if not root.exists():
            continue
        root_case_ids = sorted(
            (item.name for item in root.iterdir() if item.is_dir()),
            key=_case_sort_key,
        )
        for case_id in root_case_ids:
            if case_id in seen_case_ids:
                continue
            if not include_ioi and "ioi" in case_id.lower():
                continue
            item = root / case_id
            if not item.is_dir():
                continue
            try:
                resolve_interpbench_case_paths(case_id)
            except (FileNotFoundError, ValueError):
                continue
            seen_case_ids.add(case_id)
            ordered_case_ids.append(case_id)
    return ordered_case_ids


def canonical_interpbench_case_ids(*, include_ioi: bool = True) -> list[str]:
    """Return the published InterpBench case inventory, from benchmark metadata.

    This is the suite as released, so it is stricter than
    ``list_interpbench_case_ids_on_disk(...)``, which reports whatever happens
    to be staged locally.
    """
    metadata = load_interpbench_metadata()
    cases = metadata.get("cases", [])
    if not isinstance(cases, list):
        raise TypeError(
            "InterpBench benchmark_metadata.json must expose a list-valued 'cases' field."
        )
    ordered_case_ids: list[str] = []
    seen_case_ids: set[str] = set()
    for row in cases:
        if not isinstance(row, Mapping):
            raise TypeError(
                "InterpBench benchmark_metadata.json 'cases' entries must decode to mappings."
            )
        case_id = str(row.get("case_id", "")).strip()
        if not case_id or case_id in seen_case_ids:
            continue
        if not include_ioi and "ioi" in case_id.lower():
            continue
        seen_case_ids.add(case_id)
        ordered_case_ids.append(case_id)
    if not ordered_case_ids:
        raise ValueError(
            "InterpBench benchmark_metadata.json did not expose any canonical case IDs."
        )
    return sorted(ordered_case_ids, key=_case_sort_key)


def validated_additional_tracrbench_case_ids(
    *,
    require_validated_cases: bool = False,
) -> list[str]:
    """Return the validated curated ATB case IDs, in curated order."""
    validation_manifest = load_additional_tracrbench_validation_manifest()
    manifest_path = str(validation_manifest.get("manifest_path", ""))
    raw_validated_case_ids = [
        str(case_id)
        for case_id in validation_manifest.get("validated_case_ids", [])
    ]
    unknown_case_ids = sorted(
        {
            case_id
            for case_id in raw_validated_case_ids
            if case_id not in ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME
        },
        key=_case_sort_key,
    )
    if unknown_case_ids:
        raise ValueError(
            "ATB validation manifest contains case IDs outside the curated ATB contract: "
            f"{unknown_case_ids}. Manifest: {manifest_path}."
        )
    validated_case_id_set = set(raw_validated_case_ids)
    ordered_case_ids = [
        case_id
        for case_id in ADDITIONAL_TRACRBENCH_CASE_IDS
        if case_id in validated_case_id_set
    ]
    if require_validated_cases and not ordered_case_ids:
        raise ValueError(
            "Maintained structural InterpBench+ATB bank resolution requires a validated "
            "ATB contract, but the maintained validation manifest did not admit any "
            f"curated ATB case IDs. Manifest: {manifest_path}."
        )
    if require_validated_cases and len(ordered_case_ids) != len(ADDITIONAL_TRACRBENCH_CASE_IDS):
        missing_case_ids = [
            case_id
            for case_id in ADDITIONAL_TRACRBENCH_CASE_IDS
            if case_id not in validated_case_id_set
        ]
        preview = ", ".join(missing_case_ids[:8])
        if len(missing_case_ids) > 8:
            preview += ", ..."
        raise ValueError(
            "Maintained structural InterpBench+ATB bank resolution requires the canonical "
            "validated ATB contract to cover every curated ATB case ID, but the preferred "
            f"canonical manifest is missing: {preview}. Manifest: {manifest_path}."
        )
    return ordered_case_ids


def summarize_additional_tracrbench_staging() -> dict[str, object]:
    """Report how completely the curated ATB cases are staged under the data root.

    A case counts as ready when its published artifacts are present and it has
    either a staged benchmark-case module or an artifact-only reconstruction
    already validated in the local manifest.
    """
    validation_manifest = load_additional_tracrbench_validation_manifest()
    validated_artifact_only_case_ids = {
        str(case_id) for case_id in validation_manifest.get("validated_case_ids", [])
    }
    validation_results = validation_manifest.get("results", {})
    try:
        has_tracrbench_task_specs = bool(list_tracrbench_task_names())
    except (FileNotFoundError, TypeError, ValueError):
        has_tracrbench_task_specs = False
    ready_case_ids: list[str] = []
    missing_artifact_case_ids: list[str] = []
    missing_case_module_ids: list[str] = []
    artifact_only_ready_case_ids: list[str] = []
    unvalidated_artifact_only_case_ids: list[str] = []
    missing_tracrbench_task_asset_case_ids: list[str] = []
    missing_trusted_case_implementation_ids: list[str] = []
    for case_id in ADDITIONAL_TRACRBENCH_CASE_IDS:
        try:
            resolve_interpbench_case_paths(case_id)
        except (FileNotFoundError, ValueError):
            missing_artifact_case_ids.append(case_id)
            has_artifacts = False
        else:
            has_artifacts = True
        has_case_module = resolve_additional_tracrbench_case_module_path(case_id) is not None
        if not has_case_module:
            missing_case_module_ids.append(case_id)
        has_validated_artifact_only = case_id in validated_artifact_only_case_ids
        if has_artifacts and has_validated_artifact_only:
            artifact_only_ready_case_ids.append(case_id)
        if has_artifacts and not has_case_module and not has_validated_artifact_only:
            if has_tracrbench_task_specs:
                unvalidated_artifact_only_case_ids.append(case_id)
            else:
                missing_tracrbench_task_asset_case_ids.append(case_id)
        if has_artifacts and (has_case_module or has_validated_artifact_only):
            ready_case_ids.append(case_id)
        if has_artifacts and not (has_case_module or has_validated_artifact_only):
            missing_trusted_case_implementation_ids.append(case_id)
    payload = {
        "expected_case_ids": list(ADDITIONAL_TRACRBENCH_CASE_IDS),
        "ready_case_ids": ready_case_ids,
        "missing_artifact_case_ids": missing_artifact_case_ids,
        "missing_case_module_ids": missing_case_module_ids,
        "artifact_only_ready_case_ids": artifact_only_ready_case_ids,
        "validated_artifact_only_case_ids": artifact_only_ready_case_ids,
        "unvalidated_artifact_only_case_ids": unvalidated_artifact_only_case_ids,
        "missing_tracrbench_task_asset_case_ids": missing_tracrbench_task_asset_case_ids,
        "missing_trusted_case_implementation_ids": missing_trusted_case_implementation_ids,
        "validation_manifest_path": validation_manifest["manifest_path"],
        "validation_results": validation_results,
        "n_expected": len(ADDITIONAL_TRACRBENCH_CASE_IDS),
        "n_ready": len(ready_case_ids),
        "n_missing_artifacts": len(missing_artifact_case_ids),
        "n_missing_case_modules": len(missing_case_module_ids),
        "n_artifact_only_ready": len(artifact_only_ready_case_ids),
        "n_unvalidated_artifact_only": len(unvalidated_artifact_only_case_ids),
        "n_missing_tracrbench_task_assets": len(missing_tracrbench_task_asset_case_ids),
        "n_missing_trusted_case_implementations": len(missing_trusted_case_implementation_ids),
    }
    maintained_case_id_set = set(STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS)
    maintained_ready_case_ids = [
        case_id for case_id in ready_case_ids if case_id in maintained_case_id_set
    ]
    maintained_missing_artifact_case_ids = [
        case_id for case_id in missing_artifact_case_ids if case_id in maintained_case_id_set
    ]
    maintained_missing_case_module_ids = [
        case_id for case_id in missing_case_module_ids if case_id in maintained_case_id_set
    ]
    maintained_artifact_only_ready_case_ids = [
        case_id for case_id in artifact_only_ready_case_ids if case_id in maintained_case_id_set
    ]
    maintained_unvalidated_artifact_only_case_ids = [
        case_id
        for case_id in unvalidated_artifact_only_case_ids
        if case_id in maintained_case_id_set
    ]
    maintained_missing_tracrbench_task_asset_case_ids = [
        case_id
        for case_id in missing_tracrbench_task_asset_case_ids
        if case_id in maintained_case_id_set
    ]
    maintained_missing_trusted_case_implementation_ids = [
        case_id
        for case_id in missing_trusted_case_implementation_ids
        if case_id in maintained_case_id_set
    ]
    payload.update(
        {
            "maintained_expected_case_ids": list(STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS),
            "maintained_ready_case_ids": maintained_ready_case_ids,
            "maintained_missing_artifact_case_ids": maintained_missing_artifact_case_ids,
            "maintained_missing_case_module_ids": maintained_missing_case_module_ids,
            "maintained_artifact_only_ready_case_ids": maintained_artifact_only_ready_case_ids,
            "maintained_validated_artifact_only_case_ids": maintained_artifact_only_ready_case_ids,
            "maintained_unvalidated_artifact_only_case_ids": maintained_unvalidated_artifact_only_case_ids,
            "maintained_missing_tracrbench_task_asset_case_ids": maintained_missing_tracrbench_task_asset_case_ids,
            "maintained_missing_trusted_case_implementation_ids": maintained_missing_trusted_case_implementation_ids,
            "maintained_n_expected": len(STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS),
            "maintained_n_ready": len(maintained_ready_case_ids),
            "maintained_n_missing_artifacts": len(maintained_missing_artifact_case_ids),
            "maintained_n_missing_case_modules": len(maintained_missing_case_module_ids),
            "maintained_n_artifact_only_ready": len(maintained_artifact_only_ready_case_ids),
            "maintained_n_unvalidated_artifact_only": len(
                maintained_unvalidated_artifact_only_case_ids
            ),
            "maintained_n_missing_tracrbench_task_assets": len(
                maintained_missing_tracrbench_task_asset_case_ids
            ),
            "maintained_n_missing_trusted_case_implementations": len(
                maintained_missing_trusted_case_implementation_ids
            ),
        }
    )
    return payload


def list_interpbench_cases() -> List[str]:
    """List the staged numeric case IDs, excluding named cases such as ``ioi``."""
    return [case_id for case_id in list_interpbench_case_ids_on_disk() if case_id.isdigit()]


def load_interpbench_metadata() -> Dict:
    interpbench_dir = get_interpbench_dir()
    metadata_file = interpbench_dir / "benchmark_metadata.json"

    if not metadata_file.exists():
        return {}

    with open(metadata_file, "r") as f:
        return json.load(f)


def get_case_metadata(case_id: str) -> Dict:
    metadata = load_interpbench_metadata()
    cases = metadata.get("cases", [])

    for case in cases:
        if case.get("case_id") == case_id:
            return case

    try:
        case_paths = resolve_interpbench_case_paths(case_id)
    except FileNotFoundError:
        return {}
    if case_paths.manifest_path is not None:
        with open(case_paths.manifest_path, "r") as f:
            return json.load(f)
    return {}


def load_interpbench_task(
    case_id: str,
    device: str = "cpu",
) -> InterpBenchTask:
    """Load one staged case, its weights, and its ground-truth edges.

    Raises ``FileNotFoundError`` when no configured root holds a complete case
    directory, so a case missing only its edge list is reported the same way as
    one that was never staged.
    The returned model carries a :class:`PassthroughTokenizer` and a BOS
    position of zero, which is what the attribution methods assume.
    """
    case_paths = resolve_interpbench_case_paths(case_id)

    with open(case_paths.config_path, "rb") as f:
        config_dict = pickle.load(f)
    config_dict = dict(config_dict)
    config_dict["device"] = str(device)
    config_dict = _normalize_hooked_transformer_config_dict(config_dict)
    _configure_native_ioi_config_dict(case_id, config_dict)

    tl_config = HookedTransformerConfig.from_dict(config_dict)

    model = HookedTransformer(tl_config)

    state_dict = _load_state_dict(case_paths.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device, print_details=False)
    model.eval()

    # EAP reaches for a tokenizer even though these inputs are already tokens.
    model.tokenizer = PassthroughTokenizer()
    model.cfg.tokenizer_prepends_bos = True  # These prompts already carry BOS at position 0.

    with open(case_paths.edges_path, "rb") as f:
        gt_edges = pickle.load(f)

    meta = {}
    if case_paths.meta_path is not None and case_paths.meta_path.exists():
        with open(case_paths.meta_path, "r") as f:
            meta = json.load(f)

    case_meta = get_case_metadata(case_id)
    task_description = (
        str(case_meta.get("task_description", ""))
        or str(case_meta.get("task_name", ""))
        or str(case_meta.get("description", ""))
        or str(meta.get("task_description", ""))
        or str(meta.get("task_name", ""))
        or str(meta.get("description", ""))
    )

    task_type = "classification"
    if "regression" in task_description.lower():
        task_type = "regression"

    return InterpBenchTask(
        case_id=case_id,
        model=model,
        gt_edges=gt_edges,
        task_description=task_description,
        task_type=task_type,
        config=config_dict,
        meta=meta,
    )


def load_interpbench_tasks(
    case_ids: Optional[List[str]] = None,
    device: str = "cpu",
    skip_errors: bool = True,
) -> List[InterpBenchTask]:
    """Load every staged case, or only ``case_ids``.

    With ``skip_errors`` set, a case that fails to load is logged and dropped,
    so the result can be shorter than asked for.
    """
    if case_ids is None:
        case_ids = list_interpbench_cases()

    tasks = []
    for case_id in case_ids:
        try:
            task = load_interpbench_task(case_id, device=device)
            tasks.append(task)
        except Exception as e:
            if skip_errors:
                print(f"Warning: Failed to load InterpBench case {case_id}: {e}")
            else:
                raise

    return tasks


# =============================================================================
# Unified Interface
# =============================================================================


def get_available_tasks() -> Dict[str, List[str]]:
    """Return the available task names under ``"tracr"`` and ``"interpbench"``."""
    return {
        "tracr": TRACR_TASKS.copy(),
        "interpbench": list_interpbench_cases(),
    }


def count_available_tasks() -> Dict[str, int]:
    available = get_available_tasks()
    return {k: len(v) for k, v in available.items()}
