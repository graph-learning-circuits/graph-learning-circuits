"""Load InterpBench models and AdditionalTracrBench programs from local files."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import pickle
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from mi.data.additional_tracrbench_cases import ADDITIONAL_TRACRBENCH_CASES
from mi.utils.paths import (
    get_additional_tracrbench_dir,
    get_interpbench_dir,
    get_repo_root,
)


class PassthroughTokenizer:
    """Return token tensors for TransformerLens calls that expect a tokenizer."""

    bos_token_id = 0
    # The negative padding ID keeps all input tokens in the attention mask.
    pad_token_id = -1
    padding_side = "right"

    def __call__(
        self,
        inputs,
        **kwargs,
    ):
        if isinstance(inputs, torch.Tensor):
            return {"input_ids": inputs}
        elif isinstance(inputs, list) and len(inputs) > 0:
            if isinstance(inputs[0], torch.Tensor):
                return {"input_ids": torch.stack(inputs)}

        raise ValueError(
            f"PassthroughTokenizer expects tensor inputs, got {type(inputs)}."
        )

    def encode(self, text, **kwargs):
        raise NotImplementedError(
            "PassthroughTokenizer does not support text encoding."
        )

    def decode(self, token_ids, **kwargs):
        raise NotImplementedError("PassthroughTokenizer does not support decoding.")


# Make the Tracr submodule importable for loading RASP programs.
TRACR_PATH = get_repo_root() / "submodules" / "tracr"
if str(TRACR_PATH) not in sys.path:
    sys.path.insert(0, str(TRACR_PATH))


def _load_state_dict(
    path: Path | str,
    *,
    map_location: str | torch.device,
) -> Mapping[str, torch.Tensor]:
    """Load a model state dictionary."""
    state_dict = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(state_dict, Mapping):
        raise TypeError(
            f"Expected a state dict mapping from {path}, got {type(state_dict)!r}."
        )
    return state_dict


def _normalize_hooked_transformer_config_dict(
    config_dict: Mapping[str, object],
) -> dict[str, object]:
    """Drop the keys that HookedTransformerConfig does not accept."""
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


ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME: dict[str, str] = {
    case_id: specification.program_name
    for case_id, specification in ADDITIONAL_TRACRBENCH_CASES.items()
}

ADDITIONAL_TRACRBENCH_CASE_IDS: tuple[str, ...] = tuple(
    ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME
)


def resolve_additional_tracrbench_program_source_path(case_id: str) -> Path:
    """Return the RASP source path of an AdditionalTracrBench case."""
    task_name = ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME.get(str(case_id))
    if task_name is None:
        raise FileNotFoundError(f"Unknown AdditionalTracrBench case ID {case_id!r}.")
    source_path = (
        Path(__file__).with_name("additional_tracrbench_programs") / f"{task_name}.py"
    )
    if not source_path.is_file():
        raise FileNotFoundError(
            f"AdditionalTracrBench program source for case {case_id!r} not found at {source_path}."
        )
    return source_path


def load_additional_tracrbench_program_source(case_id: str) -> str:
    """Read the RASP source of an AdditionalTracrBench case."""
    return resolve_additional_tracrbench_program_source_path(case_id).read_text(
        encoding="utf-8"
    )


def load_additional_tracrbench_program(case_id: str):
    """Build the RASP program of an AdditionalTracrBench case."""
    resolved_case_id = str(case_id)
    task_name = ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME.get(resolved_case_id)
    if task_name is None:
        raise FileNotFoundError(
            f"Unknown AdditionalTracrBench case ID {resolved_case_id!r}."
        )
    module = importlib.import_module(
        f"mi.data.additional_tracrbench_programs.{task_name}"
    )
    builder = getattr(module, task_name, None)
    if not callable(builder):
        source_path = resolve_additional_tracrbench_program_source_path(case_id)
        raise AttributeError(
            f"AdditionalTracrBench source {source_path} does not define callable {task_name!r}."
        )
    return builder()


# InterpBench cases


@dataclass
class InterpBenchTask:
    """One InterpBench case and its model."""

    case_id: str
    model: HookedTransformer
    task_description: str = ""
    task_type: str = "classification"
    config: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class InterpBenchCasePaths:
    """File paths of one InterpBench or AdditionalTracrBench case."""

    case_id: str
    source_root: Path
    case_dir: Path
    model_path: Path
    config_path: Path
    meta_path: Path | None
    manifest_path: Path | None


def case_sort_key(case_id: str) -> tuple[int, int | str]:
    if str(case_id).isdigit():
        return (0, int(case_id))
    return (1, str(case_id))


def _iter_interpbench_case_roots() -> tuple[Path, ...]:
    roots: list[Path] = [get_interpbench_dir()]
    additional_root = get_additional_tracrbench_dir()
    if additional_root != roots[0]:
        roots.append(additional_root)
    return tuple(roots)


def interpbench_case_inventory_path() -> Path:
    """Return the path of the InterpBench case list."""
    return get_repo_root() / "config" / "interpbench_case_inventory.json"


def load_interpbench_case_inventory() -> dict[str, object]:
    """Load the InterpBench case list and check it against the pinned InterpBench release."""
    path = interpbench_case_inventory_path()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected {path} to decode to a mapping.")
    if payload.get("benchmark") != "interpbench" or int(payload.get("version", 0)) != 1:
        raise ValueError(f"Unsupported InterpBench case list in {path}.")
    source = payload.get("source")
    if not isinstance(source, Mapping):
        raise TypeError(f"Expected a 'source' object in {path}.")
    required_source = {
        "repository": "cybershiptrooper/InterpBench",
        "revision": "a1242a84f8a4d07d1be9a8f5ec710415198016b2",
        "benchmark_metadata_path": "benchmark_metadata.json",
        "benchmark_metadata_git_blob_sha1": "cf524b0c349b528acaca9afb2c72603eaef3e9fc",
        "benchmark_metadata_sha256": "fcc8310da47d075ccd84730367546a7f8880df2e96290cdf3ff61d227f213c0d",
        "numeric_case_ids_sha256": "c3eeec80d637b7c3e6e7cdd5b4468e2e5175e2eb6df0049405ef9a1acfe5edbd",
        "interpbench_submodule_revision": "220791e4a9cd29957ed5edfa445e7c09152d7298",
    }
    if dict(source) != required_source:
        raise ValueError(
            "The source recorded in the InterpBench case list does not match the "
            "pinned InterpBench release."
        )
    numeric_case_ids = payload.get("numeric_case_ids")
    auxiliary_case_ids = payload.get("auxiliary_case_ids")
    if not isinstance(numeric_case_ids, list) or not isinstance(
        auxiliary_case_ids, list
    ):
        raise TypeError("Expected numeric_case_ids and auxiliary_case_ids to be lists.")
    normalized_numeric = [str(case_id) for case_id in numeric_case_ids]
    if (
        len(normalized_numeric) != 84
        or len(set(normalized_numeric)) != 84
        or any(not case_id.isdigit() for case_id in normalized_numeric)
        or normalized_numeric != sorted(normalized_numeric, key=case_sort_key)
    ):
        raise ValueError(
            "Expected 84 unique numeric InterpBench case IDs in numeric order."
        )
    numeric_case_ids_sha256 = hashlib.sha256(
        json.dumps(
            normalized_numeric,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if numeric_case_ids_sha256 != required_source["numeric_case_ids_sha256"]:
        raise ValueError(
            "The numeric InterpBench case IDs do not match the SHA-256 "
            "checksum of the case ID list from the pinned InterpBench metadata."
        )
    if [str(case_id) for case_id in auxiliary_case_ids] != ["ioi", "ioi_next_token"]:
        raise ValueError("Expected auxiliary case IDs ['ioi', 'ioi_next_token'].")
    return payload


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


def _resolve_interpbench_case_paths_in_root(
    case_id: str,
    root: Path,
) -> InterpBenchCasePaths | None:
    case_dir = root / case_id
    if not case_dir.exists():
        return None
    model_path = _resolve_case_file(case_dir, "ll_model.pth", "ll_model*.pth")
    config_path = _resolve_case_file(case_dir, "ll_model_cfg.pkl", "ll_model_cfg*.pkl")
    if model_path is None or config_path is None:
        return None
    meta_path = _resolve_case_file(case_dir, "meta.json", "meta*.json")
    manifest_path = case_dir / "manifest.json"
    return InterpBenchCasePaths(
        case_id=case_id,
        source_root=root,
        case_dir=case_dir,
        model_path=model_path,
        config_path=config_path,
        meta_path=meta_path,
        manifest_path=manifest_path if manifest_path.exists() else None,
    )


def resolve_interpbench_case_paths(case_id: str) -> InterpBenchCasePaths:
    """Resolve the model and configuration files for a case.

    A data directory is used only if it contains both files.
    """
    source = resolve_interpbench_case_source(case_id)
    roots = (
        (get_additional_tracrbench_dir(),)
        if source == "courtney"
        else (get_interpbench_dir(),)
    )
    for root in roots:
        paths = _resolve_interpbench_case_paths_in_root(case_id, root)
        if paths is not None:
            return paths
    raise FileNotFoundError(
        f"Model files for case {case_id} not found in the data directory."
    )


def list_interpbench_case_ids_on_disk(*, include_ioi: bool = True) -> list[str]:
    """List the InterpBench and AdditionalTracrBench case IDs with model files on disk."""
    ordered_case_ids: list[str] = []
    seen_case_ids: set[str] = set()
    for root in _iter_interpbench_case_roots():
        if not root.exists():
            continue
        root_case_ids = sorted(
            (item.name for item in root.iterdir() if item.is_dir()),
            key=case_sort_key,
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
    """Return the InterpBench case IDs from the case list."""
    inventory = load_interpbench_case_inventory()
    case_ids = [str(case_id) for case_id in inventory["numeric_case_ids"]]
    if include_ioi:
        case_ids.extend(str(case_id) for case_id in inventory["auxiliary_case_ids"])
    return case_ids


def canonical_interpbench_case_ids_by_source(
    *,
    include_ioi: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the InterpBench case IDs and the AdditionalTracrBench case IDs."""
    original_case_ids = tuple(canonical_interpbench_case_ids(include_ioi=include_ioi))
    numeric_original_case_ids = tuple(
        case_id for case_id in original_case_ids if case_id.isdigit()
    )
    if (
        len(numeric_original_case_ids) != 84
        or len(set(numeric_original_case_ids)) != 84
    ):
        raise ValueError("Expected 84 unique numeric InterpBench case IDs.")
    additional_case_ids = tuple(ADDITIONAL_TRACRBENCH_CASE_IDS)
    if len(additional_case_ids) != 30 or len(set(additional_case_ids)) != 30:
        raise ValueError("Expected 30 unique AdditionalTracrBench case IDs.")
    overlap = set(numeric_original_case_ids) & set(additional_case_ids)
    if overlap:
        raise ValueError(
            "InterpBench and AdditionalTracrBench case IDs overlap: "
            + ", ".join(sorted(overlap, key=case_sort_key))
        )
    return original_case_ids, additional_case_ids


def resolve_interpbench_case_source(case_id: str) -> str:
    """Return the benchmark that defines a case.

    Returns ``"courtney"`` for AdditionalTracrBench and ``"original"`` for InterpBench.
    """
    resolved_case_id = str(case_id)
    if resolved_case_id in ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME:
        return "courtney"
    original_case_ids, _ = canonical_interpbench_case_ids_by_source(include_ioi=True)
    if resolved_case_id in original_case_ids:
        return "original"
    raise FileNotFoundError(
        f"Unknown case {resolved_case_id!r}. Expected an InterpBench or "
        "AdditionalTracrBench case ID."
    )


def summarize_additional_tracrbench_staging(
    *,
    artifacts_root: Path | None = None,
) -> dict[str, object]:
    """Report which AdditionalTracrBench cases have a case class, program, and model."""
    from mi.data.additional_tracrbench_cases import load_additional_tracrbench_case

    resolved_artifacts_root = (
        get_additional_tracrbench_dir()
        if artifacts_root is None
        else Path(artifacts_root)
    )
    ready_case_ids: list[str] = []
    missing_artifact_case_ids: list[str] = []
    missing_program_source_case_ids: list[str] = []
    missing_case_source_case_ids: list[str] = []

    for case_id in ADDITIONAL_TRACRBENCH_CASE_IDS:
        try:
            paths = _resolve_interpbench_case_paths_in_root(
                case_id,
                resolved_artifacts_root,
            )
        except (FileNotFoundError, ValueError):
            missing_artifact_case_ids.append(case_id)
            has_artifacts = False
        else:
            has_artifacts = paths is not None
            if not has_artifacts:
                missing_artifact_case_ids.append(case_id)

        try:
            resolve_additional_tracrbench_program_source_path(case_id)
        except FileNotFoundError:
            missing_program_source_case_ids.append(case_id)
            has_program_source = False
        else:
            has_program_source = True

        try:
            benchmark_case = load_additional_tracrbench_case(case_id)
        except (AttributeError, ImportError, FileNotFoundError, TypeError):
            missing_case_source_case_ids.append(case_id)
            has_case_source = False
        else:
            has_case_source = benchmark_case.get_name() == case_id
            if not has_case_source:
                missing_case_source_case_ids.append(case_id)

        if has_artifacts and has_program_source and has_case_source:
            ready_case_ids.append(case_id)

    payload: dict[str, object] = {
        "source": "courtney_program_map",
        "artifacts_root": str(resolved_artifacts_root),
        "expected_case_ids": list(ADDITIONAL_TRACRBENCH_CASE_IDS),
        "ready_case_ids": ready_case_ids,
        "missing_artifact_case_ids": missing_artifact_case_ids,
        "missing_program_source_case_ids": missing_program_source_case_ids,
        "missing_case_source_case_ids": missing_case_source_case_ids,
        "n_expected": len(ADDITIONAL_TRACRBENCH_CASE_IDS),
        "n_ready": len(ready_case_ids),
        "n_missing_artifacts": len(missing_artifact_case_ids),
        "n_missing_program_sources": len(missing_program_source_case_ids),
        "n_missing_case_sources": len(missing_case_source_case_ids),
    }
    return payload


def load_interpbench_metadata() -> dict:
    interpbench_dir = get_interpbench_dir()
    metadata_file = interpbench_dir / "benchmark_metadata.json"

    if not metadata_file.exists():
        return {}

    with open(metadata_file, "r") as f:
        return json.load(f)


def get_case_metadata(case_id: str) -> dict:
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
    """Load the model of one case.

    Raises FileNotFoundError if the model or configuration file is missing.
    The model uses ``PassthroughTokenizer`` and treats position zero as the BOS token.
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

    # EAP requires a tokenizer for inputs supplied as token IDs.
    model.tokenizer = PassthroughTokenizer()
    model.cfg.tokenizer_prepends_bos = True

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
        task_description=task_description,
        task_type=task_type,
        config=config_dict,
        meta=meta,
    )
