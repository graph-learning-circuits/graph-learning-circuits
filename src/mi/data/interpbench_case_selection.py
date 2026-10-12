"""Return the case IDs for training and held-out evaluation from the evaluation split."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from mi.data.feature_bank import FeatureBankLayout, list_feature_bank_manifests
from mi.data.interpbench import (
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    canonical_interpbench_case_ids,
    list_interpbench_case_ids_on_disk,
)
from mi.data.interpbench_program_analysis import (
    is_non_rasp_interpbench_case,
    load_structural_program_split_record,
)
from mi.utils.paths import get_data_dir
from mi.utils.progress import progress_stage


def unique_case_ids(raw_case_ids: str) -> list[str]:
    """Parse a comma-separated list of case IDs and drop empty entries and duplicates."""
    seen: set[str] = set()
    resolved: list[str] = []
    for item in raw_case_ids.split(","):
        case_id = item.strip()
        if not case_id or case_id in seen:
            continue
        seen.add(case_id)
        resolved.append(case_id)
    return resolved


def infer_interpbench_data_root(layout: FeatureBankLayout) -> Path | None:
    """Return the data directory two levels above the feature bank root.

    Returns None if that directory has no ``interpbench`` subdirectory.
    """
    inferred = layout.root.parent.parent
    if (inferred / "interpbench").exists():
        return inferred
    return None


def _require_interpbench_data_root(
    layout: FeatureBankLayout,
    *,
    surface: str,
) -> Path:
    resolved = infer_interpbench_data_root(layout)
    if resolved is None:
        raise ValueError(
            f"{surface} requires a feature bank root two levels below the data "
            f"directory, got {layout.root}."
        )
    return resolved


def _ordered_maintained_case_ids(*, include_ioi: bool) -> list[str]:
    ordered_case_ids = canonical_interpbench_case_ids(include_ioi=include_ioi)
    ordered_case_ids.extend(ADDITIONAL_TRACRBENCH_CASE_IDS)
    return ordered_case_ids


def _default_case_bank_and_structural_split(
    layout: FeatureBankLayout,
    *,
    include_ioi: bool = False,
    require_curated_atb: bool = True,
):
    """Return the cases of the evaluation split that are in the feature bank, and the split."""
    with progress_stage(
        "load evaluation split",
        details=f"root={layout.root}",
    ):
        structural_split = load_structural_program_split_record()
    with progress_stage(
        "order case IDs",
        details=f"include_ioi={include_ioi}",
    ):
        ordered_case_ids = _ordered_maintained_case_ids(include_ioi=include_ioi)
    staged_ioi_case_ids = (
        {
            case_id
            for case_id in list_interpbench_case_ids_on_disk(include_ioi=True)
            if is_non_rasp_interpbench_case(case_id)
        }
        if include_ioi
        else set()
    )
    maintained_case_ids = set(structural_split.trainval_case_ids) | set(
        structural_split.test_case_ids
    )
    preferred_source = [
        case_id
        for case_id in ordered_case_ids
        if case_id in maintained_case_ids
        or (
            include_ioi
            and is_non_rasp_interpbench_case(case_id)
            and case_id in staged_ioi_case_ids
        )
    ]
    with progress_stage(
        "read feature bank manifests",
        details=f"root={layout.root}",
    ):
        available = {
            manifest.case_id
            for manifest in list_feature_bank_manifests(layout, benchmark="interpbench")
        }
    if require_curated_atb:
        missing_expected = [
            case_id for case_id in preferred_source if case_id not in available
        ]
        if missing_expected:
            preview = ", ".join(missing_expected[:8])
            if len(missing_expected) > 8:
                preview += ", ..."
            raise ValueError(
                "The feature bank is missing cases of the evaluation split: "
                f"{preview}. Build the feature bank for all InterpBench and "
                "AdditionalTracrBench cases, or pass the case IDs explicitly."
            )
    resolved_case_bank = [
        case_id for case_id in preferred_source if case_id in available
    ]
    return resolved_case_bank, structural_split


def default_staged_maintained_case_bank_and_structural_split(
    *,
    include_ioi: bool = False,
    require_curated_atb: bool = True,
):
    """Return the cases of the evaluation split that have model files, and the split."""
    data_root = get_data_dir()
    ordered_case_ids = _ordered_maintained_case_ids(include_ioi=include_ioi)
    with progress_stage(
        "load evaluation split",
        details=f"root={data_root}",
    ):
        structural_split = load_structural_program_split_record()
    available = set(list_interpbench_case_ids_on_disk(include_ioi=include_ioi))
    staged_maintained_case_ids = set(structural_split.trainval_case_ids) | set(
        structural_split.test_case_ids
    )
    preferred_source = [
        case_id for case_id in ordered_case_ids if case_id in staged_maintained_case_ids
    ]
    if require_curated_atb:
        missing_expected = [
            case_id for case_id in preferred_source if case_id not in available
        ]
        if missing_expected:
            preview = ", ".join(missing_expected[:8])
            if len(missing_expected) > 8:
                preview += ", ..."
            raise ValueError(
                "Model files are missing for cases of the evaluation split: "
                f"{preview}. Add the models of all InterpBench and AdditionalTracrBench "
                "cases, or pass the case IDs explicitly."
            )
    resolved_case_bank = [
        case_id for case_id in preferred_source if case_id in available
    ]
    return resolved_case_bank, structural_split


def resolve_maintained_interpbench_case_ids(
    layout: FeatureBankLayout,
    *,
    raw_case_ids: str,
    purpose: Literal["train", "held_out_eval"],
    require_curated_atb: bool = True,
) -> list[str]:
    """Return the requested case IDs, or the default cases for ``purpose``.

    The default cases are the cases of the evaluation split that are in the feature bank.
    Training uses the cross-validation cases, and evaluation uses the held-out cases.
    Raises ValueError if a requested case is outside that set.
    """
    if not raw_case_ids:
        resolved_case_bank, structural_split = _default_case_bank_and_structural_split(
            layout,
            include_ioi=False,
            require_curated_atb=require_curated_atb,
        )
        allowed_case_ids = (
            set(structural_split.trainval_case_ids)
            if purpose == "train"
            else set(structural_split.test_case_ids)
        )
        return [
            case_id for case_id in resolved_case_bank if case_id in allowed_case_ids
        ]

    requested_case_ids = unique_case_ids(raw_case_ids)
    if not requested_case_ids:
        raise ValueError("Expected at least one InterpBench case ID in --case-ids.")

    _require_interpbench_data_root(
        layout,
        surface="--case-ids",
    )
    structural_split = load_structural_program_split_record()
    trainval_case_ids = set(structural_split.trainval_case_ids)
    test_case_ids = set(structural_split.test_case_ids)
    excluded_case_ids = set(structural_split.excluded_case_ids)
    if purpose == "train":
        allowed_case_ids = trainval_case_ids
        wrong_partition_label = "sealed_test_case_ids"
        wrong_partition_ids = [
            case_id for case_id in requested_case_ids if case_id in test_case_ids
        ]
        surface = "training"
        allowed_label = "cross-validation cases"
    else:
        allowed_case_ids = test_case_ids
        wrong_partition_label = "trainval_case_ids"
        wrong_partition_ids = [
            case_id for case_id in requested_case_ids if case_id in trainval_case_ids
        ]
        surface = "held-out evaluation"
        allowed_label = "held-out cases"
    rejected_excluded_ids = [
        case_id for case_id in requested_case_ids if case_id in excluded_case_ids
    ]
    unknown_case_ids = [
        case_id
        for case_id in requested_case_ids
        if case_id not in allowed_case_ids
        and case_id not in trainval_case_ids
        and case_id not in test_case_ids
        and case_id not in excluded_case_ids
    ]
    if wrong_partition_ids or rejected_excluded_ids or unknown_case_ids:
        details: list[str] = []
        if wrong_partition_ids:
            details.append(f"{wrong_partition_label}={wrong_partition_ids}")
        if rejected_excluded_ids:
            details.append(f"excluded_case_ids={rejected_excluded_ids}")
        if unknown_case_ids:
            details.append(f"unknown_case_ids={unknown_case_ids}")
        raise ValueError(
            f"--case-ids for {surface} must be {allowed_label}. "
            f"Rejected case IDs: {', '.join(details)}."
        )
    return requested_case_ids


def resolve_staged_maintained_interpbench_case_ids(
    *,
    raw_case_ids: str,
    purpose: Literal["train", "held_out_eval"],
    require_curated_atb: bool = True,
) -> list[str]:
    """Return the requested case IDs, or the default cases for ``purpose``.

    The default cases are the cases of the evaluation split that have model files.
    Training uses the cross-validation cases, and evaluation uses the held-out cases.
    Raises ValueError if a requested case is outside that set or has no model files.
    """
    if not raw_case_ids:
        preferred_source, structural_split = (
            default_staged_maintained_case_bank_and_structural_split(
                include_ioi=False,
                require_curated_atb=require_curated_atb,
            )
        )
        allowed_case_ids = (
            set(structural_split.trainval_case_ids)
            if purpose == "train"
            else set(structural_split.test_case_ids)
        )
        return [case_id for case_id in preferred_source if case_id in allowed_case_ids]

    requested_case_ids = unique_case_ids(raw_case_ids)
    if not requested_case_ids:
        raise ValueError("Expected at least one InterpBench case ID in --case-ids.")
    structural_split = load_structural_program_split_record()
    trainval_case_ids = set(structural_split.trainval_case_ids)
    test_case_ids = set(structural_split.test_case_ids)
    excluded_case_ids = set(structural_split.excluded_case_ids)
    available_case_ids = set(list_interpbench_case_ids_on_disk(include_ioi=False))
    if purpose == "train":
        allowed_case_ids = trainval_case_ids
        wrong_partition_label = "sealed_test_case_ids"
        wrong_partition_ids = [
            case_id for case_id in requested_case_ids if case_id in test_case_ids
        ]
        surface = "training with runtime features"
        allowed_label = "cross-validation cases"
    else:
        allowed_case_ids = test_case_ids
        wrong_partition_label = "trainval_case_ids"
        wrong_partition_ids = [
            case_id for case_id in requested_case_ids if case_id in trainval_case_ids
        ]
        surface = "held-out evaluation with runtime features"
        allowed_label = "held-out cases"
    rejected_excluded_ids = [
        case_id for case_id in requested_case_ids if case_id in excluded_case_ids
    ]
    missing_staged_ids = [
        case_id for case_id in requested_case_ids if case_id not in available_case_ids
    ]
    unknown_case_ids = [
        case_id
        for case_id in requested_case_ids
        if case_id not in allowed_case_ids
        and case_id not in trainval_case_ids
        and case_id not in test_case_ids
        and case_id not in excluded_case_ids
        and case_id not in missing_staged_ids
    ]
    if (
        wrong_partition_ids
        or rejected_excluded_ids
        or unknown_case_ids
        or missing_staged_ids
    ):
        details: list[str] = []
        if wrong_partition_ids:
            details.append(f"{wrong_partition_label}={wrong_partition_ids}")
        if rejected_excluded_ids:
            details.append(f"excluded_case_ids={rejected_excluded_ids}")
        if missing_staged_ids:
            details.append(f"cases_without_model_files={missing_staged_ids}")
        if unknown_case_ids:
            details.append(f"unknown_case_ids={unknown_case_ids}")
        raise ValueError(
            f"--case-ids for {surface} must be {allowed_label} with model "
            f"files on disk. Rejected case IDs: {', '.join(details)}."
        )
    return requested_case_ids
