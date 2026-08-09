"""InterpBench case-selection helpers shared by the line-graph entry points."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence

from mi.data.feature_bank import (
    FeatureBankLayout,
    INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT,
    list_feature_bank_manifests,
)
from mi.data.interpbench import (
    canonical_interpbench_case_ids,
    list_interpbench_case_ids_on_disk,
    validated_additional_tracrbench_case_ids,
)
from mi.data.interpbench_program_analysis import (
    build_feature_bank_structural_program_split_manifest,
    build_staged_structural_program_split_manifest,
    is_non_rasp_interpbench_case,
)
from mi.evaluation.interpbench_runtime_contract import (
    DEFAULT_INTERPBENCH_EVAL_CONTRACT,
)
from mi.utils.paths import get_data_dir, get_repo_root
from mi.utils.progress import progress_stage


@dataclass(frozen=True)
class InterpBenchEvalContractResolution:
    """Resolved native InterpBench evaluation contract and selected case IDs."""

    name: str
    version: int
    scope: str
    kind: str
    split_alias: str
    case_ids: tuple[str, ...]
    benchmark_case_ids: tuple[str, ...]
    requested_case_ids: tuple[str, ...]
    structural_holdout_case_ids: tuple[str, ...]
    availability_dependent: bool

    @property
    def is_full_benchmark_eval(self) -> bool:
        """Return whether the selected cases exactly cover the primary contract."""
        covers_named_contract = set(self.case_ids) == set(self.benchmark_case_ids) and len(
            self.case_ids
        ) == len(self.benchmark_case_ids)
        return self.name == DEFAULT_INTERPBENCH_EVAL_CONTRACT and covers_named_contract

    def metadata_fields(
        self,
        *,
        split_name: str = "val",
        eval_example_count: int = INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT,
    ) -> dict[str, object]:
        """Return stable evaluation-artifact fields for this contract."""
        full_benchmark = self.is_full_benchmark_eval
        resolved_eval_example_count = int(eval_example_count)
        if resolved_eval_example_count <= 0:
            raise ValueError(
                "InterpBench eval contract metadata requires a positive "
                f"eval_example_count, got {eval_example_count!r}."
            )
        return {
            "evaluation_stage": f"interpbench_{self.scope}_eval",
            "split_aliases": {str(split_name): self.split_alias},
            "support_set_scope": "sampled_examples",
            "support_example_count": resolved_eval_example_count,
            "support_chunking_semantics": "sampled_chunked_materialization",
            "benchmark_case_ids": list(self.benchmark_case_ids),
            "requested_case_ids": list(self.requested_case_ids),
            "availability_dependent": self.availability_dependent,
            "benchmark_scope": (
                "benchmark" if full_benchmark else "partial_non_benchmark"
            ),
            "is_full_benchmark_eval": full_benchmark,
            "is_partial_non_benchmark": not full_benchmark,
            "interpbench_eval_contract_name": self.name,
            "interpbench_eval_contract_version": self.version,
            "interpbench_eval_contract_scope": self.scope,
            "interpbench_eval_contract_kind": self.kind,
            "interpbench_eval_contract_case_ids": list(self.benchmark_case_ids),
            "interpbench_structural_holdout_case_ids": list(
                self.structural_holdout_case_ids
            ),
        }


def unique_case_ids(raw_case_ids: str) -> list[str]:
    """Return ordered unique case IDs parsed from one comma-separated CLI value."""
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
    """Infer the shared data root from one feature-bank layout when possible."""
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
            f"{surface} requires a feature-bank root under the maintained shared data layout so "
            f"the staged InterpBench/ATB data root can be inferred, but got {layout.root}."
        )
    return resolved


def _ordered_maintained_case_ids(*, include_ioi: bool) -> list[str]:
    ordered_case_ids = canonical_interpbench_case_ids(include_ioi=include_ioi)
    ordered_case_ids.extend(
        validated_additional_tracrbench_case_ids(require_validated_cases=True)
    )
    return ordered_case_ids


def default_interpbench_eval_contracts_path() -> Path:
    """Return the maintained native InterpBench eval-contract spec path."""
    return get_repo_root() / "config" / "interpbench_eval_contracts.json"


def load_interpbench_eval_contract_specs(
    path: str | Path | None = None,
) -> dict[str, object]:
    """Load the maintained native InterpBench eval-contract specs."""
    resolved = default_interpbench_eval_contracts_path() if path is None else Path(path)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected eval-contract spec {resolved} to decode to a dict.")
    contracts = payload.get("contracts")
    if not isinstance(contracts, list) or not contracts:
        raise ValueError(f"Eval-contract spec {resolved} does not define any contracts.")
    return payload


def _resolve_eval_contract_spec(
    eval_contract: str = "",
    *,
    path: str | Path | None = None,
) -> dict[str, object]:
    payload = load_interpbench_eval_contract_specs(path)
    requested = str(eval_contract).strip() or str(
        payload.get("default_contract", DEFAULT_INTERPBENCH_EVAL_CONTRACT)
    )
    contracts = payload.get("contracts")
    assert isinstance(contracts, list)
    matches = [
        dict(contract)
        for contract in contracts
        if isinstance(contract, Mapping)
        and str(contract.get("name", "")).strip() == requested
    ]
    if not matches:
        known = sorted(
            str(contract.get("name", ""))
            for contract in contracts
            if isinstance(contract, Mapping)
        )
        raise ValueError(
            f"Unknown InterpBench eval contract {requested!r}. "
            f"Known contracts: {known}."
        )
    spec = matches[0]
    if str(spec.get("benchmark", "interpbench")) != "interpbench":
        raise ValueError(
            f"Eval contract {requested!r} is not a native InterpBench contract."
        )
    return spec


def _eval_contract_inventory(
    spec: Mapping[str, object],
    *,
    structural_holdout_case_ids: Sequence[str],
) -> list[str]:
    kind = str(spec.get("kind", "")).strip()
    if kind == "explicit_case_ids":
        case_ids = [str(case_id) for case_id in spec.get("case_ids", [])]
    elif kind == "structural_test_case_ids":
        case_ids = [str(case_id) for case_id in structural_holdout_case_ids]
    else:
        raise ValueError(
            f"InterpBench eval contract {spec.get('name')!r} has unsupported kind {kind!r}."
        )
    if not case_ids:
        raise ValueError(
            f"InterpBench eval contract {spec.get('name')!r} resolved zero cases."
        )
    return case_ids


def _resolve_eval_contract_selection(
    *,
    spec: Mapping[str, object],
    raw_case_ids: str,
    benchmark_case_ids: Sequence[str],
    structural_holdout_case_ids: Sequence[str],
    available_case_ids: set[str],
    require_available_default_selection: bool,
    surface: str,
) -> InterpBenchEvalContractResolution:
    kind = str(spec.get("kind", "")).strip()
    requested_case_ids = (
        unique_case_ids(raw_case_ids) if raw_case_ids.strip() else list(benchmark_case_ids)
    )
    if not requested_case_ids:
        raise ValueError(f"{surface} requires at least one InterpBench case ID.")
    benchmark_case_id_set = set(str(case_id) for case_id in benchmark_case_ids)
    outside_contract = [
        case_id for case_id in requested_case_ids if case_id not in benchmark_case_id_set
    ]
    if outside_contract:
        raise ValueError(
            f"{surface} case IDs must belong to InterpBench eval contract "
            f"{spec.get('name')!r}. Rejected case IDs: {outside_contract}."
        )
    missing_case_ids = [
        case_id for case_id in requested_case_ids if case_id not in available_case_ids
    ]
    if raw_case_ids.strip() or require_available_default_selection:
        if missing_case_ids:
            raise ValueError(
                f"{surface} selected case IDs are not available in the requested "
                f"feature source: {missing_case_ids}."
            )
        selected_case_ids = list(requested_case_ids)
    else:
        selected_case_ids = [
            case_id for case_id in requested_case_ids if case_id in available_case_ids
        ]
        if not selected_case_ids:
            raise ValueError(
                f"{surface} found no available cases from InterpBench eval contract "
                f"{spec.get('name')!r}."
            )
    resolved_structural_holdout_case_ids = [
        str(case_id) for case_id in structural_holdout_case_ids
    ]
    if kind == "explicit_case_ids" and not resolved_structural_holdout_case_ids:
        resolved_structural_holdout_case_ids = [
            str(case_id) for case_id in benchmark_case_ids
        ]
    return InterpBenchEvalContractResolution(
        name=str(spec.get("name", "")),
        version=int(spec.get("version", 0)),
        scope=str(spec.get("scope", "")),
        kind=str(spec.get("kind", "")),
        split_alias=str(spec.get("split_alias", spec.get("scope", "interpbench_eval"))),
        case_ids=tuple(str(case_id) for case_id in selected_case_ids),
        benchmark_case_ids=tuple(str(case_id) for case_id in benchmark_case_ids),
        requested_case_ids=tuple(str(case_id) for case_id in requested_case_ids),
        structural_holdout_case_ids=tuple(resolved_structural_holdout_case_ids),
        availability_dependent=not bool(raw_case_ids.strip()),
    )


def maintained_interpbench_structural_holdout_case_ids(
    layout: FeatureBankLayout,
    *,
    split_spec: Mapping[str, object] | None = None,
) -> list[str]:
    """Return the staged sealed structural holdout inventory."""
    structural_split = build_staged_structural_program_split_manifest(
        data_root=_require_interpbench_data_root(
            layout,
            surface="Maintained InterpBench structural holdout inventory",
        ),
        split_spec=split_spec,
    )
    return list(structural_split.test_case_ids)


def _default_case_bank_and_structural_split(
    layout: FeatureBankLayout,
    *,
    include_ioi: bool = False,
    require_curated_atb: bool = True,
    split_spec: Mapping[str, object] | None = None,
):
    """Resolve the maintained staged case bank and structural split in one pass."""
    inferred_data_root = _require_interpbench_data_root(
        layout,
        surface="Maintained InterpBench case-bank resolution",
    )
    ordered_case_ids = _ordered_maintained_case_ids(include_ioi=include_ioi)
    structural_case_ids = [
        case_id
        for case_id in ordered_case_ids
        if not is_non_rasp_interpbench_case(case_id)
    ]
    with progress_stage(
        "maintained case-bank staged contract",
        details=f"include_ioi={include_ioi}",
    ):
        staged_structural_split = build_staged_structural_program_split_manifest(
            data_root=inferred_data_root,
            case_ids=structural_case_ids,
            split_spec=split_spec,
        )
    staged_maintained_case_ids = set(staged_structural_split.trainval_case_ids) | set(
        staged_structural_split.test_case_ids
    )
    requested_case_ids = [
        case_id
        for case_id in ordered_case_ids
        if case_id in staged_maintained_case_ids
    ]
    with progress_stage(
        "maintained case-bank structural split",
        details=f"root={layout.root}",
    ):
        structural_split = build_feature_bank_structural_program_split_manifest(
            layout,
            case_ids=requested_case_ids,
            allow_missing_feature_bank_case_ids=not require_curated_atb,
            data_root=inferred_data_root,
            split_spec=split_spec,
        )
    with progress_stage(
        "maintained case-bank canonical ordering",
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
        "maintained case-bank manifest scan",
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
                "Cached InterpBench feature bank is missing required full-bank cases: "
                f"{preview}. Rebuild the bank for the full staged InterpBench plus ATB suite, "
                "or pass explicit case lists for an engineering-only subset run."
            )
    resolved_case_bank = [case_id for case_id in preferred_source if case_id in available]
    return resolved_case_bank, structural_split


def default_staged_maintained_case_bank_and_structural_split(
    *,
    include_ioi: bool = False,
    require_curated_atb: bool = True,
    split_spec: Mapping[str, object] | None = None,
    n_folds: int | None = None,
):
    """Resolve the maintained staged case bank and structural split in one pass."""
    data_root = get_data_dir()
    ordered_case_ids = _ordered_maintained_case_ids(include_ioi=include_ioi)
    structural_case_ids = [
        case_id
        for case_id in ordered_case_ids
        if not is_non_rasp_interpbench_case(case_id)
    ]
    with progress_stage(
        "maintained staged case-bank structural split",
        details=f"root={data_root}",
    ):
        structural_split = build_staged_structural_program_split_manifest(
            data_root=data_root,
            case_ids=structural_case_ids,
            split_spec=split_spec,
            n_folds=n_folds,
        )
    available = set(list_interpbench_case_ids_on_disk(include_ioi=include_ioi))
    staged_maintained_case_ids = set(structural_split.trainval_case_ids) | set(
        structural_split.test_case_ids
    )
    preferred_source = [
        case_id
        for case_id in ordered_case_ids
        if case_id in staged_maintained_case_ids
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
                "Staged InterpBench artifacts are missing required maintained cases: "
                f"{preview}. Stage the full InterpBench plus ATB suite, or pass explicit "
                "case lists for an engineering-only subset run."
            )
    resolved_case_bank = [
        case_id for case_id in preferred_source if case_id in available
    ]
    return resolved_case_bank, structural_split


def resolve_maintained_interpbench_eval_contract(
    layout: FeatureBankLayout,
    *,
    raw_case_ids: str,
    eval_contract: str = "",
    require_curated_atb: bool = True,
) -> InterpBenchEvalContractResolution:
    """Resolve one named native InterpBench evaluation contract on cached features."""
    spec = _resolve_eval_contract_spec(eval_contract)
    data_root = infer_interpbench_data_root(layout)
    kind = str(spec.get("kind", "")).strip()
    if data_root is None and kind == "structural_test_case_ids":
        data_root = _require_interpbench_data_root(
            layout,
            surface="Maintained InterpBench structural eval-contract resolution",
        )
    structural_holdout_case_ids: list[str] = []
    if data_root is not None and kind == "structural_test_case_ids":
        structural_split = build_staged_structural_program_split_manifest(
            data_root=data_root,
        )
        structural_holdout_case_ids = list(structural_split.test_case_ids)
    benchmark_case_ids = _eval_contract_inventory(
        spec,
        structural_holdout_case_ids=structural_holdout_case_ids,
    )
    available_case_ids = {
        str(manifest.case_id)
        for manifest in list_feature_bank_manifests(layout, benchmark="interpbench")
    }
    return _resolve_eval_contract_selection(
        spec=spec,
        raw_case_ids=raw_case_ids,
        benchmark_case_ids=benchmark_case_ids,
        structural_holdout_case_ids=structural_holdout_case_ids,
        available_case_ids=available_case_ids,
        require_available_default_selection=require_curated_atb,
        surface="Maintained native InterpBench evaluation",
    )


def resolve_maintained_interpbench_eval_case_ids(
    layout: FeatureBankLayout,
    *,
    raw_case_ids: str,
    eval_contract: str = "",
    require_curated_atb: bool = True,
) -> list[str]:
    """Resolve cached native InterpBench eval case IDs for one named contract."""
    resolution = resolve_maintained_interpbench_eval_contract(
        layout,
        raw_case_ids=raw_case_ids,
        eval_contract=eval_contract,
        require_curated_atb=require_curated_atb,
    )
    return list(resolution.case_ids)


def resolve_staged_maintained_interpbench_eval_contract(
    *,
    raw_case_ids: str,
    eval_contract: str = "",
    require_curated_atb: bool = True,
) -> InterpBenchEvalContractResolution:
    """Resolve one named native InterpBench evaluation contract on staged artifacts."""
    data_root = get_data_dir()
    spec = _resolve_eval_contract_spec(eval_contract)
    structural_split = build_staged_structural_program_split_manifest(
        data_root=data_root,
    )
    structural_holdout_case_ids = list(structural_split.test_case_ids)
    benchmark_case_ids = _eval_contract_inventory(
        spec,
        structural_holdout_case_ids=structural_holdout_case_ids,
    )
    available_case_ids = set(list_interpbench_case_ids_on_disk(include_ioi=True))
    return _resolve_eval_contract_selection(
        spec=spec,
        raw_case_ids=raw_case_ids,
        benchmark_case_ids=benchmark_case_ids,
        structural_holdout_case_ids=structural_holdout_case_ids,
        available_case_ids=available_case_ids,
        require_available_default_selection=require_curated_atb,
        surface="Maintained native InterpBench runtime evaluation",
    )


def resolve_staged_maintained_interpbench_eval_case_ids(
    *,
    raw_case_ids: str,
    eval_contract: str = "",
    require_curated_atb: bool = True,
) -> list[str]:
    """Resolve staged native InterpBench eval case IDs for one named contract."""
    resolution = resolve_staged_maintained_interpbench_eval_contract(
        raw_case_ids=raw_case_ids,
        eval_contract=eval_contract,
        require_curated_atb=require_curated_atb,
    )
    return list(resolution.case_ids)


def resolve_maintained_interpbench_case_ids(
    layout: FeatureBankLayout,
    *,
    raw_case_ids: str,
    purpose: Literal["train", "held_out_eval"],
    require_curated_atb: bool = True,
    split_spec: Mapping[str, object] | None = None,
) -> list[str]:
    """Resolve explicit or default InterpBench case IDs on the maintained split contract."""
    if not raw_case_ids:
        resolved_case_bank, structural_split = _default_case_bank_and_structural_split(
            layout,
            include_ioi=False,
            require_curated_atb=require_curated_atb,
            split_spec=split_spec,
        )
        allowed_case_ids = (
            set(structural_split.trainval_case_ids)
            if purpose == "train"
            else set(structural_split.test_case_ids)
        )
        return [case_id for case_id in resolved_case_bank if case_id in allowed_case_ids]

    requested_case_ids = unique_case_ids(raw_case_ids)
    if not requested_case_ids:
        raise ValueError("Expected at least one InterpBench case ID in --case-ids.")

    structural_split = build_staged_structural_program_split_manifest(
        data_root=_require_interpbench_data_root(
            layout,
            surface="Explicit maintained InterpBench/ATB case selection",
        ),
        split_spec=split_spec,
    )
    trainval_case_ids = set(structural_split.trainval_case_ids)
    test_case_ids = set(structural_split.test_case_ids)
    excluded_case_ids = set(structural_split.excluded_case_ids)
    if purpose == "train":
        allowed_case_ids = trainval_case_ids
        wrong_partition_label = "sealed_test_case_ids"
        wrong_partition_ids = [
            case_id for case_id in requested_case_ids if case_id in test_case_ids
        ]
        surface = "maintained training"
        allowed_label = "train/CV pool"
    else:
        allowed_case_ids = test_case_ids
        wrong_partition_label = "trainval_case_ids"
        wrong_partition_ids = [
            case_id for case_id in requested_case_ids if case_id in trainval_case_ids
        ]
        surface = "maintained held-out evaluation"
        allowed_label = "sealed held-out test pool"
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
            f"Explicit maintained InterpBench/ATB --case-ids for {surface} must come from the "
            f"maintained {allowed_label}. Rejected case IDs: {', '.join(details)}."
        )
    return requested_case_ids


def resolve_staged_maintained_interpbench_case_ids(
    *,
    raw_case_ids: str,
    purpose: Literal["train", "held_out_eval"],
    require_curated_atb: bool = True,
) -> list[str]:
    """Resolve maintained staged case IDs without requiring cached feature banks."""
    data_root = get_data_dir()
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
        return [
            case_id
            for case_id in preferred_source
            if case_id in allowed_case_ids
        ]

    requested_case_ids = unique_case_ids(raw_case_ids)
    if not requested_case_ids:
        raise ValueError("Expected at least one InterpBench case ID in --case-ids.")
    structural_split = build_staged_structural_program_split_manifest(
        data_root=data_root,
    )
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
        surface = "maintained runtime training"
        allowed_label = "train/CV pool"
    else:
        allowed_case_ids = test_case_ids
        wrong_partition_label = "trainval_case_ids"
        wrong_partition_ids = [
            case_id for case_id in requested_case_ids if case_id in trainval_case_ids
        ]
        surface = "maintained runtime held-out evaluation"
        allowed_label = "sealed held-out test pool"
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
    if wrong_partition_ids or rejected_excluded_ids or unknown_case_ids or missing_staged_ids:
        details: list[str] = []
        if wrong_partition_ids:
            details.append(f"{wrong_partition_label}={wrong_partition_ids}")
        if rejected_excluded_ids:
            details.append(f"excluded_case_ids={rejected_excluded_ids}")
        if missing_staged_ids:
            details.append(f"missing_staged_case_ids={missing_staged_ids}")
        if unknown_case_ids:
            details.append(f"unknown_case_ids={unknown_case_ids}")
        raise ValueError(
            f"Explicit maintained InterpBench/ATB --case-ids for {surface} must come from the "
            f"maintained {allowed_label} and be staged on disk. Rejected case IDs: "
            f"{', '.join(details)}."
        )
    return requested_case_ids


__all__ = [
    "DEFAULT_INTERPBENCH_EVAL_CONTRACT",
    "InterpBenchEvalContractResolution",
    "default_interpbench_eval_contracts_path",
    "default_staged_maintained_case_bank_and_structural_split",
    "_require_interpbench_data_root",
    "infer_interpbench_data_root",
    "load_interpbench_eval_contract_specs",
    "maintained_interpbench_structural_holdout_case_ids",
    "resolve_maintained_interpbench_eval_case_ids",
    "resolve_maintained_interpbench_eval_contract",
    "resolve_maintained_interpbench_case_ids",
    "resolve_staged_maintained_interpbench_eval_case_ids",
    "resolve_staged_maintained_interpbench_eval_contract",
    "resolve_staged_maintained_interpbench_case_ids",
    "unique_case_ids",
]
