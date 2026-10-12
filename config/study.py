"""Load and validate the study manifest without importing training dependencies."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.importance.modular_pipeline import (
    ModularPipelineSelection,
    evaluate_modular_pipeline_selection,
)
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    check_structural_split_name,
    heldout_set_name,
    structural_split_paths,
)

DEFAULT_STUDY_MANIFEST_PATH = Path(__file__).with_name("studies.json")
_REPO_ROOT = Path(__file__).resolve().parents[1]
HPO_PROFILE_NAMES = ("full", "screening")
_BACKENDS = ("dagformer", "dirgnn")
_OPERATORS_BY_GRID = {
    "dagformer": {"quadratic"},
    "dirgnn": {"dirgnn", "dirgnn_gcn", "dirgnn_sage", "dirgnn_gat"},
}
_TOPOLOGY_BY_REPRESENTATION = {
    "line_digraph": "line",
    "component_graph": "component",
}
_SUFFIX_BY_CONNECTIVITY = {
    "observed_connectivity": "",
    "no_edges": "_no_edges",
    "fully_connected": "_fully_connected",
}


def _decode_json_without_duplicate_keys(raw: bytes, *, surface: str) -> object:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        payload: dict[str, object] = {}
        for key, value in pairs:
            if key in payload:
                raise ValueError(f"{surface} contains duplicate key {key!r}.")
            payload[key] = value
        return payload

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicates)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{surface} is not valid UTF-8 JSON.") from exc


def _require_fields(
    value: object,
    expected: set[str],
    *,
    surface: str,
    optional: set[str] = frozenset(),
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{surface} must be an object.")
    payload = dict(value)
    present = set(payload) - set(optional)
    if present != expected:
        raise ValueError(
            f"{surface} has the wrong field set: "
            f"missing={sorted(expected - present)} "
            f"unexpected={sorted(present - expected)}."
        )
    return payload


def _enumerate_grid(
    grid: Mapping[str, Sequence[object]],
) -> tuple[dict[str, object], ...]:
    keys = tuple(sorted(grid))
    return tuple(
        dict(zip(keys, values, strict=True))
        for values in product(*(tuple(grid[key]) for key in keys))
    )


def _minimum_factor_distance(rows: Sequence[Mapping[str, object]]) -> int:
    """Return the minimum categorical Hamming distance between distinct hyperparameter settings."""
    if len(rows) < 2:
        raise ValueError(
            "A screening profile requires at least two hyperparameter settings."
        )
    keys = tuple(sorted(rows[0]))
    if any(tuple(sorted(row)) != keys for row in rows):
        raise ValueError(
            "All hyperparameter settings in a profile must have the same factors."
        )
    return min(
        sum(left[key] != right[key] for key in keys)
        for index, left in enumerate(rows)
        for right in rows[index + 1 :]
    )


def _derived_arm_name(
    selection: ModularPipelineSelection,
    *,
    operator: str,
) -> str:
    """Return the name of the GCL configuration with the given options and operator."""
    if selection.feature_creation == "raw_features":
        if selection.feature_alignment != "feature_attention":
            raise ValueError(
                "GCL configurations with raw features require feature attention."
            )
        feature_prefix = "feature_attention_raw"
    else:
        raise ValueError(
            f"Unsupported feature creation {selection.feature_creation!r}."
        )
    try:
        suffix = _SUFFIX_BY_CONNECTIVITY[selection.graph_connectivity]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported graph connectivity {selection.graph_connectivity!r}."
        ) from exc
    try:
        topology = _TOPOLOGY_BY_REPRESENTATION[selection.graph_representation]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported graph representation {selection.graph_representation!r}."
        ) from exc
    if selection.graph_learning not in {"dagformer", "dirgnn"}:
        raise ValueError("GCL configurations require DAGformer or DirGNN.")
    base_name = f"{feature_prefix}_{topology}_{selection.graph_learning}{suffix}"
    if selection.graph_learning == "dagformer":
        if operator == "quadratic":
            return f"{base_name}_quadratic"
        raise ValueError(f"Unsupported DAGformer operator {operator!r}.")
    if operator == "dirgnn":
        return f"{base_name}"
    if operator == "dirgnn_gcn":
        return f"{base_name}_gcn"
    if operator == "dirgnn_sage":
        return f"{base_name}_sage"
    if operator == "dirgnn_gat":
        return f"{base_name}_gat"
    raise ValueError(f"Unsupported DirGNN operator {operator!r}.")


@dataclass(frozen=True)
class StudyArm:
    """One GCL configuration in the study manifest."""

    name: str
    grid: str
    operator: str
    promotion_eligible: bool
    modular_selection: ModularPipelineSelection
    training_qkv_targets: str = "pooled"


@dataclass(frozen=True)
class LoadedStudyManifest:
    """Validated study manifest, loaded for one hyperparameter search profile."""

    path: Path
    payload: dict[str, object]
    arms: tuple[StudyArm, ...]
    hpo_profile_name: str

    @property
    def manifest_id(self) -> str:
        return str(self.payload["manifest_id"])

    @property
    def promotion_eligible_arms(self) -> tuple[StudyArm, ...]:
        """Return the configurations selected for hyperparameter search and final training."""
        return tuple(arm for arm in self.arms if arm.promotion_eligible)

    @property
    def promotion_eligible_arm_names(self) -> tuple[str, ...]:
        return tuple(arm.name for arm in self.promotion_eligible_arms)

    @property
    def hpo_profile_payload(self) -> dict[str, object]:
        profiles = self.payload["hpo_profiles"]
        assert isinstance(profiles, Mapping)
        profile = profiles[self.hpo_profile_name]
        assert isinstance(profile, Mapping)
        return dict(profile)

    @property
    def fold_count(self) -> int:
        return int(self.hpo_profile_payload["fold_count"])

    @property
    def grouped_fold_indices(self) -> tuple[int, ...]:
        return tuple(range(self.fold_count))

    @property
    def hpo_seeds(self) -> tuple[int, ...]:
        return tuple(dict(self.payload["protocol"])["hpo_seeds"])

    @property
    def post_hpo_seeds(self) -> tuple[int, ...]:
        return tuple(dict(self.payload["protocol"])["post_hpo_seeds"])

    def arm(self, name: str) -> StudyArm:
        for arm in self.arms:
            if arm.name == name:
                return arm
        raise ValueError(f"Unknown GCL configuration {name!r}.")

    def primary_grid(self, backend: str) -> dict[str, tuple[object, ...]]:
        raw = dict(self.payload["primary_grids"])[backend]
        assert isinstance(raw, Mapping)
        return {str(key): tuple(value) for key, value in raw.items()}

    def primary_configs(self, backend: str) -> tuple[dict[str, object], ...]:
        return _enumerate_grid(self.primary_grid(backend))

    def selected_config_indices(self, backend: str) -> tuple[int, ...]:
        raw = self.hpo_profile_payload["row_indices_by_backend"]
        assert isinstance(raw, Mapping)
        indices = raw[backend]
        assert isinstance(indices, list)
        return tuple(int(index) for index in indices)

    def operator_contract(self, arm: StudyArm | str) -> dict[str, object]:
        resolved = self.arm(arm) if isinstance(arm, str) else arm
        raw = dict(self.payload["operator_contracts"])[resolved.operator]
        assert isinstance(raw, Mapping)
        return dict(raw)

    def hpo_config(self, arm: StudyArm | str) -> dict[str, object]:
        contract = self.operator_contract(arm)
        raw = contract.get("hpo_config", {})
        if not isinstance(raw, Mapping):
            raise ValueError("Study operator hpo_config must be an object.")
        return dict(raw)

    def validate_cv_manifest(
        self,
        value: object,
        *,
        protocol: Mapping[str, object],
    ) -> None:
        """Check a cross-validation manifest against the split record."""
        # Import here so that loading the manifest does not need training dependencies.
        from mi.data.interpbench_program_analysis import (
            load_structural_program_split_record,
            validate_structural_program_split_record,
        )

        if not isinstance(value, Mapping):
            raise ValueError("The cross-validation manifest must be an object.")
        try:
            split_manifest = validate_structural_program_split_record(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "The cross-validation manifest is not a complete split record."
            ) from exc
        if split_manifest.to_dict() != load_structural_program_split_record().to_dict():
            raise ValueError(
                "The cross-validation manifest differs from the split record."
            )
        if (
            split_manifest.n_folds != self.fold_count
            or list(split_manifest.trainval_case_ids) != protocol.get("case_ids")
            or list(split_manifest.test_case_ids) != protocol.get("test_case_ids")
            or split_manifest.split_identity_sha256
            != protocol.get("split_identity_sha256")
            or list(split_manifest.held_out_skeleton_ids)
            != protocol.get("held_out_skeleton_ids")
        ):
            raise ValueError(
                "The cross-validation manifest does not match the fold count, "
                "case lists, or split identifier in the protocol."
            )


def _validate_protocol(payload: Mapping[str, object]) -> dict[str, object]:
    protocol = _require_fields(
        payload["protocol"],
        {
            "grid_search_profile",
            "default_hpo_profile",
            "hpo_seeds",
            "post_hpo_seeds",
            "selection_scope",
            "promotion_eligibility",
            "selection_metric",
            "selected_step_field",
            "tie_break_rule",
        },
        surface="Study protocol",
    )
    if (
        protocol["grid_search_profile"] not in HPO_PROFILE_NAMES
        or protocol["default_hpo_profile"] not in HPO_PROFILE_NAMES
        or not isinstance(protocol["hpo_seeds"], list)
        or not protocol["hpo_seeds"]
        or any(type(seed) is not int for seed in protocol["hpo_seeds"])
        or not isinstance(protocol["post_hpo_seeds"], list)
        or not protocol["post_hpo_seeds"]
        or any(type(seed) is not int for seed in protocol["post_hpo_seeds"])
        or len(set(protocol["post_hpo_seeds"])) != len(protocol["post_hpo_seeds"])
        or protocol["selection_scope"] != "per_arm"
        or protocol["promotion_eligibility"] != "per_arm"
        or protocol["selected_step_field"] != "selected_common_step"
    ):
        raise ValueError("The study protocol has invalid seeds or selection settings.")
    if protocol["selection_metric"] != {
        "name": OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
        "direction": "max",
    }:
        raise ValueError(
            "Expected the study to maximize AUROC on InterpBench's promoted edges."
        )
    if protocol["tie_break_rule"] != {
        "primary": "selection_metric",
        "primary_direction": "max",
        "secondary": "config_idx",
        "secondary_order": "ascending",
        "tertiary": "canonical_config_content_sha256",
        "tertiary_order": "ascending",
    }:
        raise ValueError("The study tie-break rule is invalid.")
    return protocol


def _validate_grids(
    payload: Mapping[str, object],
) -> dict[str, dict[str, tuple[object, ...]]]:
    grids_raw = _require_fields(
        payload["primary_grids"],
        set(_BACKENDS),
        surface="Study primary grids",
    )
    grids: dict[str, dict[str, tuple[object, ...]]] = {}
    for backend, raw_grid in grids_raw.items():
        if not isinstance(raw_grid, Mapping) or not raw_grid:
            raise ValueError(f"The {backend} grid must be a non-empty object.")
        grid = {str(key): tuple(value) for key, value in raw_grid.items()}
        if any(
            not values or len(values) != len(set(values)) for values in grid.values()
        ):
            raise ValueError(f"The {backend} grid axes must be non-empty and unique.")
        grids[backend] = grid
    if grids["dagformer"]["dropout"] != grids["dirgnn"]["dropout"]:
        raise ValueError(
            "The DAGformer and DirGNN grids must have the same dropout values."
        )
    return grids


def _validate_profiles(
    payload: Mapping[str, object],
    *,
    grids: Mapping[str, Mapping[str, tuple[object, ...]]],
) -> None:
    profiles = _require_fields(
        payload["hpo_profiles"],
        set(HPO_PROFILE_NAMES),
        surface="Study hyperparameter search profiles",
    )
    grid_sizes = {
        backend: math.prod(len(axis) for axis in grid.values())
        for backend, grid in grids.items()
    }
    for profile_name in HPO_PROFILE_NAMES:
        profile = _require_fields(
            profiles[profile_name],
            {"fold_count", "row_indices_by_backend", "design"},
            surface=f"The {profile_name} profile",
        )
        row_indices = _require_fields(
            profile["row_indices_by_backend"],
            set(_BACKENDS),
            surface=f"The {profile_name} setting indices",
        )
        if type(profile["fold_count"]) is not int or profile["fold_count"] < 2:
            raise ValueError(f"The {profile_name} fold count must be at least two.")
        for backend in _BACKENDS:
            indices = row_indices[backend]
            if (
                not isinstance(indices, list)
                or not indices
                or any(type(index) is not int for index in indices)
                or indices != sorted(indices)
                or len(indices) != len(set(indices))
                or any(index < 0 or index >= grid_sizes[backend] for index in indices)
            ):
                raise ValueError(
                    f"The {profile_name} {backend} setting indices must be sorted, "
                    "unique, and inside the grid."
                )
        design = profile["design"]
        if not isinstance(design, Mapping) or "kind" not in design:
            raise ValueError(f"The {profile_name} design must name its kind.")
        if design["kind"] == "exhaustive_cartesian_grid":
            if any(
                row_indices[backend] != list(range(grid_sizes[backend]))
                for backend in _BACKENDS
            ):
                raise ValueError(
                    f"The {profile_name} profile is an exhaustive grid but does "
                    "not list every hyperparameter setting."
                )
            continue
        if design["kind"] != "predeclared_balanced_maximin_categorical":
            raise ValueError(f"The {profile_name} design kind is unknown.")
        screening_design = _require_fields(
            design,
            {
                "kind",
                "shared_across_sibling_arms",
                "minimum_pairwise_factor_distance",
                "marginal_level_counts",
            },
            surface=f"The {profile_name} screening design",
        )
        minimum_distance = screening_design["minimum_pairwise_factor_distance"]
        if type(minimum_distance) is not int or minimum_distance < 1:
            raise ValueError(
                f"The {profile_name} minimum pairwise factor distance is invalid."
            )
        marginal_counts = _require_fields(
            screening_design["marginal_level_counts"],
            set(_BACKENDS),
            surface=f"The {profile_name} marginal level counts",
        )
        for backend in _BACKENDS:
            selected_rows = [
                _enumerate_grid(grids[backend])[index] for index in row_indices[backend]
            ]
            observed_counts = {
                factor: [
                    sum(row[factor] == level for row in selected_rows)
                    for level in grids[backend][factor]
                ]
                for factor in grids[backend]
            }
            if (
                marginal_counts[backend] != observed_counts
                or _minimum_factor_distance(selected_rows) != minimum_distance
            ):
                raise ValueError(
                    f"The {profile_name} {backend} hyperparameter settings do not match the declared "
                    "level balance and minimum pairwise factor distance."
                )


def _validate_arms(
    payload: Mapping[str, object],
    *,
    grids: Mapping[str, Mapping[str, tuple[object, ...]]],
) -> tuple[StudyArm, ...]:
    raw_arms = payload["arms"]
    if not isinstance(raw_arms, list) or not raw_arms:
        raise ValueError(
            "The study manifest must declare at least one GCL configuration."
        )
    arms: list[StudyArm] = []
    names: set[str] = set()
    identities: set[tuple[ModularPipelineSelection, str]] = set()
    for raw_arm in raw_arms:
        declared = dict(raw_arm) if isinstance(raw_arm, Mapping) else raw_arm
        training_qkv_targets = "pooled"
        if isinstance(declared, dict) and "training_qkv_targets" in declared:
            training_qkv_targets = str(declared.pop("training_qkv_targets"))
        arm = _require_fields(
            declared,
            {"name", "grid", "operator", "promotion_eligible", "modular_selection"},
            surface="GCL configuration",
        )
        selection_payload = _require_fields(
            arm["modular_selection"],
            {
                "feature_creation",
                "feature_alignment",
                "graph_representation",
                "graph_learning",
                "graph_connectivity",
            },
            surface="Study modular selection",
            optional={},
        )
        selection = ModularPipelineSelection(**selection_payload)
        name = str(arm["name"])
        grid = str(arm["grid"])
        operator = str(arm["operator"])
        promotion_eligible = arm["promotion_eligible"]
        identity = (selection, operator, training_qkv_targets)
        derived_name = _derived_arm_name(selection, operator=operator)
        if training_qkv_targets == "separate":
            derived_name = f"{derived_name}_qkv_separate"
        elif training_qkv_targets != "pooled":
            raise ValueError(
                f"GCL configuration {name!r} training_qkv_targets must be 'pooled' or "
                f"'separate', got {training_qkv_targets!r}."
            )
        if (
            not name
            or name in names
            or identity in identities
            or name != derived_name
            or type(promotion_eligible) is not bool
            or grid not in grids
            or grid != selection.graph_learning
            or operator not in _OPERATORS_BY_GRID[grid]
        ):
            raise ValueError(
                f"GCL configuration {name!r} is a duplicate or does not match its "
                "options, grid, or operator."
            )
        compatibility = evaluate_modular_pipeline_selection(selection)
        if not compatibility.executable:
            reasons = "; ".join(compatibility.reasons) or "unknown incompatibility"
            raise ValueError(f"GCL configuration {name!r} cannot run: {reasons}.")
        names.add(name)
        identities.add(identity)
        arms.append(
            StudyArm(
                name,
                grid,
                operator,
                promotion_eligible,
                selection,
                training_qkv_targets,
            )
        )
    if not any(arm.promotion_eligible for arm in arms):
        raise ValueError(
            "The study manifest must select a GCL configuration for final training."
        )
    return tuple(arms)


def _validate_operator_contracts(payload: Mapping[str, object]) -> None:
    operators = _require_fields(
        payload["operator_contracts"],
        set().union(*_OPERATORS_BY_GRID.values()),
        surface="Study operator settings",
    )
    quadratic = _require_fields(
        operators["quadratic"],
        {"hpo_config", "fixed_runtime_config", "semantic_contract"},
        surface="The DAGformer operator settings",
    )
    if quadratic["hpo_config"] != {}:
        raise ValueError(
            "The DAGformer hpo_config must be empty because DAGformer has no "
            "selectable attention backend."
        )
    _require_fields(
        quadratic["fixed_runtime_config"],
        set(),
        surface="The DAGformer fixed_runtime_config",
    )
    semantic_contract = quadratic["semantic_contract"]
    if not isinstance(semantic_contract, Mapping):
        raise ValueError("The DAGformer semantic_contract must be an object.")
    normalization_policy = semantic_contract.get("normalization_policy")
    if normalization_policy != {
        "observed_connectivity": True,
        "no_edges": True,
        "fully_connected": True,
        "rationale": "official_training_batchnorm_with_adjacency_only_connectivity_controls",
    }:
        raise ValueError("The DAGformer normalization policy is invalid.")
    for operator_name in ("dirgnn_gcn", "dirgnn_sage", "dirgnn_gat"):
        contract = _require_fields(
            operators[operator_name],
            {"implementation", "hpo_config", "semantic_contract"},
            surface=f"The {operator_name} operator settings",
        )
        convolution = operator_name.removeprefix("dirgnn_")
        if contract["hpo_config"] != {"dirgnn_convolution": convolution}:
            raise ValueError(
                f"The {operator_name} operator must select the {convolution} "
                "convolution."
            )
    if "implementation" not in _require_fields(
        operators["dirgnn"],
        {"implementation"},
        surface="The GraphConv DirGNN operator settings",
    ):
        raise ValueError(
            "The GraphConv DirGNN operator settings must name an implementation."
        )


def _validate_referenced_files(payload: Mapping[str, object]) -> None:
    split = _require_fields(
        payload["split"],
        {"path", "name", "version", "n_folds", "purpose"},
        surface="The study split reference",
    )
    evaluation = _require_fields(
        payload["evaluation_inventory"],
        {"path", "name", "version", "case_count"},
        surface="The study evaluation_inventory entry",
    )
    if (
        type(split["n_folds"]) is not int
        or split["n_folds"] < 2
        or split["purpose"] != "training_grouped_cv_and_leakage_prevention_only"
    ):
        raise ValueError("The study split reference is invalid.")
    for label, reference in (("split", split), ("evaluation_inventory", evaluation)):
        path = (_REPO_ROOT / str(reference["path"])).resolve()
        if path.suffix != ".json":
            raise ValueError(f"The study {label} reference must name a JSON file.")
    _, record_path = structural_split_paths()
    relative_path = record_path.relative_to(_REPO_ROOT).as_posix()
    if split["path"] != relative_path or evaluation["path"] != relative_path:
        raise ValueError(
            "The study split and evaluation_inventory must refer to the evaluation "
            "split record."
        )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (
        split["name"] != record["diagnostics"]["split_spec_name"]
        or split["version"] != record["version"]
        or split["n_folds"] != record["n_folds"]
        or evaluation["version"] != record["version"]
    ):
        raise ValueError(
            "The study split and evaluation_inventory must match the evaluation "
            "split record."
        )
    expected_name = heldout_set_name(DEFAULT_STRUCTURAL_SPLIT_NAME)
    if evaluation["name"] != expected_name:
        raise ValueError(
            f"Expected evaluation_inventory name {expected_name!r}, "
            f"got {evaluation['name']!r}."
        )
    declared_count = len(record["test_case_ids"])
    if evaluation["case_count"] != declared_count:
        raise ValueError(
            f"The study evaluation_inventory declares {evaluation['case_count']} "
            f"cases, but the evaluation split record lists {declared_count}."
        )


def evaluation_inventory_for_split(
    manifest: LoadedStudyManifest,
    *,
    split_name: str,
    test_case_ids: Sequence[str],
    record_version: int,
) -> dict[str, object]:
    """Return the ``evaluation_inventory`` entry after checking the split record."""
    check_structural_split_name(split_name)
    _, record_path = structural_split_paths(split_name)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (
        list(test_case_ids) != record["test_case_ids"]
        or record_version != record["version"]
    ):
        raise ValueError(
            "The test case IDs and record version must match the split record."
        )
    return dict(manifest.payload["evaluation_inventory"])


def _validate_manifest(payload: dict[str, object]) -> tuple[StudyArm, ...]:
    _require_fields(
        payload,
        {
            "schema_version",
            "manifest_id",
            "protocol",
            "hpo_profiles",
            "split",
            "evaluation_inventory",
            "primary_grids",
            "operator_contracts",
            "arms",
        },
        surface="Study manifest",
    )
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != 4
        or payload["manifest_id"] != "raw_graph_hpo"
    ):
        raise ValueError("Unsupported study manifest schema_version or manifest_id.")
    protocol = _validate_protocol(payload)
    grids = _validate_grids(payload)
    _validate_profiles(payload, grids=grids)
    _validate_operator_contracts(payload)
    _validate_referenced_files(payload)
    arms = _validate_arms(payload, grids=grids)
    profiles = payload["hpo_profiles"]
    assert isinstance(profiles, Mapping)
    enumeration_profile = profiles[str(protocol["grid_search_profile"])]
    assert isinstance(enumeration_profile, Mapping)
    design = enumeration_profile["design"]
    if (
        not isinstance(design, Mapping)
        or design.get("kind") != "exhaustive_cartesian_grid"
    ):
        raise ValueError(
            "The grid_search_profile must enumerate the complete grids, because "
            "hyperparameter setting indices refer to that enumeration."
        )
    return arms


def load_study_manifest(
    path: str | Path = DEFAULT_STUDY_MANIFEST_PATH,
    *,
    hpo_profile: str | None = None,
) -> LoadedStudyManifest:
    """Load and validate the study manifest."""
    manifest_path = Path(path).resolve()
    payload = _decode_json_without_duplicate_keys(
        manifest_path.read_bytes(),
        surface=f"Study manifest at {manifest_path}",
    )
    if not isinstance(payload, dict):
        raise ValueError("Study manifest root must be an object.")
    arms = _validate_manifest(payload)
    protocol = payload["protocol"]
    assert isinstance(protocol, Mapping)
    profile_name = (
        str(protocol["default_hpo_profile"])
        if hpo_profile is None
        else str(hpo_profile).strip().lower()
    )
    if profile_name not in HPO_PROFILE_NAMES:
        raise ValueError(
            f"Unsupported hyperparameter search profile {hpo_profile!r}. "
            f"Expected one of {list(HPO_PROFILE_NAMES)}."
        )
    return LoadedStudyManifest(
        path=manifest_path,
        payload=payload,
        arms=arms,
        hpo_profile_name=profile_name,
    )
