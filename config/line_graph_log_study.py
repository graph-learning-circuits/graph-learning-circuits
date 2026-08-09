"""Loader and derived invariants for the canonical LoG HPO manifest."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from mi.importance.modular_pipeline import ModularPipelineSelection


DEFAULT_LOG_STUDY_MANIFEST_PATH = Path(__file__).with_name(
    "line_graph_log_studies.json"
)
_REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_HPO_PROFILE_NAMES = ("full", "screening")


def stable_json_sha256(value: object) -> str:
    """Return the canonical SHA-256 of one JSON-compatible value."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{surface} must be an object.")
    payload = dict(value)
    if set(payload) != expected:
        raise ValueError(
            f"{surface} has the wrong field set: "
            f"missing={sorted(expected - set(payload))} "
            f"unexpected={sorted(set(payload) - expected)}."
        )
    return payload


def _enumerate_grid(grid: Mapping[str, Sequence[object]]) -> tuple[dict[str, object], ...]:
    keys = tuple(sorted(grid))
    return tuple(
        dict(zip(keys, values, strict=True))
        for values in product(*(tuple(grid[key]) for key in keys))
    )


def _minimum_factor_distance(rows: Sequence[Mapping[str, object]]) -> int:
    """Return the minimum categorical Hamming distance between distinct rows."""
    if len(rows) < 2:
        raise ValueError("A space-filling HPO profile requires at least two rows.")
    keys = tuple(sorted(rows[0]))
    if any(tuple(sorted(row)) != keys for row in rows):
        raise ValueError("HPO profile rows must share one exact factor set.")
    return min(
        sum(left[key] != right[key] for key in keys)
        for index, left in enumerate(rows)
        for right in rows[index + 1 :]
    )


def _expected_fold_memberships(
    case_to_group: Mapping[str, object],
    *,
    n_folds: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Reproduce the maintained deterministic grouped-CV assignment."""
    groups: dict[str, list[str]] = {}
    for case_id, raw_group_id in case_to_group.items():
        group_id = str(raw_group_id)
        groups.setdefault(group_id, []).append(str(case_id))
    for case_ids in groups.values():
        case_ids.sort(key=int)
    ordered_group_ids = sorted(
        groups,
        key=lambda group_id: (-len(groups[group_id]), int(group_id)),
    )
    if n_folds <= 1 or len(ordered_group_ids) < n_folds:
        raise ValueError("LoG grouped-CV profile has an invalid fold count.")
    fold_groups: list[list[str]] = [[] for _ in range(n_folds)]
    fold_case_counts = [0 for _ in range(n_folds)]
    for group_id in ordered_group_ids:
        fold_index = min(
            range(n_folds),
            key=lambda index: (
                len(fold_groups[index]),
                fold_case_counts[index],
                index,
            ),
        )
        fold_groups[fold_index].append(group_id)
        fold_case_counts[fold_index] += len(groups[group_id])
    group_membership = {
        str(index): sorted(group_ids, key=int)
        for index, group_ids in enumerate(fold_groups)
    }
    case_membership = {
        str(index): sorted(
            (
                case_id
                for group_id in group_ids
                for case_id in groups[group_id]
            ),
            key=int,
        )
        for index, group_ids in enumerate(fold_groups)
    }
    return case_membership, group_membership


def _derived_arm_name(
    selection: ModularPipelineSelection,
    *,
    operator: str,
) -> str:
    """Derive the public arm name from its modular selection and operator."""
    if selection.feature_creation != "raw_features":
        raise ValueError("LoG arms must use raw features.")
    suffix_by_connectivity = {
        "observed_connectivity": "",
        "no_edges": "_no_edges",
        "complete_dag": "_complete_dag",
    }
    try:
        suffix = suffix_by_connectivity[selection.graph_connectivity]
    except KeyError as exc:
        raise ValueError("LoG arm connectivity is outside the canonical study.") from exc
    if selection.feature_alignment == "feature_attention":
        topology_by_transformation = {
            "line_digraph": "line",
            "structural_heterograph": "heterograph",
        }
        try:
            topology = topology_by_transformation[selection.graph_transformation]
        except KeyError as exc:
            raise ValueError(
                "Feature-attention LoG arms require line or heterograph topology."
            ) from exc
        if selection.graph_learning not in {"dagformer", "dirgnn"}:
            raise ValueError("Feature-attention LoG arms require DAGformer or DirGNN.")
        if selection.graph_learning == "dirgnn" and suffix == "_complete_dag":
            raise ValueError("Complete-DAG is defined only for LoG DAGformer arms.")
        base_name = (
            f"feature_attention_raw_{topology}_{selection.graph_learning}{suffix}"
        )
        if selection.graph_learning == "dagformer":
            if operator == "dagformer_candidate_a":
                return base_name
            if operator == "quadratic" and suffix != "_complete_dag":
                return f"{base_name}_quadratic"
            raise ValueError("LoG DAGformer arm operator is outside the canonical study.")
        if operator == "dirgnn":
            return base_name
        if operator == "dirgnn_gcn":
            return f"{base_name}_gcn"
        if operator == "dirgnn_sage":
            return f"{base_name}_sage"
        if operator == "dirgnn_gat":
            return f"{base_name}_gat"
        raise ValueError("LoG DirGNN arm operator is outside the canonical study.")
    if (
        selection.feature_alignment == "neuron_features"
        and selection.graph_transformation == "neuron_graph"
        and selection.graph_learning == "dirgnn"
        and suffix != "_complete_dag"
    ):
        if operator != selection.graph_learning:
            raise ValueError(
                "LoG neuron arm operator must match its graph learner."
            )
        return f"{selection.graph_learning}_raw_neuron_graph{suffix}"
    raise ValueError("LoG arm modular selection is outside the canonical study.")


@dataclass(frozen=True)
class LogStudyArm:
    """One independently selected canonical study arm."""

    name: str
    grid: str
    operator: str
    promotion_eligible: bool
    modular_selection: ModularPipelineSelection
    row_sha256: str


@dataclass(frozen=True)
class LoadedLogStudyManifest:
    """Validated declarative LoG study contract."""

    path: Path
    file_sha256: str
    payload: dict[str, object]
    arms: tuple[LogStudyArm, ...]
    hpo_profile_name: str

    @property
    def arm_names(self) -> tuple[str, ...]:
        return tuple(arm.name for arm in self.arms)

    @property
    def promotion_eligible_arms(self) -> tuple[LogStudyArm, ...]:
        """Return the ordered arms selected for HPO and promotion."""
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
    def rows_per_arm(self) -> int:
        return len(self.selected_config_indices("dagformer"))

    @property
    def total_rows(self) -> int:
        return len(self.promotion_eligible_arms) * self.rows_per_arm

    @property
    def grouped_fold_indices(self) -> tuple[int, ...]:
        return tuple(range(self.fold_count))

    @property
    def fold_count(self) -> int:
        return int(self.hpo_profile_payload["fold_count"])

    @property
    def hpo_seeds(self) -> tuple[int, ...]:
        return tuple(dict(self.payload["protocol"])["hpo_seeds"])

    @property
    def post_hpo_seeds(self) -> tuple[int, ...]:
        return tuple(dict(self.payload["protocol"])["post_hpo_seeds"])

    @property
    def total_fold_executions(self) -> int:
        return self.total_rows * self.fold_count

    def arm(self, name: str) -> LogStudyArm:
        for arm in self.arms:
            if arm.name == name:
                return arm
        raise ValueError(f"Unknown canonical LoG arm {name!r}.")

    def arm_for_selection(self, selection: ModularPipelineSelection) -> LogStudyArm:
        matches = [arm for arm in self.arms if arm.modular_selection == selection]
        if len(matches) != 1:
            raise ValueError(
                "A canonical LoG modular selection must identify exactly one arm."
            )
        return matches[0]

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

    def selected_configs(self, backend: str) -> tuple[dict[str, object], ...]:
        rows = self.primary_configs(backend)
        return tuple(dict(rows[index]) for index in self.selected_config_indices(backend))

    def operator_contract(self, arm: LogStudyArm | str) -> dict[str, object]:
        resolved = self.arm(arm) if isinstance(arm, str) else arm
        raw = dict(self.payload["operator_contracts"])[resolved.operator]
        assert isinstance(raw, Mapping)
        return dict(raw)

    def hpo_config(self, arm: LogStudyArm | str) -> dict[str, object]:
        contract = self.operator_contract(arm)
        raw = contract.get("hpo_config", {})
        if not isinstance(raw, Mapping):
            raise ValueError("LoG operator hpo_config must be an object.")
        return dict(raw)

    def binding(self) -> dict[str, object]:
        return {
            "manifest_id": self.payload["manifest_id"],
            "schema_version": self.payload["schema_version"],
            "path": self.path.relative_to(_REPO_ROOT).as_posix(),
            "manifest_sha256": self.file_sha256,
            "hpo_profile": self.profile_binding(),
        }

    def arm_binding(self, arm: LogStudyArm | str) -> dict[str, object]:
        resolved = self.arm(arm) if isinstance(arm, str) else arm
        return {
            **self.binding(),
            "arm_name": resolved.name,
            "arm_sha256": resolved.row_sha256,
            "operator_contract_sha256": stable_json_sha256(
                self.operator_contract(resolved)
            ),
        }

    def _validated_freeze(self) -> tuple[dict[str, object], Path]:
        """Validate and return the generated multi-profile freeze carrier."""
        raw_contract = self.payload["freeze"]
        if not isinstance(raw_contract, Mapping):
            raise ValueError("LoG freeze contract reference must be an object.")
        contract = dict(raw_contract)
        path = (_REPO_ROOT / str(contract["path"])).resolve()
        try:
            payload = _decode_json_without_duplicate_keys(
                path.read_bytes(), surface="LoG freeze carrier"
            )
        except OSError as exc:
            raise ValueError(f"Invalid LoG freeze carrier at {path}.") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("LoG freeze carrier must be an object.")
        expected_fields = {
            "schema_version",
            "description",
            "log_study_manifest_sha256",
            "hpo_seeds",
            "post_hpo_seeds",
            "selection_scope",
            "winner_count",
            "selected_step_field",
            "split",
            "evaluation_inventory",
            "projection_manifest_binding",
            "resolved_cv_base",
            "resolved_cv_profiles",
            "runtime_data",
            "hpo_profiles",
            "submodule_pin_map",
        }
        candidate_contract = self.operator_contract(self.arms[0])
        candidate_hpo = dict(candidate_contract["hpo_config"])
        candidate_semantic = dict(candidate_contract["semantic_contract"])
        candidate_projection = dict(candidate_contract["projection_manifest"])
        resolved_cv_base = payload.get("resolved_cv_base")
        resolved_cv_profiles = payload.get("resolved_cv_profiles")
        runtime_data = payload.get("runtime_data")
        frozen_profiles = payload.get("hpo_profiles")
        if (
            not isinstance(resolved_cv_base, Mapping)
            or not isinstance(resolved_cv_profiles, Mapping)
            or not isinstance(runtime_data, Mapping)
            or not isinstance(frozen_profiles, Mapping)
        ):
            raise ValueError("LoG freeze lacks resolved CV or runtime-data identity.")
        trainval_case_ids = resolved_cv_base.get("trainval_case_ids")
        case_to_group = resolved_cv_base.get("case_to_leakage_group")
        if (
            set(resolved_cv_base)
            != {
                "version",
                "benchmark",
                "trainval_case_ids",
                "test_case_ids",
                "held_out_skeleton_ids",
                "case_to_leakage_group",
            }
            or type(resolved_cv_base.get("version")) is not int
            or resolved_cv_base.get("version") != 1
            or resolved_cv_base.get("benchmark") != "interpbench"
            or not isinstance(trainval_case_ids, list)
            or len(trainval_case_ids) != 50
            or len(trainval_case_ids) != len(set(trainval_case_ids))
            or not all(isinstance(case_id, str) for case_id in trainval_case_ids)
            or not isinstance(case_to_group, Mapping)
            or set(case_to_group) != set(trainval_case_ids)
            or len(set(case_to_group.values())) != 31
        ):
            raise ValueError("LoG resolved CV base identity is malformed.")
        data_unsigned = {
            key: value for key, value in runtime_data.items()
            if key != "identity_sha256"
        }
        if (
            set(runtime_data) != {
                "identity_schema_version", "benchmark", "feature_source",
                "case_ids", "case_content_hashes_sha256",
                "case_file_hashes_sha256", "runtime_pool_sizes",
                "runtime_support_contract", "identity_sha256",
            }
            or type(runtime_data.get("identity_schema_version")) is not int
            or runtime_data.get("identity_schema_version") != 2
            or runtime_data.get("benchmark") != "interpbench"
            or runtime_data.get("feature_source") != "runtime_interpbench"
            or runtime_data.get("case_ids") != trainval_case_ids
            or not all(
                isinstance(runtime_data.get(key), str)
                and re.fullmatch(r"[0-9a-f]{64}", runtime_data[key]) is not None
                for key in ("case_content_hashes_sha256", "case_file_hashes_sha256")
            )
            or runtime_data.get("runtime_pool_sizes")
            != {"train_query_size": 1, "train_support_size": 4}
            or runtime_data.get("runtime_support_contract")
            != {
                "clean_sample_seed": 42,
                "corrupt_sample_seed": 43,
                "train_support_scope": "support_example_limit",
                "validation_example_count": 100,
                "validation_sampling": "interpbench_get_clean_data_max_samples",
                "validation_support_scope": "sampled_eval",
            }
            or runtime_data.get("identity_sha256")
            != stable_json_sha256(data_unsigned)
        ):
            raise ValueError("LoG runtime-data identity is malformed.")
        derived = self.derive_freeze_fields(
            resolved_cv_base=resolved_cv_base,
            case_to_group=case_to_group,
        )
        expected_projection = derived["projection_manifest_binding"]
        expected_cv_profiles = derived["resolved_cv_profiles"]
        expected_frozen_profiles = derived["hpo_profiles"]
        # Each field is checked separately so the failure can name what drifted.
        # This error surfaces at import time, far from the edit that caused it,
        # so an opaque "does not match" leaves the reader with no way back to
        # the cause or the remedy; both are named in the message below.
        mismatched_fields = [
            name
            for name, drifted in (
                ("field set", set(payload) != expected_fields),
                (
                    "schema_version",
                    payload.get("schema_version") != contract["schema_version"],
                ),
                (
                    "log_study_manifest_sha256",
                    payload.get("log_study_manifest_sha256") != self.file_sha256,
                ),
                ("hpo_seeds", payload.get("hpo_seeds") != list(self.hpo_seeds)),
                (
                    "post_hpo_seeds",
                    payload.get("post_hpo_seeds") != list(self.post_hpo_seeds)
                    or any(
                        type(seed) is not int
                        for seed in payload.get("post_hpo_seeds", ())
                    ),
                ),
                ("selection_scope", payload.get("selection_scope") != "per_arm"),
                (
                    "winner_count",
                    payload.get("winner_count")
                    != len(self.promotion_eligible_arms),
                ),
                (
                    "selected_step_field",
                    payload.get("selected_step_field") != "selected_common_step",
                ),
                ("split", payload.get("split") != self.payload["split"]),
                (
                    "evaluation_inventory",
                    payload.get("evaluation_inventory")
                    != self.payload["evaluation_inventory"],
                ),
                (
                    "projection_manifest_binding",
                    payload.get("projection_manifest_binding")
                    != expected_projection,
                ),
                (
                    "resolved_cv_profiles",
                    dict(resolved_cv_profiles) != expected_cv_profiles,
                ),
                (
                    "hpo_profiles",
                    dict(frozen_profiles) != expected_frozen_profiles,
                ),
                (
                    "submodule_pin_map",
                    not isinstance(payload.get("submodule_pin_map"), list),
                ),
            )
            if drifted
        ]
        if mismatched_fields:
            raise ValueError(
                "LoG freeze carrier does not match the canonical manifest; "
                f"drifted: {mismatched_fields}. The carrier at {path} is "
                "generated from the manifest, so an edit to the manifest (or "
                "anything feeding its digest) leaves it stale. Regenerate with "
                "'python -m scripts.line_graph.generate_log_freeze_contract "
                "--write' and commit the result; verify with the same command "
                "and '--check'."
            )
        return dict(payload), path

    def derive_freeze_fields(
        self,
        *,
        resolved_cv_base: Mapping[str, object],
        case_to_group: Mapping[str, object],
    ) -> dict[str, object]:
        """Return the freeze fields this manifest determines.

        This is the single derivation of the manifest-determined half of the
        freeze carrier. :meth:`_validated_freeze` compares the on-disk contract
        against it, and the contract generator writes it, so a regenerated
        contract and the check that guards it cannot drift apart.

        The remaining carrier fields are NOT derivable from the manifest:
        ``resolved_cv_base`` and ``runtime_data`` come from the staged case
        bank, ``submodule_pin_map`` from the live gitlinks, and ``description``
        is prose. A generator must carry those forward rather than synthesize
        them.
        """
        candidate_contract = self.operator_contract(self.arms[0])
        candidate_hpo = dict(candidate_contract["hpo_config"])
        candidate_semantic = dict(candidate_contract["semantic_contract"])
        candidate_projection = dict(candidate_contract["projection_manifest"])
        expected_projection = {
            "status": "runtime_verified_before_output",
            "required_per_factorized_row": True,
            "provider": candidate_projection["provider"],
            "upstream_commit": candidate_semantic["upstream_commit"],
            "random_feature_rank": candidate_hpo["dagformer_random_feature_rank"],
            "projection_base_seed": candidate_hpo["dagformer_projection_seed"],
            "layer_seed_policy": candidate_projection["projection_seed_policy"],
            "launch_registry_location": (
                "freeze.factorized_projection_manifests_by_architecture"
            ),
            "missing_or_mismatch_action": "hard_stop",
        }
        expected_frozen_profiles: dict[str, object] = {}
        expected_cv_profiles: dict[str, object] = {}
        for profile_name in LOG_HPO_PROFILE_NAMES:
            profile_manifest = LoadedLogStudyManifest(
                path=self.path,
                file_sha256=self.file_sha256,
                payload=self.payload,
                arms=self.arms,
                hpo_profile_name=profile_name,
            )
            fold_membership, fold_group_membership = _expected_fold_memberships(
                case_to_group,
                n_folds=profile_manifest.fold_count,
            )
            cv_unsigned = {
                **dict(resolved_cv_base),
                "n_folds": profile_manifest.fold_count,
                "fold_membership": fold_membership,
                "fold_group_membership": fold_group_membership,
            }
            expected_cv_profiles[profile_name] = {
                "n_folds": profile_manifest.fold_count,
                "fold_membership": fold_membership,
                "fold_group_membership": fold_group_membership,
                "identity_sha256": stable_json_sha256(cv_unsigned),
            }
            row_indices = {
                backend: list(profile_manifest.selected_config_indices(backend))
                for backend in ("dagformer", "dirgnn")
            }
            row_tables = {
                backend: [
                    {"config_idx": index, "config": config}
                    for index, config in zip(
                        profile_manifest.selected_config_indices(backend),
                        profile_manifest.selected_configs(backend),
                        strict=True,
                    )
                ]
                for backend in ("dagformer", "dirgnn")
            }
            row_indices_sha256 = stable_json_sha256(row_indices)
            row_table_sha256 = stable_json_sha256(row_tables)
            fold_membership_sha256 = stable_json_sha256(
                {
                    "fold_membership": fold_membership,
                    "fold_group_membership": fold_group_membership,
                }
            )
            profile_identity = {
                "name": profile_name,
                "rows_per_arm": profile_manifest.rows_per_arm,
                "fold_count": profile_manifest.fold_count,
                "row_indices_sha256": row_indices_sha256,
                "row_table_sha256": row_table_sha256,
                "fold_membership_sha256": fold_membership_sha256,
            }
            expected_arms = [
                {
                    "name": arm.name,
                    "arm_sha256": arm.row_sha256,
                    "operator_contract_sha256": stable_json_sha256(
                        profile_manifest.operator_contract(arm)
                    ),
                    "grid": arm.grid,
                    "primary_row_count": profile_manifest.rows_per_arm,
                    "fold_execution_count": (
                        profile_manifest.rows_per_arm * profile_manifest.fold_count
                    ),
                    "hpo_seed": profile_manifest.hpo_seeds[0],
                    "promotion_eligible": arm.promotion_eligible,
                }
                for arm in profile_manifest.arms
            ]
            expected_frozen_profiles[profile_name] = {
                **profile_identity,
                "profile_sha256": stable_json_sha256(profile_identity),
                "total_primary_rows": profile_manifest.total_rows,
                "total_fold_executions": profile_manifest.total_fold_executions,
                "arms": expected_arms,
            }
        return {
            "projection_manifest_binding": expected_projection,
            "resolved_cv_profiles": expected_cv_profiles,
            "hpo_profiles": expected_frozen_profiles,
        }

    def profile_binding(self) -> dict[str, object]:
        """Return the authenticated selected HPO profile identity."""
        payload, _ = self._validated_freeze()
        profiles = payload["hpo_profiles"]
        assert isinstance(profiles, Mapping)
        profile = profiles[self.hpo_profile_name]
        assert isinstance(profile, Mapping)
        fields = (
            "rows_per_arm",
            "fold_count",
            "row_indices_sha256",
            "row_table_sha256",
            "fold_membership_sha256",
            "profile_sha256",
        )
        return {
            "name": self.hpo_profile_name,
            **{field: profile[field] for field in fields},
        }

    def freeze_binding(self) -> dict[str, object]:
        """Validate and bind the generated freeze carrier for this manifest."""
        _, path = self._validated_freeze()
        contract = self.payload["freeze"]
        assert isinstance(contract, Mapping)
        return {
            "path": path.relative_to(_REPO_ROOT).as_posix(),
            "schema_version": contract["schema_version"],
            "sha256": _file_sha256(path),
        }

    def resolved_data_contract(self) -> dict[str, object]:
        """Return the validated path-independent CV and staged-data identity."""
        payload, _ = self._validated_freeze()
        cv_base = payload["resolved_cv_base"]
        cv_profiles = payload["resolved_cv_profiles"]
        assert isinstance(cv_base, Mapping)
        assert isinstance(cv_profiles, Mapping)
        selected = cv_profiles[self.hpo_profile_name]
        assert isinstance(selected, Mapping)
        return {
            "resolved_cv": {
                **dict(cv_base),
                "n_folds": selected["n_folds"],
                "fold_membership": selected["fold_membership"],
                "fold_group_membership": selected["fold_group_membership"],
                "identity_sha256": selected["identity_sha256"],
            },
            "runtime_data": dict(payload["runtime_data"]),
        }

    def validate_cv_manifest(
        self,
        value: object,
        *,
        protocol: Mapping[str, object],
        split_payload: Mapping[str, object],
    ) -> str:
        """Validate one runtime CV manifest against the selected frozen folds."""
        if not isinstance(value, Mapping):
            raise ValueError("LoG CV manifest must be an object.")
        cv_manifest = dict(value)
        folds = cv_manifest.get("folds")
        trainval_case_ids = cv_manifest.get("trainval_case_ids")
        case_to_group = cv_manifest.get("case_to_leakage_group")
        protocol_counts = split_payload.get("protocol_counts")
        if not isinstance(protocol_counts, Mapping):
            raise ValueError("LoG split protocol counts must be an object.")
        test_case_ids = protocol_counts.get("selector_expanded_held_out_case_ids")
        if (
            cv_manifest.get("n_folds") != self.fold_count
            or not isinstance(folds, list)
            or len(folds) != self.fold_count
            or not isinstance(trainval_case_ids, list)
            or len(trainval_case_ids) != len(set(trainval_case_ids))
            or trainval_case_ids != protocol.get("case_ids")
            or not isinstance(test_case_ids, list)
            or cv_manifest.get("test_case_ids") != test_case_ids
            or protocol.get("test_case_ids") != test_case_ids
            or cv_manifest.get("held_out_skeleton_ids")
            != protocol.get("held_out_skeleton_ids")
            or not isinstance(case_to_group, Mapping)
            or not set(trainval_case_ids).issubset(case_to_group)
        ):
            raise ValueError("LoG CV manifest geometry or inventory is invalid.")
        trainval = set(trainval_case_ids)
        validation_occurrences: list[str] = []
        fold_membership: dict[str, object] = {}
        fold_group_membership: dict[str, object] = {}
        for expected_index, raw_fold in enumerate(folds):
            if not isinstance(raw_fold, Mapping):
                raise ValueError("LoG CV fold must be an object.")
            fold = dict(raw_fold)
            train_ids = fold.get("train_case_ids")
            val_ids = fold.get("val_case_ids")
            train_groups = fold.get("train_group_ids")
            val_groups = fold.get("val_group_ids")
            if (
                fold.get("fold_index") != expected_index
                or not isinstance(train_ids, list)
                or not isinstance(val_ids, list)
                or set(train_ids).intersection(val_ids)
                or set(train_ids).union(val_ids) != trainval
                or not isinstance(train_groups, list)
                or not isinstance(val_groups, list)
                or set(train_groups).intersection(val_groups)
                or set(train_groups)
                != {str(case_to_group[case_id]) for case_id in train_ids}
                or set(val_groups)
                != {str(case_to_group[case_id]) for case_id in val_ids}
            ):
                raise ValueError("LoG CV fold partition is invalid.")
            validation_occurrences.extend(str(case_id) for case_id in val_ids)
            fold_membership[str(expected_index)] = val_ids
            fold_group_membership[str(expected_index)] = val_groups
        if sorted(validation_occurrences) != sorted(trainval_case_ids):
            raise ValueError("LoG grouped folds must validate every case exactly once.")
        projected = {
            "version": cv_manifest.get("version"),
            "benchmark": cv_manifest.get("benchmark"),
            "n_folds": cv_manifest.get("n_folds"),
            "trainval_case_ids": trainval_case_ids,
            "test_case_ids": cv_manifest.get("test_case_ids"),
            "held_out_skeleton_ids": cv_manifest.get("held_out_skeleton_ids"),
            "case_to_leakage_group": {
                case_id: case_to_group[case_id] for case_id in trainval_case_ids
            },
            "fold_membership": fold_membership,
            "fold_group_membership": fold_group_membership,
        }
        projected["identity_sha256"] = stable_json_sha256(projected)
        if projected != self.resolved_data_contract()["resolved_cv"]:
            raise ValueError(
                "LoG CV manifest differs from the selected frozen grouped folds."
            )
        return stable_json_sha256(cv_manifest)

    def validate_runtime_data_identity(self, value: object) -> None:
        """Validate runtime feature-bank content against the frozen identity."""
        if not isinstance(value, Mapping):
            raise ValueError("LoG runtime-data identity must be an object.")
        required = {
            "identity_schema_version",
            "benchmark",
            "feature_source",
            "case_ids",
            "case_content_hashes",
            "case_file_hashes",
            "runtime_pool_sizes",
            "runtime_support_contract",
        }
        if not required.issubset(value):
            raise ValueError("LoG runtime-data identity is incomplete.")
        projected: dict[str, object] = {
            "identity_schema_version": value["identity_schema_version"],
            "benchmark": value["benchmark"],
            "feature_source": value["feature_source"],
            "case_ids": value["case_ids"],
            "case_content_hashes_sha256": stable_json_sha256(
                value["case_content_hashes"]
            ),
            "case_file_hashes_sha256": stable_json_sha256(
                value["case_file_hashes"]
            ),
            "runtime_pool_sizes": value["runtime_pool_sizes"],
            "runtime_support_contract": value["runtime_support_contract"],
        }
        projected["identity_sha256"] = stable_json_sha256(projected)
        if projected != self.resolved_data_contract()["runtime_data"]:
            raise ValueError(
                "LoG runtime staging differs from the frozen content identity."
            )


def _validate_source_binding(payload: Mapping[str, object], *, label: str) -> None:
    path_value = payload.get("path")
    digest = payload.get("sha256")
    if not isinstance(path_value, str) or not isinstance(digest, str):
        raise ValueError(f"LoG {label} source binding is malformed.")
    path = (_REPO_ROOT / path_value).resolve()
    if not path.is_file() or _file_sha256(path) != digest:
        raise ValueError(f"LoG {label} source bytes do not match the manifest.")


def _validate_manifest(payload: dict[str, object]) -> tuple[LogStudyArm, ...]:
    _require_fields(
        payload,
        {
            "schema_version",
            "manifest_id",
            "protocol",
            "hpo_profiles",
            "split",
            "evaluation_inventory",
            "freeze",
            "primary_grids",
            "operator_contracts",
            "arms",
        },
        surface="LoG study manifest",
    )
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != 2
        or payload["manifest_id"] != "log_raw_graph_hpo"
    ):
        raise ValueError("Unsupported LoG study manifest identity.")
    protocol = _require_fields(
        payload["protocol"],
        {
            "grid_search_profile",
            "default_hpo_profile",
            "hpo_seeds",
            "post_hpo_seeds",
            "arm_count",
            "selection_scope",
            "winner_count",
            "promotion_eligibility",
            "selection_metric",
            "selected_step_field",
            "tie_break_rule",
        },
        surface="LoG protocol",
    )
    if (
        protocol["grid_search_profile"] != "full"
        or protocol["default_hpo_profile"] != "full"
        or protocol["hpo_seeds"] != [0]
        or any(type(seed) is not int for seed in protocol["hpo_seeds"])
        or protocol["post_hpo_seeds"] != list(range(5))
        or any(type(seed) is not int for seed in protocol["post_hpo_seeds"])
        or type(protocol["arm_count"]) is not int
        or type(protocol["winner_count"]) is not int
        or protocol["selection_scope"] != "per_arm"
        or protocol["promotion_eligibility"] != "per_arm"
        or protocol["selected_step_field"] != "selected_common_step"
    ):
        raise ValueError("LoG seed, fold, selection, or promotion identity has drifted.")
    if protocol["selection_metric"] != {"name": "auroc", "direction": "max"}:
        raise ValueError("LoG selection metric has drifted.")
    if protocol["tie_break_rule"] != {
        "primary": "selection_metric",
        "primary_direction": "max",
        "secondary": "config_idx",
        "secondary_order": "ascending",
        "tertiary": "canonical_config_content_sha256",
        "tertiary_order": "ascending",
    }:
        raise ValueError("LoG per-arm tie-break identity has drifted.")
    grids_raw = _require_fields(
        payload["primary_grids"],
        {"dagformer", "dirgnn"},
        surface="LoG primary grids",
    )
    grids: dict[str, dict[str, tuple[object, ...]]] = {}
    for backend, raw_grid in grids_raw.items():
        if not isinstance(raw_grid, Mapping):
            raise ValueError(f"LoG {backend} grid must be an object.")
        grid = {str(key): tuple(value) for key, value in raw_grid.items()}
        if any(not values or len(values) != len(set(values)) for values in grid.values()):
            raise ValueError(f"LoG {backend} grid axes must be non-empty and unique.")
        grids[backend] = grid
    expected_grids = {
        "dagformer": {
            "learning_rate": (0.0001, 0.0003, 0.001),
            "weight_decay": (0.0, 0.0001),
            "hidden_dim": (64, 128),
            "num_layers": (2, 3),
            "num_heads": (4, 8),
            "dropout": (0.0, 0.1),
        },
        "dirgnn": {
            "learning_rate": (0.0001, 0.0003, 0.001),
            "weight_decay": (0.0, 0.0001),
            "hidden_dim": (64, 128),
            "num_layers": (2, 3, 4, 6),
            "dropout": (0.0, 0.1),
        },
    }
    if grids != expected_grids:
        raise ValueError("LoG architecture grid axes or values have drifted.")
    if any(math.prod(len(axis) for axis in grid.values()) != 96 for grid in grids.values()):
        raise ValueError("Every LoG architecture grid must contain exactly 96 rows.")
    if grids["dagformer"]["dropout"] != grids["dirgnn"]["dropout"]:
        raise ValueError("LoG topology siblings must share the dropout grid.")
    profiles = _require_fields(
        payload["hpo_profiles"],
        set(LOG_HPO_PROFILE_NAMES),
        surface="LoG HPO profiles",
    )
    expected_profile_geometry = {"full": (10, 96), "screening": (5, 18)}
    for profile_name, (expected_fold_count, expected_row_count) in (
        expected_profile_geometry.items()
    ):
        profile = _require_fields(
            profiles[profile_name],
            {"fold_count", "row_indices_by_backend", "design"},
            surface=f"LoG {profile_name} HPO profile",
        )
        row_indices = _require_fields(
            profile["row_indices_by_backend"],
            {"dagformer", "dirgnn"},
            surface=f"LoG {profile_name} row indices",
        )
        if (
            type(profile["fold_count"]) is not int
            or profile["fold_count"] != expected_fold_count
        ):
            raise ValueError(f"LoG {profile_name} fold count has drifted.")
        for backend in ("dagformer", "dirgnn"):
            indices = row_indices[backend]
            if (
                not isinstance(indices, list)
                or len(indices) != expected_row_count
                or any(type(index) is not int for index in indices)
                or indices != sorted(indices)
                or len(indices) != len(set(indices))
                or any(index < 0 or index >= 96 for index in indices)
            ):
                raise ValueError(
                    f"LoG {profile_name} {backend} row selection is malformed."
                )
        design = profile["design"]
        if not isinstance(design, Mapping):
            raise ValueError(f"LoG {profile_name} design must be an object.")
        if profile_name == "full":
            if (
                row_indices
                != {
                    backend: list(range(96))
                    for backend in ("dagformer", "dirgnn")
                }
                or dict(design)
                != {
                    "kind": "exhaustive_cartesian_grid",
                    "shared_across_sibling_arms": True,
                }
            ):
                raise ValueError("LoG full profile must enumerate all complete grids.")
            continue
        screening_design = _require_fields(
            design,
            {
                "kind",
                "shared_across_sibling_arms",
                "minimum_pairwise_factor_distance",
                "marginal_level_counts",
            },
            surface="LoG screening design",
        )
        if (
            screening_design["kind"]
            != "predeclared_balanced_maximin_categorical"
            or screening_design["shared_across_sibling_arms"] is not True
            or screening_design["minimum_pairwise_factor_distance"] != 2
        ):
            raise ValueError("LoG screening design identity has drifted.")
        marginal_counts = _require_fields(
            screening_design["marginal_level_counts"],
            {"dagformer", "dirgnn"},
            surface="LoG screening marginal counts",
        )
        for backend in ("dagformer", "dirgnn"):
            selected_rows = [
                _enumerate_grid(grids[backend])[index]
                for index in row_indices[backend]
            ]
            observed_counts = {
                factor: [
                    sum(row[factor] == level for row in selected_rows)
                    for level in grids[backend][factor]
                ]
                for factor in grids[backend]
            }
            # Radius-one Hamming balls would be disjoint at minimum distance
            # three, so their exceeding the 96-row grid proves two is maximin.
            if (
                marginal_counts[backend] != observed_counts
                or _minimum_factor_distance(selected_rows) != 2
                or expected_row_count
                * (1 + sum(len(levels) - 1 for levels in grids[backend].values()))
                <= math.prod(len(levels) for levels in grids[backend].values())
                or 95 not in row_indices[backend]
            ):
                raise ValueError(
                    f"LoG screening {backend} balance or maximin identity drifted."
                )
    raw_arms = payload["arms"]
    if not isinstance(raw_arms, list) or len(raw_arms) != 26:
        raise ValueError("LoG manifest must declare exactly twenty-six arms.")
    arms: list[LogStudyArm] = []
    names: set[str] = set()
    arm_identities: set[tuple[ModularPipelineSelection, str]] = set()
    for raw_arm in raw_arms:
        arm = _require_fields(
            raw_arm,
            {"name", "grid", "operator", "promotion_eligible", "modular_selection"},
            surface="LoG arm",
        )
        selection_payload = _require_fields(
            arm["modular_selection"],
            {
                "feature_creation", "feature_alignment",
                "graph_transformation", "graph_learning", "graph_connectivity",
            },
            surface="LoG modular selection",
        )
        selection = ModularPipelineSelection(**selection_payload)
        # Neuron-graph arms derive valid names and carry a component grid and
        # operator, so without this they would be caught only downstream, by
        # whichever sibling count their presence happened to unbalance.
        if (
            selection.feature_alignment == "neuron_features"
            or selection.graph_transformation == "neuron_graph"
        ):
            raise ValueError(
                "LoG manifest must not declare neuron-graph arms: the released "
                "study is the component arms only."
            )
        name = str(arm["name"])
        grid = str(arm["grid"])
        operator = str(arm["operator"])
        promotion_eligible = arm["promotion_eligible"]
        arm_identity = (selection, operator)
        expected_operator = {
            "dagformer": {"dagformer_candidate_a", "quadratic"},
            "dirgnn": {"dirgnn", "dirgnn_gcn", "dirgnn_sage", "dirgnn_gat"},
        }.get(grid, set())
        if (
            not name
            or name in names
            or arm_identity in arm_identities
            or name != _derived_arm_name(selection, operator=operator)
            or type(promotion_eligible) is not bool
            or grid != selection.graph_learning
            or operator not in expected_operator
        ):
            raise ValueError("LoG arm name, selection, grid, or operator has drifted.")
        names.add(name)
        arm_identities.add(arm_identity)
        arms.append(
            LogStudyArm(
                name,
                grid,
                operator,
                promotion_eligible,
                selection,
                stable_json_sha256(arm),
            )
        )
    if sum(arm.grid == "dagformer" for arm in arms) != 10:
        raise ValueError("LoG manifest requires exactly ten DAGformer arms.")
    if sum(arm.grid == "dirgnn" for arm in arms) != 16:
        raise ValueError("LoG manifest requires exactly sixteen DirGNN arms.")
    expected_promotion_eligible_indices = tuple(range(18))
    expected_promotion_eligible_operators = (
        *(("dagformer_candidate_a",) * 6),
        *(("dirgnn",) * 4),
        *(("quadratic",) * 4),
        *(("dirgnn_gcn",) * 4),
    )
    observed_promotion_eligible_indices = tuple(
        index for index, arm in enumerate(arms) if arm.promotion_eligible
    )
    if (
        observed_promotion_eligible_indices
        != expected_promotion_eligible_indices
        or tuple(
            arms[index].operator
            for index in expected_promotion_eligible_indices
        )
        != expected_promotion_eligible_operators
    ):
        raise ValueError(
            "LoG promotion eligibility must remain exactly arms 0-9, 12-19, "
            "and 28-29."
        )
    factorized_arms = tuple(
        arm for arm in arms if arm.operator == "dagformer_candidate_a"
    )
    quadratic_arms = tuple(arm for arm in arms if arm.operator == "quadratic")
    if len(factorized_arms) != 6 or len(quadratic_arms) != 4:
        raise ValueError(
            "LoG manifest requires six factorized and four quadratic DAGformer arms."
        )
    factorized_selections = {
        arm.modular_selection for arm in factorized_arms
    }
    if any(
        arm.modular_selection.graph_connectivity == "complete_dag"
        or arm.modular_selection not in factorized_selections
        for arm in quadratic_arms
    ):
        raise ValueError(
            "Quadratic LoG arms must match observed or no-edge factorized siblings."
        )
    graphconv_component_arms = tuple(
        arm
        for arm in arms
        if arm.operator == "dirgnn"
        and arm.modular_selection.feature_alignment == "feature_attention"
    )
    gcn_arms = tuple(arm for arm in arms if arm.operator == "dirgnn_gcn")
    sage_arms = tuple(arm for arm in arms if arm.operator == "dirgnn_sage")
    gat_arms = tuple(arm for arm in arms if arm.operator == "dirgnn_gat")
    graphconv_component_selections = {
        arm.modular_selection for arm in graphconv_component_arms
    }
    if len(graphconv_component_arms) != 4 or any(
        len(sibling_arms) != 4
        or any(
            arm.modular_selection not in graphconv_component_selections
            for arm in sibling_arms
        )
        for sibling_arms in (gcn_arms, sage_arms, gat_arms)
    ):
        raise ValueError(
            "GCN, GraphSAGE, and GAT LoG arms must each match the four "
            "component GraphConv selections."
        )
    promotion_eligible_arms = tuple(arm for arm in arms if arm.promotion_eligible)
    if (
        protocol["arm_count"] != len(arms)
        or protocol["winner_count"] != len(promotion_eligible_arms)
    ):
        raise ValueError("LoG arm or winner counts have drifted.")
    operators = _require_fields(
        payload["operator_contracts"],
        {
            "dagformer_candidate_a",
            "quadratic",
            "dirgnn",
            "dirgnn_gcn",
            "dirgnn_sage",
            "dirgnn_gat",
        },
        surface="LoG operator contracts",
    )
    candidate = _require_fields(
        operators["dagformer_candidate_a"],
        {
            "candidate", "hpo_config", "fixed_runtime_config", "semantic_contract",
            "projection_manifest", "accumulation_dtype", "rank_policy",
        },
        surface="LoG Candidate A contract",
    )
    if candidate["candidate"] != "A":
        raise ValueError("LoG DAGformer must use Candidate A.")
    hpo = _require_fields(
        candidate["hpo_config"],
        {
            "dagformer_attention_backend",
            "dagformer_random_feature_rank",
            "dagformer_projection_seed",
            "dagformer_numerical_stabilizer",
            "dagformer_tau",
        },
        surface="LoG Candidate A HPO identity",
    )
    runtime = _require_fields(
        candidate["fixed_runtime_config"],
        {"use_bn", "use_gumbel", "rb_order", "sat", "use_edge_loss"},
        surface="LoG Candidate A fixed runtime identity",
    )
    semantic_payload = _require_fields(
        candidate["semantic_contract"],
        {
            "version",
            "upstream_commit",
            "mask_plan_version",
            "feature_map",
            "query_additive_stabilizer",
            "key_additive_stabilizer",
            "query_stabilization_policy",
            "key_stabilization_policy",
            "key_stabilization_gradient_policy",
            "complete_dag_prefix_policy",
            "tie_selection",
            "complete_dag_singleton",
            "epsilon_policy",
        },
        surface="LoG Candidate A semantic contract",
    )
    projection = _require_fields(
        candidate["projection_manifest"],
        {
            "schema_version",
            "provider",
            "binding_scope",
            "projection_seed_policy",
            "required_key_fields",
            "required_buffer_fields",
        },
        surface="LoG Candidate A projection contract",
    )
    if (
        hpo["dagformer_attention_backend"] != "factorized"
        or type(hpo["dagformer_random_feature_rank"]) is not int
        or hpo["dagformer_random_feature_rank"] != 30
        or type(hpo["dagformer_projection_seed"]) is not int
        or hpo["dagformer_projection_seed"] != 0
        or isinstance(hpo["dagformer_numerical_stabilizer"], bool)
        or not isinstance(hpo["dagformer_numerical_stabilizer"], (int, float))
        or float(hpo["dagformer_numerical_stabilizer"]) != 1e-6
        or isinstance(hpo["dagformer_tau"], bool)
        or not isinstance(hpo["dagformer_tau"], (int, float))
        or float(hpo["dagformer_tau"]) != 1.0
    ):
        raise ValueError("LoG Candidate A HPO identity has drifted.")
    if (
        runtime["use_bn"] is not True
        or runtime["use_gumbel"] is not False
        or runtime["use_edge_loss"] is not False
        or type(runtime["rb_order"]) is not int
        or runtime["rb_order"] != 0
        or type(runtime["sat"]) is not int
        or runtime["sat"] != 0
    ):
        raise ValueError("LoG Candidate A fixed runtime identity has drifted.")
    quadratic = _require_fields(
        operators["quadratic"],
        {"hpo_config", "fixed_runtime_config", "semantic_contract"},
        surface="LoG quadratic DAGformer contract",
    )
    quadratic_hpo = _require_fields(
        quadratic["hpo_config"],
        {"dagformer_attention_backend"},
        surface="LoG quadratic DAGformer HPO identity",
    )
    quadratic_runtime = _require_fields(
        quadratic["fixed_runtime_config"],
        {"use_bn", "use_gumbel", "rb_order", "sat", "use_edge_loss"},
        surface="LoG quadratic DAGformer fixed runtime identity",
    )
    quadratic_semantic = _require_fields(
        quadratic["semantic_contract"],
        {
            "version",
            "upstream_commit",
            "mask_plan_version",
            "feature_map",
            "quadratic_temperature_policy",
        },
        surface="LoG quadratic DAGformer semantic contract",
    )
    if (
        quadratic_hpo != {"dagformer_attention_backend": "quadratic"}
        or quadratic_runtime
        != {
            "use_bn": True,
            "use_gumbel": False,
            "rb_order": 1,
            "sat": 0,
            "use_edge_loss": False,
        }
        or quadratic_semantic
        != {
            "version": 2,
            "upstream_commit": "a8be0672eb09f5cfc31677d644b584474011ff7e",
            "mask_plan_version": 1,
            "feature_map": "exact_sparse_dot_product_softmax",
            "quadratic_temperature_policy": "tau_ignored",
        }
    ):
        raise ValueError("LoG quadratic DAGformer identity has drifted.")
    if operators["dirgnn"] != {
        "implementation": "torch_geometric.nn.DirGNNConv(GraphConv)"
    }:
        raise ValueError("LoG GraphConv DirGNN identity has drifted.")
    gcn = _require_fields(
        operators["dirgnn_gcn"],
        {"implementation", "hpo_config", "semantic_contract"},
        surface="LoG GCN DirGNN contract",
    )
    gcn_hpo = _require_fields(
        gcn["hpo_config"],
        {"dirgnn_convolution"},
        surface="LoG GCN DirGNN HPO identity",
    )
    gcn_semantic = _require_fields(
        gcn["semantic_contract"],
        {
            "operator_identity",
            "normalization",
            "add_self_loops",
            "cached",
            "improved",
            "flow",
        },
        surface="LoG GCN DirGNN semantic contract",
    )
    if (
        gcn["implementation"] != "torch_geometric.nn.DirGNNConv(GCNConv)"
        or gcn_hpo != {"dirgnn_convolution": "gcn"}
        or gcn_semantic
        != {
            "operator_identity": "pyg_dirgnn_gcnconv",
            "normalization": "source_outdegree_target_indegree_symmetric_per_directed_branch",
            "add_self_loops": False,
            "cached": False,
            "improved": False,
            "flow": "source_to_target",
        }
    ):
        raise ValueError("LoG GCN DirGNN identity has drifted.")
    sage = _require_fields(
        operators["dirgnn_sage"],
        {"implementation", "hpo_config", "semantic_contract"},
        surface="LoG GraphSAGE DirGNN contract",
    )
    sage_hpo = _require_fields(
        sage["hpo_config"],
        {"dirgnn_convolution"},
        surface="LoG GraphSAGE DirGNN HPO identity",
    )
    sage_semantic = _require_fields(
        sage["semantic_contract"],
        {
            "operator_identity",
            "aggregation",
            "branch_root_weight",
            "project",
            "normalize",
            "neighbor_bias",
            "root_policy",
        },
        surface="LoG GraphSAGE DirGNN semantic contract",
    )
    if (
        sage["implementation"] != "torch_geometric.nn.DirGNNConv(SAGEConv)"
        or sage_hpo != {"dirgnn_convolution": "sage"}
        or sage_semantic
        != {
            "operator_identity": "pyg_dirgnn_sageconv",
            "aggregation": "mean",
            "branch_root_weight": False,
            "project": False,
            "normalize": False,
            "neighbor_bias": False,
            "root_policy": "one_shared_root",
        }
    ):
        raise ValueError("LoG GraphSAGE DirGNN identity has drifted.")
    gat = _require_fields(
        operators["dirgnn_gat"],
        {"implementation", "hpo_config", "semantic_contract"},
        surface="LoG GAT DirGNN contract",
    )
    gat_hpo = _require_fields(
        gat["hpo_config"],
        {"dirgnn_convolution"},
        surface="LoG GAT DirGNN HPO identity",
    )
    gat_semantic = _require_fields(
        gat["semantic_contract"],
        {
            "operator_identity",
            "heads",
            "concat",
            "per_head_out_channels",
            "total_out_channels",
            "add_self_loops",
            "attention_dropout",
            "edge_dim",
            "neighbor_bias",
            "residual",
            "negative_slope",
            "root_policy",
        },
        surface="LoG GAT DirGNN semantic contract",
    )
    if (
        gat["implementation"] != "torch_geometric.nn.DirGNNConv(GATConv)"
        or gat_hpo != {"dirgnn_convolution": "gat"}
        or gat_semantic
        != {
            "operator_identity": "pyg_dirgnn_gatconv",
            "heads": 4,
            "concat": True,
            "per_head_out_channels": "hidden_channels_divided_by_heads",
            "total_out_channels": "hidden_channels",
            "add_self_loops": False,
            "attention_dropout": 0.0,
            "edge_dim": None,
            "neighbor_bias": False,
            "residual": False,
            "negative_slope": 0.2,
            "root_policy": "one_shared_root",
        }
    ):
        raise ValueError("LoG GAT DirGNN identity has drifted.")
    if (
        semantic_payload["version"] != 4
        or semantic_payload["upstream_commit"]
        != "a8be0672eb09f5cfc31677d644b584474011ff7e"
        or semantic_payload["mask_plan_version"] != 1
        or semantic_payload["feature_map"]
        != "pinned_softmax_random_features_pool_specific"
        or semantic_payload["query_additive_stabilizer"] != 1e-6
        or semantic_payload["key_additive_stabilizer"] != 1e-6
        or semantic_payload["query_stabilization_policy"]
        != "pinned_per_node_feature_max"
        or semantic_payload["key_stabilization_policy"]
        != "pinned_per_pool_feature_max"
        or semantic_payload["key_stabilization_gradient_policy"]
        != "upstream_attached"
        or semantic_payload["complete_dag_prefix_policy"]
        != "exclusive_running_max_with_rescaled_exponential_statistics"
        or semantic_payload["tie_selection"]
        != {
            "scope": "destination_and_head",
            "selected_source": "lowest_source_index",
            "selected_maximum_gradient": "attached",
        }
        or semantic_payload["complete_dag_singleton"]
        != {
            "condition": "positive_numerical_stabilizer",
            "output": "exact_predecessor_value",
            "query_key_gradient": "zero",
        }
        or semantic_payload["epsilon_policy"]
        != {
            "feature_map": "additive_per_random_feature",
            "complete_dag_prefix": "separate_count_and_value_sum_terms",
        }
    ):
        raise ValueError("LoG Candidate A semantic identity has drifted.")
    if (
        type(projection["schema_version"]) is not int
        or projection["schema_version"] != 1
        or projection["provider"] != "canonical_factorized_runtime"
        or projection["binding_scope"] != "per_architecture_hpo_row"
        or projection["projection_seed_policy"] != "base_seed_plus_layer_index"
        or projection["required_key_fields"]
        != [
            "upstream_commit",
            "random_feature_rank",
            "head_dimension",
            "projection_base_seed",
            "layer_index",
            "projection_seed",
        ]
        or projection["required_buffer_fields"]
        != ["key", "shape", "dtype", "sha256"]
    ):
        raise ValueError("LoG projection identity must be bound per architecture row.")
    if candidate["accumulation_dtype"] != (
        "attention_and_relation_float32_for_float16_and_bfloat16"
    ):
        raise ValueError("LoG Candidate A accumulation dtype has drifted.")
    rank_policy = candidate["rank_policy"]
    if not isinstance(rank_policy, Mapping):
        raise ValueError("LoG predeclared factorized-rank policy is malformed.")
    rank_policy_payload = _require_fields(
        rank_policy,
        {
            "status",
            "rank",
            "selection_method",
            "separate_rank_study_required",
        },
        surface="LoG predeclared factorized-rank policy",
    )
    if (
        rank_policy_payload["status"] != "fixed_predeclared"
        or rank_policy_payload["rank"] != hpo["dagformer_random_feature_rank"]
        or rank_policy_payload["selection_method"] != "fixed_predeclared_not_hpo"
        or rank_policy_payload["separate_rank_study_required"] is not False
    ):
        raise ValueError("LoG predeclared factorized-rank policy has drifted.")
    evaluation = payload["evaluation_inventory"]
    if not isinstance(evaluation, Mapping) or evaluation.get("name") != "paper_16":
        raise ValueError("LoG evaluation inventory must be paper_16 only.")
    freeze = payload["freeze"]
    if freeze != {"path": "config/line_graph_log_freeze.json", "schema_version": 3}:
        raise ValueError("LoG freeze binding has drifted.")
    for label in ("split", "evaluation_inventory"):
        source = payload[label]
        assert isinstance(source, Mapping)
        _validate_source_binding(source, label=label)
    return tuple(arms)


def load_log_study_manifest(
    path: str | Path = DEFAULT_LOG_STUDY_MANIFEST_PATH,
    *,
    hpo_profile: str | None = None,
) -> LoadedLogStudyManifest:
    """Load the sole declarative LoG study authority and validate invariants."""
    manifest_path = Path(path).resolve()
    raw = manifest_path.read_bytes()
    payload = _decode_json_without_duplicate_keys(
        raw, surface=f"LoG study manifest at {manifest_path}"
    )
    if not isinstance(payload, dict):
        raise ValueError("LoG study manifest root must be an object.")
    arms = _validate_manifest(payload)
    protocol = payload["protocol"]
    assert isinstance(protocol, Mapping)
    profile_name = (
        str(protocol["default_hpo_profile"])
        if hpo_profile is None
        else str(hpo_profile).strip().lower()
    )
    if profile_name not in LOG_HPO_PROFILE_NAMES:
        raise ValueError(
            f"Unsupported LoG HPO profile {hpo_profile!r}; "
            f"expected one of {list(LOG_HPO_PROFILE_NAMES)}."
        )
    manifest = LoadedLogStudyManifest(
        path=manifest_path,
        file_sha256=hashlib.sha256(raw).hexdigest(),
        payload=payload,
        arms=arms,
        hpo_profile_name=profile_name,
    )
    manifest.freeze_binding()
    return manifest


__all__ = [
    "DEFAULT_LOG_STUDY_MANIFEST_PATH",
    "LOG_HPO_PROFILE_NAMES",
    "LoadedLogStudyManifest",
    "LogStudyArm",
    "load_log_study_manifest",
    "stable_json_sha256",
]
