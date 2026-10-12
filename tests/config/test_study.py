"""Tests for the study manifest."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from config import study
from config.graph_learning_hpo import (
    enumerate_hpo_configs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "config" / "studies.json"
REPRESENTATIVE_COMPONENT_ARM_NAME = (
    "feature_attention_raw_component_dagformer_quadratic"
)


def _payload() -> dict[str, object]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _load_mutation(tmp_path: Path, payload: dict[str, object]):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return study.load_study_manifest(path)


def test_default_profile_is_screening() -> None:
    manifest = study.load_study_manifest()

    assert manifest.hpo_profile_name == "screening"
    assert manifest.manifest_id == "raw_graph_hpo"
    assert manifest.fold_count == 5


def test_component_graph_arms_are_declared_and_promotion_eligible() -> None:
    manifest = study.load_study_manifest()
    component_arms = tuple(
        arm
        for arm in manifest.arms
        if arm.modular_selection.graph_representation == "component_graph"
    )

    assert len(component_arms) == 30
    assert all(arm.promotion_eligible for arm in component_arms)
    assert all(
        arm.modular_selection.feature_creation == "raw_features"
        and arm.modular_selection.feature_alignment == "feature_attention"
        for arm in component_arms
    )
    assert {arm.grid for arm in component_arms} == {"dagformer", "dirgnn"}
    assert {arm.modular_selection.graph_connectivity for arm in component_arms} == {
        "observed_connectivity",
        "no_edges",
        "fully_connected",
    }
    assert {arm.operator for arm in component_arms} == {
        "quadratic",
        "dirgnn",
        "dirgnn_gcn",
        "dirgnn_sage",
        "dirgnn_gat",
    }
    assert {arm.training_qkv_targets for arm in component_arms} == {
        "pooled",
        "separate",
    }


def test_arm_names_are_unique_and_derived_from_their_science() -> None:
    manifest = study.load_study_manifest()

    assert len({arm.name for arm in manifest.arms}) == len(manifest.arms)
    for arm in manifest.arms:
        derived = study._derived_arm_name(arm.modular_selection, operator=arm.operator)
        if arm.training_qkv_targets == "separate":
            derived = f"{derived}_qkv_separate"
        assert arm.name == derived
        assert arm.grid == arm.modular_selection.graph_learning


def test_arms_are_identified_by_selection_operator_and_training_targets() -> None:
    """A GCL configuration is identified by its options, operator, and training targets."""
    manifest = study.load_study_manifest()
    identities = [
        (arm.modular_selection, arm.operator, arm.training_qkv_targets)
        for arm in manifest.arms
    ]
    pairs = [(arm.modular_selection, arm.operator) for arm in manifest.arms]
    selections = [arm.modular_selection for arm in manifest.arms]

    assert len(set(identities)) == len(identities)
    assert len(set(pairs)) < len(pairs)
    assert len(set(selections)) < len(selections)


def test_selection_metric_is_the_official_promoted_edge_auroc_maximized() -> None:
    protocol = _payload()["protocol"]

    assert protocol["selection_metric"] == {
        "name": "official_interpbench_promoted_edge_auroc",
        "direction": "max",
    }
    assert protocol["selected_step_field"] == "selected_common_step"


def test_hpo_and_post_hpo_seeds_are_the_declared_promotion_seeds() -> None:
    manifest = study.load_study_manifest()

    assert manifest.hpo_seeds == (0,)
    assert manifest.post_hpo_seeds == (0, 1, 2, 3, 4)


def test_profile_row_indices_index_the_complete_grid() -> None:
    for profile_name in study.HPO_PROFILE_NAMES:
        manifest = study.load_study_manifest(hpo_profile=profile_name)
        for backend in ("dagformer", "dirgnn"):
            rows = manifest.primary_configs(backend)
            indices = manifest.selected_config_indices(backend)
            assert indices == tuple(sorted(set(indices)))
            assert all(0 <= index < len(rows) for index in indices)


def test_screening_selects_eighteen_of_the_ninety_six_rows() -> None:
    manifest = study.load_study_manifest(hpo_profile="screening")

    for backend in ("dagformer", "dirgnn"):
        assert len(manifest.primary_configs(backend)) == 96
        assert len(manifest.selected_config_indices(backend)) == 18


def test_full_profile_enumerates_every_grid_row() -> None:
    manifest = study.load_study_manifest(hpo_profile="full")

    for backend in ("dagformer", "dirgnn"):
        assert manifest.selected_config_indices(backend) == tuple(
            range(len(manifest.primary_configs(backend)))
        )


def test_config_indices_index_the_arm_enumeration() -> None:
    manifest = study.load_study_manifest()
    arm = manifest.arm(REPRESENTATIVE_COMPONENT_ARM_NAME)
    configs = enumerate_hpo_configs(arm.name)

    assert len(configs) == len(manifest.primary_configs(arm.grid))
    for index in manifest.selected_config_indices(arm.grid):
        grid_row = manifest.primary_configs(arm.grid)[index]
        assert {key: configs[index][key] for key in grid_row} == grid_row


def test_unknown_hpo_profile_fails_closed() -> None:
    with pytest.raises(ValueError, match="Unsupported hyperparameter search profile"):
        study.load_study_manifest(hpo_profile="not-a-profile")


def test_unknown_arm_fails_closed() -> None:
    manifest = study.load_study_manifest()

    with pytest.raises(ValueError, match="Unknown GCL configuration"):
        manifest.arm("not-an-arm")


def test_duplicate_arm_name_fails_closed(tmp_path: Path) -> None:
    payload = _payload()
    payload["arms"].append(deepcopy(payload["arms"][0]))

    with pytest.raises(ValueError, match="is a duplicate or does not match its"):
        _load_mutation(tmp_path, payload)


def test_arm_name_that_does_not_match_its_science_fails_closed(tmp_path: Path) -> None:
    payload = _payload()
    payload["arms"][0]["name"] = "renamed_arm"

    with pytest.raises(ValueError, match="is a duplicate or does not match its"):
        _load_mutation(tmp_path, payload)


def test_unknown_operator_fails_closed(tmp_path: Path) -> None:
    payload = _payload()
    payload["arms"][0]["operator"] = "unknown_operator"

    with pytest.raises(ValueError, match="operator 'unknown_operator'"):
        _load_mutation(tmp_path, payload)


def test_row_index_outside_the_grid_fails_closed(tmp_path: Path) -> None:
    payload = _payload()
    payload["hpo_profiles"]["screening"]["row_indices_by_backend"]["dagformer"][-1] = 96

    with pytest.raises(ValueError, match="setting indices must be sorted"):
        _load_mutation(tmp_path, payload)


def test_screening_rows_must_realize_their_declared_balance(tmp_path: Path) -> None:
    payload = _payload()
    profile = payload["hpo_profiles"]["screening"]["row_indices_by_backend"]
    indices = profile["dagformer"]
    replacement = sorted(set(range(96)) - set(indices))[0]
    profile["dagformer"] = sorted(indices[:-1] + [replacement])

    with pytest.raises(ValueError, match="level balance"):
        _load_mutation(tmp_path, payload)


def test_full_profile_must_enumerate_every_row(tmp_path: Path) -> None:
    payload = _payload()
    payload["hpo_profiles"]["full"]["row_indices_by_backend"]["dirgnn"].pop()

    with pytest.raises(ValueError, match="does not list every hyperparameter setting"):
        _load_mutation(tmp_path, payload)


def test_selection_metric_drift_fails_closed(tmp_path: Path) -> None:
    payload = _payload()
    payload["protocol"]["selection_metric"]["direction"] = "min"

    with pytest.raises(
        ValueError, match="maximize AUROC on InterpBench's promoted edges"
    ):
        _load_mutation(tmp_path, payload)


def test_post_hpo_seed_drift_fails_closed(tmp_path: Path) -> None:
    payload = _payload()
    payload["protocol"]["post_hpo_seeds"] = [0, 0, 1]

    with pytest.raises(ValueError, match="invalid seeds or selection settings"):
        _load_mutation(tmp_path, payload)


def test_dagformer_operator_has_no_selectable_attention_backend(tmp_path: Path) -> None:
    payload = _payload()
    payload["operator_contracts"]["quadratic"]["hpo_config"] = {
        "dagformer_attention_backend": "factorized"
    }

    with pytest.raises(ValueError, match="no selectable attention backend"):
        _load_mutation(tmp_path, payload)


def test_dagformer_normalization_policy_varies_adjacency_only(tmp_path: Path) -> None:
    payload = _payload()
    policy = payload["operator_contracts"]["quadratic"]["semantic_contract"][
        "normalization_policy"
    ]
    assert policy == {
        "observed_connectivity": True,
        "no_edges": True,
        "fully_connected": True,
        "rationale": "official_training_batchnorm_with_adjacency_only_connectivity_controls",
    }
    policy["no_edges"] = False

    with pytest.raises(ValueError, match="normalization policy is invalid"):
        _load_mutation(tmp_path, payload)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("case_count", 15, "lists 16"),
        ("name", "heldout_16", "name 'heldout_split_b'"),
        ("path", "config/other.json", "refer to the evaluation split record"),
        ("version", 1, "match the evaluation split record"),
    ],
)
def test_evaluation_inventory_must_match_split_b(tmp_path, field, value, match):
    payload = _payload()
    payload["evaluation_inventory"][field] = value
    with pytest.raises(ValueError, match=match):
        _load_mutation(tmp_path, payload)


def test_evaluation_inventory_preserves_the_submitted_split_b_declaration():
    manifest = study.load_study_manifest()
    _, record_path = study.structural_split_paths()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    inventory = study.evaluation_inventory_for_split(
        manifest,
        split_name="split_b",
        test_case_ids=record["test_case_ids"],
        record_version=record["version"],
    )
    assert inventory == {
        "path": "config/splits/split_b/record.json",
        "name": "heldout_split_b",
        "version": 4,
        "case_count": 16,
    }
    with pytest.raises(ValueError, match="Unknown split"):
        study.evaluation_inventory_for_split(
            manifest,
            split_name="main",
            test_case_ids=record["test_case_ids"],
            record_version=4,
        )
    for case_ids, version in (
        (list(reversed(record["test_case_ids"])), 4),
        (record["test_case_ids"], 3),
    ):
        with pytest.raises(
            ValueError, match="record version must match the split record"
        ):
            study.evaluation_inventory_for_split(
                manifest,
                split_name="split_b",
                test_case_ids=case_ids,
                record_version=version,
            )


def test_duplicate_json_keys_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text('{"schema_version": 4, "schema_version": 4}', encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate key"):
        study.load_study_manifest(path)


def _split_record():
    """Return the default split record."""
    from mi.data.interpbench_program_analysis import (
        load_structural_program_split_record,
    )

    return load_structural_program_split_record()


def test_cv_manifest_validator_accepts_the_structural_split_record() -> None:
    record = _split_record()
    manifest = study.load_study_manifest()

    assert manifest.fold_count == record.n_folds
    assert (
        manifest.validate_cv_manifest(
            record.to_dict(),
            protocol={
                "case_ids": list(record.trainval_case_ids),
                "test_case_ids": list(record.test_case_ids),
                "split_identity_sha256": record.split_identity_sha256,
                "held_out_skeleton_ids": list(record.held_out_skeleton_ids),
            },
        )
        is None
    )


def test_cv_manifest_validator_rejects_inventory_drift() -> None:
    record = _split_record()
    manifest = study.load_study_manifest()

    with pytest.raises(ValueError, match="does not match the fold count"):
        manifest.validate_cv_manifest(
            record.to_dict(),
            protocol={
                "case_ids": list(record.trainval_case_ids)[:-1],
                "test_case_ids": list(record.test_case_ids),
                "split_identity_sha256": record.split_identity_sha256,
                "held_out_skeleton_ids": list(record.held_out_skeleton_ids),
            },
        )


def test_cv_manifest_validator_rejects_a_malformed_record() -> None:
    manifest = study.load_study_manifest()

    with pytest.raises(ValueError, match="not a complete split record"):
        manifest.validate_cv_manifest(
            {"n_folds": 1},
            protocol={"case_ids": [], "test_case_ids": []},
        )


def _manifest_with_training_targets(
    tmp_path: Path,
    *,
    targets: str,
    name: str,
    base_name: str = "feature_attention_raw_component_dagformer_quadratic",
):
    payload = _payload()
    base = next(arm for arm in payload["arms"] if arm["name"] == base_name)
    variant = deepcopy(base)
    variant["training_qkv_targets"] = targets
    variant["name"] = name
    payload["arms"].append(variant)
    return _load_mutation(tmp_path, payload)


def test_arms_train_on_the_promoted_edges_unless_they_say_otherwise() -> None:
    manifest = study.load_study_manifest()
    silent = {
        str(arm["name"])
        for arm in _payload()["arms"]
        if "training_qkv_targets" not in arm
    }

    assert silent
    assert all(
        arm.training_qkv_targets == ("pooled" if arm.name in silent else "separate")
        for arm in manifest.arms
    )


def test_arm_may_declare_separate_training_targets() -> None:
    manifest = study.load_study_manifest()

    arm = manifest.arm(
        "feature_attention_raw_component_dagformer_quadratic_qkv_separate"
    )
    assert arm.training_qkv_targets == "separate"
    # The options match the configuration with pooled targets.
    assert (
        arm.modular_selection
        == manifest.arm(
            "feature_attention_raw_component_dagformer_quadratic"
        ).modular_selection
    )


def test_separate_training_targets_must_carry_the_derived_suffix(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="is a duplicate or does not match its"):
        _manifest_with_training_targets(
            tmp_path,
            targets="separate",
            name="feature_attention_raw_line_dagformer_separate_targets",
        )


def test_unknown_training_targets_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="training_qkv_targets must be"):
        _manifest_with_training_targets(
            tmp_path,
            targets="promoted",
            name="feature_attention_raw_line_dagformer_qkv_promoted",
        )


def test_training_targets_reach_the_trainer_half_of_every_row() -> None:
    from config.graph_learning_hpo import split_line_graph_hpo_config

    rows = enumerate_hpo_configs("feature_attention_raw_component_dagformer_quadratic")

    assert rows
    for row in rows:
        assert row["training_qkv_targets"] == "pooled"
        backend_config, trainer_config = split_line_graph_hpo_config(row)
        assert trainer_config["training_qkv_targets"] == "pooled"
        assert "training_qkv_targets" not in backend_config
