from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import pytest

from config import line_graph_log_study
from config.line_graph_hpo import enumerate_line_graph_log_hpo_configs


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "config" / "line_graph_log_studies.json"
EXPECTED_ARM_NAMES = (
    "feature_attention_raw_line_dagformer",
    "feature_attention_raw_line_dagformer_no_edges",
    "feature_attention_raw_line_dagformer_complete_dag",
    "feature_attention_raw_heterograph_dagformer",
    "feature_attention_raw_heterograph_dagformer_no_edges",
    "feature_attention_raw_heterograph_dagformer_complete_dag",
    "feature_attention_raw_line_dirgnn",
    "feature_attention_raw_line_dirgnn_no_edges",
    "feature_attention_raw_heterograph_dirgnn",
    "feature_attention_raw_heterograph_dirgnn_no_edges",
    "feature_attention_raw_line_dagformer_quadratic",
    "feature_attention_raw_line_dagformer_no_edges_quadratic",
    "feature_attention_raw_heterograph_dagformer_quadratic",
    "feature_attention_raw_heterograph_dagformer_no_edges_quadratic",
    "feature_attention_raw_line_dirgnn_gcn",
    "feature_attention_raw_line_dirgnn_no_edges_gcn",
    "feature_attention_raw_heterograph_dirgnn_gcn",
    "feature_attention_raw_heterograph_dirgnn_no_edges_gcn",
    "feature_attention_raw_line_dirgnn_sage",
    "feature_attention_raw_line_dirgnn_no_edges_sage",
    "feature_attention_raw_heterograph_dirgnn_sage",
    "feature_attention_raw_heterograph_dirgnn_no_edges_sage",
    "feature_attention_raw_line_dirgnn_gat",
    "feature_attention_raw_line_dirgnn_no_edges_gat",
    "feature_attention_raw_heterograph_dirgnn_gat",
    "feature_attention_raw_heterograph_dirgnn_no_edges_gat",
)
EXPECTED_PROMOTION_ELIGIBLE_ARM_NAMES = EXPECTED_ARM_NAMES[:18]


def _payload() -> dict[str, object]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _load_mutation(tmp_path: Path, payload: dict[str, object]):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return line_graph_log_study.load_log_study_manifest(path)


def test_manifest_keeps_twenty_six_arms_and_selects_eighteen_for_promotion() -> None:
    full = line_graph_log_study.load_log_study_manifest()
    screening = line_graph_log_study.load_log_study_manifest(
        hpo_profile="screening"
    )
    protocol = full.payload["protocol"]

    assert full.arm_names == screening.arm_names == EXPECTED_ARM_NAMES
    assert (
        full.promotion_eligible_arm_names
        == screening.promotion_eligible_arm_names
        == EXPECTED_PROMOTION_ELIGIBLE_ARM_NAMES
    )
    assert protocol["hpo_seeds"] == [0]
    assert protocol["post_hpo_seeds"] == [0, 1, 2, 3, 4]
    assert protocol["default_hpo_profile"] == "full"
    assert full.post_hpo_seeds == screening.post_hpo_seeds == (0, 1, 2, 3, 4)
    assert protocol["selection_scope"] == "per_arm"
    assert protocol["arm_count"] == 26
    assert protocol["winner_count"] == 18
    assert protocol["promotion_eligibility"] == "per_arm"
    assert (full.rows_per_arm, full.fold_count) == (96, 10)
    assert (full.total_rows, full.total_fold_executions) == (1728, 17280)
    assert (screening.rows_per_arm, screening.fold_count) == (18, 5)
    assert (screening.total_rows, screening.total_fold_executions) == (324, 1620)
    assert full.grouped_fold_indices == tuple(range(10))
    assert screening.grouped_fold_indices == tuple(range(5))


def test_architecture_grids_have_exact_factorizations() -> None:
    """The manifest declares one grid per shipped backend and nothing besides.

    The released study is the component arms only, so a third grid reappearing
    here would mean a retired backend had been readmitted to the search space.
    """

    manifest = line_graph_log_study.load_log_study_manifest()
    dagformer = manifest.primary_grid("dagformer")
    dirgnn = manifest.primary_grid("dirgnn")

    assert set(manifest.payload["primary_grids"]) == {"dagformer", "dirgnn"}
    with pytest.raises(KeyError):
        manifest.primary_grid("msgnn")
    assert math.prod(map(len, dagformer.values())) == 96
    assert math.prod(map(len, dirgnn.values())) == 96
    assert dagformer == {
        "learning_rate": (0.0001, 0.0003, 0.001),
        "weight_decay": (0.0, 0.0001),
        "hidden_dim": (64, 128),
        "num_layers": (2, 3),
        "num_heads": (4, 8),
        "dropout": (0.0, 0.1),
    }
    assert dirgnn == {
        "learning_rate": (0.0001, 0.0003, 0.001),
        "weight_decay": (0.0, 0.0001),
        "hidden_dim": (64, 128),
        "num_layers": (2, 3, 4, 6),
        "dropout": (0.0, 0.1),
    }
    assert dagformer["dropout"] == dirgnn["dropout"] == (0.0, 0.1)


def test_screening_rows_are_exact_balanced_shared_full_grid_subsets() -> None:
    manifest = line_graph_log_study.load_log_study_manifest(
        hpo_profile="screening"
    )
    expected_indices = {
        "dagformer": (
            0, 6, 11, 18, 21, 25, 31, 34, 36,
            51, 53, 56, 62, 85, 89, 90, 92, 95,
        ),
        "dirgnn": (
            2, 11, 12, 16, 29, 30, 32, 39, 44,
            51, 54, 63, 65, 68, 73, 85, 90, 95,
        ),
    }

    assert set(
        manifest.hpo_profile_payload["row_indices_by_backend"]
    ) == set(expected_indices)
    for backend, indices in expected_indices.items():
        assert manifest.selected_config_indices(backend) == indices
        assert manifest.selected_configs(backend) == tuple(
            manifest.primary_configs(backend)[index] for index in indices
        )
    assert manifest.hpo_profile_payload["design"] == {
        "kind": "predeclared_balanced_maximin_categorical",
        "shared_across_sibling_arms": True,
        "minimum_pairwise_factor_distance": 2,
        "marginal_level_counts": {
            "dagformer": {
                "learning_rate": [6, 6, 6],
                "weight_decay": [9, 9],
                "hidden_dim": [9, 9],
                "num_layers": [9, 9],
                "num_heads": [9, 9],
                "dropout": [9, 9],
            },
            "dirgnn": {
                "learning_rate": [6, 6, 6],
                "weight_decay": [9, 9],
                "hidden_dim": [9, 9],
                "num_layers": [4, 4, 5, 5],
                "dropout": [9, 9],
            },
        },
    }


def test_every_arm_is_a_raw_feature_attention_component_arm() -> None:
    manifest = line_graph_log_study.load_log_study_manifest()
    selections = [arm.modular_selection for arm in manifest.arms]

    assert {selection.feature_creation for selection in selections} == {
        "raw_features"
    }
    assert {selection.feature_alignment for selection in selections} == {
        "feature_attention"
    }
    assert {selection.graph_transformation for selection in selections} == {
        "line_digraph",
        "structural_heterograph",
    }
    assert {selection.graph_learning for selection in selections} == {
        "dagformer",
        "dirgnn",
    }
    assert {arm.grid for arm in manifest.arms} == {"dagformer", "dirgnn"}
    assert {arm.operator for arm in manifest.arms} == {
        "dagformer_candidate_a",
        "quadratic",
        "dirgnn",
        "dirgnn_gcn",
        "dirgnn_sage",
        "dirgnn_gat",
    }
    assert set(manifest.payload["operator_contracts"]) == {
        arm.operator for arm in manifest.arms
    }


def test_raw_array_and_derived_ordered_tuple_agree() -> None:
    raw = _payload()["arms"]
    manifest = line_graph_log_study.load_log_study_manifest()

    assert isinstance(raw, list)
    assert len(raw) == 26
    assert isinstance(manifest.arms, tuple)
    assert [arm["name"] for arm in raw] == list(manifest.arm_names)
    assert [arm.name for arm in manifest.promotion_eligible_arms] == list(
        EXPECTED_PROMOTION_ELIGIBLE_ARM_NAMES
    )
    assert [arm.name for arm in manifest.arms if not arm.promotion_eligible] == list(
        EXPECTED_ARM_NAMES[18:]
    )


def test_candidate_a_is_fixed_and_not_an_hpo_axis() -> None:
    manifest = line_graph_log_study.load_log_study_manifest()
    dagformer_arms = [
        arm for arm in manifest.arms
        if arm.operator == "dagformer_candidate_a"
    ]
    expected_hpo = {
        "dagformer_attention_backend": "factorized",
        "dagformer_random_feature_rank": 30,
        "dagformer_projection_seed": 0,
        "dagformer_numerical_stabilizer": 1e-6,
        "dagformer_tau": 1.0,
    }
    expected_runtime = {
        "use_bn": True,
        "use_gumbel": False,
        "rb_order": 0,
        "sat": 0,
        "use_edge_loss": False,
    }

    assert len(dagformer_arms) == 6
    assert all(manifest.hpo_config(arm) == expected_hpo for arm in dagformer_arms)
    assert all(
        manifest.operator_contract(arm)["fixed_runtime_config"] == expected_runtime
        for arm in dagformer_arms
    )
    assert "dagformer_random_feature_rank" not in manifest.primary_grid("dagformer")


def test_quadratic_arms_are_fixed_exact_softmax_siblings_without_complete_dag() -> None:
    manifest = line_graph_log_study.load_log_study_manifest()
    quadratic_arms = [arm for arm in manifest.arms if arm.operator == "quadratic"]
    factorized_selections = {
        arm.modular_selection
        for arm in manifest.arms
        if arm.operator == "dagformer_candidate_a"
    }

    assert len(quadratic_arms) == 4
    assert all(
        manifest.hpo_config(arm) == {
            "dagformer_attention_backend": "quadratic"
        }
        for arm in quadratic_arms
    )
    assert all(
        manifest.operator_contract(arm)["semantic_contract"]["feature_map"]
        == "exact_sparse_dot_product_softmax"
        for arm in quadratic_arms
    )
    assert all(
        manifest.operator_contract(arm)["semantic_contract"]["version"] == 2
        and manifest.operator_contract(arm)["fixed_runtime_config"]["rb_order"] == 1
        for arm in quadratic_arms
    )
    assert all(
        arm.modular_selection in factorized_selections
        and arm.modular_selection.graph_connectivity != "complete_dag"
        for arm in quadratic_arms
    )


def test_quadratic_rows_reuse_the_factorized_grid_without_projection_identity() -> None:
    factorized = enumerate_line_graph_log_hpo_configs(
        "feature_attention_raw_line_dagformer"
    )
    quadratic = enumerate_line_graph_log_hpo_configs(
        "feature_attention_raw_line_dagformer_quadratic"
    )
    swept_fields = {
        "learning_rate",
        "weight_decay",
        "hidden_dim",
        "num_layers",
        "num_heads",
        "dropout",
    }

    assert len(factorized) == len(quadratic) == 96
    assert [
        {field: row[field] for field in swept_fields}
        for row in factorized
    ] == [
        {field: row[field] for field in swept_fields}
        for row in quadratic
    ]
    assert all(
        row["dagformer_attention_backend"] == "quadratic"
        and "dagformer_random_feature_rank" not in row
        and "dagformer_projection_seed" not in row
        and "dagformer_numerical_stabilizer" not in row
        and "dagformer_tau" not in row
        and "log_study_projection_manifest_sha256" not in row
        for row in quadratic
    )


def test_gcn_arms_reuse_graphconv_selections_and_dirgnn_grid() -> None:
    manifest = line_graph_log_study.load_log_study_manifest(
        hpo_profile="screening"
    )
    graphconv_arms = {
        arm.modular_selection
        for arm in manifest.arms
        if (
            arm.operator == "dirgnn"
            and arm.modular_selection.feature_alignment == "feature_attention"
        )
    }
    gcn_arms = [arm for arm in manifest.arms if arm.operator == "dirgnn_gcn"]
    expected_contract = {
        "operator_identity": "pyg_dirgnn_gcnconv",
        "normalization": "source_outdegree_target_indegree_symmetric_per_directed_branch",
        "add_self_loops": False,
        "cached": False,
        "improved": False,
        "flow": "source_to_target",
    }

    assert [arm.name for arm in gcn_arms] == list(EXPECTED_ARM_NAMES[14:18])
    assert len(gcn_arms) == len(graphconv_arms) == 4
    assert all(arm.modular_selection in graphconv_arms for arm in gcn_arms)
    assert all(
        manifest.hpo_config(arm) == {"dirgnn_convolution": "gcn"}
        and manifest.operator_contract(arm)["semantic_contract"]
        == expected_contract
        for arm in gcn_arms
    )
    assert all(
        [
            {
                key: value
                for key, value in row.items()
                if not key.startswith("log_study_")
                and key != "dirgnn_convolution"
            }
            for row in enumerate_line_graph_log_hpo_configs(arm.name)
        ]
        == [
            {
                key: value
                for key, value in row.items()
                if not key.startswith("log_study_")
            }
            for row in enumerate_line_graph_log_hpo_configs(
                next(
                    sibling.name
                    for sibling in manifest.arms
                    if (
                        sibling.operator == "dirgnn"
                        and sibling.modular_selection == arm.modular_selection
                    )
                )
            )
        ]
        for arm in gcn_arms
    )


@pytest.mark.parametrize(
    ("operator", "suffix", "convolution", "expected_contract"),
    (
        (
            "dirgnn_sage",
            "sage",
            "sage",
            {
                "operator_identity": "pyg_dirgnn_sageconv",
                "aggregation": "mean",
                "branch_root_weight": False,
                "project": False,
                "normalize": False,
                "neighbor_bias": False,
                "root_policy": "one_shared_root",
            },
        ),
        (
            "dirgnn_gat",
            "gat",
            "gat",
            {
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
            },
        ),
    ),
)
def test_new_dirgnn_arms_reuse_graphconv_selections_and_grid(
    operator: str,
    suffix: str,
    convolution: str,
    expected_contract: dict[str, object],
) -> None:
    manifest = line_graph_log_study.load_log_study_manifest(
        hpo_profile="screening"
    )
    graphconv_arms = {
        arm.modular_selection
        for arm in manifest.arms
        if (
            arm.operator == "dirgnn"
            and arm.modular_selection.feature_alignment == "feature_attention"
        )
    }
    arms = [arm for arm in manifest.arms if arm.operator == operator]

    assert len(arms) == len(graphconv_arms) == 4
    assert all(arm.name.endswith(suffix) for arm in arms)
    assert all(arm.modular_selection in graphconv_arms for arm in arms)
    assert all(
        manifest.hpo_config(arm) == {"dirgnn_convolution": convolution}
        and manifest.operator_contract(arm)["semantic_contract"]
        == expected_contract
        for arm in arms
    )
    assert all(
        [
            {
                key: value
                for key, value in row.items()
                if not key.startswith("log_study_")
                and key != "dirgnn_convolution"
            }
            for row in enumerate_line_graph_log_hpo_configs(arm.name)
        ]
        == [
            {
                key: value
                for key, value in row.items()
                if not key.startswith("log_study_")
            }
            for row in enumerate_line_graph_log_hpo_configs(
                next(
                    sibling.name
                    for sibling in manifest.arms
                    if (
                        sibling.operator == "dirgnn"
                        and sibling.modular_selection == arm.modular_selection
                    )
                )
            )
        ]
        for arm in arms
    )


def test_rank_thirty_is_predeclared_without_a_separate_rank_study() -> None:
    manifest = line_graph_log_study.load_log_study_manifest()
    candidate = manifest.operator_contract(manifest.arms[0])

    assert candidate["rank_policy"] == {
        "status": "fixed_predeclared",
        "rank": 30,
        "selection_method": "fixed_predeclared_not_hpo",
        "separate_rank_study_required": False,
    }
    assert "launch" not in manifest.payload


def test_evaluation_inventory_is_source_bound_paper_16_only() -> None:
    manifest = line_graph_log_study.load_log_study_manifest()
    evaluation = manifest.payload["evaluation_inventory"]
    contracts = json.loads(
        (REPO_ROOT / evaluation["path"]).read_text(encoding="utf-8")
    )["contracts"]
    paper = next(row for row in contracts if row["name"] == "paper_16")

    assert evaluation["name"] == "paper_16"
    assert evaluation["case_count"] == len(paper["case_ids"]) == 16
    assert "39" not in paper["case_ids"]


def test_freeze_binds_manifest_arms_folds_and_projection_policy() -> None:
    full = line_graph_log_study.load_log_study_manifest()
    screening = line_graph_log_study.load_log_study_manifest(
        hpo_profile="screening"
    )
    binding = full.freeze_binding()
    freeze = json.loads((REPO_ROOT / binding["path"]).read_text(encoding="utf-8"))

    assert freeze["log_study_manifest_sha256"] == full.file_sha256
    assert freeze["post_hpo_seeds"] == list(full.post_hpo_seeds)
    assert set(freeze["hpo_profiles"]) == {"full", "screening"}
    assert freeze["winner_count"] == 18
    assert freeze["hpo_profiles"]["full"]["total_primary_rows"] == 1728
    assert freeze["hpo_profiles"]["full"]["total_fold_executions"] == 17280
    assert freeze["hpo_profiles"]["screening"]["total_primary_rows"] == 324
    assert freeze["hpo_profiles"]["screening"]["total_fold_executions"] == 1620
    assert [
        row["name"] for row in freeze["hpo_profiles"]["full"]["arms"]
    ] == list(EXPECTED_ARM_NAMES)
    assert [
        row["name"] for row in freeze["hpo_profiles"]["screening"]["arms"]
    ] == list(EXPECTED_ARM_NAMES)
    assert [
        row["promotion_eligible"]
        for row in freeze["hpo_profiles"]["full"]["arms"]
    ] == [True] * 18 + [False] * 8
    assert freeze["resolved_cv_profiles"]["full"]["n_folds"] == 10
    assert freeze["resolved_cv_profiles"]["screening"]["n_folds"] == 5
    assert full.freeze_binding() == screening.freeze_binding()
    assert full.profile_binding()["name"] == "full"
    assert screening.profile_binding()["name"] == "screening"
    assert full.profile_binding()["profile_sha256"] != (
        screening.profile_binding()["profile_sha256"]
    )
    assert freeze["projection_manifest_binding"]["missing_or_mismatch_action"] == (
        "hard_stop"
    )


@pytest.mark.parametrize(
    ("profile_name", "rows_per_arm", "fold_count"),
    (("full", 96, 10), ("screening", 18, 5)),
)
def test_profile_binding_authenticates_rows_and_folds(
    profile_name: str,
    rows_per_arm: int,
    fold_count: int,
) -> None:
    manifest = line_graph_log_study.load_log_study_manifest(
        hpo_profile=profile_name
    )
    binding = manifest.binding()
    profile = binding["hpo_profile"]

    assert set(binding) == {
        "manifest_id",
        "schema_version",
        "path",
        "manifest_sha256",
        "hpo_profile",
    }
    assert set(profile) == {
        "name",
        "rows_per_arm",
        "fold_count",
        "row_indices_sha256",
        "row_table_sha256",
        "fold_membership_sha256",
        "profile_sha256",
    }
    assert profile["name"] == profile_name
    assert profile["rows_per_arm"] == rows_per_arm
    assert profile["fold_count"] == fold_count
    assert all(
        isinstance(profile[field], str) and len(profile[field]) == 64
        for field in (
            "row_indices_sha256",
            "row_table_sha256",
            "fold_membership_sha256",
            "profile_sha256",
        )
    )
    resolved_cv = manifest.resolved_data_contract()["resolved_cv"]
    assert resolved_cv["n_folds"] == fold_count
    assert len(resolved_cv["fold_membership"]) == fold_count


def test_unknown_hpo_profile_fails_closed() -> None:
    with pytest.raises(ValueError, match="Unsupported LoG HPO profile"):
        line_graph_log_study.load_log_study_manifest(hpo_profile="custom")


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("fold_count", 4),
        ("row_indices_by_backend", {"dagformer": list(range(18)), "dirgnn": list(range(18))}),
    ),
)
def test_screening_profile_mutation_fails_closed(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    payload = deepcopy(_payload())
    payload["hpo_profiles"]["screening"][field] = value

    with pytest.raises(ValueError, match="screening|freeze carrier"):
        _load_mutation(tmp_path, payload)


def test_python_loader_does_not_mirror_declarative_payloads() -> None:
    assert not hasattr(line_graph_log_study, "LOG_STUDY_PRIMARY_GRIDS")
    assert not hasattr(line_graph_log_study, "LOG_STUDY_DAGFORMER_OPERATOR_CONTRACT")
    assert not hasattr(line_graph_log_study, "LOG_STUDY_DAGFORMER_HPO_CONFIG")


@pytest.mark.parametrize(
    "post_hpo_seeds",
    (None, [0, 1, 2, 3], [0, True, 2, 3, 4], [1, 2, 3, 4, 5], "missing"),
)
def test_post_hpo_seed_identity_fails_closed(
    tmp_path: Path,
    post_hpo_seeds: object,
) -> None:
    payload = deepcopy(_payload())
    if post_hpo_seeds == "missing":
        del payload["protocol"]["post_hpo_seeds"]
    else:
        payload["protocol"]["post_hpo_seeds"] = post_hpo_seeds

    with pytest.raises(ValueError, match="protocol|seed|freeze carrier"):
        _load_mutation(tmp_path, payload)


@pytest.mark.parametrize("tau", (None, 0.25, 1.0001, "missing"))
def test_missing_null_or_mutated_temperature_fails_closed(
    tmp_path: Path,
    tau: object,
) -> None:
    payload = deepcopy(_payload())
    hpo = payload["operator_contracts"]["dagformer_candidate_a"]["hpo_config"]
    if tau == "missing":
        del hpo["dagformer_tau"]
    else:
        hpo["dagformer_tau"] = tau

    with pytest.raises(
        ValueError,
        match="Candidate A HPO identity|wrong field set|freeze carrier",
    ):
        _load_mutation(tmp_path, payload)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("use_bn", False),
        ("use_gumbel", True),
        ("rb_order", 1),
        ("sat", 1),
        ("use_edge_loss", True),
    ),
)
def test_fixed_runtime_mutation_fails_closed(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    payload = deepcopy(_payload())
    payload["operator_contracts"]["dagformer_candidate_a"][
        "fixed_runtime_config"
    ][field] = value

    with pytest.raises(ValueError, match="fixed runtime identity|freeze carrier"):
        _load_mutation(tmp_path, payload)


@pytest.mark.parametrize(
    ("backend", "field", "value"),
    (("dagformer", "dropout", [0.0]), ("dirgnn", "num_layers", [2, 3])),
)
def test_primary_grid_mutation_fails_closed(
    tmp_path: Path,
    backend: str,
    field: str,
    value: list[object],
) -> None:
    payload = deepcopy(_payload())
    payload["primary_grids"][backend][field] = value

    with pytest.raises(ValueError, match="grid"):
        _load_mutation(tmp_path, payload)


def test_duplicate_arm_name_fails_closed(tmp_path: Path) -> None:
    payload = deepcopy(_payload())
    payload["arms"][1]["name"] = payload["arms"][0]["name"]

    with pytest.raises(ValueError, match="arm name"):
        _load_mutation(tmp_path, payload)

    renamed = deepcopy(_payload())
    renamed["arms"][0]["name"] = "renamed_arm"
    with pytest.raises(ValueError, match="arm name"):
        _load_mutation(tmp_path, renamed)


@pytest.mark.parametrize(
    ("arm_index", "value"),
    ((0, False), (17, False), (18, True), (18, None), (25, True)),
)
def test_promotion_eligibility_fails_closed_when_positions_or_types_drift(
    tmp_path: Path,
    arm_index: int,
    value: object,
) -> None:
    payload = deepcopy(_payload())
    payload["arms"][arm_index]["promotion_eligible"] = value

    with pytest.raises(ValueError, match="promotion eligibility|arm name"):
        _load_mutation(tmp_path, payload)


def test_operational_launch_policy_fails_closed(tmp_path: Path) -> None:
    payload = deepcopy(_payload())
    payload["launch"] = {"scheduler_submission_from_manifest_lane": True}

    with pytest.raises(ValueError, match="field|unexpected|freeze carrier"):
        _load_mutation(tmp_path, payload)
