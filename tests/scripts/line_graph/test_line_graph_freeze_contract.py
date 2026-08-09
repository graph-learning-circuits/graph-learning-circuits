"""Re-derives every quantity in ``config/line_graph_freeze.json`` from the live tree.

A launch reads the contract instead of the source, so a contract that has drifted from
the source is obeyed rather than questioned.

Assertions that need the staged case bank are skipped when it is absent; the rest always
run.
Serialization, digesting, ordering, and pin classification are imported from the
generator, so the contract and this test cannot disagree about those definitions.
"""

from __future__ import annotations

import configparser
import json
import subprocess
import tomllib

import pytest

from config.line_graph_hpo import (
    LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    LINE_GRAPH_POST_HPO_N_SEEDS,
    LINE_GRAPH_SHARED_GRIDS_BY_PROFILE,
)
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DEFAULT_RESIDUAL_SCALE_INIT,
)
from mi.importance.modular_pipeline import (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
)
from mi.importance.training.selection_metrics import (
    selection_metric_direction,
    selection_metric_higher_is_better,
)
from mi.utils.paths import get_data_dir, get_repo_root
from scripts.line_graph.generate_line_graph_freeze_contract import (
    EXPECTED_CODE_SUBMODULE_COUNT,
    EXPECTED_SCIENTIFIC_SUBMODULE_COUNT,
    EXPECTED_SUBMODULE_COUNT,
    FORBIDDEN_TOP_LEVEL_KEYS,
    SPEC_DIGEST_RELATIVE_PATHS,
    SUBMODULE_KIND_CODE,
    SUBMODULE_KIND_SCIENTIFIC,
    build_backend_grids_full,
    build_selections,
    build_trainer_grid_full,
    classify_submodule_kind,
    compute_spec_digests,
    read_paper_16_eval_case_ids,
    resolve_structural_split,
    resolve_submodule_pin_map,
    sorted_case_ids,
)


# The frozen numbers the contract declares, transcribed here independently of the generator so a
# drift in either the contract or the generator constants is caught rather than mutually masked.
FROZEN_TOTAL_SELECTIONS = 10
FROZEN_TOTAL_FULL_CONFIG_COUNT = 864
FROZEN_SUPPORT_EXAMPLE_LIMIT = 4
FROZEN_POST_HPO_N_SEEDS = 5
FROZEN_RESIDUAL_SCALE_INIT = 0.1
FROZEN_N_FOLDS = 10
FROZEN_TRAIN_CV_CASE_COUNT = 50
FROZEN_LEAKAGE_EXCLUDED_CASE_COUNT = 47
FROZEN_SEALED_STRUCTURAL_TEST_COUNT = 17
FROZEN_PAPER_16_CASE_COUNT = 16
# The one case id the sealed structural test set holds but the paper_16 eval contract drops.
FROZEN_PAPER_16_DROPPED_CASE_ID = "39"

FROZEN_SELECTION_METRIC = {"name": "auroc", "direction": "max"}
FROZEN_TIE_BREAK_RULE = {
    "primary": "selection_metric",
    "primary_direction": "max",
    "secondary": "config_idx",
    "secondary_order": "ascending",
    "tertiary": "canonical_config_content_sha256",
    "tertiary_order": "ascending",
}
FROZEN_TRAINER_GRID_FULL = {
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "weight_decay": [0.0, 1e-4],
    "cases_per_step": [1],
}
FROZEN_BACKEND_GRIDS_FULL = {
    GRAPH_LEARNING_DAGFORMER: {
        "top_k": [4, 8, 16],
        "hidden_dim": [64, 128],
        "num_layers": [2, 3],
        "num_heads": [4, 8],
        "dropout": [0.0, 0.1],
        "use_bn": [True],
        "use_gumbel": [True],
        "max_context_edges_per_batch": [0],
    },
    GRAPH_LEARNING_DIRGNN: {
        "top_k": [4, 8, 16],
        "hidden_dim": [64, 128],
        "num_layers": [2, 3, 4, 6],
        "dropout": [0.0, 0.1],
        "max_contexts_per_batch": [1],
    },
}

CONTRACT_PATH = get_repo_root() / "config" / "line_graph_freeze.json"


def _load_contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


CONTRACT = _load_contract()


def _selections() -> list:
    selections = CONTRACT["selections"]
    assert isinstance(selections, list) and selections, (
        "Freeze contract 'selections' is unresolved; regenerate "
        "config/line_graph_freeze.json with generate_line_graph_freeze_contract.py."
    )
    return selections


def _submodule_pin_map() -> list:
    pin_map = CONTRACT["submodule_pin_map"]
    assert isinstance(pin_map, list) and pin_map, (
        "Freeze contract 'submodule_pin_map' is unresolved; regenerate the contract."
    )
    return pin_map


def _structural_split() -> dict:
    structural_split = CONTRACT["structural_split"]
    assert isinstance(structural_split, dict), (
        "Freeze contract 'structural_split' is unresolved; regenerate the committed contract "
        "with generate_line_graph_freeze_contract.py --resolve-folds on the cluster."
    )
    return structural_split


def _git_gitlink_for_path(repo_root, path: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "HEAD", "--", path],
        capture_output=True,
        text=True,
        check=True,
    )
    line = completed.stdout.strip()
    assert line, f"git ls-tree found no entry for submodule path {path!r}."
    meta, _, resolved_path = line.partition("\t")
    fields = meta.split()
    assert fields[0] == "160000", f"Path {path!r} is not a gitlink: {line!r}."
    assert resolved_path == path, f"Resolved path {resolved_path!r} != requested {path!r}."
    return fields[2]


def _staged_case_bank_available() -> bool:
    interpbench_dir = get_data_dir() / "interpbench"
    return interpbench_dir.exists() and any(interpbench_dir.iterdir())


# --------------------------------------------------------------------------------------------
# CI-safe assertions (no staged data required).
# --------------------------------------------------------------------------------------------


def test_schema_version_and_description_present():
    assert CONTRACT["schema_version"] == 1
    assert isinstance(CONTRACT["description"], str) and CONTRACT["description"].strip()


def test_selections_match_live_enumeration_in_order():
    # A single structural comparison locks the order, the six-axis values, the effective
    # full-profile config counts, and the per-selection config digests all at once. A drift in
    # the catalog composition or the effective grid changes this comparison.
    live_selections = build_selections()
    assert _selections() == live_selections
    assert len(live_selections) == FROZEN_TOTAL_SELECTIONS
    assert CONTRACT["total_full_config_count"] == FROZEN_TOTAL_FULL_CONFIG_COUNT
    assert (
        sum(record["effective_full_config_count"] for record in live_selections)
        == FROZEN_TOTAL_FULL_CONFIG_COUNT
    )
    # Every record carries a 64-hex config digest.
    for record in _selections():
        digest = record["config_digest"]
        assert isinstance(digest, str) and len(digest) == 64
        int(digest, 16)


def test_trainer_and_backend_grids_match_full_profile():
    assert CONTRACT["trainer_grid_full"] == build_trainer_grid_full()
    assert CONTRACT["backend_grids_full"] == build_backend_grids_full()
    # Independent transcription of the frozen full-profile grids.
    assert CONTRACT["trainer_grid_full"] == FROZEN_TRAINER_GRID_FULL
    assert CONTRACT["backend_grids_full"] == FROZEN_BACKEND_GRIDS_FULL
    # The live source these are read from.
    assert LINE_GRAPH_SHARED_GRIDS_BY_PROFILE["full"] == {
        "learning_rate": (1e-4, 3e-4, 1e-3),
        "weight_decay": (0.0, 1e-4),
        "cases_per_step": (1,),
    }
    assert set(LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["full"]) == {
        GRAPH_LEARNING_DAGFORMER,
        GRAPH_LEARNING_DIRGNN,
    }


def test_selection_metric_and_tie_break_are_frozen():
    assert CONTRACT["selection_metric"] == FROZEN_SELECTION_METRIC
    assert CONTRACT["tie_break_rule"] == FROZEN_TIE_BREAK_RULE
    # Cross-check the metric direction against the live selection-metric registry.
    assert selection_metric_direction("auroc") == "max"
    assert selection_metric_higher_is_better("auroc") is True


def test_tie_break_rule_matches_production_comparator():
    # The contract's declared tie-break rule must describe the behavior of the
    # production winner comparison, not merely a transcribed constant, so this
    # exercises the comparator on ties directly.
    from scripts.line_graph.line_graph_grid_search import (
        _is_better_hpo_row,
        canonical_config_content_hash,
    )

    rule = CONTRACT["tie_break_rule"]
    assert rule["primary"] == "selection_metric"
    assert rule["primary_direction"] == "max"

    # Primary: a strictly higher metric beats any tie-break material.
    leader = {"mean_best_metric": 0.95, "config_idx": 99, "config": {"top_k": 16}}
    low_idx = {"mean_best_metric": 0.9, "config_idx": 3, "config": {"top_k": 4}}
    high_idx = {"mean_best_metric": 0.9, "config_idx": 7, "config": {"top_k": 8}}
    assert _is_better_hpo_row(leader, low_idx, selection_metric="auroc") is True
    assert _is_better_hpo_row(low_idx, leader, selection_metric="auroc") is False

    # Secondary: on a metric tie the lower config_idx wins in both comparison
    # orders (input-order independence).
    assert rule["secondary"] == "config_idx"
    assert rule["secondary_order"] == "ascending"
    assert _is_better_hpo_row(low_idx, high_idx, selection_metric="auroc") is True
    assert _is_better_hpo_row(high_idx, low_idx, selection_metric="auroc") is False

    # Tertiary: on a metric and config_idx tie the lower canonical
    # config-content hash wins in both comparison orders.
    assert rule["tertiary"] == "canonical_config_content_sha256"
    assert rule["tertiary_order"] == "ascending"
    config_a = {"top_k": 4}
    config_b = {"top_k": 8}
    first_config, second_config = sorted(
        (config_a, config_b), key=canonical_config_content_hash
    )
    row_first = {"mean_best_metric": 0.9, "config_idx": 3, "config": first_config}
    row_second = {"mean_best_metric": 0.9, "config_idx": 3, "config": second_config}
    assert _is_better_hpo_row(row_first, row_second, selection_metric="auroc") is True
    assert _is_better_hpo_row(row_second, row_first, selection_metric="auroc") is False


def test_no_live_selection_carries_a_retained_rank_identity():
    # No supported feature path is SVD-bearing, so the production resolver must
    # classify every live catalog selection as rank-free and record no
    # retained-rank value.
    from config.line_graph_hpo import LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    from mi.importance.modular_pipeline import FEATURE_ALIGNMENT_FEATURE_ATTENTION
    from scripts.line_graph.line_graph_hpo_utils import (
        SVD_RANK_SEMANTICS_NONE,
        resolve_svd_rank_identity,
        resolve_svd_rank_semantics,
    )

    selections = [
        entry.modular_selection
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ]
    assert len(selections) == FROZEN_TOTAL_SELECTIONS
    assert {selection.feature_alignment for selection in selections} == {
        FEATURE_ALIGNMENT_FEATURE_ATTENTION
    }
    for selection in selections:
        assert resolve_svd_rank_semantics(selection) == SVD_RANK_SEMANTICS_NONE
        assert resolve_svd_rank_identity(selection, {}) == (
            SVD_RANK_SEMANTICS_NONE,
            None,
        )


def test_scalar_constants_are_frozen():
    assert CONTRACT["support_example_limit"] == FROZEN_SUPPORT_EXAMPLE_LIMIT
    assert CONTRACT["post_hpo_n_seeds"] == FROZEN_POST_HPO_N_SEEDS
    assert CONTRACT["residual_scale_init"] == FROZEN_RESIDUAL_SCALE_INIT
    # The live sources these mirror.
    assert LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT == FROZEN_SUPPORT_EXAMPLE_LIMIT
    assert LINE_GRAPH_POST_HPO_N_SEEDS == FROZEN_POST_HPO_N_SEEDS
    assert DEFAULT_RESIDUAL_SCALE_INIT == FROZEN_RESIDUAL_SCALE_INIT


def test_submodule_pin_map_matches_live_gitlinks():
    """Each recorded pin is checked against whichever record of it this tree holds.

    A checkout records the pins as superproject gitlinks, which read without initializing a
    single submodule.
    An archive carries no git metadata and no gitlinks, because a submodule is a pointer and a
    pointer carries no content into one, so there the pins are checked against the commit each
    fetched submodule sits on.
    """
    pin_map = _submodule_pin_map()
    repo_root = get_repo_root()

    # Field shape consumed by require_frozen_source_checkout.
    for entry in pin_map:
        assert set(entry) == {"path", "gitlink", "kind"}
        assert entry["kind"] in {SUBMODULE_KIND_CODE, SUBMODULE_KIND_SCIENTIFIC}

    assert len(pin_map) == EXPECTED_SUBMODULE_COUNT == 9
    code = [entry for entry in pin_map if entry["kind"] == SUBMODULE_KIND_CODE]
    scientific = [entry for entry in pin_map if entry["kind"] == SUBMODULE_KIND_SCIENTIFIC]
    assert len(code) == EXPECTED_CODE_SUBMODULE_COUNT == 9
    assert len(scientific) == EXPECTED_SCIENTIFIC_SUBMODULE_COUNT == 0

    # The kind matches the path-based classification, whatever shape the tree is.
    for entry in pin_map:
        assert entry["kind"] == classify_submodule_kind(entry["path"])

    if (repo_root / ".git").exists():
        # Each recorded gitlink equals the live superproject gitlink (needs no submodule init).
        for entry in pin_map:
            assert entry["gitlink"] == _git_gitlink_for_path(repo_root, entry["path"])

        # The whole map equals a fresh live resolution.
        assert pin_map == resolve_submodule_pin_map(repo_root)
        return

    if not any((repo_root / entry["path"] / ".git").exists() for entry in pin_map):
        pytest.skip(
            "This tree holds neither superproject git metadata nor a populated submodule, so "
            "nothing in it records the pinned commits; scripts/fetch_submodules.py places them."
        )

    # One submodule is populated, so every one of them must be, each at its recorded pin.
    for entry in pin_map:
        submodule_root = repo_root / entry["path"]
        assert (submodule_root / ".git").exists(), (
            f"Submodule {entry['path']!r} holds no git metadata while others do, so this tree "
            "is partly fetched."
        )
        completed = subprocess.run(
            ["git", "-C", str(submodule_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert completed.stdout.strip() == entry["gitlink"], (
            f"Submodule {entry['path']!r} is at {completed.stdout.strip()!r}, not at its "
            f"recorded pin {entry['gitlink']!r}."
        )


def test_official_interpbench_dependency_pins_match_its_lock_file():
    repo_root = get_repo_root()
    lock = tomllib.loads(
        (repo_root / "submodules" / "interpbench" / "poetry.lock").read_text(
            encoding="utf-8"
        )
    )
    locked_sources = {
        package["name"]: package["source"]
        for package in lock["package"]
        if package["name"] in {"acdc", "auto-circuit", "iit", "tracr"}
    }
    assert set(locked_sources) == {"acdc", "auto-circuit", "iit", "tracr"}

    pins = {entry["path"]: entry["gitlink"] for entry in _submodule_pin_map()}
    dependency_paths = {
        "acdc": "submodules/acdc",
        "auto-circuit": "submodules/auto-circuit",
        "iit": "submodules/iit",
        "tracr": "submodules/tracr",
    }
    for dependency_name, submodule_path in dependency_paths.items():
        assert pins[submodule_path] == locked_sources[dependency_name][
            "resolved_reference"
        ]
    expected_runtime_pins = {
        f"submodules/{dependency_name}": source["resolved_reference"]
        for dependency_name, source in locked_sources.items()
    }
    expected_runtime_pins["submodules/interpbench"] = pins[
        "submodules/interpbench"
    ]
    assert dict(OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS) == expected_runtime_pins

    gitmodules = configparser.ConfigParser(interpolation=None)
    gitmodules.read(repo_root / ".gitmodules", encoding="utf-8")
    for dependency_name, submodule_path in dependency_paths.items():
        section = f'submodule "{submodule_path}"'
        assert gitmodules[section]["path"] == submodule_path
        assert gitmodules[section]["url"] == locked_sources[dependency_name]["url"]


def test_spec_digests_match_live_committed_files():
    live_digests = compute_spec_digests(get_repo_root())
    assert set(CONTRACT["spec_digests"]) == set(SPEC_DIGEST_RELATIVE_PATHS)
    assert CONTRACT["spec_digests"] == live_digests
    for digest in CONTRACT["spec_digests"].values():
        assert isinstance(digest, str) and len(digest) == 64
        int(digest, 16)


def test_paper_16_eval_case_ids_match_committed_contract():
    live_case_ids = read_paper_16_eval_case_ids(get_repo_root())
    assert CONTRACT["paper_16_eval_case_ids"] == live_case_ids
    assert len(CONTRACT["paper_16_eval_case_ids"]) == FROZEN_PAPER_16_CASE_COUNT


def test_contract_is_non_circular():
    # The contract must carry no digest of itself and no top-level frozen commit SHA; those are
    # bound outside this file in the campaign launch contract at sign-off.
    present = FORBIDDEN_TOP_LEVEL_KEYS.intersection(CONTRACT)
    assert not present, f"Contract carries self-referential keys {sorted(present)}."


def test_structural_split_is_internally_consistent():
    # Data-free consistency of the recorded folds: the counts agree, the fold membership keys are
    # 0..9, the folds partition the train/CV pool, and the sealed test set relates to paper_16 as
    # documented (17 sealed ids, paper_16 drops case id 39).
    structural_split = _structural_split()
    assert structural_split["n_folds"] == FROZEN_N_FOLDS
    assert structural_split["train_cv_case_count"] == FROZEN_TRAIN_CV_CASE_COUNT
    assert (
        structural_split["leakage_excluded_case_count"]
        == FROZEN_LEAKAGE_EXCLUDED_CASE_COUNT
    )

    train_cv_case_ids = structural_split["train_cv_case_ids"]
    sealed_test_case_ids = structural_split["sealed_structural_test_case_ids"]
    assert len(train_cv_case_ids) == FROZEN_TRAIN_CV_CASE_COUNT
    assert len(sealed_test_case_ids) == FROZEN_SEALED_STRUCTURAL_TEST_COUNT
    assert train_cv_case_ids == sorted_case_ids(train_cv_case_ids)
    assert sealed_test_case_ids == sorted_case_ids(sealed_test_case_ids)
    assert set(train_cv_case_ids).isdisjoint(sealed_test_case_ids)

    fold_membership = structural_split["fold_membership"]
    assert set(fold_membership) == {str(index) for index in range(FROZEN_N_FOLDS)}
    fold_members = [
        case_id
        for index in range(FROZEN_N_FOLDS)
        for case_id in fold_membership[str(index)]
    ]
    # Folds partition the train/CV pool exactly: no case is dropped, duplicated, or shared.
    assert len(fold_members) == FROZEN_TRAIN_CV_CASE_COUNT
    assert set(fold_members) == set(train_cv_case_ids)
    for index in range(FROZEN_N_FOLDS):
        fold = fold_membership[str(index)]
        assert fold == sorted_case_ids(fold)

    # The paper_16 eval inventory is the sealed structural test set minus exactly case id 39.
    paper_16 = set(CONTRACT["paper_16_eval_case_ids"])
    sealed = set(sealed_test_case_ids)
    assert paper_16 < sealed
    assert sealed - paper_16 == {FROZEN_PAPER_16_DROPPED_CASE_ID}


# --------------------------------------------------------------------------------------------
# Cluster-only assertion (skipped when the staged case bank is unavailable).
# --------------------------------------------------------------------------------------------


def test_structural_split_matches_live_resolution():
    if not _staged_case_bank_available():
        pytest.skip(
            "Staged InterpBench case bank is unavailable under the data root; skipping the "
            "cluster-only fold re-resolution."
        )
    structural_split = _structural_split()
    live = resolve_structural_split()
    assert live["n_folds"] == structural_split["n_folds"]
    assert live["train_cv_case_count"] == structural_split["train_cv_case_count"]
    assert (
        live["leakage_excluded_case_count"]
        == structural_split["leakage_excluded_case_count"]
    )
    assert live["train_cv_case_ids"] == structural_split["train_cv_case_ids"]
    assert (
        live["sealed_structural_test_case_ids"]
        == structural_split["sealed_structural_test_case_ids"]
    )
    assert live["fold_membership"] == structural_split["fold_membership"]
    # Full-object equality as the final catch-all.
    assert live == structural_split
