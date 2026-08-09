"""Plan definition for the retraining and held-out evaluation that follow the search."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from config.line_graph_hpo import enumerate_line_graph_log_hpo_configs
from config.line_graph_log_study import (
    load_log_study_manifest,
    stable_json_sha256,
)
from scripts.line_graph.line_graph_grid_search import (
    line_graph_hpo_fold_result_matches_contract,
)
from scripts.line_graph.launch_log_hpo import (
    COMPONENT_DIRGNN_GCN_ARM_NAMES,
    COMPONENT_DIRGNN_GCN_CAMPAIGN,
    resolve_log_hpo_campaign,
)
from scripts.line_graph.utils import (
    build_source_checkout_provenance,
    canonical_source_checkout_binding,
)

SCHEMA_VERSION = 1
PLAN_MODE = "log_post_hpo"
PLAN_FILENAME = "post_hpo_plan.json"
POST_HPO_COMPONENT_ARM_INDICES = tuple(
    index
    for index, arm in enumerate(
        load_log_study_manifest(hpo_profile="full").arms
    )
    if arm.promotion_eligible
)
EXPECTED_POST_HPO_ARM_COUNT = len(POST_HPO_COMPONENT_ARM_INDICES)
EXPECTED_POST_HPO_SEED_COUNT = 5
EXPECTED_CHECKPOINT_COUNT = (
    EXPECTED_POST_HPO_ARM_COUNT * EXPECTED_POST_HPO_SEED_COUNT
)
EXPECTED_EVALUATION_COUNT = EXPECTED_CHECKPOINT_COUNT * 16
HPO_CAMPAIGN_EVIDENCE_KIND = "campaign_completion"
HPO_FINALIZED_ARMS_EVIDENCE_KIND = "finalized_arms"
HPO_DIRECT_SELECTION_EVIDENCE_KIND = "direct_arm_selections"
PROMOTION_SUMMARY_FIELDS = frozenset(
    {
        "schema_version",
        "status",
        "task_index",
        "arm_name",
        "backend",
        "seed",
        "selected_config_idx",
        "selected_common_step",
        "promotion_metadata",
        "checkpoint_path",
        "checkpoint_sha256",
    }
)
PAPER_16_CASE_IDS = (
    "3",
    "4",
    "8",
    "11",
    "13",
    "18",
    "19",
    "20",
    "21",
    "26",
    "29",
    "33",
    "34",
    "35",
    "36",
    "37",
)
_HPO_COMPLETION_FIELDS = {
    "schema_version",
    "status",
    "science",
    "runtime_environment_identity",
    "row_count",
    "fold_execution_count",
    "selection_scope",
    "winner_count",
    "successful_config_count",
    "failed_config_count",
    "winners",
}
_HPO_WINNER_FIELDS = {
    "arm_name",
    "arm_sha256",
    "backend",
    "config_idx",
    "selected_common_step",
    "mean_best_metric",
    "config",
    "summary_path",
    "summary_file_sha256",
    "best_config_path",
    "best_config_file_sha256",
    "successful_config_count",
    "failed_config_count",
    "failed_configs",
}
_HPO_SUMMARY_FIELDS = {
    "backend",
    "search_profile",
    "selection_metric",
    "selection_metric_contract_ok",
    "n_configs",
    "n_expected_configs",
    "n_missing_configs",
    "successful_config_count",
    "failed_config_count",
    "incomplete_config_count",
    "observed_config_indices",
    "failed_config_indices",
    "incomplete_config_indices",
    "cuda_oom_failed_config_indices",
    "attempted_config_indices",
    "missing_config_indices",
    "expected_n_seeds",
    "all_configs_complete",
    "all_configs_terminal",
    "campaign_is_complete",
    "selection_is_complete",
    "results",
    "best_config",
    "failed_configs",
    "failed_result_count",
    "failed_results",
}
_DIRECT_SELECTION_ROW_FIELDS = (
    "alignment_input_dim",
    "component_edge_pipeline_contract",
    "feature_attention_contract",
    "feature_attention_max_batch_size",
    "feature_attention_num_heads",
    "feature_attention_num_layers",
    "feature_attention_role_dim",
    "feature_bank_identity",
    "full_case_bank_ids",
    "graph_connectivity",
    "is_graph_agnostic_control",
    "modular_selection",
    "protocol",
    "source_checkout",
    "support_example_limit",
    "svd_processing",
    "svd_rank_semantics",
    "svd_rank_value",
    "test_case_ids",
    "train_case_ids",
    "trainval_case_ids",
    "val_case_ids",
    "validation_example_count",
)


class LogPostHPOContractError(ValueError):
    """Raised when the experiment-facing post-HPO contract is inconsistent."""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    payload: dict[str, object] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"Duplicate JSON key {key!r}.")
        payload[key] = value
    return payload


def load_json_mapping(path: str | Path, *, surface: str) -> dict[str, object]:
    """Load one duplicate-key-free JSON object."""
    resolved = Path(path)
    try:
        payload = json.loads(
            resolved.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LogPostHPOContractError(
            f"{surface} is not readable JSON: {resolved}."
        ) from exc
    except ValueError as exc:
        raise LogPostHPOContractError(str(exc)) from exc
    if not isinstance(payload, Mapping):
        raise LogPostHPOContractError(f"{surface} must be a JSON object.")
    return dict(payload)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(value: object, *, surface: str) -> str:
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[0-9a-f]{64}", value) is None
    ):
        raise LogPostHPOContractError(f"{surface} must be a lowercase SHA-256.")
    return value


def _mapping(value: object, *, surface: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise LogPostHPOContractError(f"{surface} must be a JSON object.")
    return dict(value)


def _sequence(value: object, *, surface: str) -> list[object]:
    if not isinstance(value, list):
        raise LogPostHPOContractError(f"{surface} must be a JSON array.")
    return list(value)


def _integer(
    value: object,
    *,
    surface: str,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LogPostHPOContractError(f"{surface} must be an integer.")
    if minimum is not None and value < minimum:
        raise LogPostHPOContractError(f"{surface} must be at least {minimum}.")
    return value


def _clean_source_checkout(
    value: object,
    *,
    surface: str,
) -> dict[str, object]:
    source = _mapping(value, surface=surface)
    git = _mapping(source.get("git"), surface=f"{surface} Git identity")
    source_tree = _mapping(
        source.get("source_tree_digest"),
        surface=f"{surface} source-tree identity",
    )
    commit = git.get("commit")
    if (
        git.get("available") is not True
        or git.get("dirty") is not False
        or not isinstance(commit, str)
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or source_tree.get("algorithm") != "sha256"
    ):
        raise LogPostHPOContractError(
            f"{surface} must identify one clean committed source tree."
        )
    _sha256(
        source_tree.get("sha256"),
        surface=f"{surface} source-tree digest",
    )
    return source


def _current_consumer_source_checkout() -> dict[str, object]:
    return _clean_source_checkout(
        canonical_source_checkout_binding(
            build_source_checkout_provenance(repo_root())
        ),
        surface="Post-HPO consumer source checkout",
    )


def canonical_paper_16_case_ids() -> tuple[str, ...]:
    """Return the exact official held-out inventory."""
    path = repo_root() / "config" / "interpbench_eval_contracts.json"
    payload = load_json_mapping(path, surface="InterpBench evaluation contracts")
    contracts = _sequence(payload.get("contracts"), surface="Evaluation contracts")
    matches = [
        _mapping(row, surface="paper_16 evaluation contract")
        for row in contracts
        if isinstance(row, Mapping) and row.get("name") == "paper_16"
    ]
    if len(matches) != 1:
        raise LogPostHPOContractError(
            "The evaluation registry must contain exactly one paper_16 contract."
        )
    case_ids = tuple(
        str(case_id)
        for case_id in _sequence(
            matches[0].get("case_ids"),
            surface="paper_16 case IDs",
        )
    )
    if case_ids != PAPER_16_CASE_IDS:
        raise LogPostHPOContractError(
            "The official LoG held-out inventory must remain exactly paper_16."
        )
    return case_ids


def canonical_post_hpo_seeds() -> tuple[int, ...]:
    """Return the five promotion seeds from the canonical study manifest."""
    manifest = load_log_study_manifest()
    seeds = tuple(manifest.post_hpo_seeds)
    if seeds != tuple(range(EXPECTED_POST_HPO_SEED_COUNT)):
        raise LogPostHPOContractError(
            "The canonical LoG protocol must use post-HPO seeds 0 through 4."
        )
    return seeds


def _canonical_profile(name: str) -> dict[str, object]:
    try:
        manifest = load_log_study_manifest(hpo_profile=name)
    except (OSError, TypeError, ValueError) as exc:
        raise LogPostHPOContractError(
            f"Unknown or invalid LoG HPO profile {name!r}."
        ) from exc
    indices = {
        backend: list(manifest.selected_config_indices(backend))
        for backend in ("dagformer", "dirgnn")
    }
    if any(
        len(values) != manifest.rows_per_arm
        or values != sorted(values)
        or len(values) != len(set(values))
        for values in indices.values()
    ):
        raise LogPostHPOContractError(
            f"LoG HPO profile {name!r} has invalid full-grid indices."
        )
    arms = tuple(
        {
            "name": arm.name,
            "grid": arm.grid,
            "operator": arm.operator,
            "promotion_eligible": arm.promotion_eligible,
            "modular_selection": arm.modular_selection.to_dict(),
            "arm_sha256": arm.row_sha256,
        }
        for arm in manifest.arms
    )
    if len(arms) != len(manifest.arms) or len(
        {str(arm["name"]) for arm in arms}
    ) != len(arms):
        raise LogPostHPOContractError(
            "The LoG manifest must contain a unique arm catalog."
        )
    eligible_positions = tuple(
        index
        for index, arm in enumerate(manifest.arms)
        if arm.promotion_eligible
    )
    eligible_arms = tuple(arms[index] for index in eligible_positions)
    return {
        "name": name,
        "rows_per_arm": manifest.rows_per_arm,
        "fold_count": manifest.fold_count,
        "selected_config_indices_by_backend": indices,
        "arms": list(arms),
        "promotion_eligible_arms": list(eligible_arms),
        "post_hpo_seeds": list(manifest.post_hpo_seeds),
        "manifest_binding": manifest.binding(),
        "freeze_binding": manifest.freeze_binding(),
        "resolved_data_contract": manifest.resolved_data_contract(),
        "operator_contract_sha256_by_arm": {
            arm.name: stable_json_sha256(manifest.operator_contract(arm))
            for arm in manifest.promotion_eligible_arms
        },
    }


def _finalized_summary_contract(
    *,
    profile: Mapping[str, object],
    arm: Mapping[str, object],
) -> tuple[str, list[int]]:
    """Return the exact producer-owned finalized-summary row contract."""
    arm_name = str(arm["name"])
    if arm_name not in COMPONENT_DIRGNN_GCN_ARM_NAMES:
        allowed = _mapping(
            profile.get("selected_config_indices_by_backend"),
            surface="HPO profile indices",
        )
        return "full", list(allowed[str(arm["grid"])])
    if profile.get("name") != "screening":
        raise LogPostHPOContractError(
            "Component DirGNN GCN summaries require the screening profile."
        )
    try:
        campaign_arms, campaign_indices = resolve_log_hpo_campaign(
            load_log_study_manifest(hpo_profile="screening"),
            COMPONENT_DIRGNN_GCN_CAMPAIGN,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise LogPostHPOContractError(
            "Component DirGNN GCN summary admission differs from its HPO campaign."
        ) from exc
    campaign_arm = next(
        (candidate for candidate in campaign_arms if candidate.name == arm_name),
        None,
    )
    if (
        campaign_arm is None
        or campaign_arm.grid != arm.get("grid")
        or campaign_arm.operator != arm.get("operator")
        or campaign_arm.row_sha256 != arm.get("arm_sha256")
    ):
        raise LogPostHPOContractError(
            "Component DirGNN GCN summary differs from its reviewed arm binding."
        )
    return "screening", list(campaign_indices[arm_name])


def _summary_contract_for_evidence(
    *,
    evidence: Mapping[str, object],
    profile: Mapping[str, object],
    arm: Mapping[str, object],
) -> tuple[str, list[int]]:
    binding = _mapping(
        evidence.get("evidence_binding"),
        surface="HPO evidence binding",
    )
    if binding.get("kind") == HPO_FINALIZED_ARMS_EVIDENCE_KIND:
        return _finalized_summary_contract(profile=profile, arm=arm)
    allowed = _mapping(
        profile.get("selected_config_indices_by_backend"),
        surface="HPO profile indices",
    )
    return "full", list(allowed[str(arm["grid"])])


def _config_matches_profile(
    value: Mapping[str, object],
    *,
    arm: Mapping[str, object],
    config_idx: int,
    manifest_binding: Mapping[str, object],
    producer_bound_projection: bool = False,
) -> bool:
    """Match a config while retaining source-bound producer digests."""
    try:
        expected = dict(
            enumerate_line_graph_log_hpo_configs(str(arm["name"]))[config_idx]
        )
    except (IndexError, KeyError, TypeError, ValueError):
        return False
    observed = dict(value)
    observed_manifest_sha256 = observed.get("log_study_manifest_sha256")
    expected_manifest_sha256 = expected.get("log_study_manifest_sha256")
    if (
        not isinstance(observed_manifest_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", observed_manifest_sha256) is None
        or observed_manifest_sha256 != manifest_binding.get("manifest_sha256")
        or not isinstance(expected_manifest_sha256, str)
    ):
        return False
    observed["log_study_manifest_sha256"] = expected_manifest_sha256
    if (
        producer_bound_projection
        and arm.get("operator") == "dagformer_candidate_a"
    ):
        observed_projection_sha256 = observed.get(
            "log_study_projection_manifest_sha256"
        )
        expected_projection_sha256 = expected.get(
            "log_study_projection_manifest_sha256"
        )
        if (
            not isinstance(observed_projection_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", observed_projection_sha256)
            is None
            or not isinstance(expected_projection_sha256, str)
        ):
            return False
        observed["log_study_projection_manifest_sha256"] = (
            expected_projection_sha256
        )
    return observed == expected


def _validate_runtime_data_identity(
    value: object,
    *,
    profile_name: str,
) -> None:
    """Validate a producer-recorded runtime identity against stable science."""
    try:
        load_log_study_manifest(
            hpo_profile=profile_name
        ).validate_runtime_data_identity(value)
    except (OSError, TypeError, ValueError) as exc:
        raise LogPostHPOContractError(
            "HPO runtime data differs from the selected profile."
        ) from exc


def _embedded_row_science_bindings(
    row: Mapping[str, object],
    *,
    arm: Mapping[str, object],
    profile: Mapping[str, object],
    source_checkout: Mapping[str, object],
    expected_manifest: Mapping[str, object] | None = None,
    expected_freeze: Mapping[str, object] | None = None,
    producer_bound_projection: bool = False,
) -> tuple[dict[str, object], dict[str, object]]:
    """Project and authenticate one summary row's embedded provenance."""
    surface = f"HPO result for {arm['name']!r}"
    config_idx = _integer(
        row.get("config_idx"),
        surface=f"{surface} config index",
        minimum=0,
    )
    config = _mapping(row.get("config"), surface=f"{surface} config")
    protocol = _mapping(row.get("protocol"), surface=f"{surface} protocol")
    log_study = _mapping(
        protocol.get("log_study"),
        surface=f"{surface} LoG study contract",
    )
    manifest = _mapping(
        log_study.get("manifest"),
        surface=f"{surface} manifest binding",
    )
    arm_binding = _mapping(
        log_study.get("arm"),
        surface=f"{surface} arm binding",
    )
    freeze = _mapping(
        log_study.get("freeze"),
        surface=f"{surface} freeze binding",
    )
    operator_contract = _mapping(
        log_study.get("operator_contract"),
        surface=f"{surface} operator contract",
    )
    canonical_manifest = _mapping(
        profile.get("manifest_binding"),
        surface="Canonical profile manifest",
    )
    canonical_freeze = _mapping(
        profile.get("freeze_binding"),
        surface="Canonical profile freeze",
    )
    manifest_fields = frozenset(
        {
            "manifest_id",
            "schema_version",
            "path",
            "manifest_sha256",
            "hpo_profile",
        }
    )
    arm_fields = manifest_fields | {
        "arm_name",
        "arm_sha256",
        "operator_contract_sha256",
    }
    profile_binding = _mapping(
        manifest.get("hpo_profile"),
        surface=f"{surface} HPO profile binding",
    )
    manifest_sha256 = _sha256(
        manifest.get("manifest_sha256"),
        surface=f"{surface} manifest digest",
    )
    _sha256(
        freeze.get("sha256"),
        surface=f"{surface} freeze digest",
    )
    operator_sha256_by_arm = _mapping(
        profile.get("operator_contract_sha256_by_arm"),
        surface="Canonical operator identities",
    )
    canonical_operator_sha256 = _sha256(
        operator_sha256_by_arm.get(str(arm["name"])),
        surface=f"Canonical operator digest for {arm['name']}",
    )
    feature_bank_identity = _mapping(
        row.get("feature_bank_identity"),
        surface=f"{surface} runtime data identity",
    )
    protocol_feature_bank_identity = _mapping(
        protocol.get("feature_bank_identity"),
        surface=f"{surface} protocol runtime data identity",
    )
    config_operator_sha256 = config.get(
        "log_study_operator_contract_sha256"
    )
    if (
        set(manifest) != manifest_fields
        or set(arm_binding) != arm_fields
        or set(freeze) != {"path", "schema_version", "sha256"}
        or manifest.get("manifest_id") != canonical_manifest.get("manifest_id")
        or manifest.get("schema_version")
        != canonical_manifest.get("schema_version")
        or manifest.get("path") != canonical_manifest.get("path")
        or profile_binding != canonical_manifest.get("hpo_profile")
        or arm_binding
        != {
            **manifest,
            "arm_name": arm["name"],
            "arm_sha256": arm["arm_sha256"],
            "operator_contract_sha256": canonical_operator_sha256,
        }
        or freeze.get("path") != canonical_freeze.get("path")
        or freeze.get("schema_version") != canonical_freeze.get("schema_version")
        or stable_json_sha256(operator_contract) != canonical_operator_sha256
        or protocol.get("log_study_sha256") != stable_json_sha256(log_study)
        or protocol.get("source_checkout") != source_checkout
        or row.get("source_checkout") != source_checkout
        or protocol_feature_bank_identity != feature_bank_identity
        or not _config_matches_profile(
            config,
            arm=arm,
            config_idx=config_idx,
            manifest_binding=manifest,
            producer_bound_projection=producer_bound_projection,
        )
        or config.get("log_study_arm_name") != arm["name"]
        or config.get("log_study_arm_sha256") != arm["arm_sha256"]
        or config_operator_sha256 != canonical_operator_sha256
        or manifest_sha256 != config.get("log_study_manifest_sha256")
        or (expected_manifest is not None and manifest != expected_manifest)
        or (expected_freeze is not None and freeze != expected_freeze)
    ):
        raise LogPostHPOContractError(
            f"{surface} changed its embedded scientific provenance."
        )
    if arm.get("operator") == "dagformer_candidate_a":
        if (
            log_study.get("projection_manifest_sha256")
            != config.get("log_study_projection_manifest_sha256")
            or log_study.get("dagformer_tau") != config.get("dagformer_tau")
        ):
            raise LogPostHPOContractError(
                f"{surface} changed its DAGformer operator provenance."
            )
    elif arm.get("operator") == "quadratic":
        if (
            "projection_manifest_sha256" in log_study
            or "dagformer_tau" in log_study
            or "log_study_projection_manifest_sha256" in config
            or "dagformer_tau" in config
        ):
            raise LogPostHPOContractError(
                f"{surface} carries factorized provenance for quadratic DAGformer."
            )
    elif (
        "projection_manifest_sha256" in log_study
        or "dagformer_tau" in log_study
    ):
        raise LogPostHPOContractError(
            f"{surface} carries DAGformer provenance for a non-DAGformer arm."
        )
    _validate_runtime_data_identity(
        feature_bank_identity,
        profile_name=str(profile["name"]),
    )
    return manifest, freeze


def _completion_profile_name(completion: Mapping[str, object]) -> str:
    science = _mapping(completion.get("science"), surface="HPO completion science")
    manifest = _mapping(
        science.get("manifest"),
        surface="HPO completion manifest",
    )
    profile = _mapping(
        manifest.get("hpo_profile"),
        surface="HPO completion profile",
    )
    name = profile.get("name")
    if name not in {"full", "screening"}:
        raise LogPostHPOContractError(
            "HPO completion must identify the full or screening profile."
        )
    return str(name)


def _failed_config_indices(
    value: object,
    *,
    surface: str,
) -> tuple[list[dict[str, object]], list[int]]:
    failed_configs = [
        _mapping(item, surface=surface)
        for item in _sequence(value, surface=surface)
    ]
    indices: list[int] = []
    for item in failed_configs:
        config_idx = _integer(
            item.get("config_idx"),
            surface=f"{surface} config index",
            minimum=0,
        )
        folds = _sequence(item.get("folds"), surface=f"{surface} folds")
        if not folds:
            raise LogPostHPOContractError(
                f"{surface} must identify at least one failed fold."
            )
        fold_keys: list[tuple[int, str, str]] = []
        for raw_fold in folds:
            fold = _mapping(raw_fold, surface=f"{surface} fold")
            if set(fold) != {
                "fold_index",
                "error_type",
                "error",
                "is_cuda_oom",
            }:
                raise LogPostHPOContractError(
                    f"{surface} has a noncanonical failed-fold record."
                )
            raw_fold_index = fold.get("fold_index")
            fold_index = (
                None
                if raw_fold_index is None
                else _integer(
                    raw_fold_index,
                    surface=f"{surface} fold index",
                    minimum=0,
                )
            )
            if (
                not isinstance(fold.get("error_type"), str)
                or not fold["error_type"]
                or not isinstance(fold.get("error"), str)
                or not fold["error"]
                or type(fold.get("is_cuda_oom")) is not bool
            ):
                raise LogPostHPOContractError(
                    f"{surface} has an invalid failed-fold record."
                )
            fold_keys.append(
                (
                    -1 if fold_index is None else fold_index,
                    str(fold["error_type"]),
                    str(fold["error"]),
                )
            )
        if fold_keys != sorted(set(fold_keys)):
            raise LogPostHPOContractError(
                f"{surface} has duplicate or unordered failed folds."
            )
        indices.append(config_idx)
    if indices != sorted(set(indices)):
        raise LogPostHPOContractError(
            f"{surface} has duplicate or unordered failed configurations."
        )
    return failed_configs, indices


def _normalize_completion_winner(
    value: object,
    *,
    arm: Mapping[str, object],
    allowed_indices: Sequence[int],
    manifest_binding: Mapping[str, object],
) -> dict[str, object]:
    winner = _mapping(value, surface=f"HPO winner for {arm['name']}")
    if set(winner) != _HPO_WINNER_FIELDS:
        raise LogPostHPOContractError(
            f"HPO winner for {arm['name']!r} has a noncanonical field set."
        )
    config = _mapping(winner.get("config"), surface="HPO winner config")
    config_idx = _integer(
        winner.get("config_idx"),
        surface="HPO winner config index",
        minimum=0,
    )
    selected_common_step = _integer(
        winner.get("selected_common_step"),
        surface="HPO winner selected_common_step",
        minimum=1,
    )
    metric = winner.get("mean_best_metric")
    summary_path = winner.get("summary_path")
    best_config_path = winner.get("best_config_path")
    successful_config_count = _integer(
        winner.get("successful_config_count"),
        surface=f"HPO successful-config count for {arm['name']}",
        minimum=1,
    )
    failed_config_count = _integer(
        winner.get("failed_config_count"),
        surface=f"HPO failed-config count for {arm['name']}",
        minimum=0,
    )
    failed_configs, failed_indices = _failed_config_indices(
        winner.get("failed_configs"),
        surface=f"HPO failed configurations for {arm['name']}",
    )
    if (
        winner.get("arm_name") != arm["name"]
        or winner.get("arm_sha256") != arm["arm_sha256"]
        or winner.get("backend") != arm["grid"]
        or config_idx not in allowed_indices
        or isinstance(metric, bool)
        or not isinstance(metric, (int, float))
        or not math.isfinite(float(metric))
        or config.get("log_study_arm_name") != arm["name"]
        or not isinstance(summary_path, str)
        or not summary_path
        or not Path(summary_path).is_absolute()
        or not isinstance(best_config_path, str)
        or not best_config_path
        or not Path(best_config_path).is_absolute()
        or successful_config_count + failed_config_count != len(allowed_indices)
        or failed_config_count != len(failed_configs)
        or config_idx in failed_indices
    ):
        raise LogPostHPOContractError(
            f"HPO winner for {arm['name']!r} is inconsistent with its arm."
        )
    if not _config_matches_profile(
        config,
        arm=arm,
        config_idx=config_idx,
        manifest_binding=manifest_binding,
    ):
        raise LogPostHPOContractError(
            f"HPO winner for {arm['name']!r} does not match config {config_idx}."
        )
    summary_digest = _sha256(
        winner.get("summary_file_sha256"),
        surface=f"HPO summary digest for {arm['name']}",
    )
    best_config_digest = _sha256(
        winner.get("best_config_file_sha256"),
        surface=f"HPO best-config digest for {arm['name']}",
    )
    try:
        observed_summary_digest = _sha256_file(Path(summary_path))
        observed_best_config_digest = _sha256_file(Path(best_config_path))
    except OSError as exc:
        raise LogPostHPOContractError(
            f"HPO winner artifacts for {arm['name']!r} are unreadable."
        ) from exc
    if (
        observed_summary_digest != summary_digest
        or observed_best_config_digest != best_config_digest
    ):
        raise LogPostHPOContractError(
            f"HPO winner artifacts for {arm['name']!r} changed after completion."
        )
    return {
        **winner,
        "config": config,
        "config_idx": config_idx,
        "selected_common_step": selected_common_step,
        "mean_best_metric": float(metric),
        "summary_path": summary_path,
        "summary_file_sha256": summary_digest,
        "best_config_path": best_config_path,
        "best_config_file_sha256": best_config_digest,
        "successful_config_count": successful_config_count,
        "failed_config_count": failed_config_count,
        "failed_configs": failed_configs,
    }


def load_hpo_completion_evidence(path: str | Path) -> dict[str, object]:
    """Load one completed HPO campaign and select its trained component arms."""
    completion_path = Path(path).expanduser().resolve(strict=True)
    completion = load_json_mapping(
        completion_path,
        surface="LoG HPO completion",
    )
    if set(completion) != _HPO_COMPLETION_FIELDS:
        raise LogPostHPOContractError(
            "LoG HPO completion has a noncanonical field set."
        )
    profile_name = _completion_profile_name(completion)
    profile = _canonical_profile(profile_name)
    science = _mapping(completion.get("science"), surface="HPO completion science")
    source_checkout = _clean_source_checkout(
        science.get("source_checkout"),
        surface="HPO producer source checkout",
    )
    _mapping(
        completion.get("runtime_environment_identity"),
        surface="HPO runtime environment identity",
    )
    raw_winners = [
        _mapping(item, surface="HPO winner")
        for item in _sequence(completion.get("winners"), surface="HPO winners")
    ]
    component_arms = list(profile["promotion_eligible_arms"])
    component_names = [str(arm["name"]) for arm in component_arms]
    winner_names = [str(winner.get("arm_name")) for winner in raw_winners]
    if winner_names != component_names:
        raise LogPostHPOContractError(
            "HPO completion must expose the exact promotion-eligible winners."
        )
    declared_arm_count = len(raw_winners)
    successful_config_count = _integer(
        completion.get("successful_config_count"),
        surface="HPO successful-config count",
        minimum=declared_arm_count,
    )
    failed_config_count = _integer(
        completion.get("failed_config_count"),
        surface="HPO failed-config count",
        minimum=0,
    )
    if (
        type(completion.get("schema_version")) is not int
        or completion.get("schema_version") != SCHEMA_VERSION
        or completion.get("status") != "passed"
        or set(science)
        != {"source_checkout", "manifest", "freeze", "data_contract"}
        or science.get("manifest") != profile["manifest_binding"]
        or science.get("freeze") != profile["freeze_binding"]
        or science.get("data_contract") != profile["resolved_data_contract"]
        or completion.get("selection_scope") != "per_arm"
        or completion.get("row_count")
        != declared_arm_count * int(profile["rows_per_arm"])
        or completion.get("fold_execution_count")
        != declared_arm_count
        * int(profile["rows_per_arm"])
        * int(profile["fold_count"])
        or completion.get("winner_count") != declared_arm_count
        or successful_config_count + failed_config_count
        != declared_arm_count * int(profile["rows_per_arm"])
    ):
        raise LogPostHPOContractError(
            "LoG HPO completion is incomplete for its named profile."
        )
    raw_counts: list[tuple[int, int]] = []
    for raw_winner, arm in zip(
        raw_winners,
        component_arms,
        strict=True,
    ):
        if (
            set(raw_winner) != _HPO_WINNER_FIELDS
            or raw_winner.get("arm_name") != arm["name"]
            or raw_winner.get("arm_sha256") != arm["arm_sha256"]
            or raw_winner.get("backend") != arm["grid"]
        ):
            raise LogPostHPOContractError(
                "HPO completion winner identity differs from its manifest arm."
            )
        successful = _integer(
            raw_winner.get("successful_config_count"),
            surface=f"HPO winner {arm['name']} successful-config count",
            minimum=1,
        )
        failed = _integer(
            raw_winner.get("failed_config_count"),
            surface=f"HPO winner {arm['name']} failed-config count",
            minimum=0,
        )
        if successful + failed != int(profile["rows_per_arm"]):
            raise LogPostHPOContractError(
                f"HPO completion winner counts are incomplete for {arm['name']!r}."
            )
        raw_counts.append((successful, failed))
    if (
        sum(successful for successful, _failed in raw_counts)
        != successful_config_count
        or sum(failed for _successful, failed in raw_counts)
        != failed_config_count
    ):
        raise LogPostHPOContractError(
            "LoG HPO completion success and failure counts disagree with its arms."
        )
    allowed = _mapping(
        profile["selected_config_indices_by_backend"],
        surface="HPO profile indices",
    )
    winners = [
        _normalize_completion_winner(
            raw_winner,
            arm=arm,
            allowed_indices=list(allowed[str(arm["grid"])]),
            manifest_binding=_mapping(
                science["manifest"],
                surface="HPO completion manifest",
            ),
        )
        for raw_winner, arm in zip(
            raw_winners,
            component_arms,
            strict=True,
        )
    ]
    if len({str(winner["summary_path"]) for winner in winners}) != len(winners):
        raise LogPostHPOContractError(
            "HPO completion must reference one distinct summary per arm."
        )
    if len(
        {str(winner["best_config_path"]) for winner in winners}
    ) != len(winners):
        raise LogPostHPOContractError(
            "HPO completion must reference one distinct best config per arm."
        )
    data_contract = _mapping(
        science["data_contract"],
        surface="HPO data contract",
    )
    runtime_data = _mapping(
        data_contract.get("runtime_data"),
        surface="HPO runtime data",
    )
    return {
        "hpo_profile": profile_name,
        "rows_per_arm": profile["rows_per_arm"],
        "fold_count": profile["fold_count"],
        "selected_config_indices_by_backend": allowed,
        "arms": component_arms,
        "winners": winners,
        "runtime_data": dict(runtime_data),
        "producer_source_checkout": source_checkout,
        "manifest_binding": dict(science["manifest"]),
        "freeze_binding": dict(science["freeze"]),
        "resolved_data_contract": dict(science["data_contract"]),
        "evidence_binding": {
            "kind": HPO_CAMPAIGN_EVIDENCE_KIND,
            "completion_path": str(completion_path),
            "completion_file_sha256": _sha256_file(completion_path),
        },
    }


def _finalized_arm_winner(
    summary_path: Path,
    *,
    profile: Mapping[str, object],
) -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
]:
    if summary_path.name != "summary.json":
        raise LogPostHPOContractError(
            "A finalized HPO arm must use its canonical summary.json path."
        )
    summary = load_json_mapping(summary_path, surface="Finalized HPO arm summary")
    if set(summary) != _HPO_SUMMARY_FIELDS:
        raise LogPostHPOContractError(
            "Finalized HPO arm summary has a noncanonical field set."
        )
    best = _mapping(
        summary.get("best_config"),
        surface="Finalized HPO best configuration",
    )
    source_checkout = _clean_source_checkout(
        best.get("source_checkout"),
        surface="Finalized HPO producer source checkout",
    )
    config = _mapping(
        best.get("config"),
        surface="Finalized HPO selected configuration",
    )
    arm_name = config.get("log_study_arm_name")
    arms = [
        _mapping(arm, surface="LoG arm")
        for arm in _sequence(
            profile.get("promotion_eligible_arms"),
            surface="Promotion-eligible LoG arms",
        )
        if isinstance(arm, Mapping) and arm.get("name") == arm_name
    ]
    if len(arms) != 1:
        raise LogPostHPOContractError(
            "Finalized HPO summary does not identify one promotion-eligible "
            "component LoG arm."
        )
    arm = arms[0]
    manifest_binding, freeze_binding = _embedded_row_science_bindings(
        best,
        arm=arm,
        profile=profile,
        source_checkout=source_checkout,
    )
    best_config_path = summary_path.with_name("best_config.json")
    _summary_profile, allowed_indices = _finalized_summary_contract(
        profile=profile,
        arm=arm,
    )
    winner = _normalize_completion_winner(
        {
            "arm_name": arm["name"],
            "arm_sha256": arm["arm_sha256"],
            "backend": arm["grid"],
            "config_idx": best.get("config_idx"),
            "selected_common_step": best.get("selected_common_step"),
            "mean_best_metric": best.get("mean_best_metric"),
            "config": config,
            "summary_path": str(summary_path),
            "summary_file_sha256": _sha256_file(summary_path),
            "best_config_path": str(best_config_path),
            "best_config_file_sha256": _sha256_file(best_config_path),
            "successful_config_count": summary.get(
                "successful_config_count"
            ),
            "failed_config_count": summary.get("failed_config_count"),
            "failed_configs": summary.get("failed_configs"),
        },
        arm=arm,
        allowed_indices=allowed_indices,
        manifest_binding=manifest_binding,
    )
    return arm, winner, manifest_binding, freeze_binding, source_checkout


def load_hpo_finalized_arm_evidence(
    *,
    summary_paths: Sequence[str | Path],
    hpo_profile: str,
) -> dict[str, object]:
    """Load independently terminal arms from canonical HPO artifacts."""
    if not summary_paths:
        raise LogPostHPOContractError(
            "Per-arm HPO evidence requires at least one finalized summary."
        )
    resolved_summaries = [
        Path(path).expanduser().resolve(strict=True) for path in summary_paths
    ]
    if len(set(resolved_summaries)) != len(resolved_summaries):
        raise LogPostHPOContractError(
            "Per-arm HPO evidence contains duplicate summaries."
        )
    profile = _canonical_profile(hpo_profile)
    pairs = [
        _finalized_arm_winner(
            path,
            profile=profile,
        )
        for path in resolved_summaries
    ]
    canonical_positions = {
        str(arm["name"]): position
        for position, arm in enumerate(profile["arms"])
    }
    pairs.sort(key=lambda pair: canonical_positions[str(pair[0]["name"])])
    arms = [arm for arm, _winner, _manifest, _freeze, _source in pairs]
    winners = [winner for _arm, winner, _manifest, _freeze, _source in pairs]
    manifest_bindings = [
        manifest for _arm, _winner, manifest, _freeze, _source in pairs
    ]
    freeze_bindings = [
        freeze for _arm, _winner, _manifest, freeze, _source in pairs
    ]
    source_checkouts = [
        source for _arm, _winner, _manifest, _freeze, source in pairs
    ]
    arm_names = [str(arm["name"]) for arm in arms]
    if len(set(arm_names)) != len(arm_names):
        raise LogPostHPOContractError(
            "Per-arm HPO evidence identifies one arm more than once."
        )
    if (
        any(binding != manifest_bindings[0] for binding in manifest_bindings[1:])
        or any(binding != freeze_bindings[0] for binding in freeze_bindings[1:])
        or any(source != source_checkouts[0] for source in source_checkouts[1:])
    ):
        raise LogPostHPOContractError(
            "Per-arm HPO evidence mixes source, manifest, or freeze identities."
        )
    data_contract = _mapping(
        profile["resolved_data_contract"],
        surface="HPO data contract",
    )
    runtime_data = _mapping(
        data_contract.get("runtime_data"),
        surface="HPO runtime data",
    )
    evidence: dict[str, object] = {
        "hpo_profile": hpo_profile,
        "rows_per_arm": profile["rows_per_arm"],
        "fold_count": profile["fold_count"],
        "selected_config_indices_by_backend": profile[
            "selected_config_indices_by_backend"
        ],
        "arms": arms,
        "winners": winners,
        "runtime_data": dict(runtime_data),
        "producer_source_checkout": dict(source_checkouts[0]),
        "manifest_binding": dict(manifest_bindings[0]),
        "freeze_binding": dict(freeze_bindings[0]),
        "resolved_data_contract": dict(profile["resolved_data_contract"]),
    }
    evidence["evidence_binding"] = {
        "kind": HPO_FINALIZED_ARMS_EVIDENCE_KIND,
        "hpo_profile": hpo_profile,
        "arm_artifacts": [
            {
                "arm_name": winner["arm_name"],
                "summary_path": winner["summary_path"],
                "summary_file_sha256": winner["summary_file_sha256"],
                "best_config_path": winner["best_config_path"],
                "best_config_file_sha256": winner[
                    "best_config_file_sha256"
                ],
            }
            for winner in winners
        ],
    }
    for arm in arms:
        select_arm_winner(evidence, arm=arm)
    return evidence


def _parse_direct_arm_selection(value: str) -> tuple[str, int, int]:
    """Parse ``ARM=CONFIG_IDX:SELECTED_COMMON_STEP``."""
    match = re.fullmatch(r"([^=:\s]+)=(\d+):([1-9]\d*)", value)
    if match is None:
        raise LogPostHPOContractError(
            "Direct HPO selections must use "
            "ARM=CONFIG_IDX:SELECTED_COMMON_STEP."
        )
    return match.group(1), int(match.group(2)), int(match.group(3))


def _direct_selection_row(
    fold_payload: Mapping[str, object],
    *,
    canonical_config: Mapping[str, object],
    selected_common_step: int,
) -> dict[str, object]:
    """Project one successful fold into the maintained training selection row."""
    shared_config = dict(canonical_config)
    shared_config.pop("log_study_projection_manifest_sha256", None)
    row = {
        field: fold_payload.get(field) for field in _DIRECT_SELECTION_ROW_FIELDS
    }
    protocol = _mapping(
        row.get("protocol"),
        surface="Direct HPO selection protocol",
    )
    if "log_study_projection_manifest_sha256" in canonical_config:
        log_study = _mapping(
            protocol.get("log_study"),
            surface="Direct HPO selection LoG study contract",
        )
        log_study.pop("projection_manifest_sha256", None)
        protocol["log_study"] = log_study
        protocol["log_study_sha256"] = stable_json_sha256(log_study)
    row["protocol"] = protocol
    row.update(
        {
            "backend": fold_payload.get("backend"),
            "search_profile": "full",
            "config_idx": fold_payload.get("config_idx"),
            "n_seeds": 1,
            "observed_seeds": [0],
            "expected_n_seeds": 1,
            "is_complete": True,
            "selection_metric_contract_ok": True,
            "config": shared_config,
            "n_folds": fold_payload.get("n_folds"),
            "selected_common_step": selected_common_step,
        }
    )
    return row


def _direct_fold_binding(
    fold: Mapping[str, object],
    *,
    fold_path: Path,
    backend: str,
    config_idx: int,
    fold_index: int,
    selected_common_step: int,
) -> dict[str, object]:
    """Authenticate one successful fold result and its validation history."""
    protocol = _mapping(
        fold.get("protocol"),
        surface=f"HPO fold protocol {config_idx}/{fold_index}",
    )
    config = _mapping(
        fold.get("config"),
        surface=f"HPO fold config {config_idx}/{fold_index}",
    )
    if not line_graph_hpo_fold_result_matches_contract(
        fold,
        backend=backend,
        config_idx=config_idx,
        seed=0,
        fold_index=fold_index,
        protocol=protocol,
        config=config,
    ):
        raise LogPostHPOContractError(
            f"HPO fold {config_idx}/{fold_index} fails the canonical "
            "producer fold-result contract."
        )
    raw_metrics_path = fold.get("metrics_path")
    if not isinstance(raw_metrics_path, str) or not raw_metrics_path:
        raise LogPostHPOContractError(
            f"HPO fold {config_idx}/{fold_index} has no metrics path."
        )
    metrics_path = Path(raw_metrics_path)
    if not metrics_path.is_absolute():
        raise LogPostHPOContractError(
            f"HPO fold {config_idx}/{fold_index} has a relative metrics path."
        )
    try:
        resolved_metrics_path = metrics_path.resolve(strict=True)
    except OSError as exc:
        raise LogPostHPOContractError(
            f"HPO fold {config_idx}/{fold_index} metrics are unreadable."
        ) from exc
    metrics = load_json_mapping(
        resolved_metrics_path,
        surface=f"HPO fold metrics {config_idx}/{fold_index}",
    )
    trainer = _mapping(
        metrics.get("trainer_config"),
        surface=f"HPO fold trainer config {config_idx}/{fold_index}",
    )
    history = _sequence(
        metrics.get("validation_history"),
        surface=f"HPO fold validation history {config_idx}/{fold_index}",
    )
    observed_steps = [
        _integer(
            _mapping(
                raw_entry,
                surface=(
                    f"HPO fold validation entry {config_idx}/{fold_index}/"
                    f"{position}"
                ),
            ).get("step"),
            surface=(
                f"HPO fold validation step {config_idx}/{fold_index}/"
                f"{position}"
            ),
            minimum=1,
        )
        for position, raw_entry in enumerate(history)
    ]
    if (
        selected_common_step not in observed_steps
        or fold.get("result_path") != str(fold_path)
    ):
        raise LogPostHPOContractError(
            f"HPO fold {config_idx}/{fold_index} does not authenticate the "
            "operator-supplied common step or task-owned result path."
        )
    return {
        "fold_index": fold_index,
        "result_path": str(fold_path),
        "result_file_sha256": _sha256_file(fold_path),
        "metrics_path": str(resolved_metrics_path),
        "metrics_file_sha256": _sha256_file(resolved_metrics_path),
    }


def load_hpo_direct_selection_evidence(
    *,
    packet_path: str | Path,
    selections: Sequence[str],
    hpo_profile: str,
) -> dict[str, object]:
    """Authenticate fold evidence for operator-supplied arm selections."""
    if not selections:
        raise LogPostHPOContractError(
            "Direct HPO evidence requires at least one arm selection."
        )
    resolved_packet = Path(packet_path).expanduser().resolve(strict=True)
    packet = load_json_mapping(resolved_packet, surface="HPO launch packet")
    packet_sha256 = _sha256(
        packet.get("packet_sha256"),
        surface="HPO packet identity",
    )
    if (
        set(packet) != {"schema_version", "science", "execution", "packet_sha256"}
        or packet.get("schema_version") != 1
        or packet_sha256
        != stable_json_sha256(
            {
                key: value
                for key, value in packet.items()
                if key != "packet_sha256"
            }
        )
    ):
        raise LogPostHPOContractError("HPO launch packet authentication failed.")
    science = _mapping(packet.get("science"), surface="HPO packet science")
    execution = _mapping(packet.get("execution"), surface="HPO packet execution")
    if set(science) != {"source_checkout", "manifest", "freeze", "data_contract"}:
        raise LogPostHPOContractError(
            "HPO launch packet has a noncanonical science field set."
        )
    profile = _canonical_profile(hpo_profile)
    manifest = _mapping(science.get("manifest"), surface="HPO packet manifest")
    freeze = _mapping(science.get("freeze"), surface="HPO packet freeze")
    data_contract = _mapping(
        science.get("data_contract"),
        surface="HPO packet data contract",
    )
    canonical_manifest = _mapping(
        profile.get("manifest_binding"),
        surface="Canonical HPO manifest",
    )
    canonical_freeze = _mapping(
        profile.get("freeze_binding"),
        surface="Canonical HPO freeze",
    )
    source_checkout = _clean_source_checkout(
        science.get("source_checkout"),
        surface="HPO packet source checkout",
    )
    profile_binding = _mapping(
        manifest.get("hpo_profile"),
        surface="HPO packet profile",
    )
    runtime_data = _mapping(
        data_contract.get("runtime_data"),
        surface="HPO packet runtime data",
    )
    canonical_data_contract = _mapping(
        profile.get("resolved_data_contract"),
        surface="Canonical HPO data contract",
    )
    if runtime_data != canonical_data_contract.get("runtime_data"):
        raise LogPostHPOContractError(
            "HPO packet runtime data differs from the selected profile."
        )
    if (
        set(manifest)
        != {
            "manifest_id",
            "schema_version",
            "path",
            "manifest_sha256",
            "hpo_profile",
        }
        or set(freeze) != {"path", "schema_version", "sha256"}
        or manifest.get("manifest_id") != canonical_manifest.get("manifest_id")
        or manifest.get("schema_version")
        != canonical_manifest.get("schema_version")
        or manifest.get("path") != canonical_manifest.get("path")
        or profile_binding != canonical_manifest.get("hpo_profile")
        or profile_binding.get("name") != hpo_profile
        or freeze.get("path") != canonical_freeze.get("path")
        or freeze.get("schema_version") != canonical_freeze.get("schema_version")
        or data_contract != canonical_data_contract
    ):
        raise LogPostHPOContractError(
            "HPO packet differs from the selected profile science."
        )
    run_root = Path(str(execution.get("run_root", "")))
    if not run_root.is_absolute():
        raise LogPostHPOContractError("HPO packet run root must be absolute.")
    parsed = [_parse_direct_arm_selection(value) for value in selections]
    if len({arm_name for arm_name, _config, _step in parsed}) != len(parsed):
        raise LogPostHPOContractError(
            "Direct HPO evidence contains a duplicate arm selection."
        )
    arms_by_name = {
        str(arm["name"]): _mapping(arm, surface="Promotion-eligible LoG arm")
        for arm in _sequence(
            profile.get("promotion_eligible_arms"),
            surface="Promotion-eligible LoG arms",
        )
    }
    canonical_positions = {
        str(arm["name"]): position
        for position, arm in enumerate(
            _sequence(profile.get("arms"), surface="Canonical LoG arms")
        )
        if isinstance(arm, Mapping)
    }
    parsed.sort(
        key=lambda item: canonical_positions.get(
            item[0],
            len(canonical_positions),
        )
    )
    evidence_arms: list[dict[str, object]] = []
    winners: list[dict[str, object]] = []
    selection_bindings: list[dict[str, object]] = []
    allowed = _mapping(
        profile.get("selected_config_indices_by_backend"),
        surface="HPO profile indices",
    )
    for arm_name, config_idx, selected_common_step in parsed:
        arm = arms_by_name.get(arm_name)
        if arm is None:
            raise LogPostHPOContractError(
                f"Direct HPO selection {arm_name!r} is not promotion eligible."
            )
        backend = str(arm["grid"])
        if config_idx not in list(allowed[backend]):
            raise LogPostHPOContractError(
                f"Direct HPO selection {arm_name!r}/{config_idx} is outside "
                f"the {hpo_profile} profile."
            )
        canonical_config = dict(
            enumerate_line_graph_log_hpo_configs(arm_name)[config_idx]
        )
        fold_bindings: list[dict[str, object]] = []
        template: dict[str, object] | None = None
        producer_config: dict[str, object] | None = None
        for fold_index in range(int(profile["fold_count"])):
            fold_path = (
                run_root
                / "hpo"
                / arm_name
                / "line_graph_hpo"
                / backend
                / "fold_results"
                / f"config_{config_idx:03d}_seed0_fold{fold_index:02d}.json"
            ).resolve(strict=True)
            fold = load_json_mapping(
                fold_path,
                surface=f"HPO fold {arm_name}/{config_idx}/{fold_index}",
            )
            observed_config = _mapping(
                fold.get("config"),
                surface=f"HPO fold config {arm_name}/{config_idx}/{fold_index}",
            )
            _embedded_row_science_bindings(
                fold,
                arm=arm,
                profile=profile,
                source_checkout=source_checkout,
                expected_manifest=manifest,
                expected_freeze=freeze,
                producer_bound_projection=(
                    arm.get("operator") == "dagformer_candidate_a"
                ),
            )
            if (
                fold.get("backend") != backend
                or fold.get("search_profile") != "full"
                or fold.get("config_idx") != config_idx
                or fold.get("seed") != 0
                or fold.get("fold_index") != fold_index
                or fold.get("n_folds") != int(profile["fold_count"])
                or fold.get("selection_metric_contract_ok") is not True
                or fold.get("modular_selection") != arm["modular_selection"]
            ):
                raise LogPostHPOContractError(
                    f"HPO fold {arm_name}/{config_idx}/{fold_index} "
                    "differs from its selected configuration."
                )
            shared_producer_config = dict(observed_config)
            shared_producer_config.pop(
                "log_study_projection_manifest_sha256",
                None,
            )
            if producer_config is None:
                producer_config = shared_producer_config
                template = fold
            elif shared_producer_config != producer_config:
                raise LogPostHPOContractError(
                    f"HPO folds for {arm_name!r}/{config_idx} mix "
                    "scientific configurations."
                )
            fold_bindings.append(
                _direct_fold_binding(
                    fold,
                    fold_path=fold_path,
                    backend=backend,
                    config_idx=config_idx,
                    fold_index=fold_index,
                    selected_common_step=selected_common_step,
                )
            )
        assert template is not None
        selected_row = _direct_selection_row(
            template,
            canonical_config=canonical_config,
            selected_common_step=selected_common_step,
        )
        selection_binding = {
            "arm_name": arm_name,
            "config_idx": config_idx,
            "selected_common_step": selected_common_step,
            "fold_results": fold_bindings,
        }
        evidence_arms.append(arm)
        winners.append(
            {
                "arm_name": arm_name,
                "arm_sha256": arm["arm_sha256"],
                "backend": backend,
                "config_idx": config_idx,
                "selected_common_step": selected_common_step,
                "config": dict(selected_row["config"]),
                "selected_row": selected_row,
                "selection_evidence": selection_binding,
            }
        )
        selection_bindings.append(selection_binding)
    evidence_binding = {
        "kind": HPO_DIRECT_SELECTION_EVIDENCE_KIND,
        "packet_path": str(resolved_packet),
        "packet_file_sha256": _sha256_file(resolved_packet),
        "packet_sha256": packet_sha256,
        "hpo_profile": hpo_profile,
        "selections": selection_bindings,
    }
    return {
        "hpo_profile": hpo_profile,
        "rows_per_arm": profile["rows_per_arm"],
        "fold_count": profile["fold_count"],
        "selected_config_indices_by_backend": profile[
            "selected_config_indices_by_backend"
        ],
        "arms": evidence_arms,
        "winners": winners,
        "runtime_data": dict(runtime_data),
        "producer_source_checkout": source_checkout,
        "manifest_binding": dict(manifest),
        "freeze_binding": dict(freeze),
        "resolved_data_contract": dict(data_contract),
        "evidence_binding": evidence_binding,
    }


def load_hpo_evidence_binding(value: object) -> dict[str, object]:
    """Reload campaign or finalized-arm evidence from one plan binding."""
    binding = _mapping(value, surface="HPO evidence binding")
    kind = binding.get("kind")
    if kind == HPO_CAMPAIGN_EVIDENCE_KIND:
        if set(binding) != {
            "kind",
            "completion_path",
            "completion_file_sha256",
        }:
            raise LogPostHPOContractError(
                "Campaign HPO evidence has a noncanonical field set."
            )
        path = Path(str(binding.get("completion_path", "")))
        digest = _sha256(
            binding.get("completion_file_sha256"),
            surface="HPO completion file digest",
        )
        if (
            not path.is_absolute()
            or not path.is_file()
            or _sha256_file(path) != digest
        ):
            raise LogPostHPOContractError(
                "The HPO completion changed after post-HPO planning."
            )
        evidence = load_hpo_completion_evidence(path)
    elif kind == HPO_FINALIZED_ARMS_EVIDENCE_KIND:
        if set(binding) != {
            "kind",
            "hpo_profile",
            "arm_artifacts",
        }:
            raise LogPostHPOContractError(
                "Per-arm HPO evidence has a noncanonical field set."
            )
        artifacts = [
            _mapping(item, surface="Finalized HPO arm artifact")
            for item in _sequence(
                binding.get("arm_artifacts"),
                surface="Finalized HPO arm artifacts",
            )
        ]
        if (
            not artifacts
            or any(
                set(item)
                != {
                    "arm_name",
                    "summary_path",
                    "summary_file_sha256",
                    "best_config_path",
                    "best_config_file_sha256",
                }
                for item in artifacts
            )
        ):
            raise LogPostHPOContractError(
                "Per-arm HPO evidence changed after post-HPO planning."
            )
        evidence = load_hpo_finalized_arm_evidence(
            summary_paths=[str(item["summary_path"]) for item in artifacts],
            hpo_profile=str(binding.get("hpo_profile", "")),
        )
    elif kind == HPO_DIRECT_SELECTION_EVIDENCE_KIND:
        if set(binding) != {
            "kind",
            "packet_path",
            "packet_file_sha256",
            "packet_sha256",
            "hpo_profile",
            "selections",
        }:
            raise LogPostHPOContractError(
                "Direct HPO evidence has a noncanonical field set."
            )
        packet_path = Path(str(binding.get("packet_path", "")))
        if (
            not packet_path.is_absolute()
            or not packet_path.is_file()
            or _sha256_file(packet_path)
            != _sha256(
                binding.get("packet_file_sha256"),
                surface="HPO packet file digest",
            )
        ):
            raise LogPostHPOContractError(
                "The HPO packet changed after post-HPO planning."
            )
        selection_values = []
        for item in _sequence(
            binding.get("selections"),
            surface="Direct HPO selections",
        ):
            selection = _mapping(item, surface="Direct HPO selection")
            selection_values.append(
                f"{selection.get('arm_name')}={selection.get('config_idx')}:"
                f"{selection.get('selected_common_step')}"
            )
        evidence = load_hpo_direct_selection_evidence(
            packet_path=packet_path,
            selections=selection_values,
            hpo_profile=str(binding.get("hpo_profile", "")),
        )
    else:
        raise LogPostHPOContractError("Unsupported HPO evidence kind.")
    if evidence["evidence_binding"] != binding:
        raise LogPostHPOContractError(
            "HPO evidence bytes changed after post-HPO planning."
        )
    return evidence


def _post_hpo_component_arms(
    evidence: Mapping[str, object],
) -> list[dict[str, object]]:
    """Select trained component arms without changing historical HPO evidence."""
    profile = _canonical_profile(str(evidence.get("hpo_profile", "")))
    component_arms = [
        _mapping(arm, surface="Canonical LoG arm")
        for arm in _sequence(
            profile.get("promotion_eligible_arms"),
            surface="Promotion-eligible LoG arms",
        )
    ]
    component_names = {
        str(arm["name"]) for arm in component_arms
    }
    evidence_arms = [
        _mapping(arm, surface="HPO evidence arm")
        for arm in _sequence(evidence.get("arms"), surface="HPO evidence arms")
    ]
    selected = [
        arm for arm in evidence_arms if str(arm.get("name")) in component_names
    ]
    binding = _mapping(
        evidence.get("evidence_binding"),
        surface="HPO evidence binding",
    )
    kind = binding.get("kind")
    if kind in {
        HPO_FINALIZED_ARMS_EVIDENCE_KIND,
        HPO_DIRECT_SELECTION_EVIDENCE_KIND,
    } and len(selected) != len(evidence_arms):
        raise LogPostHPOContractError(
            "Trained post-HPO plans accept only promotion-eligible arms."
        )
    if (
        kind == HPO_CAMPAIGN_EVIDENCE_KIND
        and len(selected) != EXPECTED_POST_HPO_ARM_COUNT
    ):
        raise LogPostHPOContractError(
            "Campaign evidence lacks the complete promotion-eligible arm set."
        )
    if kind not in {
        HPO_CAMPAIGN_EVIDENCE_KIND,
        HPO_FINALIZED_ARMS_EVIDENCE_KIND,
        HPO_DIRECT_SELECTION_EVIDENCE_KIND,
    }:
        raise LogPostHPOContractError("Unsupported HPO evidence kind.")
    if kind == HPO_DIRECT_SELECTION_EVIDENCE_KIND and any(
        str(arm["name"]) in COMPONENT_DIRGNN_GCN_ARM_NAMES for arm in selected
    ):
        raise LogPostHPOContractError(
            "Component DirGNN GCN arms require finalized HPO summaries."
        )
    return selected


def _winner_key(row: Mapping[str, object]) -> tuple[float, int, str]:
    metric = row.get("mean_best_metric")
    if isinstance(metric, bool) or not isinstance(metric, (int, float)):
        raise LogPostHPOContractError("HPO result has an invalid selection metric.")
    config = _mapping(row.get("config"), surface="HPO result config")
    return (
        -float(metric),
        _integer(row.get("config_idx"), surface="HPO config index", minimum=0),
        json.dumps(config, sort_keys=True, separators=(",", ":")),
    )


def select_arm_winner(
    evidence: Mapping[str, object],
    *,
    arm: Mapping[str, object],
) -> dict[str, object]:
    """Recompute one per-arm winner from its complete profile summary."""
    declared = [
        _mapping(item, surface="Declared HPO winner")
        for item in _sequence(evidence.get("winners"), surface="HPO winners")
        if isinstance(item, Mapping) and item.get("arm_name") == arm["name"]
    ]
    if len(declared) != 1:
        raise LogPostHPOContractError(
            f"HPO completion must contain one winner for {arm['name']!r}."
        )
    completion_winner = declared[0]
    raw_evidence_binding = evidence.get("evidence_binding")
    if (
        isinstance(raw_evidence_binding, Mapping)
        and raw_evidence_binding.get("kind")
        == HPO_DIRECT_SELECTION_EVIDENCE_KIND
    ):
        selected = _mapping(
            completion_winner.get("selected_row"),
            surface=f"Direct HPO selection for {arm['name']!r}",
        )
        if (
            completion_winner.get("arm_sha256") != arm["arm_sha256"]
            or completion_winner.get("backend") != arm["grid"]
            or selected.get("backend") != arm["grid"]
            or selected.get("config_idx") != completion_winner.get("config_idx")
            or selected.get("selected_common_step")
            != completion_winner.get("selected_common_step")
            or selected.get("config") != completion_winner.get("config")
            or selected.get("modular_selection") != arm["modular_selection"]
        ):
            raise LogPostHPOContractError(
                f"Direct HPO selection for {arm['name']!r} changed."
            )
        return {
            "selection_evidence": completion_winner["selection_evidence"],
            "selected_row": selected,
            "selected_config_idx": completion_winner["config_idx"],
            "selected_common_step": completion_winner[
                "selected_common_step"
            ],
        }
    summary_path = Path(str(completion_winner["summary_path"]))
    summary = load_json_mapping(
        summary_path,
        surface=f"HPO summary for {arm['name']}",
    )
    if set(summary) != _HPO_SUMMARY_FIELDS:
        raise LogPostHPOContractError(
            f"HPO summary for {arm['name']!r} has a noncanonical field set."
        )
    profile_name = str(evidence["hpo_profile"])
    profile = _canonical_profile(profile_name)
    evidence_manifest = _mapping(
        evidence.get("manifest_binding"),
        surface="HPO evidence manifest",
    )
    evidence_freeze = _mapping(
        evidence.get("freeze_binding"),
        surface="HPO evidence freeze",
    )
    expected_search_profile, expected_indices = _summary_contract_for_evidence(
        evidence=evidence,
        profile=profile,
        arm=arm,
    )
    results = [
        _mapping(row, surface=f"HPO result for {arm['name']}")
        for row in _sequence(summary.get("results"), surface="HPO results")
    ]
    observed_indices = [
        _integer(row.get("config_idx"), surface="HPO config index", minimum=0)
        for row in results
    ]
    failed_configs, failed_detail_indices = _failed_config_indices(
        summary.get("failed_configs"),
        surface=f"HPO failed configurations for {arm['name']}",
    )
    failed_indices = [
        _integer(
            value,
            surface=f"HPO failed config index for {arm['name']}",
            minimum=0,
        )
        for value in _sequence(
            summary.get("failed_config_indices"),
            surface=f"HPO failed config indices for {arm['name']}",
        )
    ]
    incomplete_indices = [
        _integer(
            value,
            surface=f"HPO incomplete config index for {arm['name']}",
            minimum=0,
        )
        for value in _sequence(
            summary.get("incomplete_config_indices"),
            surface=f"HPO incomplete config indices for {arm['name']}",
        )
    ]
    missing_indices = [
        _integer(
            value,
            surface=f"HPO missing config index for {arm['name']}",
            minimum=0,
        )
        for value in _sequence(
            summary.get("missing_config_indices"),
            surface=f"HPO missing config indices for {arm['name']}",
        )
    ]
    attempted_indices = [
        _integer(
            value,
            surface=f"HPO attempted config index for {arm['name']}",
            minimum=0,
        )
        for value in _sequence(
            summary.get("attempted_config_indices"),
            surface=f"HPO attempted config indices for {arm['name']}",
        )
    ]
    cuda_oom_failed_indices = [
        _integer(
            value,
            surface=f"HPO CUDA-OOM config index for {arm['name']}",
            minimum=0,
        )
        for value in _sequence(
            summary.get("cuda_oom_failed_config_indices"),
            surface=f"HPO CUDA-OOM config indices for {arm['name']}",
        )
    ]
    expected_cuda_oom_failed_indices = [
        int(config["config_idx"])
        for config in failed_configs
        if any(
            bool(fold["is_cuda_oom"])
            for fold in _sequence(
                config.get("folds"),
                surface=f"HPO failed folds for {arm['name']}",
            )
        )
    ]
    successful_config_count = _integer(
        summary.get("successful_config_count"),
        surface=f"HPO successful-config count for {arm['name']}",
        minimum=1,
    )
    failed_config_count = _integer(
        summary.get("failed_config_count"),
        surface=f"HPO failed-config count for {arm['name']}",
        minimum=0,
    )
    incomplete_config_count = _integer(
        summary.get("incomplete_config_count"),
        surface=f"HPO incomplete-config count for {arm['name']}",
        minimum=0,
    )
    failed_results = _sequence(
        summary.get("failed_results"),
        surface=f"HPO failed results for {arm['name']}",
    )
    failed_result_count = _integer(
        summary.get("failed_result_count"),
        surface=f"HPO failed-result count for {arm['name']}",
        minimum=0,
    )
    if (
        summary.get("backend") != arm["grid"]
        or summary.get("search_profile") != expected_search_profile
        or summary.get("selection_metric") != "auroc"
        or summary.get("selection_metric_contract_ok") is not True
        or summary.get("n_configs") != successful_config_count
        or summary.get("n_expected_configs") != len(expected_indices)
        or summary.get("n_missing_configs") != 0
        or successful_config_count != len(results)
        or failed_config_count != len(failed_indices)
        or failed_config_count != len(failed_configs)
        or successful_config_count + failed_config_count != len(expected_indices)
        or incomplete_config_count != 0
        or summary.get("observed_config_indices") != observed_indices
        or observed_indices != sorted(set(observed_indices))
        or failed_indices != failed_detail_indices
        or failed_indices != sorted(set(failed_indices))
        or incomplete_indices
        or missing_indices
        or attempted_indices != expected_indices
        or cuda_oom_failed_indices != expected_cuda_oom_failed_indices
        or cuda_oom_failed_indices != sorted(set(cuda_oom_failed_indices))
        or summary.get("expected_n_seeds") != 1
        or type(summary.get("all_configs_complete")) is not bool
        or summary.get("all_configs_complete") != (not failed_indices)
        or summary.get("all_configs_terminal") is not True
        or summary.get("campaign_is_complete") is not True
        or summary.get("selection_is_complete") is not True
        or set(observed_indices) | set(failed_indices) != set(expected_indices)
        or set(observed_indices) & set(failed_indices)
        or failed_result_count != len(failed_results)
        or completion_winner.get("successful_config_count")
        != successful_config_count
        or completion_winner.get("failed_config_count") != failed_config_count
        or completion_winner.get("failed_configs") != failed_configs
    ):
        raise LogPostHPOContractError(
            f"HPO summary for {arm['name']!r} is incomplete for {profile_name}."
        )
    for row in results:
        config_idx = int(row["config_idx"])
        config = _mapping(row.get("config"), surface="HPO result config")
        _embedded_row_science_bindings(
            row,
            arm=arm,
            profile=profile,
            source_checkout=_mapping(
                evidence.get("producer_source_checkout"),
                surface="HPO producer source checkout",
            ),
            expected_manifest=evidence_manifest,
            expected_freeze=evidence_freeze,
        )
        if (
            row.get("backend") != arm["grid"]
            or row.get("search_profile") != expected_search_profile
            or row.get("modular_selection") != arm["modular_selection"]
            or not _config_matches_profile(
                config,
                arm=arm,
                config_idx=config_idx,
                manifest_binding=evidence_manifest,
            )
            or row.get("selection_metric_contract_ok") is not True
            or row.get("n_seeds") != 1
            or row.get("observed_seeds") != [0]
            or row.get("expected_n_seeds") != 1
            or row.get("is_complete") is not True
            or row.get("n_folds") != evidence["fold_count"]
            or row.get("source_checkout")
            != evidence["producer_source_checkout"]
        ):
            raise LogPostHPOContractError(
                f"HPO result {arm['name']!r}/{config_idx} changed its science."
            )
        runs = _sequence(
            row.get("runs"),
            surface=f"HPO result runs for {arm['name']!r}/{config_idx}",
        )
        if len(runs) != 1:
            raise LogPostHPOContractError(
                f"HPO result {arm['name']!r}/{config_idx} is not seed-complete."
            )
        run = _mapping(
            runs[0],
            surface=f"HPO result seed run for {arm['name']!r}/{config_idx}",
        )
        fold_runs = [
            _mapping(
                fold,
                surface=f"HPO fold for {arm['name']!r}/{config_idx}",
            )
            for fold in _sequence(
                run.get("fold_runs"),
                surface=f"HPO folds for {arm['name']!r}/{config_idx}",
            )
        ]
        fold_indices = [
            _integer(
                fold.get("fold_index"),
                surface=f"HPO fold index for {arm['name']!r}/{config_idx}",
                minimum=0,
            )
            for fold in fold_runs
        ]
        if (
            run.get("seed") != 0
            or fold_indices != list(range(int(evidence["fold_count"])))
        ):
            raise LogPostHPOContractError(
                f"HPO result {arm['name']!r}/{config_idx} has incomplete folds."
            )
        _integer(
            row.get("selected_common_step"),
            surface="HPO selected_common_step",
            minimum=1,
        )
    selected = min(results, key=_winner_key)
    if summary.get("best_config") != selected:
        raise LogPostHPOContractError(
            f"HPO summary for {arm['name']!r} does not use the canonical tie break."
        )
    best_config = load_json_mapping(
        completion_winner["best_config_path"],
        surface=f"HPO best config for {arm['name']}",
    )
    if best_config != selected:
        raise LogPostHPOContractError(
            f"HPO best-config artifact for {arm['name']!r} differs from its summary."
        )
    for field in (
        "backend",
        "config_idx",
        "selected_common_step",
        "mean_best_metric",
        "config",
    ):
        if completion_winner.get(field) != selected.get(field):
            raise LogPostHPOContractError(
                f"HPO completion winner for {arm['name']!r} differs from its summary."
            )
    return {
        "summary_path": str(summary_path),
        "summary_file_sha256": completion_winner["summary_file_sha256"],
        "best_config_path": completion_winner["best_config_path"],
        "best_config_file_sha256": completion_winner[
            "best_config_file_sha256"
        ],
        "selected_row": selected,
        "selected_config_idx": selected["config_idx"],
        "selected_common_step": selected["selected_common_step"],
        "successful_config_count": successful_config_count,
        "failed_config_count": failed_config_count,
        "failed_configs": failed_configs,
    }


def _training_data_semantics(value: object) -> dict[str, object]:
    identity = _mapping(value, surface="Runtime training data")
    return {
        "benchmark": identity.get("benchmark"),
        "feature_source": identity.get("feature_source"),
        "case_ids": list(identity.get("case_ids", [])),
        "runtime_pool_sizes": dict(identity.get("runtime_pool_sizes", {})),
        "runtime_support_contract": dict(
            identity.get("runtime_support_contract", {})
        ),
    }


def _row_artifact_paths(
    output_root: Path,
    *,
    arm_name: str,
    seed: int,
) -> dict[str, str]:
    row_root = output_root / "arms" / arm_name / f"seed_{seed:03d}"
    return {
        "train_output_dir": str(row_root / "train"),
        "promotion_summary_path": str(row_root / "promotion_summary.json"),
        "evaluation_output_dir": str(row_root / "paper_16"),
        "raw_graph_output_dir": str(row_root / "raw_graphs"),
        "evaluation_summary_path": str(row_root / "evaluation_summary.json"),
    }


def _training_argv(
    *,
    python_executable: str,
    runtime_feature_batch_size: int,
    train_output_dir: str,
    backend: str,
    dirgnn_convolution: object,
    hpo_summary_path: str | None,
    seed: int,
    plan_path: Path,
    task_index: int,
) -> list[str]:
    argv = [
        python_executable,
        "-u",
        "-m",
        "scripts.line_graph.train_inductive_line_graph",
        "--feature-source",
        "runtime",
        "--runtime-feature-device",
        "cuda:0",
        "--runtime-feature-batch-size",
        str(runtime_feature_batch_size),
        "--output-dir",
        train_output_dir,
        "--device",
        "cuda:0",
        "--backend",
        backend,
    ]
    if dirgnn_convolution is not None:
        argv.extend(["--dirgnn-convolution", str(dirgnn_convolution)])
    if hpo_summary_path is not None:
        argv.extend(["--hpo-summary", hpo_summary_path])
    argv.extend(
        [
            "--hpo-selection-source",
            "parent_checkout",
            "--seed",
            str(seed),
            "--checkpoint-policy",
            "best",
            "--wandb-mode",
            "disabled",
            "--log-post-hpo-plan",
            str(plan_path),
            "--log-post-hpo-task-index",
            str(task_index),
        ]
    )
    return argv


def build_plan(
    *,
    hpo_completion_path: str | Path | None = None,
    hpo_summary_paths: Sequence[str | Path] = (),
    hpo_packet_path: str | Path | None = None,
    hpo_selections: Sequence[str] = (),
    hpo_profile: str = "",
    output_root: str | Path,
    python_executable: str,
    model_cache_root: str | Path,
    runtime_feature_batch_size: int = 8,
) -> dict[str, object]:
    """Build a five-seed promotion and paper_16 plan for finalized arms."""
    has_campaign = hpo_completion_path not in (None, "")
    has_finalized_arms = bool(hpo_summary_paths)
    has_direct_selections = hpo_packet_path not in (None, "") or bool(
        hpo_selections
    )
    if sum((has_campaign, has_finalized_arms, has_direct_selections)) != 1:
        raise LogPostHPOContractError(
            "Choose exactly one HPO campaign completion, finalized-arm "
            "summary set, or direct arm selection set."
        )
    if has_campaign:
        if hpo_profile:
            raise LogPostHPOContractError(
                "Campaign completion evidence already binds its HPO profile."
            )
        evidence = load_hpo_completion_evidence(str(hpo_completion_path))
    elif has_finalized_arms:
        if not hpo_profile:
            raise LogPostHPOContractError(
                "Finalized-arm evidence requires a named HPO profile."
            )
        evidence = load_hpo_finalized_arm_evidence(
            summary_paths=hpo_summary_paths,
            hpo_profile=hpo_profile,
        )
    else:
        if not hpo_profile or hpo_packet_path in (None, "") or not hpo_selections:
            raise LogPostHPOContractError(
                "Direct arm selections require an HPO packet, named profile, "
                "and at least one ARM=CONFIG_IDX:SELECTED_COMMON_STEP value."
            )
        evidence = load_hpo_direct_selection_evidence(
            packet_path=str(hpo_packet_path),
            selections=hpo_selections,
            hpo_profile=hpo_profile,
        )
    consumer_source_checkout = _current_consumer_source_checkout()
    if runtime_feature_batch_size <= 0:
        raise LogPostHPOContractError(
            "Runtime feature batch size must be positive."
        )
    if not python_executable:
        raise LogPostHPOContractError("Python executable must be non-empty.")
    output = Path(output_root)
    model_cache = Path(model_cache_root)
    arms = _post_hpo_component_arms(evidence)
    canonical_profile = _canonical_profile(str(evidence["hpo_profile"]))
    canonical_positions = {
        str(arm["name"]): position
        for position, arm in enumerate(canonical_profile["arms"])
    }
    arm_indices = [canonical_positions[str(arm["name"])] for arm in arms]
    plan_path = (
        output / PLAN_FILENAME
        if len(arms) == EXPECTED_POST_HPO_ARM_COUNT
        else output
        / "plans"
        / (
            "post_hpo_plan_arms_"
            + "-".join(f"{index:02d}" for index in arm_indices)
            + ".json"
        )
    )
    winners = {
        str(arm["name"]): select_arm_winner(evidence, arm=arm)
        for arm in arms
    }
    direct_selections = (
        _mapping(
            evidence.get("evidence_binding"),
            surface="HPO evidence binding",
        ).get("kind")
        == HPO_DIRECT_SELECTION_EVIDENCE_KIND
    )
    plan_winners: list[dict[str, object]] = []
    for arm in arms:
        winner = winners[str(arm["name"])]
        plan_winner = {
            "arm_sha256": arm["arm_sha256"],
            "arm_name": arm["name"],
            "backend": arm["grid"],
            "modular_selection": arm["modular_selection"],
            "operator": arm["operator"],
            "selected_config_idx": winner["selected_config_idx"],
            "selected_config": winner["selected_row"]["config"],
            "selected_common_step": winner["selected_common_step"],
        }
        if direct_selections:
            plan_winner["selection_evidence"] = winner["selection_evidence"]
        else:
            plan_winner.update(
                {
                    "summary_path": winner["summary_path"],
                    "summary_file_sha256": winner["summary_file_sha256"],
                    "best_config_path": winner["best_config_path"],
                    "best_config_file_sha256": winner[
                        "best_config_file_sha256"
                    ],
                    "successful_config_count": winner[
                        "successful_config_count"
                    ],
                    "failed_config_count": winner["failed_config_count"],
                    "failed_configs": winner["failed_configs"],
                }
            )
        plan_winners.append(plan_winner)
    seeds = canonical_post_hpo_seeds()
    rows: list[dict[str, object]] = []
    for arm in arms:
        arm_index = canonical_positions[str(arm["name"])]
        winner = winners[str(arm["name"])]
        selected = _mapping(winner["selected_row"], surface="Selected HPO row")
        for seed in seeds:
            task_index = arm_index * len(seeds) + seed
            array_index = len(rows)
            artifact_paths = _row_artifact_paths(
                output,
                arm_name=str(arm["name"]),
                seed=seed,
            )
            row = {
                "array_index": array_index,
                "task_index": task_index,
                "arm_index": arm_index,
                "arm_sha256": arm["arm_sha256"],
                "arm_name": arm["name"],
                "backend": arm["grid"],
                "modular_selection": arm["modular_selection"],
                "operator": arm["operator"],
                "seed": seed,
                "selected_hpo_row": selected,
                "selected_config_idx": winner["selected_config_idx"],
                "selected_common_step": winner["selected_common_step"],
                **artifact_paths,
                "train_argv": _training_argv(
                    python_executable=python_executable,
                    runtime_feature_batch_size=runtime_feature_batch_size,
                    train_output_dir=artifact_paths["train_output_dir"],
                    backend=str(arm["grid"]),
                    dirgnn_convolution=_mapping(
                        selected.get("config"),
                        surface="Selected HPO config",
                    ).get("dirgnn_convolution"),
                    hpo_summary_path=(
                        None
                        if direct_selections
                        else str(winner["summary_path"])
                    ),
                    seed=seed,
                    plan_path=plan_path,
                    task_index=task_index,
                ),
            }
            if direct_selections:
                row["hpo_selection_evidence"] = winner[
                    "selection_evidence"
                ]
            else:
                row.update(
                    {
                        "hpo_summary_path": winner["summary_path"],
                        "hpo_summary_file_sha256": winner[
                            "summary_file_sha256"
                        ],
                        "hpo_best_config_path": winner["best_config_path"],
                        "hpo_best_config_file_sha256": winner[
                            "best_config_file_sha256"
                        ],
                    }
                )
            rows.append(row)
    plan = {
        "schema_version": SCHEMA_VERSION,
        "mode": PLAN_MODE,
        "plan_path": str(plan_path),
        "hpo_evidence": evidence["evidence_binding"],
        "science_identity": {
            "hpo_profile": evidence["hpo_profile"],
            "manifest": evidence["manifest_binding"],
            "freeze": evidence["freeze_binding"],
            "data_contract": evidence["resolved_data_contract"],
            "producer_source_checkout": evidence[
                "producer_source_checkout"
            ],
            "consumer_source_checkout": consumer_source_checkout,
            "winners": plan_winners,
            "post_hpo_seeds": list(seeds),
            "evaluation_inventory": {
                "name": "paper_16",
                "case_ids": list(canonical_paper_16_case_ids()),
            },
            "training_runtime_data": _training_data_semantics(
                evidence.get("runtime_data", {})
            ),
        },
        "execution_identity": {
            "python_executable": python_executable,
            "storage": {
                "persistent_output_root": str(output),
                "persistent_model_cache_root": str(model_cache),
            },
            "feature_contract": {
                "feature_source": "runtime",
                "runtime_feature_device": "cuda:0",
                "runtime_feature_batch_size": runtime_feature_batch_size,
                "official_eval_example_count": 100,
                "training_device": "cuda:0",
                "evaluation_device": "cuda:0",
            },
        },
        "rows": rows,
    }
    return validate_plan(plan)


def validate_plan(plan: Mapping[str, object]) -> dict[str, object]:
    """Validate the scientific geometry needed by workers and aggregation."""
    payload = dict(plan)
    if (
        set(payload)
        != {
            "schema_version",
            "mode",
            "plan_path",
            "hpo_evidence",
            "science_identity",
            "execution_identity",
            "rows",
        }
        or type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("mode") != PLAN_MODE
        or not isinstance(payload.get("plan_path"), str)
        or not payload["plan_path"]
        or not Path(str(payload["plan_path"])).is_absolute()
    ):
        raise LogPostHPOContractError("Unsupported post-HPO plan.")
    completion_evidence = load_hpo_evidence_binding(payload.get("hpo_evidence"))
    evidence_binding = _mapping(
        completion_evidence.get("evidence_binding"),
        surface="HPO evidence binding",
    )
    direct_selections = (
        evidence_binding.get("kind") == HPO_DIRECT_SELECTION_EVIDENCE_KIND
    )
    science = _mapping(payload.get("science_identity"), surface="Plan science")
    execution = _mapping(
        payload.get("execution_identity"),
        surface="Plan execution",
    )
    if set(science) != {
        "hpo_profile",
        "manifest",
        "freeze",
        "data_contract",
        "producer_source_checkout",
        "consumer_source_checkout",
        "winners",
        "post_hpo_seeds",
        "evaluation_inventory",
        "training_runtime_data",
    } or set(execution) != {
        "python_executable",
        "storage",
        "feature_contract",
    }:
        raise LogPostHPOContractError(
            "Post-HPO science or execution fields changed."
        )
    _clean_source_checkout(
        science.get("consumer_source_checkout"),
        surface="Plan consumer source checkout",
    )
    if (
        science.get("hpo_profile") != completion_evidence["hpo_profile"]
        or science.get("manifest") != completion_evidence["manifest_binding"]
        or science.get("freeze") != completion_evidence["freeze_binding"]
        or science.get("data_contract")
        != completion_evidence["resolved_data_contract"]
        or science.get("producer_source_checkout")
        != completion_evidence["producer_source_checkout"]
    ):
        raise LogPostHPOContractError(
            "Post-HPO plan source or HPO science identity changed."
        )
    inventory = _mapping(
        science.get("evaluation_inventory"),
        surface="Evaluation inventory",
    )
    if (
        science.get("post_hpo_seeds") != list(canonical_post_hpo_seeds())
        or inventory
        != {
            "name": "paper_16",
            "case_ids": list(canonical_paper_16_case_ids()),
        }
    ):
        raise LogPostHPOContractError(
            "Post-HPO seeds or evaluation inventory changed."
        )
    profile = _canonical_profile(str(science.get("hpo_profile", "")))
    canonical_arms = list(profile["arms"])
    component_evidence_arms = _post_hpo_component_arms(completion_evidence)
    component_arms = list(profile["promotion_eligible_arms"])
    evidence_data_contract = _mapping(
        completion_evidence["resolved_data_contract"],
        surface="HPO evidence data contract",
    )
    if science.get("training_runtime_data") != _training_data_semantics(
        evidence_data_contract.get("runtime_data")
    ):
        raise LogPostHPOContractError(
            "Post-HPO training data differs from its HPO evidence."
        )
    winners = _sequence(science.get("winners"), surface="Plan winners")
    if not 1 <= len(winners) <= EXPECTED_POST_HPO_ARM_COUNT:
        raise LogPostHPOContractError(
            "Post-HPO plan has an invalid promotion-eligible arm count."
        )
    rows = _sequence(payload.get("rows"), surface="Post-HPO rows")
    if len(rows) != len(winners) * EXPECTED_POST_HPO_SEED_COUNT:
        raise LogPostHPOContractError(
            "Post-HPO plan must contain five rows per finalized arm."
        )
    canonical_arm_by_name = {
        str(arm["name"]): arm for arm in component_arms
    }
    canonical_arm_index = {
        str(arm["name"]): index for index, arm in enumerate(canonical_arms)
    }
    winner_names = [
        str(_mapping(winner, surface="Plan winner").get("arm_name"))
        for winner in winners
    ]
    evidence_winner_names = [
        str(arm["name"]) for arm in component_evidence_arms
    ]
    if (
        len(set(winner_names)) != len(winner_names)
        or any(name not in canonical_arm_by_name for name in winner_names)
        or winner_names
        != sorted(winner_names, key=canonical_arm_index.__getitem__)
        or winner_names != evidence_winner_names
    ):
        raise LogPostHPOContractError(
            "Post-HPO winners must be unique and remain in manifest order."
        )
    feature = _mapping(
        execution.get("feature_contract"),
        surface="Feature contract",
    )
    storage = _mapping(execution.get("storage"), surface="Plan storage")
    python_executable = execution.get("python_executable")
    output_root_value = storage.get("persistent_output_root")
    model_cache_value = storage.get("persistent_model_cache_root")
    if (
        set(storage)
        != {"persistent_output_root", "persistent_model_cache_root"}
        or not isinstance(python_executable, str)
        or not python_executable
        or not Path(python_executable).is_absolute()
        or not isinstance(output_root_value, str)
        or not output_root_value
        or not Path(output_root_value).is_absolute()
        or not isinstance(model_cache_value, str)
        or not model_cache_value
        or not Path(model_cache_value).is_absolute()
        or set(feature)
        != {
            "feature_source",
            "runtime_feature_device",
            "runtime_feature_batch_size",
            "official_eval_example_count",
            "training_device",
            "evaluation_device",
        }
        or feature.get("feature_source") != "runtime"
        or feature.get("runtime_feature_device") != "cuda:0"
        or feature.get("training_device") != "cuda:0"
        or feature.get("evaluation_device") != "cuda:0"
        or feature.get("official_eval_example_count") != 100
        or _integer(
            feature.get("runtime_feature_batch_size"),
            surface="Runtime feature batch size",
            minimum=1,
        )
        <= 0
    ):
        raise LogPostHPOContractError("Post-HPO feature contract changed.")
    output_root = Path(output_root_value)
    plan_path = Path(str(payload["plan_path"]))
    winner_artifact_identities: set[tuple[str, str]] = set()
    for array_index, raw_row in enumerate(rows):
        row = _mapping(raw_row, surface="Post-HPO row")
        winner_position = array_index // EXPECTED_POST_HPO_SEED_COUNT
        seed = array_index % EXPECTED_POST_HPO_SEED_COUNT
        winner = _mapping(
            winners[winner_position],
            surface=f"Plan winner {winner_position}",
        )
        arm = canonical_arm_by_name[str(winner["arm_name"])]
        expected_search_profile, _expected_indices = _summary_contract_for_evidence(
            evidence=completion_evidence,
            profile=profile,
            arm=arm,
        )
        arm_index = canonical_arm_index[str(arm["name"])]
        task_index = arm_index * EXPECTED_POST_HPO_SEED_COUNT + seed
        completion_winner = _mapping(
            completion_evidence["winners"][winner_position],
            surface=f"HPO evidence winner {winner_position}",
        )
        selected = _mapping(
            row.get("selected_hpo_row"),
            surface="Selected HPO row",
        )
        observed_task_index = _integer(
            row.get("task_index"),
            surface="Post-HPO task index",
            minimum=0,
        )
        observed_array_index = _integer(
            row.get("array_index"),
            surface="Post-HPO array index",
            minimum=0,
        )
        observed_arm_index = _integer(
            row.get("arm_index"),
            surface="Post-HPO arm index",
            minimum=0,
        )
        observed_seed = _integer(
            row.get("seed"),
            surface="Post-HPO seed",
            minimum=0,
        )
        config_idx = _integer(
            row.get("selected_config_idx"),
            surface="Selected config index",
            minimum=0,
        )
        if config_idx not in profile["selected_config_indices_by_backend"][
            str(arm["grid"])
        ]:
            raise LogPostHPOContractError(
                f"Post-HPO row {task_index} selects outside its HPO profile."
            )
        summary_path = None if direct_selections else row.get(
            "hpo_summary_path"
        )
        if not direct_selections:
            _sha256(
                row.get("hpo_summary_file_sha256"),
                surface=f"Post-HPO row {task_index} summary digest",
            )
        expected_paths = _row_artifact_paths(
            output_root,
            arm_name=str(arm["name"]),
            seed=seed,
        )
        expected_selected_config = _mapping(
            completion_winner.get("config"),
            surface=f"Post-HPO winner {arm['name']} config",
        )
        expected_argv = _training_argv(
            python_executable=python_executable,
            runtime_feature_batch_size=int(
                feature["runtime_feature_batch_size"]
            ),
            train_output_dir=expected_paths["train_output_dir"],
            backend=str(arm["grid"]),
            dirgnn_convolution=expected_selected_config.get(
                "dirgnn_convolution"
            ),
            hpo_summary_path=(
                None if direct_selections else str(summary_path)
            ),
            seed=seed,
            plan_path=plan_path,
            task_index=task_index,
        )
        expected_winner = {
            "arm_sha256": arm["arm_sha256"],
            "arm_name": arm["name"],
            "backend": arm["grid"],
            "modular_selection": arm["modular_selection"],
            "operator": arm["operator"],
            "selected_config_idx": completion_winner.get("config_idx"),
            "selected_config": completion_winner.get("config"),
            "selected_common_step": completion_winner.get(
                "selected_common_step"
            ),
        }
        if direct_selections:
            expected_winner["selection_evidence"] = completion_winner.get(
                "selection_evidence"
            )
        else:
            expected_winner.update(
                {
                    "summary_path": completion_winner.get("summary_path"),
                    "summary_file_sha256": completion_winner.get(
                        "summary_file_sha256"
                    ),
                    "best_config_path": completion_winner.get(
                        "best_config_path"
                    ),
                    "best_config_file_sha256": completion_winner.get(
                        "best_config_file_sha256"
                    ),
                    "successful_config_count": completion_winner.get(
                        "successful_config_count"
                    ),
                    "failed_config_count": completion_winner.get(
                        "failed_config_count"
                    ),
                    "failed_configs": completion_winner.get(
                        "failed_configs"
                    ),
                }
            )
        common_mismatch = (
            observed_array_index != array_index
            or observed_task_index != task_index
            or observed_arm_index != arm_index
            or observed_seed != seed
            or row.get("arm_sha256") != arm["arm_sha256"]
            or row.get("arm_name") != arm["name"]
            or row.get("backend") != arm["grid"]
            or row.get("modular_selection") != arm["modular_selection"]
            or row.get("operator") != arm["operator"]
            or winner != expected_winner
            or any(
                row.get(key) != value
                for key, value in expected_paths.items()
            )
            or row.get("train_argv") != expected_argv
            or selected.get("config_idx") != config_idx
            or selected.get("selected_common_step")
            != row.get("selected_common_step")
            or selected.get("backend") != arm["grid"]
            or selected.get("search_profile") != expected_search_profile
            or selected.get("modular_selection")
            != arm["modular_selection"]
        )
        selected_config = _mapping(
            selected.get("config"),
            surface=f"Post-HPO row {task_index} selected config",
        )
        if direct_selections:
            direct_mismatch = (
                row.get("hpo_selection_evidence")
                != winner.get("selection_evidence")
                or selected_config != winner.get("selected_config")
                or any(
                    key in row
                    for key in (
                        "hpo_summary_path",
                        "hpo_summary_file_sha256",
                        "hpo_best_config_path",
                        "hpo_best_config_file_sha256",
                    )
                )
            )
        else:
            direct_mismatch = (
                not isinstance(summary_path, str)
                or not summary_path
                or not Path(summary_path).is_absolute()
                or row.get("hpo_summary_file_sha256")
                != winner.get("summary_file_sha256")
                or row.get("hpo_best_config_path")
                != winner.get("best_config_path")
                or row.get("hpo_best_config_file_sha256")
                != winner.get("best_config_file_sha256")
                or not _config_matches_profile(
                    selected_config,
                    arm=arm,
                    config_idx=config_idx,
                    manifest_binding=_mapping(
                        completion_evidence.get("manifest_binding"),
                        surface="HPO evidence manifest",
                    ),
                )
            )
        if common_mismatch or direct_mismatch:
            raise LogPostHPOContractError(
                f"Post-HPO row {task_index} changed its winner or arm."
            )
        if direct_selections:
            artifact_identity = (
                str(evidence_binding["packet_path"]),
                str(winner["arm_name"]),
            )
            winner_artifact_identities.add(artifact_identity)
            continue
        artifact_identity = (
            str(winner["summary_path"]),
            str(winner["best_config_path"]),
        )
        if artifact_identity not in winner_artifact_identities:
            try:
                observed_summary_sha256 = _sha256_file(
                    Path(str(winner["summary_path"]))
                )
                observed_best_config_sha256 = _sha256_file(
                    Path(str(winner["best_config_path"]))
                )
            except OSError as exc:
                raise LogPostHPOContractError(
                    f"Post-HPO winner artifacts are unreadable for "
                    f"{arm['name']!r}."
                ) from exc
            if (
                observed_summary_sha256 != winner["summary_file_sha256"]
                or observed_best_config_sha256
                != _sha256(
                    winner.get("best_config_file_sha256"),
                    surface=f"Plan winner {arm_index} best-config digest",
                )
            ):
                raise LogPostHPOContractError(
                    f"Post-HPO winner artifacts changed for {arm['name']!r}."
                )
            winner_artifact_identities.add(artifact_identity)
    if len(winner_artifact_identities) != len(winners):
        raise LogPostHPOContractError(
            "Post-HPO plan must bind one distinct winner evidence set per arm."
        )
    return payload


def _load_bound_plan(path: str | Path) -> dict[str, object]:
    resolved = Path(path).expanduser().resolve(strict=True)
    plan = validate_plan(load_json_mapping(resolved, surface="Post-HPO plan"))
    if Path(str(plan["plan_path"])).resolve() != resolved:
        raise LogPostHPOContractError(
            "Post-HPO plan was loaded from a path other than its bound path."
        )
    return plan


def load_plan(path: str | Path) -> dict[str, object]:
    """Load a plan for promotion under its exact checkpoint-producing source."""
    plan = _load_bound_plan(path)
    science = _mapping(plan.get("science_identity"), surface="Plan science")
    if (
        science.get("consumer_source_checkout")
        != _current_consumer_source_checkout()
    ):
        raise LogPostHPOContractError(
            "Post-HPO plan checkpoint producer source changed."
        )
    return plan


def load_evaluation_plan(path: str | Path) -> dict[str, object]:
    """Load a completed-training plan for independently sourced evaluation.

    The plan continues to authenticate the checkpoint-producing source.
    Official evaluation separately records and validates the evaluator source.
    """
    return _load_bound_plan(path)


def plan_row(plan: Mapping[str, object], task_index: int) -> dict[str, object]:
    """Return one row by its stable canonical arm-and-seed task index."""
    rows = _sequence(plan.get("rows"), surface="Post-HPO rows")
    matches = [
        _mapping(row, surface="Post-HPO row")
        for row in rows
        if isinstance(row, Mapping) and row.get("task_index") == task_index
    ]
    if len(matches) != 1:
        raise LogPostHPOContractError(
            "Post-HPO task index does not identify exactly one planned row."
        )
    return matches[0]


def plan_array_row(
    plan: Mapping[str, object],
    array_index: int,
) -> dict[str, object]:
    """Return one row by its dense scheduler-array position."""
    rows = _sequence(plan.get("rows"), surface="Post-HPO rows")
    if not 0 <= array_index < len(rows):
        raise LogPostHPOContractError("Post-HPO array index is out of range.")
    row = _mapping(rows[array_index], surface="Post-HPO row")
    if row.get("array_index") != array_index:
        raise LogPostHPOContractError("Post-HPO array row order changed.")
    return row


def promotion_metadata(
    plan: Mapping[str, object],
    row: Mapping[str, object],
) -> dict[str, object]:
    """Return experiment metadata stored in each promoted checkpoint."""
    science = _mapping(plan.get("science_identity"), surface="Plan science")
    selected = _mapping(
        row.get("selected_hpo_row"),
        surface="Selected HPO row",
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "hpo_profile": science["hpo_profile"],
        "hpo_profile_binding": _mapping(
            science["manifest"],
            surface="Plan HPO manifest",
        )["hpo_profile"],
        "manifest": science["manifest"],
        "freeze": science["freeze"],
        "data_contract": science["data_contract"],
        "producer_source_checkout": science["producer_source_checkout"],
        "consumer_source_checkout": science["consumer_source_checkout"],
        "task_index": row["task_index"],
        "arm_index": row["arm_index"],
        "arm_sha256": row["arm_sha256"],
        "arm_name": row["arm_name"],
        "backend": row["backend"],
        "seed": row["seed"],
        "selected_config_idx": row["selected_config_idx"],
        "selected_config": selected["config"],
        "selected_common_step": row["selected_common_step"],
        "modular_selection": row["modular_selection"],
        "operator": row["operator"],
    }
    evidence = _mapping(
        plan.get("hpo_evidence"),
        surface="Plan HPO evidence",
    )
    if evidence.get("kind") == HPO_DIRECT_SELECTION_EVIDENCE_KIND:
        metadata.update(
            {
                "hpo_packet_evidence": {
                    key: evidence[key]
                    for key in (
                        "kind",
                        "packet_path",
                        "packet_file_sha256",
                        "packet_sha256",
                        "hpo_profile",
                    )
                },
                "hpo_selection_evidence": _mapping(
                    row.get("hpo_selection_evidence"),
                    surface="Direct HPO selection evidence",
                ),
            }
        )
    else:
        metadata.update(
            {
                "hpo_summary_file_sha256": row[
                    "hpo_summary_file_sha256"
                ],
                "hpo_best_config_file_sha256": row[
                    "hpo_best_config_file_sha256"
                ],
            }
        )
    return metadata


def require_training_binding(
    plan: Mapping[str, object],
    row: Mapping[str, object],
    *,
    backend: str,
    seed: int,
    hpo_selection: Mapping[str, object],
    hpo_summary_path: str,
    output_dir: str,
    feature_source: str,
    feature_bank_root: str,
    runtime_feature_device: str,
    runtime_feature_batch_size: int,
    device: str,
    hpo_selection_source: str,
    checkpoint_policy: str,
    source_checkout: Mapping[str, object],
) -> dict[str, object]:
    """Ensure training uses the selected winner and intended runtime settings."""
    execution = _mapping(
        plan.get("execution_identity"),
        surface="Plan execution",
    )
    feature = _mapping(
        execution.get("feature_contract"),
        surface="Feature contract",
    )
    science = _mapping(plan.get("science_identity"), surface="Plan science")
    evidence = _mapping(
        plan.get("hpo_evidence"),
        surface="Plan HPO evidence",
    )
    direct_selection = (
        evidence.get("kind") == HPO_DIRECT_SELECTION_EVIDENCE_KIND
    )
    if direct_selection:
        hpo_binding_matches = (
            not hpo_summary_path.strip()
            and "hpo_summary_path" not in row
            and "hpo_summary_file_sha256" not in row
            and row.get("hpo_selection_evidence") is not None
        )
    else:
        hpo_binding_matches = (
            bool(hpo_summary_path.strip())
            and Path(str(row.get("hpo_summary_path"))).resolve()
            == Path(hpo_summary_path).resolve()
        )
    if (
        row.get("backend") != backend
        or row.get("seed") != seed
        or row.get("selected_hpo_row") != dict(hpo_selection)
        or not hpo_binding_matches
        or Path(str(row.get("train_output_dir"))).resolve()
        != Path(output_dir).resolve()
        or feature_source != "runtime"
        or feature_bank_root != ""
        or runtime_feature_device != "cuda:0"
        or runtime_feature_batch_size
        != feature.get("runtime_feature_batch_size")
        or device != "cuda:0"
        or hpo_selection_source != "parent_checkout"
        or checkpoint_policy != "best"
        or dict(source_checkout) != science.get("consumer_source_checkout")
    ):
        raise LogPostHPOContractError(
            "Training arguments differ from the selected post-HPO row."
        )
    return promotion_metadata(plan, row)


def require_promotion_runtime_data_identity(
    plan: Mapping[str, object],
    observed: object,
) -> dict[str, object]:
    """Check the HPO and promotion case/support semantics."""
    science = _mapping(plan.get("science_identity"), surface="Plan science")
    expected = _mapping(
        science.get("training_runtime_data"),
        surface="Training runtime data",
    )
    actual = _training_data_semantics(observed)
    if expected and actual != expected:
        raise LogPostHPOContractError(
            "Promotion data semantics differ from the HPO campaign."
        )
    return actual


def require_evaluation_runtime_data_identity(
    plan: Mapping[str, object],
    observed: object,
) -> dict[str, object]:
    """Check that evaluation materializes the exact sampled paper_16 inventory."""
    identity = _mapping(observed, surface="Evaluation runtime data")
    if (
        list(identity.get("case_ids", []))
        != list(canonical_paper_16_case_ids())
        or identity.get("benchmark") != "interpbench"
        or identity.get("feature_source") != "runtime_interpbench"
        or identity.get("support_example_count") != 100
    ):
        raise LogPostHPOContractError(
            "Evaluation data does not implement sampled paper_16."
        )
    return identity


__all__ = [
    "EXPECTED_CHECKPOINT_COUNT",
    "EXPECTED_EVALUATION_COUNT",
    "EXPECTED_POST_HPO_ARM_COUNT",
    "HPO_DIRECT_SELECTION_EVIDENCE_KIND",
    "PLAN_FILENAME",
    "PLAN_MODE",
    "POST_HPO_COMPONENT_ARM_INDICES",
    "LogPostHPOContractError",
    "build_plan",
    "canonical_paper_16_case_ids",
    "canonical_post_hpo_seeds",
    "load_hpo_completion_evidence",
    "load_hpo_direct_selection_evidence",
    "load_hpo_evidence_binding",
    "load_hpo_finalized_arm_evidence",
    "load_json_mapping",
    "load_plan",
    "plan_array_row",
    "plan_row",
    "promotion_metadata",
    "repo_root",
    "require_evaluation_runtime_data_identity",
    "require_promotion_runtime_data_identity",
    "require_training_binding",
    "select_arm_winner",
    "validate_plan",
]
