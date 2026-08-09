"""Planning and collecting the held-out runtime comparison, without running it.

Planning happens here; execution happens in a separate process per cell, so
this module never touches a GPU.
A binding it cannot resolve -- a missing checkpoint, an unavailable evaluator
-- is recorded as unresolved and blocks the cell.
Nothing is substituted for it, because a runtime measured against a stand-in
would not be the measurement the study asked for.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_BASELINE_METHOD_LABELS,
    OFFICIAL_BASELINE_REPORTED_VARIANTS,
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
    OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY,
    OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
    OFFICIAL_INTERPBENCH_MODEL_REVISION,
    OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE,
    OFFICIAL_RUNNER_ENTRYPOINT,
    SUPPORTED_OFFICIAL_BASELINE_METHODS,
)


HELDOUT_RUNTIME_PLAN_SCHEMA_VERSION = 1
HELDOUT_RUNTIME_CELL_SCHEMA_VERSION = 1
HELDOUT_RUNTIME_OBSERVATION_SCHEMA_VERSION = 1
HELDOUT_RUNTIME_COLLECTION_SCHEMA_VERSION = 1
EXECUTION_AUTHORIZATION_SCHEMA_VERSION = 1
LEARNED_BINDINGS_SCHEMA_VERSION = 1
_LOCKED_CONFIG_SHA256 = (
    "b2ebcc8602e1a2f8eb4349910596732ee61eadb419f8e23258aabcf6135773b6"
)

DEFAULT_CONFIG_RELATIVE_PATH = Path("config/heldout_runtime_study.json")
EVAL_CONTRACTS_RELATIVE_PATH = Path("config/interpbench_eval_contracts.json")
STRUCTURAL_SPLIT_RELATIVE_PATH = Path("config/interpbench_structural_split.json")
DEVELOPMENT_INVENTORY_RELATIVE_PATH = Path("config/line_graph_freeze.json")
ENVIRONMENT_LOCK_RELATIVE_PATHS = (
    Path("environment.yml"),
    Path("requirements/official-interpbench-runtime-overlay.txt"),
)

PAPER_INVENTORY_ID = "paper_16"
PAPER_16_CASE_IDS = (
    "3", "4", "8", "11", "13", "18", "19", "20",
    "21", "26", "29", "33", "34", "35", "36", "37",
)
OFFICIAL_BASELINE_FAMILY = "official_interpbench_baseline"
CIRCUIT_LEARNING_FAMILY = "circuit_learning"
EDGE_PRUNING_FAMILY = "mib_edge_pruning_native"
EDGE_PRUNING_GITLINK_PATH = "submodules/mib-circuit-track"
PINNED_MIB_EDGE_PRUNING_GITLINK = "c18eb530f6443769405de309ea73e675d0826742"
EDGE_PRUNING_RUNNER = "scripts/line_graph/run_mib_edge_pruning_runtime.py"
OFFICIAL_BASELINE_RUNNER = "scripts/line_graph/evaluate_interpbench_baseline_runtime.py"
OFFICIAL_EVALUATOR_MODULE = "mi.evaluation.official_interpbench_evaluation"
OFFICIAL_EVALUATOR_CALLABLE = "evaluate_official_interpbench_scores"
PACKAGE_FILENAME = "heldout_runtime_package.json"

HEADLINE_FIELD = "cuda_synchronized_end_to_end_wall_time_s"
HEADLINE_SCOPE = (
    "fresh_process_start_through_model_or_checkpoint_load_method_execution_"
    "and_official_evaluation"
)
COLD_CACHE_REGIME = "cold_cache_fresh_process"
WARM_CACHE_REGIME = "warm_cache_fresh_process"
SUPPLEMENTAL_STAGE_NAMES = (
    "load_s",
    "preprocess_s",
    "support_feature_construction_s",
    "prediction_s",
    "metrics_s",
)
RESOURCE_HOST_FIELDS = (
    "peak_rss_bytes",
    "cpu_user_time_s",
    "cpu_system_time_s",
)
RESOURCE_CUDA_FIELDS = (
    "peak_allocated_bytes",
    "peak_reserved_bytes",
)
EXECUTION_BLOCKERS = (
    "source_bound_nonheldout_evaluator_and_timeout_calibration",
    "exact_integrated_gpu_tree_validation",
)

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
_SUCCESS_STATE = "succeeded"
_FAILURE_STATES = frozenset(
    {
        "failed",
        "timed_out",
        "out_of_memory",
        "preempted",
        "node_failure",
        "cancelled",
        "source_mismatch",
        "environment_mismatch",
        "model_mismatch",
        "device_mismatch",
        "cache_mismatch",
        "evaluator_mismatch",
        "invalid_artifact",
    }
)
_REQUIRED_PROVENANCE_FIELDS = frozenset(
    {
        "source",
        "package",
        "authorization",
        "environment",
        "model",
        "device",
        "cache",
        "evaluator",
        "scheduling",
    }
)


def load_heldout_runtime_config(path: str | Path) -> dict[str, object]:
    """Load the closed paper_16 runtime-study contract."""
    payload = _load_json_mapping(Path(path))
    digest = _sha256_bytes(_canonical_json(payload).encode("utf-8"))
    if digest != _LOCKED_CONFIG_SHA256:
        raise ValueError(
            "Held-out runtime config differs from the locked paper_16 contract."
        )
    return payload


def resolve_runtime_inventories(repo_root: str | Path) -> dict[str, dict[str, object]]:
    """Resolve only the official 16-case paper inventory."""
    root = Path(repo_root).resolve()
    path = root / EVAL_CONTRACTS_RELATIVE_PATH
    payload = _load_json_mapping(path)
    contracts = payload.get("contracts")
    if (
        not isinstance(contracts, list)
        or payload.get("default_contract") != PAPER_INVENTORY_ID
    ):
        raise ValueError("paper_16 must be the default evaluation contract.")
    matches = [
        item
        for item in contracts
        if isinstance(item, Mapping) and item.get("name") == PAPER_INVENTORY_ID
    ]
    if len(matches) != 1:
        raise ValueError("Expected exactly one paper_16 evaluation contract.")
    case_ids = _ordered_unique_case_ids(
        matches[0].get("case_ids"), context="paper_16 case_ids"
    )
    if case_ids != list(PAPER_16_CASE_IDS) or case_ids != list(
        OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE
    ):
        raise ValueError("paper_16 differs from official baseline model coverage.")
    return {
        PAPER_INVENTORY_ID: {
            "id": PAPER_INVENTORY_ID,
            "case_ids": case_ids,
            "case_count": 16,
            "source": EVAL_CONTRACTS_RELATIVE_PATH.as_posix(),
            "source_sha256": _sha256_file(path),
            "source_contract": PAPER_INVENTORY_ID,
        }
    }


def resolve_timeout_calibration_contract(
    repo_root: str | Path,
    *,
    paper_case_ids: Sequence[str],
) -> dict[str, object]:
    """Bind the development whitelist and every held-out exclusion."""
    if list(paper_case_ids) != list(PAPER_16_CASE_IDS):
        raise ValueError(
            "Timeout calibration must exclude the exact paper_16 inventory."
        )
    root = Path(repo_root).resolve()
    development_path = root / DEVELOPMENT_INVENTORY_RELATIVE_PATH
    development_payload = _load_json_mapping(development_path)
    development_split = _required_mapping(
        development_payload.get("structural_split"), "development structural_split"
    )
    development_case_ids = _ordered_unique_case_ids(
        development_split.get("train_cv_case_ids"),
        context="development train/CV case IDs",
    )
    heldout_path = root / STRUCTURAL_SPLIT_RELATIVE_PATH
    heldout_payload = _load_json_mapping(heldout_path)
    counts = _required_mapping(
        heldout_payload.get("protocol_counts"), "held-out protocol_counts"
    )
    heldout_case_ids = _ordered_unique_case_ids(
        counts.get("selector_expanded_held_out_case_ids"),
        context="held-out calibration exclusions",
    )
    if (
        not set(paper_case_ids).issubset(heldout_case_ids)
        or "39" not in heldout_case_ids
        or set(development_case_ids) & set(heldout_case_ids)
    ):
        raise ValueError(
            "Development timeout calibration is not disjoint from held-out data."
        )
    return {
        "status": "blocked",
        "blocker": "source_bound_nonheldout_evaluator_and_timeout_calibration",
        "development_inventory": {
            "source": DEVELOPMENT_INVENTORY_RELATIVE_PATH.as_posix(),
            "source_sha256": _sha256_file(development_path),
            "field": "structural_split.train_cv_case_ids",
            "case_ids": development_case_ids,
        },
        "heldout_exclusion": {
            "source": STRUCTURAL_SPLIT_RELATIVE_PATH.as_posix(),
            "source_sha256": _sha256_file(heldout_path),
            "field": "protocol_counts.selector_expanded_held_out_case_ids",
            "case_ids": heldout_case_ids,
        },
        "stale_heldout_smoke_allowed": False,
        "required_scope": HEADLINE_SCOPE,
        "required_evaluator": "source_bound_nonheldout_evaluator",
    }


def official_evaluator_identity(
    *,
    config: Mapping[str, object],
    inventories: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    """Identify the evaluator the study reports through, without importing Torch."""
    raw = _required_mapping(config.get("official_evaluator"), "official_evaluator")
    inventory = _required_mapping(
        inventories.get(PAPER_INVENTORY_ID), PAPER_INVENTORY_ID
    )
    if (
        raw.get("status") != "bound"
        or raw.get("supported_inventory") != PAPER_INVENTORY_ID
        or raw.get("module") != OFFICIAL_EVALUATOR_MODULE
        or raw.get("callable") != OFFICIAL_EVALUATOR_CALLABLE
    ):
        raise ValueError("Official evaluator does not bind paper_16.")
    return {
        "module": OFFICIAL_EVALUATOR_MODULE,
        "callable": OFFICIAL_EVALUATOR_CALLABLE,
        "schema_version": int(raw["schema_version"]),
        "spec_sha256": _require_sha256(raw.get("spec_sha256"), "evaluator spec"),
        "supported_case_ids": list(inventory["case_ids"]),
        "interpbench_gitlink": str(raw["interpbench_gitlink"]),
        "runtime_eval_contract": PAPER_INVENTORY_ID,
        "source_status": "source_bound_paper_16",
    }


def load_learned_checkpoint_bindings(
    paths: Sequence[str | Path],
    *,
    evaluator_identity: Mapping[str, object],
    checkpoint_policy: Mapping[str, object],
) -> list[dict[str, object]]:
    """Load any independently available promoted best seed-0 arm bindings."""
    if (
        checkpoint_policy.get("runtime_seed_id") != 0
        or checkpoint_policy.get("checkpoint_policy") != "best"
        or checkpoint_policy.get("binding_mode") != "independent_per_arm"
    ):
        raise ValueError(
            "Runtime checkpoint policy must bind independent best seed-0 arms."
        )
    bindings: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    seen_arms: set[str] = set()
    seen_indices: set[int] = set()
    campaign_digests: set[str] = set()
    dagformer_count = 0
    required_fields = {
        "schema_version",
        "artifact_kind",
        "binding_id",
        "arm_id",
        "arm_index",
        "seed_id",
        "checkpoint_identity",
        "promotion",
        "source",
        "official_evaluator",
        "runtime_adapter",
        "model_identity",
        "one_time_cost_artifacts",
    }
    for raw_path in paths:
        path = Path(raw_path).resolve()
        payload = _load_json_mapping(path)
        if set(payload) != required_fields:
            raise ValueError(f"Learned arm binding at {path} has noncanonical fields.")
        if (
            _nonnegative_int(payload.get("schema_version"), "binding schema_version")
            != LEARNED_BINDINGS_SCHEMA_VERSION
            or payload.get("artifact_kind") != "heldout_runtime_seed0_arm_binding"
        ):
            raise ValueError("Learned arm binding identity is invalid.")
        binding_id = str(payload.get("binding_id", ""))
        arm_id = str(payload.get("arm_id", ""))
        arm_index = _nonnegative_int(payload.get("arm_index"), "binding arm_index")
        seed_id = payload.get("seed_id")
        if (
            not binding_id
            or not arm_id
            or binding_id in seen_ids
            or arm_id in seen_arms
            or arm_index in seen_indices
            or arm_index >= int(checkpoint_policy["campaign_arm_count"])
            or isinstance(seed_id, bool)
            or not isinstance(seed_id, int)
            or seed_id != 0
        ):
            raise ValueError(
                "Learned runtime bindings must be unique campaign seed-0 arms."
            )
        checkpoint = dict(
            _required_mapping(payload.get("checkpoint_identity"), "checkpoint_identity")
        )
        if set(checkpoint) != {"path", "sha256", "size_bytes"}:
            raise ValueError("Checkpoint identity fields are noncanonical.")
        checkpoint_path = _resolve_under_root(
            path.parent, str(checkpoint["path"])
        ).resolve()
        checkpoint_sha = _require_sha256(checkpoint.get("sha256"), "checkpoint sha256")
        checkpoint_size = _required_positive_int(
            checkpoint.get("size_bytes"), "checkpoint size_bytes"
        )
        if (
            not checkpoint_path.is_file()
            or checkpoint_path.stat().st_size != checkpoint_size
            or _sha256_file(checkpoint_path) != checkpoint_sha
        ):
            raise ValueError("Promoted checkpoint identity does not match disk.")
        checkpoint = {
            "path": str(checkpoint_path),
            "sha256": checkpoint_sha,
            "size_bytes": checkpoint_size,
        }
        promotion = _required_mapping(payload.get("promotion"), "promotion")
        if (
            set(promotion)
            != {
                "checkpoint_policy",
                "strict_metadata_validated",
                "promotion_manifest_sha256",
                "campaign_manifest_sha256",
            }
            or promotion.get("checkpoint_policy") != "best"
            or promotion.get("strict_metadata_validated") is not True
        ):
            raise ValueError("Learned binding lacks strict promoted-best evidence.")
        _require_sha256(
            promotion.get("promotion_manifest_sha256"),
            "promotion manifest sha256",
        )
        campaign_digests.add(
            _require_sha256(
                promotion.get("campaign_manifest_sha256"),
                "campaign manifest sha256",
            )
        )
        binding_source = _required_mapping(payload.get("source"), "binding source")
        if (
            set(binding_source) != {"commit", "source_tree_sha256"}
            or _COMMIT_PATTERN.fullmatch(str(binding_source.get("commit", ""))) is None
        ):
            raise ValueError("Learned binding source identity is invalid.")
        _require_sha256(
            binding_source.get("source_tree_sha256"), "binding source tree"
        )
        if _canonical_json(
            _required_mapping(payload.get("official_evaluator"), "official_evaluator")
        ) != _canonical_json(evaluator_identity):
            raise ValueError(
                "Learned binding does not name the exact official evaluator."
            )
        runtime_adapter = _required_mapping(
            payload.get("runtime_adapter"), "runtime_adapter"
        )
        if (
            set(runtime_adapter)
            != {
                "module",
                "callable",
                "source_path",
                "source_sha256",
                "official_score_vector_delegation",
            }
            or runtime_adapter.get("official_score_vector_delegation") is not True
        ):
            raise ValueError("Learned runtime adapter identity is invalid.")
        adapter_module = str(runtime_adapter.get("module", ""))
        adapter_callable = str(runtime_adapter.get("callable", ""))
        if (
            not adapter_module
            or not all(part.isidentifier() for part in adapter_module.split("."))
            or not adapter_callable.isidentifier()
        ):
            raise ValueError("Learned runtime adapter entrypoint is invalid.")
        adapter_path = _resolve_under_root(
            path.parent, str(runtime_adapter.get("source_path", ""))
        ).resolve()
        adapter_sha = _require_sha256(
            runtime_adapter.get("source_sha256"), "runtime adapter source"
        )
        if not adapter_path.is_file() or _sha256_file(adapter_path) != adapter_sha:
            raise ValueError("Learned runtime adapter source does not match disk.")
        try:
            adapter_tree = ast.parse(adapter_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, SyntaxError) as error:
            raise ValueError("Learned runtime adapter source is invalid.") from error
        if not any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == adapter_callable
            for node in adapter_tree.body
        ):
            raise ValueError("Learned runtime adapter callable is not defined.")
        normalized_runtime_adapter = {
            "module": adapter_module,
            "callable": adapter_callable,
            "source_path": str(adapter_path),
            "source_sha256": adapter_sha,
            "official_score_vector_delegation": True,
        }
        model = _required_mapping(payload.get("model_identity"), "model_identity")
        backend = str(model.get("backend", ""))
        if backend == "dagformer":
            dagformer_count += 1
            if (
                set(model)
                != {
                    "backend",
                    "candidate",
                    "attention_backend",
                    "tau",
                    "operator_identity_sha256",
                    "projection_identity_sha256",
                }
                or model.get("candidate") != "A"
                or model.get("attention_backend") != "factorized"
                or type(model.get("tau")) is not float
                or model.get("tau") != 1.0
            ):
                raise ValueError(
                    "DAGformer bindings require Candidate A factorized tau 1.0."
                )
            _require_sha256(
                model.get("projection_identity_sha256"),
                "DAGformer projection identity",
            )
        elif not backend or set(model) != {"backend", "operator_identity_sha256"}:
            raise ValueError("Learned model identity is noncanonical.")
        _require_sha256(model.get("operator_identity_sha256"), "operator identity")
        one_time = _required_mapping(
            payload.get("one_time_cost_artifacts"), "one_time_cost_artifacts"
        )
        expected_scopes = (
            "training_and_hyperparameter_optimization",
            "feature_bank_materialization",
            "checkpoint_promotion",
        )
        if set(one_time) != set(expected_scopes):
            raise ValueError("One-time cost scopes are noncanonical.")
        normalized_one_time = {
            scope: _normalize_one_time_cost_artifact(
                _required_mapping(
                    one_time.get(scope), f"one_time_cost_artifacts.{scope}"
                ),
                scope=scope,
                root=path.parent,
            )
            for scope in expected_scopes
        }
        seen_ids.add(binding_id)
        seen_arms.add(arm_id)
        seen_indices.add(arm_index)
        bindings.append(
            {
                **payload,
                "checkpoint_identity": checkpoint,
                "runtime_adapter": normalized_runtime_adapter,
                "one_time_cost_artifacts": normalized_one_time,
                "binding_artifact": {
                    "path": str(path),
                    **_file_identity(path),
                },
            }
        )
    if dagformer_count > int(checkpoint_policy["dagformer_arm_count"]):
        raise ValueError(
            "Runtime preparation cannot bind more than six DAGformer arms."
        )
    if (
        len(bindings) == int(checkpoint_policy["campaign_arm_count"])
        and dagformer_count != int(checkpoint_policy["dagformer_arm_count"])
    ):
        raise ValueError(
            "The complete campaign must contain exactly six DAGformer arms."
        )
    if len(campaign_digests) > 1:
        raise ValueError("Learned arm bindings must name one shared campaign manifest.")
    return sorted(bindings, key=lambda item: int(item["arm_index"]))


def _normalize_one_time_cost_artifact(
    artifact: Mapping[str, object],
    *,
    scope: str,
    root: Path,
) -> dict[str, object]:
    if artifact.get("state") == "pending":
        if set(artifact) != {"state", "reason"} or not str(
            artifact.get("reason", "")
        ):
            raise ValueError(f"Pending one-time cost {scope!r} lacks a reason.")
        return dict(artifact)
    if set(artifact) != {"state", "path", "sha256", "size_bytes"} or artifact.get(
        "state"
    ) != "bound":
        raise ValueError(f"One-time cost artifact {scope!r} is noncanonical.")
    path = _resolve_under_root(root, str(artifact.get("path", ""))).resolve()
    sha256 = _require_sha256(
        artifact.get("sha256"), f"one_time_cost_artifacts.{scope}.sha256"
    )
    size_bytes = _required_positive_int(
        artifact.get("size_bytes"), f"one_time_cost_artifacts.{scope}.size_bytes"
    )
    if (
        not path.is_file()
        or path.stat().st_size != size_bytes
        or _sha256_file(path) != sha256
    ):
        raise ValueError(f"One-time cost artifact {scope!r} does not match disk.")
    return {
        "state": "bound",
        "path": str(path),
        "sha256": sha256,
        "size_bytes": size_bytes,
    }


def capture_runtime_source_identity(repo_root: str | Path) -> dict[str, object]:
    """Capture path-free exact source and dependency identity for a dry run."""
    root = Path(repo_root).resolve()
    from scripts.line_graph.utils import build_source_checkout_provenance

    base = build_source_checkout_provenance(root)
    status = _git_text(
        root,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--ignore-submodules=none",
    )
    git_payload = dict(_required_mapping(base.get("git"), "source_checkout.git"))
    git_payload.update(
        {
            "commit": _git_text(root, "rev-parse", "HEAD"),
            "tree": _git_text(root, "rev-parse", "HEAD^{tree}"),
            "branch": _git_text(root, "branch", "--show-current"),
            "dirty": bool(status),
            "worktree_scope": "whole_superproject",
            "untracked_files": "all",
            "status_porcelain_sha256": _sha256_bytes(status.encode("utf-8")),
        }
    )
    dependency_gitlinks = {
        path: _gitlink_at_head(root, path)
        for path in (
            *OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
            EDGE_PRUNING_GITLINK_PATH,
        )
    }
    dependency_worktrees = {
        path: _dependency_checkout_identity(
            root,
            path,
            expected_gitlink=gitlink,
        )
        for path, gitlink in dependency_gitlinks.items()
    }
    return {
        "git": git_payload,
        "source_tree_digest": dict(
            _required_mapping(base.get("source_tree_digest"), "source_tree_digest")
        ),
        "dependency_gitlinks": dependency_gitlinks,
        "dependency_worktrees": dependency_worktrees,
    }


def build_heldout_runtime_plan(
    *,
    repo_root: str | Path,
    learned_binding_paths: Sequence[str | Path] = (),
    source_identity: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build the single-inventory static plan without launching runtime work.

    A repository that carries the configured implementation base commit must
    descend from it. A checkout without that commit in its history has nothing
    to compare against, so the plan records that the comparison did not apply.
    """
    root = Path(repo_root).resolve()
    config = load_heldout_runtime_config(root / DEFAULT_CONFIG_RELATIVE_PATH)
    if config.get("runtime_inventory") != PAPER_INVENTORY_ID:
        raise ValueError("The runtime inventory must be paper_16.")
    inventory = resolve_runtime_inventories(root)[PAPER_INVENTORY_ID]
    evaluator = official_evaluator_identity(
        config=config,
        inventories={PAPER_INVENTORY_ID: inventory},
    )
    source = dict(
        source_identity
        if source_identity is not None
        else capture_runtime_source_identity(root)
    )
    git_payload = _required_mapping(source.get("git"), "source_identity.git")
    implementation_base = str(config["implementation_base_commit"])
    implementation_base_check = _check_implementation_base(
        root,
        base_commit=implementation_base,
        head_commit=str(git_payload.get("commit", "")),
    )
    dependency_gitlinks = _required_mapping(
        source.get("dependency_gitlinks"), "source_identity.dependency_gitlinks"
    )
    if (
        {
            path: dependency_gitlinks.get(path)
            for path in OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS
        }
        != dict(OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS)
        or evaluator["interpbench_gitlink"]
        != OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS["submodules/interpbench"]
    ):
        raise ValueError(
            "Official runtime dependency gitlinks differ from the adapter contract."
        )

    checkpoint_policy = dict(
        _required_mapping(
            config.get("learned_checkpoint_policy"),
            "learned_checkpoint_policy",
        )
    )
    learned_bindings = load_learned_checkpoint_bindings(
        learned_binding_paths,
        evaluator_identity=evaluator,
        checkpoint_policy=checkpoint_policy,
    )
    timeout_calibration = resolve_timeout_calibration_contract(
        root,
        paper_case_ids=inventory["case_ids"],
    )
    timeout_policy = _required_mapping(config.get("timeout_policy"), "timeout_policy")
    if (
        timeout_policy.get("status") != "blocked"
        or timeout_policy.get("launch_blocker_id")
        != "source_bound_nonheldout_timeout_calibration"
        or timeout_policy.get("stale_heldout_smoke_allowed") is not False
        or timeout_policy.get("required_measurement_scope") != HEADLINE_SCOPE
        or timeout_policy.get("required_evaluator_scope")
        != "source_bound_nonheldout_evaluator"
    ):
        raise ValueError("Timeout policy is not the locked fail-closed contract.")
    timeout_calibration.update(
        {
            "derivation": timeout_policy["derivation"],
            "minimum_timeout_seconds": timeout_policy["minimum_timeout_seconds"],
            "maximum_timeout_seconds": timeout_policy["maximum_timeout_seconds"],
        }
    )
    environment_locks = {
        path.as_posix(): _file_identity(root / path)
        for path in ENVIRONMENT_LOCK_RELATIVE_PATHS
    }
    method_contracts = _build_method_contracts(source=source)
    return {
        "schema_version": HELDOUT_RUNTIME_PLAN_SCHEMA_VERSION,
        "artifact_kind": "heldout_runtime_comparison_no_submit_plan",
        "study_id": config["study_id"],
        "implementation_base_commit": implementation_base,
        "implementation_base_check": implementation_base_check,
        "merge_target": config["merge_target"],
        "generation_mode": "static_no_submit",
        "launch_permitted": False,
        "submission_artifacts_provided": False,
        "execution_gates": [
            {
                "id": EXECUTION_BLOCKERS[0],
                "state": "blocked",
                "scope": "every_official_and_available_learned_runtime_cell",
            },
            {
                "id": EXECUTION_BLOCKERS[1],
                "state": "blocked",
                "scope": "exact_integrated_tree_gpu_behavior",
            },
        ],
        "inventory": inventory,
        "method_contracts": method_contracts,
        "measurement": dict(
            _required_mapping(config.get("measurement"), "measurement")
        ),
        "timeout_calibration": timeout_calibration,
        "learned_checkpoint_policy": checkpoint_policy,
        "learned_checkpoint_bindings": learned_bindings,
        "scheduling": dict(
            _required_mapping(config.get("scheduling"), "scheduling")
        ),
        "aggregation": dict(
            _required_mapping(config.get("aggregation"), "aggregation")
        ),
        "failure_policy": dict(
            _required_mapping(config.get("failure_policy"), "failure_policy")
        ),
        "accounting": dict(
            _required_mapping(config.get("one_time_accounting"), "one_time_accounting")
        ),
        "source_identity": source,
        "environment_lock_files": environment_locks,
        "official_model_contract": {
            "repository": OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
            "revision": OFFICIAL_INTERPBENCH_MODEL_REVISION,
            "cache_policy": dict(OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY),
            "sha256_by_case": {
                case_id: dict(files)
                for case_id, files in OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE.items()
            },
        },
        "official_evaluator": evaluator,
    }


def build_candidate_cells(
    plan: Mapping[str, object],
) -> list[dict[str, object]]:
    """Derive the fixed paper_16 prime and measured runtime cells."""
    inventory = _required_mapping(plan.get("inventory"), "plan.inventory")
    if inventory.get("id") != PAPER_INVENTORY_ID:
        raise ValueError("Runtime cells are defined only for paper_16.")
    case_ids = _required_string_sequence(
        inventory.get("case_ids"), "inventory.case_ids"
    )
    if case_ids != list(PAPER_16_CASE_IDS):
        raise ValueError("Runtime plan does not contain the exact paper_16 cases.")
    measurement = _required_mapping(plan.get("measurement"), "plan.measurement")
    raw_cache_regimes = measurement.get("cache_regimes")
    if not isinstance(raw_cache_regimes, list):
        raise ValueError("Plan cache regimes are malformed.")
    cache_regimes = [
        str(_required_mapping(item, "cache_regime")["id"])
        for item in raw_cache_regimes
    ]
    if cache_regimes != [COLD_CACHE_REGIME, WARM_CACHE_REGIME]:
        raise ValueError("Runtime plan cache regimes are not canonical.")
    repetitions = _required_positive_int(
        measurement.get("measured_repetitions_per_cache_regime"),
        "measurement.measured_repetitions_per_cache_regime",
    )
    primes = _required_positive_int(
        measurement.get("warmup_repetitions"), "measurement.warmup_repetitions"
    )
    if repetitions != 5 or primes != 1:
        raise ValueError(
            "Runtime cells require one warm prime and five cold/warm runs."
        )

    cells: list[dict[str, object]] = []
    for method in _candidate_method_rows(plan):
        for case_id in case_ids:
            cells.append(
                _build_candidate_cell(
                    plan=plan,
                    method=method,
                    case_id=case_id,
                    cache_regime=WARM_CACHE_REGIME,
                    cell_role="warmup",
                    repetition_index=1,
                )
            )
            for cache_regime in cache_regimes:
                for repetition_index in range(1, repetitions + 1):
                    cells.append(
                        _build_candidate_cell(
                            plan=plan,
                            method=method,
                            case_id=case_id,
                            cache_regime=cache_regime,
                            cell_role="measured",
                            repetition_index=repetition_index,
                        )
                    )
    identities = [str(cell["cell_id"]) for cell in cells]
    if len(identities) != len(set(identities)):
        raise RuntimeError("Candidate runtime cell identities are not unique.")
    return cells


def write_no_submit_package(
    output_root: str | Path,
    plan: Mapping[str, object],
    *,
    repo_root: str | Path,
) -> dict[str, object]:
    """Write one authenticated JSON package containing no submission artifacts."""
    source_root = Path(repo_root).resolve()
    root = Path(output_root).resolve()
    if _path_is_within(root, source_root):
        raise ValueError("No-submit package output must be outside the source tree.")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"No-submit package destination is not empty: {root}")

    expected = _rebuild_static_plan(source_root, plan)
    if _canonical_json(plan) != _canonical_json(expected):
        raise ValueError(
            "No-submit plan differs from the exact current source contract."
        )
    cells = build_candidate_cells(expected)
    payload = {
        "schema_version": 1,
        "artifact_kind": "heldout_runtime_no_submit_package",
        "study_plan": expected,
    }
    root.mkdir(parents=True, exist_ok=True)
    package_path = root / PACKAGE_FILENAME
    _atomic_write_json(package_path, payload)
    package_identity = _file_identity(package_path)
    return {
        "generation_mode": expected["generation_mode"],
        "launch_permitted": False,
        "submission_artifacts_provided": False,
        "package_path": str(package_path),
        "package_sha256": package_identity["sha256"],
        "package_size_bytes": package_identity["size_bytes"],
        "planned_cell_count": len(cells),
        "execution_ready_observation_count": sum(
            cell["cell_state"] != "blocked" for cell in cells
        ),
        "available_learned_arm_count": len(
            _required_sequence(
                expected.get("learned_checkpoint_bindings"),
                "learned_checkpoint_bindings",
            )
        ),
    }


def collect_packaged_runtime_observations(
    *,
    repo_root: str | Path,
    package_root: str | Path,
    package_sha256: str,
    authorization_receipt: str | Path,
    authorization_sha256: str,
    observations_root: str | Path,
) -> dict[str, object]:
    """Authenticate one package and receipt before collecting all planned results."""
    source_root = Path(repo_root).resolve()
    observation_root = Path(observations_root).resolve()
    if _path_is_within(observation_root, source_root):
        raise ValueError("Raw runtime observations must be outside the source tree.")
    authenticated = load_authenticated_runtime_package(
        repo_root=source_root,
        package_root=package_root,
        package_sha256=package_sha256,
    )
    root = Path(package_root).resolve()
    if _paths_overlap(root, observation_root):
        raise ValueError("Package and raw observation roots must be disjoint.")
    plan = _required_mapping(authenticated.get("study_plan"), "study_plan")
    cells = _required_sequence(authenticated.get("cells"), "cells")
    package = dict(_required_mapping(authenticated.get("package"), "package"))
    authorization_path = Path(authorization_receipt).resolve()
    if _paths_overlap(authorization_path, root) or _paths_overlap(
        authorization_path,
        observation_root,
    ):
        raise ValueError(
            "Authorization receipt, package, and raw observation roots must be disjoint."
        )
    authorization = load_execution_authorization(
        repo_root=source_root,
        receipt_path=authorization_path,
        receipt_sha256=authorization_sha256,
        package=package,
        plan=plan,
        cells=[_required_mapping(cell, "cell") for cell in cells],
    )
    collection = collect_runtime_observations(
        plan=plan,
        cells=[_required_mapping(cell, "cell") for cell in cells],
        observations_root=observation_root,
        package_identity=package,
        authorization_identity=_required_mapping(
            authorization.get("identity"),
            "authorization identity",
        ),
        authorized_cells=_required_mapping(
            authorization.get("authorized_cells"),
            "authorized cells",
        ),
    )
    return {
        **collection,
        "package": package,
        "authorization": dict(
            _required_mapping(authorization.get("identity"), "authorization identity")
        ),
    }


def load_authenticated_runtime_package(
    *,
    repo_root: str | Path,
    package_root: str | Path,
    package_sha256: str,
) -> dict[str, object]:
    """Authenticate and rebuild one no-submit package from the current source."""
    source_root = Path(repo_root).resolve()
    root = Path(package_root).resolve()
    if _path_is_within(root, source_root):
        raise ValueError("No-submit package input must be outside the source tree.")
    entries = list(root.iterdir()) if root.is_dir() else []
    if (
        len(entries) != 1
        or entries[0].name != PACKAGE_FILENAME
        or not entries[0].is_file()
    ):
        raise ValueError(f"Package root must contain only {PACKAGE_FILENAME}.")
    path = entries[0]
    data = path.read_bytes()
    expected_digest = _require_sha256(package_sha256, "external package sha256")
    if _sha256_bytes(data) != expected_digest:
        raise ValueError("Package bytes do not match the external SHA-256.")
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Package JSON is invalid: {error}") from error
    payload = _required_mapping(raw, "package")
    if set(payload) != {"schema_version", "artifact_kind", "study_plan"}:
        raise ValueError("Package fields are noncanonical.")
    if (
        _nonnegative_int(payload.get("schema_version"), "package schema_version") != 1
        or payload.get("artifact_kind") != "heldout_runtime_no_submit_package"
    ):
        raise ValueError("Package identity is invalid.")
    plan = _required_mapping(payload.get("study_plan"), "package.study_plan")
    expected = _rebuild_static_plan(source_root, plan)
    if _canonical_json(plan) != _canonical_json(expected):
        raise ValueError(
            "Packaged plan differs from the exact current source contract."
        )
    cells = build_candidate_cells(expected)
    return {
        "study_plan": expected,
        "cells": cells,
        "package": {
            "sha256": expected_digest,
            "size_bytes": len(data),
        },
    }


def load_execution_authorization(
    *,
    repo_root: str | Path,
    receipt_path: str | Path,
    receipt_sha256: str,
    package: Mapping[str, object],
    plan: Mapping[str, object],
    cells: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Authenticate one external receipt and derive its immutable executable cells."""
    source_root = Path(repo_root).resolve()
    path = Path(receipt_path).resolve()
    if _path_is_within(path, source_root):
        raise ValueError("Execution authorization must remain outside the source tree.")
    if path.is_symlink() or not path.is_file():
        raise ValueError("Execution authorization must be one regular file.")
    data = path.read_bytes()
    observed_sha256 = _sha256_bytes(data)
    if observed_sha256 != _require_sha256(
        receipt_sha256,
        "external authorization sha256",
    ):
        raise ValueError("Execution authorization bytes do not match the external SHA-256.")
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Execution authorization JSON is invalid: {error}") from error
    payload = _required_mapping(raw, "execution authorization")
    canonical_bytes = (
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    if data != canonical_bytes:
        raise ValueError("Execution authorization must use canonical JSON encoding.")
    authorized_items = _parse_execution_authorization_payload(
        payload,
        package=package,
        plan=plan,
    )
    planned_by_id = {str(cell.get("cell_id", "")): dict(cell) for cell in cells}
    if (
        not planned_by_id
        or "" in planned_by_id
        or len(planned_by_id) != len(cells)
    ):
        raise ValueError("Runtime plan cells do not have unique nonempty identities.")
    authorized_cells: dict[str, dict[str, object]] = {}
    for cell_id, item in authorized_items.items():
        planned = planned_by_id.get(cell_id)
        if planned is None:
            raise ValueError("Execution authorization names an unplanned cell.")
        if item["planned_cell_sha256"] != _sha256_bytes(
            _canonical_json(planned).encode("utf-8")
        ):
            raise ValueError("Execution authorization cell identity was tampered.")
        if planned.get("method_family") == EDGE_PRUNING_FAMILY:
            raise ValueError("Edge Pruning remains unavailable for this runtime study.")
        authorized_cells[cell_id] = _authorized_runtime_cell(
            planned,
            authorization_item=item,
        )
    return {
        "identity": {
            "sha256": observed_sha256,
            "size_bytes": len(data),
            "payload": dict(payload),
        },
        "authorized_cells": authorized_cells,
    }


def validate_runtime_application_timeout(
    value: object,
    *,
    plan: Mapping[str, object],
) -> int:
    """Require an authorized application timeout within calibrated plan bounds."""
    timeout = _required_positive_int(value, "authorization application_timeout_seconds")
    calibration = _required_mapping(
        plan.get("timeout_calibration"),
        "plan.timeout_calibration",
    )
    minimum = _required_positive_int(
        calibration.get("minimum_timeout_seconds"),
        "timeout_calibration.minimum_timeout_seconds",
    )
    maximum = _required_positive_int(
        calibration.get("maximum_timeout_seconds"),
        "timeout_calibration.maximum_timeout_seconds",
    )
    if minimum > maximum or not minimum <= timeout <= maximum:
        raise ValueError(
            "Authorization application timeout is outside calibrated plan bounds."
        )
    return timeout


def _parse_execution_authorization_payload(
    payload: Mapping[str, object],
    *,
    package: Mapping[str, object],
    plan: Mapping[str, object],
) -> dict[str, dict[str, object]]:
    if set(payload) != {
        "schema_version",
        "artifact_kind",
        "package",
        "source_identity",
        "execution_gates",
        "authorized_cells",
    } or (
        payload.get("schema_version") != EXECUTION_AUTHORIZATION_SCHEMA_VERSION
        or payload.get("artifact_kind")
        != "heldout_runtime_execution_authorization"
    ):
        raise ValueError("Execution authorization schema is invalid.")
    if _canonical_json(
        _required_mapping(payload.get("package"), "authorization.package")
    ) != _canonical_json(package):
        raise ValueError("Execution authorization names a different package.")
    if _canonical_json(
        _required_mapping(payload.get("source_identity"), "authorization.source")
    ) != _canonical_json(
        _required_mapping(plan.get("source_identity"), "plan.source_identity")
    ):
        raise ValueError("Execution authorization names a different source identity.")
    gates = _required_mapping(
        payload.get("execution_gates"),
        "authorization.execution_gates",
    )
    if set(gates) != set(EXECUTION_BLOCKERS):
        raise ValueError("Execution authorization does not resolve both required gates.")
    for gate_id in EXECUTION_BLOCKERS:
        gate = _required_mapping(gates.get(gate_id), f"execution_gates.{gate_id}")
        if set(gate) != {"state", "evidence_sha256"} or gate.get("state") != "passed":
            raise ValueError("Execution authorization gate evidence is noncanonical.")
        _require_sha256(gate.get("evidence_sha256"), f"execution_gates.{gate_id}")
    authorized: dict[str, dict[str, object]] = {}
    for raw_item in _required_sequence(
        payload.get("authorized_cells"),
        "authorization.authorized_cells",
    ):
        item = _required_mapping(raw_item, "authorized cell")
        if set(item) != {
            "cell_id",
            "planned_cell_sha256",
            "application_timeout_seconds",
        }:
            raise ValueError("Authorized cell fields are noncanonical.")
        cell_id = str(item.get("cell_id", ""))
        if not cell_id or cell_id in authorized:
            raise ValueError("Execution authorization contains duplicate cell identities.")
        authorized[cell_id] = {
            "cell_id": cell_id,
            "planned_cell_sha256": _require_sha256(
                item.get("planned_cell_sha256"),
                "authorization planned_cell_sha256",
            ),
            "application_timeout_seconds": validate_runtime_application_timeout(
                item.get("application_timeout_seconds"),
                plan=plan,
            ),
        }
    if not authorized:
        raise ValueError("Execution authorization does not authorize any cells.")
    return authorized


def _authorized_runtime_cell(
    planned: Mapping[str, object],
    *,
    authorization_item: Mapping[str, object],
) -> dict[str, object]:
    executable = dict(planned)
    executable.update(
        {
            "cell_state": "ready_after_global_gates",
            "blockers": [],
            "reportable": planned.get("cell_role") == "measured",
            "planned_cell_sha256": authorization_item["planned_cell_sha256"],
            "application_timeout_seconds": authorization_item[
                "application_timeout_seconds"
            ],
        }
    )
    return executable


def _rebuild_static_plan(
    repo_root: Path,
    plan: Mapping[str, object],
) -> dict[str, object]:
    if (
        plan.get("generation_mode") != "static_no_submit"
        or plan.get("launch_permitted") is not False
        or plan.get("submission_artifacts_provided") is not False
    ):
        raise ValueError("Runtime package must remain an exact no-submit plan.")
    raw_bindings = _required_sequence(
        plan.get("learned_checkpoint_bindings"),
        "learned_checkpoint_bindings",
    )
    binding_paths = [
        str(
            _required_mapping(
                _required_mapping(binding, "learned binding").get("binding_artifact"),
                "binding_artifact",
            )["path"]
        )
        for binding in raw_bindings
    ]
    fresh_source = capture_runtime_source_identity(repo_root)
    return build_heldout_runtime_plan(
        repo_root=repo_root,
        learned_binding_paths=binding_paths,
        source_identity=fresh_source,
    )


def collect_runtime_observations(
    *,
    plan: Mapping[str, object],
    cells: Sequence[Mapping[str, object]],
    observations_root: str | Path,
    package_identity: Mapping[str, object] | None = None,
    authorization_identity: Mapping[str, object] | None = None,
    authorized_cells: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Collect cells without dropping blocked, failed, missing, or extra rows."""
    root = Path(observations_root)
    evaluator = _required_mapping(plan.get("official_evaluator"), "official_evaluator")
    collected: list[dict[str, object]] = []
    planned_paths: set[Path] = set()
    authorized_by_id = (
        {
            str(cell_id): dict(_required_mapping(value, "authorized cell"))
            for cell_id, value in authorized_cells.items()
        }
        if authorized_cells is not None
        else {}
    )
    if (authorization_identity is None) != (authorized_cells is None):
        raise ValueError(
            "Collection requires authorization identity and authorized cells together."
        )
    for raw_cell in cells:
        cell = dict(raw_cell)
        cell_id = str(cell.get("cell_id", ""))
        path = root / f"{cell_id}.json"
        planned_paths.add(_lexical_absolute_path(path))
        validation_cell = authorized_by_id.get(cell_id, cell)
        if cell.get("cell_state") == "blocked" and cell_id not in authorized_by_id:
            if path.exists() or path.is_symlink():
                collected.append(
                    {
                        "cell_id": cell_id,
                        "state": "invalid_artifact",
                        "failure": {
                            "type": "unexpected_blocked_cell_artifact",
                            "message": "blocked cells must not emit observations",
                        },
                        "artifact": _safe_artifact_identity(path),
                        "observation": None,
                    }
                )
            else:
                collected.append(
                    {
                        "cell_id": cell_id,
                        "state": "blocked",
                        "blockers": list(cell.get("blockers", [])),
                        "observation": None,
                    }
                )
            continue
        if not path.exists() and not path.is_symlink():
            collected.append(
                {
                    "cell_id": cell_id,
                    "state": "missing",
                    "failure": {
                        "type": "missing",
                        "message": "observation file missing",
                    },
                    "observation": None,
                }
            )
            continue
        if path.is_symlink() or not path.is_file():
            collected.append(
                {
                    "cell_id": cell_id,
                    "state": "invalid_artifact",
                    "failure": {
                        "type": "planned_artifact_not_regular_file",
                        "message": "planned observation path is not a regular file",
                    },
                    "artifact": _safe_artifact_identity(path),
                    "observation": None,
                }
            )
            continue
        raw_observation: dict[str, object] | None = None
        try:
            raw_observation = _load_json_mapping(path)
            observation = _validate_observation(
                raw_observation,
                cell=validation_cell,
                evaluator_identity=evaluator,
                plan=plan,
                package_identity=package_identity,
                authorization_identity=authorization_identity,
            )
        except (OSError, TypeError, ValueError) as error:
            collected.append(
                {
                    "cell_id": cell_id,
                    "state": "invalid_artifact",
                    "failure": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                    "reported_state": (
                        raw_observation.get("state")
                        if isinstance(raw_observation, Mapping)
                        else None
                    ),
                    "artifact": _safe_artifact_identity(path),
                    "observation": None,
                }
            )
            continue
        collected.append(
            {
                "cell_id": cell_id,
                "state": observation["state"],
                "artifact": _file_identity(path),
                "observation": observation,
            }
        )
    if root.is_dir():
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if _lexical_absolute_path(path) in planned_paths:
                continue
            collected.append(
                {
                    "cell_id": (
                        "unplanned_"
                        + _sha256_bytes(
                            str(path.relative_to(root)).encode("utf-8")
                        )[:16]
                    ),
                    "state": "invalid_artifact",
                    "failure": {
                        "type": "unplanned_artifact",
                        "message": "artifact does not correspond to a planned cell",
                    },
                    "artifact": {
                        "relative_path": path.relative_to(root).as_posix(),
                        **_safe_artifact_identity(path),
                    },
                    "observation": None,
                }
            )

    authorization_sha256s = {
        str(
            _required_mapping(
                _required_mapping(
                    _required_mapping(row.get("observation"), "observation").get(
                        "provenance"
                    ),
                    "observation.provenance",
                ).get("authorization"),
                "observation.provenance.authorization",
            )["sha256"]
        )
        for row in collected
        if isinstance(row.get("observation"), Mapping)
    }
    if len(authorization_sha256s) > 1:
        for row in collected:
            if not isinstance(row.get("observation"), Mapping):
                continue
            row.update(
                {
                    "state": "invalid_artifact",
                    "failure": {
                        "type": "inconsistent_execution_authorization",
                        "message": (
                            "Runtime observations do not share one authenticated "
                            "execution authorization."
                        ),
                    },
                    "observation": None,
                }
            )

    state_counts = Counter(str(row["state"]) for row in collected)
    aggregates = _aggregate_complete_observations(
        plan=plan, cells=cells, rows=collected
    )
    gpu_cost_accounting = _aggregate_gpu_cost_accounting(collected)
    return {
        "schema_version": HELDOUT_RUNTIME_COLLECTION_SCHEMA_VERSION,
        "artifact_kind": "heldout_runtime_observation_collection",
        "study_id": plan.get("study_id"),
        "state_counts": dict(sorted(state_counts.items())),
        "imputation": "none",
        "observations": collected,
        "aggregates": aggregates,
        "gpu_cost_accounting": gpu_cost_accounting,
    }


def validate_runtime_observation(
    payload: Mapping[str, object],
    *,
    plan: Mapping[str, object],
    cell: Mapping[str, object],
    package_identity: Mapping[str, object],
    authorization_identity: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Validate one observation against its exact plan cell."""
    evaluator = _required_mapping(
        plan.get("official_evaluator"),
        "official_evaluator",
    )
    return _validate_observation(
        payload,
        cell=cell,
        evaluator_identity=evaluator,
        plan=plan,
        package_identity=package_identity,
        authorization_identity=authorization_identity,
    )


def runtime_hardware_identity(
    *,
    environment: Mapping[str, object],
    device: Mapping[str, object],
) -> dict[str, str]:
    """Derive stable hardware-class keys without instance hostnames or UUIDs."""
    host_class_payload = {
        "platform": str(device.get("platform", "")),
        "machine": str(device.get("machine", "")),
    }
    if not all(host_class_payload.values()):
        raise ValueError("Hardware class requires platform and machine identities.")
    hostname = str(device.get("hostname", ""))
    if not hostname:
        raise ValueError("Hardware instance provenance requires a hostname.")
    host_class_key = _sha256_bytes(
        _canonical_json(host_class_payload).encode("utf-8")
    )
    hardware_class_payload = {
        "host_class_key": host_class_key,
        "driver_version": str(device.get("driver_version", "")),
        "cuda_runtime_version": str(device.get("cuda_runtime_version", "")),
        "gpu_models": list(
            _required_string_sequence(device.get("gpu_models"), "gpu_models")
        ),
        "total_memory_bytes": list(
            _required_sequence(device.get("total_memory_bytes"), "total_memory_bytes")
        ),
        "compute_capabilities": list(
            _required_string_sequence(
                device.get("compute_capabilities"), "compute_capabilities"
            )
        ),
        "environment": dict(environment),
    }
    return {
        "host_class_key": host_class_key,
        "host_instance_key": _sha256_bytes(hostname.encode("utf-8")),
        "hardware_class_key": _sha256_bytes(
            _canonical_json(hardware_class_payload).encode("utf-8")
        ),
    }


def _check_implementation_base(
    root: Path,
    *,
    base_commit: str,
    head_commit: str,
) -> dict[str, object]:
    """Require descent from the configured base commit wherever that is decidable.

    Descent is only a question a repository holding ``base_commit`` can answer.
    Where the commit is absent, or ``root`` carries no repository at all, the
    check reports that it did not apply instead of asserting a lineage nobody
    can observe.
    """
    presence = _base_commit_presence(root, base_commit)
    if presence != "present":
        return {
            "status": "not_applicable",
            "base_commit_presence": presence,
            "descended_from_base": None,
        }
    if not _is_ancestor(root, base_commit, head_commit):
        raise ValueError("Current source is not descended from the required main base.")
    return {
        "status": "verified",
        "base_commit_presence": presence,
        "descended_from_base": True,
    }


def _build_method_contracts(
    *,
    source: Mapping[str, object],
) -> dict[str, object]:
    source_gitlinks = _required_mapping(
        source.get("dependency_gitlinks"), "source.dependency_gitlinks"
    )
    official_methods = [
        {
            "method_id": method_id,
            "method_label": OFFICIAL_BASELINE_METHOD_LABELS[method_id],
            "reported_variant": OFFICIAL_BASELINE_REPORTED_VARIANTS[method_id],
            "family": OFFICIAL_BASELINE_FAMILY,
            "adapter": {
                "module": "mi.evaluation.official_interpbench_baselines",
                "callable": "run_official_interpbench_baseline",
                "cli": OFFICIAL_BASELINE_RUNNER,
                "official_entrypoint": OFFICIAL_RUNNER_ENTRYPOINT,
                "dependency_gitlinks": dict(OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS),
            },
        }
        for method_id in SUPPORTED_OFFICIAL_BASELINE_METHODS
    ]
    edge_adapter = {
        "cli": EDGE_PRUNING_RUNNER,
        "dependency_gitlink_path": EDGE_PRUNING_GITLINK_PATH,
        "dependency_gitlink": source_gitlinks.get(EDGE_PRUNING_GITLINK_PATH),
        "required_dependency_gitlink": PINNED_MIB_EDGE_PRUNING_GITLINK,
        "reference": "hannamw/MIB-circuit-track",
    }
    return {
        "official_interpbench": official_methods,
        "circuit_learning": {
            "family": CIRCUIT_LEARNING_FAMILY,
            "binding_mode": "independent_promoted_seed0_arm_receipts",
            "runtime_adapter_contract": {
                "complete_score_vector_delegation": True,
                "official_evaluation_artifact_required": True,
                "checkpoint_content_identity_required": True,
            },
        },
        "edge_pruning": {
            "family": EDGE_PRUNING_FAMILY,
            "interpbench_comparable": False,
            "candidate_case_cells": 0,
            "adapter": edge_adapter,
            "unavailability_cell": {
                "cell_id": "edge_pruning__unavailable",
                "cell_role": "method_unavailability",
                "state": "unavailable",
                "reason": "no_fidelity_cleared_pinned_mib_interpbench_adapter",
                "submission_command": None,
            },
        },
    }


def _candidate_method_rows(plan: Mapping[str, object]) -> list[dict[str, object]]:
    contracts = _required_mapping(plan.get("method_contracts"), "method_contracts")
    raw_official = _required_sequence(
        contracts.get("official_interpbench"), "official method contracts"
    )
    rows = [dict(_required_mapping(item, "official method")) for item in raw_official]
    raw_bindings = _required_sequence(
        plan.get("learned_checkpoint_bindings"),
        "learned_checkpoint_bindings",
    )
    for binding in raw_bindings:
        resolved = _required_mapping(binding, "learned binding")
        rows.append(
            {
                "method_id": f"circuit_learning__{resolved['binding_id']}",
                "method_label": f"Circuit Learning ({resolved['binding_id']})",
                "family": CIRCUIT_LEARNING_FAMILY,
                "binding": dict(resolved),
            }
        )
    return rows


def _build_candidate_cell(
    *,
    plan: Mapping[str, object],
    method: Mapping[str, object],
    case_id: str,
    cache_regime: str,
    cell_role: str,
    repetition_index: int,
) -> dict[str, object]:
    method_id = str(method["method_id"])
    identity = {
        "inventory_id": PAPER_INVENTORY_ID,
        "method_id": method_id,
        "case_id": case_id,
        "cache_regime": cache_regime,
        "cell_role": cell_role,
        "repetition_index": repetition_index,
    }
    cell_id = (
        "cell_"
        + hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()[:20]
    )
    family = str(method["family"])
    evaluator = _required_mapping(plan.get("official_evaluator"), "official_evaluator")
    binding = (
        _required_mapping(method.get("binding"), "learned binding")
        if family == CIRCUIT_LEARNING_FAMILY
        else None
    )
    command_template = (
        _official_command_template(
            method_id=method_id,
            case_id=case_id,
            evaluator=evaluator,
        )
        if family == OFFICIAL_BASELINE_FAMILY
        else {
            "runtime_adapter": dict(
                _required_mapping(
                    binding.get("runtime_adapter"), "runtime_adapter"
                )
            ),
            "checkpoint_identity": dict(
                _required_mapping(
                    binding.get("checkpoint_identity"), "checkpoint_identity"
                )
            ),
            "submission_command": None,
        }
    )
    return {
        "schema_version": HELDOUT_RUNTIME_CELL_SCHEMA_VERSION,
        "cell_id": cell_id,
        **identity,
        "method_family": family,
        "method_label": method["method_label"],
        "binding_id": (
            binding["binding_id"]
            if binding is not None
            else None
        ),
        "cell_state": "blocked",
        "blockers": list(EXECUTION_BLOCKERS),
        "reportable": False,
        "application_timeout_seconds": None,
        "command_template": command_template,
    }


def _official_command_template(
    *,
    method_id: str,
    case_id: str,
    evaluator: Mapping[str, object],
) -> dict[str, object]:
    if evaluator.get("runtime_eval_contract") != PAPER_INVENTORY_ID:
        raise ValueError("Official runtime commands require the paper_16 evaluator.")
    return {
        "argv": [
            "python",
            "-u",
            OFFICIAL_BASELINE_RUNNER,
            "--methods",
            method_id,
            "--case-ids",
            case_id,
            "--interpbench-eval-contract",
            PAPER_INVENTORY_ID,
            "--device",
            "cuda:0",
            "--runner-output-root",
            "{unique_runner_output_root}",
            "--model-cache-dir",
            "{validated_model_cache_dir}",
            "--output",
            "{runtime_artifact_path}",
        ],
        "delegates_to_existing_official_adapter": True,
        "submission_command": None,
    }


def _validate_observation(
    payload: Mapping[str, object],
    *,
    cell: Mapping[str, object],
    evaluator_identity: Mapping[str, object],
    plan: Mapping[str, object],
    package_identity: Mapping[str, object] | None = None,
    authorization_identity: Mapping[str, object] | None = None,
) -> dict[str, object]:
    if (
        _nonnegative_int(
            payload.get("schema_version"), "observation schema_version"
        )
        != HELDOUT_RUNTIME_OBSERVATION_SCHEMA_VERSION
    ):
        raise ValueError("Runtime observation has an unsupported schema version.")
    if payload.get("cell_id") != cell.get("cell_id"):
        raise ValueError(
            "Runtime observation cell identity does not match its plan cell."
        )
    state = str(payload.get("state", ""))
    if state not in {_SUCCESS_STATE, *_FAILURE_STATES}:
        raise ValueError("Runtime observation has an invalid state.")
    failure: Mapping[str, object] | None = None
    if state != _SUCCESS_STATE:
        failure = _required_mapping(payload.get("failure"), "observation.failure")
        if not isinstance(failure.get("type"), str) or not failure.get("type"):
            raise ValueError("Failed runtime observation lacks a failure type.")
    provenance = _validate_observation_provenance(
        payload.get("provenance"),
        plan=plan,
        cell=cell,
        evaluator_identity=evaluator_identity,
        package_identity=package_identity,
        authorization_identity=authorization_identity,
    )
    is_measured = cell.get("cell_role") == "measured"
    require_complete_supplemental = state == _SUCCESS_STATE and is_measured
    resources = _validate_resources(
        payload.get("resources"),
        provenance=provenance,
        require_complete=require_complete_supplemental,
    )
    gpu_cost = _validate_gpu_cost(
        payload.get("gpu_cost"),
        provenance=provenance,
        require_complete=require_complete_supplemental,
    )
    if state == _SUCCESS_STATE:
        if not is_measured:
            if payload.get("headline") not in (None, {}):
                raise ValueError(
                    "Warmup observations must not contain a headline value."
                )
            stages = _validate_stage_timings(
                payload.get("supplemental_stages", {}),
                require_complete=False,
            )
            return dict(payload) | {
                "headline": None,
                "supplemental_stages": stages,
                "resources": resources,
                "gpu_cost": gpu_cost,
                "provenance": dict(provenance),
            }
        headline = _required_mapping(payload.get("headline"), "observation.headline")
        if (
            headline.get("field") != HEADLINE_FIELD
            or headline.get("scope") != HEADLINE_SCOPE
            or headline.get("cuda_synchronized") is not True
            or headline.get("includes_fresh_process_and_model_or_checkpoint_startup")
            is not True
            or headline.get("method_boundary") != "identical"
        ):
            raise ValueError("Runtime observation headline contract is invalid.")
        seconds = _finite_nonnegative_float(
            headline.get("seconds"), "observation.headline.seconds"
        )
        if float(gpu_cost["allocation_elapsed_seconds"]) < seconds:
            raise ValueError(
                "GPU allocation elapsed time cannot be below the headline."
            )
        normalized_stages = _validate_stage_timings(
            payload.get("supplemental_stages"),
            require_complete=True,
        )
        return dict(payload) | {
            "headline": dict(headline) | {"seconds": seconds},
            "supplemental_stages": normalized_stages,
            "resources": resources,
            "gpu_cost": gpu_cost,
            "provenance": dict(provenance),
        }
    if payload.get("headline") not in (None, {}):
        raise ValueError(
            "Failed runtime observations must not contain a headline value."
        )
    stages = _validate_stage_timings(
        payload.get("supplemental_stages", {}),
        require_complete=False,
    )
    return dict(payload) | {
        "failure": dict(_required_mapping(failure, "observation.failure")),
        "supplemental_stages": stages,
        "resources": resources,
        "gpu_cost": gpu_cost,
        "provenance": dict(provenance),
    }


def _validate_observation_provenance(
    value: object,
    *,
    plan: Mapping[str, object],
    cell: Mapping[str, object],
    evaluator_identity: Mapping[str, object],
    package_identity: Mapping[str, object] | None,
    authorization_identity: Mapping[str, object] | None,
) -> dict[str, object]:
    provenance = _required_mapping(value, "observation.provenance")
    missing = sorted(_REQUIRED_PROVENANCE_FIELDS - set(provenance))
    if missing:
        raise ValueError(f"Runtime observation lacks provenance: {missing}.")

    package = _required_mapping(provenance.get("package"), "provenance.package")
    normalized_package = {
        "sha256": _require_sha256(
            package.get("sha256"), "provenance.package.sha256"
        ),
        "size_bytes": _required_positive_int(
            package.get("size_bytes"), "provenance.package.size_bytes"
        ),
    }
    if set(package) != set(normalized_package):
        raise ValueError("Runtime observation package identity is noncanonical.")
    if package_identity is not None and _canonical_json(normalized_package) != (
        _canonical_json(package_identity)
    ):
        raise ValueError(
            "Runtime observation package identity does not match the authenticated package."
        )
    authorization = _required_mapping(
        provenance.get("authorization"), "provenance.authorization"
    )
    normalized_authorization = validate_execution_authorization_identity(
        authorization,
        package_identity=normalized_package,
        plan=plan,
        cell=cell,
    )
    if authorization_identity is not None and _canonical_json(
        normalized_authorization
    ) != _canonical_json(authorization_identity):
        raise ValueError(
            "Runtime observation authorization identity does not match its receipt."
        )

    expected_source = _required_mapping(
        plan.get("source_identity"),
        "plan.source_identity",
    )
    expected_git = _required_mapping(expected_source.get("git"), "source_identity.git")
    expected_tree_digest = _required_mapping(
        expected_source.get("source_tree_digest"),
        "source_identity.source_tree_digest",
    )
    source = _required_mapping(provenance.get("source"), "provenance.source")
    if (
        source.get("commit") != expected_git.get("commit")
        or source.get("tree") != expected_git.get("tree")
        or source.get("source_tree_sha256") != expected_tree_digest.get("sha256")
        or _canonical_json(
            _required_mapping(
                source.get("dependency_gitlinks"),
                "provenance.source.dependency_gitlinks",
            )
        )
        != _canonical_json(
            _required_mapping(
                expected_source.get("dependency_gitlinks"),
                "source_identity.dependency_gitlinks",
            )
        )
    ):
        raise ValueError(
            "Runtime observation source provenance does not match the plan."
        )

    environment = _required_mapping(
        provenance.get("environment"),
        "provenance.environment",
    )
    if _canonical_json(
        _required_mapping(
            environment.get("lock_files"),
            "provenance.environment.lock_files",
        )
    ) != _canonical_json(
        _required_mapping(
            plan.get("environment_lock_files"),
            "plan.environment_lock_files",
        )
    ):
        raise ValueError("Runtime observation environment locks do not match the plan.")
    for field in ("python_version", "torch_version", "cuda_runtime_version"):
        if not str(environment.get(field, "")):
            raise ValueError(f"Runtime observation environment lacks {field}.")
    _require_sha256(
        environment.get("packages_sha256"),
        "provenance.environment.packages_sha256",
    )

    scheduling = _required_mapping(
        provenance.get("scheduling"),
        "provenance.scheduling",
    )
    expected_scheduling = _required_mapping(
        _required_mapping(plan.get("scheduling"), "plan.scheduling").get(
            "full_runtime"
        ),
        "plan.scheduling.full_runtime",
    )
    if _canonical_json(scheduling) != _canonical_json(expected_scheduling):
        raise ValueError("Runtime observation scheduling differs from the plan.")

    model = _required_mapping(provenance.get("model"), "provenance.model")
    family = str(cell.get("method_family", ""))
    if family == OFFICIAL_BASELINE_FAMILY:
        model_contract = _required_mapping(
            plan.get("official_model_contract"),
            "plan.official_model_contract",
        )
        hashes_by_case = _required_mapping(
            model_contract.get("sha256_by_case"),
            "official_model_contract.sha256_by_case",
        )
        case_id = str(cell.get("case_id", ""))
        expected_files = _required_mapping(
            hashes_by_case.get(case_id),
            f"official model files for case {case_id}",
        )
        if (
            model.get("kind") != "official_interpbench_model"
            or model.get("repository") != model_contract.get("repository")
            or model.get("revision") != model_contract.get("revision")
            or model.get("case_id") != case_id
            or _canonical_json(
                _required_mapping(model.get("files"), "provenance.model.files")
            )
            != _canonical_json(expected_files)
        ):
            raise ValueError("Official model provenance does not match the plan cell.")
    elif family == CIRCUIT_LEARNING_FAMILY:
        method_id = str(cell.get("method_id", ""))
        prefix = "circuit_learning__"
        binding_id = method_id[len(prefix) :] if method_id.startswith(prefix) else ""
        raw_bindings = plan.get("learned_checkpoint_bindings")
        if not isinstance(raw_bindings, list):
            raise ValueError("Plan learned checkpoint bindings are malformed.")
        matches = [
            _required_mapping(item, "learned checkpoint binding")
            for item in raw_bindings
            if isinstance(item, Mapping) and item.get("binding_id") == binding_id
        ]
        if len(matches) != 1:
            raise ValueError("Learned model provenance has no exact plan binding.")
        binding = matches[0]
        promotion = _required_mapping(binding.get("promotion"), "binding.promotion")
        runtime_adapter = _required_mapping(
            binding.get("runtime_adapter"),
            "binding.runtime_adapter",
        )
        if (
            model.get("kind") != "promoted_circuit_learning_checkpoint"
            or model.get("binding_id") != binding_id
            or _canonical_json(
                _required_mapping(
                    model.get("checkpoint_identity"),
                    "provenance.model.checkpoint_identity",
                )
            )
            != _canonical_json(
                _required_mapping(
                    binding.get("checkpoint_identity"),
                    "binding.checkpoint_identity",
                )
            )
            or model.get("promotion_manifest_sha256")
            != promotion.get("promotion_manifest_sha256")
            or model.get("campaign_manifest_sha256")
            != promotion.get("campaign_manifest_sha256")
            or _canonical_json(
                _required_mapping(
                    model.get("runtime_adapter"),
                    "provenance.model.runtime_adapter",
                )
            )
            != _canonical_json(runtime_adapter)
            or _canonical_json(
                _required_mapping(
                    model.get("model_identity"),
                    "provenance.model.model_identity",
                )
            )
            != _canonical_json(
                _required_mapping(
                    binding.get("model_identity"),
                    "binding.model_identity",
                )
            )
        ):
            raise ValueError("Learned model provenance does not match its binding.")
    else:
        raise ValueError("Runtime observation names an unsupported method family.")

    device = _required_mapping(provenance.get("device"), "provenance.device")
    hardware_class = str(device.get("hardware_class_key", ""))
    if not hardware_class:
        raise ValueError("Runtime observation lacks a hardware class key.")
    for field in (
        "host_class_key",
        "host_instance_key",
        "platform",
        "machine",
        "hostname",
        "driver_version",
        "cuda_runtime_version",
    ):
        if not str(device.get(field, "")):
            raise ValueError(f"Runtime observation device lacks {field}.")
    uuids = _required_string_sequence(
        device.get("uuids"),
        "provenance.device.uuids",
    )
    models = _required_string_sequence(
        device.get("gpu_models"),
        "provenance.device.gpu_models",
    )
    total_memory = device.get("total_memory_bytes")
    compute_capabilities = _required_string_sequence(
        device.get("compute_capabilities"),
        "provenance.device.compute_capabilities",
    )
    if not isinstance(total_memory, list):
        raise ValueError("Runtime observation device memory identities are malformed.")
    normalized_total_memory = [
        _required_positive_int(
            value,
            f"provenance.device.total_memory_bytes[{index}]",
        )
        for index, value in enumerate(total_memory)
    ]
    if (
        not uuids
        or len(uuids) != len(set(uuids))
        or len(models) != len(uuids)
        or len(normalized_total_memory) != len(uuids)
        or len(compute_capabilities) != len(uuids)
    ):
        raise ValueError("Runtime observation device identities are malformed.")
    expected_class_identity = runtime_hardware_identity(
        environment=environment,
        device=device,
    )
    if any(
        device.get(field) != expected_value
        for field, expected_value in expected_class_identity.items()
    ):
        raise ValueError("Runtime observation hardware class identity is invalid.")
    cache = _required_mapping(provenance.get("cache"), "provenance.cache")
    cache_regime = str(cell.get("cache_regime", ""))
    if cache.get("regime") != cache_regime:
        raise ValueError(
            "Runtime observation cache regime does not match its plan cell."
        )
    measurement = _required_mapping(plan.get("measurement"), "plan.measurement")
    raw_regimes = measurement.get("cache_regimes")
    if not isinstance(raw_regimes, list):
        raise ValueError("Plan cache regimes are malformed.")
    expected_regimes = [
        _required_mapping(item, "plan cache regime")
        for item in raw_regimes
        if isinstance(item, Mapping) and item.get("id") == cache_regime
    ]
    if len(expected_regimes) != 1 or _canonical_json(
        _required_mapping(cache.get("policy"), "provenance.cache.policy")
    ) != _canonical_json(expected_regimes[0]):
        raise ValueError("Runtime observation cache policy does not match the plan.")
    _require_sha256(cache.get("namespace_sha256"), "provenance.cache.namespace_sha256")
    _require_sha256(
        cache.get("state_manifest_sha256"),
        "provenance.cache.state_manifest_sha256",
    )

    evaluator = _required_mapping(provenance.get("evaluator"), "provenance.evaluator")
    if _canonical_json(evaluator) != _canonical_json(evaluator_identity):
        raise ValueError(
            "Runtime observation does not bind the exact official evaluator."
        )
    return dict(provenance)


def validate_execution_authorization_identity(
    value: Mapping[str, object],
    *,
    package_identity: Mapping[str, object],
    plan: Mapping[str, object],
    cell: Mapping[str, object],
) -> dict[str, object]:
    if set(value) != {"sha256", "size_bytes", "payload"}:
        raise ValueError("Runtime observation authorization identity is noncanonical.")
    payload = _required_mapping(value.get("payload"), "authorization.payload")
    canonical_bytes = (
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    normalized = {
        "sha256": _require_sha256(value.get("sha256"), "authorization.sha256"),
        "size_bytes": _required_positive_int(
            value.get("size_bytes"), "authorization.size_bytes"
        ),
        "payload": dict(payload),
    }
    if (
        normalized["sha256"] != _sha256_bytes(canonical_bytes)
        or normalized["size_bytes"] != len(canonical_bytes)
    ):
        raise ValueError("Execution authorization payload identity was tampered.")
    authorized = _parse_execution_authorization_payload(
        payload,
        package=package_identity,
        plan=plan,
    )
    item = authorized.get(str(cell.get("cell_id", "")))
    if item is None:
        raise ValueError("Execution authorization does not authorize the cell.")
    expected_cell_sha256 = str(
        cell.get("planned_cell_sha256") or _sha256_bytes(
            _canonical_json(cell).encode("utf-8")
        )
    )
    if item.get("planned_cell_sha256") != expected_cell_sha256:
        raise ValueError("Execution authorization planned-cell identity was tampered.")
    timeout = validate_runtime_application_timeout(
        item.get("application_timeout_seconds"),
        plan=plan,
    )
    if cell.get("cell_state") == "ready_after_global_gates" and (
        cell.get("application_timeout_seconds") != timeout
        or cell.get("blockers") != []
    ):
        raise ValueError("Executable cell differs from its authorization receipt.")
    return normalized


def _validate_stage_timings(
    value: object,
    *,
    require_complete: bool,
) -> dict[str, dict[str, object]]:
    if value is None and not require_complete:
        return {}
    stages = _required_mapping(value, "observation.supplemental_stages")
    observed_names = set(str(name) for name in stages)
    expected_names = set(SUPPLEMENTAL_STAGE_NAMES)
    if not observed_names.issubset(expected_names):
        raise ValueError("Runtime observation contains an unknown supplemental stage.")
    if require_complete and not observed_names:
        raise ValueError("Successful measured observations require stage timing evidence.")
    normalized: dict[str, dict[str, object]] = {}
    for name, raw_record in stages.items():
        record = _required_mapping(raw_record, f"supplemental_stages.{name}")
        if record.get("cuda_synchronized") is not True:
            raise ValueError("Every CUDA stage timing must be synchronized.")
        normalized[str(name)] = {
            "seconds": _finite_nonnegative_float(
                record.get("seconds"),
                f"supplemental_stages.{name}.seconds",
            ),
            "cuda_synchronized": True,
        }
    return normalized


def _validate_resources(
    value: object,
    *,
    provenance: Mapping[str, object],
    require_complete: bool,
) -> dict[str, object]:
    if value is None and not require_complete:
        return {}
    resources = _required_mapping(value, "observation.resources")
    allowed_resource_fields = {"host", "cuda_devices"}
    if not set(resources).issubset(allowed_resource_fields) or (
        require_complete and set(resources) != allowed_resource_fields
    ):
        raise ValueError("Runtime observation resource fields are noncanonical.")

    normalized: dict[str, object] = {}
    if "host" in resources:
        host = _required_mapping(resources.get("host"), "observation.resources.host")
        observed_host_fields = set(host)
        expected_host_fields = set(RESOURCE_HOST_FIELDS)
        if not observed_host_fields.issubset(expected_host_fields) or (
            require_complete and observed_host_fields != expected_host_fields
        ):
            raise ValueError("Runtime observation host resource fields are noncanonical.")
        normalized_host: dict[str, int | float] = {}
        if "peak_rss_bytes" in host:
            normalized_host["peak_rss_bytes"] = _nonnegative_int(
                host.get("peak_rss_bytes"),
                "resources.host.peak_rss_bytes",
            )
        for field in ("cpu_user_time_s", "cpu_system_time_s"):
            if field in host:
                normalized_host[field] = _finite_nonnegative_float(
                    host.get(field), f"resources.host.{field}"
                )
        normalized["host"] = normalized_host

    seen_uuids: set[str] = set()
    if "cuda_devices" in resources:
        raw_cuda = resources.get("cuda_devices")
        if not isinstance(raw_cuda, list) or (require_complete and not raw_cuda):
            raise ValueError("Runtime observation CUDA resources are malformed.")
        normalized_cuda: list[dict[str, object]] = []
        expected_cuda_fields = {"uuid", *RESOURCE_CUDA_FIELDS}
        for index, item in enumerate(raw_cuda):
            record = _required_mapping(item, f"resources.cuda_devices[{index}]")
            observed_cuda_fields = set(record)
            if (
                "uuid" not in observed_cuda_fields
                or not observed_cuda_fields.issubset(expected_cuda_fields)
                or (require_complete and observed_cuda_fields != expected_cuda_fields)
            ):
                raise ValueError("CUDA resource fields are noncanonical.")
            uuid = str(record.get("uuid", ""))
            if not uuid or uuid in seen_uuids:
                raise ValueError("CUDA resource UUIDs must be nonempty and unique.")
            seen_uuids.add(uuid)
            normalized_record: dict[str, object] = {"uuid": uuid}
            for field in RESOURCE_CUDA_FIELDS:
                if field in record:
                    normalized_record[field] = _nonnegative_int(
                        record.get(field),
                        f"resources.cuda_devices[{index}].{field}",
                    )
            if (
                "peak_allocated_bytes" in normalized_record
                and "peak_reserved_bytes" in normalized_record
                and int(normalized_record["peak_reserved_bytes"])
                < int(normalized_record["peak_allocated_bytes"])
            ):
                raise ValueError(
                    "Peak CUDA reserved memory cannot be below allocated memory."
                )
            normalized_cuda.append(normalized_record)
        normalized["cuda_devices"] = normalized_cuda

    device = _required_mapping(provenance.get("device"), "provenance.device")
    expected_uuids = set(
        _required_string_sequence(device.get("uuids"), "provenance.device.uuids")
    )
    if (require_complete and seen_uuids != expected_uuids) or not seen_uuids.issubset(
        expected_uuids
    ):
        raise ValueError("CUDA resource UUIDs do not match device provenance.")
    return normalized


def _validate_gpu_cost(
    value: object,
    *,
    provenance: Mapping[str, object],
    require_complete: bool,
) -> dict[str, object]:
    if value is None and not require_complete:
        return {}
    cost = _required_mapping(value, "observation.gpu_cost")
    base_fields = {
        "allocation_elapsed_seconds",
        "allocated_gpu_count",
        "exclusive_to_cell",
        "includes_process_startup_and_teardown",
    }
    allowed_fields = {*base_fields, "actual_gpu_hours"}
    if not set(cost).issubset(allowed_fields) or (
        require_complete and not base_fields.issubset(cost)
    ):
        raise ValueError("GPU cost fields are noncanonical.")
    normalized: dict[str, object] = {}
    if "allocation_elapsed_seconds" in cost:
        normalized["allocation_elapsed_seconds"] = _finite_nonnegative_float(
            cost.get("allocation_elapsed_seconds"),
            "gpu_cost.allocation_elapsed_seconds",
        )
    if "allocated_gpu_count" in cost:
        normalized["allocated_gpu_count"] = _required_positive_int(
            cost.get("allocated_gpu_count"),
            "gpu_cost.allocated_gpu_count",
        )
    for field in ("exclusive_to_cell", "includes_process_startup_and_teardown"):
        if field in cost:
            if cost.get(field) is not True:
                raise ValueError(f"gpu_cost.{field} must be true when supplied.")
            normalized[field] = True

    device = _required_mapping(provenance.get("device"), "provenance.device")
    device_uuids = _required_string_sequence(
        device.get("uuids"),
        "provenance.device.uuids",
    )
    allocated_gpu_count = normalized.get("allocated_gpu_count")
    if allocated_gpu_count is not None and allocated_gpu_count != len(device_uuids):
        raise ValueError("Allocated GPU count does not match device provenance.")
    scheduling = _required_mapping(
        provenance.get("scheduling"),
        "provenance.scheduling",
    )
    if (
        allocated_gpu_count is not None
        and allocated_gpu_count
        != _required_positive_int(
            scheduling.get("allocated_gpu_count"),
            "provenance.scheduling.allocated_gpu_count",
        )
    ):
        raise ValueError("Allocated GPU count differs from the runtime schedule.")
    if (
        "allocation_elapsed_seconds" in normalized
        and allocated_gpu_count is not None
        and normalized.get("exclusive_to_cell") is True
        and normalized.get("includes_process_startup_and_teardown") is True
    ):
        actual_gpu_hours = (
            float(normalized["allocation_elapsed_seconds"])
            * int(allocated_gpu_count)
            / 3600.0
        )
        if "actual_gpu_hours" in cost and _finite_nonnegative_float(
            cost.get("actual_gpu_hours"),
            "gpu_cost.actual_gpu_hours",
        ) != actual_gpu_hours:
            raise ValueError("GPU cost actual hours differ from canonical accounting.")
        normalized["actual_gpu_hours"] = actual_gpu_hours
    elif "actual_gpu_hours" in cost:
        raise ValueError("GPU cost actual hours lack canonical accounting inputs.")
    return normalized


def _aggregate_complete_observations(
    *,
    plan: Mapping[str, object],
    cells: Sequence[Mapping[str, object]],
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    repetitions = int(
        _required_mapping(plan.get("measurement"), "measurement")[
            "measured_repetitions_per_cache_regime"
        ]
    )
    cell_by_id = {str(cell["cell_id"]): cell for cell in cells}
    success_buckets: dict[tuple[str, ...], list[dict[str, object]]] = defaultdict(list)
    observed_buckets: set[tuple[str, ...]] = set()
    warmup_successes: set[tuple[str, ...]] = set()
    non_success_by_bucket: Counter[tuple[str, ...]] = Counter()
    warmup_non_success_by_bucket: Counter[tuple[str, ...]] = Counter()
    non_success_without_hardware: Counter[tuple[str, ...]] = Counter()
    warmup_non_success_without_hardware: Counter[tuple[str, ...]] = Counter()
    for row in rows:
        cell = cell_by_id.get(str(row["cell_id"]))
        if cell is None:
            continue
        logical_prefix = (
            str(cell["inventory_id"]),
            str(cell["method_id"]),
            str(cell["case_id"]),
            str(cell["cache_regime"]),
        )
        observation = row.get("observation")
        if isinstance(observation, Mapping):
            provenance = _required_mapping(observation.get("provenance"), "provenance")
            device = _required_mapping(provenance.get("device"), "provenance.device")
            hardware_class = str(device["hardware_class_key"])
            bucket_key = (*logical_prefix, hardware_class)
            observed_buckets.add(bucket_key)
        else:
            bucket_key = None
        if row.get("state") == _SUCCESS_STATE and isinstance(observation, Mapping):
            if cell.get("cell_role") == "warmup":
                warmup_successes.add(bucket_key)
                continue
            headline = _required_mapping(observation.get("headline"), "headline")
            success_buckets[bucket_key].append(
                {
                    "repetition_index": int(cell["repetition_index"]),
                    "runtime_seconds": float(headline["seconds"]),
                    "supplemental_stages": dict(
                        _required_mapping(
                            observation.get("supplemental_stages"),
                            "supplemental_stages",
                        )
                    ),
                    "resources": dict(
                        _required_mapping(observation.get("resources"), "resources")
                    ),
                }
            )
        elif row.get("state") != "blocked":
            if cell.get("cell_role") == "warmup":
                if bucket_key is None:
                    warmup_non_success_without_hardware[logical_prefix] += 1
                else:
                    warmup_non_success_by_bucket[bucket_key] += 1
            else:
                if bucket_key is None:
                    non_success_without_hardware[logical_prefix] += 1
                else:
                    non_success_by_bucket[bucket_key] += 1

    case_aggregates: list[dict[str, object]] = []
    for key in sorted(observed_buckets):
        values = success_buckets.get(key, [])
        repetition_ids = [int(item["repetition_index"]) for item in values]
        seconds = [float(item["runtime_seconds"]) for item in values]
        repetitions_complete = sorted(repetition_ids) == list(range(1, repetitions + 1))
        warmup_required = key[3] == WARM_CACHE_REGIME
        warmup_succeeded = not warmup_required or key in warmup_successes
        complete = repetitions_complete and warmup_succeeded
        case_aggregates.append(
            {
                "inventory_id": key[0],
                "method_id": key[1],
                "case_id": key[2],
                "cache_regime": key[3],
                "hardware_class_key": key[4],
                "successful_repetition_count": len(seconds),
                "required_repetition_count": repetitions,
                "non_success_count": non_success_by_bucket[key],
                "warmup_required": warmup_required,
                "warmup_succeeded_same_hardware_class": warmup_succeeded,
                "warmup_non_success_count": warmup_non_success_by_bucket[key],
                "headline_available": complete,
                "runtime_seconds": _numeric_summary(seconds) if complete else None,
                "supplemental_stage_seconds": (
                    _aggregate_stage_timings(values) if complete else None
                ),
                "resource_usage": (
                    _aggregate_resource_usage(values) if complete else None
                ),
                "headline_reconstructed_from_stages": False,
            }
        )

    inventory = _required_mapping(plan.get("inventory"), "inventory")
    inventory_case_ids = {
        str(inventory["id"]): set(
            _required_string_sequence(
                inventory.get("case_ids"),
                "inventory.case_ids",
            )
        )
    }
    grouped_cases: dict[tuple[str, ...], list[dict[str, object]]] = defaultdict(list)
    for aggregate in case_aggregates:
        grouped_cases[
            (
                str(aggregate["inventory_id"]),
                str(aggregate["method_id"]),
                str(aggregate["cache_regime"]),
                str(aggregate["hardware_class_key"]),
            )
        ].append(aggregate)
    inventory_aggregates = []
    for key, aggregates in sorted(grouped_cases.items()):
        complete_cases = {
            str(item["case_id"]): item
            for item in aggregates
            if item["headline_available"] is True
        }
        required_cases = inventory_case_ids[key[0]]
        complete = set(complete_cases) == required_cases
        medians = [
            float(
                _required_mapping(item["runtime_seconds"], "runtime_seconds")["median"]
            )
            for item in complete_cases.values()
        ]
        inventory_aggregates.append(
            {
                "inventory_id": key[0],
                "method_id": key[1],
                "cache_regime": key[2],
                "hardware_class_key": key[3],
                "required_case_count": len(required_cases),
                "complete_case_count": len(complete_cases),
                "missing_or_incomplete_case_ids": sorted(
                    required_cases - set(complete_cases)
                ),
                "headline_available": complete,
                "case_median_runtime_seconds": (
                    _numeric_summary(medians) if complete else None
                ),
            }
        )
    unassigned_keys = sorted(
        set(non_success_without_hardware) | set(warmup_non_success_without_hardware)
    )
    return {
        "case_aggregates": case_aggregates,
        "inventory_aggregates": inventory_aggregates,
        "non_success_without_hardware": [
            {
                "inventory_id": key[0],
                "method_id": key[1],
                "case_id": key[2],
                "cache_regime": key[3],
                "non_success_count": non_success_without_hardware[key],
                "warmup_non_success_count": warmup_non_success_without_hardware[key],
            }
            for key in unassigned_keys
        ],
        "hardware_pooling": "none",
        "imputation": "none",
    }


def _aggregate_gpu_cost_accounting(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    observed_gpu_hours = 0.0
    observed_elapsed_seconds = 0.0
    attempt_count = 0
    by_hardware: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {
            "attempt_count": 0,
            "cost_accounted_attempt_count": 0,
            "allocation_elapsed_seconds": 0.0,
            "actual_gpu_hours": 0.0,
        }
    )
    by_state: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {
            "attempt_count": 0,
            "cost_accounted_attempt_count": 0,
            "actual_gpu_hours": 0.0,
        }
    )
    nonblocked_count = 0
    cost_accounted_attempt_count = 0
    missing_or_invalid_observation_count = 0
    for row in rows:
        if row.get("state") == "blocked":
            continue
        nonblocked_count += 1
        observation = row.get("observation")
        if not isinstance(observation, Mapping):
            missing_or_invalid_observation_count += 1
            continue
        provenance = _required_mapping(observation.get("provenance"), "provenance")
        device = _required_mapping(provenance.get("device"), "provenance.device")
        hardware_class = str(device["hardware_class_key"])
        state = str(row["state"])
        attempt_count += 1
        by_hardware[hardware_class]["attempt_count"] += 1
        by_state[state]["attempt_count"] += 1
        cost = observation.get("gpu_cost")
        if (
            not isinstance(cost, Mapping)
            or "allocation_elapsed_seconds" not in cost
            or "actual_gpu_hours" not in cost
        ):
            continue
        elapsed = float(cost["allocation_elapsed_seconds"])
        gpu_hours = float(cost["actual_gpu_hours"])
        observed_elapsed_seconds += elapsed
        observed_gpu_hours += gpu_hours
        cost_accounted_attempt_count += 1
        by_hardware[hardware_class]["cost_accounted_attempt_count"] += 1
        by_hardware[hardware_class]["allocation_elapsed_seconds"] += elapsed
        by_hardware[hardware_class]["actual_gpu_hours"] += gpu_hours
        by_state[state]["cost_accounted_attempt_count"] += 1
        by_state[state]["actual_gpu_hours"] += gpu_hours
    unaccounted_cell_count = nonblocked_count - cost_accounted_attempt_count
    return {
        "formula": ("sum(allocation_elapsed_seconds * allocated_gpu_count) / 3600"),
        "attempt_count": attempt_count,
        "cost_accounted_attempt_count": cost_accounted_attempt_count,
        "nonblocked_cell_count": nonblocked_count,
        "missing_or_invalid_observation_count": missing_or_invalid_observation_count,
        "partial_or_unavailable_cost_observation_count": (
            attempt_count - cost_accounted_attempt_count
        ),
        "unaccounted_cell_count": unaccounted_cell_count,
        "complete_for_nonblocked_cells": unaccounted_cell_count == 0,
        "observed_allocation_elapsed_seconds": observed_elapsed_seconds,
        "observed_actual_gpu_hours": observed_gpu_hours,
        "by_hardware_class": {
            key: dict(value) for key, value in sorted(by_hardware.items())
        },
        "by_observation_state": {
            key: dict(value) for key, value in sorted(by_state.items())
        },
        "exclusive_cell_allocations_required": True,
        "imputation": "none",
    }


def _numeric_summary(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("Cannot summarize an empty runtime sequence.")
    normalized = [float(value) for value in values]
    if len(normalized) == 1:
        q1 = q3 = normalized[0]
    else:
        q1, _, q3 = statistics.quantiles(normalized, n=4, method="inclusive")
    return {
        "count": len(normalized),
        "min": min(normalized),
        "max": max(normalized),
        "mean": float(statistics.mean(normalized)),
        "median": float(statistics.median(normalized)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
    }


def _aggregate_stage_timings(
    values: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, float | int]]:
    by_stage: dict[str, list[float]] = {name: [] for name in SUPPLEMENTAL_STAGE_NAMES}
    for value in values:
        stages = _required_mapping(
            value.get("supplemental_stages"),
            "supplemental_stages",
        )
        for name, raw_record in stages.items():
            record = _required_mapping(raw_record, f"supplemental_stages.{name}")
            by_stage[str(name)].append(float(record["seconds"]))
    return {
        name: _numeric_summary(seconds)
        for name, seconds in by_stage.items()
        if seconds
    }


def _aggregate_resource_usage(
    values: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    host_values: dict[str, list[float]] = {name: [] for name in RESOURCE_HOST_FIELDS}
    cuda_by_uuid: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {name: [] for name in RESOURCE_CUDA_FIELDS}
    )
    cuda_sum_by_observation: dict[str, list[float]] = {
        name: [] for name in RESOURCE_CUDA_FIELDS
    }
    cuda_max_by_observation: dict[str, list[float]] = {
        name: [] for name in RESOURCE_CUDA_FIELDS
    }
    for value in values:
        resources = _required_mapping(value.get("resources"), "resources")
        host = _required_mapping(resources.get("host"), "resources.host")
        for name in RESOURCE_HOST_FIELDS:
            host_values[name].append(float(host[name]))
        raw_devices = resources.get("cuda_devices")
        if not isinstance(raw_devices, list) or not raw_devices:
            raise ValueError("Resource aggregation requires CUDA device records.")
        per_observation = {name: [] for name in RESOURCE_CUDA_FIELDS}
        for raw_device in raw_devices:
            device = _required_mapping(raw_device, "resources.cuda_device")
            uuid = str(device["uuid"])
            for name in RESOURCE_CUDA_FIELDS:
                observed = float(device[name])
                cuda_by_uuid[uuid][name].append(observed)
                per_observation[name].append(observed)
        for name in RESOURCE_CUDA_FIELDS:
            cuda_sum_by_observation[name].append(sum(per_observation[name]))
            cuda_max_by_observation[name].append(max(per_observation[name]))
    return {
        "host": {
            name: _numeric_summary(observed) for name, observed in host_values.items()
        },
        "cuda_by_device_uuid": {
            uuid: {
                name: _numeric_summary(observed) for name, observed in fields.items()
            }
            for uuid, fields in sorted(cuda_by_uuid.items())
        },
        "cuda_sum_per_observation": {
            name: _numeric_summary(observed)
            for name, observed in cuda_sum_by_observation.items()
        },
        "cuda_max_per_observation": {
            name: _numeric_summary(observed)
            for name, observed in cuda_max_by_observation.items()
        },
    }


def _load_json_mapping(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON at {path}.") from error
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected one JSON object at {path}.")
    return dict(payload)


def _resolve_under_root(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _canonical_json(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _ordered_unique_case_ids(value: object, *, context: str) -> list[str]:
    case_ids = _required_string_sequence(value, context)
    if len(case_ids) != len(set(case_ids)):
        raise ValueError(f"{context} contains duplicate case IDs.")
    return case_ids


def _required_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping.")
    return value


def _required_sequence(value: object, context: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{context} must be a sequence.")
    return value


def _required_string_sequence(value: object, context: str) -> list[str]:
    items = [str(item) for item in _required_sequence(value, context)]
    if any(not item for item in items):
        raise ValueError(f"{context} contains an empty value.")
    return items


def _required_positive_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context} must be a positive integer.")
    return value


def _nonnegative_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context} must be a non-negative integer.")
    return value


def _finite_nonnegative_float(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be numeric.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{context} must be finite and nonnegative.")
    return normalized


def _require_sha256(value: object, context: str) -> str:
    normalized = str(value or "")
    if _SHA256_PATTERN.fullmatch(normalized) is None:
        raise ValueError(f"{context} must be one lowercase SHA-256 digest.")
    return normalized


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"sha256": _sha256_file(path), "size_bytes": path.stat().st_size}


def _safe_artifact_identity(path: Path) -> dict[str, object]:
    """Describe an invalid artifact without letting identity capture abort collection."""
    if path.is_symlink():
        return {"identity_status": "not_regular_file", "path_kind": "symlink"}
    if not path.is_file():
        return {
            "identity_status": "not_regular_file",
            "path_kind": "directory" if path.is_dir() else "other",
        }
    try:
        return {"identity_status": "captured", **_file_identity(path)}
    except OSError as error:
        return {
            "identity_status": "unavailable",
            "path_kind": "file",
            "error_type": type(error).__name__,
        }


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _lexical_absolute_path(path: Path) -> Path:
    """Return an absolute membership key without resolving symlink targets."""
    return Path(os.path.abspath(path))


def _paths_overlap(left: Path, right: Path) -> bool:
    return _path_is_within(left, right) or _path_is_within(right, left)


def _git_text(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root}", *args],
        cwd=root,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return result.stdout.strip()


def _gitlink_at_head(root: Path, relative_path: str) -> str:
    output = _git_text(root, "ls-tree", "HEAD", relative_path)
    fields = output.split()
    if (
        len(fields) < 3
        or fields[0] != "160000"
        or _COMMIT_PATTERN.fullmatch(fields[2]) is None
    ):
        raise ValueError(f"Expected a pinned gitlink at {relative_path}.")
    return fields[2]


def _dependency_checkout_identity(
    root: Path,
    relative_path: str,
    *,
    expected_gitlink: str,
) -> dict[str, object]:
    checkout = root / relative_path
    if not checkout.is_dir():
        return {
            "status": "not_materialized",
            "expected_gitlink": expected_gitlink,
            "commit": None,
            "dirty": None,
            "matches_expected_gitlink": False,
        }
    commit_result = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={checkout}",
            "rev-parse",
            "HEAD",
        ],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=False,
    )
    if commit_result.returncode != 0:
        return {
            "status": "unavailable",
            "expected_gitlink": expected_gitlink,
            "commit": None,
            "dirty": None,
            "matches_expected_gitlink": False,
        }
    commit = commit_result.stdout.strip()
    status_result = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={checkout}",
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = status_result.returncode != 0 or bool(status_result.stdout.strip())
    return {
        "status": "materialized",
        "expected_gitlink": expected_gitlink,
        "commit": commit,
        "dirty": dirty,
        "matches_expected_gitlink": commit == expected_gitlink,
    }


def _git_succeeds(root: Path, *args: str) -> bool:
    """Run one git query at ``root`` for its exit status alone."""
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={root}", *args],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return False
    return result.returncode == 0


def _base_commit_presence(root: Path, commit: str) -> str:
    """Report ``commit`` at ``root`` as present, absent, or unrepresented.

    ``git cat-file`` exits nonzero both for an unknown object and for a
    directory under no repository, so the repository is probed first and the
    two outcomes stay distinguishable. Peeling to ``^{commit}`` keeps a tree or
    blob of the same name from passing as history.
    """
    if not _git_succeeds(root, "rev-parse", "--git-dir"):
        return "repository_unavailable"
    if not _git_succeeds(root, "cat-file", "-e", f"{commit}^{{commit}}"):
        return "absent"
    return "present"


def _is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    return _git_succeeds(root, "merge-base", "--is-ancestor", ancestor, descendant)


__all__ = [
    "CIRCUIT_LEARNING_FAMILY",
    "EDGE_PRUNING_FAMILY",
    "EXECUTION_AUTHORIZATION_SCHEMA_VERSION",
    "HEADLINE_FIELD",
    "HEADLINE_SCOPE",
    "HELDOUT_RUNTIME_CELL_SCHEMA_VERSION",
    "HELDOUT_RUNTIME_COLLECTION_SCHEMA_VERSION",
    "HELDOUT_RUNTIME_OBSERVATION_SCHEMA_VERSION",
    "HELDOUT_RUNTIME_PLAN_SCHEMA_VERSION",
    "OFFICIAL_BASELINE_FAMILY",
    "PACKAGE_FILENAME",
    "PAPER_16_CASE_IDS",
    "PAPER_INVENTORY_ID",
    "build_candidate_cells",
    "build_heldout_runtime_plan",
    "capture_runtime_source_identity",
    "collect_packaged_runtime_observations",
    "collect_runtime_observations",
    "load_heldout_runtime_config",
    "load_authenticated_runtime_package",
    "load_execution_authorization",
    "load_learned_checkpoint_bindings",
    "official_evaluator_identity",
    "resolve_runtime_inventories",
    "resolve_timeout_calibration_contract",
    "runtime_hardware_identity",
    "validate_execution_authorization_identity",
    "validate_runtime_application_timeout",
    "validate_runtime_observation",
    "write_no_submit_package",
]
