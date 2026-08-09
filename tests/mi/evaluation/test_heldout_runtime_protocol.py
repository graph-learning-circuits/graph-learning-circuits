from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from mi.evaluation import heldout_runtime_protocol as protocol
from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
# The configured implementation base commit, which the study contract carries as
# a placeholder: a 40-hex value in the form git validates, built from one
# repeated two-character block so it names no object in any repository.
BASE_COMMIT = "1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a"
MIB_GITLINK = "c18eb530f6443769405de309ea73e675d0826742"


def _source_identity() -> dict[str, object]:
    return {
        "git": {
            "available": True,
            "commit": BASE_COMMIT,
            "tree": "b" * 40,
            "branch": "runtime-protocol-fixture",
            "dirty": False,
            "worktree_scope": "whole_superproject",
            "untracked_files": "all",
        },
        "source_tree_digest": {
            "algorithm": "sha256",
            "sha256": "c" * 64,
            "file_count": 1,
            "paths": [],
            "suffixes": [],
        },
        "dependency_gitlinks": {
            **dict(OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS),
            protocol.EDGE_PRUNING_GITLINK_PATH: MIB_GITLINK,
        },
        "dependency_worktrees": {},
    }


def _patch_base_commit_in_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model a repository that holds the configured base commit as an ancestor."""
    monkeypatch.setattr(protocol, "_base_commit_presence", lambda *args: "present")
    monkeypatch.setattr(protocol, "_is_ancestor", lambda *args: True)


@pytest.fixture
def config() -> dict[str, object]:
    return protocol.load_heldout_runtime_config(
        REPO_ROOT / protocol.DEFAULT_CONFIG_RELATIVE_PATH
    )


@pytest.fixture
def inventory() -> dict[str, object]:
    return protocol.resolve_runtime_inventories(REPO_ROOT)[
        protocol.PAPER_INVENTORY_ID
    ]


@pytest.fixture
def evaluator(
    config: dict[str, object],
    inventory: dict[str, object],
) -> dict[str, object]:
    return protocol.official_evaluator_identity(
        config=config,
        inventories={protocol.PAPER_INVENTORY_ID: inventory},
    )


@pytest.fixture
def plan(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    _patch_base_commit_in_history(monkeypatch)
    return protocol.build_heldout_runtime_plan(
        repo_root=REPO_ROOT,
        source_identity=_source_identity(),
    )


def test_fixed_contract_resolves_only_official_paper_16(
    config: dict[str, object],
    inventory: dict[str, object],
) -> None:
    assert config["runtime_inventory"] == protocol.PAPER_INVENTORY_ID
    assert inventory["case_ids"] == list(protocol.PAPER_16_CASE_IDS)
    assert inventory["case_count"] == 16
    assert "39" not in inventory["case_ids"]

    checkpoint = config["learned_checkpoint_policy"]
    assert checkpoint["runtime_seed_id"] == 0
    assert checkpoint["checkpoint_policy"] == "best"
    assert checkpoint["binding_mode"] == "independent_per_arm"
    assert checkpoint["accuracy_seed_ids"] == [0, 1, 2, 3, 4]
    assert checkpoint["campaign_arm_count"] == 12
    assert checkpoint["dagformer_arm_count"] == 6
    assert checkpoint["dagformer_contract"] == {
        "candidate": "A",
        "attention_backend": "factorized",
        "tau": 1.0,
    }


def test_locked_config_rejects_semantic_drift(
    tmp_path: Path,
    config: dict[str, object],
) -> None:
    changed = json.loads(json.dumps(config))
    changed["measurement"]["measured_repetitions_per_cache_regime"] = 4
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="locked paper_16"):
        protocol.load_heldout_runtime_config(path)


def test_measurement_failure_accounting_and_scheduling_are_fixed(
    config: dict[str, object],
) -> None:
    measurement = config["measurement"]
    assert measurement["headline_field"] == protocol.HEADLINE_FIELD
    assert measurement["headline_scope"] == protocol.HEADLINE_SCOPE
    assert measurement["cuda_synchronized"] is True
    assert measurement["measured_repetitions_per_cache_regime"] == 5
    assert measurement["warmup_repetitions"] == 1
    assert [item["id"] for item in measurement["cache_regimes"]] == [
        protocol.COLD_CACHE_REGIME,
        protocol.WARM_CACHE_REGIME,
    ]
    assert measurement["automatic_retry"] is False
    assert measurement["reported_retry_policy"] == "no_replacement_retry"

    assert config["failure_policy"]["imputation"] == "forbidden"
    assert config["failure_policy"]["failed_attempts_remain_final_observations"] is True
    assert config["aggregation"]["required_successful_repetitions"] == 5
    assert (
        config["one_time_accounting"]["include_one_time_costs_in_heldout_headline"]
        is False
    )
    for scheduling in config["scheduling"].values():
        assert scheduling == {
            "device_type": "cuda",
            "allocated_gpu_count": 1,
            "cpu_fallback": False,
        }


def test_timeout_calibration_excludes_every_heldout_case(
    inventory: dict[str, object],
) -> None:
    calibration = protocol.resolve_timeout_calibration_contract(
        REPO_ROOT,
        paper_case_ids=inventory["case_ids"],
    )
    development = set(calibration["development_inventory"]["case_ids"])
    heldout = set(calibration["heldout_exclusion"]["case_ids"])
    assert set(protocol.PAPER_16_CASE_IDS) <= heldout
    assert "39" in heldout
    assert development.isdisjoint(heldout)
    assert calibration["status"] == "blocked"
    assert calibration["stale_heldout_smoke_allowed"] is False
    assert calibration["required_scope"] == protocol.HEADLINE_SCOPE
    assert (
        calibration["blocker"]
        == "source_bound_nonheldout_evaluator_and_timeout_calibration"
    )


def test_plan_is_single_inventory_static_and_fail_closed(
    plan: dict[str, object],
) -> None:
    assert plan["implementation_base_commit"] == BASE_COMMIT
    assert plan["merge_target"] == "main"
    assert plan["generation_mode"] == "static_no_submit"
    assert plan["launch_permitted"] is False
    assert plan["submission_artifacts_provided"] is False
    assert plan["inventory"]["id"] == protocol.PAPER_INVENTORY_ID
    assert plan["inventory"]["case_ids"] == list(protocol.PAPER_16_CASE_IDS)
    assert {gate["id"] for gate in plan["execution_gates"]} == set(
        protocol.EXECUTION_BLOCKERS
    )
    assert plan["timeout_calibration"]["status"] == "blocked"
    assert plan["learned_checkpoint_bindings"] == []

    methods = plan["method_contracts"]
    assert [item["method_id"] for item in methods["official_interpbench"]] == list(
        protocol.SUPPORTED_OFFICIAL_BASELINE_METHODS
    )
    assert all(
        item["adapter"]["module"]
        == "mi.evaluation.official_interpbench_baselines"
        for item in methods["official_interpbench"]
    )
    assert methods["edge_pruning"]["candidate_case_cells"] == 0
    assert (
        methods["edge_pruning"]["unavailability_cell"]["reason"]
        == "no_fidelity_cleared_pinned_mib_interpbench_adapter"
    )


def test_plan_records_verified_descent_when_history_holds_the_base_commit(
    plan: dict[str, object],
) -> None:
    assert plan["implementation_base_check"] == {
        "status": "verified",
        "base_commit_presence": "present",
        "descended_from_base": True,
    }


def test_plan_rejects_source_that_does_not_descend_from_a_present_base_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protocol, "_base_commit_presence", lambda *args: "present")
    monkeypatch.setattr(protocol, "_is_ancestor", lambda *args: False)
    with pytest.raises(ValueError, match="not descended from the required main base"):
        protocol.build_heldout_runtime_plan(
            repo_root=REPO_ROOT,
            source_identity=_source_identity(),
        )


@pytest.mark.parametrize("presence", ["absent", "repository_unavailable"])
def test_plan_records_an_undecidable_base_commit_instead_of_blocking(
    monkeypatch: pytest.MonkeyPatch,
    presence: str,
) -> None:
    # A checkout whose history cannot answer the descent question -- an export
    # without the base commit, or one carrying no repository -- must still plan,
    # and must say so rather than record a lineage it never observed.
    monkeypatch.setattr(protocol, "_base_commit_presence", lambda *args: presence)
    monkeypatch.setattr(
        protocol,
        "_is_ancestor",
        lambda *args: pytest.fail("ancestry compared without the base commit"),
    )
    built = protocol.build_heldout_runtime_plan(
        repo_root=REPO_ROOT,
        source_identity=_source_identity(),
    )
    assert built["implementation_base_commit"] == BASE_COMMIT
    assert built["implementation_base_check"] == {
        "status": "not_applicable",
        "base_commit_presence": presence,
        "descended_from_base": None,
    }


def test_base_commit_presence_classifies_real_repository_state(tmp_path: Path) -> None:
    # The presence seam decides which direction the gate takes, so it is read
    # against real git rather than a stub: exit status, never captured text.
    outside = tmp_path / "no_repository"
    outside.mkdir()
    assert protocol._base_commit_presence(outside, BASE_COMMIT) == "repository_unavailable"

    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "--quiet")
    _git(repository, "config", "user.email", "fixture@example.invalid")
    _git(repository, "config", "user.name", "Runtime Fixture")
    _git(repository, "config", "commit.gpgsign", "false")
    (repository / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repository, "add", "seed.txt")
    _git(repository, "commit", "--quiet", "--message", "seed")
    head = _git(repository, "rev-parse", "HEAD")
    tree = _git(repository, "rev-parse", "HEAD^{tree}")

    assert protocol._base_commit_presence(repository, head) == "present"
    # A tree object of the same name is not history and must not pass as the base.
    assert protocol._base_commit_presence(repository, tree) == "absent"
    assert protocol._base_commit_presence(repository, BASE_COMMIT) == "absent"


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout.strip()


def test_plan_rejects_any_official_dependency_gitlink_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_base_commit_in_history(monkeypatch)
    source = _source_identity()
    source["dependency_gitlinks"]["submodules/acdc"] = "f" * 40
    with pytest.raises(ValueError, match="dependency gitlinks"):
        protocol.build_heldout_runtime_plan(
            repo_root=REPO_ROOT,
            source_identity=source,
        )


def test_candidate_cells_are_exact_prime_plus_five_cold_and_warm(
    plan: dict[str, object],
) -> None:
    cells = protocol.build_candidate_cells(plan)
    assert len(cells) == 880
    assert sum(cell["cell_role"] == "measured" for cell in cells) == 800
    assert sum(cell["cell_role"] == "warmup" for cell in cells) == 80
    assert {cell["case_id"] for cell in cells} == set(protocol.PAPER_16_CASE_IDS)
    assert {cell["method_id"] for cell in cells} == set(
        protocol.SUPPORTED_OFFICIAL_BASELINE_METHODS
    )
    assert all(cell["inventory_id"] == protocol.PAPER_INVENTORY_ID for cell in cells)
    assert all(cell["cell_state"] == "blocked" for cell in cells)
    assert all(cell["blockers"] == list(protocol.EXECUTION_BLOCKERS) for cell in cells)
    assert all(cell["application_timeout_seconds"] is None for cell in cells)
    assert not any("edge_pruning" in cell["method_id"] for cell in cells)

    one_case = [
        cell for cell in cells if cell["method_id"] == "eap" and cell["case_id"] == "3"
    ]
    assert [
        (cell["cell_role"], cell["cache_regime"]) for cell in one_case
    ] == [
        ("warmup", protocol.WARM_CACHE_REGIME),
        *[("measured", protocol.COLD_CACHE_REGIME)] * 5,
        *[("measured", protocol.WARM_CACHE_REGIME)] * 5,
    ]
    assert sum(
        cell["cache_regime"] == protocol.COLD_CACHE_REGIME for cell in one_case
    ) == 5
    assert sum(
        cell["cache_regime"] == protocol.WARM_CACHE_REGIME for cell in one_case
    ) == 6
    assert sum(cell["cell_role"] == "warmup" for cell in one_case) == 1
    assert all(
        cell["command_template"]["argv"][
            cell["command_template"]["argv"].index("--device") + 1
        ]
        == "cuda:0"
        for cell in one_case
    )


def test_single_file_package_is_authenticated_and_rebuilt_from_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plan: dict[str, object],
) -> None:
    monkeypatch.setattr(
        protocol,
        "capture_runtime_source_identity",
        lambda root: _source_identity(),
    )
    _patch_base_commit_in_history(monkeypatch)
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_summary = protocol.write_no_submit_package(
        first,
        plan,
        repo_root=REPO_ROOT,
    )
    second_summary = protocol.write_no_submit_package(
        second,
        plan,
        repo_root=REPO_ROOT,
    )
    assert [item.name for item in first.iterdir()] == [protocol.PACKAGE_FILENAME]
    assert (first / protocol.PACKAGE_FILENAME).read_bytes() == (
        second / protocol.PACKAGE_FILENAME
    ).read_bytes()
    assert first_summary["package_sha256"] == second_summary["package_sha256"]
    assert first_summary["planned_cell_count"] == 880
    assert first_summary["execution_ready_observation_count"] == 0
    executable = _ready_cells(plan, cache_regime=protocol.COLD_CACHE_REGIME)[0]
    package_identity = {
        "sha256": first_summary["package_sha256"],
        "size_bytes": first_summary["package_size_bytes"],
    }
    authorization_path = tmp_path / "authorization.json"
    authorization = _write_authorization_receipt(
        authorization_path,
        plan=plan,
        package=package_identity,
        authorized_cell_ids={str(executable["cell_id"])},
    )
    with pytest.raises(ValueError, match="one regular file"):
        protocol.collect_packaged_runtime_observations(
            repo_root=REPO_ROOT,
            package_root=first,
            package_sha256=first_summary["package_sha256"],
            authorization_receipt=tmp_path / "missing-authorization.json",
            authorization_sha256=authorization["sha256"],
            observations_root=tmp_path / "observations",
        )
    with pytest.raises(ValueError, match="external SHA-256"):
        protocol.collect_packaged_runtime_observations(
            repo_root=REPO_ROOT,
            package_root=first,
            package_sha256=first_summary["package_sha256"],
            authorization_receipt=authorization_path,
            authorization_sha256="0" * 64,
            observations_root=tmp_path / "observations",
        )

    collection = protocol.collect_packaged_runtime_observations(
        repo_root=REPO_ROOT,
        package_root=first,
        package_sha256=first_summary["package_sha256"],
        authorization_receipt=authorization_path,
        authorization_sha256=authorization["sha256"],
        observations_root=tmp_path / "observations",
    )
    assert collection["state_counts"] == {"blocked": 879, "missing": 1}
    observations = tmp_path / "observations"
    observations.mkdir()
    (observations / f"{executable['cell_id']}.json").write_text(
        json.dumps(
            _observation(
                executable,
                evaluator=plan["official_evaluator"],
                seconds=1.0,
                plan=plan,
                package_identity=package_identity,
                authorization_identity=authorization,
            )
        ),
        encoding="utf-8",
    )
    collected_success = protocol.collect_packaged_runtime_observations(
        repo_root=REPO_ROOT,
        package_root=first,
        package_sha256=first_summary["package_sha256"],
        authorization_receipt=authorization_path,
        authorization_sha256=authorization["sha256"],
        observations_root=observations,
    )
    assert collected_success["state_counts"] == {"blocked": 879, "succeeded": 1}
    assert collected_success["authorization"] == authorization
    observation_path = observations / f"{executable['cell_id']}.json"
    foreign_observation = json.loads(observation_path.read_text(encoding="utf-8"))
    foreign_authorization = foreign_observation["provenance"]["authorization"]
    foreign_authorization["payload"]["execution_gates"][
        protocol.EXECUTION_BLOCKERS[0]
    ]["evidence_sha256"] = "c" * 64
    foreign_bytes = (
        json.dumps(foreign_authorization["payload"], indent=2, sort_keys=True) + "\n"
    ).encode()
    foreign_authorization["sha256"] = hashlib.sha256(foreign_bytes).hexdigest()
    foreign_authorization["size_bytes"] = len(foreign_bytes)
    observation_path.write_text(json.dumps(foreign_observation), encoding="utf-8")
    wrong_receipt = protocol.collect_packaged_runtime_observations(
        repo_root=REPO_ROOT,
        package_root=first,
        package_sha256=first_summary["package_sha256"],
        authorization_receipt=authorization_path,
        authorization_sha256=authorization["sha256"],
        observations_root=observations,
    )
    assert wrong_receipt["state_counts"] == {"blocked": 879, "invalid_artifact": 1}
    wrong_row = next(
        row
        for row in wrong_receipt["observations"]
        if row.get("cell_id") == executable["cell_id"]
    )
    assert "does not match its receipt" in wrong_row["failure"]["message"]
    with pytest.raises(ValueError, match="external SHA-256"):
        protocol.collect_packaged_runtime_observations(
            repo_root=REPO_ROOT,
            package_root=first,
            package_sha256="0" * 64,
            authorization_receipt=authorization_path,
            authorization_sha256=authorization["sha256"],
            observations_root=tmp_path / "observations",
        )

    payload = json.loads((first / protocol.PACKAGE_FILENAME).read_text())
    payload["schema_version"] = True
    (first / protocol.PACKAGE_FILENAME).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tampered_sha = hashlib.sha256(
        (first / protocol.PACKAGE_FILENAME).read_bytes()
    ).hexdigest()
    with pytest.raises(ValueError, match="package schema_version"):
        protocol.collect_packaged_runtime_observations(
            repo_root=REPO_ROOT,
            package_root=first,
            package_sha256=tampered_sha,
            authorization_receipt=authorization_path,
            authorization_sha256=authorization["sha256"],
            observations_root=tmp_path / "observations",
        )

    payload["schema_version"] = 1
    payload["study_plan"]["inventory"]["case_count"] = 16.0
    (first / protocol.PACKAGE_FILENAME).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tampered_sha = hashlib.sha256(
        (first / protocol.PACKAGE_FILENAME).read_bytes()
    ).hexdigest()
    with pytest.raises(ValueError, match="exact current source contract"):
        protocol.collect_packaged_runtime_observations(
            repo_root=REPO_ROOT,
            package_root=first,
            package_sha256=tampered_sha,
            authorization_receipt=authorization_path,
            authorization_sha256=authorization["sha256"],
            observations_root=tmp_path / "observations",
        )
    with pytest.raises(ValueError, match="outside the source tree"):
        protocol.write_no_submit_package(
            REPO_ROOT / "runtime-package-must-not-exist",
            plan,
            repo_root=REPO_ROOT,
        )


def _ready_cells(
    plan: dict[str, object],
    *,
    cache_regime: str,
) -> list[dict[str, object]]:
    cells = protocol.build_candidate_cells(plan)
    selected = [
        json.loads(json.dumps(cell))
        for cell in cells
        if cell["method_id"] == "eap"
        and cell["case_id"] == "3"
        and cell["cache_regime"] == cache_regime
    ]
    for cell in selected:
        cell["planned_cell_sha256"] = hashlib.sha256(
            json.dumps(cell, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        cell["cell_state"] = "ready_after_global_gates"
        cell["blockers"] = []
        cell["reportable"] = cell["cell_role"] == "measured"
        cell["application_timeout_seconds"] = plan["timeout_calibration"][
            "minimum_timeout_seconds"
        ]
    return selected


def _authorization_identity(
    plan: dict[str, object],
    *,
    package: dict[str, object] | None = None,
    authorized_cell_ids: set[str] | None = None,
    timeout_seconds: int | None = None,
) -> dict[str, object]:
    planned_cells = protocol.build_candidate_cells(plan)
    selected_cells = [
        cell
        for cell in planned_cells
        if authorized_cell_ids is None or cell["cell_id"] in authorized_cell_ids
    ]
    payload = {
        "schema_version": protocol.EXECUTION_AUTHORIZATION_SCHEMA_VERSION,
        "artifact_kind": "heldout_runtime_execution_authorization",
        "package": package or {"sha256": "a" * 64, "size_bytes": 1},
        "source_identity": plan["source_identity"],
        "execution_gates": {
            gate: {"state": "passed", "evidence_sha256": "b" * 64}
            for gate in protocol.EXECUTION_BLOCKERS
        },
        "authorized_cells": [
            {
                "cell_id": cell["cell_id"],
                "planned_cell_sha256": hashlib.sha256(
                    json.dumps(cell, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
                "application_timeout_seconds": plan["timeout_calibration"][
                    "minimum_timeout_seconds"
                ],
            }
            for cell in selected_cells
        ],
    }
    if timeout_seconds is not None:
        for item in payload["authorized_cells"]:
            item["application_timeout_seconds"] = timeout_seconds
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "payload": payload,
    }


def _write_authorization_receipt(
    path: Path,
    *,
    plan: dict[str, object],
    package: dict[str, object],
    authorized_cell_ids: set[str],
    timeout_seconds: int | None = None,
) -> dict[str, object]:
    identity = _authorization_identity(
        plan,
        package=package,
        authorized_cell_ids=authorized_cell_ids,
        timeout_seconds=timeout_seconds,
    )
    path.write_bytes(
        (json.dumps(identity["payload"], indent=2, sort_keys=True) + "\n").encode()
    )
    return identity


def _observation(
    cell: dict[str, object],
    *,
    evaluator: dict[str, object],
    seconds: float | None,
    plan: dict[str, object] | None = None,
    state: str = "succeeded",
    hardware_class: str = "l40s-driver-cuda-class",
    device_uuid: str = "GPU-example",
    allocation_elapsed_seconds: float | None = None,
    package_identity: dict[str, object] | None = None,
    authorization_identity: dict[str, object] | None = None,
) -> dict[str, object]:
    measured_success = state == "succeeded" and cell["cell_role"] == "measured"
    payload: dict[str, object] = {
        "schema_version": protocol.HELDOUT_RUNTIME_OBSERVATION_SCHEMA_VERSION,
        "cell_id": cell["cell_id"],
        "state": state,
        "provenance": {
            "source": {"commit": BASE_COMMIT},
            "environment": {"lock_sha256": "d" * 64},
            "model": {"revision": "e" * 40},
            "device": {
                "hardware_class_key": hardware_class,
                "uuids": [device_uuid],
            },
            "cache": {
                "regime": cell["cache_regime"],
                "namespace_sha256": "f" * 64,
            },
            "evaluator": evaluator,
        },
        "gpu_cost": {
            "allocation_elapsed_seconds": (
                allocation_elapsed_seconds
                if allocation_elapsed_seconds is not None
                else (float(seconds) + 1.0 if seconds is not None else 2.0)
            ),
            "allocated_gpu_count": 1,
            "exclusive_to_cell": True,
            "includes_process_startup_and_teardown": True,
        },
        "resources": {
            "host": {
                "peak_rss_bytes": 1000,
                "cpu_user_time_s": 2.0,
                "cpu_system_time_s": 1.0,
            },
            "cuda_devices": [
                {
                    "uuid": device_uuid,
                    "peak_allocated_bytes": 100,
                    "peak_reserved_bytes": 200,
                }
            ],
        },
    }
    if measured_success:
        payload["headline"] = {
            "field": protocol.HEADLINE_FIELD,
            "scope": protocol.HEADLINE_SCOPE,
            "cuda_synchronized": True,
            "includes_fresh_process_and_model_or_checkpoint_startup": True,
            "method_boundary": "identical",
            "seconds": seconds,
        }
        payload["supplemental_stages"] = {
            name: {"seconds": float(seconds) / 10.0, "cuda_synchronized": True}
            for name in protocol.SUPPLEMENTAL_STAGE_NAMES
        }
    elif state == "succeeded":
        payload["headline"] = None
        payload["supplemental_stages"] = {}
    else:
        payload["headline"] = None
        payload["supplemental_stages"] = {}
        payload["failure"] = {"type": state, "message": "preserved failure"}
    if plan is not None:
        source_identity = plan["source_identity"]
        source_git = source_identity["git"]
        source_tree_digest = source_identity["source_tree_digest"]
        model_contract = plan["official_model_contract"]
        case_id = str(cell["case_id"])
        cache_policy = next(
            item
            for item in plan["measurement"]["cache_regimes"]
            if item["id"] == cell["cache_regime"]
        )
        if cell["method_family"] == protocol.OFFICIAL_BASELINE_FAMILY:
            runtime_model = {
                "kind": "official_interpbench_model",
                "repository": model_contract["repository"],
                "revision": model_contract["revision"],
                "case_id": case_id,
                "files": model_contract["sha256_by_case"][case_id],
            }
        else:
            binding = next(
                item
                for item in plan["learned_checkpoint_bindings"]
                if item["binding_id"] == cell["binding_id"]
            )
            promotion = binding["promotion"]
            runtime_model = {
                "kind": "promoted_circuit_learning_checkpoint",
                "binding_id": binding["binding_id"],
                "checkpoint_identity": binding["checkpoint_identity"],
                "promotion_manifest_sha256": promotion[
                    "promotion_manifest_sha256"
                ],
                "campaign_manifest_sha256": promotion[
                    "campaign_manifest_sha256"
                ],
                "runtime_adapter": binding["runtime_adapter"],
                "model_identity": binding["model_identity"],
            }
        environment = {
            "lock_files": plan["environment_lock_files"],
            "python_version": "3.12.13",
            "torch_version": "2.7.0",
            "cuda_runtime_version": "12.8",
            "packages_sha256": "d" * 64,
        }
        device = {
            "hostname": "node-example",
            "platform": "linux-test",
            "machine": "x86_64",
            "driver_version": "570.00",
            "cuda_runtime_version": "12.8",
            "uuids": [device_uuid],
            "gpu_models": [hardware_class],
            "total_memory_bytes": [48_000_000_000],
            "compute_capabilities": ["8.9"],
        }
        payload["provenance"] = {
            "source": {
                "commit": source_git["commit"],
                "tree": source_git["tree"],
                "source_tree_sha256": source_tree_digest["sha256"],
                "dependency_gitlinks": source_identity["dependency_gitlinks"],
            },
            "package": package_identity or {"sha256": "a" * 64, "size_bytes": 1},
            "authorization": authorization_identity
            or _authorization_identity(plan, package=package_identity),
            "environment": environment,
            "scheduling": plan["scheduling"]["full_runtime"],
            "model": runtime_model,
            "device": {
                **device,
                **protocol.runtime_hardware_identity(
                    environment=environment,
                    device=device,
                ),
            },
            "cache": {
                "regime": cell["cache_regime"],
                "policy": cache_policy,
                "namespace_sha256": "e" * 64,
                "state_manifest_sha256": "f" * 64,
            },
            "evaluator": evaluator,
        }
    return payload


def _write_observations(
    root: Path,
    cells: list[dict[str, object]],
    *,
    plan: dict[str, object],
    evaluator: dict[str, object],
    failed_repetition: int | None = None,
) -> None:
    root.mkdir()
    for cell in cells:
        state = (
            "timed_out"
            if cell["cell_role"] == "measured"
            and cell["repetition_index"] == failed_repetition
            else "succeeded"
        )
        seconds = (
            float(cell["repetition_index"])
            if cell["cell_role"] == "measured" and state == "succeeded"
            else None
        )
        (root / f"{cell['cell_id']}.json").write_text(
            json.dumps(
                _observation(
                    cell,
                    evaluator=evaluator,
                    seconds=seconds,
                    plan=plan,
                    state=state,
                )
            ),
            encoding="utf-8",
        )


def test_runtime_observation_validation_is_idempotent_and_tamper_checked(
    plan: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    cell = _ready_cells(plan, cache_regime=protocol.COLD_CACHE_REGIME)[0]
    raw = _observation(
        cell,
        evaluator=evaluator,
        seconds=5.0,
        plan=plan,
        allocation_elapsed_seconds=10.0,
    )
    first = protocol.validate_runtime_observation(
        raw,
        plan=plan,
        cell=cell,
        package_identity={"sha256": "a" * 64, "size_bytes": 1},
    )
    round_tripped = json.loads(json.dumps(first))
    second = protocol.validate_runtime_observation(
        round_tripped,
        plan=plan,
        cell=cell,
        package_identity={"sha256": "a" * 64, "size_bytes": 1},
    )
    assert second == first
    assert second["gpu_cost"]["actual_gpu_hours"] == pytest.approx(10.0 / 3600.0)

    round_tripped["gpu_cost"]["actual_gpu_hours"] += 1.0
    with pytest.raises(ValueError, match="actual hours differ"):
        protocol.validate_runtime_observation(
            round_tripped,
            plan=plan,
            cell=cell,
            package_identity={"sha256": "a" * 64, "size_bytes": 1},
        )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("package", "different package"),
        ("source", "different source"),
        ("cell", "cell identity was tampered"),
        ("timeout_low", "outside calibrated plan bounds"),
        ("timeout_high", "outside calibrated plan bounds"),
        ("duplicate", "duplicate cell identities"),
    ],
)
def test_execution_authorization_rejects_identity_timeout_and_duplicate_tamper(
    tmp_path: Path,
    plan: dict[str, object],
    tamper: str,
    message: str,
) -> None:
    cells = protocol.build_candidate_cells(plan)
    selected = cells[0]
    package = {"sha256": "a" * 64, "size_bytes": 1}
    identity = _authorization_identity(
        plan,
        package=package,
        authorized_cell_ids={str(selected["cell_id"])},
    )
    payload = json.loads(json.dumps(identity["payload"]))
    item = payload["authorized_cells"][0]
    if tamper == "package":
        payload["package"]["sha256"] = "0" * 64
    elif tamper == "source":
        payload["source_identity"]["git"]["commit"] = "0" * 40
    elif tamper == "cell":
        item["planned_cell_sha256"] = "0" * 64
    elif tamper == "timeout_low":
        item["application_timeout_seconds"] = (
            plan["timeout_calibration"]["minimum_timeout_seconds"] - 1
        )
    elif tamper == "timeout_high":
        item["application_timeout_seconds"] = (
            plan["timeout_calibration"]["maximum_timeout_seconds"] + 1
        )
    else:
        payload["authorized_cells"].append(dict(item))
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    path = tmp_path / f"authorization-{tamper}.json"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=message):
        protocol.load_execution_authorization(
            repo_root=REPO_ROOT,
            receipt_path=path,
            receipt_sha256=hashlib.sha256(data).hexdigest(),
            package=package,
            plan=plan,
            cells=cells,
        )


def test_collection_preserves_failure_and_withholds_incomplete_headline(
    tmp_path: Path,
    plan: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    cells = _ready_cells(plan, cache_regime=protocol.COLD_CACHE_REGIME)
    observations = tmp_path / "observations"
    _write_observations(
        observations,
        cells,
        plan=plan,
        evaluator=evaluator,
        failed_repetition=5,
    )
    collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=cells,
        observations_root=observations,
    )
    assert collection["state_counts"] == {"succeeded": 4, "timed_out": 1}
    assert collection["imputation"] == "none"
    assert collection["gpu_cost_accounting"]["attempt_count"] == 5
    assert collection["gpu_cost_accounting"]["complete_for_nonblocked_cells"] is True
    assert (
        collection["gpu_cost_accounting"]["by_observation_state"]["timed_out"][
            "attempt_count"
        ]
        == 1
    )
    aggregate = collection["aggregates"]["case_aggregates"][0]
    assert aggregate["headline_available"] is False
    assert aggregate["runtime_seconds"] is None

    failure_cells = cells[:2]
    failure_root = tmp_path / "failures_without_complete_supplemental_telemetry"
    failure_root.mkdir()
    for cell, state in zip(failure_cells, ("timed_out", "node_failure"), strict=True):
        payload = _observation(
            cell,
            evaluator=evaluator,
            seconds=None,
            plan=plan,
            state=state,
        )
        payload["failure"] = {
            "type": state,
            "message": f"preserved {state}",
            "detail": {"scheduler_state": state},
        }
        if state == "timed_out":
            payload.pop("supplemental_stages")
            payload.pop("resources")
            payload.pop("gpu_cost")
        else:
            payload["supplemental_stages"] = {
                "prediction_s": {"seconds": 0.25, "cuda_synchronized": True}
            }
            payload["resources"] = {
                "host": {"peak_rss_bytes": 1000},
                "cuda_devices": [
                    {"uuid": "GPU-example", "peak_allocated_bytes": 100}
                ],
            }
            payload["gpu_cost"] = {"allocation_elapsed_seconds": 2.0}
        (failure_root / f"{cell['cell_id']}.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    failure_collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=failure_cells,
        observations_root=failure_root,
    )
    assert failure_collection["state_counts"] == {
        "node_failure": 1,
        "timed_out": 1,
    }
    preserved = {
        row["state"]: row["observation"]["failure"]
        for row in failure_collection["observations"]
    }
    assert preserved["timed_out"]["detail"]["scheduler_state"] == "timed_out"
    assert preserved["node_failure"]["message"] == "preserved node_failure"
    cost = failure_collection["gpu_cost_accounting"]
    assert cost["attempt_count"] == 2
    assert cost["cost_accounted_attempt_count"] == 0
    assert cost["unaccounted_cell_count"] == 2
    assert cost["complete_for_nonblocked_cells"] is False
    failed_aggregate = failure_collection["aggregates"]["case_aggregates"]
    assert len(failed_aggregate) == 1
    assert failed_aggregate[0]["successful_repetition_count"] == 0
    assert failed_aggregate[0]["non_success_count"] == 2
    assert failed_aggregate[0]["headline_available"] is False


def test_complete_collection_aggregates_runtime_stages_and_resources(
    tmp_path: Path,
    plan: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    cells = _ready_cells(plan, cache_regime=protocol.COLD_CACHE_REGIME)
    observations = tmp_path / "observations"
    _write_observations(observations, cells, plan=plan, evaluator=evaluator)
    collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=cells,
        observations_root=observations,
    )
    aggregate = collection["aggregates"]["case_aggregates"][0]
    assert aggregate["headline_available"] is True
    assert aggregate["runtime_seconds"]["median"] == 3.0
    assert aggregate["runtime_seconds"]["iqr"] == 2.0
    assert aggregate["supplemental_stage_seconds"]["prediction_s"]["median"] == 0.3
    assert aggregate["resource_usage"]["host"]["peak_rss_bytes"]["median"] == 1000.0
    assert (
        aggregate["resource_usage"]["cuda_by_device_uuid"]["GPU-example"][
            "peak_reserved_bytes"
        ]["median"]
        == 200.0
    )
    assert aggregate["headline_reconstructed_from_stages"] is False
    assert collection["gpu_cost_accounting"]["observed_actual_gpu_hours"] == (
        pytest.approx(sum(range(2, 7)) / 3600.0)
    )


def test_warm_cache_headline_requires_successful_prime_on_same_hardware_class(
    tmp_path: Path,
    plan: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    cells = _ready_cells(plan, cache_regime=protocol.WARM_CACHE_REGIME)
    observations = tmp_path / "observations"
    _write_observations(observations, cells, plan=plan, evaluator=evaluator)
    warmup = next(cell for cell in cells if cell["cell_role"] == "warmup")
    (observations / f"{warmup['cell_id']}.json").unlink()
    collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=cells,
        observations_root=observations,
    )
    assert collection["state_counts"] == {"missing": 1, "succeeded": 5}
    aggregate = collection["aggregates"]["case_aggregates"][0]
    assert aggregate["warmup_required"] is True
    assert aggregate["warmup_succeeded_same_hardware_class"] is False
    assert aggregate["headline_available"] is False


def test_collection_never_pools_hardware_classes(
    tmp_path: Path,
    plan: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    cells = _ready_cells(plan, cache_regime=protocol.COLD_CACHE_REGIME)
    observations = tmp_path / "observations"
    _write_observations(observations, cells, plan=plan, evaluator=evaluator)
    first = cells[0]
    (observations / f"{first['cell_id']}.json").write_text(
        json.dumps(
            _observation(
                first,
                evaluator=evaluator,
                seconds=None,
                plan=plan,
                state="timed_out",
            )
        ),
        encoding="utf-8",
    )
    last = cells[-1]
    (observations / f"{last['cell_id']}.json").write_text(
        json.dumps(
            _observation(
                last,
                evaluator=evaluator,
                seconds=5.0,
                plan=plan,
                hardware_class="different-hardware-class",
                device_uuid="GPU-other",
            )
        ),
        encoding="utf-8",
    )
    collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=cells,
        observations_root=observations,
    )
    aggregates = {
        item["hardware_class_key"]: item
        for item in collection["aggregates"]["case_aggregates"]
    }
    assert len(aggregates) == 2
    assert not any(
        item["headline_available"]
        for item in aggregates.values()
    )
    assert sorted(
        item["non_success_count"] for item in aggregates.values()
    ) == [0, 1]
    assert collection["aggregates"]["non_success_without_hardware"] == []


def test_invalid_resource_or_stage_artifact_is_preserved_as_invalid(
    tmp_path: Path,
    plan: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    cell = _ready_cells(plan, cache_regime=protocol.COLD_CACHE_REGIME)[0]
    observations = tmp_path / "observations"
    observations.mkdir()
    payload = _observation(cell, evaluator=evaluator, seconds=1.0, plan=plan)
    payload["resources"]["cuda_devices"][0]["peak_reserved_bytes"] = 50
    (observations / f"{cell['cell_id']}.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=[cell],
        observations_root=observations,
    )
    assert collection["state_counts"] == {"invalid_artifact": 1}
    assert collection["observations"][0]["observation"] is None
    assert collection["observations"][0]["reported_state"] == "succeeded"


def test_incomplete_device_identity_is_preserved_as_invalid(
    tmp_path: Path,
    plan: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    cell = _ready_cells(plan, cache_regime=protocol.COLD_CACHE_REGIME)[0]
    observations = tmp_path / "observations"
    observations.mkdir()
    payload = _observation(cell, evaluator=evaluator, seconds=1.0, plan=plan)
    del payload["provenance"]["device"]["compute_capabilities"]
    (observations / f"{cell['cell_id']}.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=[cell],
        observations_root=observations,
    )
    assert collection["state_counts"] == {"invalid_artifact": 1}
    assert "compute_capabilities" in collection["observations"][0]["failure"]["message"]


def test_observation_rejects_more_than_the_single_scheduled_cuda_device(
    tmp_path: Path,
    plan: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    cell = _ready_cells(plan, cache_regime=protocol.COLD_CACHE_REGIME)[0]
    observations = tmp_path / "observations"
    observations.mkdir()
    payload = _observation(
        cell,
        evaluator=evaluator,
        seconds=5.0,
        plan=plan,
        allocation_elapsed_seconds=10.0,
    )
    device = payload["provenance"]["device"]
    device["uuids"].append("GPU-example-2")
    device["gpu_models"].append("NVIDIA L40S")
    device["total_memory_bytes"].append(48_000_000_000)
    device["compute_capabilities"].append("8.9")
    device.update(
        protocol.runtime_hardware_identity(
            environment=payload["provenance"]["environment"],
            device=device,
        )
    )
    payload["resources"]["cuda_devices"].append(
        {
            "uuid": "GPU-example-2",
            "peak_allocated_bytes": 300,
            "peak_reserved_bytes": 400,
        }
    )
    payload["gpu_cost"]["allocated_gpu_count"] = 2
    (observations / f"{cell['cell_id']}.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=[cell],
        observations_root=observations,
    )
    assert collection["state_counts"] == {"invalid_artifact": 1}
    assert "runtime schedule" in collection["observations"][0]["failure"]["message"]

    for field in ("schema_version", "scheduling.allocated_gpu_count"):
        payload = json.loads(
            json.dumps(
                _observation(
                    cell,
                    evaluator=evaluator,
                    seconds=5.0,
                    plan=plan,
                    allocation_elapsed_seconds=10.0,
                )
            )
        )
        if field == "schema_version":
            payload["schema_version"] = True
        else:
            payload["provenance"]["scheduling"]["allocated_gpu_count"] = True
        (observations / f"{cell['cell_id']}.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )
        collection = protocol.collect_runtime_observations(
            plan=plan,
            cells=[cell],
            observations_root=observations,
        )
        assert collection["state_counts"] == {"invalid_artifact": 1}


def _binding_path(
    root: Path,
    *,
    evaluator: dict[str, object],
    arm_index: int,
    dagformer: bool,
    seed_id: object = 0,
    complete_costs: bool = False,
) -> Path:
    directory = root / f"arm_{arm_index:02d}"
    directory.mkdir(parents=True)
    checkpoint_path = directory / "checkpoint.pt"
    checkpoint_path.write_bytes(f"checkpoint-{arm_index}".encode("utf-8"))
    adapter_path = directory / "runtime_adapter.py"
    adapter_path.write_text(
        "def run_promoted_checkpoint_runtime():\n    pass\n",
        encoding="utf-8",
    )
    arm_id = f"arm_{arm_index:02d}"
    scopes = (
        "training_and_hyperparameter_optimization",
        "feature_bank_materialization",
        "checkpoint_promotion",
    )
    if complete_costs:
        one_time = {}
        for scope in scopes:
            cost_path = directory / f"{scope}.json"
            cost_path.write_text(
                json.dumps({"state": "succeeded", "actual_gpu_hours": 1.0}),
                encoding="utf-8",
            )
            one_time[scope] = {
                "state": "bound",
                "path": cost_path.name,
                "sha256": hashlib.sha256(cost_path.read_bytes()).hexdigest(),
                "size_bytes": cost_path.stat().st_size,
            }
    else:
        one_time = {
            scope: {
                "state": "pending",
                "reason": "campaign_cost_ledger_not_complete",
            }
            for scope in scopes
        }
    model = (
        {
            "backend": "dagformer",
            "candidate": "A",
            "attention_backend": "factorized",
            "tau": 1.0,
            "operator_identity_sha256": "6" * 64,
            "projection_identity_sha256": "7" * 64,
        }
        if dagformer
        else {
            "backend": "dir_gnn",
            "operator_identity_sha256": "6" * 64,
        }
    )
    payload = {
        "schema_version": 1,
        "artifact_kind": "heldout_runtime_seed0_arm_binding",
        "binding_id": f"{arm_id}__seed_0",
        "arm_id": arm_id,
        "arm_index": arm_index,
        "seed_id": seed_id,
        "checkpoint_identity": {
            "path": checkpoint_path.name,
            "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "size_bytes": checkpoint_path.stat().st_size,
        },
        "promotion": {
            "checkpoint_policy": "best",
            "strict_metadata_validated": True,
            "promotion_manifest_sha256": "2" * 64,
            "campaign_manifest_sha256": "3" * 64,
        },
        "source": {
            "commit": BASE_COMMIT,
            "source_tree_sha256": "4" * 64,
        },
        "official_evaluator": evaluator,
        "runtime_adapter": {
            "module": f"campaign.arm_{arm_index:02d}.runtime_adapter",
            "callable": "run_promoted_checkpoint_runtime",
            "source_path": adapter_path.name,
            "official_score_vector_delegation": True,
            "source_sha256": hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
        },
        "model_identity": model,
        "one_time_cost_artifacts": one_time,
    }
    path = directory / "binding.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _load_binding_paths(
    paths: list[Path],
    *,
    evaluator: dict[str, object],
    config: dict[str, object],
) -> list[dict[str, object]]:
    return protocol.load_learned_checkpoint_bindings(
        paths,
        evaluator_identity=evaluator,
        checkpoint_policy=config["learned_checkpoint_policy"],
    )


def test_one_seed0_arm_binds_and_plans_before_other_arms(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: dict[str, object],
    evaluator: dict[str, object],
    plan: dict[str, object],
) -> None:
    _patch_base_commit_in_history(monkeypatch)
    first_path = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=6,
        dagformer=True,
    )
    first_plan = protocol.build_heldout_runtime_plan(
        repo_root=REPO_ROOT,
        learned_binding_paths=[first_path],
        source_identity=_source_identity(),
    )
    first_learned = [
        cell
        for cell in protocol.build_candidate_cells(first_plan)
        if cell["method_family"] == protocol.CIRCUIT_LEARNING_FAMILY
    ]
    assert len(first_learned) == 176
    assert {cell["binding_id"] for cell in first_learned} == {"arm_06__seed_0"}
    assert all(
        cell["blockers"] == list(protocol.EXECUTION_BLOCKERS)
        for cell in first_learned
    )
    assert first_plan["learned_checkpoint_bindings"][0]["seed_id"] == 0
    assert all(
        cell["command_template"]["runtime_adapter"]["module"]
        == "campaign.arm_06.runtime_adapter"
        and cell["command_template"]["runtime_adapter"]["callable"]
        == "run_promoted_checkpoint_runtime"
        for cell in first_learned
    )
    assert all(
        item["state"] == "pending"
        for item in first_plan["learned_checkpoint_bindings"][0][
            "one_time_cost_artifacts"
        ].values()
    )

    second_path = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=7,
        dagformer=False,
    )
    second_plan = protocol.build_heldout_runtime_plan(
        repo_root=REPO_ROOT,
        learned_binding_paths=[first_path, second_path],
        source_identity=_source_identity(),
    )
    second_first_ids = {
        cell["cell_id"]
        for cell in protocol.build_candidate_cells(second_plan)
        if cell.get("binding_id") == "arm_06__seed_0"
    }
    assert second_first_ids == {cell["cell_id"] for cell in first_learned}
    assert len(second_plan["learned_checkpoint_bindings"]) == 2
    assert len(plan["learned_checkpoint_bindings"]) == 0
    assert config["learned_checkpoint_policy"]["accuracy_seed_ids"] == [0, 1, 2, 3, 4]


def test_sparse_arm_receipts_must_share_one_campaign_manifest(
    tmp_path: Path,
    config: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    first = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=0,
        dagformer=False,
    )
    second = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=1,
        dagformer=False,
    )
    payload = json.loads(second.read_text())
    payload["promotion"]["campaign_manifest_sha256"] = "8" * 64
    second.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="one shared campaign manifest"):
        _load_binding_paths([first, second], evaluator=evaluator, config=config)


def test_learned_result_binds_campaign_tau_operator_and_projection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    evaluator: dict[str, object],
) -> None:
    _patch_base_commit_in_history(monkeypatch)
    binding_path = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=6,
        dagformer=True,
    )
    learned_plan = protocol.build_heldout_runtime_plan(
        repo_root=REPO_ROOT,
        learned_binding_paths=[binding_path],
        source_identity=_source_identity(),
    )
    cell = next(
        json.loads(json.dumps(item))
        for item in protocol.build_candidate_cells(learned_plan)
        if item["method_family"] == protocol.CIRCUIT_LEARNING_FAMILY
        and item["cell_role"] == "measured"
        and item["cache_regime"] == protocol.COLD_CACHE_REGIME
    )
    cell["planned_cell_sha256"] = hashlib.sha256(
        json.dumps(cell, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    cell["cell_state"] = "ready_after_global_gates"
    cell["blockers"] = []
    cell["reportable"] = True
    cell["application_timeout_seconds"] = learned_plan["timeout_calibration"][
        "minimum_timeout_seconds"
    ]
    observations = tmp_path / "observations"
    observations.mkdir()
    observation_path = observations / f"{cell['cell_id']}.json"
    valid = _observation(
        cell,
        evaluator=evaluator,
        seconds=1.0,
        plan=learned_plan,
    )
    observation_path.write_text(json.dumps(valid), encoding="utf-8")
    collected = protocol.collect_runtime_observations(
        plan=learned_plan,
        cells=[cell],
        observations_root=observations,
    )
    assert collected["state_counts"] == {"succeeded": 1}

    for field, value in (
        ("campaign_manifest_sha256", "9" * 64),
        (
            "model_identity",
            {
                **valid["provenance"]["model"]["model_identity"],
                "tau": 0.5,
            },
        ),
    ):
        tampered = json.loads(json.dumps(valid))
        tampered["provenance"]["model"][field] = value
        observation_path.write_text(json.dumps(tampered), encoding="utf-8")
        collected = protocol.collect_runtime_observations(
            plan=learned_plan,
            cells=[cell],
            observations_root=observations,
        )
        assert collected["state_counts"] == {"invalid_artifact": 1}


@pytest.mark.parametrize("seed_id", [1, True])
def test_arm_binding_rejects_any_nonexact_seed0(
    tmp_path: Path,
    config: dict[str, object],
    evaluator: dict[str, object],
    seed_id: object,
) -> None:
    path = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=0,
        dagformer=False,
        seed_id=seed_id,
    )
    with pytest.raises(ValueError, match="seed-0 arms"):
        _load_binding_paths([path], evaluator=evaluator, config=config)


@pytest.mark.parametrize(
    ("field", "value", "remove"),
    [
        ("tau", 0.5, False),
        ("tau", True, False),
        ("tau", None, True),
        ("operator_identity_sha256", None, True),
        ("projection_identity_sha256", None, True),
    ],
)
def test_dagformer_binding_requires_authenticated_operator_and_realized_projection(
    tmp_path: Path,
    config: dict[str, object],
    evaluator: dict[str, object],
    field: str,
    value: object,
    remove: bool,
) -> None:
    path = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=0,
        dagformer=True,
    )
    payload = json.loads(path.read_text())
    if remove:
        del payload["model_identity"][field]
    else:
        payload["model_identity"][field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="DAGformer"):
        _load_binding_paths([path], evaluator=evaluator, config=config)


def test_all_six_available_dagformer_arms_bind_exact_float_tau(
    tmp_path: Path,
    config: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    paths = [
        _binding_path(
            tmp_path,
            evaluator=evaluator,
            arm_index=index,
            dagformer=True,
        )
        for index in range(6)
    ]
    loaded = _load_binding_paths(paths, evaluator=evaluator, config=config)
    assert len(loaded) == 6
    assert all(
        type(binding["model_identity"]["tau"]) is float
        and binding["model_identity"]["tau"] == 1.0
        for binding in loaded
    )
    paths.append(
        _binding_path(
            tmp_path,
            evaluator=evaluator,
            arm_index=6,
            dagformer=True,
        )
    )
    with pytest.raises(ValueError, match="more than six DAGformer"):
        _load_binding_paths(paths, evaluator=evaluator, config=config)


def test_checkpoint_bytes_and_one_time_cost_states_are_authenticated(
    tmp_path: Path,
    config: dict[str, object],
    evaluator: dict[str, object],
) -> None:
    pending = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=0,
        dagformer=False,
    )
    loaded = _load_binding_paths([pending], evaluator=evaluator, config=config)
    assert all(
        item["state"] == "pending"
        for item in loaded[0]["one_time_cost_artifacts"].values()
    )
    checkpoint = pending.parent / "checkpoint.pt"
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match disk"):
        _load_binding_paths([pending], evaluator=evaluator, config=config)
    checkpoint.write_bytes(b"checkpoint-0")
    adapter = pending.parent / "runtime_adapter.py"
    adapter.write_text("def different_callable():\n    pass\n", encoding="utf-8")
    payload = json.loads(pending.read_text())
    payload["runtime_adapter"]["source_sha256"] = hashlib.sha256(
        adapter.read_bytes()
    ).hexdigest()
    pending.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="callable is not defined"):
        _load_binding_paths([pending], evaluator=evaluator, config=config)

    complete = _binding_path(
        tmp_path,
        evaluator=evaluator,
        arm_index=1,
        dagformer=False,
        complete_costs=True,
    )
    loaded_complete = _load_binding_paths(
        [complete],
        evaluator=evaluator,
        config=config,
    )
    assert all(
        item["state"] == "bound" and Path(item["path"]).is_absolute()
        for item in loaded_complete[0]["one_time_cost_artifacts"].values()
    )
    raw_complete = json.loads(complete.read_text())
    cost_path = complete.parent / raw_complete["one_time_cost_artifacts"][
        "feature_bank_materialization"
    ]["path"]
    cost_path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match disk"):
        _load_binding_paths([complete], evaluator=evaluator, config=config)


def test_blocked_and_unplanned_artifacts_are_explicit_invalid_results(
    tmp_path: Path,
    plan: dict[str, object],
) -> None:
    blocked, ready = [
        json.loads(json.dumps(cell))
        for cell in protocol.build_candidate_cells(plan)[:2]
    ]
    ready["cell_state"] = "ready_after_global_gates"
    ready["blockers"] = []
    ready["reportable"] = True
    observations = tmp_path / "observations"
    observations.mkdir()
    (observations / f"{blocked['cell_id']}.json").mkdir()
    (observations / f"{ready['cell_id']}.json").mkdir()
    nested = observations / "unexpected"
    nested.mkdir()
    (nested / "result.json").write_text("{}", encoding="utf-8")
    collection = protocol.collect_runtime_observations(
        plan=plan,
        cells=[blocked, ready],
        observations_root=observations,
    )
    assert collection["state_counts"] == {"invalid_artifact": 3}
    assert {
        row["failure"]["type"] for row in collection["observations"]
    } == {
        "planned_artifact_not_regular_file",
        "unexpected_blocked_cell_artifact",
        "unplanned_artifact",
    }
    planned = [
        row
        for row in collection["observations"]
        if row["failure"]["type"] != "unplanned_artifact"
    ]
    assert all(
        row["artifact"]["identity_status"] == "not_regular_file"
        and row["artifact"]["path_kind"] == "directory"
        for row in planned
    )

    alias_root = tmp_path / "planned_symlink_alias"
    alias_root.mkdir()
    target = alias_root / "extra.json"
    target.write_text("{}", encoding="utf-8")
    alias = alias_root / f"{blocked['cell_id']}.json"
    try:
        alias.symlink_to(target.name)
    except (NotImplementedError, OSError):
        assert protocol._lexical_absolute_path(alias) != (
            protocol._lexical_absolute_path(target)
        )
    else:
        alias_collection = protocol.collect_runtime_observations(
            plan=plan,
            cells=[blocked],
            observations_root=alias_root,
        )
        assert alias_collection["state_counts"] == {"invalid_artifact": 2}
        assert {
            row["failure"]["type"]
            for row in alias_collection["observations"]
        } == {"unexpected_blocked_cell_artifact", "unplanned_artifact"}
