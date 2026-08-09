from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mi.evaluation import interpbench_runtime_comparison as runtime
from mi.evaluation.official_interpbench_evaluation import (
    ordered_raw_edge_identities,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
    validate_raw_graph_artifact,
)


def _valid_raw_graph() -> RawGraphArtifact:
    write_matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    read_matrix = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0, 0], [1, 1]]),
        ground_truth_mask=torch.tensor([1.0, 0.0], dtype=torch.float32),
        node_names=("a", "b"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="a",
                dst_name="b",
                src_module_name="source",
                dst_module_name="destination",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=write_matrix,
                read_matrix=read_matrix,
                seq_idx=0,
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=0,
                dst_idx=1,
                src_name="a",
                dst_name="b",
                src_module_name="source",
                dst_module_name="destination",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=write_matrix,
                read_matrix=read_matrix,
                seq_idx=1,
            ),
        ),
        num_nodes=2,
        num_edges=2,
    )
    validate_raw_graph_artifact(raw_graph)
    return raw_graph


def _checkpoint_manifest(*arm_indices: int) -> dict[str, object]:
    component_names = runtime._component_runtime_arm_names(
        runtime.load_log_study_manifest()
    )
    return {
        "manifest_sha256": "a" * 64,
        "_inventory_kind": runtime.INITIALIZED_LOG_CHECKPOINT_KIND,
        "_inventory_identity_sha256": "a" * 64,
        "arms": [
            {
                "arm_index": index,
                "arm_name": component_names.get(index, f"arm-{index:02d}"),
                "target_granularity": "component",
                "config_index": index + 10,
            }
            for index in arm_indices
        ],
    }


def test_official_release_settings_are_fixed_and_strict() -> None:
    settings = runtime.OFFICIAL_RELEASE_BASELINE_SETTINGS

    assert settings.to_dict() == {
        "data_size": 1000,
        "seed": 1234,
        "sp_learning_rate": 0.01,
        "acdc_threshold": 0.025,
        "sp_regularization": 1.0,
    }
    assert runtime.OfficialReleaseBaselineSettings.from_mapping(
        settings.to_dict()
    ) == settings

    changed = settings.to_dict()
    changed["seed"] = 42
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="exact deposited-release defaults",
    ):
        runtime.OfficialReleaseBaselineSettings.from_mapping(changed)


def test_baseline_only_plan_has_five_methods_by_paper_16() -> None:
    plan = runtime.build_runtime_comparison_plan()

    assert runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS == (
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
    assert plan["log_inventory"] is None
    assert plan["official_release_defaults"] == (
        runtime.OFFICIAL_RELEASE_BASELINE_SETTINGS.to_dict()
    )
    assert plan["published_constants"] == {
        "eap_ig_integrated_grad_steps": 10,
        "subnetwork_probing_epochs": 3000,
    }
    assert plan["timing"] == {
        "scope": "prepared_canonical_inputs_to_method_output",
        "cuda_synchronized": True,
        "official_evaluator_outside_timed_interval": True,
        "fresh_process_per_observation": True,
        "warm_prime_repetitions": 1,
        "measured_repetitions_per_regime": 5,
        "cache_regimes": ["cold", "warm"],
    }
    cells = plan["cells"]
    assert len(cells) == 80
    assert {cell["family"] for cell in cells} == {"official"}
    assert {cell["method_id"] for cell in cells} == set(
        runtime.OFFICIAL_METHOD_IDS
    )
    by_method = {
        method_id: next(
            cell for cell in cells if cell["method_id"] == method_id
        )["settings"]
        for method_id in runtime.OFFICIAL_METHOD_IDS
    }
    assert by_method["eap"] == [
        {
            "attribution_output": (
                "complete_raw_edge_scores_before_thresholding"
            )
        }
    ]
    assert by_method["eap_ig"] == by_method["eap"]
    assert by_method["acdc"] == [{"threshold": 0.025}]
    assert by_method["subnetwork_probing_nodewise"] == [
        {"sp_regularization": 1.0}
    ]
    assert by_method["subnetwork_probing_edgewise"] == [
        {"sp_regularization": 1.0}
    ]


def test_plan_adds_only_available_component_arms_in_canonical_order() -> None:
    plan = runtime.build_runtime_comparison_plan(
        log_inventory=_checkpoint_manifest(0, 5, 12, 15),
    )

    log_cells = [cell for cell in plan["cells"] if cell["family"] == "log"]
    assert len(plan["cells"]) == 144
    assert len(log_cells) == 64
    assert {cell["method_id"] for cell in log_cells} == {
        runtime.load_log_study_manifest().arm_names[index]
        for index in (0, 5, 12, 15)
    }
    assert {cell["settings"][0]["arm_index"] for cell in log_cells} == {
        0,
        5,
        12,
        15,
    }
    assert {
        cell["settings"][0]["trained"] for cell in log_cells
    } == {False}


@pytest.mark.parametrize("arm_index", [18, 25, 999])
def test_plan_rejects_nonprimary_arm_indices(arm_index: int) -> None:
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="promotion-eligible component arms",
    ):
        runtime.build_runtime_comparison_plan(
            log_inventory=_checkpoint_manifest(arm_index),
        )


class _Selection:
    """Stand-in for the five-field modular selection the pipeline carries."""

    def __init__(
        self,
        *,
        backend: str = "dirgnn",
    ) -> None:
        self.backend = backend
        self.graph_transformation = "line_digraph"
        self.graph_connectivity = "observed_connectivity"
        self.feature_alignment = "feature_attention"

    def to_dict(self) -> dict[str, str]:
        return {
            "feature_creation": "raw_features",
            "feature_alignment": self.feature_alignment,
            "graph_transformation": self.graph_transformation,
            "graph_learning": self.backend,
            "graph_connectivity": self.graph_connectivity,
        }


class _Model:
    def __init__(
        self,
        value: float,
        *,
        projection_value: float | None = None,
    ) -> None:
        self.value = value
        self.projection_value = projection_value

    def state_dict(self) -> dict[str, torch.Tensor]:
        state = {"weight": torch.tensor([self.value])}
        if self.projection_value is not None:
            state["layers.0._mi_factorized_projection"] = torch.tensor(
                [self.projection_value]
            )
        return state


def _fake_setup(
    value: float = 1.0,
    *,
    backend: str = "dirgnn",
    operator_contract: dict[str, object] | None = None,
    projection_value: float | None = None,
) -> SimpleNamespace:
    selection = _Selection(backend=backend)
    attention_backend = (
        operator_contract.get("attention_backend")
        if isinstance(operator_contract, dict)
        else None
    )
    return SimpleNamespace(
        backend=backend,
        modular_selection=selection,
        model=_Model(value, projection_value=projection_value),
        feature_alignment_spec=SimpleNamespace(
            to_dict=lambda: {"alignment_kind": selection.feature_alignment}
        ),
        top_k=None,
        support_reduce="mean",
        dagformer_tau=(
            1.0
            if backend == "dagformer" and attention_backend != "quadratic"
            else None
        ),
        dagformer_operator_contract=operator_contract,
        graph_connectivity=selection.graph_connectivity,
        materialize_complete_dag=False,
        feature_metadata=SimpleNamespace(
            to_metadata_dict=lambda: {"format": "test"}
        ),
    )


def _fake_dagformer_operator_contract(
    projection_value: float,
    *,
    random_feature_rank: int = 30,
) -> dict[str, object]:
    return {
        "attention_backend": "factorized",
        "candidate": "A",
        "random_feature_rank": random_feature_rank,
        "projection_seed": 0,
        "dagformer_tau": 1.0,
        "projection_manifest": {
            "manifest_sha256": runtime.stable_json_sha256(
                {"projection_value": projection_value}
            )
        },
    }


def _fake_log_manifest(*, first_backend: str = "dirgnn") -> SimpleNamespace:
    names = tuple(f"arm-{index:02d}" for index in range(16))
    arms = tuple(
        SimpleNamespace(
            name=name,
            grid=first_backend if index == 0 else "dirgnn",
            operator=(
                "dagformer_candidate_a"
                if (first_backend if index == 0 else "dirgnn") == "dagformer"
                else "dirgnn"
            ),
            promotion_eligible=index not in {10, 11},
            modular_selection=_Selection(
                backend=first_backend if index == 0 else "dirgnn",
            ),
            row_sha256=f"{index:064x}",
        )
        for index, name in enumerate(names)
    )
    by_name = {arm.name: arm for arm in arms}
    return SimpleNamespace(
        arm_names=names,
        arms=arms,
        arm=lambda name: by_name[name],
        binding=lambda: {"manifest_sha256": "b" * 64},
    )


def _canonical_configs(
    manifest: SimpleNamespace,
    *,
    arm_name: str,
    count: int = 100,
) -> list[dict[str, object]]:
    configs: list[dict[str, object]] = []
    for config_index in range(count):
        config: dict[str, object] = {
            "log_study_arm_name": arm_name,
            "backend": manifest.arm(arm_name).grid,
            "hidden_dim": config_index + 1,
            "num_layers": 1,
            "dropout": 0.0,
        }
        if manifest.arm(arm_name).grid == "dagformer":
            config["dagformer_tau"] = 1.0
        configs.append(config)
    return configs


def _fake_initialized_checkpoint_payload(
    *,
    arm_index: int,
    arm_name: str,
    config_index: int,
    config: dict[str, object],
    setup: SimpleNamespace,
) -> dict[str, object]:
    selection = setup.modular_selection.to_dict()
    payload = {
        runtime.COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            runtime.current_component_edge_pipeline_contract(
                setup.modular_selection
            )
        ),
        "checkpoint_policy": "initialized_runtime",
        "backend": setup.backend,
        "modular_selection": selection,
        # The selection itself does not carry this field. The persisted record
        # keeps the key at its one accepted value so persisted checkpoints
        # still compare equal.
        "svd_processing": runtime.SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": setup.graph_connectivity,
        "is_graph_agnostic_control": (
            setup.graph_connectivity != "observed_connectivity"
        ),
        "feature_alignment_spec": (
            None
            if setup.feature_alignment_spec is None
            else setup.feature_alignment_spec.to_dict()
        ),
        "case_ids": list(runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
        "top_k": setup.top_k,
        "support_reduce": setup.support_reduce,
        "dagformer_tau": setup.dagformer_tau,
        "feature_metadata": setup.feature_metadata.to_metadata_dict(),
        "state_dict": setup.model.state_dict(),
        "trainer_config": runtime._initialized_trainer_config(
            arm_index=arm_index,
            arm_name=arm_name,
            config_index=config_index,
            config=config,
            setup=setup,
        ),
    }
    if setup.backend == "dirgnn":
        payload[runtime.DIRGNN_OPERATOR_CONTRACT_FIELD] = (
            runtime.current_dirgnn_operator_contract()
        )
    else:
        payload[runtime.DAGFORMER_OPERATOR_CONTRACT_FIELD] = dict(
            setup.dagformer_operator_contract
        )
    return payload


def _install_initialized_checkpoint_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    manifest: SimpleNamespace,
) -> tuple[dict[Path, dict[str, object]], list[int]]:
    saved: dict[Path, dict[str, object]] = {}
    seeds: list[int] = []
    monkeypatch.setattr(runtime, "load_log_study_manifest", lambda: manifest)
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: _canonical_configs(manifest, arm_name=arm_name),
    )
    monkeypatch.setattr(
        runtime,
        "_build_initialized_setup",
        lambda arm_name, config: _fake_setup(float(config["hidden_dim"])),
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )
    monkeypatch.setattr(
        runtime,
        "_initialized_checkpoint_payload",
        lambda **kwargs: _fake_initialized_checkpoint_payload(**kwargs),
    )
    monkeypatch.setattr(
        runtime.torch,
        "manual_seed",
        lambda seed: seeds.append(seed),
    )

    def save(path: Path, payload: dict[str, object]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"checkpoint")
        saved[path.resolve()] = payload
        return path

    def load(path: Path, *, device: str) -> tuple[dict[str, object], Any]:
        payload = saved[Path(path).resolve()]
        state_dict = payload["state_dict"]
        assert isinstance(state_dict, dict)
        weight = state_dict["weight"]
        assert torch.is_tensor(weight)
        setup = _fake_setup(float(weight.item()))
        setup.support_reduce = str(payload["support_reduce"])
        return payload, setup

    monkeypatch.setattr(runtime, "atomic_torch_save", save)
    monkeypatch.setattr(
        runtime,
        "load_line_graph_backend_setup_from_checkpoint",
        load,
    )
    return saved, seeds


def _rewrite_manifest(
    path: Path,
    mutate: Any,
) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    unsigned = {
        key: value
        for key, value in payload.items()
        if key != "manifest_sha256"
    }
    payload = {
        **unsigned,
        "manifest_sha256": runtime.stable_json_sha256(unsigned),
    }
    path.write_bytes(
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return payload


def _loaded_initialized_inventory(
    *,
    manifest_path: Path,
    arms: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "_inventory_kind": runtime.INITIALIZED_LOG_CHECKPOINT_KIND,
        "_inventory_identity_sha256": "a" * 64,
        "_manifest_path": str(manifest_path),
        "arms": arms,
    }


def _post_hpo_seed_zero_row(
    manifest: SimpleNamespace,
    *,
    arm_index: int = 0,
    config_index: int = 2,
) -> dict[str, object]:
    arm_name = manifest.arm_names[arm_index]
    config = _canonical_configs(manifest, arm_name=arm_name)[config_index]
    return {
        "arm_index": arm_index,
        "arm_name": arm_name,
        "arm_sha256": manifest.arm(arm_name).row_sha256,
        "backend": manifest.arm(arm_name).grid,
        "operator": manifest.arm(arm_name).operator,
        "modular_selection": manifest.arm(
            arm_name
        ).modular_selection.to_dict(),
        "seed": 0,
        "selected_config_idx": config_index,
        "selected_hpo_row": {"config": config},
    }


def test_trained_inventory_derives_seed_zero_promotions_from_existing_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.line_graph import aggregate_log_post_hpo
    from scripts.line_graph import log_post_hpo_contract

    manifest = _fake_log_manifest()
    row = _post_hpo_seed_zero_row(manifest)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    promotion = tmp_path / "promotion_summary.json"
    promotion.write_text("{}\n", encoding="utf-8")
    row.update(
        {
            "promotion_summary_path": str(promotion),
            "train_output_dir": str(tmp_path),
        }
    )
    plan_path = tmp_path / "post-hpo-plan.json"
    plan_path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "load_log_study_manifest", lambda: manifest)
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: _canonical_configs(manifest, arm_name=arm_name),
    )
    monkeypatch.setattr(
        log_post_hpo_contract,
        "load_evaluation_plan",
        lambda path: {"rows": [row, {**row, "seed": 1}]},
    )
    monkeypatch.setattr(
        aggregate_log_post_hpo,
        "load_promotion_summary",
        lambda selected_row, *, plan: {
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": runtime.sha256_file(checkpoint),
        },
    )

    inventory = runtime.load_trained_log_inventory(plan_path)
    runtime_plan = runtime.build_runtime_comparison_plan(
        log_inventory=inventory,
    )

    assert inventory["_inventory_kind"] == runtime.TRAINED_LOG_INVENTORY_KIND
    assert len(inventory["arms"]) == 1
    assert inventory["arms"][0]["trained"] is True
    assert inventory["arms"][0]["seed"] == 0
    assert runtime_plan["log_inventory"] == {
        "kind": runtime.TRAINED_LOG_INVENTORY_KIND,
        "identity_sha256": inventory["_inventory_identity_sha256"],
    }
    log_cells = [
        cell for cell in runtime_plan["cells"] if cell["family"] == "log"
    ]
    assert len(log_cells) == len(
        runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS
    )
    assert {cell["settings"][0]["trained"] for cell in log_cells} == {True}


def test_trained_inventory_rejects_a_promotion_ineligible_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.line_graph import log_post_hpo_contract

    manifest = _fake_log_manifest()
    row = _post_hpo_seed_zero_row(manifest, arm_index=10)
    plan_path = tmp_path / "post-hpo-plan.json"
    plan_path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "load_log_study_manifest", lambda: manifest)
    monkeypatch.setattr(
        log_post_hpo_contract,
        "load_evaluation_plan",
        lambda path: {"rows": [row]},
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="promotion-eligible component arms",
    ):
        runtime.load_trained_log_inventory(plan_path)


def test_component_config_indices_resolve_only_canonical_component_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: _canonical_configs(manifest, arm_name=arm_name),
    )

    selections = runtime._resolve_component_config_indices(
        {15: 65, 0: 21, 12: 21},
        manifest=manifest,
    )

    assert [selection["arm_index"] for selection in selections] == [0, 12, 15]
    assert [selection["config_index"] for selection in selections] == [21, 21, 65]
    assert [selection["arm_name"] for selection in selections] == [
        manifest.arm_names[0],
        manifest.arm_names[12],
        manifest.arm_names[15],
    ]
    assert all(selection["config"]["backend"] == "dirgnn" for selection in selections)

    for arm_index in (10, 11, 16):
        with pytest.raises(
            runtime.RuntimeComparisonError,
            match="promotion-eligible component arms",
        ):
            runtime._resolve_component_config_indices(
                {arm_index: 1},
                manifest=manifest,
            )
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="at least one explicit component",
    ):
        runtime._resolve_component_config_indices(
            {},
            manifest=manifest,
        )
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="is unavailable",
    ):
        runtime._resolve_component_config_indices(
            {0: 100},
            manifest=manifest,
        )

    mismatched = _canonical_configs(
        manifest,
        arm_name=manifest.arm_names[0],
    )
    mismatched[21]["backend"] = "dagformer"
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: mismatched,
    )
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="backend identity disagree",
    ):
        runtime._resolve_component_config_indices(
            {0: 21},
            manifest=manifest,
        )


def test_initialized_models_use_only_explicit_component_config_indices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    saved, seeds = _install_initialized_checkpoint_fakes(
        monkeypatch,
        manifest=manifest,
    )
    realized_projection_digest = "d" * 64

    def canonical_configs_with_realized_projection(
        arm_name: str,
    ) -> list[dict[str, object]]:
        configs = _canonical_configs(manifest, arm_name=arm_name)
        for config in configs:
            config["log_study_projection_manifest_sha256"] = (
                realized_projection_digest
            )
        return configs

    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        canonical_configs_with_realized_projection,
    )

    result = runtime.build_initialized_log_checkpoints(
        output_root=tmp_path / "initialized",
        component_config_indices={15: 17, 0: 10, 12: 15},
    )

    assert seeds == [0, 0, 0]
    assert [arm["arm_index"] for arm in result["arms"]] == [0, 12, 15]
    assert [arm["config_index"] for arm in result["arms"]] == [10, 15, 17]
    assert [arm["target_granularity"] for arm in result["arms"]] == [
        "component",
        "component",
        "component",
    ]
    assert result["component_arm_inventory"] == {
        "eligible_arm_count": len(
            runtime._component_runtime_arm_names(manifest)
        ),
        "eligible_arm_names": list(
            runtime._component_runtime_arm_names(manifest).values()
        ),
        "materialized_arm_indices": [0, 12, 15],
    }
    assert result["runtime_admissible"] is True
    assert result["accuracy_admissible"] is False
    assert result["trained"] is False
    assert "hpo_producer" not in result
    assert all("hpo_winner" not in arm for arm in result["arms"])
    assert all(
        "log_study_projection_manifest_sha256" not in arm["config"]
        for arm in result["arms"]
    )
    assert all(
        arm["config_sha256"] == runtime.stable_json_sha256(arm["config"])
        for arm in result["arms"]
    )
    assert all(
        "log_study_projection_manifest_sha256"
        not in checkpoint["trainer_config"]["resolved_hparams"]
        for checkpoint in saved.values()
    )

    loaded = runtime.load_initialized_log_checkpoints(
        tmp_path
        / "initialized"
        / "initialized_log_runtime_checkpoints.json"
    )
    assert [arm["config_index"] for arm in loaded["arms"]] == [10, 15, 17]


def test_state_dict_identity_supports_scalar_integer_tensors() -> None:
    inventory, digest = runtime._state_dict_identity(
        {
            "counter": torch.tensor(7, dtype=torch.long),
            "weight": torch.tensor([1.0, 2.0]),
        }
    )

    assert inventory == [
        {
            "name": "counter",
            "dtype": "torch.int64",
            "shape": [],
            "sha256": hashlib.sha256(
                torch.tensor([7], dtype=torch.long)
                .view(torch.uint8)
                .numpy()
                .tobytes()
            ).hexdigest(),
        },
        {
            "name": "weight",
            "dtype": "torch.float32",
            "shape": [2],
            "sha256": hashlib.sha256(
                torch.tensor([1.0, 2.0])
                .view(torch.uint8)
                .numpy()
                .tobytes()
            ).hexdigest(),
        },
    ]
    assert digest == runtime.stable_json_sha256(inventory)


def test_initialized_checkpoint_loader_executes_validated_production_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    _install_initialized_checkpoint_fakes(
        monkeypatch,
        manifest=manifest,
    )
    root = tmp_path / "initialized"
    built = runtime.build_initialized_log_checkpoints(
        output_root=root,
        component_config_indices={0: 0},
    )
    arm = built["arms"][0]
    checkpoint = arm["checkpoint"]
    checkpoint_path = root / checkpoint["path"]

    resolved_path, payload, setup = (
        runtime._load_validated_initialized_checkpoint(
            checkpoint_path=checkpoint_path,
            checkpoint_arm=arm,
            device="cpu",
        )
    )

    assert resolved_path == checkpoint_path.resolve()
    assert payload["checkpoint_policy"] == "initialized_runtime"
    assert setup.support_reduce == "mean"


def test_trained_checkpoint_revalidates_row_state_and_operator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    row = _post_hpo_seed_zero_row(manifest)
    config = dict(row["selected_hpo_row"]["config"])
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    setup = _fake_setup()
    payload = {
        "checkpoint_policy": "best",
        "trainer_config": {"hpo_selection": row["selected_hpo_row"]},
        "state_dict": setup.model.state_dict(),
        runtime.DIRGNN_OPERATOR_CONTRACT_FIELD: (
            runtime.current_dirgnn_operator_contract()
        ),
    }
    arm = {
        "arm_index": row["arm_index"],
        "arm_name": row["arm_name"],
        "target_granularity": "component",
        "backend": row["backend"],
        "config_index": row["selected_config_idx"],
        "config": config,
        "config_sha256": runtime.stable_json_sha256(config),
        "modular_selection": row["modular_selection"],
        "trained": True,
        "seed": 0,
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": runtime.sha256_file(checkpoint),
            "size_bytes": checkpoint.stat().st_size,
        },
    }
    inventory = {"_post_hpo_rows_by_arm_index": {0: row}}
    monkeypatch.setattr(runtime, "load_log_study_manifest", lambda: manifest)
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: _canonical_configs(manifest, arm_name=arm_name),
    )
    monkeypatch.setattr(
        runtime,
        "load_line_graph_backend_setup_from_checkpoint",
        lambda path, device: (payload, setup),
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda loaded: None,
    )

    loaded_path, loaded_payload, loaded_setup = (
        runtime._load_validated_trained_checkpoint(
            checkpoint_arm=arm,
            log_inventory=inventory,
            device="cpu",
        )
    )

    assert loaded_path == checkpoint
    assert loaded_payload is payload
    assert loaded_setup is setup

    payload["state_dict"] = {"weight": torch.tensor([2.0])}
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="state does not match",
    ):
        runtime._load_validated_trained_checkpoint(
            checkpoint_arm=arm,
            log_inventory=inventory,
            device="cpu",
        )
    payload["state_dict"] = setup.model.state_dict()
    payload[runtime.DIRGNN_OPERATOR_CONTRACT_FIELD] = {"operator": "changed"}
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="operator does not match",
    ):
        runtime._load_validated_trained_checkpoint(
            checkpoint_arm=arm,
            log_inventory=inventory,
            device="cpu",
        )


def test_trained_timer_uses_the_validated_seed_zero_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_payload = {"schema_version": 7}
    setup = object()
    arm = {"arm_index": 3, "seed": 0, "trained": True}
    inventory = {"arms": [arm]}
    observed: dict[str, object] = {}
    expected = (object(), object(), 2.5)
    monkeypatch.setattr(
        runtime,
        "_load_validated_trained_checkpoint",
        lambda **kwargs: (checkpoint, checkpoint_payload, setup),
    )
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 1)

    def time_loaded(**kwargs: object) -> tuple[object, object, float]:
        observed.update(kwargs)
        return expected

    monkeypatch.setattr(runtime, "_time_loaded_log_scores", time_loaded)

    result = runtime.time_trained_log_scores(
        checkpoint_arm=arm,
        log_inventory=inventory,
        store="store",
        case_id="3",
        eval_example_count=100,
        support_materialize_batch_size=8,
    )

    assert result == expected
    assert observed == {
        "resolved_checkpoint_path": checkpoint,
        "setup": setup,
        "store": "store",
        "case_id": "3",
        "eval_example_count": 100,
        "support_materialize_batch_size": 8,
        "device": "cuda:0",
        "procedure_id": "trained_log_runtime",
        "accuracy_admissible": True,
        "checkpoint_schema_version": "7",
        "training_seed": 0,
    }


def test_initialized_setup_rejects_backend_incompatible_with_component_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    incompatible_setup = _fake_setup()
    incompatible_setup.backend = "dagformer"
    monkeypatch.setattr(runtime, "load_log_study_manifest", lambda: manifest)
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: _canonical_configs(manifest, arm_name=arm_name),
    )
    monkeypatch.setattr(
        runtime,
        "_build_initialized_setup",
        lambda arm_name, config: incompatible_setup,
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="incompatible with component arm",
    ):
        runtime.build_initialized_log_checkpoints(
            output_root=tmp_path / "initialized",
            component_config_indices={0: 21},
        )


def test_initialized_checkpoint_reload_mismatch_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    saved, _ = _install_initialized_checkpoint_fakes(
        monkeypatch,
        manifest=manifest,
    )
    monkeypatch.setattr(
        runtime,
        "load_line_graph_backend_setup_from_checkpoint",
        lambda path, device: (
            saved[Path(path).resolve()],
            _fake_setup(2.0),
        ),
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="state does not match the state loaded",
    ):
        runtime.build_initialized_log_checkpoints(
            output_root=tmp_path / "initialized",
            component_config_indices={0: 0},
        )


def test_initialized_checkpoint_rejects_wrong_reloaded_modular_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    saved, _ = _install_initialized_checkpoint_fakes(
        monkeypatch,
        manifest=manifest,
    )

    def load(path: Path, *, device: str) -> tuple[dict[str, object], Any]:
        payload = saved[Path(path).resolve()]
        setup = _fake_setup(1.0)
        setup.modular_selection.graph_connectivity = "no_edges"
        setup.graph_connectivity = "no_edges"
        return payload, setup

    monkeypatch.setattr(
        runtime,
        "load_line_graph_backend_setup_from_checkpoint",
        load,
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="reloaded setup does not match",
    ):
        runtime.build_initialized_log_checkpoints(
            output_root=tmp_path / "initialized",
            component_config_indices={0: 0},
        )


@pytest.mark.parametrize(
    "field,mutated_value,error",
    [
        (
            "initialization",
            {"seed": 1, "reset_before_each_arm": True, "training_steps": 0},
            "canonical initialization",
        ),
        (
            "paper_inventory",
            {"id": "paper_16", "case_ids": ["3"]},
            "canonical initialization",
        ),
        (
            "component_arm_inventory",
            {
                "eligible_arm_count": 0,
                "eligible_arm_names": [],
                "materialized_arm_indices": [],
            },
            "component-arm inventory",
        ),
        (
            "canonical_manifest",
            {"manifest_sha256": "c" * 64},
            "canonical initialization",
        ),
    ],
)
def test_initialized_manifest_rejects_redigested_top_level_contract_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    mutated_value: object,
    error: str,
) -> None:
    manifest = _fake_log_manifest()
    _install_initialized_checkpoint_fakes(
        monkeypatch,
        manifest=manifest,
    )
    root = tmp_path / "initialized"
    runtime.build_initialized_log_checkpoints(
        output_root=root,
        component_config_indices={0: 0},
    )
    manifest_path = root / "initialized_log_runtime_checkpoints.json"
    _rewrite_manifest(
        manifest_path,
        lambda payload: payload.__setitem__(field, mutated_value),
    )

    with pytest.raises(runtime.RuntimeComparisonError, match=error):
        runtime.load_initialized_log_checkpoints(manifest_path)


def test_initialized_manifest_rejects_redigested_substituted_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    saved, _ = _install_initialized_checkpoint_fakes(
        monkeypatch,
        manifest=manifest,
    )
    root = tmp_path / "initialized"
    runtime.build_initialized_log_checkpoints(
        output_root=root,
        component_config_indices={0: 0},
    )
    manifest_path = root / "initialized_log_runtime_checkpoints.json"
    checkpoint_path = root / "arms" / "00_arm-00" / "checkpoint.pt"
    substituted_payload = dict(saved[checkpoint_path.resolve()])
    substituted_payload["state_dict"] = {"weight": torch.tensor([9.0])}
    saved[checkpoint_path.resolve()] = substituted_payload
    checkpoint_path.write_bytes(b"substituted-checkpoint")
    inventory, state_sha256 = runtime._state_dict_identity(
        substituted_payload["state_dict"]
    )

    def mutate(payload: dict[str, object]) -> None:
        arm = payload["arms"][0]
        arm["checkpoint"] = {
            "path": arm["checkpoint"]["path"],
            "sha256": runtime.sha256_file(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
        }
        arm["state_dict_inventory"] = inventory
        arm["state_dict_sha256"] = state_sha256

    _rewrite_manifest(manifest_path, mutate)

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="does not match deterministic",
    ):
        runtime.load_initialized_log_checkpoints(manifest_path)


def test_initialized_manifest_rejects_redigested_operator_identity_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    _install_initialized_checkpoint_fakes(
        monkeypatch,
        manifest=manifest,
    )
    root = tmp_path / "initialized"
    runtime.build_initialized_log_checkpoints(
        output_root=root,
        component_config_indices={0: 0},
    )
    manifest_path = root / "initialized_log_runtime_checkpoints.json"
    _rewrite_manifest(
        manifest_path,
        lambda payload: payload["arms"][0].__setitem__(
            "operator_identity_sha256",
            "f" * 64,
        ),
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="state or operator identity changed",
    ):
        runtime.load_initialized_log_checkpoints(manifest_path)


def test_initialized_manifest_rejects_redigested_support_reduction_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    saved, _ = _install_initialized_checkpoint_fakes(
        monkeypatch,
        manifest=manifest,
    )
    root = tmp_path / "initialized"
    runtime.build_initialized_log_checkpoints(
        output_root=root,
        component_config_indices={0: 0},
    )
    manifest_path = root / "initialized_log_runtime_checkpoints.json"
    checkpoint_path = root / "arms" / "00_arm-00" / "checkpoint.pt"
    substituted_payload = dict(saved[checkpoint_path.resolve()])
    substituted_payload["support_reduce"] = "sum"
    saved[checkpoint_path.resolve()] = substituted_payload
    checkpoint_path.write_bytes(b"support-reduction-substitution")

    def mutate(payload: dict[str, object]) -> None:
        arm = payload["arms"][0]
        arm["checkpoint"] = {
            "path": arm["checkpoint"]["path"],
            "sha256": runtime.sha256_file(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
        }

    _rewrite_manifest(manifest_path, mutate)

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="runtime semantics do not match",
    ):
        runtime.load_initialized_log_checkpoints(manifest_path)


def test_initialized_checkpoint_validates_dagformer_operator_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operator_contract = {
        "operator": "dagformer",
        "attention_backend": "factorized",
        "dagformer_tau": 1.0,
    }
    setup = _fake_setup(
        1.0,
        backend="dagformer",
        operator_contract=operator_contract,
    )
    config = {
        "backend": "dagformer",
        "hidden_dim": 1,
        "num_layers": 1,
        "dropout": 0.0,
        "dagformer_tau": 1.0,
    }
    payload = _fake_initialized_checkpoint_payload(
        arm_index=0,
        arm_name="arm-00",
        config_index=0,
        config=config,
        setup=setup,
    )
    trainer_config = payload["trainer_config"]
    assert payload["dagformer_tau"] == 1.0
    assert trainer_config["dagformer_tau"] == 1.0
    assert trainer_config["resolved_hparams"]["dagformer_tau"] == 1.0
    assert (
        payload[runtime.DAGFORMER_OPERATOR_CONTRACT_FIELD]["dagformer_tau"]
        == 1.0
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )

    _, _, operator_sha256 = (
        runtime._validate_initialized_checkpoint_semantics(
            checkpoint_payload=payload,
            loaded_setup=setup,
            expected_setup=setup,
            arm_index=0,
            arm_name="arm-00",
            config_index=0,
            config=config,
            modular_selection=setup.modular_selection.to_dict(),
        )
    )
    assert operator_sha256 == runtime.stable_json_sha256(operator_contract)

    tampered = dict(payload)
    tampered[runtime.DAGFORMER_OPERATOR_CONTRACT_FIELD] = {
        **operator_contract,
        "dagformer_tau": 2.0,
    }
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="operator identity does not match",
    ):
        runtime._validate_initialized_checkpoint_semantics(
            checkpoint_payload=tampered,
            loaded_setup=setup,
            expected_setup=setup,
            arm_index=0,
            arm_name="arm-00",
            config_index=0,
            config=config,
            modular_selection=setup.modular_selection.to_dict(),
        )


def test_initialized_quadratic_dagformer_uses_exact_state_and_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operator_contract = {
        "operator": "dagformer",
        "attention_backend": "quadratic",
    }
    setup = _fake_setup(
        1.0,
        backend="dagformer",
        operator_contract=operator_contract,
    )
    config = {
        "backend": "dagformer",
        "hidden_dim": 1,
        "num_layers": 1,
        "dropout": 0.0,
        "dagformer_attention_backend": "quadratic",
    }
    payload = _fake_initialized_checkpoint_payload(
        arm_index=12,
        arm_name="arm-12",
        config_index=18,
        config=config,
        setup=setup,
    )
    trainer_config = payload["trainer_config"]
    assert payload["dagformer_tau"] is None
    assert "dagformer_tau" not in trainer_config
    assert "dagformer_tau" not in trainer_config["resolved_hparams"]
    unsupported_setup = _fake_setup(
        1.0,
        backend="dagformer",
        operator_contract={
            "operator": "dagformer",
            "attention_backend": "unsupported",
        },
    )
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="unsupported attention backend",
    ):
        runtime._initialized_trainer_config(
            arm_index=12,
            arm_name="arm-12",
            config_index=18,
            config=config,
            setup=unsupported_setup,
        )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )

    runtime._validate_initialized_checkpoint_semantics(
        checkpoint_payload=payload,
        loaded_setup=setup,
        expected_setup=setup,
        arm_index=12,
        arm_name="arm-12",
        config_index=18,
        config=config,
        modular_selection=setup.modular_selection.to_dict(),
    )

    tampered_state = {
        **payload,
        "state_dict": _Model(2.0).state_dict(),
    }
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="state does not match the state loaded",
    ):
        runtime._validate_initialized_checkpoint_semantics(
            checkpoint_payload=tampered_state,
            loaded_setup=setup,
            expected_setup=setup,
            arm_index=12,
            arm_name="arm-12",
            config_index=18,
            config=config,
            modular_selection=setup.modular_selection.to_dict(),
        )

    tampered_operator = {
        **payload,
        runtime.DAGFORMER_OPERATOR_CONTRACT_FIELD: {
            **operator_contract,
            "operator": "tampered",
        },
    }
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="operator identity does not match the operator loaded",
    ):
        runtime._validate_initialized_checkpoint_semantics(
            checkpoint_payload=tampered_operator,
            loaded_setup=setup,
            expected_setup=setup,
            arm_index=12,
            arm_name="arm-12",
            config_index=18,
            config=config,
            modular_selection=setup.modular_selection.to_dict(),
        )


class _QuadraticConvolution(torch.nn.Module):
    def __init__(
        self,
        *,
        rb_trans: str,
        rb_order: int = 1,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.rb_order = rb_order
        self.rb_trans = rb_trans
        self.num_heads = num_heads
        self.b = torch.nn.Parameter(torch.empty(rb_order, num_heads))


def _quadratic_relative_bias_setup(
    *convolutions: torch.nn.Module,
    graph_transformation: str = runtime.GRAPH_TRANSFORMATION_LINE_DIGRAPH,
) -> SimpleNamespace:
    upstream_model = SimpleNamespace(
        convs=torch.nn.ModuleList(convolutions),
    )
    graph_learner = (
        SimpleNamespace(model=upstream_model)
        if graph_transformation == runtime.GRAPH_TRANSFORMATION_LINE_DIGRAPH
        else SimpleNamespace(
            backbone=SimpleNamespace(model=upstream_model),
        )
    )
    return SimpleNamespace(
        backend="dagformer",
        dagformer_operator_contract={"attention_backend": "quadratic"},
        modular_selection=SimpleNamespace(
            graph_transformation=graph_transformation,
        ),
        model=SimpleNamespace(
            graph_learner=graph_learner,
        ),
    )


@pytest.mark.parametrize(
    ("graph_transformation", "rb_trans", "expected"),
    [
        (runtime.GRAPH_TRANSFORMATION_LINE_DIGRAPH, "sigmoid", 0.1),
        (runtime.GRAPH_TRANSFORMATION_LINE_DIGRAPH, "identity", 1.0),
        (runtime.GRAPH_TRANSFORMATION_HETEROGRAPH, "sigmoid", 0.1),
        (runtime.GRAPH_TRANSFORMATION_HETEROGRAPH, "identity", 1.0),
    ],
)
def test_quadratic_relative_bias_uses_pinned_upstream_reset_value(
    graph_transformation: str,
    rb_trans: str,
    expected: float,
) -> None:
    convolutions = [
        _QuadraticConvolution(rb_trans=rb_trans),
        _QuadraticConvolution(rb_trans=rb_trans),
    ]
    for layer_index, convolution in enumerate(convolutions):
        convolution.b.detach().fill_(float(layer_index + 3))
    setup = _quadratic_relative_bias_setup(
        *convolutions,
        graph_transformation=graph_transformation,
    )

    runtime._initialize_quadratic_dagformer_relative_bias(setup)

    for convolution in convolutions:
        assert torch.equal(
            convolution.b.detach(),
            torch.full_like(convolution.b, expected),
        )


@pytest.mark.parametrize("rb_trans", ["softmax", "", None])
def test_quadratic_relative_bias_rejects_unknown_reset_mode(
    rb_trans: object,
) -> None:
    convolution = _QuadraticConvolution(rb_trans="sigmoid")
    convolution.rb_trans = rb_trans
    setup = _quadratic_relative_bias_setup(convolution)

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="unsupported rb_trans",
    ):
        runtime._initialize_quadratic_dagformer_relative_bias(setup)


def test_quadratic_relative_bias_rejects_malformed_state() -> None:
    convolution = _QuadraticConvolution(rb_trans="sigmoid")
    del convolution.b
    setup = _quadratic_relative_bias_setup(convolution)

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="malformed relative-bias state",
    ):
        runtime._initialize_quadratic_dagformer_relative_bias(setup)


def test_canonical_quadratic_component_checkpoints_build_and_reload(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch_sparse")
    output_root = tmp_path / "quadratic-initialized"
    expected_config_indices = {10: 18, 11: 18, 12: 11, 13: 89}

    built = runtime.build_initialized_log_checkpoints(
        output_root=output_root,
        component_config_indices=expected_config_indices,
    )
    loaded = runtime.load_initialized_log_checkpoints(
        output_root / "initialized_log_runtime_checkpoints.json"
    )

    assert [arm["arm_index"] for arm in built["arms"]] == [10, 11, 12, 13]
    assert loaded["manifest_sha256"] == built["manifest_sha256"]
    for arm in built["arms"]:
        assert arm["config_index"] == expected_config_indices[arm["arm_index"]]
        assert arm["config"]["dagformer_attention_backend"] == "quadratic"
        checkpoint_path = output_root / arm["checkpoint"]["path"]
        payload, setup = runtime.load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )
        assert setup.backend == "dagformer"
        assert setup.dagformer_tau is None
        assert payload["dagformer_tau"] is None
        assert "dagformer_tau" not in payload["trainer_config"]
        assert (
            payload[runtime.DAGFORMER_OPERATOR_CONTRACT_FIELD][
                "attention_backend"
            ]
            == "quadratic"
        )


def test_direct_runtime_input_validation_covers_all_cases_and_arms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feature_bank_root = tmp_path / "feature-bank"
    feature_bank_root.mkdir()
    manifest_path = tmp_path / "initialized" / "manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text("{}\n", encoding="utf-8")
    raw_graph = _valid_raw_graph()

    def store(case_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            manifest=SimpleNamespace(
                benchmark="interpbench",
                case_id=case_id,
                feature_version=runtime.INTERPBENCH_RAW_FEATURE_VERSION,
            ),
            load_raw_graph=lambda: raw_graph,
            load_pool_payload=lambda *args, **kwargs: {
                "values": torch.ones(2)
            },
            load_support_episode=lambda *args, **kwargs: SimpleNamespace(
                benchmark="interpbench",
                case_id=case_id,
                support=SimpleNamespace(
                    raw_graph=raw_graph,
                    features=torch.ones(2),
                ),
            ),
        )

    stores = {
        case_id: store(case_id)
        for case_id in runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS
    }
    monkeypatch.setattr(
        runtime,
        "select_case_stores",
        lambda *args, **kwargs: stores,
    )
    preflight_calls: list[object] = []
    monkeypatch.setattr(
        runtime,
        "preflight_support_pool_contracts",
        lambda selected, **kwargs: preflight_calls.append((selected, kwargs)),
    )
    setup = _fake_setup()
    monkeypatch.setattr(
        runtime,
        "_load_validated_initialized_checkpoint",
        lambda **kwargs: (Path(kwargs["checkpoint_path"]), {}, setup),
    )
    arms = []
    for arm_index in (0, 7):
        checkpoint_path = manifest_path.parent / f"arm-{arm_index}.pt"
        checkpoint_path.write_bytes(b"checkpoint")
        arms.append(
            {
                "arm_index": arm_index,
                "checkpoint": {"path": checkpoint_path.name},
            }
        )
    result = runtime.validate_log_runtime_inputs(
        log_inventory=_loaded_initialized_inventory(
            manifest_path=manifest_path,
            arms=arms,
        ),
        feature_bank_root=feature_bank_root,
    )

    assert result == {
        "validated": True,
        "case_ids": list(runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
        "case_count": 16,
        "arm_indices": [0, 7],
        "arm_count": 2,
        "cell_count": 32,
    }
    assert len(preflight_calls) == 1
    assert preflight_calls[0][0] is stores


def test_direct_runtime_input_validation_rejects_nonfinite_bank_tensor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feature_bank_root = tmp_path / "feature-bank"
    feature_bank_root.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    raw_graph = _valid_raw_graph()

    def store(case_id: str) -> SimpleNamespace:
        value = (
            torch.tensor([float("nan")])
            if case_id == runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS[0]
            else torch.ones(1)
        )
        return SimpleNamespace(
            manifest=SimpleNamespace(
                benchmark="interpbench",
                case_id=case_id,
                feature_version=runtime.INTERPBENCH_RAW_FEATURE_VERSION,
            ),
            load_raw_graph=lambda: raw_graph,
            load_pool_payload=lambda *args, **kwargs: {"values": value},
        )

    monkeypatch.setattr(
        runtime,
        "select_case_stores",
        lambda *args, **kwargs: {
            case_id: store(case_id)
            for case_id in runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS
        },
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="non-finite tensor values",
    ):
        runtime.validate_log_runtime_inputs(
            log_inventory=_loaded_initialized_inventory(
                manifest_path=manifest_path,
                arms=[
                    {
                        "arm_index": 0,
                        "checkpoint": {"path": checkpoint_path.name},
                    }
                ],
            ),
            feature_bank_root=feature_bank_root,
        )


def test_direct_runtime_input_validation_rejects_feature_identity_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feature_bank_root = tmp_path / "feature-bank"
    feature_bank_root.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    raw_graph = _valid_raw_graph()
    first_case = runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS[0]

    def store(case_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            manifest=SimpleNamespace(
                benchmark="interpbench",
                case_id=case_id,
                feature_version=(
                    "noncanonical_features"
                    if case_id == first_case
                    else runtime.INTERPBENCH_RAW_FEATURE_VERSION
                ),
            ),
            load_raw_graph=lambda: raw_graph,
            load_pool_payload=lambda *args, **kwargs: {
                "values": torch.ones(1)
            },
        )

    monkeypatch.setattr(
        runtime,
        "select_case_stores",
        lambda *args, **kwargs: {
            case_id: store(case_id)
            for case_id in runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS
        },
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="feature-bank identity is invalid",
    ):
        runtime.validate_log_runtime_inputs(
            log_inventory=_loaded_initialized_inventory(
                manifest_path=manifest_path,
                arms=[
                    {
                        "arm_index": 0,
                        "checkpoint": {"path": checkpoint_path.name},
                    }
                ],
            ),
            feature_bank_root=feature_bank_root,
        )


def test_direct_runtime_input_validation_rejects_materialized_graph_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feature_bank_root = tmp_path / "feature-bank"
    feature_bank_root.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    raw_graph = _valid_raw_graph()
    mismatched_graph = replace(
        raw_graph,
        ground_truth_mask=torch.tensor([0.0, 1.0], dtype=torch.float32),
    )
    first_case = runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS[0]

    def store(case_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            manifest=SimpleNamespace(
                benchmark="interpbench",
                case_id=case_id,
                feature_version=runtime.INTERPBENCH_RAW_FEATURE_VERSION,
            ),
            load_raw_graph=lambda: raw_graph,
            load_pool_payload=lambda *args, **kwargs: {
                "values": torch.ones(1)
            },
            load_support_episode=lambda *args, **kwargs: SimpleNamespace(
                benchmark="interpbench",
                case_id=case_id,
                support=SimpleNamespace(
                    raw_graph=(
                        mismatched_graph if case_id == first_case else raw_graph
                    ),
                    features=torch.ones(1),
                ),
            ),
        )

    monkeypatch.setattr(
        runtime,
        "select_case_stores",
        lambda *args, **kwargs: {
            case_id: store(case_id)
            for case_id in runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS
        },
    )
    monkeypatch.setattr(
        runtime,
        "preflight_support_pool_contracts",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        runtime,
        "_load_validated_initialized_checkpoint",
        lambda **kwargs: (
            Path(kwargs["checkpoint_path"]),
            {},
            _fake_setup(),
        ),
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="feature/graph ordering is invalid",
    ):
        runtime.validate_log_runtime_inputs(
            log_inventory=_loaded_initialized_inventory(
                manifest_path=manifest_path,
                arms=[
                    {
                        "arm_index": 0,
                        "checkpoint": {"path": checkpoint_path.name},
                    }
                ],
            ),
            feature_bank_root=feature_bank_root,
        )


def test_direct_runtime_input_validation_requires_exact_paper_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feature_bank_root = tmp_path / "feature-bank"
    feature_bank_root.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        runtime,
        "select_case_stores",
        lambda *args, **kwargs: {
            case_id: object()
            for case_id in runtime.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS[:-1]
        },
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="exact paper_16 inventory",
    ):
        runtime.validate_log_runtime_inputs(
            log_inventory=_loaded_initialized_inventory(
                manifest_path=manifest_path,
                arms=[
                    {
                        "arm_index": 0,
                        "checkpoint": {"path": "checkpoint.pt"},
                    }
                ],
            ),
            feature_bank_root=feature_bank_root,
        )


@pytest.mark.parametrize("backend", ["dirgnn", "dagformer"])
def test_initialized_log_timer_excludes_input_preparation_and_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    events: list[str] = []
    raw_graph = _valid_raw_graph()

    class _PredictModel:
        def __init__(self, projection_value: float | None) -> None:
            self.projection_value = projection_value

        def state_dict(self) -> dict[str, torch.Tensor]:
            state = {"weight": torch.tensor([1.0])}
            if self.projection_value is not None:
                state["layers.0._mi_factorized_projection"] = torch.tensor(
                    [self.projection_value]
                )
            return state

        def to(self, device: str) -> _PredictModel:
            events.append("model-to")
            return self

        def eval(self) -> _PredictModel:
            events.append("model-eval")
            return self

    def predict(model: Any, episode: Any, *, support_reduce: str) -> torch.Tensor:
        events.append("predict")
        return torch.tensor([0.25, 0.75])

    def make_setup(projection_value: float | None) -> SimpleNamespace:
        selection = _Selection(backend=backend)
        return SimpleNamespace(
            backend=backend,
            modular_selection=selection,
            model=_PredictModel(projection_value),
            predict_fn=predict,
            support_reduce="mean",
            feature_alignment_spec=SimpleNamespace(
                to_dict=lambda: {"alignment_kind": selection.feature_alignment}
            ),
            top_k=None,
            dagformer_tau=1.0 if backend == "dagformer" else None,
            graph_connectivity="observed_connectivity",
            materialize_complete_dag=False,
            dagformer_operator_contract=(
                _fake_dagformer_operator_contract(float(projection_value))
                if projection_value is not None
                else None
            ),
            feature_metadata=SimpleNamespace(
                to_metadata_dict=lambda: {"format": "test"}
            ),
        )

    manifest = _fake_log_manifest(first_backend=backend)
    setup = make_setup(2.0 if backend == "dagformer" else None)
    selection = setup.modular_selection
    expected_setup = make_setup(3.0 if backend == "dagformer" else None)
    config = _canonical_configs(
        manifest,
        arm_name=manifest.arm_names[0],
    )[0]
    payload = _fake_initialized_checkpoint_payload(
        arm_index=0,
        arm_name=manifest.arm_names[0],
        config_index=0,
        config=config,
        setup=setup,
    )
    state_inventory, state_sha256 = runtime._state_dict_identity(
        setup.model.state_dict()
    )
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    checkpoint_arm = {
        "arm_index": 0,
        "arm_name": manifest.arm_names[0],
        "target_granularity": "component",
        "backend": backend,
        "config_index": 0,
        "config": config,
        "config_sha256": runtime.stable_json_sha256(config),
        "modular_selection": selection.to_dict(),
        "checkpoint": {
            "path": "checkpoint.pt",
            "sha256": "d" * 64,
            "size_bytes": checkpoint_path.stat().st_size,
        },
        "state_dict_inventory": state_inventory,
        "state_dict_sha256": state_sha256,
        "operator_identity_sha256": runtime.stable_json_sha256(
            runtime.current_dirgnn_operator_contract()
            if backend == "dirgnn"
            else setup.dagformer_operator_contract
        ),
    }
    episode = SimpleNamespace(
        benchmark="interpbench",
        case_id="3",
        support=SimpleNamespace(raw_graph=raw_graph),
    )
    store = SimpleNamespace(
        load_support_episode=lambda *args, **kwargs: (
            events.append("prepare-episode"),
            episode,
        )[-1]
    )
    monkeypatch.setattr(
        runtime,
        "load_line_graph_backend_setup_from_checkpoint",
        lambda path, device: (payload, setup),
    )
    monkeypatch.setattr(runtime, "load_log_study_manifest", lambda: manifest)
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: _canonical_configs(manifest, arm_name=arm_name),
    )
    monkeypatch.setattr(
        runtime,
        "_build_initialized_setup",
        lambda arm_name, config: expected_setup,
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )
    monkeypatch.setattr(
        runtime,
        "preflight_support_pool_contracts",
        lambda *args, **kwargs: events.append("preflight"),
    )
    monkeypatch.setattr(
        runtime,
        "resolve_support_pool_top_k",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        runtime,
        "ordered_raw_edge_identities",
        lambda graph: ({"edge_idx": 0}, {"edge_idx": 1}),
    )
    monkeypatch.setattr(
        runtime,
        "raw_graph_artifact_hash",
        lambda graph: "c" * 64,
    )
    monkeypatch.setattr(runtime, "sha256_file", lambda path: "d" * 64)
    monkeypatch.setattr(
        runtime.torch.cuda,
        "synchronize",
        lambda device: events.append("sync"),
    )
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 1)
    elapsed = iter((10.0, 12.5))
    monkeypatch.setattr(runtime.time, "perf_counter", lambda: next(elapsed))

    observed_graph, score_vector, seconds = runtime.time_initialized_log_scores(
        checkpoint_path=checkpoint_path,
        checkpoint_arm=checkpoint_arm,
        store=store,
        case_id="3",
        eval_example_count=100,
        support_materialize_batch_size=8,
    )

    assert observed_graph is raw_graph
    assert score_vector.scores.tolist() == [0.25, 0.75]
    assert seconds == 2.5
    assert events == [
        "preflight",
        "prepare-episode",
        "model-to",
        "model-eval",
        "sync",
        "predict",
        "sync",
    ]


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        pytest.param(
            "non_projection_state",
            "non-projection state",
            id="non-projection-state",
        ),
        pytest.param(
            "static_operator",
            "static operator identity",
            id="static-operator",
        ),
    ],
)
def test_initialized_dagformer_rejects_non_projection_semantic_tamper(
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
    error: str,
) -> None:
    manifest = _fake_log_manifest(first_backend="dagformer")
    arm_name = manifest.arm_names[0]
    config = _canonical_configs(manifest, arm_name=arm_name)[0]
    expected_setup = _fake_setup(
        1.0,
        backend="dagformer",
        operator_contract=_fake_dagformer_operator_contract(1.0),
        projection_value=1.0,
    )
    loaded_setup = _fake_setup(
        2.0 if tamper == "non_projection_state" else 1.0,
        backend="dagformer",
        operator_contract=_fake_dagformer_operator_contract(
            2.0,
            random_feature_rank=31 if tamper == "static_operator" else 30,
        ),
        projection_value=2.0,
    )
    payload = _fake_initialized_checkpoint_payload(
        arm_index=0,
        arm_name=arm_name,
        config_index=0,
        config=config,
        setup=loaded_setup,
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )

    with pytest.raises(runtime.RuntimeComparisonError, match=error):
        runtime._validate_initialized_checkpoint_semantics(
            checkpoint_payload=payload,
            loaded_setup=loaded_setup,
            expected_setup=expected_setup,
            arm_index=0,
            arm_name=arm_name,
            config_index=0,
            config=config,
            modular_selection=manifest.arm(arm_name).modular_selection.to_dict(),
        )


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        pytest.param(
            "loaded_state",
            "state does not match the state loaded",
            id="loaded-state",
        ),
        pytest.param(
            "loaded_operator",
            "operator identity does not match the operator loaded",
            id="loaded-operator",
        ),
    ],
)
def test_initialized_dagformer_requires_serialized_loaded_identity(
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
    error: str,
) -> None:
    manifest = _fake_log_manifest(first_backend="dagformer")
    arm_name = manifest.arm_names[0]
    config = _canonical_configs(manifest, arm_name=arm_name)[0]
    expected_setup = _fake_setup(
        1.0,
        backend="dagformer",
        operator_contract=_fake_dagformer_operator_contract(1.0),
        projection_value=1.0,
    )
    serialized_setup = _fake_setup(
        1.0,
        backend="dagformer",
        operator_contract=_fake_dagformer_operator_contract(2.0),
        projection_value=2.0,
    )
    loaded_setup = _fake_setup(
        1.0,
        backend="dagformer",
        operator_contract=_fake_dagformer_operator_contract(
            3.0 if tamper == "loaded_operator" else 2.0
        ),
        projection_value=3.0 if tamper == "loaded_state" else 2.0,
    )
    payload = _fake_initialized_checkpoint_payload(
        arm_index=0,
        arm_name=arm_name,
        config_index=0,
        config=config,
        setup=serialized_setup,
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )

    with pytest.raises(runtime.RuntimeComparisonError, match=error):
        runtime._validate_initialized_checkpoint_semantics(
            checkpoint_payload=payload,
            loaded_setup=loaded_setup,
            expected_setup=expected_setup,
            arm_index=0,
            arm_name=arm_name,
            config_index=0,
            config=config,
            modular_selection=manifest.arm(arm_name).modular_selection.to_dict(),
        )


def test_initialized_log_runtime_requires_one_visible_cuda_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 2)

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="exactly one visible CUDA GPU",
    ):
        runtime.time_initialized_log_scores(
            checkpoint_path=tmp_path / "checkpoint.pt",
            checkpoint_arm={},
            store=object(),
            case_id="3",
            eval_example_count=100,
            support_materialize_batch_size=8,
        )


def test_trained_log_runtime_rejects_cuda_mismatch_before_checkpoint_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        runtime,
        "_load_validated_trained_checkpoint",
        lambda **kwargs: pytest.fail(
            "Trained checkpoint loaded before CUDA admission."
        ),
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="exactly one visible CUDA GPU",
    ):
        runtime.time_trained_log_scores(
            checkpoint_arm={},
            log_inventory={},
            store=object(),
            case_id="3",
            eval_example_count=100,
            support_materialize_batch_size=8,
        )


def test_initialized_log_timer_revalidates_checkpoint_semantics_before_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    config = _canonical_configs(
        manifest,
        arm_name=manifest.arm_names[0],
    )[0]
    expected_setup = _fake_setup(1.0)
    substituted_setup = _fake_setup(2.0)
    substituted_payload = _fake_initialized_checkpoint_payload(
        arm_index=0,
        arm_name=manifest.arm_names[0],
        config_index=0,
        config=config,
        setup=substituted_setup,
    )
    state_inventory, state_sha256 = runtime._state_dict_identity(
        expected_setup.model.state_dict()
    )
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"substituted-checkpoint")
    checkpoint_arm = {
        "arm_index": 0,
        "arm_name": manifest.arm_names[0],
        "target_granularity": "component",
        "backend": "dirgnn",
        "config_index": 0,
        "config": config,
        "config_sha256": runtime.stable_json_sha256(config),
        "modular_selection": expected_setup.modular_selection.to_dict(),
        "checkpoint": {
            "path": "checkpoint.pt",
            "sha256": "d" * 64,
            "size_bytes": checkpoint_path.stat().st_size,
        },
        "state_dict_inventory": state_inventory,
        "state_dict_sha256": state_sha256,
        "operator_identity_sha256": runtime.stable_json_sha256(
            runtime.current_dirgnn_operator_contract()
        ),
    }
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(runtime, "sha256_file", lambda path: "d" * 64)
    monkeypatch.setattr(runtime, "load_log_study_manifest", lambda: manifest)
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: _canonical_configs(manifest, arm_name=arm_name),
    )
    monkeypatch.setattr(
        runtime,
        "_build_initialized_setup",
        lambda arm_name, config: expected_setup,
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )
    monkeypatch.setattr(
        runtime,
        "load_line_graph_backend_setup_from_checkpoint",
        lambda path, device: (substituted_payload, substituted_setup),
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="does not match deterministic",
    ):
        runtime.time_initialized_log_scores(
            checkpoint_path=checkpoint_path,
            checkpoint_arm=checkpoint_arm,
            store=object(),
            case_id="3",
            eval_example_count=100,
            support_materialize_batch_size=8,
        )


def test_initialized_log_timer_rejects_support_reduction_substitution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _fake_log_manifest()
    config = _canonical_configs(
        manifest,
        arm_name=manifest.arm_names[0],
    )[0]
    expected_setup = _fake_setup(1.0)
    substituted_setup = _fake_setup(1.0)
    substituted_setup.support_reduce = "sum"
    substituted_payload = _fake_initialized_checkpoint_payload(
        arm_index=0,
        arm_name=manifest.arm_names[0],
        config_index=0,
        config=config,
        setup=substituted_setup,
    )
    state_inventory, state_sha256 = runtime._state_dict_identity(
        expected_setup.model.state_dict()
    )
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"support-reduction-substitution")
    checkpoint_arm = {
        "arm_index": 0,
        "arm_name": manifest.arm_names[0],
        "target_granularity": "component",
        "backend": "dirgnn",
        "config_index": 0,
        "config": config,
        "config_sha256": runtime.stable_json_sha256(config),
        "modular_selection": expected_setup.modular_selection.to_dict(),
        "checkpoint": {
            "path": "checkpoint.pt",
            "sha256": "d" * 64,
            "size_bytes": checkpoint_path.stat().st_size,
        },
        "state_dict_inventory": state_inventory,
        "state_dict_sha256": state_sha256,
        "operator_identity_sha256": runtime.stable_json_sha256(
            runtime.current_dirgnn_operator_contract()
        ),
    }
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(runtime, "sha256_file", lambda path: "d" * 64)
    monkeypatch.setattr(runtime, "load_log_study_manifest", lambda: manifest)
    monkeypatch.setattr(
        runtime,
        "enumerate_line_graph_log_hpo_configs",
        lambda arm_name: _canonical_configs(manifest, arm_name=arm_name),
    )
    monkeypatch.setattr(
        runtime,
        "_build_initialized_setup",
        lambda arm_name, config: expected_setup,
    )
    monkeypatch.setattr(
        runtime,
        "require_line_graph_setup_launch_ready",
        lambda setup: None,
    )
    monkeypatch.setattr(
        runtime,
        "load_line_graph_backend_setup_from_checkpoint",
        lambda path, device: (substituted_payload, substituted_setup),
    )

    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="runtime semantics do not match",
    ):
        runtime.time_initialized_log_scores(
            checkpoint_path=checkpoint_path,
            checkpoint_arm=checkpoint_arm,
            store=object(),
            case_id="3",
            eval_example_count=100,
            support_materialize_batch_size=8,
        )


def _single_cell_plan(method_id: str = "eap") -> dict[str, object]:
    setting = runtime._method_settings(method_id)[0]
    unsigned = {
        "log_inventory": None,
        "official_release_defaults": (
            runtime.OFFICIAL_RELEASE_BASELINE_SETTINGS.to_dict()
        ),
        "cells": [
            {
                "cell_id": f"official__{method_id}__case_3",
                "family": "official",
                "method_id": method_id,
                "case_id": "3",
                "settings": [setting],
            }
        ],
    }
    return {**unsigned, "plan_sha256": runtime.stable_json_sha256(unsigned)}


@pytest.mark.parametrize("method_id", ["eap", "eap_ig"])
def test_eap_observation_evaluates_complete_scores_after_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method_id: str,
) -> None:
    from mi.data import interpbench_case_adapter

    events: list[str] = []
    raw_graph = _valid_raw_graph()
    monkeypatch.setattr(
        interpbench_case_adapter,
        "load_interpbench_benchmark_case",
        lambda case_id: SimpleNamespace(get_name=lambda: case_id),
    )

    def run(*, case: Any, config: Any) -> Any:
        events.append("score")
        assert config.data_size == 1000
        assert config.seed == 1234
        assert config.threshold is None
        assert config.integrated_grad_steps == 10
        assert config.sp_epochs == 3000
        assert config.sp_learning_rate == 0.01
        assert config.sp_regularization == 1.0
        return runtime.OfficialInterpBenchAttributionResult(
            method_id=method_id,
            method_label=method_id,
            reported_variant=method_id,
            case_id="3",
            runner_class="EAPRunner",
            runner_config_class="EAPConfig",
            model_loader_class="InterpBenchModelLoader",
            output_root=str(tmp_path / "runner"),
            device="cuda:0",
            cuda_device_name="test-gpu",
            method_runtime_seconds=2.5,
            model_artifacts={"files": {"model": {"sha256": "a" * 64}}},
            sampling={},
            raw_graph=raw_graph,
            scores=torch.tensor([0.25, 0.75]),
        )

    monkeypatch.setattr(runtime, "run_official_interpbench_baseline", run)
    def evaluate(**kwargs: Any) -> dict[str, object]:
        events.append("evaluate")
        assert kwargs["score_vector"].scores.tolist() == [0.25, 0.75]
        raw_graph_path = kwargs["config"].raw_graph_path
        assert raw_graph_path == (
            tmp_path / "output" / "setting-00" / "official-raw-graph.pt"
        )
        persisted = torch.load(
            raw_graph_path,
            map_location="cpu",
            weights_only=True,
        )
        persisted_graph = coerce_raw_graph_artifact(persisted)
        validate_raw_graph_artifact(persisted_graph)
        assert raw_graph_artifact_hash(persisted_graph) == (
            raw_graph_artifact_hash(raw_graph)
        )
        assert ordered_raw_edge_identities(persisted_graph) == (
            ordered_raw_edge_identities(raw_graph)
        )
        assert torch.equal(
            persisted_graph.edge_records[0].write_matrix,
            raw_graph.edge_records[0].write_matrix,
        )
        assert torch.equal(
            persisted_graph.edge_records[1].read_matrix,
            raw_graph.edge_records[1].read_matrix,
        )
        return {"case_id": "3"}

    monkeypatch.setattr(runtime, "evaluate_official_interpbench_scores", evaluate)
    observation = runtime.execute_runtime_observation(
        plan=_single_cell_plan(method_id),
        log_inventory=None,
        cell_id=f"official__{method_id}__case_3",
        role="measured",
        cache_regime="cold",
        repetition_index=1,
        feature_bank_root=None,
        model_cache_dir=tmp_path / "model-cache",
        output_root=tmp_path / "output",
        eval_example_count=100,
        support_materialize_batch_size=8,
        source_checkout={},
        expected_repository_sha="e" * 40,
    )

    assert events == ["score", "evaluate"]
    assert observation["runtime_seconds"] == 2.5
    assert observation["setting_results"] == [
        {
            "setting_index": 0,
            "setting": runtime._method_settings(method_id)[0],
            "runtime_seconds": 2.5,
            "method_output_kind": "complete_raw_edge_score_vector",
            "official_evaluation": {"case_id": "3"},
        }
    ]


@pytest.mark.parametrize(
    ("method_id", "expected_threshold", "expected_regularization"),
    [
        ("acdc", 0.025, 1.0),
        ("subnetwork_probing_nodewise", None, 1.0),
        ("subnetwork_probing_edgewise", None, 1.0),
    ],
)
def test_natural_output_observation_uses_fixed_release_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method_id: str,
    expected_threshold: float | None,
    expected_regularization: float,
) -> None:
    from mi.data import interpbench_case_adapter

    monkeypatch.setattr(
        interpbench_case_adapter,
        "load_interpbench_benchmark_case",
        lambda case_id: SimpleNamespace(get_name=lambda: case_id),
    )

    def run(*, case: Any, config: Any) -> Any:
        assert config.data_size == 1000
        assert config.seed == 1234
        assert config.threshold == expected_threshold
        assert config.sp_epochs == 3000
        assert config.sp_learning_rate == 0.01
        assert config.sp_regularization == expected_regularization
        return runtime.OfficialInterpBenchBaselineResult(
            method_id=method_id,
            method_label=method_id,
            reported_variant=method_id,
            case_id="3",
            runner_class="Runner",
            runner_config_class="Config",
            model_loader_class="Loader",
            output_root=str(tmp_path / "runner"),
            device="cuda:0",
            cuda_device_name="test-gpu",
            runtime_seconds=4.0,
            method_runtime_seconds=3.0,
            model_artifacts={},
            sampling={},
            official_evaluation={"case_id": "3"},
        )

    monkeypatch.setattr(runtime, "run_official_interpbench_baseline", run)
    observation = runtime.execute_runtime_observation(
        plan=_single_cell_plan(method_id),
        log_inventory=None,
        cell_id=f"official__{method_id}__case_3",
        role="measured",
        cache_regime="warm",
        repetition_index=1,
        feature_bank_root=tmp_path / "feature-bank",
        model_cache_dir=tmp_path / "model-cache",
        output_root=tmp_path / "output",
        eval_example_count=100,
        support_materialize_batch_size=8,
        source_checkout={},
        expected_repository_sha="e" * 40,
    )

    assert observation["runtime_seconds"] == 3.0
    assert observation["setting_results"][0]["method_output_kind"] == (
        "official_thresholded_circuit"
    )


def _complete_combined_observations(
    plan: dict[str, object],
    *,
    baseline_plan_sha256: str,
) -> list[dict[str, object]]:
    cells = {str(cell["cell_id"]): cell for cell in plan["cells"]}
    observations: list[dict[str, object]] = []
    for cell_id, role, regime, repetition in runtime.expected_observation_keys(
        plan
    ):
        cell = cells[cell_id]
        output_kind = (
            "complete_raw_edge_score_vector"
            if (
                cell["family"] == "log"
                or cell["method_id"] in {"eap", "eap_ig"}
            )
            else "official_thresholded_circuit"
        )
        observations.append(
            {
                "schema_version": runtime.RUNTIME_COMPARISON_SCHEMA_VERSION,
                "artifact_kind": runtime.RUNTIME_OBSERVATION_KIND,
                "plan_sha256": (
                    baseline_plan_sha256
                    if cell["family"] == "official"
                    else plan["plan_sha256"]
                ),
                "cell_id": cell_id,
                "family": cell["family"],
                "method_id": cell["method_id"],
                "case_id": cell["case_id"],
                "role": role,
                "cache_regime": regime,
                "repetition_index": repetition,
                "status": "success",
                "measured": role == "measured",
                "setting_results": [
                    {
                        "setting_index": 0,
                        "setting": cell["settings"][0],
                        "runtime_seconds": float(repetition + 1),
                        "method_output_kind": output_kind,
                        "official_evaluation": {},
                    }
                ],
                "runtime_seconds": float(repetition + 1),
            }
        )
    return observations


def test_collection_combines_exact_baseline_and_log_observations() -> None:
    baseline_plan = runtime.build_runtime_comparison_plan()
    plan = runtime.build_runtime_comparison_plan(
        log_inventory=_checkpoint_manifest(0, 5, 12, 15),
    )
    observations = _complete_combined_observations(
        plan,
        baseline_plan_sha256=str(baseline_plan["plan_sha256"]),
    )

    collection = runtime.collect_runtime_observations(
        plan=plan,
        observations=observations,
    )
    assert collection["complete"] is True
    assert collection["plan_sha256"] == plan["plan_sha256"]
    assert collection["cell_count"] == 144
    assert collection["observation_count"] == 1584
    assert {
        observation["plan_sha256"] for observation in observations
    } == {
        baseline_plan["plan_sha256"],
        plan["plan_sha256"],
    }

    with pytest.raises(runtime.RuntimeComparisonError, match="missing 1"):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=observations[:-1],
        )
    with pytest.raises(runtime.RuntimeComparisonError, match="duplicated"):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=[*observations, observations[-1]],
        )
    tampered = [dict(observation) for observation in observations]
    tampered[0]["runtime_seconds"] = 99.0
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="total is inconsistent",
    ):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=tampered,
        )
    setting_tamper = [dict(observation) for observation in observations]
    tampered_result = dict(setting_tamper[0]["setting_results"][0])
    tampered_result["setting"] = {"attribution_output": "thresholded"}
    setting_tamper[0]["setting_results"] = [tampered_result]
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="setting result is inconsistent",
    ):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=setting_tamper,
        )
    bool_setting_tamper = [dict(observation) for observation in observations]
    sp_index = next(
        index
        for index, observation in enumerate(bool_setting_tamper)
        if observation["method_id"] == "subnetwork_probing_nodewise"
    )
    sp_result = dict(bool_setting_tamper[sp_index]["setting_results"][0])
    sp_result["setting"] = {"sp_regularization": True}
    bool_setting_tamper[sp_index]["setting_results"] = [sp_result]
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="setting result is inconsistent",
    ):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=bool_setting_tamper,
        )
    bool_index_tamper = [dict(observation) for observation in observations]
    bool_index_result = dict(bool_index_tamper[0]["setting_results"][0])
    bool_index_result["setting_index"] = False
    bool_index_tamper[0]["setting_results"] = [bool_index_result]
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="setting_results.setting_index must be an exact integer",
    ):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=bool_index_tamper,
        )
    bool_schema_tamper = [dict(observation) for observation in observations]
    bool_schema_tamper[0]["schema_version"] = True
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="schema_version must be an exact integer",
    ):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=bool_schema_tamper,
        )
    role_type_tamper = [dict(observation) for observation in observations]
    role_type_tamper[0]["role"] = 1
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="role or cache regime is malformed",
    ):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=role_type_tamper,
        )
    identity_tamper = [dict(observation) for observation in observations]
    identity_tamper[0]["case_id"] = "4"
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="cell identity is inconsistent",
    ):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=identity_tamper,
        )
    type_tamper = [dict(observation) for observation in observations]
    type_tamper[0]["case_id"] = 3
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="scientific cell identity is malformed",
    ):
        runtime.collect_runtime_observations(
            plan=plan,
            observations=type_tamper,
        )
    duplicate_arm_plan = json.loads(json.dumps(plan))
    log_cells = [
        cell
        for cell in duplicate_arm_plan["cells"]
        if cell["family"] == "log"
    ]
    duplicate_method = log_cells[-1]["method_id"]
    for cell in log_cells:
        if cell["method_id"] == duplicate_method:
            cell["settings"][0]["arm_index"] = 0
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="LoG arm index is invalid",
    ):
        runtime.collect_runtime_observations(
            plan=duplicate_arm_plan,
            observations=[],
        )
    bool_plan = json.loads(json.dumps(plan))
    sp_cells = [
        cell
        for cell in bool_plan["cells"]
        if cell["method_id"] == "subnetwork_probing_nodewise"
    ]
    for cell in sp_cells:
        cell["settings"] = [{"sp_regularization": True}]
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="official settings are inconsistent",
    ):
        runtime.collect_runtime_observations(
            plan=bool_plan,
            observations=[],
        )
    negative_config_plan = json.loads(json.dumps(plan))
    first_log_method = next(
        cell["method_id"]
        for cell in negative_config_plan["cells"]
        if cell["family"] == "log"
    )
    for cell in negative_config_plan["cells"]:
        if cell["method_id"] == first_log_method:
            cell["settings"][0]["config_index"] = -1
    with pytest.raises(
        runtime.RuntimeComparisonError,
        match="LoG config index is invalid",
    ):
        runtime.collect_runtime_observations(
            plan=negative_config_plan,
            observations=[],
        )
    baseline_observations = _complete_combined_observations(
        baseline_plan,
        baseline_plan_sha256=str(baseline_plan["plan_sha256"]),
    )
    baseline_collection = runtime.collect_runtime_observations(
        plan=baseline_plan,
        observations=baseline_observations,
    )
    assert baseline_collection["cell_count"] == 80
