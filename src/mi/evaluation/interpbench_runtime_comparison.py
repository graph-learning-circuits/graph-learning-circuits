"""Timing circuit-discovery methods against each other on InterpBench.

The timed interval covers method execution alone.
Input preparation happens before it and structural evaluation after it, so a
method is not charged for loading a benchmark or for being scored.

Two kinds of checkpoint are accepted.
Trained ones give the runtime that is reported.
Deterministically initialized ones give runtime for arms with no trained
checkpoint; their scores are meaningless and are never read as accuracy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Literal

import torch

from config.line_graph_hpo import enumerate_line_graph_log_hpo_configs
from config.line_graph_log_study import load_log_study_manifest
from mi.data.feature_bank import (
    INTERPBENCH_RAW_FEATURE_VERSION,
    FeatureBankLayout,
    atomic_torch_save,
)
from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.evaluation.official_interpbench_baselines import (
    OfficialInterpBenchAttributionResult,
    OfficialInterpBenchBaselineConfig,
    OfficialInterpBenchBaselineResult,
    run_official_interpbench_baseline,
)
from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS,
    OfficialInterpBenchEvaluationConfig,
    OfficialInterpBenchScoreVector,
    evaluate_official_interpbench_scores,
    ordered_raw_edge_identities,
)
from mi.file_io import atomic_write_json, sha256_file
from mi.graphs.raw_graph_artifact import raw_graph_artifact_hash
from mi.importance.modular_pipeline import (
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
)
from mi.importance.training.line_graph_experiment import (
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    DAGFORMER_OPERATOR_CONTRACT_FIELD,
    DIRGNN_OPERATOR_CONTRACT_FIELD,
    build_line_graph_backend,
    current_component_edge_pipeline_contract,
    current_dirgnn_operator_contract,
    load_line_graph_backend_setup_from_checkpoint,
    preflight_support_pool_contracts,
    require_line_graph_setup_launch_ready,
    resolve_support_pool_top_k,
    select_case_stores,
)


RUNTIME_COMPARISON_SCHEMA_VERSION = 1
INITIALIZED_LOG_CHECKPOINT_SCHEMA_VERSION = 1
INITIALIZED_LOG_CHECKPOINT_KIND = "initialized_log_runtime_checkpoints"
TRAINED_LOG_INVENTORY_KIND = "post_hpo_seed0_trained_checkpoints"
RUNTIME_PLAN_KIND = "interpbench_runtime_comparison_plan"
RUNTIME_OBSERVATION_KIND = "interpbench_runtime_comparison_observation"
RUNTIME_COLLECTION_KIND = "interpbench_runtime_comparison_collection"

INTERPBENCH_PAPER_RELEASE_COMMIT = (
    "33569d43423aa95a53ac60d7877d0e47628184cd"
)
INTERPBENCH_PAPER_RELEASE_ZENODO_RECORD = "12797321"
PUBLISHED_EAP_IG_STEPS = 10
PUBLISHED_SP_EPOCHS = 3000
OFFICIAL_RELEASE_DATA_SIZE = 1000
OFFICIAL_RELEASE_CLI_SEED = 1234
OFFICIAL_RELEASE_SP_LEARNING_RATE = 0.01
OFFICIAL_RELEASE_ACDC_THRESHOLD = 0.025
OFFICIAL_RELEASE_SP_REGULARIZATION = 1.0
INITIALIZATION_SEED = 0
WARM_PRIME_REPETITIONS = 1
MEASURED_REPETITIONS_PER_REGIME = 5

OFFICIAL_METHOD_IDS = (
    "eap",
    "eap_ig",
    "acdc",
    "subnetwork_probing_nodewise",
    "subnetwork_probing_edgewise",
)
COLD_CACHE_REGIME = "cold"
WARM_CACHE_REGIME = "warm"
CACHE_REGIMES = (COLD_CACHE_REGIME, WARM_CACHE_REGIME)
ObservationRole = Literal["warm_prime", "measured"]


class RuntimeComparisonError(ValueError):
    """Raised when the runtime-comparison contract is incomplete or inconsistent."""


@dataclass(frozen=True)
class OfficialReleaseBaselineSettings:
    """Final deposited-release defaults fixed by the runtime protocol."""

    data_size: int = OFFICIAL_RELEASE_DATA_SIZE
    seed: int = OFFICIAL_RELEASE_CLI_SEED
    sp_learning_rate: float = OFFICIAL_RELEASE_SP_LEARNING_RATE
    acdc_threshold: float = OFFICIAL_RELEASE_ACDC_THRESHOLD
    sp_regularization: float = OFFICIAL_RELEASE_SP_REGULARIZATION

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, object],
    ) -> OfficialReleaseBaselineSettings:
        """Require the exact immutable deposited-release default payload."""
        expected = cls().to_dict()
        if dict(value) != expected:
            raise RuntimeComparisonError(
                "Runtime plan does not use the exact deposited-release defaults."
            )
        return cls()

    def to_dict(self) -> dict[str, object]:
        """Return the stable JSON representation."""
        return {
            "data_size": self.data_size,
            "seed": self.seed,
            "sp_learning_rate": self.sp_learning_rate,
            "acdc_threshold": self.acdc_threshold,
            "sp_regularization": self.sp_regularization,
        }


OFFICIAL_RELEASE_BASELINE_SETTINGS = OfficialReleaseBaselineSettings()


def stable_json_sha256(value: object) -> str:
    """Hash one JSON-compatible value with stable key and whitespace semantics."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _exact_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeComparisonError(f"{field} must be an exact integer.")
    return value


def _positive_int(value: object, *, field: str) -> int:
    resolved = _exact_int(value, field=field)
    if resolved <= 0:
        raise RuntimeComparisonError(f"{field} must be positive.")
    return resolved


def _finite_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeComparisonError(f"{field} must be a finite number.")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise RuntimeComparisonError(f"{field} must be a finite number.")
    return resolved


def _positive_float(value: object, *, field: str) -> float:
    resolved = _finite_float(value, field=field)
    if resolved <= 0:
        raise RuntimeComparisonError(f"{field} must be positive.")
    return resolved


def _state_dict_identity(
    state_dict: Mapping[str, torch.Tensor],
) -> tuple[list[dict[str, object]], str]:
    records: list[dict[str, object]] = []
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not torch.is_tensor(tensor):
            raise RuntimeComparisonError(
                f"State-dict entry {name!r} is not a tensor."
            )
        cpu = tensor.detach().cpu().contiguous()
        raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
        records.append(
            {
                "name": name,
                "dtype": str(cpu.dtype),
                "shape": list(cpu.shape),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return records, stable_json_sha256(records)


def _initialize_quadratic_dagformer_relative_bias(setup: Any) -> None:
    """Apply the pinned upstream reset values to quadratic relative bias."""
    if setup.backend != "dagformer":
        return
    operator_contract = setup.dagformer_operator_contract
    if not isinstance(operator_contract, Mapping):
        raise RuntimeComparisonError(
            "Initialized DAGformer setup lacks its operator contract."
        )
    if operator_contract.get("attention_backend") != "quadratic":
        return
    graph_learner = getattr(setup.model, "graph_learner", None)
    selection = setup.modular_selection
    graph_transformation = getattr(selection, "graph_transformation", None)
    if graph_transformation == GRAPH_TRANSFORMATION_LINE_DIGRAPH:
        upstream_model = getattr(graph_learner, "model", None)
    elif graph_transformation == GRAPH_TRANSFORMATION_HETEROGRAPH:
        backbone = getattr(graph_learner, "backbone", None)
        upstream_model = getattr(backbone, "model", None)
    else:
        raise RuntimeComparisonError(
            "Quadratic DAGformer setup has an unsupported graph transformation."
        )
    convolutions = getattr(upstream_model, "convs", None)
    if not isinstance(convolutions, torch.nn.ModuleList) or not convolutions:
        raise RuntimeComparisonError(
            "Quadratic DAGformer setup lacks its pinned upstream convolutions."
        )
    for layer_index, convolution in enumerate(convolutions):
        rb_order = getattr(convolution, "rb_order", None)
        num_heads = getattr(convolution, "num_heads", None)
        relative_bias = getattr(convolution, "b", None)
        if (
            isinstance(rb_order, bool)
            or not isinstance(rb_order, int)
            or rb_order <= 0
            or isinstance(num_heads, bool)
            or not isinstance(num_heads, int)
            or num_heads <= 0
            or not isinstance(relative_bias, torch.nn.Parameter)
            or not relative_bias.is_floating_point()
            or tuple(relative_bias.shape) != (rb_order, num_heads)
        ):
            raise RuntimeComparisonError(
                "Quadratic DAGformer convolution "
                f"{layer_index} has malformed relative-bias state."
            )
        rb_trans = getattr(convolution, "rb_trans", None)
        if rb_trans == "sigmoid":
            reset_value = 0.1
        elif rb_trans == "identity":
            reset_value = 1.0
        else:
            raise RuntimeComparisonError(
                "Quadratic DAGformer convolution "
                f"{layer_index} has unsupported rb_trans {rb_trans!r}."
            )
        with torch.no_grad():
            relative_bias.fill_(reset_value)


def _build_initialized_setup(
    *,
    arm_name: str,
    config: Mapping[str, object],
) -> Any:
    manifest = load_log_study_manifest()
    arm = manifest.arm(arm_name)
    setup = build_line_graph_backend(
        arm.grid,
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        num_heads=int(config.get("num_heads", 4)),
        dropout=float(config["dropout"]),
        use_bn=bool(config.get("use_bn", True)),
        use_gumbel=bool(config.get("use_gumbel", True)),
        max_context_edges_per_batch=int(
            config.get(
                "max_context_edges_per_batch",
                config.get("max_contexts_per_batch", 0),
            )
        ),
        complete_dag_eval_contexts_per_batch=int(
            config.get("complete_dag_eval_contexts_per_batch", 0)
        ),
        top_k=None,
        feature_alignment=arm.modular_selection.feature_alignment,
        alignment_input_dim=(
            int(config["alignment_input_dim"])
            if "alignment_input_dim" in config
            else None
        ),
        feature_attention_max_batch_size=(
            int(config["feature_attention_max_batch_size"])
            if "feature_attention_max_batch_size" in config
            else None
        ),
        feature_attention_role_dim=(
            int(config["feature_attention_role_dim"])
            if "feature_attention_role_dim" in config
            else None
        ),
        feature_attention_num_layers=(
            int(config["feature_attention_num_layers"])
            if "feature_attention_num_layers" in config
            else None
        ),
        feature_attention_num_heads=(
            int(config["feature_attention_num_heads"])
            if "feature_attention_num_heads" in config
            else None
        ),
        modular_selection=arm.modular_selection,
        dagformer_attention_backend=str(
            config.get("dagformer_attention_backend", "quadratic")
        ),
        dagformer_random_feature_rank=int(
            config.get("dagformer_random_feature_rank", 30)
        ),
        dagformer_projection_seed=int(
            config.get("dagformer_projection_seed", 0)
        ),
        dagformer_numerical_stabilizer=float(
            config.get("dagformer_numerical_stabilizer", 1e-6)
        ),
        dagformer_tau=(
            float(config["dagformer_tau"])
            if "dagformer_tau" in config
            else None
        ),
    )
    _initialize_quadratic_dagformer_relative_bias(setup)
    return setup


def _initialized_trainer_config(
    *,
    arm_index: int,
    arm_name: str,
    config_index: int,
    config: Mapping[str, object],
    setup: Any,
) -> dict[str, object]:
    """Build the exact loader-facing metadata for one initialized model."""
    selection = setup.modular_selection
    if selection is None:
        raise RuntimeComparisonError(
            f"Initialized LoG arm {arm_name!r} lacks a modular selection."
        )
    resolved_hparams = dict(config)
    trainer_config: dict[str, object] = {
        "seed": INITIALIZATION_SEED,
        "training_steps": 0,
        "runtime_only_initialized": True,
        "arm_index": arm_index,
        "arm_name": arm_name,
        "config_index": config_index,
        "modular_selection": selection.to_dict(),
        "resolved_hparams": resolved_hparams,
    }
    if setup.backend == "dagformer":
        operator_contract = setup.dagformer_operator_contract
        if not isinstance(operator_contract, Mapping):
            raise RuntimeComparisonError(
                "Initialized DAGformer setup lacks its operator contract."
            )
        attention_backend = operator_contract.get("attention_backend")
        if attention_backend == "factorized":
            dagformer_tau = _finite_float(
                setup.dagformer_tau,
                field="dagformer_tau",
            )
            if resolved_hparams.get("dagformer_tau") != dagformer_tau:
                raise RuntimeComparisonError(
                    "Initialized DAGformer setup does not match its canonical tau."
                )
            trainer_config["dagformer_tau"] = dagformer_tau
        elif attention_backend != "quadratic":
            raise RuntimeComparisonError(
                "Initialized DAGformer setup has an unsupported attention backend."
            )
    return trainer_config


def _initialized_checkpoint_payload(
    *,
    arm_index: int,
    arm_name: str,
    config_index: int,
    config: Mapping[str, object],
    setup: Any,
) -> dict[str, object]:
    selection = setup.modular_selection
    if selection is None:
        raise RuntimeComparisonError(
            f"Initialized LoG arm {arm_name!r} lacks a modular selection."
        )
    component_contract = current_component_edge_pipeline_contract(selection)
    payload: dict[str, object] = {
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: component_contract,
        "state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in setup.model.state_dict().items()
        },
        "backend": setup.backend,
        "modular_selection": selection.to_dict(),
        # The persisted payload still carries the SVD-processing key at its one
        # accepted value, so it compares equal to older checkpoints that also
        # carried it.
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": setup.graph_connectivity,
        "is_graph_agnostic_control": (
            setup.graph_connectivity != "observed_connectivity"
        ),
        "feature_alignment_spec": (
            None
            if setup.feature_alignment_spec is None
            else setup.feature_alignment_spec.to_dict()
        ),
        "case_ids": list(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
        "top_k": setup.top_k,
        "support_reduce": setup.support_reduce,
        "dagformer_tau": setup.dagformer_tau,
        "feature_metadata": setup.feature_metadata.to_metadata_dict(),
        "checkpoint_policy": "initialized_runtime",
        "trainer_config": _initialized_trainer_config(
            arm_index=arm_index,
            arm_name=arm_name,
            config_index=config_index,
            config=config,
            setup=setup,
        ),
    }
    if setup.backend == "dirgnn":
        payload[DIRGNN_OPERATOR_CONTRACT_FIELD] = current_dirgnn_operator_contract()
    if setup.dagformer_operator_contract is not None:
        payload[DAGFORMER_OPERATOR_CONTRACT_FIELD] = dict(
            setup.dagformer_operator_contract
        )
    return payload


def _setup_operator_contract(setup: Any) -> dict[str, object]:
    if setup.backend == "dirgnn":
        return current_dirgnn_operator_contract()
    if setup.backend == "dagformer" and isinstance(
        setup.dagformer_operator_contract,
        Mapping,
    ):
        return dict(setup.dagformer_operator_contract)
    raise RuntimeComparisonError(
        f"Initialized setup has no operator contract for backend {setup.backend!r}."
    )


def _setup_runtime_semantics(setup: Any) -> dict[str, object]:
    selection = setup.modular_selection
    if selection is None:
        raise RuntimeComparisonError(
            "Initialized setup lacks its modular selection."
        )
    return {
        "backend": setup.backend,
        "modular_selection": selection.to_dict(),
        "feature_alignment_spec": (
            None
            if setup.feature_alignment_spec is None
            else setup.feature_alignment_spec.to_dict()
        ),
        "top_k": setup.top_k,
        "support_reduce": setup.support_reduce,
        "dagformer_tau": setup.dagformer_tau,
        "feature_metadata": setup.feature_metadata.to_metadata_dict(),
        "graph_connectivity": setup.graph_connectivity,
        "materialize_complete_dag": setup.materialize_complete_dag,
    }


def _validate_initialized_checkpoint_semantics(
    *,
    checkpoint_payload: Mapping[str, object],
    loaded_setup: Any,
    expected_setup: Any,
    arm_index: int,
    arm_name: str,
    config_index: int,
    config: Mapping[str, object],
    modular_selection: Mapping[str, object],
) -> tuple[list[dict[str, object]], str, str]:
    """Bind loaded checkpoint state and semantics to one canonical arm."""
    expected_selection = dict(modular_selection)
    expected_config = dict(config)
    expected_backend = str(expected_config["backend"])
    expected_trainer_config = _initialized_trainer_config(
        arm_index=arm_index,
        arm_name=arm_name,
        config_index=config_index,
        config=expected_config,
        setup=expected_setup,
    )
    for label, setup in (("expected", expected_setup), ("reloaded", loaded_setup)):
        selection = setup.modular_selection
        if (
            setup.backend != expected_backend
            or selection is None
            or selection.to_dict() != expected_selection
        ):
            raise RuntimeComparisonError(
                f"Initialized checkpoint {label} setup does not match "
                f"component arm {arm_name!r}."
            )
        try:
            require_line_graph_setup_launch_ready(setup)
        except (RuntimeError, TypeError, ValueError) as error:
            raise RuntimeComparisonError(
                f"Initialized checkpoint {label} setup is not launch-ready "
                f"for component arm {arm_name!r}."
            ) from error
    expected_setup_semantics = _setup_runtime_semantics(expected_setup)
    if _setup_runtime_semantics(loaded_setup) != expected_setup_semantics:
        raise RuntimeComparisonError(
            f"Initialized checkpoint runtime semantics do not match component "
            f"arm {arm_name!r}."
        )
    trainer_config = checkpoint_payload.get("trainer_config")
    expected_payload_semantics = {
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(
                expected_setup.modular_selection
            )
        ),
        "backend": expected_backend,
        "modular_selection": expected_selection,
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": expected_setup.graph_connectivity,
        "is_graph_agnostic_control": (
            expected_setup.graph_connectivity != "observed_connectivity"
        ),
        "feature_alignment_spec": expected_setup_semantics[
            "feature_alignment_spec"
        ],
        "case_ids": list(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
        "top_k": expected_setup.top_k,
        "support_reduce": expected_setup.support_reduce,
        "dagformer_tau": expected_setup.dagformer_tau,
        "feature_metadata": expected_setup_semantics["feature_metadata"],
    }
    if (
        checkpoint_payload.get("checkpoint_policy") != "initialized_runtime"
        or any(
            key not in checkpoint_payload
            or checkpoint_payload.get(key) != expected_value
            for key, expected_value in expected_payload_semantics.items()
        )
        or not isinstance(trainer_config, Mapping)
        or dict(trainer_config) != expected_trainer_config
    ):
        raise RuntimeComparisonError(
            f"Initialized checkpoint metadata does not match component arm "
            f"{arm_name!r}."
        )
    serialized_state = checkpoint_payload.get("state_dict")
    if not isinstance(serialized_state, Mapping):
        raise RuntimeComparisonError(
            f"Initialized checkpoint lacks state tensors for {arm_name!r}."
        )
    expected_state = expected_setup.model.state_dict()
    loaded_state = loaded_setup.model.state_dict()
    expected_inventory, expected_sha256 = _state_dict_identity(expected_state)
    serialized_inventory, serialized_sha256 = _state_dict_identity(
        serialized_state
    )
    loaded_inventory, loaded_sha256 = _state_dict_identity(loaded_state)
    if (
        loaded_inventory != serialized_inventory
        or loaded_sha256 != serialized_sha256
    ):
        raise RuntimeComparisonError(
            f"Initialized checkpoint state does not match the state loaded for "
            f"component arm {arm_name!r}."
        )
    expected_operator = _setup_operator_contract(expected_setup)
    loaded_operator = _setup_operator_contract(loaded_setup)
    factorized_dagformer = (
        expected_backend == "dagformer"
        and expected_operator.get("attention_backend") == "factorized"
    )
    if factorized_dagformer:
        projection_suffix = "._mi_factorized_projection"
        expected_static_state = {
            name: tensor
            for name, tensor in expected_state.items()
            if not name.endswith(projection_suffix)
        }
        serialized_static_state = {
            name: tensor
            for name, tensor in serialized_state.items()
            if not name.endswith(projection_suffix)
        }
        loaded_static_state = {
            name: tensor
            for name, tensor in loaded_state.items()
            if not name.endswith(projection_suffix)
        }
        expected_static_identity = _state_dict_identity(expected_static_state)
        if (
            _state_dict_identity(serialized_static_state)
            != expected_static_identity
            or _state_dict_identity(loaded_static_state)
            != expected_static_identity
        ):
            raise RuntimeComparisonError(
                f"Initialized checkpoint non-projection state does not match "
                f"deterministic arm {arm_name!r} initialization."
            )
    elif (
        serialized_inventory != expected_inventory
        or loaded_inventory != expected_inventory
        or serialized_sha256 != expected_sha256
        or loaded_sha256 != expected_sha256
    ):
        raise RuntimeComparisonError(
            f"Initialized checkpoint state does not match deterministic arm "
            f"{arm_name!r} initialization."
        )
    operator_field = (
        DIRGNN_OPERATOR_CONTRACT_FIELD
        if expected_backend == "dirgnn"
        else DAGFORMER_OPERATOR_CONTRACT_FIELD
    )
    serialized_operator = checkpoint_payload.get(operator_field)
    if not isinstance(serialized_operator, Mapping):
        raise RuntimeComparisonError(
            f"Initialized checkpoint operator identity does not match "
            f"component arm {arm_name!r}."
        )
    serialized_operator = dict(serialized_operator)
    if loaded_operator != serialized_operator:
        raise RuntimeComparisonError(
            f"Initialized checkpoint operator identity does not match the "
            f"operator loaded for component arm {arm_name!r}."
        )
    if factorized_dagformer:
        expected_static_operator = dict(expected_operator)
        expected_static_operator.pop("projection_manifest", None)
        serialized_static_operator = dict(serialized_operator)
        serialized_static_operator.pop("projection_manifest", None)
        if serialized_static_operator != expected_static_operator:
            raise RuntimeComparisonError(
                f"Initialized checkpoint static operator identity does not match "
                f"component arm {arm_name!r}."
            )
    elif serialized_operator != expected_operator:
        raise RuntimeComparisonError(
            f"Initialized checkpoint operator identity does not match "
            f"component arm {arm_name!r}."
        )
    return (
        loaded_inventory,
        loaded_sha256,
        stable_json_sha256(serialized_operator),
    )


def _component_runtime_arm_names(manifest: Any) -> dict[int, str]:
    component_names = {
        arm_index: str(arm.name)
        for arm_index, arm in enumerate(manifest.arms)
        if (
            arm.promotion_eligible
            and arm.modular_selection.graph_transformation != "neuron_graph"
        )
    }
    if not component_names:
        raise RuntimeComparisonError(
            "The canonical study has no promotion-eligible component arms."
        )
    return component_names


def _static_runtime_log_config(
    config: Mapping[str, object],
) -> dict[str, object]:
    """Remove the run-realized projection digest from a canonical LoG row."""
    resolved = dict(config)
    resolved.pop("log_study_projection_manifest_sha256", None)
    return resolved


def _canonical_component_arm_contract(
    arm: Mapping[str, object],
    *,
    manifest: Any,
    component_names: Mapping[int, str],
) -> tuple[int, str, int, dict[str, object], Any]:
    arm_index = _exact_int(arm.get("arm_index"), field="arm_index")
    if arm_index not in component_names:
        raise RuntimeComparisonError(
            "LoG runtime accepts only promotion-eligible component arms from "
            "the current study catalog."
        )
    expected_name = str(component_names[arm_index])
    if (
        arm.get("arm_name") != expected_name
        or arm.get("target_granularity") != "component"
    ):
        raise RuntimeComparisonError(
            "Initialized LoG manifest arm order is not canonical."
        )
    config_index = _exact_int(
        arm.get("config_index"),
        field="config_index",
    )
    configs = enumerate_line_graph_log_hpo_configs(expected_name)
    if config_index < 0 or config_index >= len(configs):
        raise RuntimeComparisonError(
            "Initialized LoG arm config index is outside its canonical grid."
        )
    expected_config = _static_runtime_log_config(configs[config_index])
    expected_arm = manifest.arm(expected_name)
    if (
        arm.get("config") != expected_config
        or arm.get("config_sha256") != stable_json_sha256(expected_config)
        or arm.get("backend") != expected_arm.grid
        or expected_config.get("backend") != expected_arm.grid
        or arm.get("modular_selection")
        != expected_arm.modular_selection.to_dict()
    ):
        raise RuntimeComparisonError(
            "Initialized LoG arm does not bind its exact canonical config."
        )
    return (
        arm_index,
        expected_name,
        config_index,
        expected_config,
        expected_arm,
    )


def _load_validated_initialized_checkpoint(
    *,
    checkpoint_path: str | Path,
    checkpoint_arm: Mapping[str, object],
    device: str,
) -> tuple[Path, dict[str, object], Any]:
    """Load one deterministic initialized checkpoint under its canonical arm."""
    manifest = load_log_study_manifest()
    component_names = _component_runtime_arm_names(manifest)
    (
        arm_index,
        arm_name,
        config_index,
        config,
        expected_arm,
    ) = _canonical_component_arm_contract(
        checkpoint_arm,
        manifest=manifest,
        component_names=component_names,
    )
    checkpoint_identity = checkpoint_arm.get("checkpoint")
    if not isinstance(checkpoint_identity, Mapping):
        raise RuntimeComparisonError(
            f"Initialized LoG arm {arm_name!r} lacks checkpoint identity."
        )
    resolved_checkpoint_path = Path(checkpoint_path).expanduser().resolve(
        strict=True
    )
    if (
        not resolved_checkpoint_path.is_file()
        or resolved_checkpoint_path.stat().st_size
        != checkpoint_identity.get("size_bytes")
        or sha256_file(resolved_checkpoint_path)
        != checkpoint_identity.get("sha256")
    ):
        raise RuntimeComparisonError(
            f"Initialized LoG checkpoint bytes changed for {arm_name!r}."
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(INITIALIZATION_SEED)
        expected_setup = _build_initialized_setup(
            arm_name=arm_name,
            config=config,
        )
    checkpoint_payload, setup = load_line_graph_backend_setup_from_checkpoint(
        resolved_checkpoint_path,
        device=device,
    )
    (
        state_dict_inventory,
        state_dict_sha256,
        operator_identity_sha256,
    ) = _validate_initialized_checkpoint_semantics(
        checkpoint_payload=checkpoint_payload,
        loaded_setup=setup,
        expected_setup=expected_setup,
        arm_index=arm_index,
        arm_name=arm_name,
        config_index=config_index,
        config=config,
        modular_selection=expected_arm.modular_selection.to_dict(),
    )
    if (
        checkpoint_arm.get("state_dict_inventory") != state_dict_inventory
        or checkpoint_arm.get("state_dict_sha256") != state_dict_sha256
        or checkpoint_arm.get("operator_identity_sha256")
        != operator_identity_sha256
    ):
        raise RuntimeComparisonError(
            f"Initialized LoG arm state or operator identity changed for "
            f"{arm_name!r}."
        )
    return resolved_checkpoint_path, checkpoint_payload, setup


def _load_validated_trained_checkpoint(
    *,
    checkpoint_arm: Mapping[str, object],
    log_inventory: Mapping[str, object],
    device: str,
) -> tuple[Path, dict[str, object], Any]:
    """Load one promoted seed-zero checkpoint under its post-HPO row."""
    manifest = load_log_study_manifest()
    component_names = _component_runtime_arm_names(manifest)
    (
        arm_index,
        arm_name,
        _,
        _,
        expected_arm,
    ) = _canonical_component_arm_contract(
        checkpoint_arm,
        manifest=manifest,
        component_names=component_names,
    )
    if checkpoint_arm.get("trained") is not True or checkpoint_arm.get("seed") != 0:
        raise RuntimeComparisonError(
            f"Trained runtime arm {arm_name!r} is not the promoted seed-zero model."
        )
    checkpoint_identity = checkpoint_arm.get("checkpoint")
    rows_by_arm_index = log_inventory.get("_post_hpo_rows_by_arm_index")
    if (
        not isinstance(checkpoint_identity, Mapping)
        or not isinstance(rows_by_arm_index, Mapping)
        or arm_index not in rows_by_arm_index
        or not isinstance(rows_by_arm_index[arm_index], Mapping)
    ):
        raise RuntimeComparisonError(
            f"Trained runtime arm {arm_name!r} lacks its validated post-HPO row."
        )
    checkpoint_path = Path(str(checkpoint_identity.get("path"))).resolve(
        strict=True
    )
    if (
        not checkpoint_path.is_file()
        or checkpoint_path.stat().st_size != checkpoint_identity.get("size_bytes")
        or sha256_file(checkpoint_path) != checkpoint_identity.get("sha256")
    ):
        raise RuntimeComparisonError(
            f"Promoted checkpoint bytes changed for {arm_name!r}."
        )
    checkpoint_payload, setup = load_line_graph_backend_setup_from_checkpoint(
        checkpoint_path,
        device=device,
    )
    selection = setup.modular_selection
    row = dict(rows_by_arm_index[arm_index])
    trainer_config = checkpoint_payload.get("trainer_config")
    observed_hpo_selection = (
        trainer_config.get("hpo_selection")
        if isinstance(trainer_config, Mapping)
        else None
    )
    if (
        checkpoint_payload.get("checkpoint_policy") != "best"
        or setup.backend != expected_arm.grid
        or selection is None
        or selection.to_dict() != expected_arm.modular_selection.to_dict()
        or not isinstance(observed_hpo_selection, Mapping)
        or dict(observed_hpo_selection) != dict(row["selected_hpo_row"])
    ):
        raise RuntimeComparisonError(
            f"Promoted checkpoint semantics changed for {arm_name!r}."
        )
    try:
        require_line_graph_setup_launch_ready(setup)
    except (RuntimeError, TypeError, ValueError) as error:
        raise RuntimeComparisonError(
            f"Promoted checkpoint is not launch-ready for {arm_name!r}."
        ) from error
    serialized_state = checkpoint_payload.get("state_dict")
    if (
        not isinstance(serialized_state, Mapping)
        or _state_dict_identity(serialized_state)
        != _state_dict_identity(setup.model.state_dict())
    ):
        raise RuntimeComparisonError(
            f"Promoted checkpoint state does not match the loaded {arm_name!r} model."
        )
    operator_field = (
        DIRGNN_OPERATOR_CONTRACT_FIELD
        if setup.backend == "dirgnn"
        else DAGFORMER_OPERATOR_CONTRACT_FIELD
    )
    serialized_operator = checkpoint_payload.get(operator_field)
    if (
        not isinstance(serialized_operator, Mapping)
        or dict(serialized_operator) != _setup_operator_contract(setup)
    ):
        raise RuntimeComparisonError(
            f"Promoted checkpoint operator does not match loaded arm {arm_name!r}."
        )
    return checkpoint_path, checkpoint_payload, setup


def _resolve_component_config_indices(
    component_config_indices: Mapping[int, int],
    *,
    manifest: Any,
) -> list[dict[str, object]]:
    """Resolve explicit component-arm indices to canonical grid rows."""
    component_names = _component_runtime_arm_names(manifest)
    if (
        not isinstance(component_config_indices, Mapping)
        or not component_config_indices
    ):
        raise RuntimeComparisonError(
            "Initialized LoG runtime requires at least one explicit component "
            "arm-to-config-index selection."
        )
    selections: list[dict[str, object]] = []
    for raw_arm_index, raw_config_index in component_config_indices.items():
        arm_index = _exact_int(raw_arm_index, field="component arm index")
        config_index = _exact_int(raw_config_index, field="canonical config index")
        if arm_index not in component_names:
            raise RuntimeComparisonError(
                "Initialized LoG runtime accepts only promotion-eligible "
                "component arms from the current study catalog."
            )
        arm_name = component_names[arm_index]
        arm = manifest.arm(arm_name)
        configs = enumerate_line_graph_log_hpo_configs(arm_name)
        if config_index < 0 or config_index >= len(configs):
            raise RuntimeComparisonError(
                f"Canonical config index {config_index} is unavailable for "
                f"component arm {arm_index} ({arm_name!r})."
            )
        config = _static_runtime_log_config(configs[config_index])
        if (
            config.get("log_study_arm_name") != arm_name
            or config.get("backend") != arm.grid
        ):
            raise RuntimeComparisonError(
                "Canonical component config and arm backend identity disagree."
            )
        selections.append(
            {
                "arm_index": arm_index,
                "arm_name": arm_name,
                "config_index": config_index,
                "config": config,
            }
        )
    selections.sort(key=lambda selection: int(selection["arm_index"]))
    return selections


def build_initialized_log_checkpoints(
    *,
    output_root: str | Path,
    component_config_indices: Mapping[int, int],
) -> dict[str, object]:
    """Initialize explicit canonical configs for available component arms."""
    root = Path(output_root).expanduser().resolve()
    if root.exists():
        raise FileExistsError(
            f"Initialized LoG runtime output root already exists: {root}."
        )
    manifest = load_log_study_manifest()
    component_names = _component_runtime_arm_names(manifest)
    selections = _resolve_component_config_indices(
        component_config_indices,
        manifest=manifest,
    )
    root.mkdir(parents=True, exist_ok=False)
    arms: list[dict[str, object]] = []
    for selection in selections:
        arm_index = int(selection["arm_index"])
        arm_name = str(selection["arm_name"])
        config_index = int(selection["config_index"])
        config = dict(selection["config"])
        torch.manual_seed(INITIALIZATION_SEED)
        setup = _build_initialized_setup(arm_name=arm_name, config=config)
        require_line_graph_setup_launch_ready(setup)
        expected_arm = manifest.arm(arm_name)
        if (
            setup.backend != expected_arm.grid
            or setup.backend != config["backend"]
            or setup.modular_selection is None
            or setup.modular_selection.to_dict()
            != expected_arm.modular_selection.to_dict()
        ):
            raise RuntimeComparisonError(
                f"Initialized setup is incompatible with component arm {arm_name!r}."
            )
        before_inventory, before_sha256 = _state_dict_identity(
            setup.model.state_dict()
        )
        payload = _initialized_checkpoint_payload(
            arm_index=arm_index,
            arm_name=arm_name,
            config_index=config_index,
            config=config,
            setup=setup,
        )
        checkpoint_path = (
            root / "arms" / f"{arm_index:02d}_{arm_name}" / "checkpoint.pt"
        )
        atomic_torch_save(checkpoint_path, payload)
        loaded_payload, loaded_setup = load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )
        (
            after_inventory,
            after_sha256,
            operator_identity_sha256,
        ) = _validate_initialized_checkpoint_semantics(
            checkpoint_payload=loaded_payload,
            loaded_setup=loaded_setup,
            expected_setup=setup,
            arm_index=arm_index,
            arm_name=arm_name,
            config_index=config_index,
            config=config,
            modular_selection=expected_arm.modular_selection.to_dict(),
        )
        if before_inventory != after_inventory or before_sha256 != after_sha256:
            raise RuntimeComparisonError(
                f"Initialized checkpoint reload changed arm {arm_name!r}."
            )
        checkpoint_relative = checkpoint_path.relative_to(root).as_posix()
        arms.append(
            {
                "arm_index": arm_index,
                "arm_name": arm_name,
                "target_granularity": "component",
                "backend": loaded_setup.backend,
                "config_index": config_index,
                "config": config,
                "config_sha256": stable_json_sha256(config),
                "modular_selection": manifest.arm(
                    arm_name
                ).modular_selection.to_dict(),
                "checkpoint": {
                    "path": checkpoint_relative,
                    "sha256": sha256_file(checkpoint_path),
                    "size_bytes": checkpoint_path.stat().st_size,
                },
                "state_dict_inventory": after_inventory,
                "state_dict_sha256": after_sha256,
                "operator_identity_sha256": operator_identity_sha256,
            }
        )
    unsigned: dict[str, object] = {
        "schema_version": INITIALIZED_LOG_CHECKPOINT_SCHEMA_VERSION,
        "artifact_kind": INITIALIZED_LOG_CHECKPOINT_KIND,
        "runtime_admissible": True,
        "accuracy_admissible": False,
        "trained": False,
        "initialization": {
            "seed": INITIALIZATION_SEED,
            "reset_before_each_arm": True,
            "training_steps": 0,
        },
        "paper_inventory": {
            "id": "paper_16",
            "case_ids": list(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
        },
        "component_arm_inventory": {
            "eligible_arm_count": len(component_names),
            "eligible_arm_names": list(component_names.values()),
            "materialized_arm_indices": [
                int(arm["arm_index"]) for arm in arms
            ],
        },
        "canonical_manifest": manifest.binding(),
        "arms": arms,
    }
    result = {**unsigned, "manifest_sha256": stable_json_sha256(unsigned)}
    atomic_write_json(
        root / "initialized_log_runtime_checkpoints.json",
        result,
        sort_keys=True,
    )
    return result


def load_initialized_log_checkpoints(
    manifest_path: str | Path,
) -> dict[str, object]:
    """Load and revalidate the initialized runtime-only LoG checkpoint set."""
    path = Path(manifest_path).expanduser().resolve(strict=True)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeComparisonError("Initialized LoG manifest must be an object.")
    digest = payload.pop("manifest_sha256", None)
    if digest != stable_json_sha256(payload):
        raise RuntimeComparisonError("Initialized LoG manifest digest is invalid.")
    if (
        payload.get("schema_version") != INITIALIZED_LOG_CHECKPOINT_SCHEMA_VERSION
        or payload.get("artifact_kind") != INITIALIZED_LOG_CHECKPOINT_KIND
        or payload.get("runtime_admissible") is not True
        or payload.get("accuracy_admissible") is not False
        or payload.get("trained") is not False
    ):
        raise RuntimeComparisonError(
            "Initialized LoG manifest does not have the runtime-only contract."
        )
    manifest = load_log_study_manifest()
    component_names = _component_runtime_arm_names(manifest)
    expected_initialization = {
        "seed": INITIALIZATION_SEED,
        "reset_before_each_arm": True,
        "training_steps": 0,
    }
    expected_paper_inventory = {
        "id": "paper_16",
        "case_ids": list(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
    }
    if (
        payload.get("initialization") != expected_initialization
        or payload.get("paper_inventory") != expected_paper_inventory
        or payload.get("canonical_manifest") != manifest.binding()
    ):
        raise RuntimeComparisonError(
            "Initialized LoG manifest does not bind the canonical initialization, "
            "paper inventory, and study manifest."
        )
    raw_arms = payload.get("arms")
    if (
        not isinstance(raw_arms, list)
        or not raw_arms
        or len(raw_arms) > len(component_names)
    ):
        raise RuntimeComparisonError(
            "Initialized LoG manifest does not contain a valid component-arm subset."
        )
    previous_arm_index = -1
    for arm in raw_arms:
        if not isinstance(arm, Mapping):
            raise RuntimeComparisonError(
                "Initialized LoG manifest arm is malformed."
            )
        (
            arm_index,
            expected_name,
            config_index,
            expected_config,
            expected_arm,
        ) = _canonical_component_arm_contract(
            arm,
            manifest=manifest,
            component_names=component_names,
        )
        if arm_index <= previous_arm_index:
            raise RuntimeComparisonError(
                "Initialized component arms are not in canonical order."
            )
        previous_arm_index = arm_index
        checkpoint = arm.get("checkpoint")
        if not isinstance(checkpoint, Mapping):
            raise RuntimeComparisonError(
                f"Initialized LoG arm {expected_name!r} lacks checkpoint identity."
            )
        checkpoint_path = (path.parent / str(checkpoint.get("path"))).resolve(
            strict=True
        )
        try:
            checkpoint_path.relative_to(path.parent)
        except ValueError as error:
            raise RuntimeComparisonError(
                "Initialized LoG checkpoint escapes its manifest root."
            ) from error
        if (
            not checkpoint_path.is_file()
            or checkpoint_path.stat().st_size != checkpoint.get("size_bytes")
            or sha256_file(checkpoint_path) != checkpoint.get("sha256")
        ):
            raise RuntimeComparisonError(
                f"Initialized LoG checkpoint bytes changed for {expected_name!r}."
            )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(INITIALIZATION_SEED)
            expected_setup = _build_initialized_setup(
                arm_name=expected_name,
                config=expected_config,
            )
        checkpoint_payload, loaded_setup = (
            load_line_graph_backend_setup_from_checkpoint(
                checkpoint_path,
                device="cpu",
            )
        )
        (
            state_dict_inventory,
            state_dict_sha256,
            operator_identity_sha256,
        ) = _validate_initialized_checkpoint_semantics(
            checkpoint_payload=checkpoint_payload,
            loaded_setup=loaded_setup,
            expected_setup=expected_setup,
            arm_index=arm_index,
            arm_name=expected_name,
            config_index=config_index,
            config=expected_config,
            modular_selection=expected_arm.modular_selection.to_dict(),
        )
        if (
            arm.get("state_dict_inventory") != state_dict_inventory
            or arm.get("state_dict_sha256") != state_dict_sha256
            or arm.get("operator_identity_sha256")
            != operator_identity_sha256
        ):
            raise RuntimeComparisonError(
                f"Initialized LoG manifest state or operator identity changed "
                f"for {expected_name!r}."
            )
    expected_component_inventory = {
        "eligible_arm_count": len(component_names),
        "eligible_arm_names": list(component_names.values()),
        "materialized_arm_indices": [
            int(arm["arm_index"]) for arm in raw_arms
        ],
    }
    if payload.get("component_arm_inventory") != expected_component_inventory:
        raise RuntimeComparisonError(
            "Initialized LoG manifest component-arm inventory is invalid."
        )
    return {
        **payload,
        "manifest_sha256": digest,
        "_inventory_kind": INITIALIZED_LOG_CHECKPOINT_KIND,
        "_inventory_identity_sha256": digest,
        "_manifest_path": str(path),
    }


def _log_inventory_binding(
    log_inventory: Mapping[str, object] | None,
) -> dict[str, object] | None:
    if log_inventory is None:
        return None
    kind = log_inventory.get("_inventory_kind", INITIALIZED_LOG_CHECKPOINT_KIND)
    identity = log_inventory.get(
        "_inventory_identity_sha256",
        log_inventory.get("manifest_sha256"),
    )
    if (
        kind not in {
            INITIALIZED_LOG_CHECKPOINT_KIND,
            TRAINED_LOG_INVENTORY_KIND,
        }
        or not isinstance(identity, str)
        or len(identity) != 64
    ):
        raise RuntimeComparisonError(
            "Runtime planning requires one validated LoG checkpoint inventory."
        )
    return {"kind": kind, "identity_sha256": identity}


def load_trained_log_inventory(
    plan_path: str | Path,
) -> dict[str, object]:
    """Load authenticated seed-zero promoted checkpoints from a post-HPO plan."""
    from scripts.line_graph.aggregate_log_post_hpo import load_promotion_summary
    from scripts.line_graph.log_post_hpo_contract import load_evaluation_plan

    path = Path(plan_path).expanduser().resolve(strict=True)
    plan = load_evaluation_plan(path)
    raw_rows = plan.get("rows")
    if not isinstance(raw_rows, list):
        raise RuntimeComparisonError("Post-HPO plan rows are malformed.")
    manifest = load_log_study_manifest()
    component_names = _component_runtime_arm_names(manifest)
    seed_zero_rows = [
        dict(row)
        for row in raw_rows
        if isinstance(row, Mapping) and row.get("seed") == 0
    ]
    if not seed_zero_rows:
        raise RuntimeComparisonError(
            "Post-HPO plan has no trained seed-zero component rows."
        )
    arms: list[dict[str, object]] = []
    rows_by_arm_index: dict[int, dict[str, object]] = {}
    for row in seed_zero_rows:
        arm_index = _exact_int(row.get("arm_index"), field="arm_index")
        if arm_index not in component_names or arm_index in rows_by_arm_index:
            raise RuntimeComparisonError(
                "Post-HPO seed-zero rows must identify distinct "
                "promotion-eligible component arms."
            )
        arm_name = component_names[arm_index]
        selected = row.get("selected_hpo_row")
        if not isinstance(selected, Mapping) or not isinstance(
            selected.get("config"),
            Mapping,
        ):
            raise RuntimeComparisonError(
                f"Post-HPO row for {arm_name!r} lacks its selected config."
            )
        config_index = _exact_int(
            row.get("selected_config_idx"),
            field="selected_config_idx",
        )
        config = _static_runtime_log_config(dict(selected["config"]))
        expected_arm = manifest.arm(arm_name)
        arm_contract = {
            "arm_index": arm_index,
            "arm_name": row.get("arm_name"),
            "target_granularity": "component",
            "backend": row.get("backend"),
            "config_index": config_index,
            "config": config,
            "config_sha256": stable_json_sha256(config),
            "modular_selection": row.get("modular_selection"),
        }
        _canonical_component_arm_contract(
            arm_contract,
            manifest=manifest,
            component_names=component_names,
        )
        if (
            row.get("arm_sha256") != expected_arm.row_sha256
            or row.get("operator") != expected_arm.operator
        ):
            raise RuntimeComparisonError(
                f"Post-HPO row identity is not canonical for {arm_name!r}."
            )
        try:
            promotion = load_promotion_summary(row, plan=plan)
        except (OSError, TypeError, ValueError) as error:
            raise RuntimeComparisonError(
                f"Post-HPO promotion is invalid for {arm_name!r}."
            ) from error
        checkpoint_path = Path(str(promotion["checkpoint_path"])).resolve(
            strict=True
        )
        promotion_path = Path(str(row["promotion_summary_path"])).resolve(
            strict=True
        )
        arms.append(
            {
                **arm_contract,
                "trained": True,
                "seed": 0,
                "checkpoint": {
                    "path": str(checkpoint_path),
                    "sha256": str(promotion["checkpoint_sha256"]),
                    "size_bytes": checkpoint_path.stat().st_size,
                },
                "promotion_summary": {
                    "path": str(promotion_path),
                    "sha256": sha256_file(promotion_path),
                },
            }
        )
        rows_by_arm_index[arm_index] = row
    arms.sort(key=lambda arm: int(arm["arm_index"]))
    ordered_indices = [int(arm["arm_index"]) for arm in arms]
    if ordered_indices != sorted(rows_by_arm_index):
        raise RuntimeComparisonError(
            "Post-HPO seed-zero component rows are not uniquely ordered."
        )
    identity_payload = {
        "kind": TRAINED_LOG_INVENTORY_KIND,
        "post_hpo_plan": {
            "path": str(path),
            "sha256": sha256_file(path),
        },
        "arms": arms,
    }
    identity = stable_json_sha256(identity_payload)
    return {
        **identity_payload,
        "_inventory_kind": TRAINED_LOG_INVENTORY_KIND,
        "_inventory_identity_sha256": identity,
        "_inventory_path": str(path),
        "_post_hpo_plan": plan,
        "_post_hpo_rows_by_arm_index": rows_by_arm_index,
    }


def _method_settings(
    method_id: str,
) -> list[dict[str, object]]:
    if method_id in {"eap", "eap_ig"}:
        return [
            {
                "attribution_output": (
                    "complete_raw_edge_scores_before_thresholding"
                )
            }
        ]
    if method_id == "acdc":
        return [{"threshold": OFFICIAL_RELEASE_ACDC_THRESHOLD}]
    if method_id in {
        "subnetwork_probing_nodewise",
        "subnetwork_probing_edgewise",
    }:
        return [{"sp_regularization": OFFICIAL_RELEASE_SP_REGULARIZATION}]
    raise RuntimeComparisonError(f"Unsupported official method {method_id!r}.")


def build_runtime_comparison_plan(
    *,
    log_inventory: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build available component-arm and five-baseline method-by-case cells."""
    component_names = _component_runtime_arm_names(load_log_study_manifest())
    inventory_binding = _log_inventory_binding(log_inventory)
    if log_inventory is None:
        arms: list[object] = []
    else:
        raw_arms = log_inventory.get("arms")
        if (
            not isinstance(raw_arms, list)
            or not raw_arms
            or len(raw_arms) > len(component_names)
        ):
            raise RuntimeComparisonError(
                "Runtime planning requires a valid component-arm checkpoint subset."
            )
        arms = raw_arms
    cells: list[dict[str, object]] = []
    previous_arm_index = -1
    for arm in arms:
        if not isinstance(arm, Mapping):
            raise RuntimeComparisonError("LoG checkpoint inventory arm is malformed.")
        arm_index = _exact_int(arm.get("arm_index"), field="arm_index")
        if arm_index not in component_names:
            raise RuntimeComparisonError(
                "Runtime planning accepts only promotion-eligible component "
                "arms from the current study catalog."
            )
        arm_name = component_names[arm_index]
        if (
            arm_index <= previous_arm_index
            or arm.get("arm_name") != arm_name
            or arm.get("target_granularity") != "component"
        ):
            raise RuntimeComparisonError(
                "Runtime LoG inventory is not in canonical component-arm order."
            )
        previous_arm_index = arm_index
        config_index = _exact_int(
            arm.get("config_index"),
            field="config_index",
        )
        trained = arm.get("trained") is True
        for case_id in OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS:
            cells.append(
                {
                    "cell_id": f"log__{arm_index:02d}__case_{case_id}",
                    "family": "log",
                    "method_id": arm_name,
                    "case_id": case_id,
                    "settings": [
                        {
                            "arm_index": arm_index,
                            "config_index": config_index,
                            "trained": trained,
                        }
                    ],
                }
            )
    for method_id in OFFICIAL_METHOD_IDS:
        method_settings = _method_settings(method_id)
        for case_id in OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS:
            cells.append(
                {
                    "cell_id": f"official__{method_id}__case_{case_id}",
                    "family": "official",
                    "method_id": method_id,
                    "case_id": case_id,
                    "settings": method_settings,
                }
            )
    cell_ids = [str(cell["cell_id"]) for cell in cells]
    expected_cell_count = (
        len(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS)
        * (len(arms) + len(OFFICIAL_METHOD_IDS))
    )
    if (
        len(cells) != expected_cell_count
        or len(cell_ids) != len(set(cell_ids))
    ):
        raise RuntimeError(
            "Runtime comparison did not produce its exact unique cell inventory."
        )
    unsigned: dict[str, object] = {
        "schema_version": RUNTIME_COMPARISON_SCHEMA_VERSION,
        "artifact_kind": RUNTIME_PLAN_KIND,
        "paper_release": {
            "official_repository_commit": INTERPBENCH_PAPER_RELEASE_COMMIT,
            "zenodo_record": INTERPBENCH_PAPER_RELEASE_ZENODO_RECORD,
        },
        "inventory": {
            "id": "paper_16",
            "case_ids": list(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
        },
        "timing": {
            "scope": "prepared_canonical_inputs_to_method_output",
            "cuda_synchronized": True,
            "official_evaluator_outside_timed_interval": True,
            "fresh_process_per_observation": True,
            "warm_prime_repetitions": WARM_PRIME_REPETITIONS,
            "measured_repetitions_per_regime": (
                MEASURED_REPETITIONS_PER_REGIME
            ),
            "cache_regimes": list(CACHE_REGIMES),
        },
        "published_constants": {
            "eap_ig_integrated_grad_steps": PUBLISHED_EAP_IG_STEPS,
            "subnetwork_probing_epochs": PUBLISHED_SP_EPOCHS,
        },
        "official_release_defaults": (
            OFFICIAL_RELEASE_BASELINE_SETTINGS.to_dict()
        ),
        "log_inventory": inventory_binding,
        "cells": cells,
    }
    return {**unsigned, "plan_sha256": stable_json_sha256(unsigned)}


def _plan_cell(
    plan: Mapping[str, object],
    *,
    cell_id: str,
) -> dict[str, object]:
    raw_cells = plan.get("cells")
    if not isinstance(raw_cells, list):
        raise RuntimeComparisonError("Runtime plan cells are malformed.")
    matches = [
        dict(cell)
        for cell in raw_cells
        if isinstance(cell, Mapping) and cell.get("cell_id") == cell_id
    ]
    if len(matches) != 1:
        raise RuntimeComparisonError(
            f"Runtime plan does not contain one cell {cell_id!r}."
        )
    return matches[0]


def _require_finite_tensor_tree(
    value: object,
    *,
    context: str,
    _seen: set[int] | None = None,
) -> int:
    """Require every floating tensor reachable from one loaded input to be finite."""
    if torch.is_tensor(value):
        if (
            (torch.is_floating_point(value) or torch.is_complex(value))
            and not bool(torch.isfinite(value).all().item())
        ):
            raise RuntimeComparisonError(
                f"Runtime input {context} contains non-finite tensor values."
            )
        return 1
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return 0
    seen = set() if _seen is None else _seen
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    if isinstance(value, Mapping):
        return sum(
            _require_finite_tensor_tree(
                item,
                context=f"{context}.{key}",
                _seen=seen,
            )
            for key, item in value.items()
        )
    if is_dataclass(value) and not isinstance(value, type):
        return sum(
            _require_finite_tensor_tree(
                getattr(value, field.name),
                context=f"{context}.{field.name}",
                _seen=seen,
            )
            for field in fields(value)
        )
    if isinstance(value, Sequence):
        return sum(
            _require_finite_tensor_tree(
                item,
                context=f"{context}[{index}]",
                _seen=seen,
            )
            for index, item in enumerate(value)
        )
    if hasattr(value, "__dict__"):
        return _require_finite_tensor_tree(
            vars(value),
            context=context,
            _seen=seen,
        )
    return 0


def validate_log_runtime_inputs(
    *,
    log_inventory: Mapping[str, object],
    feature_bank_root: str | Path,
) -> dict[str, object]:
    """Validate paper_16 bank inputs and every supplied LoG checkpoint."""
    component_names = _component_runtime_arm_names(load_log_study_manifest())
    raw_arms = log_inventory.get("arms")
    if (
        not isinstance(raw_arms, list)
        or not raw_arms
        or len(raw_arms) > len(component_names)
    ):
        raise RuntimeComparisonError(
            "Runtime input validation requires a component-arm checkpoint subset."
        )
    inventory_kind = _log_inventory_binding(log_inventory)["kind"]
    manifest_path = (
        Path(str(log_inventory["_manifest_path"])).resolve(strict=True)
        if inventory_kind == INITIALIZED_LOG_CHECKPOINT_KIND
        else None
    )
    layout = FeatureBankLayout(
        Path(feature_bank_root).expanduser().resolve(strict=True)
    )
    stores = select_case_stores(
        layout,
        benchmark="interpbench",
        case_ids=OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS,
        required_splits=[LineGraphSplit.VAL],
    )
    if (
        len(stores) != len(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS)
        or set(stores) != set(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS)
    ):
        raise RuntimeComparisonError(
            "Runtime feature-bank selection is not the exact paper_16 inventory."
        )
    raw_graphs: dict[str, Any] = {}
    for case_id in OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS:
        store = stores[case_id]
        if (
            store.manifest.benchmark != "interpbench"
            or store.manifest.case_id != case_id
            or store.manifest.feature_version != INTERPBENCH_RAW_FEATURE_VERSION
        ):
            raise RuntimeComparisonError(
                f"Runtime feature-bank identity is invalid for case {case_id}."
            )
        raw_graph = store.load_raw_graph()
        raw_graphs[case_id] = raw_graph
        if _require_finite_tensor_tree(
            raw_graph,
            context=f"interpbench/{case_id}/raw_graph",
        ) == 0:
            raise RuntimeComparisonError(
                f"Runtime raw graph contains no tensors for case {case_id}."
            )
        payload = store.load_pool_payload(
            LineGraphSplit.VAL.support_pool,
            cacheable=False,
        )
        if _require_finite_tensor_tree(
            payload,
            context=f"interpbench/{case_id}/val_support",
        ) == 0:
            raise RuntimeComparisonError(
                f"Runtime validation support contains no tensors for case {case_id}."
            )
    preflight_support_pool_contracts(
        stores,
        splits=[LineGraphSplit.VAL],
        device="cpu",
    )
    validated_arm_indices: list[int] = []
    for raw_arm in raw_arms:
        if not isinstance(raw_arm, Mapping):
            raise RuntimeComparisonError(
                "Runtime input validation encountered a malformed arm."
            )
        arm_index = _exact_int(raw_arm.get("arm_index"), field="arm_index")
        if inventory_kind == INITIALIZED_LOG_CHECKPOINT_KIND:
            checkpoint = raw_arm.get("checkpoint")
            if not isinstance(checkpoint, Mapping) or manifest_path is None:
                raise RuntimeComparisonError(
                    f"Initialized LoG arm {arm_index} lacks checkpoint identity."
                )
            checkpoint_path = (
                manifest_path.parent / str(checkpoint.get("path"))
            ).resolve(strict=True)
            try:
                checkpoint_path.relative_to(manifest_path.parent)
            except ValueError as error:
                raise RuntimeComparisonError(
                    "Initialized LoG checkpoint escapes its manifest root."
                ) from error
            _, _, setup = _load_validated_initialized_checkpoint(
                checkpoint_path=checkpoint_path,
                checkpoint_arm=raw_arm,
                device="cpu",
            )
        else:
            _, _, setup = _load_validated_trained_checkpoint(
                checkpoint_arm=raw_arm,
                log_inventory=log_inventory,
                device="cpu",
            )
        top_k = resolve_support_pool_top_k(
            feature_alignment_spec=setup.feature_alignment_spec,
            top_k=setup.top_k,
        )
        for case_id in OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS:
            episode = stores[case_id].load_support_episode(
                LineGraphSplit.VAL,
                alignment_spec=setup.feature_alignment_spec,
                top_k=top_k,
                device="cpu",
                graph_connectivity=setup.graph_connectivity,
                materialize_complete_dag=setup.materialize_complete_dag,
            )
            raw_graph = episode.support.raw_graph
            if (
                episode.benchmark != "interpbench"
                or episode.case_id != case_id
                or raw_graph is None
                or raw_graph_artifact_hash(raw_graph)
                != raw_graph_artifact_hash(raw_graphs[case_id])
                or len(ordered_raw_edge_identities(raw_graph))
                != int(raw_graph.num_edges)
            ):
                raise RuntimeComparisonError(
                    f"Runtime feature/graph ordering is invalid for arm "
                    f"{arm_index} case {case_id}."
                )
            if _require_finite_tensor_tree(
                episode.support,
                context=f"arm_{arm_index}/case_{case_id}/support",
            ) == 0:
                raise RuntimeComparisonError(
                    f"Runtime support contains no tensors for arm {arm_index} "
                    f"case {case_id}."
                )
        validated_arm_indices.append(arm_index)
    return {
        "validated": True,
        "case_ids": list(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
        "case_count": len(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS),
        "arm_indices": validated_arm_indices,
        "arm_count": len(validated_arm_indices),
        "cell_count": (
            len(validated_arm_indices)
            * len(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS)
        ),
    }


def _require_runtime_cuda_device(device: str) -> None:
    """Fail before loading a runtime checkpoint without one exact CUDA device."""
    if device != "cuda:0":
        raise RuntimeComparisonError("LoG runtime requires device='cuda:0'.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeComparisonError(
            "LoG runtime requires exactly one visible CUDA GPU."
        )


def _time_loaded_log_scores(
    *,
    resolved_checkpoint_path: Path,
    setup: Any,
    store: Any,
    case_id: str,
    eval_example_count: int,
    support_materialize_batch_size: int,
    device: str,
    procedure_id: str,
    accuracy_admissible: bool,
    checkpoint_schema_version: str,
    training_seed: int,
) -> tuple[Any, OfficialInterpBenchScoreVector, float]:
    """Time one loaded LoG predictor on prepared inputs."""
    _require_runtime_cuda_device(device)
    preflight_support_pool_contracts(
        {case_id: store},
        splits=[LineGraphSplit.VAL],
        interpbench_eval_example_count=eval_example_count,
        batch_size=support_materialize_batch_size,
        device=device,
        require_no_edge_topology=setup.graph_connectivity == "no_edges",
    )
    top_k = resolve_support_pool_top_k(
        feature_alignment_spec=setup.feature_alignment_spec,
        top_k=setup.top_k,
    )
    episode = store.load_support_episode(
        LineGraphSplit.VAL,
        alignment_spec=setup.feature_alignment_spec,
        top_k=top_k,
        device=device,
        graph_connectivity=setup.graph_connectivity,
        materialize_complete_dag=setup.materialize_complete_dag,
        interpbench_eval_example_count=eval_example_count,
        support_materialize_batch_size=support_materialize_batch_size,
    )
    if episode.benchmark != "interpbench" or episode.case_id != case_id:
        raise RuntimeComparisonError(
            "Prepared LoG input does not match the requested InterpBench case."
        )
    raw_graph = episode.support.raw_graph
    if raw_graph is None:
        raise RuntimeComparisonError("Prepared LoG input lacks its raw graph.")
    if _require_finite_tensor_tree(
        episode.support,
        context=f"{procedure_id}/{case_id}/support",
    ) == 0:
        raise RuntimeComparisonError(
            "Prepared LoG input does not contain any tensors."
        )
    setup.model.to(device)
    setup.model.eval()
    torch.cuda.synchronize(torch.device(device))
    wall_start = time.perf_counter()
    with torch.inference_mode():
        scores = setup.predict_fn(
            setup.model,
            episode,
            support_reduce=setup.support_reduce,
        )
    torch.cuda.synchronize(torch.device(device))
    runtime_seconds = time.perf_counter() - wall_start
    if (
        not torch.is_tensor(scores)
        or scores.ndim != 1
        or int(scores.numel()) != int(raw_graph.num_edges)
        or not torch.is_floating_point(scores)
        or not bool(torch.isfinite(scores).all().item())
    ):
        raise RuntimeComparisonError(
            "LoG inference did not produce one complete finite raw-edge score vector."
        )
    structure = replace(raw_graph, ground_truth_mask=None)
    score_vector = OfficialInterpBenchScoreVector(
        case_id=case_id,
        scores=scores.detach().cpu(),
        ordered_edge_identities=ordered_raw_edge_identities(raw_graph),
        expected_raw_graph_hash=raw_graph_artifact_hash(raw_graph),
        expected_structure_hash=raw_graph_artifact_hash(structure),
        prediction_provenance={
            "procedure_id": procedure_id,
            "accuracy_admissible": accuracy_admissible,
            "checkpoint_sha256": sha256_file(resolved_checkpoint_path),
            "checkpoint_schema_version": checkpoint_schema_version,
            "training_seed": training_seed,
        },
    )
    return raw_graph, score_vector, float(runtime_seconds)


def time_initialized_log_scores(
    *,
    checkpoint_path: str | Path,
    checkpoint_arm: Mapping[str, object],
    store: Any,
    case_id: str,
    eval_example_count: int,
    support_materialize_batch_size: int,
    device: str = "cuda:0",
) -> tuple[Any, OfficialInterpBenchScoreVector, float]:
    """Time only initialized LoG inference and return its complete score vector."""
    _require_runtime_cuda_device(device)
    resolved_checkpoint_path, _, setup = _load_validated_initialized_checkpoint(
        checkpoint_path=checkpoint_path,
        checkpoint_arm=checkpoint_arm,
        device=device,
    )
    return _time_loaded_log_scores(
        resolved_checkpoint_path=resolved_checkpoint_path,
        setup=setup,
        store=store,
        case_id=case_id,
        eval_example_count=eval_example_count,
        support_materialize_batch_size=support_materialize_batch_size,
        device=device,
        procedure_id="initialized_log_runtime",
        accuracy_admissible=False,
        checkpoint_schema_version=str(
            INITIALIZED_LOG_CHECKPOINT_SCHEMA_VERSION
        ),
        training_seed=INITIALIZATION_SEED,
    )


def time_trained_log_scores(
    *,
    checkpoint_arm: Mapping[str, object],
    log_inventory: Mapping[str, object],
    store: Any,
    case_id: str,
    eval_example_count: int,
    support_materialize_batch_size: int,
    device: str = "cuda:0",
) -> tuple[Any, OfficialInterpBenchScoreVector, float]:
    """Time one authenticated promoted seed-zero LoG checkpoint."""
    _require_runtime_cuda_device(device)
    checkpoint_path, checkpoint_payload, setup = (
        _load_validated_trained_checkpoint(
            checkpoint_arm=checkpoint_arm,
            log_inventory=log_inventory,
            device=device,
        )
    )
    schema_version = checkpoint_payload.get("schema_version")
    return _time_loaded_log_scores(
        resolved_checkpoint_path=checkpoint_path,
        setup=setup,
        store=store,
        case_id=case_id,
        eval_example_count=eval_example_count,
        support_materialize_batch_size=support_materialize_batch_size,
        device=device,
        procedure_id="trained_log_runtime",
        accuracy_admissible=True,
        checkpoint_schema_version=(
            str(schema_version)
            if isinstance(schema_version, (int, str))
            and not isinstance(schema_version, bool)
            else "line_graph_training_checkpoint"
        ),
        training_seed=0,
    )


def _runtime_raw_graph_payload(raw_graph: Any) -> dict[str, object]:
    """Serialize an official adapter graph without requiring a LoG feature bank."""
    return {
        "edge_index": raw_graph.edge_index.detach().to(device="cpu"),
        "ground_truth_mask": (
            None
            if raw_graph.ground_truth_mask is None
            else raw_graph.ground_truth_mask.detach().to(device="cpu")
        ),
        "node_names": list(raw_graph.node_names),
        "edge_records": [
            {
                "edge_idx": int(record.edge_idx),
                "src_idx": int(record.src_idx),
                "dst_idx": int(record.dst_idx),
                "src_name": str(record.src_name),
                "dst_name": str(record.dst_name),
                "src_module_name": str(record.src_module_name),
                "dst_module_name": str(record.dst_module_name),
                "src_head_idx": record.src_head_idx,
                "dst_head_idx": record.dst_head_idx,
                "write_matrix": record.write_matrix.detach().to(device="cpu"),
                "read_matrix": record.read_matrix.detach().to(device="cpu"),
                "src_state_kind": str(record.src_state_kind),
                "src_vocab_size": int(record.src_vocab_size),
                "src_pos_size": int(record.src_pos_size),
                "seq_idx": record.seq_idx,
            }
            for record in raw_graph.edge_records
        ],
        "num_nodes": int(raw_graph.num_nodes),
        "num_edges": int(raw_graph.num_edges),
    }


def execute_runtime_observation(
    *,
    plan: Mapping[str, object],
    log_inventory: Mapping[str, object] | None,
    cell_id: str,
    role: ObservationRole,
    cache_regime: str,
    repetition_index: int,
    feature_bank_root: str | Path | None,
    model_cache_dir: str | Path,
    output_root: str | Path,
    eval_example_count: int,
    support_materialize_batch_size: int,
    source_checkout: Mapping[str, object],
    expected_repository_sha: str,
) -> dict[str, object]:
    """Execute one fresh-process observation and keep evaluation outside timing."""
    if cache_regime not in CACHE_REGIMES:
        raise RuntimeComparisonError(f"Unknown cache regime {cache_regime!r}.")
    if role == "warm_prime":
        if cache_regime != WARM_CACHE_REGIME or repetition_index != 0:
            raise RuntimeComparisonError(
                "The unmeasured prime must be warm repetition zero."
            )
    elif role == "measured":
        if not 1 <= repetition_index <= MEASURED_REPETITIONS_PER_REGIME:
            raise RuntimeComparisonError(
                "Measured repetition index must be between one and five."
            )
    else:
        raise RuntimeComparisonError(f"Unknown observation role {role!r}.")
    cell = _plan_cell(plan, cell_id=cell_id)
    if cell["family"] == "log" and (
        log_inventory is None
        or plan.get("log_inventory")
        != _log_inventory_binding(log_inventory)
    ):
        raise RuntimeComparisonError(
            "Runtime plan and LoG checkpoint inventory do not match."
        )
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    setting_results: list[dict[str, object]] = []
    if cell["family"] == "official":
        from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case

        case = load_interpbench_benchmark_case(str(cell["case_id"]))
        settings = OfficialReleaseBaselineSettings.from_mapping(
            dict(plan["official_release_defaults"])
        )
        for setting_index, raw_setting in enumerate(cell["settings"]):
            setting = dict(raw_setting)
            method_id = str(cell["method_id"])
            threshold = (
                float(setting["threshold"])
                if method_id == "acdc"
                else None
            )
            regularization = (
                float(setting["sp_regularization"])
                if method_id.startswith("subnetwork_probing_")
                else settings.sp_regularization
            )
            result = run_official_interpbench_baseline(
                case=case,
                config=OfficialInterpBenchBaselineConfig(
                    method_id=method_id,
                    output_root=output / f"setting-{setting_index:02d}",
                    model_cache_dir=model_cache_dir,
                    device="cuda:0",
                    data_size=settings.data_size,
                    seed=settings.seed,
                    threshold=threshold,
                    integrated_grad_steps=PUBLISHED_EAP_IG_STEPS,
                    sp_epochs=PUBLISHED_SP_EPOCHS,
                    sp_learning_rate=settings.sp_learning_rate,
                    sp_regularization=regularization,
                ),
            )
            if method_id in {"eap", "eap_ig"}:
                if not isinstance(result, OfficialInterpBenchAttributionResult):
                    raise RuntimeComparisonError(
                        "Official EAP runtime did not return complete raw scores."
                    )
                raw_graph_path = (
                    output
                    / f"setting-{setting_index:02d}"
                    / "official-raw-graph.pt"
                )
                if raw_graph_path.exists() or raw_graph_path.is_symlink():
                    raise RuntimeComparisonError(
                        "Official runtime raw-graph output already exists."
                    )
                atomic_torch_save(
                    raw_graph_path,
                    _runtime_raw_graph_payload(result.raw_graph),
                )
                raw_structure = replace(
                    result.raw_graph,
                    ground_truth_mask=None,
                )
                score_vector = OfficialInterpBenchScoreVector(
                    case_id=str(cell["case_id"]),
                    scores=result.scores,
                    ordered_edge_identities=ordered_raw_edge_identities(
                        result.raw_graph
                    ),
                    expected_raw_graph_hash=raw_graph_artifact_hash(
                        result.raw_graph
                    ),
                    expected_structure_hash=raw_graph_artifact_hash(
                        raw_structure
                    ),
                    prediction_provenance={
                        "procedure_id": (
                            f"official_interpbench_{method_id}_attribution"
                        ),
                        "checkpoint_sha256": stable_json_sha256(
                            result.model_artifacts["files"]
                        ),
                        "checkpoint_schema_version": (
                            "official_interpbench_model_pair_v1"
                        ),
                        "training_seed": settings.seed,
                    },
                )
                evaluation = evaluate_official_interpbench_scores(
                    raw_graph=result.raw_graph,
                    score_vector=score_vector,
                    config=OfficialInterpBenchEvaluationConfig(
                        output_path=(
                            output
                            / f"setting-{setting_index:02d}"
                            / "official-evaluation.json"
                        ),
                        raw_graph_path=raw_graph_path,
                        model_cache_dir=Path(model_cache_dir),
                        source_checkout=source_checkout,
                        expected_repository_sha=expected_repository_sha,
                    ),
                )
                setting_results.append(
                    {
                        "setting_index": setting_index,
                        "setting": setting,
                        "runtime_seconds": result.method_runtime_seconds,
                        "method_output_kind": (
                            "complete_raw_edge_score_vector"
                        ),
                        "official_evaluation": evaluation,
                    }
                )
            else:
                if (
                    not isinstance(result, OfficialInterpBenchBaselineResult)
                    or result.method_runtime_seconds is None
                ):
                    raise RuntimeComparisonError(
                        "Official baseline result lacks its natural-output runtime."
                    )
                setting_results.append(
                    {
                        "setting_index": setting_index,
                        "setting": setting,
                        "runtime_seconds": result.method_runtime_seconds,
                        "method_output_kind": "official_thresholded_circuit",
                        "official_evaluation": result.official_evaluation,
                    }
                )
    elif cell["family"] == "log":
        assert log_inventory is not None
        if feature_bank_root is None:
            raise RuntimeComparisonError(
                "LoG runtime requires a feature-bank root."
            )
        raw_arms = log_inventory.get("arms")
        if not isinstance(raw_arms, list):
            raise RuntimeComparisonError("LoG checkpoint arms are malformed.")
        setting = dict(cell["settings"][0])
        arm_index = _exact_int(setting["arm_index"], field="arm_index")
        matches = [
            dict(arm)
            for arm in raw_arms
            if isinstance(arm, Mapping)
            and arm.get("arm_index") == arm_index
        ]
        if len(matches) != 1:
            raise RuntimeComparisonError(
                "LoG checkpoint inventory does not contain the planned arm."
            )
        arm = matches[0]
        if setting.get("trained") is not (arm.get("trained") is True):
            raise RuntimeComparisonError(
                "Planned LoG model state differs from its checkpoint inventory."
            )
        stores = select_case_stores(
            FeatureBankLayout(Path(feature_bank_root)),
            benchmark="interpbench",
            case_ids=[str(cell["case_id"])],
            required_splits=[LineGraphSplit.VAL],
        )
        if (
            _log_inventory_binding(log_inventory)["kind"]
            == TRAINED_LOG_INVENTORY_KIND
        ):
            raw_graph, scores, runtime_seconds = time_trained_log_scores(
                checkpoint_arm=arm,
                log_inventory=log_inventory,
                store=stores[str(cell["case_id"])],
                case_id=str(cell["case_id"]),
                eval_example_count=eval_example_count,
                support_materialize_batch_size=support_materialize_batch_size,
            )
        else:
            checkpoint = dict(arm["checkpoint"])
            manifest_path = Path(str(log_inventory["_manifest_path"]))
            checkpoint_path = manifest_path.parent / str(checkpoint["path"])
            raw_graph, scores, runtime_seconds = time_initialized_log_scores(
                checkpoint_path=checkpoint_path,
                checkpoint_arm=arm,
                store=stores[str(cell["case_id"])],
                case_id=str(cell["case_id"]),
                eval_example_count=eval_example_count,
                support_materialize_batch_size=support_materialize_batch_size,
            )
        evaluation = evaluate_official_interpbench_scores(
            raw_graph=raw_graph,
            score_vector=scores,
            config=OfficialInterpBenchEvaluationConfig(
                output_path=output / "official-evaluation.json",
                raw_graph_path=FeatureBankLayout(
                    Path(feature_bank_root)
                ).graph_path("interpbench", str(cell["case_id"])),
                model_cache_dir=Path(model_cache_dir),
                source_checkout=source_checkout,
                expected_repository_sha=expected_repository_sha,
            ),
        )
        setting_results.append(
            {
                "setting_index": 0,
                "setting": setting,
                "runtime_seconds": runtime_seconds,
                "method_output_kind": "complete_raw_edge_score_vector",
                "official_evaluation": evaluation,
            }
        )
    else:
        raise RuntimeComparisonError(
            f"Runtime cell has unknown family {cell['family']!r}."
        )
    total_seconds = sum(float(item["runtime_seconds"]) for item in setting_results)
    return {
        "schema_version": RUNTIME_COMPARISON_SCHEMA_VERSION,
        "artifact_kind": RUNTIME_OBSERVATION_KIND,
        "plan_sha256": plan["plan_sha256"],
        "cell_id": cell_id,
        "family": cell["family"],
        "method_id": cell["method_id"],
        "case_id": cell["case_id"],
        "role": role,
        "cache_regime": cache_regime,
        "repetition_index": repetition_index,
        "status": "success",
        "measured": role == "measured",
        "setting_results": setting_results,
        "runtime_seconds": total_seconds,
    }


def expected_observation_keys(
    plan: Mapping[str, object],
) -> tuple[tuple[str, str, str, int], ...]:
    """Return the exact prime and measured observation inventory."""
    raw_cells = plan.get("cells")
    if not isinstance(raw_cells, list):
        raise RuntimeComparisonError("Runtime plan cells are malformed.")
    keys: list[tuple[str, str, str, int]] = []
    for cell in raw_cells:
        if not isinstance(cell, Mapping):
            raise RuntimeComparisonError("Runtime plan cell is malformed.")
        cell_id = str(cell["cell_id"])
        keys.append((cell_id, "warm_prime", WARM_CACHE_REGIME, 0))
        for cache_regime in CACHE_REGIMES:
            for repetition_index in range(
                1,
                MEASURED_REPETITIONS_PER_REGIME + 1,
            ):
                keys.append(
                    (
                        cell_id,
                        "measured",
                        cache_regime,
                        repetition_index,
                    )
                )
    return tuple(keys)


def _runtime_cell_identity(
    cell: Mapping[str, object],
) -> tuple[str, str, str]:
    family = cell.get("family")
    method_id = cell.get("method_id")
    case_id = cell.get("case_id")
    if (
        family not in {"official", "log"}
        or not isinstance(method_id, str)
        or not isinstance(case_id, str)
    ):
        raise RuntimeComparisonError(
            "Runtime scientific cell identity is malformed."
        )
    return family, method_id, case_id


def _runtime_plan_cell_maps(
    plan: Mapping[str, object],
) -> tuple[
    dict[str, dict[str, object]],
    dict[tuple[str, str, str], dict[str, object]],
]:
    raw_cells = plan.get("cells")
    if not isinstance(raw_cells, list):
        raise RuntimeComparisonError("Runtime plan cells are malformed.")
    by_id: dict[str, dict[str, object]] = {}
    by_identity: dict[tuple[str, str, str], dict[str, object]] = {}
    for raw_cell in raw_cells:
        if not isinstance(raw_cell, Mapping):
            raise RuntimeComparisonError("Runtime plan cell is malformed.")
        cell = dict(raw_cell)
        cell_id = cell.get("cell_id")
        if not isinstance(cell_id, str):
            raise RuntimeComparisonError(
                "Runtime plan cell identity is malformed."
            )
        identity = _runtime_cell_identity(cell)
        if cell_id in by_id or identity in by_identity:
            raise RuntimeComparisonError(
                "Runtime plan contains duplicate cell identities."
            )
        by_id[cell_id] = cell
        by_identity[identity] = cell
    return by_id, by_identity


def _require_combined_collection_inventory(
    plan: Mapping[str, object],
) -> dict[tuple[str, str, str], dict[str, object]]:
    component_names = _component_runtime_arm_names(load_log_study_manifest())
    _, by_identity = _runtime_plan_cell_maps(plan)
    official = [
        cell
        for identity, cell in by_identity.items()
        if identity[0] == "official"
    ]
    log = [
        cell
        for identity, cell in by_identity.items()
        if identity[0] == "log"
    ]
    paper_cases = set(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS)
    official_inventory = {
        (
            str(cell["method_id"]),
            str(cell["case_id"]),
        )
        for cell in official
    }
    expected_official_inventory = {
        (method_id, case_id)
        for method_id in OFFICIAL_METHOD_IDS
        for case_id in OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS
    }
    log_methods = {str(cell["method_id"]) for cell in log}
    if (
        len(official) != len(expected_official_inventory)
        or official_inventory != expected_official_inventory
        or len(log)
        != len(log_methods) * len(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS)
        or bool(log) is not (plan.get("log_inventory") is not None)
        or any(
            {
                str(cell["case_id"])
                for cell in log
                if cell["method_id"] == method_id
            }
            != paper_cases
            for method_id in log_methods
        )
    ):
        raise RuntimeComparisonError(
            "Runtime collection requires exact paper_16 coverage for all "
            "official methods and every supplied LoG arm."
        )
    for cell in official:
        if stable_json_sha256(cell.get("settings")) != stable_json_sha256(
            _method_settings(str(cell["method_id"]))
        ):
            raise RuntimeComparisonError(
                "Combined runtime collection official settings are inconsistent."
            )
    log_settings: dict[str, dict[str, object]] = {}
    log_arm_indices: set[int] = set()
    for cell in log:
        settings = cell.get("settings")
        if (
            not isinstance(settings, list)
            or len(settings) != 1
            or not isinstance(settings[0], Mapping)
        ):
            raise RuntimeComparisonError(
                "Combined runtime collection LoG settings are malformed."
            )
        setting = dict(settings[0])
        if set(setting) != {"arm_index", "config_index", "trained"} or type(
            setting.get("trained")
        ) is not bool:
            raise RuntimeComparisonError(
                "Combined runtime collection LoG settings are malformed."
            )
        arm_index = _exact_int(setting.get("arm_index"), field="arm_index")
        if (
            arm_index not in component_names
            or str(cell["method_id"]) != component_names[arm_index]
        ):
            raise RuntimeComparisonError(
                "Combined runtime collection LoG arm index is invalid."
            )
        config_index = _exact_int(
            setting.get("config_index"),
            field="config_index",
        )
        if config_index < 0:
            raise RuntimeComparisonError(
                "Combined runtime collection LoG config index is invalid."
            )
        method_id = str(cell["method_id"])
        previous = log_settings.setdefault(method_id, setting)
        if previous != setting:
            raise RuntimeComparisonError(
                "Combined runtime collection LoG settings are inconsistent."
            )
        log_arm_indices.add(arm_index)
    if len(log_arm_indices) != len(log_methods):
        raise RuntimeComparisonError(
            "Combined runtime collection LoG arm identities are duplicated."
        )
    return by_identity


def collect_runtime_observations(
    *,
    plan: Mapping[str, object],
    observations: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Combine compatible observations into one exact final runtime collection."""
    expected = set(expected_observation_keys(plan))
    target_cells = _require_combined_collection_inventory(plan)
    by_key: dict[tuple[str, str, str, int], dict[str, object]] = {}
    for raw in observations:
        observation = dict(raw)
        if (
            _exact_int(
                observation.get("schema_version"),
                field="schema_version",
            )
            != RUNTIME_COMPARISON_SCHEMA_VERSION
            or observation.get("artifact_kind") != RUNTIME_OBSERVATION_KIND
        ):
            raise RuntimeComparisonError(
                "Runtime observation schema is invalid."
            )
        identity = _runtime_cell_identity(observation)
        cell = target_cells.get(identity)
        if cell is None:
            raise RuntimeComparisonError(
                "Runtime observation scientific cell is unplanned."
            )
        target_cell_id = str(cell["cell_id"])
        if observation.get("cell_id") != target_cell_id:
            raise RuntimeComparisonError(
                "Runtime observation cell identity is inconsistent."
            )
        role = observation.get("role")
        cache_regime = observation.get("cache_regime")
        if not isinstance(role, str) or not isinstance(cache_regime, str):
            raise RuntimeComparisonError(
                "Runtime observation role or cache regime is malformed."
            )
        key = (
            target_cell_id,
            role,
            cache_regime,
            _exact_int(
                observation.get("repetition_index"),
                field="repetition_index",
            ),
        )
        if key not in expected:
            raise RuntimeComparisonError(
                f"Runtime observation is unplanned: {key!r}."
            )
        if key in by_key:
            raise RuntimeComparisonError(
                f"Runtime observation is duplicated: {key!r}."
            )
        if observation.get("status") != "success":
            raise RuntimeComparisonError(
                f"Runtime observation did not succeed: {key!r}."
            )
        if (
            observation.get("measured") is not (key[1] == "measured")
        ):
            raise RuntimeComparisonError(
                f"Runtime observation identity is inconsistent: {key!r}."
            )
        raw_setting_results = observation.get("setting_results")
        planned_settings = cell.get("settings")
        if (
            not isinstance(raw_setting_results, list)
            or not isinstance(planned_settings, list)
            or len(raw_setting_results) != len(planned_settings)
        ):
            raise RuntimeComparisonError(
                f"Runtime observation setting coverage is incomplete: {key!r}."
            )
        setting_seconds: list[float] = []
        expected_output_kind = (
            "complete_raw_edge_score_vector"
            if (
                cell.get("family") == "log"
                or cell.get("method_id") in {"eap", "eap_ig"}
            )
            else "official_thresholded_circuit"
        )
        for setting_index, (result, setting) in enumerate(
            zip(raw_setting_results, planned_settings, strict=True)
        ):
            if not isinstance(result, Mapping):
                raise RuntimeComparisonError(
                    f"Runtime observation setting result is malformed: {key!r}."
                )
            seconds = _finite_float(
                result.get("runtime_seconds"),
                field="setting_results.runtime_seconds",
            )
            result_setting_index = _exact_int(
                result.get("setting_index"),
                field="setting_results.setting_index",
            )
            if (
                seconds < 0
                or result_setting_index != setting_index
                or stable_json_sha256(result.get("setting"))
                != stable_json_sha256(setting)
                or result.get("method_output_kind") != expected_output_kind
                or not isinstance(result.get("official_evaluation"), Mapping)
            ):
                raise RuntimeComparisonError(
                    f"Runtime observation setting result is inconsistent: {key!r}."
                )
            setting_seconds.append(seconds)
        total_seconds = _finite_float(
            observation.get("runtime_seconds"),
            field="runtime_seconds",
        )
        if total_seconds < 0 or total_seconds != sum(setting_seconds):
            raise RuntimeComparisonError(
                f"Runtime observation total is inconsistent: {key!r}."
            )
        by_key[key] = observation
    missing = sorted(expected - set(by_key))
    if missing:
        raise RuntimeComparisonError(
            f"Runtime comparison is incomplete; missing {len(missing)} observations."
        )
    cell_summaries: list[dict[str, object]] = []
    for cell in plan["cells"]:
        cell_id = str(cell["cell_id"])
        regimes: dict[str, object] = {}
        for regime in CACHE_REGIMES:
            values = [
                float(
                    by_key[(cell_id, "measured", regime, repetition)][
                        "runtime_seconds"
                    ]
                )
                for repetition in range(
                    1,
                    MEASURED_REPETITIONS_PER_REGIME + 1,
                )
            ]
            regimes[regime] = {
                "repetitions": values,
                "mean_seconds": sum(values) / len(values),
                "median_seconds": sorted(values)[len(values) // 2],
            }
        cell_summaries.append(
            {
                "cell_id": cell_id,
                "family": cell["family"],
                "method_id": cell["method_id"],
                "case_id": cell["case_id"],
                "regimes": regimes,
            }
        )
    unsigned: dict[str, object] = {
        "schema_version": RUNTIME_COMPARISON_SCHEMA_VERSION,
        "artifact_kind": RUNTIME_COLLECTION_KIND,
        "plan_sha256": plan["plan_sha256"],
        "complete": True,
        "cell_count": len(cell_summaries),
        "observation_count": len(by_key),
        "cell_summaries": cell_summaries,
    }
    return {**unsigned, "collection_sha256": stable_json_sha256(unsigned)}


__all__ = [
    "CACHE_REGIMES",
    "COLD_CACHE_REGIME",
    "INITIALIZED_LOG_CHECKPOINT_KIND",
    "TRAINED_LOG_INVENTORY_KIND",
    "INTERPBENCH_PAPER_RELEASE_COMMIT",
    "MEASURED_REPETITIONS_PER_REGIME",
    "OFFICIAL_RELEASE_BASELINE_SETTINGS",
    "OFFICIAL_METHOD_IDS",
    "PUBLISHED_EAP_IG_STEPS",
    "PUBLISHED_SP_EPOCHS",
    "OfficialReleaseBaselineSettings",
    "RuntimeComparisonError",
    "WARM_CACHE_REGIME",
    "build_initialized_log_checkpoints",
    "build_runtime_comparison_plan",
    "collect_runtime_observations",
    "execute_runtime_observation",
    "expected_observation_keys",
    "load_initialized_log_checkpoints",
    "load_trained_log_inventory",
    "stable_json_sha256",
    "time_initialized_log_scores",
    "time_trained_log_scores",
    "validate_log_runtime_inputs",
]
