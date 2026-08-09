"""Official InterpBench circuit evaluation for complete raw score vectors.

Project code validates identities, delegates every threshold to the pinned
InterpBench implementation, and derives curve summaries only from the official
confusion partitions returned by that implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import inspect
import json
import math
from pathlib import Path
import pickle
import re
from typing import Any, Callable, Mapping, Sequence

import torch

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
    OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY,
    OFFICIAL_INTERPBENCH_MODEL_REVISION,
    OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE,
    require_clean_official_source_checkout,
)
from mi.evaluation.official_interpbench_api import (
    OfficialInterpBenchStructuralApi,
    _STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS,
    load_official_interpbench_structural_api,
    official_api_origin_manifest,
)
from mi.evaluation.official_interpbench_baselines import (
    _build_data_root_model_loader,
    _pinned_timed_hub_access,
    _prematerialize_official_model_artifacts,
    _verify_materialized_model_artifacts_unchanged,
    serialize_official_circuit_eval_result,
)
from mi.evaluation.official_source_checkout import (
    build_official_source_checkout_provenance,
)
from mi.file_io import atomic_write_json, sha256_file
from mi.graphs.raw_graph_payload import build_autocircuit_raw_graph_payload
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
    validate_raw_graph_artifact,
)
from mi.utils.paths import get_repo_root


OFFICIAL_INTERPBENCH_EVALUATION_SCHEMA_VERSION = 1
OFFICIAL_INTERPBENCH_SCORE_SIDECAR_SCHEMA_VERSION = 1
OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS = tuple(
    OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE
)
OFFICIAL_INTERPBENCH_CURVE_LABEL = (
    "project-derived curve over official InterpBench threshold evaluations"
)
_INTERPBENCH_GITLINK_PATH = "submodules/interpbench"


def _evaluation_spec_payload() -> dict[str, object]:
    return {
        "schema_version": OFFICIAL_INTERPBENCH_EVALUATION_SCHEMA_VERSION,
        "candidate_universe": "model_derived_use_pos_embed_true",
        "ground_truth": "official_get_gt_circuit",
        "hypothesis_builder": "official_build_circuit_strict_greater_than_threshold",
        "circuit_preparation": "official_prepare_circuit_for_evaluation",
        "qkv_promotion": "official_qkv_input_to_attention_head",
        "confusion_scoring": "official_calculate_fpr_and_tpr",
        "equivalence_oracle": "official_evaluate_hypothesis_circuit_use_embeddings_true",
        "threshold_order": (
            "positive_infinity_then_descending_unique_scores_then_negative_infinity"
        ),
        "ties_grouped": True,
        "curve_label": OFFICIAL_INTERPBENCH_CURVE_LABEL,
        "average_precision": (
            "stepwise_recall_increment_times_precision_from_official_edge_partitions"
        ),
    }


OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256 = hashlib.sha256(
    json.dumps(
        _evaluation_spec_payload(),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()


@dataclass(frozen=True)
class OfficialInterpBenchScoreVector:
    """One complete finite score vector tied to exact ordered raw edges."""

    case_id: str
    scores: torch.Tensor
    ordered_edge_identities: tuple[Mapping[str, object], ...]
    expected_raw_graph_hash: str
    expected_structure_hash: str
    prediction_provenance: Mapping[str, object]


@dataclass(frozen=True)
class OfficialInterpBenchEvaluationConfig:
    """Reporting configuration for one official InterpBench case evaluation."""

    output_path: Path
    raw_graph_path: Path
    model_cache_dir: Path
    source_checkout: Mapping[str, object]
    expected_repository_sha: str
    expected_interpbench_gitlink: str = OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[
        _INTERPBENCH_GITLINK_PATH
    ]
    device: str = "cuda:0"


@dataclass(frozen=True)
class _OfficialEvaluationContext:
    case: Any
    ll_model: Any
    hl_ll_corr: Any
    model_artifacts: Mapping[str, object]


def discover_official_interpbench_cases(
    api: OfficialInterpBenchStructuralApi,
) -> tuple[Any, ...]:
    """Discover the reporting inventory exclusively through official code."""
    discovered = list(
        api.get_cases(indices=list(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS))
    )
    by_id: dict[str, Any] = {}
    official_root = (get_repo_root() / _INTERPBENCH_GITLINK_PATH).resolve()
    for case in discovered:
        get_name = getattr(case, "get_name", None)
        if not callable(get_name):
            raise RuntimeError(
                "Official InterpBench case discovery returned an invalid case."
            )
        case_id = str(get_name())
        if case_id in by_id:
            raise RuntimeError(
                f"Official InterpBench case discovery returned duplicate case {case_id!r}."
            )
        raw_origin = inspect.getsourcefile(type(case))
        if not isinstance(raw_origin, str) or not raw_origin:
            raise RuntimeError(
                f"Official InterpBench case {case_id!r} has no source origin."
            )
        try:
            Path(raw_origin).resolve().relative_to(official_root)
        except ValueError as error:
            raise RuntimeError(
                f"Official InterpBench case {case_id!r} was not discovered from the "
                "pinned InterpBench worktree."
            ) from error
        by_id[case_id] = case
    expected = set(OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS)
    if set(by_id) != expected:
        missing = sorted(expected - set(by_id))
        extra = sorted(set(by_id) - expected)
        raise RuntimeError(
            "Official InterpBench paper_16 discovery did not return the exact "
            f"reporting inventory; missing={missing}, extra={extra}."
        )
    return tuple(by_id[case_id] for case_id in OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS)


def evaluate_official_interpbench_scores(
    *,
    raw_graph: RawGraphArtifact,
    score_vector: OfficialInterpBenchScoreVector,
    config: OfficialInterpBenchEvaluationConfig,
) -> dict[str, object]:
    """Evaluate one score vector through only pinned official InterpBench code."""
    preflight_source_checkout = _capture_current_source_checkout()
    _validate_source_provenance(
        config,
        observed_source_checkout=preflight_source_checkout,
    )
    _require_workload_paths_outside_superproject(config)
    api = load_official_interpbench_structural_api()
    cases = discover_official_interpbench_cases(api)
    matching = [case for case in cases if str(case.get_name()) == score_vector.case_id]
    if len(matching) != 1:
        raise ValueError(
            f"Case {score_vector.case_id!r} is not one exact official paper_16 case."
        )
    context = _load_official_evaluation_context(
        case=matching[0],
        api=api,
        model_cache_dir=Path(config.model_cache_dir),
        device=config.device,
    )
    return _evaluate_with_official_api(
        raw_graph=raw_graph,
        score_vector=score_vector,
        config=config,
        context=context,
        api=api,
        preflight_source_checkout=preflight_source_checkout,
        postflight_source_capture=_capture_current_source_checkout,
    )


def _load_official_evaluation_context(
    *,
    case: Any,
    api: OfficialInterpBenchStructuralApi,
    model_cache_dir: Path,
    device: str,
) -> _OfficialEvaluationContext:
    case_id = str(case.get_name())
    model_cache_dir = model_cache_dir.expanduser().resolve()
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    materialized = _prematerialize_official_model_artifacts(
        case_id=case_id,
        cache_dir=model_cache_dir,
    )
    loader = _build_data_root_model_loader(
        api=api,
        case=case,
        cache_dir=model_cache_dir,
    )
    with _pinned_timed_hub_access(materialized):
        hl_ll_corr, ll_model = loader.load_ll_model_and_correspondence(
            device=device,
            same_size=False,
            use_pos_embed=True,
        )
    _verify_materialized_model_artifacts_unchanged(materialized)
    return _OfficialEvaluationContext(
        case=case,
        ll_model=ll_model,
        hl_ll_corr=hl_ll_corr,
        model_artifacts=materialized.provenance(),
    )


def _evaluate_with_official_api(
    *,
    raw_graph: RawGraphArtifact,
    score_vector: OfficialInterpBenchScoreVector,
    config: OfficialInterpBenchEvaluationConfig,
    context: _OfficialEvaluationContext,
    api: OfficialInterpBenchStructuralApi,
    preflight_source_checkout: Mapping[str, object],
    postflight_source_capture: Callable[[], Mapping[str, object]],
) -> dict[str, object]:
    case_id = str(context.case.get_name())
    if case_id != score_vector.case_id:
        raise ValueError("Score-vector case identity does not match the official case.")
    source_provenance = _validate_source_provenance(
        config,
        observed_source_checkout=preflight_source_checkout,
    )
    model_provenance = _validate_model_provenance(
        case_id=case_id,
        model_artifacts=context.model_artifacts,
    )
    validate_raw_graph_artifact(raw_graph)
    raw_hash, structure_hash = _validate_raw_graph_hashes(
        raw_graph=raw_graph,
        score_vector=score_vector,
    )
    raw_graph_path = Path(config.raw_graph_path).expanduser().resolve(strict=True)
    if not raw_graph_path.is_file():
        raise ValueError("The declared raw-graph artifact path is not a file.")
    raw_graph_file_sha256 = sha256_file(raw_graph_path)
    _require_persisted_raw_graph_matches(
        raw_graph_path=raw_graph_path,
        raw_graph=raw_graph,
        expected_raw_hash=raw_hash,
    )

    patch_model = _build_official_patchable_model(
        ll_model=context.ll_model,
        case=context.case,
        api=api,
        device=config.device,
    )
    from mi.graphs.from_auto_circuit import CircuitGraphBuilder

    rebuilt_graph = CircuitGraphBuilder().build(patch_model)
    rebuilt_raw_graph = coerce_raw_graph_artifact(
        build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=rebuilt_graph,
        )
    )
    rebuilt_structure_hash = _raw_graph_structure_hash(rebuilt_raw_graph)
    if rebuilt_structure_hash != structure_hash:
        raise ValueError(
            "Rebuilt PatchableModel raw-graph structure does not match the "
            "persisted raw graph."
        )
    raw_identities = ordered_raw_edge_identities(raw_graph)
    rebuilt_raw_identities, patch_identities = _rebuilt_edge_identities(
        rebuilt_raw_graph=rebuilt_raw_graph,
        graph_data=rebuilt_graph,
    )
    _require_exact_edge_identity_bijection(
        raw_identities=raw_identities,
        rebuilt_raw_identities=rebuilt_raw_identities,
        patch_identities=patch_identities,
    )
    supplied_identities = tuple(
        dict(identity) for identity in score_vector.ordered_edge_identities
    )
    _require_exact_ordered_identities(
        expected=raw_identities,
        observed=supplied_identities,
        context="score-vector edge identities",
    )
    scores = _finite_score_values(
        score_vector.scores,
        expected_count=len(raw_identities),
    )
    prediction_provenance = _validate_prediction_provenance(
        score_vector.prediction_provenance
    )
    prune_scores = _scores_to_prune_scores(
        patch_model=patch_model,
        patch_identities=patch_identities,
        scores=scores,
    )

    full_corr = api.tl_acdc_correspondence_class.setup_from_model(
        context.ll_model,
        use_pos_embed=True,
    )
    full_circuit = api.build_from_acdc_correspondence(full_corr)
    gt_circuit = api.get_gt_circuit(
        context.hl_ll_corr,
        full_circuit,
        context.ll_model.cfg.n_heads,
        context.case,
    )

    output_path = Path(config.output_path).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(
            f"Official evaluation output already exists: {output_path}."
        )
    sidecar_path = output_path.with_name(f"{output_path.stem}.raw_scores.json")
    if sidecar_path.exists():
        raise FileExistsError(f"Official score sidecar already exists: {sidecar_path}.")
    sidecar_payload = {
        "schema_version": OFFICIAL_INTERPBENCH_SCORE_SIDECAR_SCHEMA_VERSION,
        "benchmark": "interpbench",
        "case_id": case_id,
        "dtype": str(score_vector.scores.dtype),
        "shape": [len(scores)],
        "raw_graph_hash": raw_hash,
        "raw_graph_structure_hash": structure_hash,
        "ordered_edge_identities": list(raw_identities),
        "scores": scores,
    }
    threshold_records = _official_threshold_records(
        scores=scores,
        prune_scores=prune_scores,
        patch_model=patch_model,
        api=api,
        gt_circuit=gt_circuit,
        full_circuit=full_circuit,
        context=context,
    )
    curve = _derive_project_curve(threshold_records)
    postflight_source_checkout = dict(postflight_source_capture())
    _validate_source_provenance(
        config,
        observed_source_checkout=postflight_source_checkout,
    )
    _require_unchanged_source_checkout(
        preflight=preflight_source_checkout,
        postflight=postflight_source_checkout,
    )
    atomic_write_json(
        sidecar_path,
        sidecar_payload,
        sort_keys=True,
        allow_nan=False,
    )
    sidecar_sha256 = sha256_file(sidecar_path)
    payload: dict[str, object] = {
        "schema_version": OFFICIAL_INTERPBENCH_EVALUATION_SCHEMA_VERSION,
        "benchmark": "interpbench",
        "case_id": case_id,
        "evaluation_spec_sha256": OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256,
        "evaluation_engine": {
            "name": "pinned_official_interpbench",
            "candidate_universe": "model_derived_use_pos_embed_true",
            "ground_truth": "official_get_gt_circuit",
            "hypothesis_builder": "official_build_circuit",
            "circuit_preparation": "official_prepare_circuit_for_evaluation",
            "qkv_promotion": "official_qkv_input_to_attention_head",
            "confusion_scoring": "official_calculate_fpr_and_tpr",
            "equivalence_oracle": (
                "official_evaluate_hypothesis_circuit_use_embeddings_true"
            ),
            "captured_origins": official_api_origin_manifest(api),
        },
        "provenance": {
            **source_provenance,
            "model_artifacts": model_provenance,
            "raw_graph": {
                "artifact_file_sha256": raw_graph_file_sha256,
                "content_sha256": raw_hash,
                "structure_sha256": structure_hash,
                "ordered_edge_identities": list(raw_identities),
            },
            "rebuilt_patchable_model": {
                "factorized": True,
                "separate_qkv": True,
                "use_pos_embed": True,
                "slice_output": "not_first_seq",
                "ordered_edge_and_patch_identities": list(patch_identities),
            },
            "prediction": prediction_provenance,
        },
        "score_sidecar": {
            "schema_version": OFFICIAL_INTERPBENCH_SCORE_SIDECAR_SCHEMA_VERSION,
            "filename": sidecar_path.name,
            "sha256": sidecar_sha256,
            "score_count": len(scores),
        },
        "threshold_order": (
            "positive_infinity_then_descending_unique_scores_then_negative_infinity"
        ),
        "ties_grouped": True,
        "threshold_records": threshold_records,
        "curve": curve,
    }
    atomic_write_json(output_path, payload, sort_keys=True, allow_nan=False)
    require_official_interpbench_evaluation_artifact(
        payload,
        artifact_path=output_path,
    )
    return payload


def _build_official_patchable_model(
    *,
    ll_model: Any,
    case: Any,
    api: OfficialInterpBenchStructuralApi,
    device: str,
) -> Any:
    if "ioi" in str(case.get_name()).lower():
        raise ValueError("The paper_16 reporting evaluator excludes IOI cases.")
    _set_model_flag(ll_model, "use_attn_result", True)
    _set_model_flag(ll_model, "use_split_qkv_input", True)
    if not bool(getattr(ll_model.cfg, "attn_only", False)):
        _set_model_flag(ll_model, "use_hook_mlp_in", True)
    if getattr(ll_model.cfg, "n_key_value_heads", None) is not None:
        _set_model_flag(ll_model, "ungroup_grouped_query_attention", True)
    return api.patchable_model(
        ll_model,
        factorized=True,
        slice_output="not_first_seq",
        seq_len=None,
        separate_qkv=True,
        device=torch.device(device),
    )


def _set_model_flag(model: Any, name: str, value: bool) -> None:
    setter = getattr(model, f"set_{name}", None)
    if callable(setter):
        setter(value)
    else:
        setattr(model.cfg, name, value)


def ordered_raw_edge_identities(
    raw_graph: RawGraphArtifact,
) -> tuple[dict[str, object], ...]:
    """Return every persisted semantic raw-edge field in canonical order."""
    validate_raw_graph_artifact(raw_graph)
    return tuple(
        {
            "edge_idx": int(record.edge_idx),
            "src_idx": int(record.src_idx),
            "dst_idx": int(record.dst_idx),
            "src_name": record.src_name,
            "dst_name": record.dst_name,
            "src_module_name": record.src_module_name,
            "dst_module_name": record.dst_module_name,
            "src_head_idx": record.src_head_idx,
            "dst_head_idx": record.dst_head_idx,
            "seq_idx": record.seq_idx,
            "src_state_kind": record.src_state_kind,
            "src_vocab_size": int(record.src_vocab_size),
            "src_pos_size": int(record.src_pos_size),
        }
        for record in raw_graph.edge_records
    )


def _rebuilt_edge_identities(
    *,
    rebuilt_raw_graph: RawGraphArtifact,
    graph_data: Any,
) -> tuple[tuple[dict[str, object], ...], tuple[dict[str, object], ...]]:
    raw_identities = list(ordered_raw_edge_identities(rebuilt_raw_graph))
    patch_identities: list[dict[str, object]] = []
    for edge_idx in range(int(graph_data.num_edges)):
        edge = graph_data.idx_to_edge[edge_idx]
        raw_identity = raw_identities[edge_idx]
        patch_identities.append(
            {
                **raw_identity,
                "edge_name": str(edge.name),
                "patch_destination_module": str(edge.dest.module_name),
                "patch_idx": [int(index) for index in edge.patch_idx],
                "source_global_index": int(edge.src.src_idx),
                "destination_min_source_index": int(edge.dest.min_src_idx),
                "source_layer": int(edge.src.layer),
                "destination_layer": int(edge.dest.layer),
                "source_weight": edge.src.weight,
                "source_weight_head_dim": edge.src.weight_head_dim,
                "destination_weight": edge.dest.weight,
                "destination_weight_head_dim": edge.dest.weight_head_dim,
            }
        )
    return tuple(raw_identities), tuple(patch_identities)


def _require_exact_edge_identity_bijection(
    *,
    raw_identities: tuple[dict[str, object], ...],
    rebuilt_raw_identities: tuple[dict[str, object], ...],
    patch_identities: tuple[dict[str, object], ...],
) -> None:
    if len(patch_identities) != len(rebuilt_raw_identities):
        raise ValueError("Rebuilt PatchableModel edge identities are incomplete.")
    _require_exact_ordered_identities(
        expected=raw_identities,
        observed=rebuilt_raw_identities,
        context="raw graph versus rebuilt PatchableModel",
    )
    patch_addresses = [
        (
            str(identity["patch_destination_module"]),
            tuple(identity["patch_idx"]),
        )
        for identity in patch_identities
    ]
    if len(set(patch_addresses)) != len(patch_addresses):
        raise ValueError("Rebuilt PatchableModel contains duplicate patch addresses.")


def _require_exact_ordered_identities(
    *,
    expected: Sequence[Mapping[str, object]],
    observed: Sequence[Mapping[str, object]],
    context: str,
) -> None:
    expected_rows = [dict(row) for row in expected]
    observed_rows = [dict(row) for row in observed]
    if len(observed_rows) < len(expected_rows):
        raise ValueError(f"{context} are missing edges.")
    if len(observed_rows) > len(expected_rows):
        raise ValueError(f"{context} contain extra edges.")
    expected_keys = [_identity_key(row) for row in expected_rows]
    observed_keys = [_identity_key(row) for row in observed_rows]
    if len(set(observed_keys)) != len(observed_keys):
        raise ValueError(f"{context} contain duplicate edges.")
    if expected_keys == observed_keys:
        return
    if set(expected_keys) == set(observed_keys):
        raise ValueError(f"{context} are permuted.")
    raise ValueError(f"{context} do not match exactly; fuzzy matching is forbidden.")


def _identity_key(identity: Mapping[str, object]) -> str:
    return json.dumps(dict(identity), sort_keys=True, separators=(",", ":"))


def _finite_score_values(scores: torch.Tensor, *, expected_count: int) -> list[float]:
    if not torch.is_tensor(scores) or scores.ndim != 1:
        raise ValueError(
            "Official InterpBench scores must be a one-dimensional tensor."
        )
    if not scores.dtype.is_floating_point:
        raise ValueError("Official InterpBench scores must use a floating-point dtype.")
    if int(scores.numel()) != expected_count:
        raise ValueError(
            f"Official InterpBench score count must be {expected_count}, got "
            f"{int(scores.numel())}."
        )
    cpu_scores = scores.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(cpu_scores).all().item()):
        raise ValueError(
            "Official InterpBench reporting rejects the whole run when any score "
            "is nonfinite."
        )
    return [float(value) for value in cpu_scores.tolist()]


def _scores_to_prune_scores(
    *,
    patch_model: Any,
    patch_identities: Sequence[Mapping[str, object]],
    scores: Sequence[float],
) -> Mapping[str, torch.Tensor]:
    prune_scores = patch_model.new_prune_scores(init_val=0.0)
    total_mask_elements = sum(int(mask.numel()) for mask in prune_scores.values())
    if total_mask_elements != len(patch_identities):
        raise ValueError(
            "The rebuilt PatchableModel patch masks do not exactly cover its edges."
        )
    written: dict[tuple[str, tuple[int, ...]], float] = {}
    for identity, score in zip(patch_identities, scores, strict=True):
        module_name = str(identity["patch_destination_module"])
        patch_idx = tuple(int(index) for index in identity["patch_idx"])
        address = (module_name, patch_idx)
        if address in written:
            raise ValueError("The rebuilt PatchableModel reuses a patch address.")
        requested_score = float(score)
        if not math.isfinite(requested_score):
            raise ValueError(
                "Official InterpBench reporting rejects the whole run when any "
                "score is nonfinite."
            )
        try:
            mask = prune_scores[module_name]
            mask[patch_idx] = requested_score
        except (
            IndexError,
            KeyError,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                "A score cannot be stored at its rebuilt PatchableModel patch address."
            ) from error
        written[address] = requested_score
    if len(written) != total_mask_elements:
        raise ValueError(
            "The score vector left PatchableModel mask positions uncovered."
        )
    for (module_name, patch_idx), requested_score in written.items():
        try:
            stored_score = float(prune_scores[module_name][patch_idx].detach().item())
        except (IndexError, KeyError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError(
                "A score cannot be read from its rebuilt PatchableModel patch address."
            ) from error
        if (
            not math.isfinite(stored_score)
            or stored_score != requested_score
            or (
                requested_score == 0.0
                and math.copysign(1.0, stored_score)
                != math.copysign(1.0, requested_score)
            )
        ):
            raise ValueError(
                "A score does not round-trip exactly through its official "
                "PatchableModel mask cell."
            )
    return prune_scores


def _official_threshold_records(
    *,
    scores: Sequence[float],
    prune_scores: Mapping[str, torch.Tensor],
    patch_model: Any,
    api: OfficialInterpBenchStructuralApi,
    gt_circuit: Any,
    full_circuit: Any,
    context: _OfficialEvaluationContext,
) -> list[dict[str, object]]:
    thresholds = [math.inf, *sorted(set(scores), reverse=True), -math.inf]
    records: list[dict[str, object]] = []
    for threshold in thresholds:
        hypothesis = api.build_circuit(
            patch_model,
            prune_scores,
            threshold,
            abs_val_threshold=False,
        )
        result = api.calculate_fpr_and_tpr(
            hypothesis,
            gt_circuit,
            full_circuit,
            verbose=False,
            promote_to_heads=True,
            print_summary=False,
        )
        serialized = serialize_official_circuit_eval_result(result)
        oracle = api.evaluate_hypothesis_circuit(
            hypothesis,
            context.ll_model,
            context.hl_ll_corr,
            context.case,
            gt_circuit=gt_circuit,
            use_embeddings=True,
            print_summary=False,
        )
        if serialize_official_circuit_eval_result(oracle) != serialized:
            raise RuntimeError(
                "Official calculate_fpr_and_tpr disagrees with the official "
                "evaluate_hypothesis_circuit(use_embeddings=True) oracle."
            )
        records.append(
            {
                "threshold": _serialize_threshold(threshold),
                "selected_factorized_edge_count": sum(
                    score > threshold for score in scores
                ),
                "official_evaluation": serialized,
            }
        )
    return records


def _serialize_threshold(threshold: float) -> dict[str, object]:
    if threshold == math.inf:
        return {"kind": "positive_infinity"}
    if threshold == -math.inf:
        return {"kind": "negative_infinity"}
    return {"kind": "finite", "value": float(threshold)}


def _derive_project_curve(
    threshold_records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    integration_points: list[dict[str, object]] = []
    previous_signature: tuple[object, ...] | None = None
    for threshold_index, record in enumerate(threshold_records):
        official = record.get("official_evaluation")
        if not isinstance(official, Mapping) or not isinstance(
            official.get("edges"), Mapping
        ):
            raise ValueError(
                "Threshold record lacks an official edge confusion partition."
            )
        edges = official["edges"]
        counts = {
            name: _required_nonnegative_int(edges, f"{name}_count")
            for name in (
                "true_positive",
                "false_positive",
                "false_negative",
                "true_negative",
            )
        }
        tpr = _required_rate(edges, "tpr")
        fpr = _required_rate(edges, "fpr")
        predicted_positive = counts["true_positive"] + counts["false_positive"]
        precision = (
            1.0
            if predicted_positive == 0
            else counts["true_positive"] / predicted_positive
        )
        recall = tpr
        signature = (
            fpr,
            tpr,
            counts["true_positive"],
            counts["false_positive"],
            counts["false_negative"],
            counts["true_negative"],
        )
        if signature == previous_signature:
            continue
        previous_signature = signature
        integration_points.append(
            {
                "threshold_record_index": threshold_index,
                "false_positive_rate": fpr,
                "true_positive_rate": tpr,
                "precision": float(precision),
                "recall": float(recall),
                **{f"{name}_count": count for name, count in counts.items()},
            }
        )
    if len(integration_points) < 2:
        raise ValueError("Official threshold evaluations did not produce a curve.")
    first = integration_points[0]
    last = integration_points[-1]
    if (first["false_positive_rate"], first["true_positive_rate"]) != (0.0, 0.0):
        raise ValueError("The official positive-infinity curve endpoint is not (0, 0).")
    if (last["false_positive_rate"], last["true_positive_rate"]) != (1.0, 1.0):
        raise ValueError("The official negative-infinity curve endpoint is not (1, 1).")
    auroc = 0.0
    average_precision = 0.0
    previous_fpr = 0.0
    previous_tpr = 0.0
    previous_recall = 0.0
    for point in integration_points[1:]:
        fpr = float(point["false_positive_rate"])
        tpr = float(point["true_positive_rate"])
        recall = float(point["recall"])
        if fpr < previous_fpr or tpr < previous_tpr or recall < previous_recall:
            raise ValueError("Official threshold confusion rates are not monotone.")
        auroc += (fpr - previous_fpr) * (tpr + previous_tpr) / 2.0
        average_precision += (recall - previous_recall) * float(point["precision"])
        previous_fpr = fpr
        previous_tpr = tpr
        previous_recall = recall
    return {
        "label": OFFICIAL_INTERPBENCH_CURVE_LABEL,
        "auroc": float(auroc),
        "average_precision": float(average_precision),
        "average_precision_definition": (
            "stepwise sum of recall increments times precision from official "
            "InterpBench edge confusion partitions"
        ),
        "integration_points": integration_points,
        "retained_threshold_record_count": len(threshold_records),
        "deduplicated_integration_point_count": len(integration_points),
    }


def _required_nonnegative_int(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Official confusion partition has invalid {key}.")
    return value


def _required_rate(payload: Mapping[str, object], key: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Official confusion partition has nonnumeric {key}.")
    rate = float(value)
    if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError(f"Official confusion partition has invalid {key}.")
    return rate


def _raw_graph_structure_hash(raw_graph: RawGraphArtifact) -> str:
    return raw_graph_artifact_hash(replace(raw_graph, ground_truth_mask=None))


def _validate_raw_graph_hashes(
    *,
    raw_graph: RawGraphArtifact,
    score_vector: OfficialInterpBenchScoreVector,
) -> tuple[str, str]:
    raw_hash = raw_graph_artifact_hash(raw_graph)
    structure_hash = _raw_graph_structure_hash(raw_graph)
    if raw_hash != score_vector.expected_raw_graph_hash:
        raise ValueError("Raw-graph artifact hash does not match the score vector.")
    if structure_hash != score_vector.expected_structure_hash:
        raise ValueError("Raw-graph structure hash does not match the score vector.")
    return raw_hash, structure_hash


def _require_persisted_raw_graph_matches(
    *,
    raw_graph_path: Path,
    raw_graph: RawGraphArtifact,
    expected_raw_hash: str,
) -> None:
    try:
        persisted_payload = torch.load(
            raw_graph_path,
            map_location="cpu",
            weights_only=True,
        )
        persisted_graph = coerce_raw_graph_artifact(persisted_payload)
        validate_raw_graph_artifact(persisted_graph)
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        pickle.UnpicklingError,
    ) as error:
        raise ValueError("The declared raw-graph artifact is unreadable.") from error
    if raw_graph_artifact_hash(persisted_graph) != expected_raw_hash:
        raise ValueError(
            "The declared raw-graph file does not contain the evaluated raw graph."
        )
    _require_exact_ordered_identities(
        expected=ordered_raw_edge_identities(raw_graph),
        observed=ordered_raw_edge_identities(persisted_graph),
        context="in-memory versus persisted raw graph",
    )


def _capture_current_source_checkout() -> dict[str, object]:
    from scripts.line_graph.utils import build_source_checkout_provenance

    repo_root = get_repo_root().resolve()
    return build_official_source_checkout_provenance(
        repo_root,
        base_source_checkout=build_source_checkout_provenance,
    )


def _require_unchanged_source_checkout(
    *,
    preflight: Mapping[str, object],
    postflight: Mapping[str, object],
) -> None:
    if dict(preflight) != dict(postflight):
        raise RuntimeError(
            "The whole superproject changed during official InterpBench evaluation."
        )


def _require_workload_paths_outside_superproject(
    config: OfficialInterpBenchEvaluationConfig,
) -> None:
    repo_root = get_repo_root().resolve()
    resolved = {
        "output_path": Path(config.output_path).expanduser().resolve(),
        "raw_graph_path": Path(config.raw_graph_path).expanduser().resolve(),
        "model_cache_dir": Path(config.model_cache_dir).expanduser().resolve(),
    }
    for label, path in resolved.items():
        try:
            path.relative_to(repo_root)
        except ValueError:
            continue
        raise ValueError(
            f"Official InterpBench workload path {label!r} must be outside the "
            "superproject."
        )
    output_path = resolved["output_path"]
    raw_graph_path = resolved["raw_graph_path"]
    model_cache_dir = resolved["model_cache_dir"]
    if output_path == raw_graph_path:
        raise ValueError("Official evaluation output and raw-graph paths must differ.")
    if (
        model_cache_dir == output_path
        or model_cache_dir in output_path.parents
        or output_path in model_cache_dir.parents
        or model_cache_dir == raw_graph_path
        or model_cache_dir in raw_graph_path.parents
        or raw_graph_path in model_cache_dir.parents
    ):
        raise ValueError(
            "Official evaluation output, raw graph, and model cache must use "
            "disjoint paths."
        )


def _validate_source_provenance(
    config: OfficialInterpBenchEvaluationConfig,
    *,
    observed_source_checkout: Mapping[str, object],
) -> dict[str, object]:
    if dict(config.source_checkout) != dict(observed_source_checkout):
        raise ValueError(
            "Declared source provenance does not equal the observed whole "
            "superproject state."
        )
    require_clean_official_source_checkout(
        observed_source_checkout,
        context="official InterpBench evaluation",
    )
    git = observed_source_checkout["git"]
    commit = str(git["commit"])
    if re.fullmatch(r"[0-9a-f]{40}", config.expected_repository_sha) is None:
        raise ValueError("Expected repository SHA must be a full Git commit.")
    if commit != config.expected_repository_sha:
        raise ValueError(
            "Repository SHA does not match the declared evaluation commit."
        )
    dependencies = observed_source_checkout["official_interpbench_dependency_worktrees"]
    observed_gitlink = str(dependencies[_INTERPBENCH_GITLINK_PATH]["gitlink"])
    if observed_gitlink != config.expected_interpbench_gitlink:
        raise ValueError(
            "InterpBench gitlink does not match the declared evaluation pin."
        )
    if (
        config.expected_interpbench_gitlink
        != OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[_INTERPBENCH_GITLINK_PATH]
    ):
        raise ValueError(
            "InterpBench gitlink is not the repository's pinned official revision."
        )
    return {
        "repository_sha": commit,
        "source_tree_sha256": str(
            observed_source_checkout["source_tree_digest"]["sha256"]
        ),
        "interpbench_gitlink": observed_gitlink,
        "whole_superproject_clean": True,
    }


def _validate_model_provenance(
    *,
    case_id: str,
    model_artifacts: Mapping[str, object],
) -> dict[str, object]:
    if model_artifacts.get("declared_revision") != OFFICIAL_INTERPBENCH_MODEL_REVISION:
        raise ValueError("Hub model revision does not match the declared pin.")
    if model_artifacts.get("resolved_revision") != OFFICIAL_INTERPBENCH_MODEL_REVISION:
        raise ValueError("Resolved Hub model revision does not match the declared pin.")
    if model_artifacts.get("cache_policy") != dict(
        OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY
    ):
        raise ValueError(
            "Hub model cache policy does not match the reporting contract."
        )
    files = model_artifacts.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("Model provenance lacks model and configuration files.")
    expected_hashes = OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE[case_id]
    if set(files) != set(expected_hashes):
        raise ValueError("Model provenance has an incomplete or extra file inventory.")
    for role, expected_hash in expected_hashes.items():
        file_payload = files.get(role)
        if not isinstance(file_payload, Mapping):
            raise ValueError(f"Model provenance lacks the {role} file.")
        if file_payload.get("sha256") != expected_hash:
            raise ValueError(f"Pinned InterpBench {role} hash does not match.")
        size = file_payload.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"Pinned InterpBench {role} size is invalid.")
    return dict(model_artifacts)


def _validate_prediction_provenance(
    provenance: Mapping[str, object],
) -> dict[str, object]:
    required_strings = (
        "procedure_id",
        "checkpoint_sha256",
        "checkpoint_schema_version",
    )
    normalized = dict(provenance)
    for field_name in required_strings:
        value = normalized.get(field_name)
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"Score vector lacks prediction provenance field {field_name!r}."
            )
    if re.fullmatch(r"[0-9a-f]{64}", normalized["checkpoint_sha256"]) is None:
        raise ValueError("Prediction checkpoint SHA-256 is malformed.")
    training_seed = normalized.get("training_seed")
    if isinstance(training_seed, bool) or not isinstance(training_seed, int):
        raise ValueError("Score vector lacks an integer training seed.")
    return normalized


def require_official_interpbench_evaluation_artifact(
    payload: Mapping[str, object],
    *,
    artifact_path: Path | None = None,
) -> None:
    """Reject every old or alternative InterpBench reporting schema."""
    if payload.get("schema_version") != OFFICIAL_INTERPBENCH_EVALUATION_SCHEMA_VERSION:
        raise ValueError(
            "Old or unknown InterpBench evaluation schema is not accepted."
        )
    if payload.get("benchmark") != "interpbench":
        raise ValueError(
            "Official InterpBench artifact has the wrong benchmark identity."
        )
    case_id = str(payload.get("case_id", ""))
    if case_id not in OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS:
        raise ValueError("Official InterpBench artifact has an invalid paper_16 case.")
    if (
        payload.get("evaluation_spec_sha256")
        != OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256
    ):
        raise ValueError("Official InterpBench evaluation-spec digest is invalid.")
    engine = payload.get("evaluation_engine")
    expected_engine = {
        "name": "pinned_official_interpbench",
        "candidate_universe": "model_derived_use_pos_embed_true",
        "ground_truth": "official_get_gt_circuit",
        "hypothesis_builder": "official_build_circuit",
        "circuit_preparation": "official_prepare_circuit_for_evaluation",
        "qkv_promotion": "official_qkv_input_to_attention_head",
        "confusion_scoring": "official_calculate_fpr_and_tpr",
        "equivalence_oracle": (
            "official_evaluate_hypothesis_circuit_use_embeddings_true"
        ),
    }
    if (
        not isinstance(engine, Mapping)
        or set(engine) != {*expected_engine, "captured_origins"}
        or any(engine.get(key) != value for key, value in expected_engine.items())
    ):
        raise ValueError(
            "InterpBench reporting must use the pinned official evaluator."
        )
    _validate_origin_manifest(engine.get("captured_origins"))
    forbidden = _find_forbidden_reporting_name(payload)
    if forbidden is not None:
        raise ValueError(
            "InterpBench reporting artifact names forbidden local evaluator or "
            f"metric {forbidden}."
        )
    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Official InterpBench artifact lacks provenance.")
    _require_sha(provenance.get("repository_sha"), length=40, label="repository SHA")
    _require_sha(
        provenance.get("source_tree_sha256"),
        length=64,
        label="source-tree digest",
    )
    if (
        provenance.get("interpbench_gitlink")
        != OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[_INTERPBENCH_GITLINK_PATH]
        or provenance.get("whole_superproject_clean") is not True
    ):
        raise ValueError(
            "Official InterpBench source provenance is not pinned and clean."
        )
    _validate_model_provenance(
        case_id=case_id,
        model_artifacts=_required_mapping(
            provenance,
            "model_artifacts",
            context="official model provenance",
        ),
    )
    raw_graph = _required_mapping(
        provenance,
        "raw_graph",
        context="raw-graph provenance",
    )
    for key in ("artifact_file_sha256", "content_sha256", "structure_sha256"):
        _require_sha(raw_graph.get(key), length=64, label=f"raw graph {key}")
    raw_identities = _validate_ordered_raw_identities(
        raw_graph.get("ordered_edge_identities"),
        context="raw-graph provenance",
    )
    rebuilt = _required_mapping(
        provenance,
        "rebuilt_patchable_model",
        context="rebuilt PatchableModel provenance",
    )
    if (
        rebuilt.get("factorized") is not True
        or rebuilt.get("separate_qkv") is not True
        or rebuilt.get("use_pos_embed") is not True
        or rebuilt.get("slice_output") != "not_first_seq"
    ):
        raise ValueError("Rebuilt PatchableModel provenance has the wrong universe.")
    patch_identities = rebuilt.get("ordered_edge_and_patch_identities")
    if not isinstance(patch_identities, list) or len(patch_identities) != len(
        raw_identities
    ):
        raise ValueError("Rebuilt PatchableModel edge provenance is incomplete.")
    patch_identity_fields = set(raw_identities[0]) | {
        "edge_name",
        "patch_destination_module",
        "patch_idx",
        "source_global_index",
        "destination_min_source_index",
        "source_layer",
        "destination_layer",
        "source_weight",
        "source_weight_head_dim",
        "destination_weight",
        "destination_weight_head_dim",
    }
    patch_addresses: list[tuple[str, tuple[int, ...]]] = []
    for raw_identity, patch_identity in zip(
        raw_identities,
        patch_identities,
        strict=True,
    ):
        if (
            not isinstance(patch_identity, Mapping)
            or set(patch_identity) != patch_identity_fields
            or any(
                patch_identity.get(key) != value for key, value in raw_identity.items()
            )
        ):
            raise ValueError("Rebuilt PatchableModel edge identity is mismatched.")
        module_name = patch_identity.get("patch_destination_module")
        patch_idx = patch_identity.get("patch_idx")
        if (
            not isinstance(module_name, str)
            or not module_name
            or not isinstance(patch_idx, list)
            or not patch_idx
            or any(
                isinstance(index, bool) or not isinstance(index, int)
                for index in patch_idx
            )
        ):
            raise ValueError("Rebuilt PatchableModel patch identity is invalid.")
        patch_addresses.append((module_name, tuple(patch_idx)))
    if len(set(patch_addresses)) != len(patch_addresses):
        raise ValueError("Rebuilt PatchableModel patch identities are duplicated.")
    _validate_prediction_provenance(
        _required_mapping(
            provenance,
            "prediction",
            context="prediction provenance",
        )
    )
    score_sidecar = payload.get("score_sidecar")
    expected_score_sidecar_fields = {
        "schema_version",
        "filename",
        "sha256",
        "score_count",
    }
    if (
        not isinstance(score_sidecar, Mapping)
        or set(score_sidecar) != expected_score_sidecar_fields
    ):
        raise ValueError(
            "Official InterpBench artifact has a noncanonical score-sidecar identity."
        )
    sidecar_schema_version = score_sidecar.get("schema_version")
    if (
        isinstance(sidecar_schema_version, bool)
        or not isinstance(sidecar_schema_version, int)
        or sidecar_schema_version != OFFICIAL_INTERPBENCH_SCORE_SIDECAR_SCHEMA_VERSION
    ):
        raise ValueError(
            "Official InterpBench artifact has the wrong score-sidecar schema."
        )
    score_count = score_sidecar.get("score_count")
    if (
        isinstance(score_count, bool)
        or not isinstance(score_count, int)
        or score_count < 0
    ):
        raise ValueError(
            "Official InterpBench artifact has an invalid score-sidecar count."
        )
    digest = str(score_sidecar.get("sha256", ""))
    _require_sha(digest, length=64, label="score-sidecar digest")
    if artifact_path is None:
        raise ValueError(
            "Official InterpBench artifact validation requires its score-sidecar path."
        )
    filename = score_sidecar.get("filename")
    expected_filename = f"{artifact_path.stem}.raw_scores.json"
    if filename != expected_filename:
        raise ValueError("Official InterpBench score-sidecar filename is noncanonical.")
    sidecar_path = artifact_path.parent / expected_filename
    if not sidecar_path.is_file() or sha256_file(sidecar_path) != digest:
        raise ValueError("Official InterpBench score sidecar is missing or mismatched.")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Official InterpBench score sidecar is unreadable.") from error
    scores = _validate_score_sidecar(
        sidecar,
        case_id=case_id,
        raw_graph=raw_graph,
        raw_identities=raw_identities,
    )
    if len(scores) != score_count:
        raise ValueError("Official InterpBench score-sidecar count does not match.")
    expected_thresholds = [math.inf, *sorted(set(scores), reverse=True), -math.inf]
    if (
        payload.get("threshold_order")
        != ("positive_infinity_then_descending_unique_scores_then_negative_infinity")
        or payload.get("ties_grouped") is not True
    ):
        raise ValueError("Official InterpBench threshold contract is invalid.")
    threshold_records = payload.get("threshold_records")
    if not isinstance(threshold_records, list) or len(threshold_records) != len(
        expected_thresholds
    ):
        raise ValueError("Official InterpBench threshold records are incomplete.")
    for record, threshold in zip(threshold_records, expected_thresholds, strict=True):
        if not isinstance(record, Mapping) or record.get(
            "threshold"
        ) != _serialize_threshold(threshold):
            raise ValueError("Official InterpBench threshold records are out of order.")
        if record.get("selected_factorized_edge_count") != sum(
            score > threshold for score in scores
        ):
            raise ValueError(
                "Official InterpBench threshold selection count is invalid."
            )
        _validate_official_evaluation_record(record.get("official_evaluation"))
    expected_curve = _derive_project_curve(threshold_records)
    if payload.get("curve") != expected_curve:
        raise ValueError("Project-derived official InterpBench curve is mismatched.")


def _required_mapping(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"Official InterpBench artifact lacks {context}.")
    return value


def _find_forbidden_reporting_name(value: object) -> str | None:
    forbidden_values = {
        "AUROCEvaluator",
        "DualEvaluator",
        "MIBAUROCEvaluator",
    }
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).casefold() == "auprc":
                return str(key)
            found = _find_forbidden_reporting_name(child)
            if found is not None:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for child in value:
            found = _find_forbidden_reporting_name(child)
            if found is not None:
                return found
        return None
    if isinstance(value, str) and value in forbidden_values:
        return value
    return None


def _require_sha(value: object, *, length: int, label: str) -> str:
    normalized = str(value)
    if re.fullmatch(rf"[0-9a-f]{{{length}}}", normalized) is None:
        raise ValueError(f"Official InterpBench {label} is invalid.")
    return normalized


def _validate_origin_manifest(value: object) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("Official InterpBench captured-origin manifest is missing.")
    expected_fields = {
        field.name for field in fields(OfficialInterpBenchStructuralApi)
    }
    if set(value) != expected_fields:
        raise ValueError("Official InterpBench captured-origin manifest is incomplete.")
    for field_name, record in value.items():
        if not isinstance(record, Mapping):
            raise ValueError("Official InterpBench captured-origin record is invalid.")
        dependency = record.get("dependency_worktree")
        source_path = record.get("source_path")
        if (
            dependency
            != _STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS[field_name]
            or not isinstance(source_path, str)
            or not source_path.startswith(f"{dependency}/")
            or Path(source_path).is_absolute()
            or ".." in Path(source_path).parts
        ):
            raise ValueError(
                f"Official InterpBench captured origin {field_name!r} is invalid."
            )


def _validate_ordered_raw_identities(
    value: object,
    *,
    context: str,
) -> list[dict[str, object]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Official InterpBench {context} lacks ordered raw edges.")
    expected_fields = {
        "edge_idx",
        "src_idx",
        "dst_idx",
        "src_name",
        "dst_name",
        "src_module_name",
        "dst_module_name",
        "src_head_idx",
        "dst_head_idx",
        "seq_idx",
        "src_state_kind",
        "src_vocab_size",
        "src_pos_size",
    }
    normalized: list[dict[str, object]] = []
    for edge_idx, identity in enumerate(value):
        if not isinstance(identity, Mapping) or set(identity) != expected_fields:
            raise ValueError(
                f"Official InterpBench {context} edge identity is invalid."
            )
        row = dict(identity)
        if row.get("edge_idx") != edge_idx:
            raise ValueError(f"Official InterpBench {context} edges are permuted.")
        for integer_field in (
            "edge_idx",
            "src_idx",
            "dst_idx",
            "src_vocab_size",
            "src_pos_size",
        ):
            integer_value = row.get(integer_field)
            if (
                isinstance(integer_value, bool)
                or not isinstance(integer_value, int)
                or integer_value < 0
            ):
                raise ValueError(
                    f"Official InterpBench {context} edge identity is invalid."
                )
        for name_field in (
            "src_name",
            "dst_name",
            "src_module_name",
            "dst_module_name",
        ):
            if not isinstance(row.get(name_field), str) or not row[name_field]:
                raise ValueError(
                    f"Official InterpBench {context} edge identity is invalid."
                )
        for optional_integer_field in ("src_head_idx", "dst_head_idx", "seq_idx"):
            integer_value = row.get(optional_integer_field)
            if integer_value is not None and (
                isinstance(integer_value, bool) or not isinstance(integer_value, int)
            ):
                raise ValueError(
                    f"Official InterpBench {context} edge identity is invalid."
                )
        if row.get("src_state_kind") not in {
            "dense",
            "token_position_coefficients",
        }:
            raise ValueError(
                f"Official InterpBench {context} edge identity is invalid."
            )
        normalized.append(row)
    if len({_identity_key(row) for row in normalized}) != len(normalized):
        raise ValueError(f"Official InterpBench {context} contains duplicate edges.")
    return normalized


def _validate_score_sidecar(
    sidecar: object,
    *,
    case_id: str,
    raw_graph: Mapping[str, object],
    raw_identities: Sequence[Mapping[str, object]],
) -> list[float]:
    expected_fields = {
        "schema_version",
        "benchmark",
        "case_id",
        "dtype",
        "shape",
        "raw_graph_hash",
        "raw_graph_structure_hash",
        "ordered_edge_identities",
        "scores",
    }
    if (
        not isinstance(sidecar, Mapping)
        or set(sidecar) != expected_fields
        or sidecar.get("schema_version")
        != OFFICIAL_INTERPBENCH_SCORE_SIDECAR_SCHEMA_VERSION
        or sidecar.get("benchmark") != "interpbench"
        or sidecar.get("case_id") != case_id
        or sidecar.get("raw_graph_hash") != raw_graph.get("content_sha256")
        or sidecar.get("raw_graph_structure_hash") != raw_graph.get("structure_sha256")
        or sidecar.get("ordered_edge_identities") != list(raw_identities)
    ):
        raise ValueError("Official InterpBench score sidecar provenance is mismatched.")
    scores = sidecar.get("scores")
    if not isinstance(scores, list) or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in scores
    ):
        raise ValueError("Official InterpBench score sidecar contains invalid scores.")
    if sidecar.get("shape") != [len(scores)] or len(scores) != len(raw_identities):
        raise ValueError("Official InterpBench score-sidecar shape is invalid.")
    dtype = sidecar.get("dtype")
    if not isinstance(dtype, str) or not dtype.startswith("torch.float"):
        raise ValueError("Official InterpBench score-sidecar dtype is invalid.")
    return [float(score) for score in scores]


def _validate_official_evaluation_record(value: object) -> None:
    if not isinstance(value, Mapping) or set(value) != {"nodes", "edges"}:
        raise ValueError("Official InterpBench confusion record is invalid.")
    for partition_name in ("nodes", "edges"):
        partition = value.get(partition_name)
        if not isinstance(partition, Mapping):
            raise ValueError("Official InterpBench confusion partition is invalid.")
        confusion_names = (
            "true_positive",
            "false_positive",
            "false_negative",
            "true_negative",
        )
        expected_partition_fields = {"tpr", "fpr"} | {
            field for name in confusion_names for field in (name, f"{name}_count")
        }
        if set(partition) != expected_partition_fields:
            raise ValueError(
                "Official InterpBench confusion partition is noncanonical."
            )
        item_sets: list[set[str]] = []
        for name in confusion_names:
            items = partition.get(name)
            if not isinstance(items, list) or partition.get(f"{name}_count") != len(
                items
            ):
                raise ValueError("Official InterpBench confusion count is invalid.")
            for item in items:
                _validate_serialized_confusion_item(
                    item,
                    item_kind="node" if partition_name == "nodes" else "edge",
                )
            serialized_items = [
                json.dumps(item, sort_keys=True, separators=(",", ":"))
                for item in items
            ]
            if len(set(serialized_items)) != len(serialized_items):
                raise ValueError("Official InterpBench confusion set has duplicates.")
            item_sets.append(set(serialized_items))
        if any(
            left & right
            for index, left in enumerate(item_sets)
            for right in item_sets[index + 1 :]
        ):
            raise ValueError("Official InterpBench confusion sets overlap.")
        tp = _required_nonnegative_int(partition, "true_positive_count")
        fp = _required_nonnegative_int(partition, "false_positive_count")
        fn = _required_nonnegative_int(partition, "false_negative_count")
        tn = _required_nonnegative_int(partition, "true_negative_count")
        expected_tpr: float | str = "N/A" if tp + fn == 0 else tp / (tp + fn)
        expected_fpr: float | str = "N/A" if fp + tn == 0 else fp / (fp + tn)
        if partition.get("tpr") != expected_tpr or partition.get("fpr") != expected_fpr:
            raise ValueError("Official InterpBench confusion rates are inconsistent.")


def _validate_serialized_confusion_item(
    value: object,
    *,
    item_kind: str,
) -> None:
    if item_kind == "edge":
        if not isinstance(value, Mapping) or set(value) != {"source", "target"}:
            raise ValueError("Official InterpBench serialized edge is invalid.")
        _validate_serialized_confusion_item(value["source"], item_kind="node")
        _validate_serialized_confusion_item(value["target"], item_kind="node")
        return
    if not isinstance(value, Mapping) or set(value) != {"name", "index"}:
        raise ValueError("Official InterpBench serialized node is invalid.")
    name = value.get("name")
    index = value.get("index")
    if (
        not isinstance(name, str)
        or not name
        or (
            index is not None
            and (isinstance(index, bool) or not isinstance(index, int))
        )
    ):
        raise ValueError("Official InterpBench serialized node is invalid.")


def load_official_interpbench_evaluation_artifact(
    path: Path | str,
) -> dict[str, object]:
    """Load one official artifact and fail closed on every old schema."""
    artifact_path = Path(path)
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            "Official InterpBench evaluation artifact is unreadable."
        ) from error
    if not isinstance(payload, Mapping):
        raise ValueError("Official InterpBench evaluation artifact must be a mapping.")
    require_official_interpbench_evaluation_artifact(
        payload,
        artifact_path=artifact_path,
    )
    return dict(payload)


__all__ = [
    "OFFICIAL_INTERPBENCH_CURVE_LABEL",
    "OFFICIAL_INTERPBENCH_EVALUATION_SCHEMA_VERSION",
    "OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256",
    "OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS",
    "OFFICIAL_INTERPBENCH_SCORE_SIDECAR_SCHEMA_VERSION",
    "OfficialInterpBenchEvaluationConfig",
    "OfficialInterpBenchScoreVector",
    "discover_official_interpbench_cases",
    "evaluate_official_interpbench_scores",
    "load_official_interpbench_evaluation_artifact",
    "ordered_raw_edge_identities",
    "require_official_interpbench_evaluation_artifact",
]
