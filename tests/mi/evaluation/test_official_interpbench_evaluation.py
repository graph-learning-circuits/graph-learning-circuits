from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _dependency in ("interpbench", "acdc", "iit", "tracr"):
    _dependency_path = _REPO_ROOT / "submodules" / _dependency
    if str(_dependency_path) not in sys.path:
        sys.path.append(str(_dependency_path))

from mi.evaluation import official_interpbench_evaluation as official  # noqa: E402
from mi.evaluation.interpbench_runtime_contract import (  # noqa: E402
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
    OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY,
    OFFICIAL_INTERPBENCH_MODEL_REVISION,
    OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE,
)
from mi.graphs.raw_graph_artifact import RawGraphArtifact, raw_graph_artifact_hash  # noqa: E402


@dataclass(frozen=True)
class _Node:
    name: str
    index: int | None = None


def _partition(
    *,
    true_positive: set[object],
    false_positive: set[object],
    false_negative: set[object],
    true_negative: set[object],
    tpr: float,
    fpr: float,
) -> SimpleNamespace:
    return SimpleNamespace(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        true_negative=true_negative,
        tpr=tpr,
        fpr=fpr,
    )


def _result_for_threshold(threshold: float) -> SimpleNamespace:
    node = _Node("node")
    true_edge = (_Node("source"), _Node("true-target"))
    false_edge = (_Node("source"), _Node("false-target"))
    if threshold in (math.inf, 0.9):
        edge_partition = _partition(
            true_positive=set(),
            false_positive=set(),
            false_negative={true_edge},
            true_negative={false_edge},
            tpr=0.0,
            fpr=0.0,
        )
    elif threshold == 0.5:
        edge_partition = _partition(
            true_positive={true_edge},
            false_positive=set(),
            false_negative=set(),
            true_negative={false_edge},
            tpr=1.0,
            fpr=0.0,
        )
    else:
        edge_partition = _partition(
            true_positive={true_edge},
            false_positive={false_edge},
            false_negative=set(),
            true_negative=set(),
            tpr=1.0,
            fpr=1.0,
        )
    return SimpleNamespace(
        nodes=_partition(
            true_positive={node},
            false_positive=set(),
            false_negative=set(),
            true_negative=set(),
            tpr=1.0,
            fpr="N/A",
        ),
        edges=edge_partition,
    )


def _install_optional_pygraphviz_import_stub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow evaluation-only official imports without the plotting extension."""
    try:
        __import__("pygraphviz")
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "pygraphviz", ModuleType("pygraphviz"))


def test_case_discovery_uses_exact_official_paper_16_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_indices: list[list[str]] = []

    class _Case:
        def __init__(self, name: str) -> None:
            self._name = name

        def get_name(self) -> str:
            return self._name

    expected = official.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS
    discovered = [_Case(case_id) for case_id in reversed(expected)]

    def get_cases(*, indices: list[str]) -> list[_Case]:
        requested_indices.append(indices)
        return discovered

    official_root = tmp_path / "submodules" / "interpbench"
    monkeypatch.setattr(official, "get_repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        official.inspect,
        "getsourcefile",
        lambda _case_type: str(official_root / "interpbench" / "cases.py"),
    )

    cases = official.discover_official_interpbench_cases(
        SimpleNamespace(get_cases=get_cases),
    )

    assert requested_indices == [list(expected)]
    assert tuple(case.get_name() for case in cases) == expected


def test_case_discovery_rejects_nonofficial_case_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = SimpleNamespace(
        get_name=lambda: official.OFFICIAL_INTERPBENCH_PAPER_16_CASE_IDS[0]
    )
    monkeypatch.setattr(official, "get_repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        official.inspect,
        "getsourcefile",
        lambda _case_type: str(tmp_path / "shadow" / "cases.py"),
    )

    with pytest.raises(RuntimeError, match="pinned InterpBench worktree"):
        official.discover_official_interpbench_cases(
            SimpleNamespace(get_cases=lambda **_kwargs: [case]),
        )


def test_threshold_sweep_groups_ties_keeps_endpoints_and_deduplicates_only_curve() -> (
    None
):
    build_calls: list[float] = []
    calculate_calls: list[float] = []
    oracle_calls: list[tuple[float, bool]] = []

    def build_circuit(model, prune_scores, threshold, abs_val_threshold=False):
        del model, prune_scores
        assert abs_val_threshold is False
        build_calls.append(threshold)
        return threshold

    def calculate(hypothesis, true, full, **kwargs):
        del true, full
        assert kwargs == {
            "verbose": False,
            "promote_to_heads": True,
            "print_summary": False,
        }
        calculate_calls.append(hypothesis)
        return _result_for_threshold(hypothesis)

    def oracle(hypothesis, model, corr, case, **kwargs):
        del model, corr, case
        assert kwargs["gt_circuit"] == "truth"
        assert kwargs["print_summary"] is False
        oracle_calls.append((hypothesis, kwargs["use_embeddings"]))
        return _result_for_threshold(hypothesis)

    api = SimpleNamespace(
        build_circuit=build_circuit,
        calculate_fpr_and_tpr=calculate,
        evaluate_hypothesis_circuit=oracle,
    )
    context = official._OfficialEvaluationContext(
        case=object(),
        ll_model=object(),
        hl_ll_corr=object(),
        model_artifacts={},
    )

    records = official._official_threshold_records(
        scores=[0.9, 0.9, 0.5],
        prune_scores={},
        patch_model=object(),
        api=api,
        gt_circuit="truth",
        full_circuit="full",
        context=context,
    )

    assert build_calls == [math.inf, 0.9, 0.5, -math.inf]
    assert calculate_calls == build_calls
    assert oracle_calls == [
        (math.inf, True),
        (0.9, True),
        (0.5, True),
        (-math.inf, True),
    ]
    assert [record["selected_factorized_edge_count"] for record in records] == [
        0,
        0,
        2,
        3,
    ]
    assert records[0]["threshold"] == {"kind": "positive_infinity"}
    assert records[-1]["threshold"] == {"kind": "negative_infinity"}

    curve = official._derive_project_curve(records)
    assert curve["label"] == official.OFFICIAL_INTERPBENCH_CURVE_LABEL
    assert curve["retained_threshold_record_count"] == 4
    assert curve["deduplicated_integration_point_count"] == 3
    assert curve["auroc"] == pytest.approx(1.0)
    assert curve["average_precision"] == pytest.approx(1.0)
    assert "auprc" not in json.dumps(curve).lower()


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_score_rejects_whole_run(bad_value: float) -> None:
    with pytest.raises(ValueError, match="whole run.*nonfinite"):
        official._finite_score_values(
            torch.tensor([0.1, bad_value], dtype=torch.float32),
            expected_count=2,
        )


def _single_mask_patch_model(*, dtype: torch.dtype) -> SimpleNamespace:
    return SimpleNamespace(
        new_prune_scores=lambda *, init_val: {
            "mask": torch.full((1,), init_val, dtype=dtype)
        }
    )


@pytest.mark.parametrize("score", [0.0, -0.0, 0.5, -0.5])
def test_scores_round_trip_exactly_through_patch_mask_cells(score: float) -> None:
    prune_scores = official._scores_to_prune_scores(
        patch_model=_single_mask_patch_model(dtype=torch.float32),
        patch_identities=[{"patch_destination_module": "mask", "patch_idx": [0]}],
        scores=[score],
    )

    stored_score = float(prune_scores["mask"][0].item())
    assert stored_score == score
    if score == 0.0:
        assert math.copysign(1.0, stored_score) == math.copysign(1.0, score)


@pytest.mark.parametrize("score", [0.1, 1e40])
def test_patch_mask_rejects_rounding_and_overflow_before_threshold_sweep(
    score: float,
) -> None:
    with pytest.raises(
        ValueError, match="score.*(?:round-trip exactly|cannot be stored)"
    ):
        official._scores_to_prune_scores(
            patch_model=_single_mask_patch_model(dtype=torch.float32),
            patch_identities=[{"patch_destination_module": "mask", "patch_idx": [0]}],
            scores=[score],
        )


def test_patch_mask_rejects_aliased_storage_after_all_scores_are_written() -> None:
    shared_mask = torch.zeros((1,), dtype=torch.float32)
    patch_model = SimpleNamespace(
        new_prune_scores=lambda *, init_val: {
            "first": shared_mask,
            "second": shared_mask,
        }
    )

    with pytest.raises(ValueError, match="round-trip exactly"):
        official._scores_to_prune_scores(
            patch_model=patch_model,
            patch_identities=[
                {"patch_destination_module": "first", "patch_idx": [0]},
                {"patch_destination_module": "second", "patch_idx": [0]},
            ],
            scores=[0.25, 0.5],
        )


@pytest.mark.parametrize(
    ("observed", "message"),
    [
        ([{"edge_idx": 0}], "missing edges"),
        ([{"edge_idx": 0}, {"edge_idx": 1}, {"edge_idx": 2}], "extra edges"),
        ([{"edge_idx": 0}, {"edge_idx": 0}], "duplicate edges"),
        ([{"edge_idx": 1}, {"edge_idx": 0}], "permuted"),
        ([{"edge_idx": 0}, {"edge_idx": 9}], "fuzzy matching is forbidden"),
    ],
)
def test_exact_edge_identity_rejects_missing_extra_duplicate_permuted_and_fuzzy(
    observed: list[dict[str, int]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        official._require_exact_ordered_identities(
            expected=({"edge_idx": 0}, {"edge_idx": 1}),
            observed=observed,
            context="test identities",
        )


def test_raw_graph_and_structure_hash_mismatches_fail_closed() -> None:
    raw_graph = RawGraphArtifact(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        ground_truth_mask=torch.empty((0,), dtype=torch.float32),
        node_names=(),
        edge_records=(),
        num_nodes=0,
        num_edges=0,
    )
    raw_hash = raw_graph_artifact_hash(raw_graph)
    structure_hash = official._raw_graph_structure_hash(raw_graph)
    common = {
        "case_id": "3",
        "scores": torch.empty((0,), dtype=torch.float32),
        "ordered_edge_identities": (),
        "prediction_provenance": _prediction_provenance(),
    }
    with pytest.raises(ValueError, match="artifact hash"):
        official._validate_raw_graph_hashes(
            raw_graph=raw_graph,
            score_vector=official.OfficialInterpBenchScoreVector(
                **common,
                expected_raw_graph_hash="0" * 64,
                expected_structure_hash=structure_hash,
            ),
        )
    with pytest.raises(ValueError, match="structure hash"):
        official._validate_raw_graph_hashes(
            raw_graph=raw_graph,
            score_vector=official.OfficialInterpBenchScoreVector(
                **common,
                expected_raw_graph_hash=raw_hash,
                expected_structure_hash="0" * 64,
            ),
        )


def test_persisted_raw_graph_must_equal_in_memory_graph(tmp_path: Path) -> None:
    raw_graph = RawGraphArtifact(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        ground_truth_mask=torch.empty((0,), dtype=torch.float32),
        node_names=(),
        edge_records=(),
        num_nodes=0,
        num_edges=0,
    )
    payload = {
        "edge_index": raw_graph.edge_index,
        "ground_truth_mask": raw_graph.ground_truth_mask,
        "node_names": [],
        "edge_records": [],
        "num_nodes": 0,
        "num_edges": 0,
    }
    raw_graph_path = tmp_path / "raw_graph.pt"
    torch.save(payload, raw_graph_path)
    expected_hash = raw_graph_artifact_hash(raw_graph)
    official._require_persisted_raw_graph_matches(
        raw_graph_path=raw_graph_path,
        raw_graph=raw_graph,
        expected_raw_hash=expected_hash,
    )

    payload["ground_truth_mask"] = None
    torch.save(payload, raw_graph_path)
    with pytest.raises(ValueError, match="does not contain the evaluated raw graph"):
        official._require_persisted_raw_graph_matches(
            raw_graph_path=raw_graph_path,
            raw_graph=raw_graph,
            expected_raw_hash=expected_hash,
        )


def _source_checkout(commit: str = "a" * 40) -> dict[str, object]:
    return {
        "git": {
            "available": True,
            "commit": commit,
            "dirty": False,
            "worktree_scope": "whole_superproject",
            "untracked_files": "all",
            "submodule_status_available": True,
        },
        "source_tree_digest": {"sha256": "b" * 64},
        "official_interpbench_dependency_worktrees": {
            path: {
                "gitlink": gitlink,
                "checkout_commit": gitlink,
                "dirty": False,
                "initialized": True,
            }
            for path, gitlink in OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS.items()
        },
    }


def _config(tmp_path: Path) -> official.OfficialInterpBenchEvaluationConfig:
    return official.OfficialInterpBenchEvaluationConfig(
        output_path=tmp_path / "result.json",
        raw_graph_path=tmp_path / "graph.pt",
        model_cache_dir=tmp_path / "cache",
        source_checkout=_source_checkout(),
        expected_repository_sha="a" * 40,
    )


def test_workload_paths_inside_superproject_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(official, "get_repo_root", lambda: tmp_path)
    with pytest.raises(ValueError, match="outside the superproject"):
        official._require_workload_paths_outside_superproject(_config(tmp_path))


def test_unexpected_evaluator_source_and_interpbench_gitlink_fail_closed(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="Repository SHA"):
        official._validate_source_provenance(
            official.OfficialInterpBenchEvaluationConfig(
                **{**config.__dict__, "expected_repository_sha": "c" * 40}
            ),
            observed_source_checkout=config.source_checkout,
        )
    with pytest.raises(ValueError, match="InterpBench gitlink"):
        official._validate_source_provenance(
            official.OfficialInterpBenchEvaluationConfig(
                **{**config.__dict__, "expected_interpbench_gitlink": "d" * 40}
            ),
            observed_source_checkout=config.source_checkout,
        )


def test_declared_source_provenance_must_equal_observed_state(tmp_path: Path) -> None:
    config = _config(tmp_path)
    observed = _source_checkout()
    observed["source_tree_digest"] = {"sha256": "c" * 64}
    with pytest.raises(ValueError, match="does not equal the observed"):
        official._validate_source_provenance(
            config,
            observed_source_checkout=observed,
        )


def test_postflight_source_drift_fails_closed() -> None:
    preflight = _source_checkout()
    postflight = _source_checkout()
    postflight["source_tree_digest"] = {"sha256": "c" * 64}
    with pytest.raises(RuntimeError, match="changed during"):
        official._require_unchanged_source_checkout(
            preflight=preflight,
            postflight=postflight,
        )


def _model_provenance(case_id: str = "3") -> dict[str, object]:
    return {
        "declared_revision": OFFICIAL_INTERPBENCH_MODEL_REVISION,
        "resolved_revision": OFFICIAL_INTERPBENCH_MODEL_REVISION,
        "cache_policy": dict(OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY),
        "files": {
            role: {"sha256": digest, "size_bytes": 10}
            for role, digest in OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE[
                case_id
            ].items()
        },
    }


@pytest.mark.parametrize("role", ["model", "config"])
def test_model_and_config_hash_mismatches_fail_closed(role: str) -> None:
    provenance = _model_provenance()
    provenance["files"][role]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match=f"{role} hash"):
        official._validate_model_provenance(
            case_id="3",
            model_artifacts=provenance,
        )


def _prediction_provenance() -> dict[str, object]:
    return {
        "procedure_id": "component_observed",
        "checkpoint_sha256": "e" * 64,
        "checkpoint_schema_version": "1",
        "training_seed": 0,
    }


def _raw_identity(edge_idx: int) -> dict[str, object]:
    return {
        "edge_idx": edge_idx,
        "src_idx": edge_idx,
        "dst_idx": edge_idx + 1,
        "src_name": f"source_{edge_idx}",
        "dst_name": f"target_{edge_idx}",
        "src_module_name": f"source.module.{edge_idx}",
        "dst_module_name": f"target.module.{edge_idx}",
        "src_head_idx": None,
        "dst_head_idx": edge_idx,
        "seq_idx": None,
        "src_state_kind": "dense",
        "src_vocab_size": 0,
        "src_pos_size": 0,
    }


def _patch_identity(raw_identity: dict[str, object]) -> dict[str, object]:
    edge_idx = int(raw_identity["edge_idx"])
    return {
        **raw_identity,
        "edge_name": f"edge_{edge_idx}",
        "patch_destination_module": raw_identity["dst_module_name"],
        "patch_idx": [edge_idx],
        "source_global_index": edge_idx,
        "destination_min_source_index": 0,
        "source_layer": 0,
        "destination_layer": 1,
        "source_weight": None,
        "source_weight_head_dim": None,
        "destination_weight": None,
        "destination_weight_head_dim": None,
    }


def _canonical_artifact(tmp_path: Path) -> tuple[dict[str, object], Path]:
    raw_identities = [_raw_identity(0), _raw_identity(1)]
    scores = [0.9, 0.5]
    records = [
        {
            "threshold": {"kind": "positive_infinity"},
            "selected_factorized_edge_count": 0,
            "official_evaluation": official.serialize_official_circuit_eval_result(
                _result_for_threshold(math.inf)
            ),
        },
        {
            "threshold": {"kind": "finite", "value": 0.9},
            "selected_factorized_edge_count": 0,
            "official_evaluation": official.serialize_official_circuit_eval_result(
                _result_for_threshold(0.9)
            ),
        },
        {
            "threshold": {"kind": "finite", "value": 0.5},
            "selected_factorized_edge_count": 1,
            "official_evaluation": official.serialize_official_circuit_eval_result(
                _result_for_threshold(0.5)
            ),
        },
        {
            "threshold": {"kind": "negative_infinity"},
            "selected_factorized_edge_count": 2,
            "official_evaluation": official.serialize_official_circuit_eval_result(
                _result_for_threshold(-math.inf)
            ),
        },
    ]
    sidecar = {
        "schema_version": 1,
        "benchmark": "interpbench",
        "case_id": "3",
        "dtype": "torch.float32",
        "shape": [2],
        "raw_graph_hash": "1" * 64,
        "raw_graph_structure_hash": "2" * 64,
        "ordered_edge_identities": raw_identities,
        "scores": scores,
    }
    sidecar_path = tmp_path / "result.raw_scores.json"
    sidecar_bytes = json.dumps(sidecar, sort_keys=True).encode("utf-8")
    sidecar_path.write_bytes(sidecar_bytes)
    payload = {
        "schema_version": 1,
        "benchmark": "interpbench",
        "case_id": "3",
        "evaluation_spec_sha256": (
            official.OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256
        ),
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
            "captured_origins": {
                field_name: {
                    "dependency_worktree": dependency,
                    "source_path": f"{dependency}/{field_name}.py",
                }
                for field_name, dependency in (
                    official._STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS.items()
                )
            },
        },
        "provenance": {
            "repository_sha": "a" * 40,
            "source_tree_sha256": "b" * 64,
            "interpbench_gitlink": OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[
                "submodules/interpbench"
            ],
            "whole_superproject_clean": True,
            "model_artifacts": _model_provenance("3"),
            "raw_graph": {
                "artifact_file_sha256": "0" * 64,
                "content_sha256": "1" * 64,
                "structure_sha256": "2" * 64,
                "ordered_edge_identities": raw_identities,
            },
            "rebuilt_patchable_model": {
                "factorized": True,
                "separate_qkv": True,
                "use_pos_embed": True,
                "slice_output": "not_first_seq",
                "ordered_edge_and_patch_identities": [
                    _patch_identity(identity) for identity in raw_identities
                ],
            },
            "prediction": _prediction_provenance(),
        },
        "score_sidecar": {
            "schema_version": 1,
            "filename": sidecar_path.name,
            "sha256": hashlib.sha256(sidecar_bytes).hexdigest(),
            "score_count": 2,
        },
        "threshold_order": (
            "positive_infinity_then_descending_unique_scores_then_negative_infinity"
        ),
        "ties_grouped": True,
        "threshold_records": records,
        "curve": official._derive_project_curve(records),
    }
    return payload, tmp_path / "result.json"


def test_canonical_artifact_and_score_sidecar_are_accepted(tmp_path: Path) -> None:
    payload, artifact_path = _canonical_artifact(tmp_path)
    official.require_official_interpbench_evaluation_artifact(
        payload,
        artifact_path=artifact_path,
    )


def test_old_and_local_evaluator_schemas_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Old or unknown"):
        official.require_official_interpbench_evaluation_artifact(
            {"benchmark": "interpbench", "results": {}}
        )
    for evaluator_name in (
        "AUROCEvaluator",
        "DualEvaluator",
        "MIBAUROCEvaluator",
    ):
        payload, artifact_path = _canonical_artifact(tmp_path)
        payload["provenance"]["prediction"]["legacy_evaluator"] = evaluator_name
        with pytest.raises(ValueError, match="forbidden local evaluator"):
            official.require_official_interpbench_evaluation_artifact(
                payload,
                artifact_path=artifact_path,
            )


def test_score_sidecar_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    payload, artifact_path = _canonical_artifact(tmp_path)
    payload["score_sidecar"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="missing or mismatched"):
        official.require_official_interpbench_evaluation_artifact(
            payload,
            artifact_path=artifact_path,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda identity: identity.pop("schema_version"), "noncanonical"),
        (lambda identity: identity.__setitem__("legacy", True), "noncanonical"),
        (lambda identity: identity.__setitem__("schema_version", 0), "wrong.*schema"),
        (
            lambda identity: identity.__setitem__("schema_version", True),
            "wrong.*schema",
        ),
    ],
)
def test_score_sidecar_identity_rejects_old_missing_and_extra_schema_fields(
    tmp_path: Path,
    mutation,
    message: str,
) -> None:
    payload, artifact_path = _canonical_artifact(tmp_path)
    mutation(payload["score_sidecar"])

    with pytest.raises(ValueError, match=message):
        official.require_official_interpbench_evaluation_artifact(
            payload,
            artifact_path=artifact_path,
        )


@pytest.mark.parametrize("score_count", [2.0, True, -1])
def test_score_sidecar_identity_rejects_invalid_count_types_and_range(
    tmp_path: Path,
    score_count: object,
) -> None:
    payload, artifact_path = _canonical_artifact(tmp_path)
    payload["score_sidecar"]["score_count"] = score_count

    with pytest.raises(ValueError, match="invalid score-sidecar count"):
        official.require_official_interpbench_evaluation_artifact(
            payload,
            artifact_path=artifact_path,
        )


@pytest.mark.parametrize("forbidden_key", ["auprc", "AUPRC", "AuPrC"])
def test_auprc_name_is_rejected_case_insensitively(
    tmp_path: Path,
    forbidden_key: str,
) -> None:
    payload, artifact_path = _canonical_artifact(tmp_path)
    payload["provenance"]["prediction"][forbidden_key] = 0.5
    with pytest.raises(ValueError, match="forbidden local evaluator or metric"):
        official.require_official_interpbench_evaluation_artifact(
            payload,
            artifact_path=artifact_path,
        )


def test_official_qkv_promotion_collapses_to_attention_head(monkeypatch) -> None:
    _install_optional_pygraphviz_import_stub(monkeypatch)
    from circuits_benchmark.utils.circuit.circuit import Circuit
    from circuits_benchmark.utils.circuit.circuit_node import CircuitNode
    from circuits_benchmark.utils.circuit.prepare_circuit import (
        prepare_circuit_for_evaluation,
    )

    circuit = Circuit()
    source = CircuitNode("blocks.0.hook_mlp_out")
    for letter in "qkv":
        circuit.add_edge(
            source,
            CircuitNode(f"blocks.1.hook_{letter}_input", 2),
        )

    promoted = prepare_circuit_for_evaluation(circuit)

    assert set(promoted.edges) == {
        (
            source,
            CircuitNode("blocks.1.attn.hook_result", 2),
        )
    }


def test_distinct_qkv_thresholds_can_share_one_promoted_confusion_point(
    monkeypatch,
) -> None:
    _install_optional_pygraphviz_import_stub(monkeypatch)
    from circuits_benchmark.utils.circuit.circuit import Circuit
    from circuits_benchmark.utils.circuit.circuit_eval import calculate_fpr_and_tpr
    from circuits_benchmark.utils.circuit.circuit_node import CircuitNode

    writer = CircuitNode("blocks.0.hook_mlp_out")
    q0 = CircuitNode("blocks.1.hook_q_input", 0)
    k0 = CircuitNode("blocks.1.hook_k_input", 0)
    q1 = CircuitNode("blocks.1.hook_q_input", 1)

    def circuit_with(*targets: CircuitNode) -> Circuit:
        circuit = Circuit()
        for target in targets:
            circuit.add_edge(writer, target)
        return circuit

    full = circuit_with(q0, k0, q1)
    truth = circuit_with(q0)

    def build_circuit(_model, _scores, threshold, **_kwargs):
        if threshold >= 0.9:
            return circuit_with()
        if threshold == 0.8:
            return circuit_with(q0)
        if threshold == 0.7:
            return circuit_with(q0, k0)
        return full

    def calculate(hypothesis, true, universe, **kwargs):
        return calculate_fpr_and_tpr(
            hypothesis,
            true,
            universe,
            **kwargs,
        )

    def oracle(hypothesis, _model, _corr, _case, **kwargs):
        return calculate_fpr_and_tpr(
            hypothesis,
            kwargs["gt_circuit"],
            full,
            print_summary=kwargs["print_summary"],
        )

    api = SimpleNamespace(
        build_circuit=build_circuit,
        calculate_fpr_and_tpr=calculate,
        evaluate_hypothesis_circuit=oracle,
    )
    records = official._official_threshold_records(
        scores=[0.9, 0.8, 0.7],
        prune_scores={},
        patch_model=object(),
        api=api,
        gt_circuit=truth,
        full_circuit=full,
        context=official._OfficialEvaluationContext(
            case=object(),
            ll_model=object(),
            hl_ll_corr=object(),
            model_artifacts={},
        ),
    )

    assert records[2]["official_evaluation"] == records[3]["official_evaluation"]
    assert records[2]["selected_factorized_edge_count"] == 1
    assert records[3]["selected_factorized_edge_count"] == 2
    curve = official._derive_project_curve(records)
    assert curve["deduplicated_integration_point_count"] == 3


def test_official_confusion_partition_matches_nontrivial_promoted_case(
    monkeypatch,
) -> None:
    _install_optional_pygraphviz_import_stub(monkeypatch)
    from circuits_benchmark.utils.circuit import circuit_eval
    from circuits_benchmark.utils.circuit.circuit import Circuit
    from circuits_benchmark.utils.circuit.circuit_eval import calculate_fpr_and_tpr
    from circuits_benchmark.utils.circuit.circuit_node import CircuitNode

    writer_a = CircuitNode("blocks.0.hook_mlp_out")
    writer_b = CircuitNode("blocks.0.attn.hook_result", 0)
    writer_c = CircuitNode("blocks.0.attn.hook_result", 1)
    q0 = CircuitNode("blocks.1.hook_q_input", 0)
    q1 = CircuitNode("blocks.1.hook_q_input", 1)
    mlp_in = CircuitNode("blocks.1.hook_mlp_in")
    full = Circuit()
    for edge in (
        (writer_a, q0),
        (writer_a, q1),
        (writer_b, mlp_in),
        (writer_c, mlp_in),
    ):
        full.add_edge(*edge)
    truth = Circuit()
    truth.add_edge(writer_a, q0)
    truth.add_edge(writer_b, mlp_in)
    hypothesis = Circuit()
    hypothesis.add_edge(writer_a, q1)
    hypothesis.add_edge(writer_b, mlp_in)

    result = calculate_fpr_and_tpr(
        hypothesis,
        truth,
        full,
        print_summary=False,
    )
    serialized = official.serialize_official_circuit_eval_result(result)["edges"]

    use_pos_embed_calls: list[bool] = []
    monkeypatch.setattr(
        circuit_eval,
        "TLACDCCorrespondence",
        SimpleNamespace(
            setup_from_model=lambda _model, *, use_pos_embed: (
                use_pos_embed_calls.append(use_pos_embed),
                "full-correlation",
            )[1]
        ),
    )
    monkeypatch.setattr(
        circuit_eval,
        "build_from_acdc_correspondence",
        lambda correlation: (
            full
            if correlation == "full-correlation"
            else pytest.fail("unexpected full-circuit correlation")
        ),
    )
    oracle_result = circuit_eval.evaluate_hypothesis_circuit(
        hypothesis,
        SimpleNamespace(cfg=SimpleNamespace(n_heads=2)),
        object(),
        SimpleNamespace(get_name=lambda: "3"),
        gt_circuit=truth,
        use_embeddings=True,
        print_summary=False,
    )

    assert official.serialize_official_circuit_eval_result(oracle_result) == (
        official.serialize_official_circuit_eval_result(result)
    )
    assert use_pos_embed_calls == [True]

    assert serialized["true_positive_count"] == 1
    assert serialized["false_positive_count"] == 1
    assert serialized["false_negative_count"] == 1
    assert serialized["true_negative_count"] == 1
    assert serialized["tpr"] == pytest.approx(0.5)
    assert serialized["fpr"] == pytest.approx(0.5)
