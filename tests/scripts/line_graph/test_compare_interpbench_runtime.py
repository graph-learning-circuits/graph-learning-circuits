from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from mi.file_io import sha256_file
from scripts.line_graph import compare_interpbench_runtime as script


def _timing(total: float, *, split: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "total_s": total,
        "stages": {"prediction_s": total},
        "metadata": {"split": split},
    }


def _official_timing(total: float) -> dict[str, object]:
    return {
        "schema_version": 1,
        "total_s": total,
        "stages": {"official_runner_run_using_model_loader_s": total},
        "metadata": {
            "split": "test",
            "scope": "official_runner.run_using_model_loader",
            "synchronized_cuda": True,
        },
    }


def _empty_confusion_partition() -> dict[str, object]:
    payload: dict[str, object] = {"tpr": "N/A", "fpr": "N/A"}
    for field_name in (
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    ):
        payload[field_name] = []
        payload[f"{field_name}_count"] = 0
    return payload


def _clean_source_checkout() -> dict[str, object]:
    return {
        "git": {
            "available": True,
            "commit": "a" * 40,
            "branch": "feature/runtime-adapters",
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
            for path, gitlink in (
                script.OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS.items()
            )
        },
    }


def _contract_fields(*, support_example_count: int = 100) -> dict[str, object]:
    return {
        "evaluation_stage": "interpbench_paper_reported_eval",
        "split_aliases": {
            "val": "held_out_structural_test",
            "test": "held_out_structural_test",
        },
        "support_set_scope": "sampled_examples",
        "support_example_count": support_example_count,
        "support_chunking_semantics": "sampled_chunked_materialization",
        "benchmark_scope": "benchmark",
        "is_full_benchmark_eval": True,
        "is_partial_non_benchmark": False,
        "benchmark_case_ids": ["3", "4"],
        "requested_case_ids": ["3", "4"],
        "availability_dependent": False,
        "interpbench_eval_contract_name": "paper_16",
        "interpbench_eval_contract_version": 1,
        "interpbench_eval_contract_scope": "paper_reported",
        "interpbench_eval_contract_kind": "explicit_case_ids",
        "interpbench_eval_contract_case_ids": ["3", "4"],
        "interpbench_structural_holdout_case_ids": ["3", "4"],
    }


def _official_contract_fields() -> dict[str, object]:
    fields = _contract_fields()
    for key in (
        "support_set_scope",
        "support_example_count",
        "support_chunking_semantics",
    ):
        fields.pop(key)
    fields["split_aliases"] = {"test": "held_out_structural_test"}
    return fields


def _official_partial_contract_fields() -> dict[str, object]:
    fields = _official_contract_fields()
    fields["requested_case_ids"] = ["3"]
    fields["benchmark_scope"] = "partial_non_benchmark"
    fields["is_full_benchmark_eval"] = False
    fields["is_partial_non_benchmark"] = True
    return fields


def _official_config(*, example_count: int = 100) -> dict[str, object]:
    return {
        "example_count": example_count,
        "official_data_size": example_count,
        "seed": 42,
        "seed_scope": "official_runner_config_not_case_sampling",
        "device": "cuda:0",
        "runner_output_root": "/data/official/outputs",
        "model_cache_dir": "/data/official/model-cache",
        "threshold": 0.025,
        "integrated_grad_steps": 5,
        "sp_epochs": 300,
        "sp_learning_rate": 0.01,
        "sp_regularization": 1.0,
    }


def _official_environment() -> dict[str, object]:
    return {
        "schema_version": 1,
        "hostname": "gpu-node",
        "platform": "Linux-test",
        "python_version": "3.12.0",
        "torch_version": "2.5.1",
        "cuda_available": True,
        "cuda_device_count": 1,
        "cuda_version": "12.4",
        "cudnn_version": 90100,
        "requested_device": "cuda:0",
        "cuda_visible_devices": "0",
        "slurm_job_id": "123",
        "slurm_array_job_id": "",
        "slurm_array_task_id": "",
        "cache_env_keys_present": {},
        "cuda_devices": [
            {
                "index": 0,
                "name": "test-gpu",
                "total_memory_bytes": 48 * 1024**3,
                "major": 8,
                "minor": 9,
                "multi_processor_count": 100,
            }
        ],
    }


def _official_runtime_summaries(
    runtime_timings_by_method: dict[str, object],
    *,
    case_ids: list[str],
) -> dict[str, object]:
    return {
        method_id: script.summarize_runtime_timings(
            timings,
            case_ids=case_ids,
            split_names=["test"],
        )
        for method_id, timings in runtime_timings_by_method.items()
    }


def _model_artifacts(
    case_id: str,
    *,
    prematerialization_seconds: float = 0.25,
) -> dict[str, object]:
    hashes = script.OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE[case_id]
    return {
        "repository_id": script.OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
        "declared_revision": script.OFFICIAL_INTERPBENCH_MODEL_REVISION,
        "resolved_revision": script.OFFICIAL_INTERPBENCH_MODEL_REVISION,
        "hub_client_version": script.OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION,
        "cache_policy": dict(script.OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY),
        "prematerialization_seconds": prematerialization_seconds,
        "files": {
            role: {
                "filename": filename,
                "relative_path": f"{case_id}/{filename}",
                "sha256": hashes[role],
                "size_bytes": 1000 + index,
            }
            for index, (role, filename) in enumerate(
                script.OFFICIAL_INTERPBENCH_MODEL_FILES.items()
            )
        },
        "post_runner_hash_verification": True,
    }


def _official_case(method_id: str, case_id: str, seconds: float) -> dict[str, object]:
    runner_classes = {
        "eap": ("EAPRunner", "EAPConfig"),
        "eap_ig": ("EAPRunner", "EAPConfig"),
        "acdc": ("ACDCRunner", "ACDCConfig"),
        "subnetwork_probing_nodewise": ("SPRunner", "SPConfig"),
        "subnetwork_probing_edgewise": ("SPRunner", "SPConfig"),
    }
    labels = {
        "eap": "EAP",
        "eap_ig": "EAP-IG",
        "acdc": "ACDC",
        "subnetwork_probing_nodewise": "Subnetwork Probing (nodewise)",
        "subnetwork_probing_edgewise": "Subnetwork Probing (edgewise)",
    }
    runner_class, config_class = runner_classes[method_id]
    is_subnetwork_probing = method_id.startswith("subnetwork_probing_")
    sampling: dict[str, object] = {
        "official_data_size": 100,
        "runner_config_seed": 42,
        "case_sampling_seed_scope": "official_case_defaults",
    }
    if is_subnetwork_probing:
        observed_request = {
            "requested_max_samples": 120,
            "dataset_examples": 119,
            "input_examples": 119,
            "target_examples": 119,
        }
        sampling["observed_clean_request"] = dict(observed_request)
        sampling["observed_corrupted_request"] = dict(observed_request)
        sampling["observed_native_sp_slices"] = {
            "training_clean_examples": 100,
            "training_corrupted_examples": 100,
            "heldout_clean_examples": 19,
            "heldout_corrupted_examples": 19,
        }
    else:
        sampling["requested_clean_examples"] = 100
        sampling["requested_corrupted_examples"] = 100
    return {
        "schema_version": script.OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION,
        "method_id": method_id,
        "method_label": labels[method_id],
        "reported_variant": script.OFFICIAL_BASELINE_REPORTED_VARIANTS[method_id],
        "benchmark": "interpbench",
        "case_id": case_id,
        "official_runner": {
            "class": runner_class,
            "config_class": config_class,
            "model_loader_class": "InterpBenchModelLoader",
            "entrypoint": "run_using_model_loader",
            "variant_config": (
                {"edgewise": method_id == "subnetwork_probing_edgewise"}
                if is_subnetwork_probing
                else {}
            ),
        },
        "device": {
            "torch_device": "cuda:0",
            "cuda_device_name": "test-gpu",
        },
        "runtime": {
            "scope": "official_runner.run_using_model_loader",
            "synchronized_cuda": True,
            "seconds": seconds,
        },
        "output_root": f"/data/official/{method_id}/{case_id}",
        "model_artifacts": _model_artifacts(case_id),
        "sampling": sampling,
        "official_evaluation": {
            "nodes": _empty_confusion_partition(),
            "edges": _empty_confusion_partition(),
        },
    }


def _official_baseline_contract() -> dict[str, object]:
    return {
        "implementation": "submodules/interpbench",
        "entrypoint": "run_using_model_loader",
        "evaluation": "CircuitEvalResult",
        "reported_metrics": "official_discrete_circuit_confusion_sets",
        "runtime_scope": "official_runner.run_using_model_loader",
        "synchronized_cuda": True,
        "runtime_overlay_packages": {
            "torchtyping": "0.1.5",
            "typeguard": "2.13.3",
        },
        "model_repository": script.OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
        "model_revision": script.OFFICIAL_INTERPBENCH_MODEL_REVISION,
        "hub_client_version": script.OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION,
        "model_cache_policy": dict(script.OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY),
        "model_file_hashes": "pinned_paper_16_sha256",
        "dependency_gitlinks": {
            "submodules/acdc": "78560d76a2b70010f0d55be27828b190adbb5b81",
            "submodules/auto-circuit": "0b74956bbe472cf961deb8ae0ef574f725daca96",
            "submodules/iit": "ed44cbfa255b543bb2d4da3d193ae97c9715c4f7",
            "submodules/interpbench": "220791e4a9cd29957ed5edfa445e7c09152d7298",
            "submodules/tracr": "98f4910e3966805c83d80eb087c7a4e3328171c6",
        },
    }


def _spec(
    tmp_path: Path,
    *,
    filename: str,
    label: str,
    payload: dict[str, object],
) -> script.RuntimeArtifactSpec:
    path = tmp_path / filename
    path.write_text(json.dumps(payload), encoding="utf-8")
    return script.RuntimeArtifactSpec(path=path, label=label, payload=payload)


def _line_graph_spec(tmp_path: Path) -> script.RuntimeArtifactSpec:
    payload = {
        **_contract_fields(),
        "benchmark": "interpbench",
        "backend": "dagformer",
        "case_ids": ["3", "4"],
        "support_example_count": 100,
        "runtime_timings": {
            "3": {"val": _timing(2.0, split="val")},
            "4": {"val": _timing(3.0, split="val")},
        },
        "checkpoint_load_runtime_timing": _timing(1.0, split="checkpoint"),
    }
    return _spec(
        tmp_path,
        filename="line_graph.json",
        label="Circuit Learning",
        payload=payload,
    )


def _baseline_spec(tmp_path: Path) -> script.RuntimeArtifactSpec:
    runtime_timings_by_method = {
        "eap": {
            "3": {"test": _official_timing(4.0)},
            "4": {"test": _official_timing(6.0)},
        },
        "acdc": {
            "3": {"test": _official_timing(1.0)},
            "4": {"test": _official_timing(2.0)},
        },
    }
    payload = {
        "schema_version": 3,
        "artifact_kind": "official_interpbench_baseline_runtime",
        "official_runner_contract": _official_baseline_contract(),
        "benchmark": "interpbench",
        "methods": ["eap", "acdc"],
        "method_labels": {"eap": "EAP", "acdc": "ACDC"},
        "case_ids": ["3", "4"],
        "config": _official_config(),
        "environment": _official_environment(),
        "source_checkout": _clean_source_checkout(),
        "eval_contract": _official_contract_fields(),
        "cases": [
            _official_case("eap", "3", 4.0),
            _official_case("eap", "4", 6.0),
            _official_case("acdc", "3", 1.0),
            _official_case("acdc", "4", 2.0),
        ],
        "runtime_timings_by_method": runtime_timings_by_method,
        "runtime_summary_by_method": _official_runtime_summaries(
            runtime_timings_by_method,
            case_ids=["3", "4"],
        ),
    }
    return _spec(
        tmp_path,
        filename="baseline.json",
        label="baselines",
        payload=payload,
    )


def _subnetwork_baseline_spec(tmp_path: Path) -> script.RuntimeArtifactSpec:
    runtime_timings_by_method = {
        "subnetwork_probing_nodewise": {
            "3": {"test": _official_timing(4.0)},
        },
        "subnetwork_probing_edgewise": {
            "3": {"test": _official_timing(5.0)},
        },
    }
    payload = {
        "schema_version": 3,
        "artifact_kind": "official_interpbench_baseline_runtime",
        "official_runner_contract": _official_baseline_contract(),
        "benchmark": "interpbench",
        "methods": [
            "subnetwork_probing_nodewise",
            "subnetwork_probing_edgewise",
        ],
        "method_labels": {
            "subnetwork_probing_nodewise": "Subnetwork Probing (nodewise)",
            "subnetwork_probing_edgewise": "Subnetwork Probing (edgewise)",
        },
        "case_ids": ["3"],
        "config": _official_config(),
        "environment": _official_environment(),
        "source_checkout": _clean_source_checkout(),
        "eval_contract": _official_partial_contract_fields(),
        "cases": [
            _official_case("subnetwork_probing_nodewise", "3", 4.0),
            _official_case("subnetwork_probing_edgewise", "3", 5.0),
        ],
        "runtime_timings_by_method": runtime_timings_by_method,
        "runtime_summary_by_method": _official_runtime_summaries(
            runtime_timings_by_method,
            case_ids=["3"],
        ),
    }
    return _spec(
        tmp_path,
        filename="subnetwork.json",
        label="baseline",
        payload=payload,
    )


def _single_method_baseline_spec(
    tmp_path: Path,
    *,
    method_id: str,
) -> script.RuntimeArtifactSpec:
    combined = _baseline_spec(tmp_path)
    payload = combined.payload
    payload["methods"] = [method_id]
    payload["method_labels"] = {
        method_id: script.OFFICIAL_BASELINE_METHOD_LABELS[method_id]
    }
    payload["cases"] = [
        case for case in payload["cases"] if case["method_id"] == method_id
    ]
    payload["runtime_timings_by_method"] = {
        method_id: payload["runtime_timings_by_method"][method_id]
    }
    payload["runtime_summary_by_method"] = {
        method_id: payload["runtime_summary_by_method"][method_id]
    }
    return _spec(
        tmp_path,
        filename=f"{method_id}.json",
        label=method_id,
        payload=payload,
    )


def test_build_comparison_normalizes_line_graph_and_baseline_summaries(tmp_path):
    payload = script.build_comparison(
        line_graph_specs=[_line_graph_spec(tmp_path)],
        baseline_specs=[_baseline_spec(tmp_path)],
        reference_label="Circuit Learning",
    )

    assert payload["common_case_ids"] == ["3", "4"]
    entries = {entry["label"]: entry for entry in payload["entries"]}
    line_summary = entries["Circuit Learning"]["runtime_summary_on_common_cases"]
    eap_summary = entries["baselines:eap"]["runtime_summary_on_common_cases"]
    acdc_summary = entries["baselines:acdc"]["runtime_summary_on_common_cases"]
    assert payload["schema_version"] == 3
    assert entries["Circuit Learning"]["artifact"]["filename"] == "line_graph.json"
    assert entries["Circuit Learning"]["artifact"]["sha256"] == sha256_file(
        tmp_path / "line_graph.json"
    )
    assert "artifact_path" not in entries["Circuit Learning"]
    assert entries["baselines:eap"]["artifact"]["filename"] == "baseline.json"
    assert entries["baselines:eap"]["artifact"]["sha256"] == sha256_file(
        tmp_path / "baseline.json"
    )
    assert "artifact_path" not in entries["baselines:eap"]
    assert line_summary["evaluation_split_total_s"] == 5.0
    assert line_summary["checkpoint_load_total_s"] == 1.0
    assert line_summary["checkpoint_comparable_total_s"] == 6.0
    assert eap_summary["checkpoint_comparable_total_s"] == 10.0
    assert acdc_summary["checkpoint_comparable_total_s"] == 3.0
    assert entries["baselines:eap"]["reported_variant"] == "eap"
    assert entries["baselines:acdc"]["reported_variant"] == "acdc"
    eap_models = entries["baselines:eap"]["model_artifacts_by_case"]
    acdc_models = entries["baselines:acdc"]["model_artifacts_by_case"]
    assert eap_models == acdc_models
    assert eap_models["3"]["resolved_revision"] == (
        script.OFFICIAL_INTERPBENCH_MODEL_REVISION
    )
    assert eap_models["3"]["cache_policy"] == dict(
        script.OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY
    )
    assert eap_models["3"]["files"]["model"]["sha256"] == (
        script.OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE["3"]["model"]
    )
    assert eap_models["3"]["files"]["model"]["sha256"] != eap_models["4"][
        "files"
    ]["model"]["sha256"]
    assert "prematerialization_seconds" not in eap_models["3"]
    assert (
        payload["runtime_deltas_vs_reference"]["baselines:eap"][
            "checkpoint_comparable_total_s"
        ]["ratio_to_baseline"]
        == pytest.approx(10.0 / 6.0)
    )


def test_build_comparison_omits_source_local_timing_metadata(tmp_path):
    line_graph = _line_graph_spec(tmp_path)
    line_graph.payload["runtime_timings"]["3"]["val"]["metadata"]["source_path"] = (
        "/data/cluster/run/case3.json"
    )
    line_graph.payload["checkpoint_load_runtime_timing"]["metadata"]["checkpoint"] = (
        "C:\\runs\\checkpoint.pt"
    )
    baseline = _baseline_spec(tmp_path)

    payload = script.build_comparison(
        line_graph_specs=[line_graph],
        baseline_specs=[baseline],
        reference_label="Circuit Learning",
    )

    serialized = json.dumps(payload)
    assert "/data/cluster" not in serialized
    assert "C:\\\\runs" not in serialized
    assert "metadata" not in serialized


def test_build_comparison_rejects_absolute_path_strings_outside_timing_metadata():
    with pytest.raises(ValueError, match="absolute path-like string"):
        script._assert_path_free_payload(
            {"artifact": {"filename": "source:/data/cluster/result.json"}},
            context="$",
        )
    with pytest.raises(ValueError, match="absolute path-like string"):
        script._assert_path_free_payload(
            {"source:/project/run.json": "value"},
            context="$",
        )


def test_build_comparison_rejects_example_count_mismatch(tmp_path):
    baseline = _baseline_spec(tmp_path)
    payload = dict(baseline.payload)
    payload["config"] = _official_config(example_count=250)
    for case in payload["cases"]:
        case["sampling"]["official_data_size"] = 250
        case["sampling"]["requested_clean_examples"] = 250
        case["sampling"]["requested_corrupted_examples"] = 250
    mismatched = script.RuntimeArtifactSpec(
        path=baseline.path,
        label=baseline.label,
        payload=payload,
    )

    with pytest.raises(ValueError, match="same base example count"):
        script.build_comparison(
            line_graph_specs=[_line_graph_spec(tmp_path)],
            baseline_specs=[mismatched],
        )


def test_build_comparison_rejects_contract_mismatch(tmp_path):
    baseline = _baseline_spec(tmp_path)
    payload = dict(baseline.payload)
    payload["eval_contract"] = _official_contract_fields()
    payload["eval_contract"]["interpbench_eval_contract_version"] = 2
    payload["config"] = _official_config()
    mismatched = script.RuntimeArtifactSpec(
        path=baseline.path,
        label=baseline.label,
        payload=payload,
    )

    with pytest.raises(ValueError, match="same InterpBench eval contract"):
        script.build_comparison(
            line_graph_specs=[_line_graph_spec(tmp_path)],
            baseline_specs=[mismatched],
        )


def test_build_comparison_rejects_semantic_split_mismatch(tmp_path):
    baseline = _baseline_spec(tmp_path)
    payload = dict(baseline.payload)
    contract = _official_contract_fields()
    contract["split_aliases"] = {"test": "different_eval_split"}
    payload["eval_contract"] = contract
    mismatched = script.RuntimeArtifactSpec(
        path=baseline.path,
        label=baseline.label,
        payload=payload,
    )

    with pytest.raises(ValueError, match="same semantic split scope"):
        script.build_comparison(
            line_graph_specs=[_line_graph_spec(tmp_path)],
            baseline_specs=[mismatched],
        )


def test_build_comparison_rejects_partial_timing_coverage(tmp_path):
    baseline = _baseline_spec(tmp_path)
    payload = dict(baseline.payload)
    payload["runtime_timings_by_method"] = {
        "eap": {
            "3": {"test": _official_timing(4.0)},
        },
        "acdc": {
            "3": {"test": _official_timing(1.0)},
            "4": {"test": _official_timing(2.0)},
        },
    }
    partial = script.RuntimeArtifactSpec(
        path=baseline.path,
        label=baseline.label,
        payload=payload,
    )

    with pytest.raises(ValueError, match="missing timings"):
        script.build_comparison(
            line_graph_specs=[_line_graph_spec(tmp_path)],
            baseline_specs=[partial],
        )


def test_build_comparison_rejects_empty_case_intersection(tmp_path):
    line_graph = _line_graph_spec(tmp_path)
    payload = dict(line_graph.payload)
    payload["case_ids"] = ["99"]
    payload["runtime_timings"] = {
        "99": {"val": _timing(1.0, split="val")},
    }
    disjoint = script.RuntimeArtifactSpec(
        path=line_graph.path,
        label=line_graph.label,
        payload=payload,
    )

    with pytest.raises(ValueError, match="no common case IDs"):
        script.build_comparison(
            line_graph_specs=[disjoint],
            baseline_specs=[_baseline_spec(tmp_path)],
        )


def test_build_comparison_requires_model_identity_across_baseline_artifacts(tmp_path):
    eap = _single_method_baseline_spec(tmp_path, method_id="eap")
    acdc = _single_method_baseline_spec(tmp_path, method_id="acdc")
    acdc.payload["cases"][0]["model_artifacts"]["files"]["model"][
        "size_bytes"
    ] += 1

    with pytest.raises(
        ValueError,
        match="inconsistent pinned model artifacts across baseline entries",
    ):
        script.build_comparison(
            line_graph_specs=[_line_graph_spec(tmp_path)],
            baseline_specs=[eap, acdc],
        )


def test_baseline_entries_keep_distinct_subnetwork_probing_variant_identity(
    tmp_path,
):
    spec = _subnetwork_baseline_spec(tmp_path)
    payload = spec.payload

    entries = script._baseline_entries(spec)

    assert len(entries) == 2
    by_method = {entry["method_id"]: entry for entry in entries}
    nodewise = by_method["subnetwork_probing_nodewise"]
    edgewise = by_method["subnetwork_probing_edgewise"]
    assert nodewise["label"] == "baseline:subnetwork_probing_nodewise"
    assert edgewise["label"] == "baseline:subnetwork_probing_edgewise"
    assert nodewise["method_label"] == "Subnetwork Probing (nodewise)"
    assert edgewise["method_label"] == "Subnetwork Probing (edgewise)"
    assert nodewise["reported_variant"] == "nodewise"
    assert edgewise["reported_variant"] == "edgewise"
    assert nodewise["native_sampling_by_case"]["3"][
        "observed_native_sp_slices"
    ]["heldout_clean_examples"] == 19
    assert edgewise["native_sampling_by_case"]["3"][
        "observed_native_sp_slices"
    ]["heldout_clean_examples"] == 19

    payload["eval_contract"]["requested_case_ids"] = ["3", "4"]
    with pytest.raises(ValueError, match="inconsistent explicit InterpBench"):
        script._baseline_entries(spec)
    payload["eval_contract"]["requested_case_ids"] = ["3"]
    payload["eval_contract"]["benchmark_scope"] = "benchmark"
    payload["eval_contract"]["is_full_benchmark_eval"] = True
    payload["eval_contract"]["is_partial_non_benchmark"] = False
    with pytest.raises(ValueError, match="inconsistent InterpBench benchmark coverage"):
        script._baseline_entries(spec)


def test_baseline_entries_allow_full_coverage_of_a_nondefault_partial_contract(
    tmp_path,
):
    spec = _baseline_spec(tmp_path)
    contract = spec.payload["eval_contract"]
    contract["interpbench_eval_contract_name"] = "nondefault_contract"
    contract["benchmark_scope"] = "partial_non_benchmark"
    contract["is_full_benchmark_eval"] = False
    contract["is_partial_non_benchmark"] = True

    entries = script._baseline_entries(spec)

    assert len(entries) == 2


def test_baseline_entries_reject_retired_locally_scored_artifacts(tmp_path):
    payload = {
        "schema_version": 1,
        "benchmark": "interpbench",
        "methods": ["eap"],
        "case_ids": ["3"],
        "config": {"example_count": 100},
        "eval_contract": _contract_fields(),
        "runtime_timings_by_method": {
            "eap": {"3": {"test": _timing(4.0, split="test")}},
        },
        "cases": [{"method_id": "eap", "metrics": {"auroc": 0.9}}],
    }
    spec = _spec(tmp_path, filename="retired.json", label="retired", payload=payload)

    with pytest.raises(ValueError, match="official InterpBench runner pipeline"):
        script._baseline_entries(spec)


def test_baseline_entries_require_exact_runner_and_case_grid(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["official_runner"]["class"] = "LocalEAPRunner"
    with pytest.raises(ValueError, match="incorrect official runner provenance"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"].append(_official_case("eap", "3", 4.0))
    with pytest.raises(ValueError, match="exactly one official result"):
        script._baseline_entries(spec)

    spec = _subnetwork_baseline_spec(tmp_path)
    spec.payload["cases"][0]["official_runner"]["variant_config"] = {
        "edgewise": True
    }
    with pytest.raises(ValueError, match="incorrect official runner provenance"):
        script._baseline_entries(spec)


def test_baseline_entries_require_typed_grid_and_canonical_labels(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload["methods"] = "eap,acdc"
    with pytest.raises(ValueError, match="invalid method/case grid"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["case_ids"] = [3, "4"]
    with pytest.raises(ValueError, match="invalid method/case grid"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["method_labels"]["eap"] = "Local EAP"
    with pytest.raises(ValueError, match="noncanonical official method labels"):
        script._baseline_entries(spec)


def test_baseline_entries_require_complete_top_level_config_and_summary(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload.pop("environment")
    with pytest.raises(ValueError, match="canonical top-level official artifact"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["config"].pop("sp_epochs")
    with pytest.raises(ValueError, match="malformed official config"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload.pop("runtime_summary_by_method")
    with pytest.raises(ValueError, match="canonical top-level official artifact"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["runtime_summary_by_method"]["eap"][
        "evaluation_split_total_s"
    ] = 99.0
    with pytest.raises(ValueError, match="inconsistent runtime summary"):
        script._baseline_entries(spec)


def test_baseline_entries_require_canonical_case_identity_and_output(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0].pop("schema_version")
    with pytest.raises(ValueError, match="noncanonical official result identity"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["method_label"] = "Local EAP"
    with pytest.raises(ValueError, match="noncanonical official result identity"):
        script._baseline_entries(spec)

    spec = _subnetwork_baseline_spec(tmp_path)
    spec.payload["cases"][0]["reported_variant"] = "edgewise"
    with pytest.raises(ValueError, match="noncanonical official result identity"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0].pop("output_root")
    with pytest.raises(ValueError, match="runner output identity"):
        script._baseline_entries(spec)


def test_baseline_entries_reject_local_support_contract_claims(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload["eval_contract"]["support_set_scope"] = "sampled_examples"
    with pytest.raises(ValueError, match="falsely claims local Circuit Learning"):
        script._baseline_entries(spec)


def test_baseline_entries_require_pins_and_clean_source_provenance(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload["official_runner_contract"]["dependency_gitlinks"][
        "submodules/iit"
    ] = "0" * 40
    with pytest.raises(ValueError, match="dependency gitlinks"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["official_runner_contract"]["runtime_overlay_packages"][
        "typeguard"
    ] = "4.5.1"
    with pytest.raises(ValueError, match="runtime dependency overlay"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["source_checkout"]["git"]["dirty"] = True
    with pytest.raises(ValueError, match="clean source-checkout provenance"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["source_checkout"]["git"]["worktree_scope"] = "path_scoped"
    with pytest.raises(ValueError, match="clean source-checkout provenance"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["source_checkout"]["git"]["untracked_files"] = "normal"
    with pytest.raises(ValueError, match="clean source-checkout provenance"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["source_checkout"]["official_interpbench_dependency_worktrees"][
        "submodules/iit"
    ]["initialized"] = False
    with pytest.raises(ValueError, match="dependency worktree 'submodules/iit'"):
        script._baseline_entries(spec)


def test_baseline_entries_require_pinned_model_and_cache_provenance(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload["official_runner_contract"]["model_revision"] = "main"
    with pytest.raises(ValueError, match="pinned model revision"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["official_runner_contract"]["model_cache_policy"][
        "timed_hub_access"
    ] = "network_allowed"
    with pytest.raises(ValueError, match="pinned model revision"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["model_artifacts"]["resolved_revision"] = "main"
    with pytest.raises(ValueError, match="unpinned model provenance"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["model_artifacts"]["cache_policy"][
        "network_access_during_timed_call"
    ] = True
    with pytest.raises(ValueError, match="unpinned model provenance"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["model_artifacts"]["files"]["model"][
        "sha256"
    ] = "0" * 64
    with pytest.raises(ValueError, match="incorrect model file provenance"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["model_artifacts"][
        "post_runner_hash_verification"
    ] = False
    with pytest.raises(ValueError, match="unpinned model provenance"):
        script._baseline_entries(spec)


def test_baseline_entries_require_model_identity_across_methods(tmp_path):
    spec = _baseline_spec(tmp_path)
    acdc_case_three = next(
        case
        for case in spec.payload["cases"]
        if case["method_id"] == "acdc" and case["case_id"] == "3"
    )
    acdc_case_three["model_artifacts"]["files"]["model"]["size_bytes"] += 1

    with pytest.raises(ValueError, match="inconsistent model artifacts across methods"):
        script._baseline_entries(spec)


def test_baseline_entries_require_complete_native_result_data(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["sampling"] = {}
    with pytest.raises(ValueError, match="malformed native sampling fields"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["official_evaluation"]["nodes"] = {}
    with pytest.raises(ValueError, match="nodes confusion-partition fields"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["official_evaluation"]["edges"]["tpr"] = 1.5
    with pytest.raises(ValueError, match="edges.tpr"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    nodes = spec.payload["cases"][0]["official_evaluation"]["nodes"]
    nodes["true_positive"] = [{"name": "node-without-index"}]
    nodes["true_positive_count"] = 1
    with pytest.raises(ValueError, match="malformed node item"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    edges = spec.payload["cases"][0]["official_evaluation"]["edges"]
    edges["false_positive"] = [{"source": {"name": "a", "index": 0}}]
    edges["false_positive_count"] = 1
    with pytest.raises(ValueError, match="malformed edge item"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    spec.payload["methods"] = ["subnetwork_probing_nodewise"]
    spec.payload["method_labels"] = {
        "subnetwork_probing_nodewise": "Subnetwork Probing (nodewise)"
    }
    spec.payload["config"]["example_count"] = 4
    spec.payload["config"]["official_data_size"] = 4
    with pytest.raises(ValueError, match="too few examples"):
        script._baseline_entries(spec)


def test_baseline_entries_require_observed_subnetwork_probing_counts(tmp_path):
    spec = _subnetwork_baseline_spec(tmp_path)
    sampling = spec.payload["cases"][0]["sampling"]
    assert sampling["observed_clean_request"]["requested_max_samples"] == 120
    assert sampling["observed_clean_request"]["dataset_examples"] == 119
    assert sampling["observed_native_sp_slices"]["heldout_clean_examples"] == 19
    script._baseline_entries(spec)

    spec = _subnetwork_baseline_spec(tmp_path)
    sampling = spec.payload["cases"][0]["sampling"]
    sampling.pop("observed_clean_request")
    sampling.pop("observed_corrupted_request")
    sampling.pop("observed_native_sp_slices")
    sampling["native_sp_sampling"] = {
        "total_multiplier": 1.2,
        "training_examples_per_dataset": 100,
        "heldout_examples_per_dataset": 20,
    }
    with pytest.raises(ValueError, match="malformed native sampling fields"):
        script._baseline_entries(spec)

    spec = _subnetwork_baseline_spec(tmp_path)
    spec.payload["cases"][0]["sampling"]["observed_clean_request"][
        "requested_max_samples"
    ] = 119
    with pytest.raises(ValueError, match="observed clean sampling metadata"):
        script._baseline_entries(spec)

    spec = _subnetwork_baseline_spec(tmp_path)
    spec.payload["cases"][0]["sampling"]["observed_clean_request"][
        "dataset_examples"
    ] = 120
    with pytest.raises(ValueError, match="observed clean dataset cardinalities"):
        script._baseline_entries(spec)

    spec = _subnetwork_baseline_spec(tmp_path)
    spec.payload["cases"][0]["sampling"]["observed_native_sp_slices"][
        "heldout_clean_examples"
    ] = 20
    with pytest.raises(ValueError, match="observed slice metadata"):
        script._baseline_entries(spec)


def test_baseline_entries_require_disjoint_confusion_sets_and_exact_rates(tmp_path):
    node = {"name": "node", "index": 0}

    spec = _baseline_spec(tmp_path)
    nodes = spec.payload["cases"][0]["official_evaluation"]["nodes"]
    nodes["true_positive"] = [node, node]
    nodes["true_positive_count"] = 2
    nodes["tpr"] = 1.0
    with pytest.raises(ValueError, match="duplicate items"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    nodes = spec.payload["cases"][0]["official_evaluation"]["nodes"]
    nodes["true_positive"] = [node]
    nodes["true_positive_count"] = 1
    nodes["false_positive"] = [node]
    nodes["false_positive_count"] = 1
    nodes["tpr"] = 1.0
    nodes["fpr"] = 1.0
    with pytest.raises(ValueError, match="overlapping nodes confusion sets"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    nodes = spec.payload["cases"][0]["official_evaluation"]["nodes"]
    nodes["false_negative"] = [node]
    nodes["false_negative_count"] = 1
    nodes["tpr"] = 1.0
    with pytest.raises(ValueError, match="inconsistent nodes.tpr"):
        script._baseline_entries(spec)


def test_baseline_entries_require_exact_official_timing_envelope(tmp_path):
    spec = _baseline_spec(tmp_path)
    timing = spec.payload["runtime_timings_by_method"]["eap"]["3"]["test"]
    timing.pop("schema_version")
    with pytest.raises(ValueError, match="malformed official timing envelope"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    timing = spec.payload["runtime_timings_by_method"]["eap"]["3"]["test"]
    timing["stages"]["local_postprocessing_s"] = 0.0
    with pytest.raises(ValueError, match="unexpected official timing stages"):
        script._baseline_entries(spec)

    spec = _baseline_spec(tmp_path)
    case_timings = spec.payload["runtime_timings_by_method"]["eap"]["3"]
    case_timings["val"] = _official_timing(4.0)
    with pytest.raises(ValueError, match="exactly the official test timing"):
        script._baseline_entries(spec)


def test_baseline_entries_cross_check_case_and_summary_runtime(tmp_path):
    spec = _baseline_spec(tmp_path)
    spec.payload["cases"][0]["runtime"]["seconds"] = 99.0
    with pytest.raises(ValueError, match="inconsistent official runtime values"):
        script._baseline_entries(spec)


def test_line_graph_entry_recovers_runtime_timings_from_merged_case_inputs(tmp_path):
    case_path = tmp_path / "case3.json"
    case_path.write_text(
        json.dumps(
            {
                "runtime_timings": {
                    "3": {"val": _timing(2.0, split="val")},
                }
            }
        ),
        encoding="utf-8",
    )
    merged_payload = {
        **_contract_fields(),
        "benchmark": "interpbench",
        "backend": "dagformer",
        "case_ids": ["3"],
        "support_example_count": 100,
        "case_eval_input_paths": {"3": str(case_path)},
    }
    spec = _spec(
        tmp_path,
        filename="merged.json",
        label="Circuit Learning",
        payload=merged_payload,
    )

    entry = script._line_graph_entry(spec)

    assert entry["runtime_timings"]["3"]["val"]["total_s"] == 2.0
    assert entry["artifact"]["filename"] == "merged.json"
    assert entry["artifact"]["sha256"] == sha256_file(tmp_path / "merged.json")
    assert entry["artifact"]["recovered_runtime_sources"] == [
        {
            "case_id": "3",
            "filename": "case3.json",
            "sha256": sha256_file(case_path),
        }
    ]


def test_line_graph_entry_recovers_runtime_timings_from_relocated_archive(tmp_path):
    case_path = tmp_path / "_cases" / "seed0" / "case3.json"
    case_path.parent.mkdir(parents=True)
    case_path.write_text(
        json.dumps(
            {
                "runtime_timings": {
                    "3": {"val": _timing(2.0, split="val")},
                }
            }
        ),
        encoding="utf-8",
    )
    merged_payload = {
        **_contract_fields(),
        "benchmark": "interpbench",
        "backend": "dagformer",
        "case_ids": ["3"],
        "support_example_count": 100,
        "case_eval_input_paths": {
            "3": "/data/original/output/seed0/case3.json",
        },
    }
    spec = _spec(
        tmp_path,
        filename="merged.json",
        label="Circuit Learning",
        payload=merged_payload,
    )

    entry = script._line_graph_entry(spec)

    assert entry["runtime_timings"]["3"]["val"]["total_s"] == 2.0
    assert entry["artifact"]["recovered_runtime_sources"] == [
        {
            "case_id": "3",
            "filename": "case3.json",
            "sha256": sha256_file(case_path),
        }
    ]


def test_line_graph_entry_prefers_archive_local_relocated_runtime_source(tmp_path):
    live_root = tmp_path / "live"
    archive_root = tmp_path / "archive"
    live_path = live_root / "seed0" / "case3.json"
    archive_path = archive_root / "_cases" / "seed0" / "case3.json"
    live_path.parent.mkdir(parents=True)
    archive_path.parent.mkdir(parents=True)
    live_path.write_text(
        json.dumps(
            {
                "runtime_timings": {
                    "3": {"val": _timing(99.0, split="val")},
                }
            }
        ),
        encoding="utf-8",
    )
    archive_path.write_text(
        json.dumps(
            {
                "runtime_timings": {
                    "3": {"val": _timing(2.0, split="val")},
                }
            }
        ),
        encoding="utf-8",
    )
    merged_payload = {
        **_contract_fields(),
        "benchmark": "interpbench",
        "backend": "dagformer",
        "case_ids": ["3"],
        "support_example_count": 100,
        "case_eval_input_paths": {"3": str(live_path.resolve())},
    }
    spec = _spec(
        archive_root,
        filename="merged.json",
        label="Circuit Learning",
        payload=merged_payload,
    )

    entry = script._line_graph_entry(spec)

    assert entry["runtime_timings"]["3"]["val"]["total_s"] == 2.0
    assert entry["artifact"]["recovered_runtime_sources"] == [
        {
            "case_id": "3",
            "filename": "case3.json",
            "sha256": sha256_file(archive_path),
        }
    ]


def test_artifact_reference_requires_existing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing file"):
        script._artifact_reference(tmp_path / "missing.json")


def test_cli_help_loads_without_benchmark_adapter_cycle():
    result = subprocess.run(
        [sys.executable, str(Path(script.__file__)), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    # A usage line naming this script is the whole signal: argparse only reaches its
    # help formatter once every module the script imports at load time has resolved.
    # The description below it is prose, and argparse reflows it to the terminal width,
    # so pinning its wording breaks on a rewording and on a change of width, neither of
    # which is the import cycle this test is about.
    assert f"usage: {Path(script.__file__).name}" in result.stdout


def test_script_import_does_not_load_benchmark_adapters():
    repo_root = Path(script.__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(repo_root / "src"),
            str(repo_root),
            env.get("PYTHONPATH", ""),
        ]
    )
    code = """
import importlib.abc
import sys

blocked = {
    "mi.data",
    "mi.evaluation.official_interpbench_baselines",
    "mi.data.interpbench_training_labels",
    "mi.evaluation.mib_methods",
}


class BlockBenchmarkAdapters(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in blocked or any(
            fullname.startswith(f"{module}.") for module in blocked
        ):
            raise AssertionError(f"blocked import: {fullname}")
        return None


sys.meta_path.insert(0, BlockBenchmarkAdapters())
import scripts.line_graph.compare_interpbench_runtime
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        cwd=repo_root,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_render_markdown_includes_speedup_table(tmp_path):
    payload = script.build_comparison(
        line_graph_specs=[_line_graph_spec(tmp_path)],
        baseline_specs=[_baseline_spec(tmp_path)],
        reference_label="Circuit Learning",
    )

    markdown = script.render_markdown(payload)

    assert "# InterpBench Runtime Comparison" in markdown
    assert "Circuit Learning" in markdown
    assert "baselines:eap" in markdown
    assert "Speedup vs Reference" in markdown
    assert "0.600" in markdown
