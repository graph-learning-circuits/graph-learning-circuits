from __future__ import annotations

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mi.evaluation import official_source_checkout
from mi.evaluation.official_interpbench_baselines import (
    OfficialInterpBenchBaselineResult,
)
from scripts.line_graph import evaluate_interpbench_baseline_runtime as script
from scripts.line_graph import compare_interpbench_runtime as comparison


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Official InterpBench baseline entrypoint tests require a GPU allocation.",
)


def _resolution() -> SimpleNamespace:
    return SimpleNamespace(
        name="paper_16",
        case_ids=("3",),
        metadata_fields=lambda **kwargs: {
            "evaluation_stage": "interpbench_paper_reported_eval",
            "interpbench_eval_contract_name": "paper_16",
            "interpbench_eval_contract_version": 1,
            "interpbench_eval_contract_scope": "paper_reported",
            "interpbench_eval_contract_kind": "explicit_case_ids",
            "interpbench_eval_contract_case_ids": ["3"],
            "interpbench_structural_holdout_case_ids": ["3"],
            "benchmark_case_ids": ["3"],
            "requested_case_ids": ["3"],
            "availability_dependent": False,
            "support_set_scope": "sampled_examples",
            "support_example_count": kwargs["eval_example_count"],
            "support_chunking_semantics": "sampled_chunked_materialization",
            "benchmark_scope": "benchmark",
            "is_full_benchmark_eval": True,
            "is_partial_non_benchmark": False,
            "split_aliases": {kwargs["split_name"]: "held_out_structural_test"},
        },
    )


def _config(
    tmp_path: Path,
    methods: tuple[str, ...] = ("eap",),
) -> script.InterpBenchBaselineRuntimeConfig:
    return script.InterpBenchBaselineRuntimeConfig(
        methods=methods,
        case_ids=("3",),
        eval_contract="paper_16",
        data_size=10,
        seed=42,
        device="cuda:0",
        runner_output_root=tmp_path / "runner-output",
        model_cache_dir=tmp_path / "model-cache",
        threshold=0.025,
        integrated_grad_steps=7,
        sp_epochs=19,
        sp_learning_rate=0.02,
        sp_regularization=0.5,
    )


def _model_artifacts(case_id: str = "3") -> dict[str, object]:
    expected_hashes = script.OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE[case_id]
    return {
        "repository_id": script.OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
        "declared_revision": script.OFFICIAL_INTERPBENCH_MODEL_REVISION,
        "resolved_revision": script.OFFICIAL_INTERPBENCH_MODEL_REVISION,
        "hub_client_version": script.OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION,
        "cache_policy": dict(script.OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY),
        "prematerialization_seconds": 0.25,
        "files": {
            role: {
                "filename": filename,
                "relative_path": f"{case_id}/{filename}",
                "sha256": expected_hashes[role],
                "size_bytes": 100 + index,
            }
            for index, (role, filename) in enumerate(
                script.OFFICIAL_INTERPBENCH_MODEL_FILES.items()
            )
        },
        "post_runner_hash_verification": True,
    }


def _result(
    method_id: str = "eap",
    seconds: float = 2.5,
) -> OfficialInterpBenchBaselineResult:
    labels = {
        "eap": "EAP",
        "eap_ig": "EAP-IG",
        "acdc": "ACDC",
        "subnetwork_probing_nodewise": "Subnetwork Probing (nodewise)",
        "subnetwork_probing_edgewise": "Subnetwork Probing (edgewise)",
    }
    runner_classes = {
        "eap": ("EAPRunner", "EAPConfig"),
        "eap_ig": ("EAPRunner", "EAPConfig"),
        "acdc": ("ACDCRunner", "ACDCConfig"),
        "subnetwork_probing_nodewise": ("SPRunner", "SPConfig"),
        "subnetwork_probing_edgewise": ("SPRunner", "SPConfig"),
    }
    runner_class, config_class = runner_classes[method_id]
    partition: dict[str, object] = {"tpr": "N/A", "fpr": "N/A"}
    for field_name in (
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    ):
        partition[field_name] = []
        partition[f"{field_name}_count"] = 0
    sampling: dict[str, object] = {
        "official_data_size": 10,
        "runner_config_seed": 42,
        "case_sampling_seed_scope": "official_case_defaults",
    }
    if method_id.startswith("subnetwork_probing_"):
        observed_request = {
            "requested_max_samples": 12,
            "dataset_examples": 11,
            "input_examples": 11,
            "target_examples": 11,
        }
        sampling.update(
            observed_clean_request=dict(observed_request),
            observed_corrupted_request=dict(observed_request),
            observed_native_sp_slices={
                "training_clean_examples": 10,
                "training_corrupted_examples": 10,
                "heldout_clean_examples": 1,
                "heldout_corrupted_examples": 1,
            },
        )
    else:
        sampling.update(
            requested_clean_examples=10,
            requested_corrupted_examples=10,
        )
    return OfficialInterpBenchBaselineResult(
        method_id=method_id,
        method_label=labels[method_id],
        reported_variant=script.OFFICIAL_BASELINE_REPORTED_VARIANTS[method_id],
        case_id="3",
        runner_class=runner_class,
        runner_config_class=config_class,
        model_loader_class="InterpBenchModelLoader",
        output_root=f"/data/official/{method_id}/3",
        device="cuda:0",
        cuda_device_name=torch.cuda.get_device_name(0),
        runtime_seconds=seconds,
        model_artifacts=_model_artifacts(),
        sampling=sampling,
        official_evaluation={"nodes": dict(partition), "edges": dict(partition)},
    )


def _source_checkout() -> dict[str, object]:
    return {
        "git": {
            "available": True,
            "commit": "a" * 40,
            "branch": "feature/runtime-adapters",
            "dirty": False,
            "submodule_status_available": True,
            "status_porcelain_sha256": "0" * 64,
            "worktree_scope": "whole_superproject",
            "untracked_files": "all",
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


def test_normalize_methods_accepts_only_official_method_ids() -> None:
    assert script.normalize_methods("eap,eap_ig,eap") == ("eap", "eap_ig")
    assert script.normalize_methods(
        "subnetwork_probing_nodewise,subnetwork_probing_edgewise"
    ) == ("subnetwork_probing_nodewise", "subnetwork_probing_edgewise")
    for retired_method_id in ("local_eap", "subnetwork_probing"):
        with pytest.raises(ValueError, match="Unsupported official baseline method"):
            script.normalize_methods(retired_method_id)


@pytest.mark.parametrize(
    "method_id",
    [
        "eap_ig",
        "subnetwork_probing_nodewise",
        "subnetwork_probing_edgewise",
    ],
)
def test_run_baseline_case_delegates_distinct_method_to_official_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method_id: str,
) -> None:
    fake_case = SimpleNamespace(get_name=lambda: "3")
    captured: dict[str, object] = {}
    expected = _result(method_id)
    monkeypatch.setattr(
        script,
        "load_interpbench_benchmark_case",
        lambda case_id: fake_case,
    )

    def fake_run(*, case, config):
        captured.update(case=case, config=config)
        return expected

    monkeypatch.setattr(script, "run_official_interpbench_baseline", fake_run)
    result = script.run_baseline_case(
        method_id=method_id,
        case_id="3",
        config=_config(tmp_path, (method_id,)),
    )

    assert result is expected
    assert captured["case"] is fake_case
    official_config = captured["config"]
    assert official_config.method_id == method_id
    assert official_config.output_root == (
        tmp_path / "runner-output" / method_id / "3"
    )
    assert official_config.device == "cuda:0"
    assert official_config.integrated_grad_steps == 7
    assert not hasattr(official_config, "sp_edgewise")


def test_build_payload_preserves_only_official_evaluation_and_runtime(
    tmp_path: Path,
) -> None:
    payload = script.build_payload(
        config=_config(tmp_path),
        eval_resolution=_resolution(),
        results=[_result()],
        source_checkout=_source_checkout(),
    )

    assert payload["schema_version"] == 3
    assert payload["artifact_kind"] == "official_interpbench_baseline_runtime"
    assert payload["official_runner_contract"] == script.OFFICIAL_RUNNER_CONTRACT
    assert payload["config"]["seed_scope"] == (
        "official_runner_config_not_case_sampling"
    )
    assert "sp_edgewise" not in payload["config"]
    assert not {
        "support_set_scope",
        "support_example_count",
        "support_chunking_semantics",
    }.intersection(payload["eval_contract"])
    case = payload["cases"][0]
    assert case["reported_variant"] == "eap"
    assert case["official_runner"]["entrypoint"] == "run_using_model_loader"
    assert case["official_runner"]["variant_config"] == {}
    assert case["model_artifacts"] == _model_artifacts()
    assert "metrics" not in case
    assert "edge_scores" not in case
    timing = payload["runtime_timings_by_method"]["eap"]["3"]["test"]
    assert timing["total_s"] == 2.5
    assert timing["stages"] == {"official_runner_run_using_model_loader_s": 2.5}


def test_build_payload_reports_distinct_subnetwork_probing_variants(
    tmp_path: Path,
) -> None:
    methods = (
        "subnetwork_probing_nodewise",
        "subnetwork_probing_edgewise",
    )
    payload = script.build_payload(
        config=_config(tmp_path, methods),
        eval_resolution=_resolution(),
        results=[_result(method_id) for method_id in methods],
        source_checkout=_source_checkout(),
    )

    assert payload["methods"] == list(methods)
    assert payload["method_labels"] == {
        "subnetwork_probing_nodewise": "Subnetwork Probing (nodewise)",
        "subnetwork_probing_edgewise": "Subnetwork Probing (edgewise)",
    }
    cases_by_method = {case["method_id"]: case for case in payload["cases"]}
    assert cases_by_method["subnetwork_probing_nodewise"]["reported_variant"] == (
        "nodewise"
    )
    assert cases_by_method["subnetwork_probing_nodewise"]["official_runner"][
        "variant_config"
    ] == {"edgewise": False}
    assert cases_by_method["subnetwork_probing_edgewise"]["reported_variant"] == (
        "edgewise"
    )
    assert cases_by_method["subnetwork_probing_edgewise"]["official_runner"][
        "variant_config"
    ] == {"edgewise": True}

    artifact_path = tmp_path / "official-sp-runtime.json"
    artifact_path.write_text(json.dumps(payload), encoding="utf-8")
    entries = comparison._baseline_entries(
        comparison.RuntimeArtifactSpec(
            path=artifact_path,
            label="official",
            payload=payload,
        )
    )
    entries_by_method = {entry["method_id"]: entry for entry in entries}
    assert entries_by_method["subnetwork_probing_nodewise"][
        "reported_variant"
    ] == "nodewise"
    assert entries_by_method["subnetwork_probing_edgewise"][
        "reported_variant"
    ] == "edgewise"
    for entry in entries:
        assert entry["native_sampling_by_case"]["3"][
            "observed_native_sp_slices"
        ] == {
            "training_clean_examples": 10,
            "training_corrupted_examples": 10,
            "heldout_clean_examples": 1,
            "heldout_corrupted_examples": 1,
        }


def test_producer_payload_is_accepted_by_comparison_reader(tmp_path: Path) -> None:
    payload = script.build_payload(
        config=_config(tmp_path),
        eval_resolution=_resolution(),
        results=[_result()],
        source_checkout=_source_checkout(),
    )
    artifact_path = tmp_path / "official-runtime.json"
    artifact_path.write_text(json.dumps(payload), encoding="utf-8")

    entries = comparison._baseline_entries(
        comparison.RuntimeArtifactSpec(
            path=artifact_path,
            label="official",
            payload=payload,
        )
    )

    assert len(entries) == 1
    assert entries[0]["method_id"] == "eap"
    assert entries[0]["reported_variant"] == "eap"
    assert entries[0]["native_sampling_by_case"]["3"]["official_data_size"] == 10
    assert entries[0]["model_artifacts_by_case"]["3"] == {
        key: value
        for key, value in _model_artifacts().items()
        if key != "prematerialization_seconds"
    }


def test_build_payload_rejects_dirty_source_provenance(tmp_path: Path) -> None:
    source_checkout = _source_checkout()
    source_checkout["git"]["dirty"] = True
    with pytest.raises(ValueError, match="clean source-checkout provenance"):
        script.build_payload(
            config=_config(tmp_path),
            eval_resolution=_resolution(),
            results=[_result()],
            source_checkout=source_checkout,
        )


@pytest.mark.parametrize(
    "missing_marker",
    ["worktree_scope", "untracked_files"],
)
def test_build_payload_requires_whole_superproject_cleanliness_markers(
    tmp_path: Path,
    missing_marker: str,
) -> None:
    source_checkout = _source_checkout()
    del source_checkout["git"][missing_marker]

    with pytest.raises(ValueError, match="clean source-checkout provenance"):
        script.build_payload(
            config=_config(tmp_path),
            eval_resolution=_resolution(),
            results=[_result()],
            source_checkout=source_checkout,
        )


def test_build_payload_rejects_uninitialized_official_dependency(
    tmp_path: Path,
) -> None:
    source_checkout = _source_checkout()
    source_checkout["official_interpbench_dependency_worktrees"][
        "submodules/iit"
    ]["initialized"] = False
    with pytest.raises(ValueError, match="dependency worktree 'submodules/iit'"):
        script.build_payload(
            config=_config(tmp_path),
            eval_resolution=_resolution(),
            results=[_result()],
            source_checkout=source_checkout,
        )


def test_official_dependency_worktree_provenance_requires_exact_clean_pins(
    tmp_path: Path,
) -> None:
    def fake_git_text(root: Path, *args: str) -> str:
        if args[:3] == ("ls-tree", "HEAD", "--"):
            relative_path = args[3]
            gitlink = script.OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[
                relative_path
            ]
            return f"160000 commit {gitlink}\t{relative_path}"
        relative_path = root.relative_to(tmp_path).as_posix()
        if args == ("rev-parse", "HEAD"):
            return script.OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[relative_path]
        if args == (
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--ignore-submodules=none",
        ):
            return ""
        raise AssertionError((root, args))

    provenance = official_source_checkout.official_dependency_worktree_provenance(
        tmp_path,
        git_query=fake_git_text,
    )

    assert set(provenance) == set(
        script.OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS
    )
    for path, gitlink in script.OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS.items():
        assert provenance[path] == {
            "gitlink": gitlink,
            "checkout_commit": gitlink,
            "dirty": False,
            "initialized": True,
        }


@pytest.mark.parametrize(
    "status_output",
    [
        " M tracked.py",
        "?? untracked.py",
        " m submodules/interpbench",
    ],
    ids=["tracked", "untracked", "submodule"],
)
def test_source_checkout_provenance_inspects_whole_superproject_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_output: str,
) -> None:
    base_provenance = _source_checkout()
    dependency_provenance = base_provenance.pop(
        "official_interpbench_dependency_worktrees"
    )
    status_calls: list[tuple[Path, tuple[str, ...]]] = []
    monkeypatch.setattr(script, "get_repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        script,
        "build_source_checkout_provenance",
        lambda repo_root: deepcopy(base_provenance),
    )
    # The script delegates to the shared builder, which resolves the dependency
    # probe in its own module namespace, so the stub has to land there.
    monkeypatch.setattr(
        official_source_checkout,
        "official_dependency_worktree_provenance",
        lambda repo_root, *, git_query: deepcopy(dependency_provenance),
    )

    def fake_git_text(root: Path, *args: str) -> str:
        status_calls.append((root, args))
        return status_output

    monkeypatch.setattr(script, "_git_text", fake_git_text)

    provenance = script._build_official_source_checkout_provenance()

    assert provenance["git"]["dirty"] is True
    assert provenance["git"]["worktree_scope"] == "whole_superproject"
    assert provenance["git"]["untracked_files"] == "all"
    assert status_calls == [
        (
            tmp_path.resolve(),
            (
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
                "--ignore-submodules=none",
            ),
        )
    ]


@pytest.mark.parametrize("failure", ["gitlink", "checkout", "dirty"])
def test_official_dependency_worktree_provenance_rejects_drift(
    tmp_path: Path,
    failure: str,
) -> None:
    target = "submodules/iit"

    def fake_git_text(root: Path, *args: str) -> str:
        if args[:3] == ("ls-tree", "HEAD", "--"):
            relative_path = args[3]
            gitlink = script.OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[
                relative_path
            ]
            if relative_path == target and failure == "gitlink":
                gitlink = "0" * 40
            return f"160000 commit {gitlink}\t{relative_path}"
        relative_path = root.relative_to(tmp_path).as_posix()
        if args == ("rev-parse", "HEAD"):
            if relative_path == target and failure == "checkout":
                return "0" * 40
            return script.OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[relative_path]
        if args == (
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--ignore-submodules=none",
        ):
            if relative_path == target and failure == "dirty":
                return " M changed.py"
            return ""
        raise AssertionError((root, args))

    with pytest.raises(ValueError, match="dependency 'submodules/iit'"):
        official_source_checkout.official_dependency_worktree_provenance(
            tmp_path,
            git_query=fake_git_text,
        )


def _dirty_source_checkout(dirty_kind: str) -> dict[str, object]:
    source_checkout = _source_checkout()
    if dirty_kind in {"tracked", "untracked"}:
        source_checkout["git"]["dirty"] = True
        source_checkout["git"]["status_porcelain_sha256"] = (
            "1" * 64 if dirty_kind == "tracked" else "2" * 64
        )
    elif dirty_kind == "submodule":
        source_checkout["official_interpbench_dependency_worktrees"][
            "submodules/interpbench"
        ]["dirty"] = True
    else:
        raise AssertionError(dirty_kind)
    return source_checkout


@pytest.mark.parametrize("phase", ["preflight", "postflight"])
@pytest.mark.parametrize("dirty_kind", ["tracked", "untracked", "submodule"])
def test_run_config_rejects_dirty_state_before_and_after_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    dirty_kind: str,
) -> None:
    clean = _source_checkout()
    dirty = _dirty_source_checkout(dirty_kind)
    source_states = iter((dirty,) if phase == "preflight" else (clean, dirty))
    runner_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        script,
        "_build_official_source_checkout_provenance",
        lambda: next(source_states),
    )

    def fake_run_baseline_case(*, method_id: str, case_id: str, config):
        runner_calls.append((method_id, case_id))
        return _result(method_id)

    monkeypatch.setattr(script, "run_baseline_case", fake_run_baseline_case)

    with pytest.raises(ValueError, match=f"baseline {phase}"):
        script.run_config(_config(tmp_path), eval_resolution=_resolution())

    assert runner_calls == ([] if phase == "preflight" else [("eap", "3")])


def test_run_config_checks_source_before_and_after_runner_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preflight = _source_checkout()
    postflight = deepcopy(preflight)
    postflight["git"]["commit"] = "c" * 40
    postflight["source_tree_digest"]["sha256"] = "d" * 64
    source_states = iter((preflight, postflight))
    runner_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        script,
        "_build_official_source_checkout_provenance",
        lambda: next(source_states),
    )

    def fake_run_baseline_case(*, method_id: str, case_id: str, config):
        runner_calls.append((method_id, case_id))
        return _result(method_id)

    monkeypatch.setattr(script, "run_baseline_case", fake_run_baseline_case)

    with pytest.raises(ValueError, match="changed during runner execution"):
        script.run_config(_config(tmp_path), eval_resolution=_resolution())

    assert runner_calls == [("eap", "3")]


def test_run_config_checks_postflight_after_runner_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_states = iter((_source_checkout(), _dirty_source_checkout("untracked")))
    monkeypatch.setattr(
        script,
        "_build_official_source_checkout_provenance",
        lambda: next(source_states),
    )

    def fail_runner(**_kwargs):
        raise RuntimeError("official runner failed")

    monkeypatch.setattr(script, "run_baseline_case", fail_runner)

    with pytest.raises(ValueError, match="baseline postflight"):
        script.run_config(_config(tmp_path), eval_resolution=_resolution())


def test_build_payload_requires_exact_unique_method_case_grid(tmp_path: Path) -> None:
    config = _config(tmp_path, ("eap", "acdc"))
    with pytest.raises(ValueError, match="exactly cover"):
        script.build_payload(
            config=config,
            eval_resolution=_resolution(),
            results=[_result("eap")],
            source_checkout=_source_checkout(),
        )
    with pytest.raises(ValueError, match="duplicate"):
        script.build_payload(
            config=_config(tmp_path),
            eval_resolution=_resolution(),
            results=[_result(), _result()],
            source_checkout=_source_checkout(),
        )


def test_build_payload_rejects_wrong_runner_for_method(tmp_path: Path) -> None:
    result = _result("acdc")
    result = OfficialInterpBenchBaselineResult(
        **{**result.__dict__, "runner_class": "EAPRunner"}
    )
    with pytest.raises(ValueError, match="must use ACDCRunner"):
        script.build_payload(
            config=_config(tmp_path, ("acdc",)),
            eval_resolution=_resolution(),
            results=[result],
            source_checkout=_source_checkout(),
        )


def test_build_payload_rejects_wrong_reported_variant(tmp_path: Path) -> None:
    result = _result("subnetwork_probing_nodewise")
    result = OfficialInterpBenchBaselineResult(
        **{**result.__dict__, "reported_variant": "edgewise"}
    )

    with pytest.raises(ValueError, match="must report variant 'nodewise'"):
        script.build_payload(
            config=_config(tmp_path, ("subnetwork_probing_nodewise",)),
            eval_resolution=_resolution(),
            results=[result],
            source_checkout=_source_checkout(),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("resolved_revision", "0" * 40),
        ("hub_client_version", "0.24.5"),
        ("cache_policy", {"name": "network_during_timer"}),
    ],
)
def test_build_payload_rejects_unpinned_model_provenance(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    result = _result()
    model_artifacts = deepcopy(result.model_artifacts)
    model_artifacts[field] = value
    result = OfficialInterpBenchBaselineResult(
        **{**result.__dict__, "model_artifacts": model_artifacts}
    )

    with pytest.raises(ValueError, match="unpinned model provenance"):
        script.build_payload(
            config=_config(tmp_path),
            eval_resolution=_resolution(),
            results=[result],
            source_checkout=_source_checkout(),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("device", "cpu", "--device=cuda:0"),
        ("data_size", 0, "--data-size must be positive"),
        ("integrated_grad_steps", 0, "--integrated-grad-steps must be positive"),
        ("sp_epochs", 0, "--sp-epochs must be positive"),
    ],
)
def test_config_from_args_fails_closed(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    values = {
        "methods": "eap",
        "device": "cuda:0",
        "data_size": 10,
        "seed": 42,
        "runner_output_root": str(tmp_path / "output"),
        "model_cache_dir": str(tmp_path / "cache"),
        "threshold": 0.025,
        "integrated_grad_steps": 5,
        "sp_epochs": 300,
        "sp_learning_rate": 0.01,
        "sp_regularization": 1.0,
    }
    values[field] = value
    with pytest.raises(ValueError, match=message):
        script.config_from_args(Namespace(**values), _resolution())


def test_config_rejects_empty_subnetwork_probing_holdout(tmp_path: Path) -> None:
    values = {
        "methods": "eap,subnetwork_probing_nodewise",
        "device": "cuda:0",
        "data_size": 4,
        "seed": 42,
        "runner_output_root": str(tmp_path / "output"),
        "model_cache_dir": str(tmp_path / "cache"),
        "threshold": 0.025,
        "integrated_grad_steps": 5,
        "sp_epochs": 300,
        "sp_learning_rate": 0.01,
        "sp_regularization": 1.0,
    }
    with pytest.raises(ValueError, match="at least 5"):
        script.config_from_args(Namespace(**values), _resolution())


def test_runtime_envelope_rejects_nonofficial_scope() -> None:
    case = _result().to_dict()
    case["runtime"] = {
        "scope": "local_score_aggregation",
        "synchronized_cuda": True,
        "seconds": 1.0,
    }
    with pytest.raises(ValueError, match="unexpected measurement scope"):
        script._official_runtime_timing(case)
