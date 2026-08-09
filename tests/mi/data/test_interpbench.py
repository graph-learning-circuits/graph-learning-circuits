import json
import pickle
from types import SimpleNamespace

import pytest
import torch

import mi.data.interpbench as interpbench_module
from mi.data.interpbench import (
    # Tracr tasks
    TracrTask,
    load_tracr_task,
    load_all_tracr_tasks,
    TRACR_TASKS,
    # InterpBench tasks
    ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME,
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS,
    resolve_additional_tracrbench_task_assets,
    resolve_additional_tracrbench_task_name,
    InterpBenchTask,
    InterpBenchCasePaths,
    list_interpbench_cases,
    list_interpbench_case_ids_on_disk,
    resolve_additional_tracrbench_case_module_path,
    load_interpbench_metadata,
    load_additional_tracrbench_validation_manifest,
    get_case_metadata,
    load_interpbench_task,
    load_interpbench_tasks,
    resolve_interpbench_case_paths,
    summarize_additional_tracrbench_staging,
    validated_additional_tracrbench_case_ids,
    # Unified interface
    get_available_tasks,
    count_available_tasks,
)


class TestTracrTask:

    def test_dataclass_fields(self):
        import dataclasses

        fields = {f.name for f in dataclasses.fields(TracrTask)}
        assert "task_name" in fields
        assert "model" in fields
        assert "patchable_model" in fields
        assert "gt_edges" in fields
        assert "seq_len" in fields


class TestGetAvailableTasks:

    def test_returns_dict(self):
        tasks = get_available_tasks()
        assert isinstance(tasks, dict)
        assert "tracr" in tasks
        assert "interpbench" in tasks

    def test_tracr_contains_known_tasks(self):
        tasks = get_available_tasks()
        assert "reverse" in tasks["tracr"]
        assert "xproportion" in tasks["tracr"]

    def test_tracr_matches_constant(self):
        tasks = get_available_tasks()
        assert set(tasks["tracr"]) == set(TRACR_TASKS)

    def test_interpbench_returns_list(self):
        tasks = get_available_tasks()
        assert isinstance(tasks["interpbench"], list)

    def test_returns_copy(self):
        tasks1 = get_available_tasks()
        tasks2 = get_available_tasks()
        tasks1["tracr"].append("dummy")
        assert "dummy" not in tasks2["tracr"]


class TestCountAvailableTasks:

    def test_returns_dict(self):
        counts = count_available_tasks()
        assert isinstance(counts, dict)
        assert "tracr" in counts
        assert "interpbench" in counts

    def test_counts_are_integers(self):
        counts = count_available_tasks()
        for key, count in counts.items():
            assert isinstance(count, int)
            assert count >= 0

    def test_tracr_count_matches_constant(self):
        counts = count_available_tasks()
        assert counts["tracr"] == len(TRACR_TASKS)


class TestLoadTracrTask:

    def test_load_reverse_task(self):
        circuit = load_tracr_task("reverse", device="cpu")

        assert isinstance(circuit, TracrTask)
        assert circuit.task_name == "reverse"
        assert circuit.seq_len == 6
        assert len(circuit.gt_edges) > 0

    def test_load_xproportion_task(self):
        circuit = load_tracr_task("xproportion", device="cpu")

        assert isinstance(circuit, TracrTask)
        assert circuit.task_name == "xproportion"
        assert circuit.seq_len == 6
        assert len(circuit.gt_edges) > 0

    def test_invalid_task_raises(self):
        with pytest.raises(ValueError, match="Unknown task"):
            load_tracr_task("invalid_task")

    def test_model_is_hooked_transformer(self):
        from transformer_lens import HookedTransformer

        circuit = load_tracr_task("reverse", device="cpu")
        assert isinstance(circuit.model, HookedTransformer)

    def test_patchable_model_has_edges(self):
        circuit = load_tracr_task("reverse", device="cpu")
        edges = list(circuit.patchable_model.edges)
        assert len(edges) > 0

    def test_gt_edges_are_subset_of_model_edges(self):
        circuit = load_tracr_task("reverse", device="cpu")
        model_edges = set(circuit.patchable_model.edges)

        for edge in circuit.gt_edges:
            assert edge in model_edges

    def test_different_devices(self):
        # CPU should always work
        circuit = load_tracr_task("reverse", device="cpu")
        assert circuit.model is not None

    def test_factorized_option(self):
        circuit = load_tracr_task("reverse", device="cpu", factorized=True)
        # With factorized, should have more granular edges
        edges = list(circuit.patchable_model.edges)
        assert len(edges) > 0

    def test_separate_qkv_option(self):
        circuit = load_tracr_task("reverse", device="cpu", separate_qkv=True)
        edges = list(circuit.patchable_model.edges)
        assert len(edges) > 0


class TestLoadAllTracrTasks:

    def test_returns_list(self):
        circuits = load_all_tracr_tasks(device="cpu")
        assert isinstance(circuits, list)

    def test_loads_all_available_tasks(self):
        circuits = load_all_tracr_tasks(device="cpu")
        loaded_tasks = {c.task_name for c in circuits}

        assert len(circuits) == len(TRACR_TASKS)
        assert loaded_tasks == set(TRACR_TASKS)

    def test_all_circuits_have_ground_truth(self):
        circuits = load_all_tracr_tasks(device="cpu")

        for circuit in circuits:
            assert len(circuit.gt_edges) > 0, f"No GT edges for {circuit.task_name}"


class TestTracrTasksConstant:

    def test_is_list(self):
        assert isinstance(TRACR_TASKS, list)

    def test_contains_strings(self):
        for task in TRACR_TASKS:
            assert isinstance(task, str)

    def test_known_tasks(self):
        assert "reverse" in TRACR_TASKS
        assert "xproportion" in TRACR_TASKS


class TestLoadTracrTaskIntegration:

    def test_with_circuit_graph_builder(self):
        from mi.graphs import CircuitGraphBuilder

        circuit = load_tracr_task("reverse", device="cpu")
        builder = CircuitGraphBuilder()
        graph_data = builder.build(
            circuit.patchable_model,
            ground_truth_edges=circuit.gt_edges,
        )

        assert graph_data.num_nodes > 0
        assert graph_data.num_edges > 0
        assert graph_data.data.y is not None
        assert graph_data.data.y.sum().item() == len(circuit.gt_edges)


class TestLoadAllTracrTasksErrorHandling:

    def test_load_all_continues_on_error(self):
        from unittest.mock import patch, wraps
        from mi.data.interpbench import load_tracr_task as real_load

        def failing_loader(task, **kwargs):
            if task == "reverse":
                raise RuntimeError("Simulated failure")
            return real_load(task, **kwargs)

        with patch("mi.data.interpbench.load_tracr_task", failing_loader):
            circuits = load_all_tracr_tasks(device="cpu")

        loaded_names = {c.task_name for c in circuits}
        assert "reverse" not in loaded_names
        assert len(circuits) == len(TRACR_TASKS) - 1


# =============================================================================
# InterpBench Tests
# =============================================================================


class TestInterpBenchTask:

    def test_dataclass_fields(self):
        import dataclasses

        fields = {f.name for f in dataclasses.fields(InterpBenchTask)}
        assert "case_id" in fields
        assert "model" in fields
        assert "gt_edges" in fields
        assert "task_description" in fields
        assert "task_type" in fields
        assert "config" in fields
        assert "meta" in fields

    def test_n_edges_property(self):
        from transformer_lens import HookedTransformer, HookedTransformerConfig

        config = HookedTransformerConfig(
            n_layers=2, d_model=12, n_heads=4, d_vocab=6, n_ctx=5, d_head=3, act_fn="gelu"
        )
        model = HookedTransformer(config)
        task = InterpBenchTask(
            case_id="test",
            model=model,
            gt_edges=[("a", "b"), ("c", "d"), ("e", "f")],
            config={"n_layers": 2, "n_heads": 4},
        )
        assert task.n_edges == 3

    def test_n_layers_property(self):
        from transformer_lens import HookedTransformer, HookedTransformerConfig

        config = HookedTransformerConfig(
            n_layers=2, d_model=12, n_heads=4, d_vocab=6, n_ctx=5, d_head=3, act_fn="gelu"
        )
        model = HookedTransformer(config)
        task = InterpBenchTask(
            case_id="test",
            model=model,
            gt_edges=[],
            config={"n_layers": 2, "n_heads": 4},
        )
        assert task.n_layers == 2

    def test_n_heads_property(self):
        from transformer_lens import HookedTransformer, HookedTransformerConfig

        config = HookedTransformerConfig(
            n_layers=2, d_model=12, n_heads=4, d_vocab=6, n_ctx=5, d_head=3, act_fn="gelu"
        )
        model = HookedTransformer(config)
        task = InterpBenchTask(
            case_id="test",
            model=model,
            gt_edges=[],
            config={"n_layers": 2, "n_heads": 4},
        )
        assert task.n_heads == 4


class TestListInterpbenchCases:

    def test_returns_list(self):
        cases = list_interpbench_cases()
        assert isinstance(cases, list)

    def test_all_elements_are_strings(self):
        cases = list_interpbench_cases()
        for case_id in cases:
            assert isinstance(case_id, str)

    def test_case_ids_are_numeric_strings(self):
        cases = list_interpbench_cases()
        for case_id in cases:
            assert case_id.isdigit(), f"Case ID {case_id} is not numeric"

    def test_returns_sorted_list(self):
        cases = list_interpbench_cases()
        if len(cases) > 1:
            numeric_ids = [int(c) for c in cases]
            assert numeric_ids == sorted(numeric_ids)

    @pytest.mark.requires_data
    def test_returns_expected_count(self):
        cases = list_interpbench_cases()
        # The base InterpBench suite contains 84 numeric cases.
        assert len(cases) >= 80, f"Expected at least the base InterpBench suite, got {len(cases)}"

    def test_list_interpbench_case_ids_on_disk_appends_staged_extension_cases(
        self,
        tmp_path,
        monkeypatch,
    ):
        interpbench_dir = tmp_path / "interpbench"
        additional_dir = tmp_path / "additional"
        for root, case_ids in (
            (interpbench_dir, ("3", "7", "ioi")),
            (additional_dir, ("132", "180")),
        ):
            for case_id in case_ids:
                case_dir = root / case_id
                case_dir.mkdir(parents=True)
                torch.save({}, case_dir / "ll_model.pth")
                with open(case_dir / "ll_model_cfg.pkl", "wb") as f:
                    pickle.dump({}, f)
                with open(case_dir / "edges.pkl", "wb") as f:
                    pickle.dump([], f)

        monkeypatch.setattr("mi.data.interpbench.get_interpbench_dir", lambda: interpbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )

        assert list_interpbench_case_ids_on_disk() == ["3", "7", "ioi", "132", "180"]
        assert list_interpbench_case_ids_on_disk(include_ioi=False) == ["3", "7", "132", "180"]
        assert list_interpbench_cases() == ["3", "7", "132", "180"]

    def test_resolve_interpbench_case_paths_supports_staged_extension_filenames(
        self,
        tmp_path,
        monkeypatch,
    ):
        interpbench_dir = tmp_path / "interpbench"
        additional_dir = tmp_path / "additional"
        case_dir = additional_dir / "132"
        case_dir.mkdir(parents=True)
        torch.save({}, case_dir / "ll_model_510.pth")
        with open(case_dir / "ll_model_cfg_510.pkl", "wb") as f:
            pickle.dump({}, f)
        with open(case_dir / "edges.pkl", "wb") as f:
            pickle.dump([], f)
        with open(case_dir / "meta_510.json", "w") as f:
            json.dump({"task_name": "Case 132"}, f)
        with open(case_dir / "manifest.json", "w") as f:
            json.dump({"case_id": "132", "task_description": "ATB case"}, f)

        monkeypatch.setattr("mi.data.interpbench.get_interpbench_dir", lambda: interpbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )

        resolved = resolve_interpbench_case_paths("132")

        assert isinstance(resolved, InterpBenchCasePaths)
        assert resolved.case_dir == case_dir
        assert resolved.source_root == additional_dir
        assert resolved.model_path.name == "ll_model_510.pth"
        assert resolved.config_path.name == "ll_model_cfg_510.pkl"
        assert resolved.meta_path is not None
        assert resolved.meta_path.name == "meta_510.json"
        assert resolved.manifest_path is not None
        assert resolved.manifest_path.name == "manifest.json"

    def test_resolve_additional_tracrbench_case_module_path_supports_nested_layout(
        self,
        tmp_path,
        monkeypatch,
    ):
        cases_dir = tmp_path / "additional_cases"
        nested_case = cases_dir / "circuits_benchmark" / "benchmark" / "cases" / "case_132.py"
        nested_case.parent.mkdir(parents=True)
        nested_case.write_text("# staged case\n")

        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_cases_dir",
            lambda: cases_dir,
        )

        resolved = resolve_additional_tracrbench_case_module_path("132")

        assert resolved == nested_case

    def test_summarize_additional_tracrbench_staging_reports_missing_and_ready_cases(
        self,
        tmp_path,
        monkeypatch,
    ):
        interpbench_dir = tmp_path / "interpbench"
        additional_dir = tmp_path / "additional"
        cases_dir = tmp_path / "additional_cases"
        ready_case_id = ADDITIONAL_TRACRBENCH_CASE_IDS[0]
        ready_case_dir = additional_dir / ready_case_id
        ready_case_dir.mkdir(parents=True)
        torch.save({}, ready_case_dir / "ll_model_510.pth")
        with open(ready_case_dir / "ll_model_cfg_510.pkl", "wb") as f:
            pickle.dump({}, f)
        with open(ready_case_dir / "edges.pkl", "wb") as f:
            pickle.dump([], f)
        (cases_dir / f"case_{ready_case_id}.py").parent.mkdir(parents=True, exist_ok=True)
        (cases_dir / f"case_{ready_case_id}.py").write_text("# staged case\n")

        monkeypatch.setattr("mi.data.interpbench.get_interpbench_dir", lambda: interpbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_cases_dir",
            lambda: cases_dir,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_validation_manifest_path",
            lambda: tmp_path / "missing_validation_manifest.json",
        )

        summary = summarize_additional_tracrbench_staging()

        assert summary["n_expected"] == len(ADDITIONAL_TRACRBENCH_CASE_IDS)
        assert summary["ready_case_ids"] == [ready_case_id]
        assert summary["artifact_only_ready_case_ids"] == []
        assert ready_case_id not in summary["missing_artifact_case_ids"]
        assert ready_case_id not in summary["missing_case_module_ids"]
        assert len(summary["missing_artifact_case_ids"]) == len(ADDITIONAL_TRACRBENCH_CASE_IDS) - 1
        assert len(summary["missing_case_module_ids"]) == len(ADDITIONAL_TRACRBENCH_CASE_IDS) - 1

    def test_summarize_additional_tracrbench_staging_does_not_count_artifact_only_cases_as_ready(
        self,
        tmp_path,
        monkeypatch,
    ):
        interpbench_dir = tmp_path / "interpbench"
        additional_dir = tmp_path / "additional"
        tracrbench_dir = tmp_path / "tracrbench"
        dataset_dir = tracrbench_dir / "dataset" / "make_first"
        dataset_dir.mkdir(parents=True)
        ready_case_id = "132"
        ready_case_dir = additional_dir / ready_case_id
        ready_case_dir.mkdir(parents=True)
        torch.save({}, ready_case_dir / "ll_model_510.pth")
        with open(ready_case_dir / "ll_model_cfg_510.pkl", "wb") as f:
            pickle.dump({}, f)
        with open(ready_case_dir / "edges.pkl", "wb") as f:
            pickle.dump([], f)
        with open(tracrbench_dir / "eval_data.json", "w") as f:
            json.dump({"make_first": {"test_lists": []}}, f)
        (dataset_dir / "input&output_encoder.pkl").write_bytes(b"")
        (dataset_dir / "tl_model.pt").write_bytes(b"")

        monkeypatch.setattr("mi.data.interpbench.get_interpbench_dir", lambda: interpbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_cases_dir",
            lambda: tmp_path / "missing_cases",
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_validation_manifest_path",
            lambda: tmp_path / "missing_validation_manifest.json",
        )
        monkeypatch.setattr("mi.data.interpbench.get_tracrbench_dir", lambda: tracrbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.ADDITIONAL_TRACRBENCH_CASE_IDS",
            (ready_case_id,),
        )

        summary = summarize_additional_tracrbench_staging()

        assert summary["ready_case_ids"] == []
        assert summary["artifact_only_ready_case_ids"] == []
        assert summary["validated_artifact_only_case_ids"] == []
        assert summary["unvalidated_artifact_only_case_ids"] == [ready_case_id]
        assert summary["missing_case_module_ids"] == [ready_case_id]
        assert summary["n_ready"] == 0
        assert summary["n_artifact_only_ready"] == 0
        assert summary["n_unvalidated_artifact_only"] == 1

    def test_summarize_additional_tracrbench_staging_counts_validated_artifact_only_cases_as_ready(
        self,
        tmp_path,
        monkeypatch,
    ):
        interpbench_dir = tmp_path / "interpbench"
        additional_dir = tmp_path / "additional"
        validation_manifest = tmp_path / "additional_tracrbench_validation.json"
        ready_case_id = "132"
        ready_case_dir = additional_dir / ready_case_id
        ready_case_dir.mkdir(parents=True)
        torch.save({}, ready_case_dir / "ll_model_510.pth")
        with open(ready_case_dir / "ll_model_cfg_510.pkl", "wb") as f:
            pickle.dump({}, f)
        with open(ready_case_dir / "edges.pkl", "wb") as f:
            pickle.dump([], f)
        validation_manifest.write_text(
            json.dumps(
                {
                    "validated_case_ids": [ready_case_id],
                    "failed_case_ids": [],
                    "results": {
                        ready_case_id: {
                            "status": "validated",
                            "task_name": "make_first",
                        }
                    },
                }
            )
        )

        monkeypatch.setattr("mi.data.interpbench.get_interpbench_dir", lambda: interpbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_cases_dir",
            lambda: tmp_path / "missing_cases",
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_validation_manifest_path",
            lambda: validation_manifest,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.ADDITIONAL_TRACRBENCH_CASE_IDS",
            (ready_case_id,),
        )

        summary = summarize_additional_tracrbench_staging()

        assert summary["ready_case_ids"] == [ready_case_id]
        assert summary["artifact_only_ready_case_ids"] == [ready_case_id]
        assert summary["validated_artifact_only_case_ids"] == [ready_case_id]
        assert summary["missing_trusted_case_implementation_ids"] == []
        assert summary["n_ready"] == 1

    def test_summarize_additional_tracrbench_staging_reports_maintained_subset_fields(
        self,
        tmp_path,
        monkeypatch,
    ):
        interpbench_dir = tmp_path / "interpbench"
        additional_dir = tmp_path / "additional"
        validation_manifest = tmp_path / "additional_tracrbench_validation.json"
        stable_case_id = STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS[0]
        unstable_case_id = "132"
        for case_id in (stable_case_id, unstable_case_id):
            case_dir = additional_dir / case_id
            case_dir.mkdir(parents=True)
            torch.save({}, case_dir / "ll_model_510.pth")
            with open(case_dir / "ll_model_cfg_510.pkl", "wb") as f:
                pickle.dump({}, f)
            with open(case_dir / "edges.pkl", "wb") as f:
                pickle.dump([], f)
        validation_manifest.write_text(
            json.dumps(
                {
                    "validated_case_ids": [stable_case_id, unstable_case_id],
                    "failed_case_ids": [],
                    "results": {},
                }
            )
        )

        monkeypatch.setattr("mi.data.interpbench.get_interpbench_dir", lambda: interpbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_cases_dir",
            lambda: tmp_path / "missing_cases",
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_validation_manifest_path",
            lambda: validation_manifest,
        )

        summary = summarize_additional_tracrbench_staging()

        assert summary["maintained_expected_case_ids"] == list(STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS)
        assert summary["maintained_ready_case_ids"] == [stable_case_id]
        assert summary["maintained_validated_artifact_only_case_ids"] == [stable_case_id]
        assert summary["maintained_n_ready"] == 1
        assert summary["maintained_n_expected"] == len(STABLE_ADDITIONAL_TRACRBENCH_CASE_IDS)

    def test_load_additional_tracrbench_validation_manifest_defaults_when_missing(
        self,
        tmp_path,
        monkeypatch,
    ):
        manifest_path = tmp_path / "additional_tracrbench_validation.json"
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_validation_manifest_path",
            lambda: manifest_path,
        )

        payload = load_additional_tracrbench_validation_manifest()

        assert payload["manifest_path"] == str(manifest_path)
        assert payload["is_canonical_manifest"] is False
        assert payload["validated_case_ids"] == []
        assert payload["failed_case_ids"] == []
        assert payload["results"] == {}

    def test_load_additional_tracrbench_validation_manifest_prefers_canonical_when_present(
        self,
        tmp_path,
        monkeypatch,
    ):
        maintained_manifest_path = tmp_path / "additional_tracrbench_validation.json"
        canonical_manifest_path = tmp_path / "additional_tracrbench_validation_canonical.json"
        maintained_manifest_path.write_text(
            json.dumps(
                {
                    "validated_case_ids": ["136"],
                    "failed_case_ids": [],
                    "results": {"136": {"status": "validated"}},
                }
            )
        )
        canonical_manifest_path.write_text(
            json.dumps(
                {
                    "validated_case_ids": ["132", "133"],
                    "failed_case_ids": [],
                    "results": {
                        "132": {"status": "validated"},
                        "133": {"status": "validated"},
                    },
                }
            )
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_validation_manifest_path",
            lambda: maintained_manifest_path,
        )

        payload = load_additional_tracrbench_validation_manifest()

        assert payload["manifest_path"] == str(canonical_manifest_path)
        assert payload["is_canonical_manifest"] is True
        assert payload["validated_case_ids"] == ["132", "133"]

    def test_validated_additional_tracrbench_case_ids_fail_closed_on_partial_canonical_manifest(
        self,
        tmp_path,
        monkeypatch,
    ):
        maintained_manifest_path = tmp_path / "additional_tracrbench_validation.json"
        canonical_manifest_path = tmp_path / "additional_tracrbench_validation_canonical.json"
        canonical_manifest_path.write_text(
            json.dumps(
                {
                    "validated_case_ids": ["132", "133"],
                    "failed_case_ids": [],
                    "results": {
                        "132": {"status": "validated"},
                        "133": {"status": "validated"},
                    },
                }
            )
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_validation_manifest_path",
            lambda: maintained_manifest_path,
        )

        with pytest.raises(ValueError, match="canonical validated ATB contract"):
            validated_additional_tracrbench_case_ids(require_validated_cases=True)

    def test_validated_additional_tracrbench_case_ids_fail_closed_on_partial_fallback_manifest(
        self,
        tmp_path,
        monkeypatch,
    ):
        maintained_manifest_path = tmp_path / "additional_tracrbench_validation.json"
        maintained_manifest_path.write_text(
            json.dumps(
                {
                    "validated_case_ids": ["132", "133"],
                    "failed_case_ids": [],
                    "results": {
                        "132": {"status": "validated"},
                        "133": {"status": "validated"},
                    },
                }
            )
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_validation_manifest_path",
            lambda: maintained_manifest_path,
        )

        with pytest.raises(ValueError, match="canonical validated ATB contract"):
            validated_additional_tracrbench_case_ids(require_validated_cases=True)

    def test_resolve_additional_tracrbench_task_name_uses_explicit_case_mapping(
        self,
        tmp_path,
        monkeypatch,
    ):
        tracrbench_dir = tmp_path / "tracrbench"
        dataset_dir = tracrbench_dir / "dataset"
        dataset_dir.mkdir(parents=True)
        with open(tracrbench_dir / "eval_data.json", "w") as f:
            json.dump(
                {
                    "make_first": {"test_lists": []},
                    "make_second": {"test_lists": []},
                },
                f,
            )
        (dataset_dir / "make_first").mkdir()
        (dataset_dir / "make_second").mkdir()

        monkeypatch.setattr("mi.data.interpbench.get_tracrbench_dir", lambda: tracrbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.ADDITIONAL_TRACRBENCH_CASE_IDS",
            ("132", "133"),
        )
        monkeypatch.setattr(
            "mi.data.interpbench.ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME",
            {
                "132": "make_second",
                "133": "make_first",
            },
        )

        assert resolve_additional_tracrbench_task_name("132") == "make_second"
        assert resolve_additional_tracrbench_task_name("133") == "make_first"

    def test_resolve_additional_tracrbench_task_name_matches_curated_registry(self):
        assert resolve_additional_tracrbench_task_name("132") == "make_alternate_elements"
        assert resolve_additional_tracrbench_task_name("163") == "make_reflect"
        assert resolve_additional_tracrbench_task_name("178") == "make_wrap"
        assert tuple(ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME) == ADDITIONAL_TRACRBENCH_CASE_IDS

    def test_resolve_additional_tracrbench_task_assets_requires_task_files(
        self,
        tmp_path,
        monkeypatch,
    ):
        tracrbench_dir = tmp_path / "tracrbench"
        task_dir = tracrbench_dir / "dataset" / "make_first"
        task_dir.mkdir(parents=True)
        with open(tracrbench_dir / "eval_data.json", "w") as f:
            json.dump({"make_first": {"test_lists": []}}, f)

        monkeypatch.setattr("mi.data.interpbench.get_tracrbench_dir", lambda: tracrbench_dir)
        monkeypatch.setattr(
            "mi.data.interpbench.ADDITIONAL_TRACRBENCH_CASE_IDS",
            ("132",),
        )
        monkeypatch.setattr(
            "mi.data.interpbench.ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME",
            {"132": "make_first"},
        )

        with pytest.raises(FileNotFoundError, match="Missing required vendored TracrBench task assets"):
            resolve_additional_tracrbench_task_assets("132")


class TestLoadInterpbenchMetadata:

    def test_returns_dict(self):
        metadata = load_interpbench_metadata()
        assert isinstance(metadata, dict)

    def test_contains_cases_key(self):
        metadata = load_interpbench_metadata()
        # May be empty when the metadata file is absent
        if metadata:
            assert "cases" in metadata or len(metadata) == 0


class TestGetCaseMetadata:

    def test_returns_dict(self):
        metadata = get_case_metadata("3")
        assert isinstance(metadata, dict)

    def test_nonexistent_case_returns_empty(self):
        metadata = get_case_metadata("99999")
        assert metadata == {}


class TestLoadInterpbenchTask:

    @pytest.mark.requires_data
    def test_load_case_3(self):
        task = load_interpbench_task("3", device="cpu")

        assert isinstance(task, InterpBenchTask)
        assert task.case_id == "3"
        assert len(task.gt_edges) > 0

    @pytest.mark.requires_data
    def test_model_is_hooked_transformer(self):
        from transformer_lens import HookedTransformer

        task = load_interpbench_task("3", device="cpu")
        assert isinstance(task.model, HookedTransformer)

    @pytest.mark.requires_data
    def test_model_is_in_eval_mode(self):
        task = load_interpbench_task("3", device="cpu")
        assert not task.model.training

    @pytest.mark.requires_data
    def test_gt_edges_are_tuples(self):
        task = load_interpbench_task("3", device="cpu")
        for edge in task.gt_edges:
            assert isinstance(edge, tuple)
            assert len(edge) == 2

    @pytest.mark.requires_data
    def test_gt_edges_contain_hook_names(self):
        task = load_interpbench_task("3", device="cpu")
        for src, dst in task.gt_edges:
            assert isinstance(src, str)
            assert isinstance(dst, str)
            # Hook names should contain "hook" or "embed"
            assert "hook" in src.lower() or "embed" in src.lower()
            assert "hook" in dst.lower() or "embed" in dst.lower()

    @pytest.mark.requires_data
    def test_config_is_populated(self):
        task = load_interpbench_task("3", device="cpu")
        assert len(task.config) > 0
        assert "n_layers" in task.config
        assert "n_heads" in task.config

    def test_native_ioi_config_is_auto_circuit_ready_at_model_construction(
        self,
        tmp_path,
        monkeypatch,
    ):
        captured: dict[str, object] = {}
        case_dir = tmp_path / "ioi"
        case_dir.mkdir()
        config_path = case_dir / "ll_model_cfg.pkl"
        model_path = case_dir / "ll_model.pt"
        edges_path = case_dir / "edges.pkl"
        with open(config_path, "wb") as f:
            pickle.dump(
                {
                    "n_layers": 1,
                    "n_heads": 1,
                    "use_hook_mlp_in": False,
                    "use_attn_result": False,
                    "use_split_qkv_input": False,
                },
                f,
            )
        model_path.write_bytes(b"")
        with open(edges_path, "wb") as f:
            pickle.dump([], f)

        paths = InterpBenchCasePaths(
            case_id="ioi",
            source_root=tmp_path,
            case_dir=case_dir,
            model_path=model_path,
            config_path=config_path,
            edges_path=edges_path,
            meta_path=None,
            manifest_path=None,
        )

        class FakeModel:
            def __init__(self, cfg):
                self.cfg = cfg
                self.training = True

            def load_state_dict(self, state_dict):
                self.state_dict = state_dict

            def to(self, device, print_details=False):
                del print_details
                self.device = device
                return self

            def eval(self):
                self.training = False
                return self

        def fake_from_dict(config_dict):
            captured["config_dict"] = dict(config_dict)
            return SimpleNamespace(**config_dict)

        monkeypatch.setattr(
            interpbench_module,
            "resolve_interpbench_case_paths",
            lambda case_id: paths,
        )
        monkeypatch.setattr(interpbench_module, "_load_state_dict", lambda *args, **kwargs: {})
        monkeypatch.setattr(
            interpbench_module.HookedTransformerConfig,
            "from_dict",
            staticmethod(fake_from_dict),
        )
        monkeypatch.setattr(interpbench_module, "HookedTransformer", FakeModel)

        task = load_interpbench_task("ioi", device="cpu")

        assert task.model.cfg.use_hook_mlp_in is True
        assert task.model.cfg.use_attn_result is True
        assert task.model.cfg.use_split_qkv_input is True
        assert captured["config_dict"]["use_hook_mlp_in"] is True
        assert captured["config_dict"]["use_attn_result"] is True
        assert captured["config_dict"]["use_split_qkv_input"] is True

    def test_invalid_case_raises_error(self):
        with pytest.raises(FileNotFoundError):
            load_interpbench_task("99999", device="cpu")

    @pytest.mark.requires_data
    def test_task_type_is_valid(self):
        task = load_interpbench_task("3", device="cpu")
        assert task.task_type in ["classification", "regression"]

    def test_device_argument_overrides_saved_config_device(self, tmp_path, monkeypatch):
        case_dir = tmp_path / "3"
        case_dir.mkdir(parents=True)
        torch.save({}, case_dir / "ll_model.pth")
        with open(case_dir / "ll_model_cfg.pkl", "wb") as f:
            pickle.dump(
                {
                    "device": "cuda",
                    "n_layers": 1,
                    "n_heads": 1,
                    "use_qk_norm": True,
                },
                f,
            )
        with open(case_dir / "edges.pkl", "wb") as f:
            pickle.dump([], f)
        with open(case_dir / "meta.json", "w") as f:
            json.dump({}, f)

        captured = {}

        class FakeConfig:
            def __init__(self, payload):
                self.payload = payload

        class FakeModel:
            def __init__(self, config):
                captured["config_device"] = config.payload["device"]
                self.training = False
                self.cfg = type("Cfg", (), {})()

            def load_state_dict(self, state_dict):
                captured["state_dict"] = state_dict

            def to(self, device, print_details=True):
                captured["model_device"] = device
                captured["print_details"] = print_details
                return self

            def eval(self):
                captured["eval_called"] = True
                self.training = False
                return self

        monkeypatch.setattr("mi.data.interpbench.get_interpbench_dir", lambda: tmp_path)
        monkeypatch.setattr(
            "mi.data.interpbench.HookedTransformerConfig.from_dict",
            lambda payload: (
                captured.__setitem__("config_payload", dict(payload)) or FakeConfig(payload)
            ),
        )
        monkeypatch.setattr("mi.data.interpbench.HookedTransformer", FakeModel)
        monkeypatch.setattr("mi.data.interpbench.get_case_metadata", lambda case_id: {})
        monkeypatch.setattr(
            "mi.data.interpbench.torch.load",
            lambda path, map_location=None, weights_only=None: (
                captured.__setitem__("weights_only", weights_only) or {}
            ),
        )

        task = load_interpbench_task("3", device="cpu")

        assert task.case_id == "3"
        assert captured["config_device"] == "cpu"
        assert captured["model_device"] == "cpu"
        assert captured["print_details"] is False
        assert captured["eval_called"] is True
        assert captured["weights_only"] is True
        assert "use_qk_norm" not in captured["config_payload"]

    def test_loads_staged_additional_tracrbench_case(self, tmp_path, monkeypatch):
        additional_dir = tmp_path / "additional"
        case_dir = additional_dir / "132"
        case_dir.mkdir(parents=True)
        torch.save({}, case_dir / "ll_model_510.pth")
        with open(case_dir / "ll_model_cfg_510.pkl", "wb") as f:
            pickle.dump(
                {
                    "device": "cuda",
                    "n_layers": 1,
                    "n_heads": 1,
                    "use_qk_norm": True,
                },
                f,
            )
        with open(case_dir / "edges.pkl", "wb") as f:
            pickle.dump([("src", "dst")], f)
        with open(case_dir / "meta_510.json", "w") as f:
            json.dump({"task_name": "ATB task"}, f)
        with open(case_dir / "manifest.json", "w") as f:
            json.dump({"case_id": "132", "task_description": "ATB manifest task"}, f)

        captured = {}

        class FakeConfig:
            def __init__(self, payload):
                self.payload = payload

        class FakeModel:
            def __init__(self, config):
                captured["config_device"] = config.payload["device"]
                self.training = False
                self.cfg = type("Cfg", (), {})()

            def load_state_dict(self, state_dict):
                captured["state_dict"] = state_dict

            def to(self, device, print_details=False):
                del print_details
                captured["model_device"] = device
                return self

            def eval(self):
                captured["eval_called"] = True
                self.training = False
                return self

        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_interpbench_dir",
            lambda: tmp_path / "interpbench",
        )
        monkeypatch.setattr(
            "mi.data.interpbench.HookedTransformerConfig.from_dict",
            lambda payload: (
                captured.__setitem__("config_payload", dict(payload)) or FakeConfig(payload)
            ),
        )
        monkeypatch.setattr("mi.data.interpbench.HookedTransformer", FakeModel)
        monkeypatch.setattr(
            "mi.data.interpbench.torch.load",
            lambda path, map_location=None, weights_only=None: (
                captured.__setitem__("loaded_path", str(path)) or {}
            ),
        )

        task = load_interpbench_task("132", device="cpu")

        assert task.case_id == "132"
        assert task.task_description == "ATB manifest task"
        assert task.gt_edges == [("src", "dst")]
        assert captured["config_device"] == "cpu"
        assert captured["model_device"] == "cpu"
        assert captured["eval_called"] is True
        assert captured["loaded_path"].endswith("ll_model_510.pth")
        assert "use_qk_norm" not in captured["config_payload"]


class TestLoadInterpbenchTasks:

    @pytest.mark.requires_data
    def test_returns_list(self):
        tasks = load_interpbench_tasks(case_ids=["3"], device="cpu")
        assert isinstance(tasks, list)

    @pytest.mark.requires_data
    def test_load_specific_cases(self):
        case_ids = ["3", "4"]
        tasks = load_interpbench_tasks(case_ids=case_ids, device="cpu")

        assert len(tasks) == 2
        loaded_ids = {t.case_id for t in tasks}
        assert loaded_ids == set(case_ids)

    @pytest.mark.requires_data
    def test_skip_errors_true(self):
        case_ids = ["3", "99999"]  # One valid, one invalid
        tasks = load_interpbench_tasks(case_ids=case_ids, device="cpu", skip_errors=True)

        assert len(tasks) == 1
        assert tasks[0].case_id == "3"

    @pytest.mark.requires_data
    def test_skip_errors_false_raises(self):
        case_ids = ["3", "99999"]
        with pytest.raises(FileNotFoundError):
            load_interpbench_tasks(case_ids=case_ids, device="cpu", skip_errors=False)

    @pytest.mark.requires_data
    def test_load_first_few_cases(self):
        all_cases = list_interpbench_cases()
        first_five = all_cases[:5]

        tasks = load_interpbench_tasks(case_ids=first_five, device="cpu")
        assert len(tasks) == 5

        for task in tasks:
            assert task.case_id in first_five
            assert len(task.gt_edges) > 0


class TestInterpbenchModelProperties:

    @pytest.mark.requires_data
    def test_model_forward_pass(self):
        import torch

        task = load_interpbench_task("3", device="cpu")
        model = task.model

        # Create random input
        batch_size = 2
        seq_len = task.config.get("n_ctx", 5)
        vocab_size = task.config.get("d_vocab", 6)

        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        output = model(x)

        assert output is not None
        assert output.shape[0] == batch_size
        assert output.shape[1] == seq_len

    @pytest.mark.requires_data
    def test_model_run_with_cache(self):
        import torch

        task = load_interpbench_task("3", device="cpu")
        model = task.model

        batch_size = 2
        seq_len = task.config.get("n_ctx", 5)
        vocab_size = task.config.get("d_vocab", 6)

        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        output, cache = model.run_with_cache(x)

        assert cache is not None
        assert len(cache) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
