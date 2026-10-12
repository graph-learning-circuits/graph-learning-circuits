"""Test InterpBench baseline settings and baseline runs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mi.evaluation import interpbench_baseline_production as production
from mi.evaluation import official_interpbench_baselines as official_baselines
from mi.evaluation.official_interpbench_evaluation import ordered_raw_edge_identities
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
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


def test_official_release_settings_are_fixed_and_strict() -> None:
    settings = production.OFFICIAL_RELEASE_BASELINE_SETTINGS

    assert settings.to_dict() == {
        "data_size": 1000,
        "seed": 1234,
        "sp_learning_rate": 0.01,
        "acdc_threshold": 0.025,
        "sp_regularization": 1.0,
    }


def test_official_baseline_settings_are_the_published_values() -> None:
    eap = production.official_baseline_settings("eap")
    assert eap == {
        "data_size": 1000,
        "seed": 1234,
        "threshold": None,
        "integrated_grad_steps": None,
        "sp_epochs": 3000,
        "sp_learning_rate": 0.01,
        "sp_regularization": 1.0,
    }
    assert (
        production.official_baseline_settings("eap_ig")["integrated_grad_steps"] == 10
    )
    assert production.official_baseline_settings("acdc")["threshold"] == 0.025
    assert (
        production.official_baseline_settings("acdc", threshold=0.5)["threshold"] == 0.5
    )
    sweep = production.official_baseline_settings(
        "subnetwork_probing_edgewise", seed=7, sp_regularization=0.3
    )
    assert (sweep["seed"], sweep["sp_regularization"], sweep["threshold"]) == (
        7,
        0.3,
        None,
    )
    with pytest.raises(
        production.BaselineProductionError, match="Unknown baseline method"
    ):
        production.official_baseline_settings("no_such_method")


def test_official_baseline_cell_preserves_signed_scores_for_the_shared_evaluator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mi.data import interpbench_case_adapter

    events: list[str] = []
    raw_graph = _valid_raw_graph()
    monkeypatch.setattr(
        interpbench_case_adapter,
        "load_interpbench_benchmark_case",
        lambda case_id: SimpleNamespace(get_name=lambda: case_id),
    )
    settings = production.official_baseline_settings("eap_ig", seed=5)

    def run(*, case: Any, config: Any) -> Any:
        events.append("score")
        assert case.get_name() == "4"
        assert config.method_id == "eap_ig"
        assert config.output_root == (tmp_path / "cell").resolve()
        assert config.seed == 5
        assert config.threshold is None
        assert config.integrated_grad_steps == 10
        return official_baselines.OfficialInterpBenchAttributionResult(
            method_id="eap_ig",
            method_label="EAP-IG",
            reported_variant="eap_ig",
            case_id="4",
            runner_class="EAPRunner",
            runner_config_class="EAPConfig",
            model_loader_class="StagedInterpBenchModelLoader",
            output_root=str(tmp_path / "cell"),
            device="cuda:0",
            cuda_device_name="test-gpu",
            method_runtime_seconds=1.5,
            sampling={"runner_config_seed": 5},
            raw_graph=raw_graph,
            scores=torch.tensor([-0.25, 0.75]),
        )

    monkeypatch.setattr(official_baselines, "run_official_interpbench_baseline", run)

    cell = production.run_official_baseline_cell(
        case_id="4",
        method_id="eap_ig",
        settings=settings,
        output_dir=tmp_path / "cell",
    )

    assert events == ["score"]
    assert cell["method_output_kind"] == production.SCORE_VECTOR_OUTPUT_KIND
    assert cell["runtime_seconds"] == 1.5
    assert cell["sampling"] == {"runner_config_seed": 5}
    assert cell["settings"] == settings
    assert cell["raw_graph"] is raw_graph
    assert cell["scores"].tolist() == [-0.25, 0.75]
    assert "official_evaluation" not in cell
    payload = json.loads((tmp_path / "cell" / "scores.json").read_text())
    assert payload["case_id"] == "4"
    assert payload["method_id"] == "eap_ig"
    assert payload["seed"] == 5
    assert payload["score_semantics"] == "signed_attribution"
    assert payload["scores"] == [-0.25, 0.75]
    assert payload["ordered_edge_identities"] == list(
        ordered_raw_edge_identities(raw_graph)
    )
    assert payload["producer"]["sampling"] == cell["sampling"]
    assert not (tmp_path / "cell" / "official-raw-graph.pt").exists()


def test_official_baseline_cell_returns_the_runner_evaluation_for_circuits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mi.data import interpbench_case_adapter

    monkeypatch.setattr(
        interpbench_case_adapter,
        "load_interpbench_benchmark_case",
        lambda case_id: SimpleNamespace(get_name=lambda: case_id),
    )

    def run(*, case: Any, config: Any) -> Any:
        assert config.method_id == "acdc"
        assert config.threshold == 0.025
        assert config.integrated_grad_steps is None
        return official_baselines.OfficialInterpBenchBaselineResult(
            method_id="acdc",
            method_label="ACDC",
            reported_variant="acdc",
            case_id="3",
            runner_class="ACDCRunner",
            runner_config_class="ACDCConfig",
            model_loader_class="StagedInterpBenchModelLoader",
            output_root=str(tmp_path / "cell"),
            device="cuda:0",
            cuda_device_name="test-gpu",
            runtime_seconds=4.0,
            method_runtime_seconds=3.0,
            sampling={"runner_config_seed": 1234},
            official_evaluation={"nodes": {}, "edges": {}},
        )

    monkeypatch.setattr(official_baselines, "run_official_interpbench_baseline", run)

    cell = production.run_official_baseline_cell(
        case_id="3",
        method_id="acdc",
        settings=production.official_baseline_settings("acdc"),
        output_dir=tmp_path / "cell",
    )

    assert cell["method_output_kind"] == production.THRESHOLDED_CIRCUIT_OUTPUT_KIND
    assert cell["official_evaluation"] == {"nodes": {}, "edges": {}}
    assert cell["runtime_seconds"] == 3.0
    assert cell["sampling"] == {"runner_config_seed": 1234}
    with pytest.raises(
        production.BaselineProductionError, match="Unknown baseline method"
    ):
        production.run_official_baseline_cell(
            case_id="3",
            method_id="no_such_method",
            settings=production.official_baseline_settings("acdc"),
            output_dir=tmp_path / "other",
        )


def test_official_baseline_cell_forwards_explicit_acdc_data_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mi.data import interpbench_case_adapter

    monkeypatch.setattr(
        interpbench_case_adapter,
        "load_interpbench_benchmark_case",
        lambda case_id: SimpleNamespace(get_name=lambda: case_id),
    )

    def run(*, case: Any, config: Any) -> Any:
        assert case.get_name() == "3"
        assert config.method_id == "acdc"
        assert config.seed == 1234
        assert config.clean_data_seed == 44
        assert config.corrupted_data_seed == 45
        return official_baselines.OfficialInterpBenchBaselineResult(
            method_id="acdc",
            method_label="ACDC",
            reported_variant="acdc",
            case_id="3",
            runner_class="ACDCRunner",
            runner_config_class="ACDCConfig",
            model_loader_class="StagedInterpBenchModelLoader",
            output_root=str(tmp_path / "cell"),
            device="cuda:0",
            cuda_device_name="test-gpu",
            runtime_seconds=4.0,
            method_runtime_seconds=3.0,
            sampling={"explicit_data_seeds": {"clean": 44, "corrupted": 45}},
            official_evaluation={"nodes": {}, "edges": {}},
        )

    monkeypatch.setattr(official_baselines, "run_official_interpbench_baseline", run)
    settings = production.official_baseline_settings("acdc", seed=1234)
    settings.update({"clean_data_seed": 44, "corrupted_data_seed": 45})

    cell = production.run_official_baseline_cell(
        case_id="3",
        method_id="acdc",
        settings=settings,
        output_dir=tmp_path / "cell",
    )

    assert cell["method_output_kind"] == production.THRESHOLDED_CIRCUIT_OUTPUT_KIND
    assert cell["sampling"] == {"explicit_data_seeds": {"clean": 44, "corrupted": 45}}
    assert cell["settings"] == settings
