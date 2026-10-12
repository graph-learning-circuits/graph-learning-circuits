"""Tests for the ACDC evaluation script."""

import json
import sys
from collections import namedtuple
from types import SimpleNamespace

import pytest

from mi.evaluation.interpbench_baseline_production import (
    THRESHOLDED_CIRCUIT_OUTPUT_KIND,
)
from mi.evaluation.interpbench_mib_cmd_cpr import raw_binary_scores_from_native_circuit
from mi.evaluation.official_mib_api import MIB_OFFICIAL_PERCENTAGES
from scripts import evaluate_interpbench_acdc as evaluation

Node = namedtuple("Node", "module_name head_idx")
Edge = namedtuple("Edge", "src dest")
EDGES = [
    Edge(
        Node("blocks.0.hook_resid_pre", None), Node(f"blocks.0.hook_{letter}_input", 0)
    )
    for letter in "qk"
]


def _native(indices):
    return {
        "edges": [
            {
                "source": {
                    "name": EDGES[index].src.module_name,
                    "index": EDGES[index].src.head_idx,
                },
                "target": {
                    "name": EDGES[index].dest.module_name,
                    "index": EDGES[index].dest.head_idx,
                },
            }
            for index in indices
        ]
    }


def _write_additional(root, threshold, record, indices, *, sweep_metadata=True):
    folder = root / "additional-thresholds" / str(threshold)
    folder.mkdir(parents=True, exist_ok=True)
    retained = {
        "method_output_kind": THRESHOLDED_CIRCUIT_OUTPUT_KIND,
        "settings": {**record["settings"], "threshold": float(threshold)},
        "sampling": record["sampling"],
        "runtime_seconds": 1.0,
    }
    if not sweep_metadata:
        for field in ("sweep_parameter", "sweep_values", "data_replicate"):
            retained["settings"].pop(field, None)
    (folder / "result.json").write_text(json.dumps(retained))
    (folder / "native_circuit.json").write_text(json.dumps(_native(indices)))
    return folder


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    native_root, output = tmp_path / "native", tmp_path / "evaluation"
    record = {
        "method_id": "acdc",
        "case_id": "110",
        "seed": 2,
        "settings": {
            "seed": 1234,
            "data_replicate": 2,
            "data_size": 1000,
            "threshold": None,
            "clean_data_seed": 46,
            "corrupted_data_seed": 47,
            "sweep_parameter": "threshold",
            "sweep_values": [0, 0.025, 100],
        },
        "sampling": {
            "runner_config_seed": 1234,
            "explicit_data_seeds": {"clean": 46, "corrupted": 47},
        },
        "official_evaluation": {
            "runs": [{"setting_index": index} for index in range(16)]
        },
    }
    native_root.mkdir()
    (native_root / "result.json").write_text(json.dumps(record))
    for index in range(16):
        folder = native_root / "artifacts" / f"setting-{index:02d}"
        folder.mkdir(parents=True)
        (folder / "native_circuit.json").write_text(json.dumps(_native([0, 1])))
    graph = SimpleNamespace(
        edge_to_idx={edge: index for index, edge in enumerate(EDGES)}
    )
    runtime = SimpleNamespace(
        context=SimpleNamespace(graph_data=graph, patch_model=object()),
        behavior_splits=SimpleNamespace(
            validation=SimpleNamespace(dataloader=[]),
            test=SimpleNamespace(dataloader=[]),
        ),
        metric=object(),
        settings={"examples_per_split": 100},
    )
    observed = []

    def portfolio(*args, candidates, **kwargs):
        observed.extend(candidates)
        last = next(
            (
                item.candidate_id
                for item in candidates
                if item.candidate_id == "threshold_200"
            ),
            candidates[-1].candidate_id,
        )
        empty = next(
            item.candidate_id for item in candidates if not item.selected_native_edges
        )
        return SimpleNamespace(
            percentages=MIB_OFFICIAL_PERCENTAGES,
            selected_candidate_ids=(empty,) * 9 + (last,),
            validation_faithfulness_by_candidate={
                item.candidate_id: 0.9 if item.candidate_id == "threshold_200" else 0.5
                for item in candidates
            },
            to_dict=lambda: {
                "candidate_ids": [item.candidate_id for item in candidates]
            },
        )

    monkeypatch.setattr(evaluation, "load_case_runtime", lambda **kwargs: runtime)
    monkeypatch.setattr(evaluation, "evaluate_binary_circuit_portfolio", portfolio)
    monkeypatch.setattr(
        evaluation,
        "structural_membership",
        lambda context, selected: {
            "selected_raw_edge_indices": [i for i, v in enumerate(selected) if v],
            "fpr": sum(selected) / 2,
            "tpr": sum(selected) / 2,
            "official_evaluation": {
                "edges": {
                    "true_positive_count": selected[0],
                    "false_positive_count": selected[1],
                    "false_negative_count": 1 - selected[0],
                }
            },
        },
    )
    monkeypatch.setattr(
        evaluation, "summarize_circuit_curve", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_interpbench_acdc",
            "--native-root",
            str(native_root),
            "--output",
            str(output),
            "--device",
            "cpu",
        ],
    )
    return native_root, output, record, graph, observed


def test_all_retained_thresholds_enter_selection_even_when_size_coverage_already_exists(
    sweep, monkeypatch
):
    native_root, output, record, graph, observed = sweep
    _write_additional(native_root, 1000, record, [], sweep_metadata=False)
    _write_additional(native_root, 120, record, [0, 1])
    _write_additional(native_root, 200, record, [0])
    _write_additional(output, "1000.0", record, [])
    _write_additional(output, 300, record, [1])
    monkeypatch.setattr(
        evaluation,
        "run_official_baseline_cell",
        lambda **kwargs: pytest.fail("An existing ACDC run must not run again."),
    )

    evaluation.main()

    extra = {
        item.candidate_id: item
        for item in observed
        if item.candidate_id.startswith("threshold_")
    }
    assert set(extra) == {
        "threshold_120",
        "threshold_200",
        "threshold_300",
        "threshold_1000",
    }
    assert len(observed) == 20
    assert raw_binary_scores_from_native_circuit(
        extra["threshold_200"], graph_data=graph
    ).tolist() == [1, 0]
    assert raw_binary_scores_from_native_circuit(
        extra["threshold_300"], graph_data=graph
    ).tolist() == [0, 1]
    result = json.loads((output / "evaluation.json").read_text())
    assert result["additional_thresholds_for_size_coverage"] == [120, 200, 300, 1000]
    assert result["structural_curve"]["points"][-1]["selected_raw_edge_indices"] == [0]
    assert result["structural_curve"]["ground_truth_size"]["candidate_id"] == (
        "threshold_200"
    )


def test_resume_runs_only_missing_thresholds_and_preserves_data_replicate_settings(
    sweep, monkeypatch
):
    _, output, record, _, observed = sweep
    _write_additional(output, 1000, record, [0, 1])
    calls = []

    def produce(**kwargs):
        calls.append(kwargs)
        folder = _write_additional(output, 10000, record, [])
        assert kwargs["output_dir"] == folder
        return json.loads((folder / "result.json").read_text())

    monkeypatch.setattr(evaluation, "run_official_baseline_cell", produce)
    evaluation.main()

    assert len(calls) == 1 and calls[0]["settings"] == {
        **record["settings"],
        "threshold": 10000,
    }
    assert calls[0]["case_id"] == "110" and calls[0]["method_id"] == "acdc"
    assert calls[0]["settings"]["seed"] == 1234 and record["seed"] == 2
    assert [item.candidate_id for item in observed].count("threshold_1000") == 1


@pytest.mark.parametrize("field", ["settings", "sampling", "method_output_kind"])
def test_retained_records_must_match_the_original_cell(sweep, field):
    native_root, output, record, _, _ = sweep
    folder = _write_additional(native_root, 120, record, [])
    retained = json.loads((folder / "result.json").read_text())
    retained[field] = {}
    (folder / "result.json").write_text(json.dumps(retained))
    with pytest.raises(
        ValueError, match="does not match the settings, sampling, or output kind"
    ):
        evaluation._retained_candidates(native_root, output, record)


def test_conflicting_duplicate_thresholds_are_rejected(sweep):
    native_root, output, record, _, _ = sweep
    _write_additional(native_root, 200, record, [0])
    _write_additional(output, 200, record, [1])
    with pytest.raises(ValueError, match="Conflicting"):
        evaluation._retained_candidates(native_root, output, record)
