from __future__ import annotations

import json

import pytest
import torch

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    default_feature_bank_metadata,
    tensor_specs_from_payload,
    write_feature_bank_manifest,
)
from mi.data.feature_bank_dataset import FeatureBankSplit
from mi.graphs.raw_graph_artifact import raw_graph_artifact_hash
from mi.importance.training.graph_learner import (
    preflight_support_pool_contracts,
    select_case_stores,
)
from scripts.preflight_feature_bank import main

DEMO_FEATURE_VERSION = "demo_raw_feature_bank"


def _prompt_payload() -> dict[str, torch.Tensor]:
    return {
        "position_mask": torch.ones(1, 1, dtype=torch.bool),
        "edge_source_state_indices_group_0": torch.tensor([0], dtype=torch.long),
        "edge_dest_state_indices_group_0": torch.tensor([0], dtype=torch.long),
        "source_clean_group_0": torch.ones(1, 1, 1, 2),
        "source_corrupt_group_0": torch.zeros(1, 1, 1, 2),
        "dest_grad_group_0": torch.ones(1, 1, 1, 2),
        "clean_inputs": torch.ones(1, 2, dtype=torch.long),
        "corrupt_inputs": torch.zeros(1, 2, dtype=torch.long),
    }


def _write_case(layout: FeatureBankLayout, *, case_id: str, broken: bool) -> None:
    case_dir = layout.case_dir("interpbench", case_id)
    case_dir.mkdir(parents=True, exist_ok=True)
    graph_payload = {
        "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
        "ground_truth_mask": torch.tensor([1.0]),
        "node_names": ["src", "dst"],
        "num_nodes": 2,
        "num_edges": 1,
        "edge_records": [
            {
                "edge_idx": 0,
                "src_idx": 0,
                "dst_idx": 1,
                "src_name": "src",
                "dst_name": "dst",
                "src_module_name": "src",
                "dst_module_name": "dst",
                "src_head_idx": None,
                "dst_head_idx": None,
                "write_matrix": torch.eye(2),
                "read_matrix": torch.eye(2),
            }
        ],
    }
    torch.save(graph_payload, layout.graph_path("interpbench", case_id))
    train_payload = _prompt_payload()
    val_payload = _prompt_payload()
    if broken:
        del val_payload["dest_grad_group_0"]
    torch.save(
        train_payload,
        layout.pool_path("interpbench", case_id, FeatureBankPool.TRAIN_SUPPORT),
    )
    torch.save(
        val_payload,
        layout.pool_path("interpbench", case_id, FeatureBankPool.VAL_SUPPORT),
    )
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id=case_id,
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=2,
            num_edges=1,
            graph_hash=raw_graph_artifact_hash(graph_payload),
        ),
        shards=(
            FeatureBankShard(
                pool=FeatureBankPool.TRAIN_SUPPORT,
                relative_path="train_support.pt",
                example_count=1,
                tensors=tensor_specs_from_payload(train_payload),
            ),
            FeatureBankShard(
                pool=FeatureBankPool.VAL_SUPPORT,
                relative_path="val_support.pt",
                example_count=1,
                tensors=tensor_specs_from_payload(val_payload),
            ),
        ),
        metadata=default_feature_bank_metadata(),
    )
    write_feature_bank_manifest(layout, manifest)


def test_preflight_line_graph_feature_bank_reports_bad_cases(
    tmp_path, monkeypatch, capsys
):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    _write_case(layout, case_id="broken", broken=True)
    monkeypatch.setattr(
        "scripts.preflight_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean", "broken"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
            "--no-require-curated-atb",
        ],
    )

    with pytest.raises(SystemExit, match="Support pool checks failed"):
        main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["n_cases"] == 2
    assert payload["n_graph_hash_present"] == 2
    assert payload["n_bad_cases"] == 1
    assert payload["bad_cases"][0]["case_id"] == "broken"
    assert "broken" in payload["preflight_error"]


def test_preflight_line_graph_feature_bank_reports_missing_expected_staged_cases(
    tmp_path,
    monkeypatch,
    capsys,
):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="3", broken=False)
    monkeypatch.setattr(
        "scripts.preflight_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["3", "132"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
        ],
    )

    with pytest.raises(SystemExit, match="Missing case IDs: 132"):
        main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["expected_case_ids"] == ["3", "132"]
    assert payload["missing_expected_case_ids"] == ["132"]
    assert payload["n_missing_expected_cases"] == 1
    assert payload["required_curated_atb_error"]


def test_preflight_line_graph_feature_bank_can_report_missing_cases_without_failing(
    tmp_path,
    monkeypatch,
    capsys,
):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="3", broken=False)
    monkeypatch.setattr(
        "scripts.preflight_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["3", "132"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
            "--no-require-curated-atb",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["missing_expected_case_ids"] == ["132"]
    assert payload["required_curated_atb_error"] == ""
    assert payload["preflight_error"] == ""


def test_preflight_support_pool_contracts_accepts_no_edge_topology(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    stores = select_case_stores(layout, benchmark="interpbench", case_ids=["clean"])

    result = preflight_support_pool_contracts(
        stores,
        splits=(FeatureBankSplit.TRAIN, FeatureBankSplit.VAL),
        require_no_edge_topology=True,
    )

    assert result is None


def test_preflight_line_graph_feature_bank_clean_bank_passes_guards(
    tmp_path,
    monkeypatch,
    capsys,
):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    monkeypatch.setattr(
        "scripts.preflight_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["n_bad_cases"] == 0
    assert payload["preflight_error"] == ""


def test_preflight_line_graph_feature_bank_reports_no_edge_topology_failure(
    tmp_path,
    monkeypatch,
    capsys,
):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    monkeypatch.setattr(
        "scripts.preflight_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean"],
    )

    def _raise_line_graph(*_args, **_kwargs):
        raise RuntimeError("Forced failure of the directed line graph without edges.")

    monkeypatch.setattr(
        "mi.importance.training.graph_learner.build_directed_line_graph",
        _raise_line_graph,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
            "--no-require-curated-atb",
        ],
    )

    with pytest.raises(SystemExit, match="Support pool checks failed"):
        main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["n_bad_cases"] == 1
    assert payload["bad_cases"][0]["case_id"] == "clean"
    assert "directed line graph" in payload["bad_cases"][0]["error"]
