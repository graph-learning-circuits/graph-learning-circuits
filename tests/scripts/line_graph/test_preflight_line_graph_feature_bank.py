from __future__ import annotations

import json
import os

import pytest
import torch

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    default_line_graph_feature_metadata,
    tensor_specs_from_payload,
    write_feature_bank_manifest,
)
from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.graphs.raw_graph_artifact import raw_graph_artifact_hash
from mi.importance.training.line_graph_experiment import (
    preflight_support_pool_contracts,
    select_case_stores,
)
from scripts.line_graph.preflight_line_graph_feature_bank import (
    HF_OFFLINE_ENV_VARS,
    _load_hf_tokenizer_without_weights,
    _probe_edge_pruning_task_inputs,
    main,
)

DEMO_FEATURE_VERSION = "demo_raw_feature_bank"


class _FakeMibTask:
    """Minimal stand-in for a weights-free MIB task in Edge-Pruning guard tests."""

    def __init__(self, *, tokenizer: object | None = object()) -> None:
        self.tokenizer = tokenizer
        self.hf_model_name = "fake/model"
        self.dataset_requests: list[tuple[str, int | None]] = []

    def get_dataset(self, *, split: str, num_examples: int | None) -> list[int]:
        self.dataset_requests.append((split, num_examples))
        return [0] * (1 if num_examples is None else num_examples)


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
    torch.save(train_payload, layout.pool_path("interpbench", case_id, FeatureBankPool.TRAIN_SUPPORT))
    torch.save(val_payload, layout.pool_path("interpbench", case_id, FeatureBankPool.VAL_SUPPORT))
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
        metadata=default_line_graph_feature_metadata(),
    )
    write_feature_bank_manifest(layout, manifest)


def test_preflight_line_graph_feature_bank_reports_bad_cases(tmp_path, monkeypatch, capsys):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    _write_case(layout, case_id="broken", broken=True)
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean", "broken"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
            "--no-require-curated-atb",
        ],
    )

    with pytest.raises(SystemExit, match="Support-pool contract failures were found"):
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
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["3", "132"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
        ],
    )

    with pytest.raises(SystemExit, match="Missing cached case IDs: 132"):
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
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["3", "132"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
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

    # Builds both no-edge representations and checks the emptied-edge invariants.
    result = preflight_support_pool_contracts(
        stores,
        splits=(LineGraphSplit.TRAIN, LineGraphSplit.VAL),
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
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean"],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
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
    assert payload["check_edge_pruning_inputs"] is False
    assert payload["edge_pruning_task_ids"] == []
    assert payload["edge_pruning_error"] == ""


def test_preflight_line_graph_feature_bank_reports_no_edge_topology_failure(
    tmp_path,
    monkeypatch,
    capsys,
):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean"],
    )

    def _raise_heterograph(*_args, **_kwargs):
        raise RuntimeError("forced no-edge heterograph failure")

    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.build_structural_heterograph",
        _raise_heterograph,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
            "--no-require-curated-atb",
        ],
    )

    with pytest.raises(SystemExit, match="Support-pool contract failures were found"):
        main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["n_bad_cases"] == 1
    assert payload["bad_cases"][0]["case_id"] == "clean"
    assert "structural_heterograph" in payload["bad_cases"][0]["error"]


def test_preflight_edge_pruning_guard_off_by_default(tmp_path, monkeypatch, capsys):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean"],
    )

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("edge-pruning loaders must not run without the flag")

    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.validate_native_mib_repo",
        _fail_if_called,
    )
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.load_mib_task",
        _fail_if_called,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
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
    assert payload["check_edge_pruning_inputs"] is False
    assert payload["edge_pruning_task_ids"] == []
    assert payload["edge_pruning_error"] == ""


def test_preflight_edge_pruning_guard_reports_clean_inputs(tmp_path, monkeypatch, capsys):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.validate_native_mib_repo",
        lambda native_repo: native_repo,
    )
    probed: list[tuple[str, object]] = []
    offline_env_during_probe: list[tuple[str | None, ...]] = []

    def _fake_load(task_id, **kwargs):
        probed.append((task_id, kwargs.get("load_model")))
        offline_env_during_probe.append(
            tuple(os.environ.get(name) for name in HF_OFFLINE_ENV_VARS)
        )
        return _FakeMibTask()

    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.load_mib_task",
        _fake_load,
    )
    for name in HF_OFFLINE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
            "--check-edge-pruning-inputs",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["check_edge_pruning_inputs"] is True
    assert payload["edge_pruning_task_ids"] == [
        "gpt2_ioi",
        "qwen2.5_ioi",
        "qwen2.5_mcqa",
    ]
    assert payload["edge_pruning_error"] == ""
    assert payload["preflight_error"] == ""
    assert {task_id for task_id, _ in probed} == {
        "gpt2_ioi",
        "qwen2.5_ioi",
        "qwen2.5_mcqa",
    }
    # Every task is probed weights-free (load_model=False) to respect compute limits.
    assert all(load_model is False for _task_id, load_model in probed)
    # Every probe runs with Hugging Face offline mode forced on, so the guard
    # can only pass on already-staged assets, and the switches are restored
    # (here: removed again) once the preflight finishes.
    assert offline_env_during_probe == [("1", "1", "1")] * len(probed)
    assert all(os.environ.get(name) is None for name in HF_OFFLINE_ENV_VARS)


def test_probe_edge_pruning_task_inputs_attaches_tokenizer_without_weights(monkeypatch):
    # When the weights-free task loader leaves the tokenizer unset, the probe
    # must attach one through the local-only tokenizer path and still request
    # the canonical discovery and evaluation datasets.
    task = _FakeMibTask(tokenizer=None)
    tokenizer_sentinel = object()
    tokenizer_requests: list[str] = []

    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.load_mib_task",
        lambda task_id, **_kwargs: task,
    )

    def _fake_tokenizer_loader(model_name):
        tokenizer_requests.append(model_name)
        return tokenizer_sentinel

    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank."
        "_load_hf_tokenizer_without_weights",
        _fake_tokenizer_loader,
    )

    _probe_edge_pruning_task_inputs("gpt2_ioi")

    assert tokenizer_requests == ["fake/model"]
    assert task.tokenizer is tokenizer_sentinel
    assert task.dataset_requests == [("train", 100), ("validation", None)]


def test_load_hf_tokenizer_without_weights_is_local_only(monkeypatch):
    # The tokenizer probe must pass local_files_only=True so a cache miss fails
    # instead of downloading; the guard proves inputs were staged.
    captured: list[tuple[str, dict[str, object]]] = []

    def _fake_from_pretrained(model_name, **kwargs):
        captured.append((model_name, kwargs))
        return object()

    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        _fake_from_pretrained,
    )

    _load_hf_tokenizer_without_weights("gpt2")

    assert len(captured) == 1
    _model_name, kwargs = captured[0]
    assert kwargs.get("local_files_only") is True


def test_preflight_edge_pruning_guard_fails_on_missing_native_repo(
    tmp_path,
    monkeypatch,
    capsys,
):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean"],
    )

    def _raise_missing(_native_repo):
        raise FileNotFoundError("native scripts absent")

    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.validate_native_mib_repo",
        _raise_missing,
    )

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("loadability probe must be skipped when the repo is missing")

    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.load_mib_task",
        _fail_if_called,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
            "--check-edge-pruning-inputs",
        ],
    )

    with pytest.raises(SystemExit, match="native repo missing"):
        main()

    payload = json.loads(capsys.readouterr().out)
    assert "native repo missing" in payload["edge_pruning_error"]
    assert "native repo missing" in payload["preflight_error"]


def test_preflight_edge_pruning_guard_reports_unloadable_task(
    tmp_path,
    monkeypatch,
    capsys,
):
    layout = FeatureBankLayout(tmp_path)
    _write_case(layout, case_id="clean", broken=False)
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["clean"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.validate_native_mib_repo",
        lambda native_repo: native_repo,
    )

    def _fake_load(task_id, **_kwargs):
        if task_id == "gpt2_ioi":
            raise RuntimeError("dataset shard missing from HF cache")
        return _FakeMibTask()

    monkeypatch.setattr(
        "scripts.line_graph.preflight_line_graph_feature_bank.load_mib_task",
        _fake_load,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preflight_line_graph_feature_bank.py",
            "--feature-bank-root",
            str(tmp_path),
            "--benchmark",
            "interpbench",
            "--splits",
            "train,val",
            "--check-edge-pruning-inputs",
        ],
    )

    with pytest.raises(SystemExit, match="staged inputs missing/unloadable"):
        main()

    payload = json.loads(capsys.readouterr().out)
    assert "gpt2_ioi" in payload["edge_pruning_error"]
    assert payload["edge_pruning_task_ids"] == [
        "gpt2_ioi",
        "qwen2.5_ioi",
        "qwen2.5_mcqa",
    ]
