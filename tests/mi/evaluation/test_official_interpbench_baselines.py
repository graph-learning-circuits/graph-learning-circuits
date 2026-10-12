from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mi.evaluation import official_interpbench_api as official_api
from mi.evaluation import official_interpbench_baselines as official


@pytest.fixture(autouse=True)
def allocated_cuda_for_unit_tests(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mock CUDA placement for CPU adapter tests."""
    if request.node.get_closest_marker("requires_data") is not None:
        return
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)


@dataclass(frozen=True)
class _FakeNode:
    name: str
    index: int | None = None


class _FakeConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        for name, value in kwargs.items():
            setattr(self, name, value)


def _native_circuit() -> SimpleNamespace:
    source = _FakeNode("blocks.0.attn.hook_result", 0)
    query = _FakeNode("blocks.1.hook_q_input", 1)
    value = _FakeNode("blocks.1.hook_v_input", 1)
    return SimpleNamespace(
        nodes={source, query, value}, edges={(source, query), (source, value)}
    )


class _FakeRunner:
    calls: list[tuple[str, Any, _FakeConfig, Any]] = []
    process_states: list[tuple[Path, str | None]] = []
    events: list[str] = []
    runner_id = "base"

    def __init__(self, case: Any, *, config: _FakeConfig) -> None:
        self.case = case
        self.config = config

    def run_using_model_loader(self, model_loader: Any) -> tuple[Any, Any]:
        type(self).events.append("prepare")
        type(self).calls.append(
            (type(self).runner_id, self.case, self.config, model_loader)
        )
        type(self).process_states.append((Path.cwd(), os.environ.get("WANDB_DIR")))
        if type(self).runner_id == "sp":
            requested = int(1.2 * self.config.data_size)
            self.case.get_clean_data(max_samples=requested)
            self.case.get_corrupted_data(max_samples=requested)
        circuit = self.run(model_loader)
        type(self).events.append("evaluate")
        node_a = _FakeNode("a", 0)
        node_b = _FakeNode("b")
        evaluation = SimpleNamespace(
            nodes=SimpleNamespace(
                true_positive={node_b, node_a},
                false_positive=set(),
                false_negative=set(),
                true_negative=set(),
                tpr=1.0,
                fpr="N/A",
            ),
            edges=SimpleNamespace(
                true_positive={(node_a, node_b)},
                false_positive=set(),
                false_negative=set(),
                true_negative={(node_b, node_a)},
                tpr=1.0,
                fpr=0.0,
            ),
        )
        return circuit, evaluation

    def run(self, model_loader: Any) -> Any:
        type(self).events.append("run")
        if type(self).runner_id == "sp":
            type(self).training_started = True
        return _native_circuit()


class _FakeEAPRunner(_FakeRunner):
    calls: list[tuple[str, Any, _FakeConfig, Any]] = []
    process_states: list[tuple[Path, str | None]] = []
    events: list[str] = []
    runner_id = "eap"

    def run(self, model_loader: Any) -> Any:
        type(self).events.append("run")
        mask_gradient_prune_scores(model=model_loader)
        return _native_circuit()


def mask_gradient_prune_scores(**kwargs: Any) -> dict[str, object]:
    """Stand in for the function that the InterpBench runner imports."""
    _FakeEAPRunner.events.append("score")
    return {"model": kwargs["model"]}


class _FakeACDCRunner(_FakeRunner):
    calls: list[tuple[str, Any, _FakeConfig, Any]] = []
    process_states: list[tuple[Path, str | None]] = []
    events: list[str] = []
    runner_id = "acdc"

    def run_using_model_loader(self, model_loader: Any) -> tuple[Any, Any]:
        self.case.get_clean_data(max_samples=self.config.data_size)
        self.case.get_corrupted_data(max_samples=self.config.data_size)
        return super().run_using_model_loader(model_loader)


class _FakeSPRunner(_FakeRunner):
    calls: list[tuple[str, Any, _FakeConfig, Any]] = []
    process_states: list[tuple[Path, str | None]] = []
    events: list[str] = []
    training_started = False
    runner_id = "sp"

    def run(self, model_loader: Any) -> Any:
        model = _SPModel()
        trainer = train_edge_sp if self.config.edgewise else train_sp
        trainer(
            args=self.config,
            masked_model=model,
            all_task_things=SimpleNamespace(
                validation_metric=lambda values: values.square().mean()
            ),
        )
        return super().run(model_loader)


class _SPModel(torch.nn.Module):
    beta, gamma, zeta = 2 / 3, -0.1, 1.1

    def __init__(self):
        super().__init__()
        self.gates = torch.nn.Parameter(torch.tensor([[-0.5, 0.5]]))
        self._mask_logits_dict = {"blocks.0.attn.hook_q": self.gates}
        self._mask_parameter_dict = {"blocks.0.hook_q_input": self.gates}
        self.hook_point_to_parents = {"blocks.0.hook_q_input": ["hook_embed"]}

    def regularization_loss(self):
        return self.gates.sigmoid().mean()


def train_sp(*, args, masked_model, all_task_things):
    for _ in range(args.epochs):
        fidelity = all_task_things.validation_metric(
            masked_model.gates + torch.rand_like(masked_model.gates)
        )
        loss = fidelity + args.lambda_reg * masked_model.regularization_loss()
        loss.backward()
        with torch.no_grad():
            masked_model.gates -= args.lr * masked_model.gates.grad
            masked_model.gates.grad = None
    all_task_things.validation_metric(masked_model.gates)
    return masked_model, {}


train_edge_sp = train_sp


class _FakeDataset:
    def __init__(self, size: int) -> None:
        self.inputs = [object()] * size
        self.targets = [object()] * size

    def __len__(self) -> int:
        return len(self.inputs)

    def get_inputs(self) -> list[object]:
        return self.inputs

    def get_targets(self) -> list[object]:
        return self.targets


class _FakeCase:
    def __init__(
        self,
        case_id: str = "3",
        *,
        returned_offset: int = -1,
        categorical: bool = False,
    ) -> None:
        self.case_id = case_id
        self.returned_offset = returned_offset
        self.categorical = categorical

    def get_name(self) -> str:
        return self.case_id

    def is_categorical(self) -> bool:
        return self.categorical

    def get_clean_data(self, *, max_samples: int) -> _FakeDataset:
        return _FakeDataset(max_samples + self.returned_offset)

    def get_corrupted_data(self, *, max_samples: int) -> _FakeDataset:
        return _FakeDataset(max_samples + self.returned_offset)


class _CategoricalIdDataset:
    def __init__(self, targets: torch.Tensor) -> None:
        self.inputs = torch.zeros(targets.shape, dtype=torch.long)
        self.targets = targets

    def __len__(self) -> int:
        return len(self.inputs)

    def get_inputs(self) -> torch.Tensor:
        return self.inputs

    def get_targets(self) -> torch.Tensor:
        return self.targets


class _CategoricalIdCase:
    def __init__(self, targets: torch.Tensor, *, num_classes: int) -> None:
        self.dataset = _CategoricalIdDataset(targets)
        self.num_classes = num_classes

    def is_categorical(self) -> bool:
        return True

    def get_hl_model(self, *, device: str) -> Any:
        assert device == "cpu"
        return SimpleNamespace(cfg=SimpleNamespace(d_vocab_out=self.num_classes))

    def get_clean_data(self, *, max_samples: int) -> _CategoricalIdDataset:
        assert max_samples == len(self.dataset)
        return self.dataset

    def get_corrupted_data(self, *, max_samples: int) -> _CategoricalIdDataset:
        assert max_samples == len(self.dataset)
        return self.dataset


def _baseline_config(
    tmp_path: Path,
    *,
    method_id: str = "eap",
    **overrides: object,
) -> official.OfficialInterpBenchBaselineConfig:
    default_threshold = 0.025 if method_id == "acdc" else None
    values: dict[str, object] = {
        "method_id": method_id,
        "output_root": tmp_path / "output",
        "device": "cuda:0",
        "data_size": 10,
        "seed": 42,
        "threshold": default_threshold,
        "integrated_grad_steps": 10,
        "sp_epochs": 3000,
        "sp_learning_rate": 0.01,
        "sp_regularization": 1.0,
    }
    values.update(overrides)
    return official.OfficialInterpBenchBaselineConfig(**values)


@pytest.mark.parametrize("edgewise", [False, True])
def test_sp_retention_preserves_training_and_rng(tmp_path, edgewise):
    original = train_sp
    config = SimpleNamespace(epochs=3, lambda_reg=0.2, lr=0.01)
    data = SimpleNamespace(validation_metric=lambda values: values.square().mean())
    control = _SPModel()
    torch.manual_seed(12)
    original(args=config, masked_model=control, all_task_things=data)
    expected_rng = torch.random.get_rng_state()
    observed = _SPModel()
    torch.manual_seed(12)
    method = (
        "subnetwork_probing_edgewise" if edgewise else "subnetwork_probing_nodewise"
    )
    with official._retain_sp_training(_FakeSPRunner, method, tmp_path):
        trainer = train_edge_sp if edgewise else train_sp
        trainer(args=config, masked_model=observed, all_task_things=data)
        assert not (tmp_path / "native_gates.pt").exists()
    assert torch.equal(expected_rng, torch.random.get_rng_state())
    assert torch.equal(control.gates, observed.gates)
    assert "regularization_loss" not in vars(observed)
    retained = torch.load(tmp_path / "native_gates.pt", weights_only=True)
    assert retained["training_losses"].shape == (3, 2)
    assert set(retained["trajectory"]) == {0, 3}
    assert torch.equal(next(iter(retained["trajectory"][3].values())), observed.gates)
    assert torch.equal(next(iter(retained["logits"].values())), observed.gates)
    assert retained["parents"] == (observed.hook_point_to_parents if edgewise else {})
    assert train_sp is original


def test_sp_observers_restore_callbacks_after_failure(tmp_path, monkeypatch):
    import sys

    model = _SPModel()
    metric = lambda values: values.square().mean()
    data = SimpleNamespace(validation_metric=metric)

    def fail(**kwargs):
        raise RuntimeError("trainer failed")

    monkeypatch.setattr(sys.modules[__name__], "train_sp", fail)
    with pytest.raises(RuntimeError, match="trainer failed"):
        with official._retain_sp_training(
            _FakeSPRunner, "subnetwork_probing_nodewise", tmp_path
        ):
            train_sp(args=SimpleNamespace(), masked_model=model, all_task_things=data)
    assert data.validation_metric is metric
    assert "regularization_loss" not in vars(model)
    assert train_sp is fail


def test_official_case_proxy_presents_integer_targets_as_upstream_one_hot() -> None:
    target_ids = torch.tensor(
        [
            [-100, 1, 2, 3, 4, 5],
            [-100, 18, 17, 16, 15, 14],
        ]
    )
    case = _CategoricalIdCase(target_ids, num_classes=19)
    proxied = official._OfficialCategoricalCaseProxy(case).get_clean_data(max_samples=2)

    targets = proxied.get_targets()
    assert len(proxied) == 2
    assert targets.shape == (2, 6, 19)
    assert torch.equal(targets.argmax(dim=-1)[:, 0], torch.zeros(2, dtype=torch.long))
    assert torch.equal(targets.argmax(dim=-1)[:, 1:], target_ids[:, 1:])
    assert proxied.get_inputs() is case.dataset.inputs

    case.dataset.targets[0, 3] = -100
    with pytest.raises(ValueError, match="masked categorical targets after BOS"):
        official._OfficialCategoricalCaseProxy(case).get_clean_data(max_samples=2)


@pytest.fixture
def fake_official_api(monkeypatch: pytest.MonkeyPatch) -> Any:
    for runner_class in (_FakeEAPRunner, _FakeACDCRunner, _FakeSPRunner):
        runner_class.calls.clear()
        runner_class.process_states.clear()
        runner_class.events.clear()
    _FakeSPRunner.training_started = False
    api = official_api.OfficialInterpBenchApi(
        eap_config_class=_FakeConfig,
        eap_runner_class=_FakeEAPRunner,
        acdc_config_class=_FakeConfig,
        acdc_runner_class=_FakeACDCRunner,
        sp_config_class=_FakeConfig,
        sp_runner_class=_FakeSPRunner,
        get_cases=lambda **kwargs: [],
        patchable_model=lambda *args, **kwargs: None,
        tl_acdc_correspondence_class=object,
        circuit_class=object,
        circuit_node_class=_FakeNode,
        build_circuit=lambda *args, **kwargs: None,
        build_from_acdc_correspondence=lambda *args, **kwargs: None,
        calculate_fpr_and_tpr=lambda *args, **kwargs: None,
        evaluate_hypothesis_circuit=lambda *args, **kwargs: None,
        prepare_circuit_for_evaluation=lambda *args, **kwargs: None,
        get_gt_circuit=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        official,
        "_load_official_interpbench_api",
        lambda _method_id=None: api,
    )
    return api


class _FakeStagedCase:
    """A case whose correspondence records how the loader asked for it."""

    def __init__(self, case_id: str = "3") -> None:
        self.case_id = case_id
        self.correspondence_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def get_name(self) -> str:
        return self.case_id

    def get_correspondence(self, *args: Any, **kwargs: Any) -> str:
        self.correspondence_calls.append((args, dict(kwargs)))
        return "correspondence"


def test_staged_model_loader_reads_the_staged_case_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_calls: list[tuple[str, str]] = []

    def load_interpbench_task(case_id: str, device: str = "cpu") -> SimpleNamespace:
        task_calls.append((case_id, device))
        return SimpleNamespace(model="staged-model")

    monkeypatch.setattr(
        "mi.data.interpbench.load_interpbench_task", load_interpbench_task
    )
    case = _FakeStagedCase("3")
    loader = official.StagedInterpBenchModelLoader(case)

    correspondence, model = loader.load_ll_model_and_correspondence(
        device="cuda:0",
        output_dir="unused",
        same_size=False,
        use_pos_embed=False,
    )

    assert (correspondence, model) == ("correspondence", "staged-model")
    assert task_calls == [("3", "cuda:0")]
    # The runners' correspondence keywords reach the case unchanged.
    assert case.correspondence_calls == [((), {"use_pos_embed": False})]
    # The InterpBench runners derive their output directories from this name.
    assert str(loader) == loader.get_output_suffix() == "interp_bench"


def test_staged_model_loader_refuses_same_size_models() -> None:
    loader = official.StagedInterpBenchModelLoader(_FakeStagedCase("3"))

    with pytest.raises(ValueError, match="Expected same_size=False"):
        loader.load_ll_model_and_correspondence(device="cuda:0", same_size=True)


@pytest.mark.parametrize(
    (
        "method_id",
        "expected_runner",
        "expected_integrated_grad_steps",
        "expected_edgewise",
    ),
    [
        ("eap", _FakeEAPRunner, None, None),
        ("eap_ig", _FakeEAPRunner, 10, None),
        ("acdc", _FakeACDCRunner, None, None),
        ("subnetwork_probing_nodewise", _FakeSPRunner, None, False),
        ("subnetwork_probing_edgewise", _FakeSPRunner, None, True),
    ],
)
def test_dispatches_only_through_official_model_loader_entrypoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_official_api: Any,
    method_id: str,
    expected_runner: type[_FakeRunner],
    expected_integrated_grad_steps: int | None,
    expected_edgewise: bool | None,
) -> None:
    synchronize_calls: list[torch.device] = []

    def synchronize(device: torch.device) -> None:
        synchronize_calls.append(device)
        expected_runner.events.append("sync")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test-gpu")
    elapsed_values = iter((10.0, 11.0, 13.5, 15.0))
    monkeypatch.setattr(official.time, "perf_counter", lambda: next(elapsed_values))
    output_root = tmp_path / f"output-{method_id}"
    previous_cwd = Path.cwd()
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "outer-wandb"))

    result = official.run_official_interpbench_baseline(
        case=_FakeCase(),
        config=_baseline_config(
            tmp_path,
            method_id=method_id,
            output_root=output_root,
            data_size=10,
            integrated_grad_steps=10,
            sp_epochs=3000,
            sp_learning_rate=0.02,
            sp_regularization=0.3,
            threshold=0.025,
        ),
    )

    assert synchronize_calls == [torch.device("cuda:0")] * 4
    expected_method_events = ["run"]
    if method_id in {"eap", "eap_ig"}:
        expected_method_events.append("score")
    assert expected_runner.events == [
        "sync",
        "prepare",
        "sync",
        *expected_method_events,
        "sync",
        "evaluate",
        "sync",
    ]
    assert result.runtime_seconds == 5.0
    assert result.method_runtime_seconds == 2.5
    assert result.case_id == "3"
    assert output_root.is_dir()
    native = json.loads((output_root / "native_circuit.json").read_text())
    assert {edge["target"]["name"] for edge in native["edges"]} == {
        "blocks.1.hook_q_input",
        "blocks.1.hook_v_input",
    }
    assert len(expected_runner.calls) == 1
    _, _, official_config, loader = expected_runner.calls[0]
    assert isinstance(loader, official.StagedInterpBenchModelLoader)
    assert loader.case.get_name() == "3"
    assert result.model_loader_class == "StagedInterpBenchModelLoader"
    assert official_config.kwargs["device"] == "cuda:0"
    assert official_config.kwargs["output_dir"] == str(output_root.resolve())
    assert official_config.kwargs["using_wandb"] is False
    assert official_config.kwargs["data_size"] == 10
    assert official_config.kwargs["seed"] == 42
    assert official_config.kwargs["same_size"] is False
    if method_id == "subnetwork_probing_edgewise":
        assert expected_runner.process_states == [
            (output_root.resolve(), str(output_root.resolve()))
        ]
        assert Path.cwd() == previous_cwd
        assert os.environ["WANDB_DIR"] == str(tmp_path / "outer-wandb")
    elif method_id == "subnetwork_probing_nodewise":
        assert expected_runner.process_states == [
            (previous_cwd, str(tmp_path / "outer-wandb"))
        ]
    if method_id == "acdc":
        assert official_config.kwargs["threshold"] == 0.025
    if method_id in {"eap", "eap_ig"}:
        assert official_config.kwargs["threshold"] == 0.025
        assert (
            official_config.kwargs["integrated_grad_steps"]
            == expected_integrated_grad_steps
        )
        assert official_config.kwargs["edge_count"] is None
    if method_id.startswith("subnetwork_probing_"):
        assert "threshold" not in official_config.kwargs
        assert official_config.kwargs["edgewise"] is expected_edgewise
        assert official_config.kwargs["epochs"] == 3000
        assert official_config.kwargs["lr"] == 0.02
        assert official_config.kwargs["lambda_reg"] == 0.3
        assert official_config.kwargs["metric"] == "l2"
        assert official_config.kwargs["wandb_mode"] == "disabled"
        assert official_config.kwargs["wandb_dir"] == str(
            output_root.resolve() / "wandb"
        )


@pytest.mark.parametrize(
    ("method_id", "expected_integrated_grad_steps"),
    [("eap", None), ("eap_ig", 10)],
)
def test_eap_times_complete_official_scores_before_thresholding_or_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_official_api: Any,
    method_id: str,
    expected_integrated_grad_steps: int | None,
) -> None:
    raw_graph = SimpleNamespace(num_edges=2)
    synchronize_calls: list[torch.device] = []
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda device: (
            synchronize_calls.append(device),
            _FakeEAPRunner.events.append("sync"),
        ),
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test-gpu")
    elapsed = iter((10.0, 12.5))
    monkeypatch.setattr(official.time, "perf_counter", lambda: next(elapsed))
    monkeypatch.setattr(
        official,
        "_materialize_official_attribution_output",
        lambda **kwargs: (raw_graph, torch.tensor([0.25, -0.5])),
    )

    result = official.run_official_interpbench_baseline(
        case=_FakeCase(),
        config=_baseline_config(
            tmp_path,
            method_id=method_id,
            output_root=tmp_path / f"output-{method_id}",
            integrated_grad_steps=10,
        ),
    )

    assert isinstance(result, official.OfficialInterpBenchAttributionResult)
    assert result.raw_graph is raw_graph
    assert result.scores.tolist() == [0.25, -0.5]
    assert result.method_runtime_seconds == 2.5
    assert synchronize_calls == [torch.device("cuda:0")] * 2
    assert _FakeEAPRunner.events == [
        "prepare",
        "run",
        "sync",
        "score",
        "sync",
    ]
    assert "evaluate" not in _FakeEAPRunner.events
    assert len(_FakeEAPRunner.calls) == 1
    official_config = _FakeEAPRunner.calls[0][2]
    assert official_config.kwargs["threshold"] is None
    assert official_config.kwargs["edge_count"] is None
    assert (
        official_config.kwargs["integrated_grad_steps"]
        == expected_integrated_grad_steps
    )
    serialized = result.to_dict()
    assert serialized["method_runtime"]["scope"] == (
        "official_eap.mask_gradient_prune_scores"
    )
    assert serialized["method_output"] == {
        "kind": "complete_raw_edge_score_vector",
        "edge_count": 2,
        "threshold": None,
        "edge_count_selection": None,
    }
    assert "official_evaluation" not in serialized


def test_subnetwork_probing_uses_published_case_metric(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_official_api: Any,
) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test-gpu")

    official.run_official_interpbench_baseline(
        case=_FakeCase(categorical=True),
        config=_baseline_config(
            tmp_path,
            method_id="subnetwork_probing_nodewise",
        ),
    )

    assert _FakeSPRunner.calls[0][2].kwargs["metric"] == "kl"


def test_result_serializes_only_official_discrete_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_official_api: Any,
) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test-gpu")
    result = official.run_official_interpbench_baseline(
        case=_FakeCase(),
        config=_baseline_config(
            tmp_path,
            method_id="subnetwork_probing_nodewise",
            output_root=tmp_path / "output",
            data_size=11,
        ),
    ).to_dict()

    assert result["official_runner"] == {
        "class": "_FakeSPRunner",
        "config_class": "_FakeConfig",
        "model_loader_class": "StagedInterpBenchModelLoader",
        "entrypoint": "run_using_model_loader",
        "model_source": "staged_interpbench_case_files",
        "variant_config": {"edgewise": False},
    }
    assert "model_artifacts" not in result
    assert result["reported_variant"] == "nodewise"
    assert result["runtime"] == {
        "scope": "official_runner.run_using_model_loader",
        "synchronized_cuda": True,
        "seconds": result["runtime"]["seconds"],
    }
    assert result["method_runtime"] == {
        "scope": "official_runner.run",
        "synchronized_cuda": True,
        "seconds": result["method_runtime"]["seconds"],
        "prepared_inputs_outside_timed_interval": True,
        "official_evaluation_outside_timed_interval": True,
    }
    assert "circuit" not in result
    assert result["sampling"] == {
        "official_data_size": 11,
        "runner_config_seed": 42,
        "case_sampling_seed_scope": "official_case_defaults",
        "observed_clean_request": {
            "requested_max_samples": 13,
            "dataset_examples": 12,
            "input_examples": 12,
            "target_examples": 12,
        },
        "observed_corrupted_request": {
            "requested_max_samples": 13,
            "dataset_examples": 12,
            "input_examples": 12,
            "target_examples": 12,
        },
        "observed_native_sp_slices": {
            "training_clean_examples": 11,
            "training_corrupted_examples": 11,
            "heldout_clean_examples": 1,
            "heldout_corrupted_examples": 1,
        },
    }
    assert result["official_evaluation"]["nodes"]["true_positive"] == [
        {"name": "a", "index": 0},
        {"name": "b", "index": None},
    ]
    assert result["official_evaluation"]["nodes"]["true_positive_count"] == 2
    assert result["official_evaluation"]["nodes"]["fpr"] == "N/A"
    assert result["official_evaluation"]["edges"]["true_positive"] == [
        {
            "source": {"name": "a", "index": 0},
            "target": {"name": "b", "index": None},
        }
    ]
    serialized = json.dumps(result, sort_keys=True)
    for forbidden_field in ("auroc", "raw_scores"):
        assert forbidden_field not in serialized


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1"])
def test_rejects_any_device_other_than_exact_cuda_zero(
    tmp_path: Path,
    device: str,
) -> None:
    with pytest.raises(ValueError, match="require device 'cuda:0'"):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(
                tmp_path,
                device=device,
            ),
        )


def test_requires_exactly_one_visible_cuda_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    with pytest.raises(RuntimeError, match="exactly one visible CUDA GPU"):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(tmp_path),
        )


def test_refuses_to_reuse_an_existing_output_root(tmp_path: Path) -> None:
    output_root = tmp_path / "existing"
    output_root.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(
                tmp_path,
                output_root=output_root,
            ),
        )


@pytest.mark.parametrize(
    ("method_id", "overrides", "message"),
    [
        ("eap", {"threshold": True}, "threshold must be finite"),
        (
            "subnetwork_probing_nodewise",
            {"sp_learning_rate": True},
            "sp_learning_rate must be finite and positive",
        ),
        (
            "subnetwork_probing_edgewise",
            {"sp_regularization": False},
            "sp_regularization must be finite and nonnegative",
        ),
    ],
)
def test_rejects_invalid_configuration(
    tmp_path: Path,
    method_id: str,
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(
                tmp_path,
                method_id=method_id,
                **overrides,
            ),
        )


@pytest.mark.parametrize("integrated_grad_steps", [0, -1])
def test_eap_ig_requires_positive_integrated_gradient_steps(
    tmp_path: Path,
    integrated_grad_steps: int,
) -> None:
    with pytest.raises(ValueError, match="must be a positive integer"):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(
                tmp_path,
                method_id="eap_ig",
                integrated_grad_steps=integrated_grad_steps,
            ),
        )


@pytest.mark.parametrize(
    ("method_id", "overrides"),
    [
        ("eap_ig", {"integrated_grad_steps": 5}),
        ("subnetwork_probing_nodewise", {"sp_epochs": 300}),
    ],
)
def test_shared_adapter_accepts_positive_nonstudy_settings(
    tmp_path: Path,
    method_id: str,
    overrides: dict[str, int],
) -> None:
    official._validate_config(
        _baseline_config(
            tmp_path,
            method_id=method_id,
            **overrides,
        )
    )


def test_subnetwork_probing_requires_the_minimum_configured_data_size(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="at least 5 for Subnetwork Probing"):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(
                tmp_path,
                method_id="subnetwork_probing_nodewise",
                data_size=4,
            ),
        )


@pytest.mark.parametrize("sp_epochs", [0, -1])
def test_subnetwork_probing_requires_positive_epoch_count(
    tmp_path: Path,
    sp_epochs: int,
) -> None:
    with pytest.raises(ValueError, match="must be a positive integer"):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(
                tmp_path,
                method_id="subnetwork_probing_nodewise",
                sp_epochs=sp_epochs,
            ),
        )


def test_subnetwork_probing_sampling_requires_observed_native_counts(
    tmp_path: Path,
) -> None:
    observed_case = official._ObservedCaseProxy(_FakeCase(), data_size=5)
    with pytest.raises(RuntimeError, match="exactly one clean and one corrupted"):
        official._sampling_metadata(
            _baseline_config(
                tmp_path,
                method_id="subnetwork_probing_nodewise",
                data_size=5,
            ),
            observed_case=observed_case,
        )


def test_acdc_explicit_data_seeds_reach_the_official_case_and_are_hashed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_official_api: Any,
) -> None:
    class _TensorDataset:
        def __init__(self, seed: int, size: int) -> None:
            self.inputs = (
                torch.arange(size * 2, dtype=torch.long).reshape(size, 2) + seed
            )
            self.targets = self.inputs.float() / 10.0

        def __len__(self) -> int:
            return len(self.inputs)

        def get_inputs(self) -> torch.Tensor:
            return self.inputs

        def get_targets(self) -> torch.Tensor:
            return self.targets

    class _SeededCase(_FakeCase):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, int, int]] = []

        def get_clean_data(self, *, max_samples: int, seed: int) -> _TensorDataset:
            self.calls.append(("clean", max_samples, seed))
            return _TensorDataset(seed, max_samples)

        def get_corrupted_data(self, *, max_samples: int, seed: int) -> _TensorDataset:
            self.calls.append(("corrupted", max_samples, seed))
            return _TensorDataset(seed, max_samples)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test-gpu")
    case = _SeededCase()

    result = official.run_official_interpbench_baseline(
        case=case,
        config=_baseline_config(
            tmp_path,
            method_id="acdc",
            clean_data_seed=44,
            corrupted_data_seed=45,
        ),
    ).to_dict()

    assert case.calls == [("clean", 10, 44), ("corrupted", 10, 45)]
    assert result["sampling"]["case_sampling_seed_scope"] == (
        "explicit_acdc_data_seed_pair"
    )
    assert result["sampling"]["explicit_data_seeds"] == {
        "clean": 44,
        "corrupted": 45,
    }
    observations = result["sampling"]["observed_seeded_datasets"]
    assert observations["clean"]["seed"] == 44
    assert observations["corrupted"]["seed"] == 45
    for kind in ("clean", "corrupted"):
        assert len(observations[kind]["inputs_sha256"]) == 64
        assert len(observations[kind]["targets_sha256"]) == 64


def test_acdc_explicit_data_seeds_must_be_a_pair(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be set together"):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(
                tmp_path,
                method_id="acdc",
                clean_data_seed=42,
            ),
        )


def test_subnetwork_probing_rejects_unexpected_request_at_fetch_time() -> None:
    observed_case = official._ObservedCaseProxy(_FakeCase(), data_size=5)

    with pytest.raises(RuntimeError, match="unexpected max_samples"):
        observed_case.get_clean_data(max_samples=7)


def test_subnetwork_probing_observation_rejects_inconsistent_dataset_lengths() -> None:
    class _InconsistentDataset(_FakeDataset):
        def get_targets(self) -> list[object]:
            return self.targets[:-1]

    class _InconsistentCase(_FakeCase):
        def get_clean_data(self, *, max_samples: int) -> _FakeDataset:
            return _InconsistentDataset(max_samples)

    observed_case = official._ObservedCaseProxy(_InconsistentCase(), data_size=5)

    with pytest.raises(RuntimeError, match="counts do not agree"):
        observed_case.get_clean_data(max_samples=6)


@pytest.mark.parametrize(
    ("clean_count", "corrupted_count", "message"),
    [
        (0, 0, "invalid size"),
        (13, 13, "exceeds the requested maximum"),
        (11, 12, "clean and corrupted dataset counts do not agree"),
    ],
    ids=(
        "empty-pool",
        "oversized-pool",
        "unequal-clean-and-corrupted-pools",
    ),
)
def test_subnetwork_probing_rejects_invalid_pools_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_official_api: Any,
    clean_count: int,
    corrupted_count: int,
    message: str,
) -> None:
    class _ControlledPoolCase(_FakeCase):
        def get_clean_data(self, *, max_samples: int) -> _FakeDataset:
            return _FakeDataset(clean_count)

        def get_corrupted_data(self, *, max_samples: int) -> _FakeDataset:
            return _FakeDataset(corrupted_count)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    _FakeSPRunner.training_started = False

    with pytest.raises(RuntimeError, match=message):
        official.run_official_interpbench_baseline(
            case=_ControlledPoolCase(),
            config=_baseline_config(
                tmp_path,
                method_id="subnetwork_probing_nodewise",
                data_size=10,
            ),
        )

    assert _FakeSPRunner.training_started is False


@pytest.mark.parametrize(
    "method_id",
    ["subnetwork_probing_nodewise", "subnetwork_probing_edgewise"],
)
def test_subnetwork_probing_case3_uses_the_complete_returned_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_official_api: Any,
    method_id: str,
) -> None:
    class _Case3FinitePool(_FakeCase):
        def get_clean_data(self, *, max_samples: int) -> _FakeDataset:
            assert max_samples == 1200
            return _FakeDataset(256)

        def get_corrupted_data(self, *, max_samples: int) -> _FakeDataset:
            assert max_samples == 1200
            return _FakeDataset(256)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test-gpu")
    _FakeSPRunner.training_started = False

    result = official.run_official_interpbench_baseline(
        case=_Case3FinitePool(),
        config=_baseline_config(
            tmp_path,
            method_id=method_id,
            data_size=1000,
        ),
    ).to_dict()

    assert _FakeSPRunner.training_started is True
    assert result["sampling"] == {
        "official_data_size": 1000,
        "runner_config_seed": 42,
        "case_sampling_seed_scope": "official_case_defaults",
        "observed_clean_request": {
            "requested_max_samples": 1200,
            "dataset_examples": 256,
            "input_examples": 256,
            "target_examples": 256,
        },
        "observed_corrupted_request": {
            "requested_max_samples": 1200,
            "dataset_examples": 256,
            "input_examples": 256,
            "target_examples": 256,
        },
        "observed_native_sp_slices": {
            "training_clean_examples": 256,
            "training_corrupted_examples": 256,
            "heldout_clean_examples": 0,
            "heldout_corrupted_examples": 0,
        },
    }


def test_edgewise_process_context_restores_environment_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    previous_cwd = Path.cwd()
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "outer-wandb"))

    with pytest.raises(RuntimeError, match="runner failure"):
        with official._official_runner_process_context(
            output_root=output_root,
            edgewise_subnetwork_probing=True,
        ):
            assert Path.cwd() == output_root
            assert os.environ["WANDB_DIR"] == str(output_root)
            raise RuntimeError("runner failure")

    assert Path.cwd() == previous_cwd
    assert os.environ["WANDB_DIR"] == str(tmp_path / "outer-wandb")


@pytest.mark.gpu
@pytest.mark.requires_data
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="The InterpBench baseline integration test requires CUDA.",
)
@pytest.mark.parametrize(
    ("case_id", "method_id", "runner_class", "config_class", "reported_variant"),
    [
        ("3", "eap", "EAPRunner", "EAPConfig", "eap"),
        ("3", "eap_ig", "EAPRunner", "EAPConfig", "eap_ig"),
        ("3", "acdc", "ACDCRunner", "ACDCConfig", "acdc"),
        (
            "3",
            "subnetwork_probing_nodewise",
            "SPRunner",
            "SPConfig",
            "nodewise",
        ),
        (
            "3",
            "subnetwork_probing_edgewise",
            "SPRunner",
            "SPConfig",
            "edgewise",
        ),
        pytest.param(
            "37",
            "eap",
            "EAPRunner",
            "EAPConfig",
            "eap",
            id="categorical-eap-case-37",
        ),
        pytest.param(
            "37",
            "acdc",
            "ACDCRunner",
            "ACDCConfig",
            "acdc",
            id="categorical-acdc-case-37",
        ),
    ],
)
def test_pinned_official_runner_smoke_on_real_case(
    tmp_path: Path,
    case_id: str,
    method_id: str,
    runner_class: str,
    config_class: str,
    reported_variant: str,
) -> None:
    from circuits_benchmark.utils.get_cases import get_cases

    cases = get_cases(indices=[case_id])
    assert len(cases) == 1
    assert cases[0].is_categorical() is (case_id == "37")
    result = official.run_official_interpbench_baseline(
        case=cases[0],
        config=_baseline_config(
            tmp_path,
            method_id=method_id,
            output_root=tmp_path / "official-output" / f"case-{case_id}" / method_id,
            data_size=5,
            threshold=0.05 if method_id == "acdc" else None,
            integrated_grad_steps=10,
            sp_epochs=3000,
        ),
    )

    assert result.runner_class == runner_class
    assert result.runner_config_class == config_class
    assert result.reported_variant == reported_variant
    assert result.model_loader_class == "StagedInterpBenchModelLoader"
    assert result.device == "cuda:0"
    assert result.cuda_device_name
    if isinstance(result, official.OfficialInterpBenchAttributionResult):
        assert result.scores.numel() == result.raw_graph.num_edges
    else:
        assert result.runtime_seconds >= 0.0
        assert set(result.official_evaluation) == {"nodes", "edges"}
    assert result.method_runtime_seconds >= 0.0
    assert result.to_dict()["official_runner"]["model_source"] == (
        "staged_interpbench_case_files"
    )
