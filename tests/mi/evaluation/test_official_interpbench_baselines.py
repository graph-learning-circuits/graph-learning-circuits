from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from mi.evaluation import official_interpbench_baselines as official
from mi.evaluation import official_interpbench_api as official_api


_TEST_HUB_CLIENT_VERSION = "0.36.2"


@pytest.fixture(autouse=True)
def allocated_cuda_for_unit_tests(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep adapter unit tests executable without claiming a real CUDA run."""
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


class _FakeBaseModelLoader:
    def __init__(self, case: Any) -> None:
        self.case = case


class _FakeModelLoader(_FakeBaseModelLoader):
    def __init__(self, case: Any) -> None:
        raise AssertionError("The official loader's default cache initializer was used.")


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
        node_a = _FakeNode("a", 0)
        node_b = _FakeNode("b")
        return SimpleNamespace(nodes={node_a, node_b}, edges={(node_a, node_b)})


class _FakeEAPRunner(_FakeRunner):
    calls: list[tuple[str, Any, _FakeConfig, Any]] = []
    process_states: list[tuple[Path, str | None]] = []
    events: list[str] = []
    runner_id = "eap"

    def run(self, model_loader: Any) -> Any:
        type(self).events.append("run")
        return mask_gradient_prune_scores(model=model_loader)


def mask_gradient_prune_scores(**kwargs: Any) -> dict[str, object]:
    """Stand in for the module-global callable imported by the official runner."""
    _FakeEAPRunner.events.append("score")
    return {"model": kwargs["model"]}


class _FakeACDCRunner(_FakeRunner):
    calls: list[tuple[str, Any, _FakeConfig, Any]] = []
    process_states: list[tuple[Path, str | None]] = []
    events: list[str] = []
    runner_id = "acdc"


class _FakeSPRunner(_FakeRunner):
    calls: list[tuple[str, Any, _FakeConfig, Any]] = []
    process_states: list[tuple[Path, str | None]] = []
    events: list[str] = []
    training_started = False
    runner_id = "sp"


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
        "model_cache_dir": tmp_path / "cache",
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


@pytest.fixture(scope="session")
def official_model_cache() -> Path:
    configured = os.environ.get("MI_INTERPBENCH_MODEL_CACHE", "").strip()
    if not configured:
        raise RuntimeError(
            "MI_INTERPBENCH_MODEL_CACHE must name the pre-materialized cache used "
            "by the real-runner smoke tests."
        )
    path = Path(configured)
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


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
        model_loader_class=_FakeModelLoader,
        base_model_loader_class=_FakeBaseModelLoader,
        get_cases=lambda **kwargs: [],
        patchable_model=lambda *args, **kwargs: None,
        tl_acdc_correspondence_class=object,
        build_circuit=lambda *args, **kwargs: None,
        build_from_acdc_correspondence=lambda *args, **kwargs: None,
        calculate_fpr_and_tpr=lambda *args, **kwargs: None,
        evaluate_hypothesis_circuit=lambda *args, **kwargs: None,
        prepare_circuit_for_evaluation=lambda *args, **kwargs: None,
        get_gt_circuit=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(official, "_load_official_interpbench_api", lambda: api)

    def fake_materialize(*, case_id: str, cache_dir: Path):
        return official._MaterializedModelArtifacts(
            case_id=case_id,
            cache_dir=cache_dir,
            resolved_revision=official.OFFICIAL_INTERPBENCH_MODEL_REVISION,
            paths={
                role: cache_dir / filename
                for role, filename in official.OFFICIAL_INTERPBENCH_MODEL_FILES.items()
            },
            hashes={role: "0" * 64 for role in official.OFFICIAL_INTERPBENCH_MODEL_FILES},
            sizes={role: 1 for role in official.OFFICIAL_INTERPBENCH_MODEL_FILES},
            prematerialization_seconds=0.25,
            hub_client_version=_TEST_HUB_CLIENT_VERSION,
        )

    @contextmanager
    def fake_timed_hub_access(_materialized):
        yield

    monkeypatch.setattr(
        official,
        "_prematerialize_official_model_artifacts",
        fake_materialize,
    )
    monkeypatch.setattr(official, "_pinned_timed_hub_access", fake_timed_hub_access)
    monkeypatch.setattr(
        official,
        "_verify_materialized_model_artifacts_unchanged",
        lambda materialized: None,
    )
    return api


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
    cache_dir = tmp_path / "model-cache"
    previous_cwd = Path.cwd()
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "outer-wandb"))

    result = official.run_official_interpbench_baseline(
        case=_FakeCase(),
        config=_baseline_config(
            tmp_path,
            method_id=method_id,
            output_root=output_root,
            model_cache_dir=cache_dir,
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
    assert cache_dir.is_dir()
    assert len(expected_runner.calls) == 1
    _, _, official_config, loader = expected_runner.calls[0]
    assert isinstance(loader, _FakeModelLoader)
    assert loader.cache_dir == str(cache_dir.resolve())
    assert loader.case.get_name() == "3"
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
            model_cache_dir=tmp_path / "model-cache",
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
            model_cache_dir=tmp_path / "cache",
            data_size=11,
        ),
    ).to_dict()

    assert result["official_runner"] == {
        "class": "_FakeSPRunner",
        "config_class": "_FakeConfig",
        "model_loader_class": "_FakeModelLoader",
        "entrypoint": "run_using_model_loader",
        "variant_config": {"edgewise": False},
    }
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
    for forbidden_field in ("auroc", "average_precision", "raw_scores"):
        assert forbidden_field not in serialized


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1"])
def test_rejects_any_device_other_than_exact_cuda_zero(
    tmp_path: Path,
    device: str,
) -> None:
    with pytest.raises(ValueError, match="exact allocated device 'cuda:0'"):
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
                model_cache_dir=tmp_path / "cache",
            ),
        )


@pytest.mark.parametrize(
    ("output_parts", "cache_parts"),
    [
        (("shared",), ("shared",)),
        (("shared", "output"), ("shared",)),
        (("shared",), ("shared", "cache")),
    ],
)
def test_requires_disjoint_output_and_model_cache_roots(
    tmp_path: Path,
    output_parts: tuple[str, ...],
    cache_parts: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="must be disjoint"):
        official.run_official_interpbench_baseline(
            case=_FakeCase(),
            config=_baseline_config(
                tmp_path,
                output_root=tmp_path.joinpath(*output_parts),
                model_cache_dir=tmp_path.joinpath(*cache_parts),
            ),
        )


def test_requires_runtime_roots_outside_the_superproject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = (tmp_path / "repo").resolve()
    repo_root.mkdir()
    monkeypatch.setattr(official, "get_repo_root", lambda: repo_root)

    with pytest.raises(ValueError, match="must be outside the superproject"):
        official._require_runtime_roots_outside_superproject(
            output_root=repo_root / "runner-output",
            model_cache_dir=tmp_path / "model-cache",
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
        (0, 0, "invalid cardinality"),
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


def _pinned_dependency_modules(repo_root: Path) -> dict[str, object]:
    modules: dict[str, object] = {}
    for dependency_path, module_names in (
        official_api._OFFICIAL_DEPENDENCY_IMPORT_MODULES.items()
    ):
        for module_name in module_names:
            origin = repo_root / dependency_path / f"{module_name.replace('.', '_')}.py"
            origin.parent.mkdir(parents=True, exist_ok=True)
            origin.write_text("", encoding="utf-8")
            module = ModuleType(module_name)
            module.__file__ = str(origin)
            modules[module_name] = module
    for package_name, dependency_path in (
        official_api._OFFICIAL_DEPENDENCY_IMPORT_PREFIXES.items()
    ):
        package_root = repo_root / dependency_path / package_name
        package_root.mkdir(parents=True, exist_ok=True)
        module = ModuleType(package_name)
        module.__path__ = [str(package_root)]
        modules[package_name] = module
    return modules


def test_requires_dependency_imports_from_pinned_worktrees(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    modules = _pinned_dependency_modules(repo_root)
    monkeypatch.setattr(official_api, "get_repo_root", lambda: repo_root)
    monkeypatch.setattr(
        official_api.importlib,
        "import_module",
        lambda module_name: modules[module_name],
    )
    monkeypatch.setattr(
        official_api,
        "_loaded_dependency_modules",
        lambda: tuple(modules.items()),
    )

    official_api.require_official_dependency_import_origins()


@pytest.mark.parametrize(
    ("module_name", "dependency_path", "namespace_package"),
    [
        ("subnetwork_probing", "submodules/acdc", True),
        ("subnetwork_probing.masked_transformer", "submodules/acdc", False),
        ("subnetwork_probing.shadow_child", "submodules/acdc", False),
        ("auto_circuit.data", "submodules/auto-circuit", False),
    ],
)
def test_rejects_dependency_shadow_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    dependency_path: str,
    namespace_package: bool,
) -> None:
    repo_root = tmp_path / "repo"
    modules = _pinned_dependency_modules(repo_root)

    shadow_root = tmp_path / "site-packages" / module_name.replace(".", "/")
    shadow_module = ModuleType(module_name)
    if namespace_package:
        shadow_root.mkdir(parents=True)
        shadow_module.__path__ = [str(shadow_root)]
    else:
        shadow_origin = shadow_root.with_suffix(".py")
        shadow_origin.parent.mkdir(parents=True, exist_ok=True)
        shadow_origin.write_text("", encoding="utf-8")
        shadow_module.__file__ = str(shadow_origin)
    modules[module_name] = shadow_module

    monkeypatch.setattr(official_api, "get_repo_root", lambda: repo_root)
    monkeypatch.setattr(
        official_api.importlib,
        "import_module",
        lambda required_name: modules[required_name],
    )
    monkeypatch.setattr(
        official_api,
        "_loaded_dependency_modules",
        lambda: tuple(modules.items()),
    )

    with pytest.raises(RuntimeError, match=f"outside the pinned {dependency_path}"):
        official_api.require_official_dependency_import_origins()


def test_rejects_shadow_search_path_on_pinned_subnetwork_probing_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    modules = _pinned_dependency_modules(repo_root)
    pinned_package = repo_root / "submodules/acdc/subnetwork_probing"
    pinned_init = pinned_package / "__init__.py"
    pinned_init.write_text("", encoding="utf-8")
    shadow_package = tmp_path / "site-packages/subnetwork_probing"
    shadow_package.mkdir(parents=True)
    package = ModuleType("subnetwork_probing")
    package.__file__ = str(pinned_init)
    package.__path__ = [str(pinned_package), str(shadow_package)]
    modules["subnetwork_probing"] = package
    monkeypatch.setattr(official_api, "get_repo_root", lambda: repo_root)
    monkeypatch.setattr(
        official_api.importlib,
        "import_module",
        lambda required_name: modules[required_name],
    )
    monkeypatch.setattr(
        official_api,
        "_loaded_dependency_modules",
        lambda: tuple(modules.items()),
    )

    with pytest.raises(RuntimeError, match="outside the pinned submodules/acdc"):
        official_api.require_official_dependency_import_origins()


def _materialized_model_fixture(
    tmp_path: Path,
    *,
    case_id: str = "3",
) -> tuple[official._MaterializedModelArtifacts, dict[str, bytes]]:
    cache_dir = (tmp_path / "model-cache").resolve()
    snapshot_root = (
        cache_dir
        / "models--cybershiptrooper--InterpBench"
        / "snapshots"
        / official.OFFICIAL_INTERPBENCH_MODEL_REVISION
        / case_id
    )
    snapshot_root.mkdir(parents=True)
    contents = {"model": b"model-bytes", "config": b"config-bytes"}
    paths: dict[str, Path] = {}
    for role, filename in official.OFFICIAL_INTERPBENCH_MODEL_FILES.items():
        path = snapshot_root / filename
        path.write_bytes(contents[role])
        paths[role] = path.resolve()
    materialized = official._MaterializedModelArtifacts(
        case_id=case_id,
        cache_dir=cache_dir,
        resolved_revision=official.OFFICIAL_INTERPBENCH_MODEL_REVISION,
        paths=paths,
        hashes={role: hashlib.sha256(value).hexdigest() for role, value in contents.items()},
        sizes={role: len(value) for role, value in contents.items()},
        prematerialization_seconds=0.5,
        hub_client_version=_TEST_HUB_CLIENT_VERSION,
    )
    return materialized, contents


@pytest.mark.parametrize(
    "shadowed_origin",
    [None, "module", "callable"],
    ids=("pinned-origins", "shadowed-module", "shadowed-callable"),
)
def test_requires_huggingface_hub_module_and_callable_origins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shadowed_origin: str | None,
) -> None:
    install_root = tmp_path / "site-packages"
    package_root = install_root / "huggingface_hub"
    package_root.mkdir(parents=True)
    module_origin = package_root / "__init__.py"
    callable_origin = package_root / "file_download.py"
    module_origin.write_text("", encoding="utf-8")
    callable_origin.write_text("", encoding="utf-8")
    shadow_origin = tmp_path / "shadow" / "file_download.py"
    shadow_origin.parent.mkdir()
    shadow_origin.write_text("", encoding="utf-8")
    if shadowed_origin == "module":
        module_origin = shadow_origin
    elif shadowed_origin == "callable":
        callable_origin = shadow_origin

    def fake_download(**kwargs: object) -> str:
        raise AssertionError("The origin check must not call hf_hub_download.")

    module = SimpleNamespace(__file__=str(module_origin))
    distribution = SimpleNamespace(
        version=_TEST_HUB_CLIENT_VERSION,
        locate_file=lambda relative: install_root / relative,
    )
    monkeypatch.setattr(
        official.importlib_metadata,
        "distribution",
        lambda name: distribution,
    )
    monkeypatch.setattr(
        official.inspect,
        "getsourcefile",
        lambda function: str(callable_origin),
    )

    if shadowed_origin is None:
        assert official._require_huggingface_hub_origins(
            module=module,
            hf_hub_download=fake_download,
        ) == _TEST_HUB_CLIENT_VERSION
    else:
        with pytest.raises(RuntimeError, match="must originate from the installed"):
            official._require_huggingface_hub_origins(
                module=module,
                hf_hub_download=fake_download,
            )


def test_snapshot_revision_is_parsed_relative_to_declared_cache_root(
    tmp_path: Path,
) -> None:
    decoy_revision = "0" * 40
    cache_dir = tmp_path / "snapshots" / decoy_revision / "hub-cache"
    download_path = (
        cache_dir
        / "models--cybershiptrooper--InterpBench"
        / "snapshots"
        / official.OFFICIAL_INTERPBENCH_MODEL_REVISION
        / "3"
        / "ll_model.pth"
    )

    assert official._snapshot_revision_from_download_path(
        download_path,
        cache_dir=cache_dir,
    ) == official.OFFICIAL_INTERPBENCH_MODEL_REVISION


def test_snapshot_revision_rejects_unexpected_cache_layout(tmp_path: Path) -> None:
    cache_dir = tmp_path / "hub-cache"
    download_path = (
        cache_dir
        / "decoy"
        / "snapshots"
        / official.OFFICIAL_INTERPBENCH_MODEL_REVISION
        / "ll_model.pth"
    )

    with pytest.raises(RuntimeError, match="expected repository snapshot root"):
        official._snapshot_revision_from_download_path(
            download_path,
            cache_dir=cache_dir,
        )


def test_prematerializes_exact_pinned_model_revision_before_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    materialized, contents = _materialized_model_fixture(tmp_path)
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        calls.append(dict(kwargs))
        filename = str(kwargs["filename"])
        role = next(
            role
            for role, expected in official.OFFICIAL_INTERPBENCH_MODEL_FILES.items()
            if expected == filename
        )
        return str(materialized.paths[role])

    fake_hub = SimpleNamespace(hf_hub_download=fake_download)
    real_import_module = official.importlib.import_module
    monkeypatch.setattr(
        official.importlib,
        "import_module",
        lambda name: fake_hub
        if name == "huggingface_hub"
        else real_import_module(name),
    )
    monkeypatch.setattr(
        official,
        "_require_huggingface_hub_origins",
        lambda **kwargs: _TEST_HUB_CLIENT_VERSION,
    )
    monkeypatch.setattr(
        official,
        "OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE",
        {
            "3": {
                role: hashlib.sha256(value).hexdigest()
                for role, value in contents.items()
            }
        },
    )
    elapsed = iter((10.0, 10.5))
    monkeypatch.setattr(official.time, "perf_counter", lambda: next(elapsed))

    observed = official._prematerialize_official_model_artifacts(
        case_id="3",
        cache_dir=materialized.cache_dir,
    )

    assert observed == materialized
    assert [call["filename"] for call in calls] == list(
        official.OFFICIAL_INTERPBENCH_MODEL_FILES.values()
    )
    assert all(
        call
        == {
            "repo_id": official.OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
            "subfolder": "3",
            "filename": call["filename"],
            "revision": official.OFFICIAL_INTERPBENCH_MODEL_REVISION,
            "cache_dir": str(materialized.cache_dir),
            "force_download": False,
        }
        for call in calls
    )
    provenance = observed.provenance()
    assert provenance["declared_revision"] == provenance["resolved_revision"]
    assert provenance["cache_policy"] == official.OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY
    assert provenance["hub_client_version"] == _TEST_HUB_CLIENT_VERSION
    assert provenance["prematerialization_seconds"] == 0.5


def test_timed_model_loader_is_forced_to_pinned_local_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    materialized, _ = _materialized_model_fixture(tmp_path)
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        calls.append(dict(kwargs))
        filename = str(kwargs["filename"])
        role = next(
            role
            for role, expected in official.OFFICIAL_INTERPBENCH_MODEL_FILES.items()
            if expected == filename
        )
        return str(materialized.paths[role])

    loader_module = SimpleNamespace(hf_hub_download=fake_download)
    monkeypatch.setattr(
        official.importlib,
        "import_module",
        lambda name: loader_module,
    )

    with official._pinned_timed_hub_access(materialized):
        timed_download = loader_module.hf_hub_download
        for filename in official.OFFICIAL_INTERPBENCH_MODEL_FILES.values():
            timed_download(
                official.OFFICIAL_INTERPBENCH_MODEL_REPOSITORY,
                subfolder="3",
                filename=filename,
                cache_dir=str(materialized.cache_dir),
                force_download=False,
            )

    assert loader_module.hf_hub_download is fake_download
    assert [call["local_files_only"] for call in calls] == [True, True]
    assert [call["revision"] for call in calls] == [
        official.OFFICIAL_INTERPBENCH_MODEL_REVISION,
        official.OFFICIAL_INTERPBENCH_MODEL_REVISION,
    ]


def test_timed_model_loader_requires_both_declared_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    materialized, _ = _materialized_model_fixture(tmp_path)
    loader_module = SimpleNamespace(
        hf_hub_download=lambda **kwargs: str(materialized.paths["model"])
    )
    monkeypatch.setattr(official.importlib, "import_module", lambda name: loader_module)

    with pytest.raises(RuntimeError, match="did not consume exactly"):
        with official._pinned_timed_hub_access(materialized):
            pass


def test_rejects_model_artifact_mutation_after_runner(
    tmp_path: Path,
) -> None:
    materialized, _ = _materialized_model_fixture(tmp_path)
    materialized.paths["model"].write_bytes(b"changed-content")

    with pytest.raises(RuntimeError, match="changed size|changed content"):
        official._verify_materialized_model_artifacts_unchanged(materialized)


def test_requires_exact_process_local_runtime_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MI_INTERPBENCH_RUNTIME_OVERLAY", raising=False)
    with pytest.raises(RuntimeError, match="overlay path is not configured"):
        official_api.require_official_runtime_overlay()

    overlay_root = tmp_path / "overlay"
    overlay_root.mkdir()
    modules: dict[str, object] = {}
    distributions: dict[str, object] = {}
    for package_name, version in (
        official_api.OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_PACKAGES.items()
    ):
        module_path = overlay_root / package_name / "__init__.py"
        module_path.parent.mkdir()
        module_path.write_text("", encoding="utf-8")
        modules[package_name] = SimpleNamespace(__file__=str(module_path))
        distributions[package_name] = SimpleNamespace(
            version=version,
            locate_file=lambda relative, root=overlay_root: root / relative,
        )
    monkeypatch.setenv("MI_INTERPBENCH_RUNTIME_OVERLAY", str(overlay_root))
    monkeypatch.setattr(
        official_api.importlib,
        "import_module",
        lambda package_name: modules[package_name],
    )
    monkeypatch.setattr(
        official_api.importlib_metadata,
        "distribution",
        lambda package_name: distributions[package_name],
    )

    assert official_api.require_official_runtime_overlay() == {
        "torchtyping": "0.1.5",
        "typeguard": "2.13.3",
    }

    monkeypatch.setenv("MI_INTERPBENCH_RUNTIME_OVERLAY", str(tmp_path))
    with pytest.raises(RuntimeError, match="not imported from the configured overlay"):
        official_api.require_official_runtime_overlay()

    monkeypatch.setenv("MI_INTERPBENCH_RUNTIME_OVERLAY", str(overlay_root))
    shadow_path = tmp_path / "site-packages" / "typeguard" / "__init__.py"
    shadow_path.parent.mkdir(parents=True)
    shadow_path.write_text("", encoding="utf-8")
    modules["typeguard"] = SimpleNamespace(__file__=str(shadow_path))
    with pytest.raises(RuntimeError, match="not imported from the configured overlay"):
        official_api.require_official_runtime_overlay()

    modules["typeguard"] = SimpleNamespace(
        __file__=str(overlay_root / "typeguard" / "__init__.py")
    )
    distributions["typeguard"].version = "4.5.1"
    with pytest.raises(RuntimeError, match="expected '2.13.3'"):
        official_api.require_official_runtime_overlay()


@pytest.mark.gpu
@pytest.mark.requires_data
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Official InterpBench baseline integration requires CUDA.",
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
    official_model_cache: Path,
    case_id: str,
    method_id: str,
    runner_class: str,
    config_class: str,
    reported_variant: str,
) -> None:
    from circuits_benchmark.utils.get_cases import get_cases

    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert official_api.require_official_runtime_overlay() == {
        "torchtyping": "0.1.5",
        "typeguard": "2.13.3",
    }
    cases = get_cases(indices=[case_id])
    assert len(cases) == 1
    assert cases[0].is_categorical() is (case_id == "37")
    result = official.run_official_interpbench_baseline(
        case=cases[0],
        config=_baseline_config(
            tmp_path,
            method_id=method_id,
            output_root=tmp_path / "official-output" / f"case-{case_id}" / method_id,
            model_cache_dir=official_model_cache,
            data_size=5,
            threshold=0.05 if method_id == "acdc" else None,
            integrated_grad_steps=10,
            sp_epochs=3000,
        ),
    )

    assert result.runner_class == runner_class
    assert result.runner_config_class == config_class
    assert result.reported_variant == reported_variant
    assert result.model_loader_class == "InterpBenchModelLoader"
    assert result.device == "cuda:0"
    assert result.cuda_device_name
    if isinstance(result, official.OfficialInterpBenchAttributionResult):
        assert result.scores.numel() == result.raw_graph.num_edges
    else:
        assert result.runtime_seconds >= 0.0
        assert set(result.official_evaluation) == {"nodes", "edges"}
    assert result.method_runtime_seconds >= 0.0
    assert result.model_artifacts["repository_id"] == (
        official.OFFICIAL_INTERPBENCH_MODEL_REPOSITORY
    )
    assert result.model_artifacts["declared_revision"] == (
        official.OFFICIAL_INTERPBENCH_MODEL_REVISION
    )
    assert result.model_artifacts["resolved_revision"] == (
        official.OFFICIAL_INTERPBENCH_MODEL_REVISION
    )
    assert result.model_artifacts["cache_policy"] == (
        official.OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY
    )
    assert {
        role: details["sha256"]
        for role, details in result.model_artifacts["files"].items()
    } == official.OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE[case_id]
