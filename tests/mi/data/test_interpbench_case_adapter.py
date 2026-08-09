from __future__ import annotations

import pickle
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mi.data.interpbench import AdditionalTracrBenchTaskAssets, InterpBenchTask
from mi.data.interpbench_case_adapter import (
    ArtifactOnlyAdditionalTracrBenchMatch,
    ArtifactOnlyAdditionalTracrBenchCase,
    _artifact_only_candidate_structural_score,
    _artifact_only_filter_encodable_input_tokens,
    _build_published_domain_output_encoder,
    _encode_artifact_only_expected_output_tokens,
    _iter_valid_artifact_only_task_examples,
    _rerank_artifact_only_candidates_discriminatively,
    _select_artifact_only_task_match,
    build_interpbench_example_pools,
    build_interpbench_eval_prompt_pool,
    load_interpbench_benchmark_case,
    validate_artifact_only_additional_tracrbench_case,
)


def test_load_interpbench_benchmark_case_falls_back_to_staged_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_module = tmp_path / "case_132.py"
    case_module.write_text(
        "from circuits_benchmark.benchmark.benchmark_case import BenchmarkCase\n"
        "class Case132(BenchmarkCase):\n"
        "    pass\n"
    )

    monkeypatch.setattr(
        "circuits_benchmark.utils.get_cases.get_cases",
        lambda indices=None, args=None: [],
    )
    monkeypatch.setattr(
        "mi.data.interpbench.get_additional_tracrbench_cases_dir",
        lambda: tmp_path,
    )

    case = load_interpbench_benchmark_case("132")

    assert case.get_name() == "132"


def test_load_interpbench_benchmark_case_supports_nested_staged_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_module = tmp_path / "circuits_benchmark" / "benchmark" / "cases" / "case_180.py"
    case_module.parent.mkdir(parents=True)
    case_module.write_text(
        "from circuits_benchmark.benchmark.benchmark_case import BenchmarkCase\n"
        "class Case180(BenchmarkCase):\n"
        "    pass\n"
    )

    monkeypatch.setattr(
        "circuits_benchmark.utils.get_cases.get_cases",
        lambda indices=None, args=None: [],
    )
    monkeypatch.setattr(
        "mi.data.interpbench.get_additional_tracrbench_cases_dir",
        lambda: tmp_path,
    )

    case = load_interpbench_benchmark_case("180")

    assert case.get_name() == "180"


def test_load_interpbench_benchmark_case_raises_clear_error_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "circuits_benchmark.utils.get_cases.get_cases",
        lambda indices=None, args=None: [],
    )
    monkeypatch.setattr(
        "mi.data.interpbench.get_additional_tracrbench_cases_dir",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_additional_tracrbench_case",
        lambda case_id, task=None, resolution_mode="strict": (_ for _ in ()).throw(
            FileNotFoundError(case_id)
        ),
    )

    with pytest.raises(FileNotFoundError, match="AdditionalTracrBench"):
        load_interpbench_benchmark_case("132")


def test_load_interpbench_benchmark_case_falls_back_to_artifact_only_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "circuits_benchmark.utils.get_cases.get_cases",
        lambda indices=None, args=None: [],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_additional_tracrbench_case",
        lambda case_id, task=None, resolution_mode="strict": SimpleNamespace(
            get_name=lambda: case_id
        ),
    )

    case = load_interpbench_benchmark_case("132")

    assert case.get_name() == "132"


class _FakeEncoder:
    bos_token = "BOS"
    pad_token = "compiler_pad"
    vocab_size = 8

    def encode(self, values):
        encoded = []
        for value in values:
            if value == "BOS":
                encoded.append(6)
            elif value == "compiler_pad":
                encoded.append(7)
            else:
                encoded.append(int(value))
        return encoded


class _FakeOutputEncoder:
    bos_token = "BOS"
    pad_token = "compiler_pad"
    vocab_size = 4

    def encode(self, values):
        encoded = []
        for value in values:
            if value == "BOS":
                encoded.append(0)
            elif value == "compiler_pad":
                encoded.append(0)
            else:
                encoded.append(int(value))
        return encoded


class _ShiftedOutputEncoder:
    bos_token = None
    pad_token = None
    vocab_size = 2
    encoding_map = {2: 0, 3: 1}

    def encode(self, values):
        return [int(value) - 2 for value in values]


class _MappedOutputEncoder:
    bos_token = None
    pad_token = None

    def __init__(self, mapping: dict[int, int]):
        self.encoding_map = dict(mapping)
        self.vocab_size = len(self.encoding_map)

    def encode(self, values):
        return [self.encoding_map[int(value)] for value in values]


class _FakePublishedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._dummy = torch.nn.Parameter(torch.zeros(()))
        self.cfg = SimpleNamespace(n_ctx=5, d_vocab=8, d_vocab_out=4)

    def forward(self, encoded_inputs: torch.Tensor) -> torch.Tensor:
        vocab = 4
        outputs = torch.zeros(
            encoded_inputs.shape[0],
            encoded_inputs.shape[1],
            vocab,
            dtype=torch.float32,
        )
        for batch_idx in range(encoded_inputs.shape[0]):
            for pos_idx in range(encoded_inputs.shape[1]):
                token_id = int(encoded_inputs[batch_idx, pos_idx])
                output_id = 0 if token_id in (6, 7) else token_id
                outputs[batch_idx, pos_idx, output_id % vocab] = 1.0
        return outputs


class _ParityPublishedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._dummy = torch.nn.Parameter(torch.zeros(()))
        self.cfg = SimpleNamespace(n_ctx=5, d_vocab=8, d_vocab_out=2)

    def forward(self, encoded_inputs: torch.Tensor) -> torch.Tensor:
        vocab = 2
        outputs = torch.zeros(
            encoded_inputs.shape[0],
            encoded_inputs.shape[1],
            vocab,
            dtype=torch.float32,
        )
        for batch_idx in range(encoded_inputs.shape[0]):
            for pos_idx in range(encoded_inputs.shape[1]):
                token_id = int(encoded_inputs[batch_idx, pos_idx])
                output_id = 0 if token_id in (6, 7) else token_id % 2
                outputs[batch_idx, pos_idx, output_id] = 1.0
        return outputs


class _FakeEncodedDataset:
    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor):
        self._inputs = inputs
        self._targets = targets

    def get_inputs(self) -> torch.Tensor:
        return self._inputs

    def get_targets(self) -> torch.Tensor:
        return self._targets


class _FakeBenchmarkCase:
    def __init__(self, case_id: str = "132", *, categorical: bool = True):
        self._case_id = case_id
        self._categorical = categorical

    def get_name(self) -> str:
        return self._case_id

    def is_categorical(self) -> bool:
        return self._categorical

    def _build_dataset(self, max_samples: int, *, offset: int) -> _FakeEncodedDataset:
        inputs = torch.tensor(
            [
                [6, (index + offset) % 4, (index + offset + 1) % 4, 7, 7]
                for index in range(max_samples)
            ],
            dtype=torch.long,
        )
        targets = torch.zeros(max_samples, 5, 4, dtype=torch.float32)
        for batch_idx in range(max_samples):
            for pos_idx in range(5):
                targets[batch_idx, pos_idx, int(inputs[batch_idx, pos_idx]) % 4] = 1.0
        return _FakeEncodedDataset(inputs, targets)

    def get_clean_data(
        self,
        min_samples=None,
        max_samples: int = 4,
        seed=None,
        unique_data=False,
    ) -> _FakeEncodedDataset:
        del min_samples, seed, unique_data
        return self._build_dataset(int(max_samples), offset=0)

    def get_corrupted_data(
        self,
        min_samples=None,
        max_samples: int = 4,
        seed=None,
        unique_data=False,
    ) -> _FakeEncodedDataset:
        del min_samples, seed, unique_data
        return self._build_dataset(int(max_samples), offset=1)


def _build_fake_match(
    task_name: str,
    *,
    exact: float,
    token: float,
    disc_exact: float,
    disc_token: float,
    structural: float,
    outputs: tuple[int, ...],
) -> ArtifactOnlyAdditionalTracrBenchMatch:
    compatible_examples = (
        {"input": [0, 1], "output": list(outputs)},
        {"input": [1, 2], "output": list(outputs)},
    )
    return ArtifactOnlyAdditionalTracrBenchMatch(
        task_assets=AdditionalTracrBenchTaskAssets(
            case_id="132",
            task_name=task_name,
            task_spec={"instruction": task_name, "test_lists": []},
            task_dir=Path(task_name),
            encoder_path=Path(f"{task_name}.pkl"),
            tl_model_path=Path(f"{task_name}.pt"),
        ),
        input_encoder=_FakeEncoder(),
        output_encoder=_FakeOutputEncoder(),
        categorical=True,
        evaluated_examples=32,
        exact_example_accuracy=exact,
        token_accuracy=token,
        compatible_examples=compatible_examples,
        output_support_size=len(set(outputs)),
        used_generated_examples=False,
        structural_score=structural,
        discriminative_exact_example_accuracy=disc_exact,
        discriminative_token_accuracy=disc_token,
        discriminative_evaluated_examples=32,
    )


def test_artifact_only_additional_tracrbench_case_builds_encoded_datasets() -> None:
    case = ArtifactOnlyAdditionalTracrBenchCase(
        case_id="132",
        task_name="make_first",
        task_description="demo",
        test_lists=(
            {"input": [0, 1], "output": [0, 1]},
            {"input": [2], "output": [2]},
            {"input": [3, 0, 1], "output": [3, 0, 1]},
        ),
        input_encoder=_FakeEncoder(),
        output_encoder=_FakeOutputEncoder(),
        published_model=_FakePublishedModel(),
        max_seq_len=5,
        output_vocab_size=4,
        categorical=True,
    )

    clean = case.get_clean_data(max_samples=2, seed=0, unique_data=True)
    corrupt = case.get_corrupted_data(max_samples=2, seed=1, unique_data=True)

    assert clean.get_inputs().shape == (2, 5)
    assert clean.get_targets().shape == (2, 5, 4)
    assert corrupt.get_inputs().shape == (2, 5)
    assert case.get_name() == "132"
    assert case.is_categorical() is True


def test_artifact_only_additional_tracrbench_case_exposes_rebuild_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = ArtifactOnlyAdditionalTracrBenchCase(
        case_id="132",
        task_name="make_first",
        task_description="demo",
        test_lists=(
            {"input": [0, 1], "output": [0, 1]},
        ),
        input_encoder=_FakeEncoder(),
        output_encoder=_FakeOutputEncoder(),
        published_model=_FakePublishedModel(),
        max_seq_len=5,
        output_vocab_size=4,
        categorical=True,
        task_spec={"rasp_code": "def make_first():\n    return rasp.tokens\n"},
    )

    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._artifact_only_gt_circuit",
        lambda loaded_case, granularity: (loaded_case.case_id, granularity),
    )

    assert case.get_relative_path_from_root() == "submodules/tracrbench/dataset/make_first"
    assert case.get_max_seq_len() == 5
    assert case.supports_causal_masking() is True
    assert case.get_ll_gt_circuit("acdc_hooks") == ("132", "acdc_hooks")
    assert case.get_hl_gt_circuit("matrix") == ("132", "matrix")


def test_artifact_only_filter_encodable_input_tokens_excludes_reserved_ids() -> None:
    input_encoder = SimpleNamespace(
        bos_token=10,
        pad_token=11,
        vocab_size=12,
    )

    encodable_tokens = _artifact_only_filter_encodable_input_tokens(
        list(range(12)),
        input_encoder=input_encoder,
    )

    assert encodable_tokens == list(range(10))


def test_iter_valid_artifact_only_task_examples_preserves_vendored_test_lists_when_ground_truth_exists() -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    task_assets = AdditionalTracrBenchTaskAssets(
        case_id="132",
        task_name="demo_task",
        task_spec={
            "instruction": "demo",
            "test_lists": [
                {"input": [0], "output": [0]},
                {"input": [1, 2], "output": [1, 2]},
            ],
            "ground_truth_function": (
                "def fun(sequence):\n"
                "    return [int((value + 1) % 4) for value in sequence]\n"
            ),
        },
        task_dir=Path("demo_task"),
        encoder_path=Path("demo_task.pkl"),
        tl_model_path=Path("demo_task.pt"),
    )

    compatible_examples, used_generated_examples = _iter_valid_artifact_only_task_examples(
        task=fake_task,
        task_assets=task_assets,
        input_encoder=_FakeEncoder(),
        candidate_output_encoder=_FakeOutputEncoder(),
        max_seq_len=5,
        target_examples=2,
        seed=0,
    )

    assert compatible_examples == [
        {"input": [0], "output": [0]},
        {"input": [1, 2], "output": [1, 2]},
    ]
    assert used_generated_examples is False


def test_select_artifact_only_task_match_prefers_task_solved_by_published_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )

    right_examples = [
        {"input": [left, right], "output": [left, right]}
        for left in range(4)
        for right in range(4)
    ]
    wrong_examples = [
        {"input": [left, right], "output": [(left + 1) % 4, (right + 1) % 4]}
        for left in range(4)
        for right in range(4)
    ]
    task_specs = {
        "wrong_task": {
            "instruction": "wrong",
            "test_lists": wrong_examples,
            "ground_truth_function": "def fun(sequence):\n    return [((x + 1) % 4) for x in sequence]\n",
        },
        "right_task": {
            "instruction": "right",
            "test_lists": right_examples,
            "ground_truth_function": "def fun(sequence):\n    return [int(x % 4) for x in sequence]\n",
        },
    }

    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.list_tracrbench_task_names",
        lambda: ["wrong_task", "right_task"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: AdditionalTracrBenchTaskAssets(
            case_id="132",
            task_name=task_name,
            task_spec=task_specs[task_name],
            task_dir=Path(task_name),
            encoder_path=Path(f"{task_name}.pkl"),
            tl_model_path=Path(f"{task_name}.pt"),
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {"results": {}, "validated_case_ids": [], "failed_case_ids": []},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_task_encoders",
        lambda task_assets: (_FakeEncoder(), _FakeOutputEncoder()),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._artifact_only_task_input_token_support",
        lambda task_assets: list(range(6)),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match("132", task=fake_task)

    assert match.task_assets.task_name == "right_task"
    assert match.exact_example_accuracy == 1.0


def test_build_interpbench_example_pools_forwards_resolution_mode_to_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    loader_calls: list[str] = []

    def _fake_load(case_id: str, *, task=None, resolution_mode: str = "strict") -> _FakeBenchmarkCase:
        assert case_id == "132"
        assert task is fake_task
        loader_calls.append(resolution_mode)
        return _FakeBenchmarkCase(case_id)

    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_interpbench_benchmark_case",
        _fake_load,
    )

    pools = build_interpbench_example_pools(
        fake_task,
        batch_size=2,
        train_support_size=1,
        train_query_size=1,
        val_support_size=1,
        val_query_size=1,
        resolution_mode="canonical",
    )

    assert loader_calls == ["canonical"]
    assert pools.case_name == "132"
    assert pools.train_support.clean_inputs.shape[0] == 1
    assert pools.val_query.clean_inputs.shape[0] == 1


def test_build_interpbench_eval_prompt_pool_uses_requested_examples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    sample_calls: list[tuple[str, int | None, int | None]] = []

    class _SampledEvalCase(_FakeBenchmarkCase):
        def get_clean_data(
            self,
            min_samples: int | None = 10,
            max_samples: int | None = 10,
            seed: int | None = 42,
            unique_data: bool | None = False,
        ) -> _FakeEncodedDataset:
            del min_samples
            del unique_data
            sample_calls.append(("clean", max_samples, seed))
            sample_count = int(max_samples)
            return self._build_dataset(sample_count, offset=0)

        def get_corrupted_data(
            self,
            min_samples: int | None = 10,
            max_samples: int | None = 10,
            seed: int | None = 43,
            unique_data: bool | None = False,
        ) -> _FakeEncodedDataset:
            del min_samples
            del unique_data
            sample_calls.append(("corrupt", max_samples, seed))
            sample_count = int(max_samples)
            return self._build_dataset(sample_count, offset=1)

    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_interpbench_benchmark_case",
        lambda case_id, *, task=None, resolution_mode="strict": _SampledEvalCase(case_id),
    )

    prompt_pool = build_interpbench_eval_prompt_pool(
        fake_task,
        example_count=3,
        batch_size=2,
    )

    assert sample_calls == [("clean", 3, 42), ("corrupt", 3, 43)]
    assert prompt_pool.clean_inputs.shape == (3, 5)
    assert prompt_pool.corrupt_inputs.shape == (3, 5)
    assert prompt_pool.prompt_dataloader.drop_last is False
    batches = list(prompt_pool.prompt_dataloader)
    assert [int(batch.clean.shape[0]) for batch in batches] == [2, 1]


def test_build_interpbench_eval_prompt_pool_preserves_caller_rng_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )

    class _RandomUsingEvalCase(_FakeBenchmarkCase):
        def get_clean_data(self, **kwargs) -> _FakeEncodedDataset:
            random.random()
            np.random.random()
            torch.rand(())
            return self._build_dataset(int(kwargs["max_samples"]), offset=0)

        def get_corrupted_data(self, **kwargs) -> _FakeEncodedDataset:
            random.random()
            np.random.random()
            torch.rand(())
            return self._build_dataset(int(kwargs["max_samples"]), offset=1)

    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_interpbench_benchmark_case",
        lambda case_id, *, task=None, resolution_mode="strict": _RandomUsingEvalCase(
            case_id
        ),
    )

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    expected_python = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = float(torch.rand(()))

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    build_interpbench_eval_prompt_pool(
        fake_task,
        example_count=3,
        batch_size=2,
    )

    assert random.random() == expected_python
    assert float(np.random.random()) == expected_numpy
    assert float(torch.rand(())) == expected_torch


def test_select_artifact_only_task_match_can_use_generated_examples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    task_specs = {
        "wrong_task": {
            "instruction": "wrong",
            "test_lists": [],
            "ground_truth_function": "def fun(sequence):\n    return [int((x + 1) % 4) for x in sequence]\n",
        },
        "right_task": {
            "instruction": "right",
            "test_lists": [],
            "ground_truth_function": "def fun(sequence):\n    return [int(x % 4) for x in sequence]\n",
        },
    }
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.list_tracrbench_task_names",
        lambda: ["wrong_task", "right_task"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: AdditionalTracrBenchTaskAssets(
            case_id="132",
            task_name=task_name,
            task_spec=task_specs[task_name],
            task_dir=Path(task_name),
            encoder_path=Path(f"{task_name}.pkl"),
            tl_model_path=Path(f"{task_name}.pt"),
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {"results": {}, "validated_case_ids": [], "failed_case_ids": []},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_task_encoders",
        lambda task_assets: (_FakeEncoder(), _FakeOutputEncoder()),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._artifact_only_task_input_token_support",
        lambda task_assets: list(range(4)),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match("132", task=fake_task)

    assert match.task_assets.task_name == "right_task"
    assert match.used_generated_examples is True
    assert match.evaluated_examples >= 32


def test_select_artifact_only_task_match_skips_bad_candidate_scoring_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.list_tracrbench_task_names",
        lambda: ["bad_task", "right_task"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: AdditionalTracrBenchTaskAssets(
            case_id="132",
            task_name=task_name,
            task_spec={"instruction": task_name, "test_lists": []},
            task_dir=Path(task_name),
            encoder_path=Path(f"{task_name}.pkl"),
            tl_model_path=Path(f"{task_name}.pt"),
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {"results": {}, "validated_case_ids": [], "failed_case_ids": []},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._score_artifact_only_candidate",
        lambda **kwargs: (_ for _ in ()).throw(ValueError("bad candidate"))
        if kwargs["task_assets"].task_name == "bad_task"
        else SimpleNamespace(
            task_assets=kwargs["task_assets"],
            input_encoder=_FakeEncoder(),
            output_encoder=_FakeOutputEncoder(),
            categorical=True,
            evaluated_examples=32,
            exact_example_accuracy=1.0,
            token_accuracy=1.0,
            compatible_examples=(
                {"input": [0, 1], "output": [0, 1]},
                {"input": [2], "output": [2]},
            ),
            output_support_size=3,
            used_generated_examples=False,
            structural_score=1.0,
            discriminative_evaluated_examples=0,
            discriminative_exact_example_accuracy=-1.0,
            discriminative_token_accuracy=-1.0,
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match("132", task=fake_task)

    assert match.task_assets.task_name == "right_task"


def test_select_artifact_only_task_match_prefers_validated_manifest_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_additional_tracrbench_task_name",
        lambda case_id: "validated_task",
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {
            "results": {
                "132": {
                    "status": "validated",
                    "task_name": "validated_task",
                    "categorical": True,
                    "evaluated_examples": 32,
                    "exact_example_accuracy": 1.0,
                    "token_accuracy": 1.0,
                }
            },
            "validated_case_ids": ["132"],
            "failed_case_ids": [],
        },
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: AdditionalTracrBenchTaskAssets(
            case_id="132",
            task_name=task_name,
            task_spec={"instruction": "validated", "test_lists": []},
            task_dir=Path(task_name),
            encoder_path=Path(f"{task_name}.pkl"),
            tl_model_path=Path(f"{task_name}.pt"),
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._score_artifact_only_candidate",
        lambda **kwargs: SimpleNamespace(
            task_assets=kwargs["task_assets"],
            input_encoder=_FakeEncoder(),
            output_encoder=_FakeOutputEncoder(),
            categorical=True,
            evaluated_examples=32,
            exact_example_accuracy=1.0,
            token_accuracy=1.0,
            compatible_examples=(
                {"input": [0, 1], "output": [0, 1]},
                {"input": [2], "output": [2]},
            ),
            output_support_size=3,
            used_generated_examples=False,
            structural_score=1.0,
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match(
        "132",
        task=InterpBenchTask(
            case_id="132",
            model=_FakePublishedModel(),
            gt_edges=[],
            config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
        ),
    )

    assert match.task_assets.task_name == "validated_task"
    assert match.evaluated_examples == 32
    assert match.output_support_size == 3


def test_select_artifact_only_task_match_falls_back_to_validated_manifest_when_canonical_is_weak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_additional_tracrbench_task_name",
        lambda case_id: "canonical_task",
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {
            "results": {
                "132": {
                    "status": "validated",
                    "task_name": "validated_task",
                    "categorical": True,
                    "evaluated_examples": 32,
                    "exact_example_accuracy": 1.0,
                    "token_accuracy": 1.0,
                }
            },
            "validated_case_ids": ["132"],
            "failed_case_ids": [],
        },
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: AdditionalTracrBenchTaskAssets(
            case_id="132",
            task_name=task_name,
            task_spec={"instruction": task_name, "test_lists": []},
            task_dir=Path(task_name),
            encoder_path=Path(f"{task_name}.pkl"),
            tl_model_path=Path(f"{task_name}.pt"),
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._score_artifact_only_candidate",
        lambda **kwargs: SimpleNamespace(
            task_assets=kwargs["task_assets"],
            input_encoder=_FakeEncoder(),
            output_encoder=_FakeOutputEncoder(),
            categorical=True,
            evaluated_examples=32,
            exact_example_accuracy=0.10
            if kwargs["task_assets"].task_name == "canonical_task"
            else 1.0,
            token_accuracy=0.25
            if kwargs["task_assets"].task_name == "canonical_task"
            else 1.0,
            compatible_examples=(
                {"input": [0, 1], "output": [0, 1]},
                {"input": [2], "output": [2]},
            ),
            output_support_size=3,
            used_generated_examples=False,
            structural_score=1.0,
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match(
        "132",
        task=InterpBenchTask(
            case_id="132",
            model=_FakePublishedModel(),
            gt_edges=[],
            config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
        ),
    )

    assert match.task_assets.task_name == "validated_task"


def test_select_artifact_only_task_match_canonical_mode_bypasses_strict_gate_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    candidate_by_name = {
        "canonical_task": _build_fake_match(
            "canonical_task",
            exact=0.10,
            token=0.10,
            disc_exact=0.10,
            disc_token=0.10,
            structural=0.4,
            outputs=(1, 1),
        ),
        "better_task": _build_fake_match(
            "better_task",
            exact=1.0,
            token=1.0,
            disc_exact=1.0,
            disc_token=1.0,
            structural=0.5,
            outputs=(2, 2),
        ),
    }
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_additional_tracrbench_task_name",
        lambda case_id: "canonical_task",
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.list_tracrbench_task_names",
        lambda: ["canonical_task", "better_task"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: candidate_by_name[task_name].task_assets,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._score_artifact_only_candidate",
        lambda **kwargs: candidate_by_name[kwargs["task_assets"].task_name],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._rerank_artifact_only_candidates_discriminatively",
        lambda **kwargs: sorted(
            kwargs["candidate_matches"],
            key=lambda match: match.exact_example_accuracy,
            reverse=True,
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._group_artifact_only_equivalent_candidates",
        lambda **kwargs: [[match] for match in kwargs["candidate_matches"]],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {"results": {}, "validated_case_ids": [], "failed_case_ids": []},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    strict_match = _select_artifact_only_task_match("132", task=fake_task)
    canonical_match = _select_artifact_only_task_match(
        "132",
        task=fake_task,
        resolution_mode="canonical",
    )

    assert strict_match.task_assets.task_name == "better_task"
    assert canonical_match.task_assets.task_name == "canonical_task"


def test_select_artifact_only_task_match_prefers_canonical_name_within_equivalent_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    candidate_by_name = {
        "alpha": _build_fake_match(
            "alpha",
            exact=1.0,
            token=1.0,
            disc_exact=1.0,
            disc_token=1.0,
            structural=1.0,
            outputs=(1, 1),
        ),
        "beta": _build_fake_match(
            "beta",
            exact=1.0,
            token=1.0,
            disc_exact=1.0,
            disc_token=1.0,
            structural=0.9,
            outputs=(1, 1),
        ),
        "gamma": _build_fake_match(
            "gamma",
            exact=0.5,
            token=0.5,
            disc_exact=0.5,
            disc_token=0.5,
            structural=0.2,
            outputs=(2, 2),
        ),
    }
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_additional_tracrbench_task_name",
        lambda case_id: "beta",
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.list_tracrbench_task_names",
        lambda: list(candidate_by_name),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: candidate_by_name[task_name].task_assets,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._score_artifact_only_candidate",
        lambda **kwargs: candidate_by_name[kwargs["task_assets"].task_name],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._rerank_artifact_only_candidates_discriminatively",
        lambda **kwargs: kwargs["candidate_matches"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {"results": {}, "validated_case_ids": [], "failed_case_ids": []},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match("132", task=fake_task)

    assert match.task_assets.task_name == "beta"


def test_select_artifact_only_task_match_collapses_equivalent_candidate_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    candidate_by_name = {
        "alpha": _build_fake_match(
            "alpha",
            exact=1.0,
            token=1.0,
            disc_exact=1.0,
            disc_token=1.0,
            structural=1.0,
            outputs=(1, 1),
        ),
        "beta": _build_fake_match(
            "beta",
            exact=1.0,
            token=1.0,
            disc_exact=1.0,
            disc_token=1.0,
            structural=0.9,
            outputs=(1, 1),
        ),
        "gamma": _build_fake_match(
            "gamma",
            exact=0.5,
            token=0.5,
            disc_exact=0.5,
            disc_token=0.5,
            structural=0.2,
            outputs=(2, 2),
        ),
    }
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.list_tracrbench_task_names",
        lambda: list(candidate_by_name),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: candidate_by_name[task_name].task_assets,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._score_artifact_only_candidate",
        lambda **kwargs: candidate_by_name[kwargs["task_assets"].task_name],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._rerank_artifact_only_candidates_discriminatively",
        lambda **kwargs: kwargs["candidate_matches"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {"results": {}, "validated_case_ids": [], "failed_case_ids": []},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match("132", task=fake_task)

    assert match.task_assets.task_name == "alpha"


def test_select_artifact_only_task_match_accepts_clear_margin_below_perfect_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    candidate_by_name = {
        "alpha": _build_fake_match(
            "alpha",
            exact=0.78,
            token=0.77,
            disc_exact=0.80,
            disc_token=0.81,
            structural=1.0,
            outputs=(1, 1),
        ),
        "beta": _build_fake_match(
            "beta",
            exact=0.51,
            token=0.60,
            disc_exact=0.55,
            disc_token=0.62,
            structural=0.1,
            outputs=(2, 2),
        ),
    }
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.list_tracrbench_task_names",
        lambda: list(candidate_by_name),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: candidate_by_name[task_name].task_assets,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._score_artifact_only_candidate",
        lambda **kwargs: candidate_by_name[kwargs["task_assets"].task_name],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._rerank_artifact_only_candidates_discriminatively",
        lambda **kwargs: kwargs["candidate_matches"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {"results": {}, "validated_case_ids": [], "failed_case_ids": []},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match("132", task=fake_task)

    assert match.task_assets.task_name == "alpha"


def test_build_published_domain_output_encoder_extends_non_negative_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_assets = AdditionalTracrBenchTaskAssets(
        case_id="151",
        task_name="make_increment_by_index",
        task_spec={"instruction": "demo", "test_lists": []},
        task_dir=Path("make_increment_by_index"),
        encoder_path=Path("increment.pkl"),
        tl_model_path=Path("increment.pt"),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_task_encoders",
        lambda task_assets: (
            _FakeEncoder(),
            _MappedOutputEncoder({0: 0, 1: 1, 2: 2, 3: 3}),
        ),
    )

    encoder = _build_published_domain_output_encoder(
        task_assets,
        published_output_vocab_size=6,
    )

    assert encoder.encode([0, 5]) == [0, 5]


def test_build_published_domain_output_encoder_extends_negative_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_assets = AdditionalTracrBenchTaskAssets(
        case_id="155",
        task_name="make_negation",
        task_spec={"instruction": "demo", "test_lists": []},
        task_dir=Path("make_negation"),
        encoder_path=Path("negation.pkl"),
        tl_model_path=Path("negation.pt"),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_task_encoders",
        lambda task_assets: (
            _FakeEncoder(),
            _MappedOutputEncoder({-2: 0, -1: 1, 0: 2}),
        ),
    )

    encoder = _build_published_domain_output_encoder(
        task_assets,
        published_output_vocab_size=5,
    )

    assert encoder.encode([-4, -2, 0]) == [0, 2, 4]


def test_encode_artifact_only_expected_output_tokens_uses_task_output_encoder() -> None:
    encoded = _encode_artifact_only_expected_output_tokens(
        [2, 3],
        output_encoder=_ShiftedOutputEncoder(),
        published_output_vocab_size=2,
        max_seq_len=5,
    )

    assert encoded.tolist() == [0, 1]


def test_select_artifact_only_task_match_uses_shifted_task_output_encoder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_ParityPublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 2},
    )
    shifted_encoder_path = tmp_path / "shifted.pkl"
    shifted_encoder_path.write_bytes(
        pickle.dumps(
            {
                "input_encoder": _FakeEncoder(),
                "output_encoder": _ShiftedOutputEncoder(),
            }
        )
    )
    task_specs = {
        "wrong_task": {
            "instruction": "wrong",
            "test_lists": [{"input": [0, 1], "output": [1, 1]}],
            "ground_truth_function": "def fun(sequence):\n    return [1 for _ in sequence]\n",
        },
        "right_task": {
            "instruction": "right",
            "test_lists": [{"input": [0, 1], "output": [2, 3]}],
            "ground_truth_function": "def fun(sequence):\n    return [int((x % 2) + 2) for x in sequence]\n",
        },
    }
    encoder_by_name = {
        "wrong_task": _FakeOutputEncoder(),
        "right_task": _ShiftedOutputEncoder(),
    }
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.list_tracrbench_task_names",
        lambda: ["wrong_task", "right_task"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.resolve_tracrbench_task_assets",
        lambda task_name: AdditionalTracrBenchTaskAssets(
            case_id="132",
            task_name=task_name,
            task_spec=task_specs[task_name],
            task_dir=tmp_path / task_name,
            encoder_path=shifted_encoder_path if task_name == "right_task" else tmp_path / "wrong.pkl",
            tl_model_path=tmp_path / f"{task_name}.pt",
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_task_encoders",
        lambda task_assets: (_FakeEncoder(), encoder_by_name[task_assets.task_name]),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._artifact_only_task_input_token_support",
        lambda task_assets: list(range(6)),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_additional_tracrbench_validation_manifest",
        lambda: {"results": {}, "validated_case_ids": [], "failed_case_ids": []},
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._ARTIFACT_ONLY_TASK_MATCH_CACHE",
        {},
    )

    match = _select_artifact_only_task_match("132", task=fake_task)

    assert match.task_assets.task_name == "right_task"


def test_rerank_artifact_only_candidates_discriminatively_scores_full_candidate_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    candidates = [
        _build_fake_match(
            f"candidate_{index}",
            exact=0.9 if index < 9 else 0.1,
            token=0.9 if index < 9 else 0.1,
            disc_exact=-1.0,
            disc_token=-1.0,
            structural=1.0 - (0.01 * index),
            outputs=(1, 1),
        )
        for index in range(10)
    ]
    late_winner = replace(
        candidates[-1],
        compatible_examples=(
            {"input": [0, 1], "output": [0, 1]},
            {"input": [1, 0], "output": [0, 1]},
        ),
    )
    candidates[-1] = late_winner
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._build_discriminative_artifact_only_inputs",
        lambda **kwargs: [[0, 1]],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._compute_candidate_expected_outputs_for_inputs",
        lambda **kwargs: [
            torch.tensor(
                [0, 1] if kwargs["task_assets"].task_name == "candidate_9" else [1, 1],
                dtype=torch.long,
            )
            for _ in kwargs["raw_inputs"]
        ],
    )

    reranked = _rerank_artifact_only_candidates_discriminatively(
        task=fake_task,
        candidate_matches=candidates,
        input_encoder=_FakeEncoder(),
        published_output_vocab_size=4,
        max_seq_len=5,
    )

    assert reranked[0].task_assets.task_name == "candidate_9"
    assert reranked[0].discriminative_exact_example_accuracy == 1.0


def test_artifact_only_structural_score_prefers_attention_candidate_for_attention_heavy_graph() -> None:
    fake_task = InterpBenchTask(
        case_id="135",
        model=_FakePublishedModel(),
        gt_edges=[
            ("blocks.0.hook_q_input", "blocks.0.attn.hook_result"),
            ("blocks.0.hook_v_input", "blocks.0.attn.hook_result"),
            ("blocks.1.hook_q_input", "blocks.1.attn.hook_result"),
            ("blocks.1.hook_v_input", "blocks.1.attn.hook_result"),
            ("blocks.2.hook_mlp_in", "blocks.2.hook_mlp_out"),
        ],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 2},
    )
    selector_task_assets = AdditionalTracrBenchTaskAssets(
        case_id="135",
        task_name="selector_task",
        task_spec={
            "rasp_code": (
                "x = rasp.Select(...)\n"
                "y = rasp.Aggregate(x, ...)\n"
                "z = rasp.SelectorWidth(x)\n"
            ),
            "number_of_rasp_functions": 8,
        },
        task_dir=Path("selector_task"),
        encoder_path=Path("selector_task.pkl"),
        tl_model_path=Path("selector_task.pt"),
    )
    pointwise_task_assets = AdditionalTracrBenchTaskAssets(
        case_id="135",
        task_name="pointwise_task",
        task_spec={
            "rasp_code": "x = rasp.Map(...)\ny = rasp.Map(...)\n",
            "number_of_rasp_functions": 4,
        },
        task_dir=Path("pointwise_task"),
        encoder_path=Path("pointwise_task.pkl"),
        tl_model_path=Path("pointwise_task.pt"),
    )
    compatible_examples = [
        {"input": [0, 1], "output": [0, 1]},
        {"input": [1, 0], "output": [1, 0]},
    ]

    selector_score = _artifact_only_candidate_structural_score(
        task=fake_task,
        task_assets=selector_task_assets,
        compatible_examples=compatible_examples,
    )
    pointwise_score = _artifact_only_candidate_structural_score(
        task=fake_task,
        task_assets=pointwise_task_assets,
        compatible_examples=compatible_examples,
    )

    assert selector_score > pointwise_score


def test_validate_artifact_only_additional_tracrbench_case_builds_required_pools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    fake_case = ArtifactOnlyAdditionalTracrBenchCase(
        case_id="132",
        task_name="make_first",
        task_description="demo",
        test_lists=(
            {"input": [0, 1], "output": [0, 1]},
            {"input": [2], "output": [2]},
            {"input": [3], "output": [3]},
        ),
        input_encoder=_FakeEncoder(),
        output_encoder=_FakeOutputEncoder(),
        published_model=_FakePublishedModel(),
        max_seq_len=5,
        output_vocab_size=4,
        categorical=True,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._select_artifact_only_task_match",
        lambda case_id, task, resolution_mode="strict": SimpleNamespace(
            task_assets=SimpleNamespace(task_name="make_first"),
            categorical=True,
            evaluated_examples=24,
            exact_example_accuracy=1.0,
            token_accuracy=1.0,
            output_support_size=3,
            structural_score=1.0,
            used_generated_examples=False,
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_additional_tracrbench_case",
        lambda case_id, task=None, resolution_mode="strict": fake_case,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.build_interpbench_example_pools",
        lambda *args, **kwargs: SimpleNamespace(),
    )

    result = validate_artifact_only_additional_tracrbench_case(
        "132",
        task=fake_task,
        train_support_size=1,
        train_query_size=1,
        val_support_size=1,
        val_query_size=1,
    )

    assert result.case_id == "132"
    assert result.task_name == "make_first"
    assert result.canonical_task_name == "make_alternate_elements"
    assert result.resolution_mode == "strict"
    assert result.required_examples == 4
    assert result.unique_examples_available == 3
    assert result.replacement_examples_available == 4
    assert result.output_support_size == 3
    assert result.structural_score == 1.0
    assert result.used_generated_examples is False


def test_validate_artifact_only_additional_tracrbench_case_forwards_canonical_resolution_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_task = InterpBenchTask(
        case_id="132",
        model=_FakePublishedModel(),
        gt_edges=[],
        config={"n_ctx": 5, "d_vocab": 8, "d_vocab_out": 4},
    )
    fake_case = ArtifactOnlyAdditionalTracrBenchCase(
        case_id="132",
        task_name="make_first",
        task_description="demo",
        test_lists=(
            {"input": [0, 1], "output": [0, 1]},
            {"input": [2], "output": [2]},
            {"input": [3], "output": [3]},
        ),
        input_encoder=_FakeEncoder(),
        output_encoder=_FakeOutputEncoder(),
        published_model=_FakePublishedModel(),
        max_seq_len=5,
        output_vocab_size=4,
        categorical=True,
    )
    select_calls: list[str] = []
    load_calls: list[str] = []
    pool_calls: list[str] = []

    def _fake_select(case_id, task, resolution_mode="strict"):
        assert case_id == "132"
        assert task is fake_task
        select_calls.append(resolution_mode)
        return SimpleNamespace(
            task_assets=SimpleNamespace(task_name="make_first"),
            categorical=True,
            evaluated_examples=24,
            exact_example_accuracy=0.25,
            token_accuracy=0.5,
            output_support_size=3,
            structural_score=1.0,
            used_generated_examples=False,
        )

    def _fake_load(case_id, task=None, resolution_mode="strict"):
        assert case_id == "132"
        assert task is fake_task
        load_calls.append(resolution_mode)
        return fake_case

    def _fake_build(*args, **kwargs):
        pool_calls.append(kwargs["resolution_mode"])
        return SimpleNamespace()

    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._select_artifact_only_task_match",
        _fake_select,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter._load_artifact_only_additional_tracrbench_case",
        _fake_load,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.build_interpbench_example_pools",
        _fake_build,
    )

    result = validate_artifact_only_additional_tracrbench_case(
        "132",
        task=fake_task,
        train_support_size=1,
        train_query_size=1,
        val_support_size=1,
        val_query_size=1,
        resolution_mode="canonical",
    )

    assert select_calls == ["canonical"]
    assert load_calls == ["canonical"]
    assert pool_calls == ["canonical"]
    assert result.resolution_mode == "canonical"
