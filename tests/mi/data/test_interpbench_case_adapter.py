from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from circuits_benchmark.benchmark.tracr_benchmark_case import TracrBenchmarkCase
from circuits_benchmark.benchmark.vocabs import TRACR_BOS, TRACR_PAD

from mi.data import interpbench_case_adapter
from mi.data.additional_tracrbench_cases import (
    ADDITIONAL_TRACRBENCH_CASES,
    load_additional_tracrbench_case,
)
from mi.data.additional_tracrbench_cases.base import AdditionalTracrBenchCase
from mi.data.interpbench import (
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    canonical_interpbench_case_ids_by_source,
)
from mi.data.interpbench_case_adapter import (
    INTERPBENCH_MIN_SAMPLE_REQUEST,
    _prepare_interpbench_fixed_pool_material,
    _prepare_prompt_targets,
    build_interpbench_behavior_splits,
    load_interpbench_benchmark_case,
)


def test_canonical_and_additional_tracrbench_inventories_are_exact_and_disjoint() -> (
    None
):
    original_case_ids, additional_tracrbench_case_ids = (
        canonical_interpbench_case_ids_by_source()
    )
    assert len(original_case_ids) == len(set(original_case_ids)) == 84
    assert tuple(additional_tracrbench_case_ids) == ADDITIONAL_TRACRBENCH_CASE_IDS
    assert (
        len(additional_tracrbench_case_ids)
        == len(set(additional_tracrbench_case_ids))
        == 30
    )
    assert set(original_case_ids).isdisjoint(additional_tracrbench_case_ids)
    assert len(set(original_case_ids) | set(additional_tracrbench_case_ids)) == 114


def test_every_additional_tracrbench_case_uses_the_ordinary_interpbench_base() -> None:
    assert tuple(ADDITIONAL_TRACRBENCH_CASES) == ADDITIONAL_TRACRBENCH_CASE_IDS
    for case_id, specification in ADDITIONAL_TRACRBENCH_CASES.items():
        case = load_additional_tracrbench_case(case_id)
        assert isinstance(case, TracrBenchmarkCase)
        assert isinstance(case, AdditionalTracrBenchCase)
        assert case.get_name() == case_id
        assert case.get_program() is not None
        vocabulary = case.get_vocab()
        assert len(vocabulary) == specification.vocab_size
        vocabulary.clear()
        assert len(case.get_vocab()) == specification.vocab_size
        assert case.get_task_description() == specification.description
        assert case.get_max_seq_len() == specification.max_seq_len
        assert case.supports_causal_masking() == specification.causal


def test_mapped_additional_tracrbench_id_never_reaches_legacy_registry(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "circuits_benchmark.utils.get_cases.get_cases",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("AdditionalTracrBench case IDs must not reach get_cases")
        ),
    )
    case = load_interpbench_benchmark_case("132", bind_published_model=False)
    assert isinstance(case, AdditionalTracrBenchCase)
    assert case.get_name() == "132"


def test_original_id_uses_only_the_published_registry(monkeypatch) -> None:
    fake_case = SimpleNamespace(get_name=lambda: "2")
    calls: list[list[str]] = []

    def fake_get_cases(*, indices):
        calls.append(list(indices))
        return [fake_case]

    monkeypatch.setattr("circuits_benchmark.utils.get_cases.get_cases", fake_get_cases)
    assert load_interpbench_benchmark_case("2", bind_published_model=False) is fake_case
    assert calls == [["2"]]


def test_noncanonical_legacy_numeric_id_is_rejected() -> None:
    with pytest.raises(FileNotFoundError, match="Unknown case"):
        load_interpbench_benchmark_case("1", bind_published_model=False)


def test_additional_tracrbench_get_clean_data_encodes_raw_rasp_targets_directly(
    monkeypatch,
) -> None:
    case = load_additional_tracrbench_case("133")
    raw_dataset = SimpleNamespace(
        inputs=[[TRACR_BOS, 1, 4]],
        targets=[[TRACR_BOS, 2.5, 2.5]],
    )
    monkeypatch.setattr(
        TracrBenchmarkCase,
        "get_clean_data",
        lambda self, **_kwargs: raw_dataset,
    )
    captured: dict[str, object] = {}
    sentinel = object()

    def fake_encode(inputs, targets):
        captured["inputs"] = inputs
        captured["targets"] = targets
        return sentinel

    monkeypatch.setattr(case, "encode_corrected_dataset", fake_encode)
    assert case.get_clean_data(encoded_dataset=True) is sentinel
    assert captured == {
        "inputs": raw_dataset.inputs,
        "targets": raw_dataset.targets,
    }


class _CategoricalEncoder:
    def __init__(self, mapping: dict[object, int]) -> None:
        self.mapping = mapping

    def encode(self, values):
        return [self.mapping[value] for value in values]


def test_case_133_preserves_half_integer_category_ids() -> None:
    case = load_additional_tracrbench_case("133")
    assert case.get_correct_output_for_input([2, 7]) == [4.5, 4.5]
    encoder = _CategoricalEncoder({2: 4, 4.5: 9})
    encoded = case._encode_categorical_targets(
        [[TRACR_BOS, 2, 4.5]],
        encoder,
    )
    assert encoded.dtype == torch.long
    assert encoded.tolist() == [[-100, 4, 9]]


def test_case_147_masks_only_undefined_rasp_value_among_semantic_outputs() -> None:
    case = load_additional_tracrbench_case("147")
    assert case.get_correct_output_for_input([7]) == [None]
    encoder = _CategoricalEncoder({3: 6})
    encoded = case._encode_categorical_targets(
        [[TRACR_BOS, None, 3, TRACR_PAD]],
        encoder,
    )
    assert encoded.tolist() == [[-100, -100, 6, -100]]


def test_published_dimension_binding_fails_closed(monkeypatch) -> None:
    case = load_additional_tracrbench_case("132")
    monkeypatch.setattr(
        case,
        "get_hl_model",
        lambda device="cpu": SimpleNamespace(
            cfg=SimpleNamespace(n_ctx=7, d_vocab=102, d_vocab_out=102)
        ),
    )
    with pytest.raises(ValueError, match="d_vocab"):
        case.bind_published_model_cfg(
            SimpleNamespace(n_ctx=7, d_vocab=101, d_vocab_out=102)
        )


def test_integer_categorical_targets_are_not_argmaxed() -> None:
    targets = torch.tensor([[0, 3, 7]], dtype=torch.long)
    prepared = _prepare_prompt_targets(
        targets,
        is_categorical=True,
        use_last_seq=False,
    )
    assert torch.equal(prepared, torch.tensor([[[3], [7]]], dtype=torch.long))


class _ConstantForSmallSamplesCase:
    """Return constant outputs for small sample requests."""

    def __init__(self, *, minimum_varied_samples: int) -> None:
        self.minimum_varied_samples = int(minimum_varied_samples)
        self.requested_clean: list[int] = []
        self.requested_corrupt: list[int] = []

    def get_name(self) -> str:
        return "constant-for-small-samples"

    def is_categorical(self) -> bool:
        return False

    def _sample(self, max_samples: int) -> int:
        if int(max_samples) < self.minimum_varied_samples:
            raise AssertionError("All outputs are the same for this case")
        return int(max_samples)

    def get_clean_data(self, *, max_samples, seed, unique_data=True):
        del seed, unique_data
        self.requested_clean.append(int(max_samples))
        return self._sample(max_samples)

    def get_corrupted_data(self, *, max_samples, seed, unique_data=True):
        del seed, unique_data
        self.requested_corrupt.append(int(max_samples))
        return self._sample(max_samples)


def test_fixed_pools_request_enough_samples_for_a_case_with_rare_varied_outputs(
    monkeypatch,
) -> None:
    case = _ConstantForSmallSamplesCase(
        minimum_varied_samples=INTERPBENCH_MIN_SAMPLE_REQUEST,
    )
    monkeypatch.setattr(
        interpbench_case_adapter,
        "load_interpbench_benchmark_case",
        lambda case_id, task=None: case,
    )
    monkeypatch.setattr(
        interpbench_case_adapter,
        "_materialize_case_tensors",
        lambda dataset, device: (
            torch.zeros((int(dataset), 3), dtype=torch.long, device=device),
            None,
        ),
    )
    task = SimpleNamespace(case_id="3")

    (
        _case,
        _case_name,
        clean_inputs,
        corrupt_inputs,
        answers,
        wrong_answers,
        offsets,
    ) = _prepare_interpbench_fixed_pool_material(
        task,
        include_prompt_targets=False,
    )

    assert case.requested_clean == [INTERPBENCH_MIN_SAMPLE_REQUEST]
    assert case.requested_corrupt == [INTERPBENCH_MIN_SAMPLE_REQUEST]
    assert int(clean_inputs.shape[0]) == 10
    assert int(corrupt_inputs.shape[0]) == 10
    assert answers is None and wrong_answers is None
    assert offsets["train_support"] == slice(0, 4)
    assert offsets["train_query"] == slice(4, 5)
    assert offsets["val_support"] == slice(5, 9)
    assert offsets["val_query"] == slice(9, 10)


def test_behavior_splits_are_equal_disjoint_halves(monkeypatch) -> None:
    case = SimpleNamespace(
        get_name=lambda: "3",
        get_clean_data=lambda **_kwargs: "clean",
        get_corrupted_data=lambda **_kwargs: "corrupt",
    )
    task = SimpleNamespace(case_id="3")
    monkeypatch.setattr(
        interpbench_case_adapter,
        "load_interpbench_benchmark_case",
        lambda case_id, task=None: case,
    )

    def materialize(dataset, *, device):
        offset = 0 if dataset == "clean" else 100
        values = torch.arange(offset, offset + 12, device=device).reshape(6, 2)
        return values, None

    built_pools: list[tuple[torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(
        interpbench_case_adapter,
        "_materialize_case_tensors",
        materialize,
    )
    monkeypatch.setattr(
        interpbench_case_adapter,
        "_build_behavior_pool",
        lambda **kwargs: (
            built_pools.append(
                (kwargs["clean_inputs"].clone(), kwargs["corrupt_inputs"].clone())
            )
            or SimpleNamespace()
        ),
    )

    result = build_interpbench_behavior_splits(
        task,
        examples_per_split=4,
        batch_size=2,
    )

    assert result.actual_examples_per_split == 3
    assert len(built_pools) == 2
    validation_clean, validation_corrupt = built_pools[0]
    test_clean, test_corrupt = built_pools[1]
    assert validation_clean.tolist() == [[0, 1], [2, 3], [4, 5]]
    assert test_clean.tolist() == [[6, 7], [8, 9], [10, 11]]
    assert validation_corrupt.tolist() == [[100, 101], [102, 103], [104, 105]]
    assert test_corrupt.tolist() == [[106, 107], [108, 109], [110, 111]]


def test_behavior_splits_skip_a_fitting_prefix(monkeypatch) -> None:
    sampler_calls: list[dict[str, object]] = []
    case = SimpleNamespace(
        get_name=lambda: "3",
        get_clean_data=lambda **kwargs: sampler_calls.append(dict(kwargs)) or "clean",
        get_corrupted_data=lambda **kwargs: (
            sampler_calls.append(dict(kwargs)) or "corrupt"
        ),
    )
    task = SimpleNamespace(case_id="3")
    monkeypatch.setattr(
        interpbench_case_adapter,
        "load_interpbench_benchmark_case",
        lambda case_id, task=None: case,
    )

    def materialize(dataset, *, device):
        offset = 0 if dataset == "clean" else 100
        values = torch.arange(offset, offset + 16, device=device).reshape(8, 2)
        return values, None

    built_pools: list[tuple[torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(
        interpbench_case_adapter,
        "_materialize_case_tensors",
        materialize,
    )
    monkeypatch.setattr(
        interpbench_case_adapter,
        "_build_behavior_pool",
        lambda **kwargs: (
            built_pools.append(
                (kwargs["clean_inputs"].clone(), kwargs["corrupt_inputs"].clone())
            )
            or SimpleNamespace()
        ),
    )

    result = build_interpbench_behavior_splits(
        task,
        examples_per_split=2,
        batch_size=2,
        sample_offset=4,
        unique_data=False,
    )

    assert result.sample_offset == 4
    assert result.unique_data is False
    assert all(call["unique_data"] is False for call in sampler_calls)
    assert built_pools[0][0].tolist() == [[8, 9], [10, 11]]
    assert built_pools[1][0].tolist() == [[12, 13], [14, 15]]
