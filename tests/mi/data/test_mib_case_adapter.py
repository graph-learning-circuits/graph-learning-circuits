from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mi.data.feature_bank import FeatureBankPool
from mi.data.mib_case_adapter import (
    build_mib_localization_context,
    build_mib_official_evaluation_population,
)


class _DummyTokenizer:
    def __call__(self, texts, **kwargs):
        assert kwargs == {
            "return_tensors": "pt",
            "padding": True,
            "add_special_tokens": False,
        }
        return {
            "input_ids": torch.tensor(
                [
                    [index, len(str(text))]
                    for index, text in enumerate(texts)
                ],
                dtype=torch.long,
            )
        }


class _Dataset:
    def __init__(self, examples):
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        return self.examples[index]

    def to_dataloader(self, batch_size: int) -> DataLoader:
        values = torch.arange(len(self.examples), dtype=torch.long)
        return DataLoader(TensorDataset(values), batch_size=batch_size)


def _examples(count: int):
    return [
        (
            f"clean-{index:03d}",
            f"corrupt-{index:03d}",
            [index, index + 1],
        )
        for index in range(count)
    ]


def _task(
    *,
    count: int,
    task_id: str = "gpt2_ioi",
    dataset_calls: list[tuple[str, int | None]] | None = None,
):
    calls = [] if dataset_calls is None else dataset_calls
    all_examples = _examples(count)

    def _get_dataset(split: str, num_examples: int | None = None):
        calls.append((split, num_examples))
        selected = (
            all_examples
            if num_examples is None
            else all_examples[:num_examples]
        )
        return _Dataset(selected)

    return SimpleNamespace(
        task_id=task_id,
        task_name=task_id.rsplit("_", maxsplit=1)[1],
        tokenizer=_DummyTokenizer(),
        model=SimpleNamespace(),
        load_model=lambda _device=None: None,
        get_dataset=_get_dataset,
    )


def test_localization_uses_first_100_public_test_examples_only() -> None:
    dataset_calls: list[tuple[str, int | None]] = []
    task = _task(count=103, dataset_calls=dataset_calls)

    context = build_mib_localization_context(
        task,
        batch_size=16,
        device="cpu",
    )

    assert context.pool is FeatureBankPool.TEST_SUPPORT
    assert context.clean_inputs.shape == (100, 2)
    assert context.corrupt_inputs.shape == (100, 2)
    assert len(context.answers) == len(context.wrong_answers) == 100
    assert dataset_calls == [("test", 100)]
    assert context.prompt_dataloader.batch_size == 16


def test_localization_realizes_short_public_test_split() -> None:
    context = build_mib_localization_context(
        _task(count=43, task_id="qwen2.5_mcqa"),
        batch_size=16,
        device="cpu",
    )

    assert context.clean_inputs.shape[0] == 43
    assert context.prompt_dataloader.batch_size == 16


def test_localization_preserves_answer_and_wrong_answer_roles() -> None:
    task = _task(count=2)
    original_get_dataset = task.get_dataset

    def _get_dataset(split: str, num_examples: int | None = None):
        dataset = original_get_dataset(split, num_examples)
        dataset.examples[0] = ("clean", "corrupt", [7])
        dataset.examples[1] = ("clean-2", "corrupt-2", [8, 4, 9])
        return dataset

    task.get_dataset = _get_dataset
    context = build_mib_localization_context(
        task,
        batch_size=2,
        device="cpu",
    )

    assert torch.equal(context.answers[0], torch.tensor([7]))
    assert torch.equal(context.wrong_answers[0], torch.tensor([0]))
    assert torch.equal(context.answers[1], torch.tensor([8]))
    assert torch.equal(context.wrong_answers[1], torch.tensor([4]))


def test_localization_rejects_nonpositive_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        build_mib_localization_context(
            _task(count=3),
            batch_size=0,
            device="cpu",
        )


def test_localization_empty_public_test_split_fails_closed() -> None:
    with pytest.raises(ValueError, match="no filtered public-test examples"):
        build_mib_localization_context(
            _task(count=0),
            batch_size=1,
            device="cpu",
        )


def test_official_population_uses_full_public_test_without_model_pass() -> None:
    dataset_calls: list[tuple[str, int | None]] = []
    task = _task(count=57, dataset_calls=dataset_calls)

    population = build_mib_official_evaluation_population(
        task,
        batch_size=16,
    )

    assert population.task_id == "gpt2_ioi"
    assert population.example_count == 57
    assert dataset_calls == [("test", None)]
    assert len(next(iter(population.dataloader))[0]) == 16


def test_official_population_rejects_invalid_dataset_adapter() -> None:
    task = _task(count=1)
    task.get_dataset = lambda *_args, **_kwargs: [object()]

    with pytest.raises(RuntimeError, match="does not expose to_dataloader"):
        build_mib_official_evaluation_population(task, batch_size=1)


def test_official_population_rejects_empty_public_test_split() -> None:
    with pytest.raises(ValueError, match="no filtered public-test examples"):
        build_mib_official_evaluation_population(
            _task(count=0),
            batch_size=1,
        )


def test_official_population_rejects_nonpositive_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        build_mib_official_evaluation_population(
            _task(count=1),
            batch_size=0,
        )
