"""MIB localization-context and official-evaluation adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader

from auto_circuit.data import PromptDataset

from mi.data.feature_bank import FeatureBankPool
from mi.data.indexed_prompt_data import IndexedPromptDataLoader
from mi.data.mib import MIBTask
from mi.data.mib_protocol import MIB_LOCALIZATION_CONTEXT_BUDGET


@dataclass(frozen=True)
class MIBPromptPool:
    """Deterministic examples used to localize one MIB task."""

    pool: FeatureBankPool
    clean_inputs: torch.Tensor
    corrupt_inputs: torch.Tensor
    answers: list[torch.Tensor]
    wrong_answers: list[torch.Tensor]
    prompt_dataloader: IndexedPromptDataLoader


@dataclass(frozen=True)
class MIBOfficialEvaluationPopulation:
    """The full filtered public-test population owned by the official evaluator."""

    task_id: str
    example_count: int
    dataloader: DataLoader


def _label_to_prompt_targets(
    task_name: str,
    label: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.as_tensor(label, dtype=torch.long).reshape(-1)
    if values.numel() == 0:
        raise ValueError(f"Encountered an empty MIB label for task {task_name!r}.")
    if values.numel() == 1:
        return values, torch.zeros_like(values)
    return values[:1], values[1:2]


def _tokenize_localization_examples(
    task: MIBTask,
    *,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    if task.tokenizer is None:
        task.load_model(device)
    dataset = task.get_dataset(
        "test",
        num_examples=MIB_LOCALIZATION_CONTEXT_BUDGET,
    )
    if len(dataset) == 0:
        raise ValueError(
            f"MIB task {task.task_id!r} has no filtered public-test examples."
        )

    clean_texts: list[str] = []
    corrupt_texts: list[str] = []
    answers: list[torch.Tensor] = []
    wrong_answers: list[torch.Tensor] = []
    for index in range(len(dataset)):
        clean_text, corrupt_text, label = dataset[index]
        clean_texts.append(clean_text)
        corrupt_texts.append(corrupt_text)
        answer, wrong_answer = _label_to_prompt_targets(task.task_name, label)
        answers.append(answer)
        wrong_answers.append(wrong_answer)

    tokenizer = task.tokenizer
    assert tokenizer is not None
    tokenize = {
        "return_tensors": "pt",
        "padding": True,
        "add_special_tokens": False,
    }
    clean_inputs = tokenizer(clean_texts, **tokenize)["input_ids"]
    corrupt_inputs = tokenizer(corrupt_texts, **tokenize)["input_ids"]
    return clean_inputs, corrupt_inputs, answers, wrong_answers


def build_mib_localization_context(
    task: MIBTask,
    *,
    batch_size: int,
    device: str = "cpu",
) -> MIBPromptPool:
    """Build the first ``min(100, N)`` filtered public-test examples."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("MIB localization batch_size must be positive.")
    if task.model is None or task.tokenizer is None:
        task.load_model(device)
    clean_inputs, corrupt_inputs, answers, wrong_answers = (
        _tokenize_localization_examples(
            task,
            device=device,
        )
    )
    count = int(clean_inputs.shape[0])
    prompt_dataloader = IndexedPromptDataLoader(
        PromptDataset(
            clean_prompts=clean_inputs,
            corrupt_prompts=corrupt_inputs,
            answers=answers,
            wrong_answers=wrong_answers,
        ),
        seq_len=int(clean_inputs.shape[1]),
        diverge_idx=0,
        batch_size=min(batch_size, count),
        shuffle=False,
    )
    return MIBPromptPool(
        pool=FeatureBankPool.TEST_SUPPORT,
        clean_inputs=clean_inputs,
        corrupt_inputs=corrupt_inputs,
        answers=answers,
        wrong_answers=wrong_answers,
        prompt_dataloader=prompt_dataloader,
    )


def build_mib_official_evaluation_population(
    task: MIBTask,
    *,
    batch_size: int,
) -> MIBOfficialEvaluationPopulation:
    """Load the complete filtered public-test split without running the model."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("MIB official evaluation batch_size must be positive.")
    dataset = task.get_dataset("test", num_examples=None)
    example_count = len(dataset)
    if example_count <= 0:
        raise ValueError(
            f"MIB task {task.task_id!r} has no filtered public-test examples."
        )
    to_dataloader = getattr(dataset, "to_dataloader", None)
    if not callable(to_dataloader):
        raise RuntimeError("MIB evaluation dataset does not expose to_dataloader().")
    dataloader = to_dataloader(batch_size)
    if not isinstance(dataloader, DataLoader):
        raise RuntimeError("MIB evaluation dataset returned an invalid dataloader.")
    return MIBOfficialEvaluationPopulation(
        task_id=task.task_id,
        example_count=example_count,
        dataloader=dataloader,
    )


__all__ = [
    "MIBOfficialEvaluationPopulation",
    "MIBPromptPool",
    "build_mib_localization_context",
    "build_mib_official_evaluation_population",
]
