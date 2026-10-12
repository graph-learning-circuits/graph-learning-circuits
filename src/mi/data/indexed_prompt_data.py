"""Prompt batches that include the dataset index of each example.

The indices let training choose support examples outside the current query batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from auto_circuit.data import BatchKey, PromptDataLoader, PromptPair
from torch.utils.data import DataLoader, Dataset
from transformer_lens.past_key_value_caching import HookedTransformerKeyValueCache


@dataclass(frozen=True)
class IndexedPromptPairBatch:
    """Prompt batch with the dataset index of each example."""

    key: BatchKey
    batch_diverge_idx: int
    clean: torch.Tensor
    corrupt: torch.Tensor
    answers: list[torch.Tensor] | torch.Tensor
    wrong_answers: list[torch.Tensor] | torch.Tensor
    indices: torch.Tensor | None = None


def _stack_or_list(tensors: list[torch.Tensor]) -> list[torch.Tensor] | torch.Tensor:
    if all(tensor.shape == tensors[0].shape for tensor in tensors):
        return torch.stack(tensors)
    return tensors


def indexed_prompt_collate(
    batch: list[tuple[int, PromptPair]],
) -> IndexedPromptPairBatch:
    """Collate ``(idx, PromptPair)`` examples into an indexed batch."""

    indices = torch.tensor([idx for idx, _ in batch], dtype=torch.long)
    prompt_pairs = [prompt_pair for _, prompt_pair in batch]

    clean = torch.stack([pair.clean for pair in prompt_pairs])
    corrupt = torch.stack([pair.corrupt for pair in prompt_pairs])
    answers = _stack_or_list([pair.answers for pair in prompt_pairs])
    wrong_answers = _stack_or_list([pair.wrong_answers for pair in prompt_pairs])

    key = hash((str(clean.tolist()), str(corrupt.tolist())))
    diverge_idxs = (~(clean == corrupt)).int().argmax(dim=1)
    batch_diverge_idx = int(diverge_idxs.min().item())

    return IndexedPromptPairBatch(
        key=key,
        batch_diverge_idx=batch_diverge_idx,
        clean=clean,
        corrupt=corrupt,
        answers=answers,
        wrong_answers=wrong_answers,
        indices=indices,
    )


class _IndexedPromptDataset(Dataset[tuple[int, PromptPair]]):
    """Return each prompt example with its dataset index."""

    def __init__(self, base_dataset: Dataset[Any]):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[int, PromptPair]:
        item = self.base_dataset[idx]
        if not isinstance(item, PromptPair):
            raise TypeError(
                "IndexedPromptDataLoader expects PromptPair items, "
                f"got {type(item).__name__}"
            )
        return idx, item


class IndexedPromptDataLoader(PromptDataLoader):
    """PromptDataLoader whose batches include the dataset index of each example."""

    def __init__(
        self,
        prompt_dataset: Any,
        seq_len: int | None,
        diverge_idx: int,
        kv_cache: HookedTransformerKeyValueCache | None = None,
        seq_labels: list[str] | None = None,
        word_idxs: dict[str, int] | None = None,
        **kwargs: Any,
    ):
        drop_last = bool(kwargs.pop("drop_last", True))
        DataLoader.__init__(
            self,
            _IndexedPromptDataset(prompt_dataset),
            **kwargs,
            drop_last=drop_last,
            collate_fn=indexed_prompt_collate,
        )
        self.seq_len = seq_len
        self.diverge_idx = diverge_idx
        self.seq_labels = seq_labels
        assert kv_cache is None or diverge_idx > 0
        self.kv_cache = kv_cache
        self.word_idxs = {} if word_idxs is None else word_idxs
