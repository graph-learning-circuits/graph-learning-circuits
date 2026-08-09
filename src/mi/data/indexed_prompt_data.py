"""Prompt dataloaders that expose which examples a batch came from.

auto-circuit's ``PromptDataLoader`` drops the dataset-local index of each
example, so a batch cannot be traced back to its rows.
The support/query trainer needs exactly that, to draw support examples from
the complement of the current query batch rather than from anywhere.

Subclassing keeps the change here instead of in the auto-circuit submodule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformer_lens.past_key_value_caching import HookedTransformerKeyValueCache

from auto_circuit.data import BatchKey, PromptDataLoader, PromptPair


@dataclass(frozen=True)
class IndexedPromptPairBatch:
    """Prompt batch with dataset-local example indices attached."""

    key: BatchKey
    batch_diverge_idx: int
    clean: torch.Tensor
    corrupt: torch.Tensor
    answers: List[torch.Tensor] | torch.Tensor
    wrong_answers: List[torch.Tensor] | torch.Tensor
    indices: Optional[torch.Tensor] = None


def _stack_or_list(tensors: List[torch.Tensor]) -> List[torch.Tensor] | torch.Tensor:
    if all(tensor.shape == tensors[0].shape for tensor in tensors):
        return torch.stack(tensors)
    return tensors


def indexed_prompt_collate(
    batch: List[Tuple[int, PromptPair]],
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


class _IndexedPromptDataset(Dataset[Tuple[int, PromptPair]]):
    """Wrap a prompt dataset so each item carries a dataloader-local index."""

    def __init__(self, base_dataset: Dataset[Any]):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[int, PromptPair]:
        item = self.base_dataset[idx]
        if not isinstance(item, PromptPair):
            raise TypeError(
                "IndexedPromptDataLoader expects PromptPair items, "
                f"got {type(item).__name__}"
            )
        return idx, item


class IndexedPromptDataLoader(PromptDataLoader):
    """PromptDataLoader variant that exposes dataset-local indices per batch."""

    def __init__(
        self,
        prompt_dataset: Any,
        seq_len: Optional[int],
        diverge_idx: int,
        kv_cache: Optional[HookedTransformerKeyValueCache] = None,
        seq_labels: Optional[List[str]] = None,
        word_idxs: Optional[Dict[str, int]] = None,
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


__all__ = [
    "IndexedPromptDataLoader",
    "IndexedPromptPairBatch",
    "indexed_prompt_collate",
]
