import torch
from auto_circuit.data import PromptDataLoader, PromptDataset
from torch.utils.data import Subset

from mi.data.indexed_prompt_data import IndexedPromptDataLoader


class TestIndexedPromptDataLoader:
    def _make_dataset(self, n_examples: int = 4) -> PromptDataset:
        clean = torch.arange(n_examples * 3, dtype=torch.long).reshape(n_examples, 3)
        corrupt = clean.clone()
        corrupt[:, 1] = corrupt[:, 1] + 10
        answers = [torch.tensor([i], dtype=torch.long) for i in range(n_examples)]
        wrong_answers = [
            torch.tensor([i + 100], dtype=torch.long) for i in range(n_examples)
        ]
        return PromptDataset(
            clean_prompts=clean,
            corrupt_prompts=corrupt,
            answers=answers,
            wrong_answers=wrong_answers,
        )

    def test_is_prompt_dataloader_subclass(self):
        loader = IndexedPromptDataLoader(
            self._make_dataset(),
            seq_len=3,
            diverge_idx=1,
            batch_size=2,
            shuffle=False,
        )

        assert isinstance(loader, PromptDataLoader)

    def test_batches_expose_dataset_local_indices(self):
        loader = IndexedPromptDataLoader(
            self._make_dataset(),
            seq_len=3,
            diverge_idx=1,
            batch_size=2,
            shuffle=False,
        )

        batch = next(iter(loader))

        assert torch.equal(batch.indices, torch.tensor([0, 1], dtype=torch.long))
        assert torch.equal(batch.clean[:, 0], torch.tensor([0, 3], dtype=torch.long))

    def test_subset_indices_are_local_to_subset(self):
        subset = Subset(self._make_dataset(), [3, 1, 2])
        loader = IndexedPromptDataLoader(
            subset,
            seq_len=3,
            diverge_idx=1,
            batch_size=2,
            shuffle=False,
        )

        batch = next(iter(loader))

        assert torch.equal(batch.indices, torch.tensor([0, 1], dtype=torch.long))
        assert torch.equal(batch.answers[:, 0], torch.tensor([3, 1], dtype=torch.long))
