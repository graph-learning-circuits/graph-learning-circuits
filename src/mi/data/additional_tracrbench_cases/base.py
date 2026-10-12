"""AdditionalTracrBench cases whose targets are the outputs of their RASP programs."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from circuits_benchmark.benchmark import vocabs
from circuits_benchmark.benchmark.tracr_benchmark_case import TracrBenchmarkCase
from circuits_benchmark.benchmark.tracr_encoded_dataset import TracrEncodedDataset
from circuits_benchmark.benchmark.vocabs import TRACR_BOS, TRACR_PAD
from tracr.rasp import rasp
from tracr.transformer.encoder import CategoricalEncoder, NumericalEncoder

from mi.data.additional_tracrbench_cases import CaseSpec


class AdditionalTracrBenchCase(TracrBenchmarkCase):
    """InterpBench benchmark case that encodes RASP program outputs as targets.

    InterpBench's ``TracrBenchmarkCase`` uses the outputs of the compiled Tracr model as targets instead.
    """

    def __init__(self, case_id: str, specification: CaseSpec) -> None:
        super().__init__()
        self.case_id = case_id
        self.specification = specification
        self._published_model_cfg: Any | None = None

    def get_name(self) -> str:
        return self.case_id

    def get_program(self) -> rasp.SOp:
        from mi.data.interpbench import load_additional_tracrbench_program

        return load_additional_tracrbench_program(self.case_id)

    def get_task_description(self) -> str:
        return self.specification.description

    def get_vocab(self) -> set[int | str]:
        if self.specification.letter_vocab:
            return vocabs.get_ascii_letters_vocab(count=self.specification.vocab_size)
        return set(range(self.specification.vocab_size))

    def get_max_seq_len(self) -> int:
        return self.specification.max_seq_len

    def supports_causal_masking(self) -> bool:
        return self.specification.causal

    def bind_published_model_cfg(self, cfg: Any) -> None:
        """Store the released low-level model configuration and check its dimensions.

        Raises ValueError if ``n_ctx``, ``d_vocab``, or ``d_vocab_out`` differs from the compiled Tracr model.
        """
        self._published_model_cfg = cfg
        self._validate_published_model_dimensions()

    def _validate_published_model_dimensions(self) -> None:
        if self._published_model_cfg is None:
            return
        compiled_cfg = self.get_hl_model(device="cpu").cfg
        mismatches = {
            name: (
                int(getattr(compiled_cfg, name)),
                int(getattr(self._published_model_cfg, name)),
            )
            for name in ("n_ctx", "d_vocab", "d_vocab_out")
            if int(getattr(compiled_cfg, name))
            != int(getattr(self._published_model_cfg, name))
        }
        if mismatches:
            details = ", ".join(
                f"{name}: compiled={corrected}, released={published}"
                for name, (corrected, published) in mismatches.items()
            )
            raise ValueError(
                f"AdditionalTracrBench case {self.get_name()} does not match its released "
                f"low-level model ({details})."
            )

    def get_clean_data(
        self,
        min_samples: int | None = 10,
        max_samples: int | None = 10,
        seed: int | None = 42,
        unique_data: bool | None = False,
        variable_length_seqs: bool | None = False,
        encoded_dataset: bool = True,
    ):
        """Generate data with InterpBench and encode the RASP program outputs as targets."""
        raw_dataset = super().get_clean_data(
            min_samples=min_samples,
            max_samples=max_samples,
            seed=seed,
            unique_data=unique_data,
            variable_length_seqs=variable_length_seqs,
            encoded_dataset=False,
        )
        if not encoded_dataset:
            return raw_dataset
        return self.encode_corrected_dataset(raw_dataset.inputs, raw_dataset.targets)

    def encode_corrected_dataset(
        self,
        inputs: Sequence[Sequence[object]],
        targets: Sequence[Sequence[object]],
    ) -> TracrEncodedDataset:
        """Encode inputs and RASP program outputs as a ``TracrEncodedDataset``.

        Targets at the BOS position, at padding, and for ``None`` outputs are set to -100.
        """
        if len(inputs) != len(targets):
            raise ValueError(
                "AdditionalTracrBench inputs and targets must have equal length."
            )
        self._validate_published_model_dimensions()
        hl_model = self.get_hl_model(device="cpu")
        encoded_inputs = hl_model.map_tracr_input_to_tl_input(list(inputs))
        output_encoder = hl_model.tracr_output_encoder
        if isinstance(output_encoder, CategoricalEncoder):
            encoded_targets = self._encode_categorical_targets(targets, output_encoder)
        elif isinstance(output_encoder, NumericalEncoder):
            encoded_targets = self._encode_numerical_targets(targets)
        else:
            raise TypeError(
                f"Unsupported AdditionalTracrBench output encoder {type(output_encoder).__name__}."
            )
        return TracrEncodedDataset(encoded_inputs, encoded_targets)

    @staticmethod
    def _is_masked_target(value: object, *, position: int) -> bool:
        return position == 0 or value is None or value in {TRACR_BOS, TRACR_PAD}

    def _encode_categorical_targets(
        self,
        targets: Sequence[Sequence[object]],
        output_encoder: CategoricalEncoder,
    ) -> torch.Tensor:
        rows: list[list[int]] = []
        for target in targets:
            row: list[int] = []
            for position, value in enumerate(target):
                if self._is_masked_target(value, position=position):
                    row.append(-100)
                else:
                    row.append(int(output_encoder.encode([value])[0]))
            rows.append(row)
        return torch.tensor(rows, dtype=torch.long)

    def _encode_numerical_targets(
        self,
        targets: Sequence[Sequence[object]],
    ) -> torch.Tensor:
        rows: list[list[float]] = []
        for target in targets:
            row: list[float] = []
            for position, value in enumerate(target):
                if self._is_masked_target(value, position=position):
                    row.append(-100.0)
                elif isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(
                        f"AdditionalTracrBench numerical target {value!r} is not a real scalar."
                    )
                else:
                    row.append(float(value))
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32).unsqueeze(-1)

    def sample_balanced_data(
        self,
        count: int,
        min_seq_len: int,
        max_seq_len: int,
        *,
        positive_input: Callable[[int], list[Any]],
    ) -> tuple[list[list[Any]], list[list[Any]]]:
        """Sample input and output sequences, with half of the inputs from ``positive_input``.

        The first half of the inputs comes from ``positive_input(length)``, which returns a sequence without BOS.
        The other inputs draw each token uniformly from the vocabulary.
        """
        vocab = sorted(self.get_vocab())
        input_data: list[list[Any]] = []
        output_data: list[list[Any]] = []
        positive_count = int(count) // 2
        for index in range(int(count)):
            seq_len = random.randint(min_seq_len, max_seq_len)
            if index < positive_count:
                sample = list(positive_input(seq_len - 1))
            else:
                sample = [random.choice(vocab) for _ in range(seq_len - 1)]
            pad = [TRACR_PAD] * (max_seq_len - seq_len)
            output = self.get_correct_output_for_input(sample)
            input_data.append([TRACR_BOS] + sample + pad)
            output_data.append([TRACR_BOS] + list(output) + pad)
        return input_data, output_data

    def get_relative_path_from_root(self) -> str:
        return f"src/mi/data/additional_tracrbench_programs/{self.specification.program_name}.py"

    def get_case_file_absolute_path(self) -> str:
        return str(
            (
                Path(__file__).parent.parent
                / "additional_tracrbench_programs"
                / f"{self.specification.program_name}.py"
            ).resolve()
        )


class _DescendingSequenceCase(AdditionalTracrBenchCase):
    def sample_data(self, count: int, min_seq_len: int, max_seq_len: int):
        """Include descending sequences to sample both output classes."""
        vocab = sorted(self.get_vocab())

        def descending_input(length: int) -> list[int]:
            return sorted((random.choice(vocab) for _ in range(length)), reverse=True)

        return self.sample_balanced_data(
            count, min_seq_len, max_seq_len, positive_input=descending_input
        )
