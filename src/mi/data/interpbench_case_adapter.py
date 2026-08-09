"""Example pools drawn from the benchmark's own generators, not from token shuffles.

A case's inputs come from ``circuits_benchmark``'s generator for that case, so
held-out pools follow the distribution the case was defined over.
Shuffling tokens would produce inputs the compiled program was never meant to
receive, and a circuit measured on those does not describe the case.

AdditionalTracrBench cases staged outside the vendored submodule are loaded
here too, which keeps that submodule untouched.
"""

from __future__ import annotations

import pickle
import hashlib
import importlib.util
import inspect
import itertools
import math
import random
import sys
from contextlib import contextmanager
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch.utils.data import DataLoader, TensorDataset

import mi.compat  # noqa: F401  -- required before importing circuits_benchmark / iit

from auto_circuit.data import PromptDataset
from circuits_benchmark.benchmark.tracr_encoded_dataset import TracrEncodedDataset

from mi.data.feature_bank import (
    FeatureBankPool,
    INTERPBENCH_CLEAN_SAMPLE_SEED,
    INTERPBENCH_CORRUPT_SAMPLE_SEED,
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
)
from mi.data.indexed_prompt_data import IndexedPromptDataLoader
from mi.data.interpbench import (
    AdditionalTracrBenchTaskAssets,
    InterpBenchTask,
    list_tracrbench_task_names,
    load_additional_tracrbench_validation_manifest,
    load_interpbench_task,
    resolve_additional_tracrbench_task_name,
    resolve_additional_tracrbench_case_module_path,
    resolve_tracrbench_task_assets,
)
from mi.utils.paths import get_additional_tracrbench_cases_dir
from mi.utils.memory_profile import profile_mark, profiled_stage

if TYPE_CHECKING:
    from circuits_benchmark.benchmark.benchmark_case import BenchmarkCase


_ARTIFACT_ONLY_TASK_MATCH_CACHE: dict[tuple[str, str], "ArtifactOnlyAdditionalTracrBenchMatch"] = {}
_ARTIFACT_ONLY_TASK_ENCODER_CACHE: dict[str, tuple[Any, Any]] = {}
_ARTIFACT_ONLY_PUBLISHED_OUTPUT_ENCODER_CACHE: dict[tuple[str, int], Any] = {}
_ARTIFACT_ONLY_PROGRAM_BUILDER_CACHE: dict[tuple[str, str], Any] = {}
_ARTIFACT_ONLY_TRACR_OUTPUT_CACHE: dict[tuple[str, str, tuple[int, ...], int, bool], Any] = {}
_ARTIFACT_ONLY_GT_CIRCUIT_CACHE: dict[tuple[str, str, tuple[int, ...], int, bool, str], Any] = {}


@dataclass(frozen=True)
class InterpBenchPromptPool:
    """One fixed prompt pool represented as an indexed auto-circuit dataloader."""

    clean_inputs: torch.Tensor
    corrupt_inputs: torch.Tensor
    answers: torch.Tensor | list[torch.Tensor]
    wrong_answers: torch.Tensor | list[torch.Tensor]
    prompt_dataloader: IndexedPromptDataLoader


@dataclass(frozen=True)
class InterpBenchBehaviorPool:
    """Held-out clean/corrupt examples plus clean-model baseline outputs."""

    clean_inputs: torch.Tensor
    corrupt_inputs: torch.Tensor
    baseline_outputs: torch.Tensor
    dataloader: DataLoader


@dataclass(frozen=True)
class InterpBenchExamplePools:
    """Fixed train/validation pools derived from one benchmark case."""

    benchmark_case: Any
    case_name: str
    train_support: InterpBenchPromptPool
    train_query: InterpBenchPromptPool
    train_all: InterpBenchPromptPool
    train_behavior: InterpBenchBehaviorPool
    val_support: InterpBenchPromptPool
    val_query: InterpBenchPromptPool
    val_behavior: InterpBenchBehaviorPool


@dataclass(frozen=True)
class InterpBenchRequestedPools:
    """Requested fixed pools plus benchmark metadata."""

    benchmark_case: Any
    case_name: str
    pools: dict[FeatureBankPool, InterpBenchPromptPool | InterpBenchBehaviorPool]


@dataclass(frozen=True)
class InterpBenchValidationArtifacts:
    """Benchmark metadata plus the held-out validation behavior pool."""

    benchmark_case: Any
    case_name: str
    val_behavior: InterpBenchBehaviorPool


@dataclass(frozen=True)
class ArtifactOnlyAdditionalTracrBenchCase:
    """Experimental artifact-only ATB reconstruction backed by raw TracrBench assets."""

    case_id: str
    task_name: str
    task_description: str
    test_lists: tuple[dict[str, list[object]], ...]
    input_encoder: Any
    output_encoder: Any
    published_model: Any
    max_seq_len: int
    output_vocab_size: int
    categorical: bool
    task_spec: Mapping[str, object] | None = None

    def get_name(self) -> str:
        return self.case_id

    def get_task_description(self) -> str:
        return self.task_description

    def is_categorical(self) -> bool:
        return bool(self.categorical)

    def get_relative_path_from_root(self) -> str:
        return f"submodules/tracrbench/dataset/{self.task_name}"

    def get_max_seq_len(self) -> int:
        return int(self.max_seq_len)

    def supports_causal_masking(self) -> bool:
        return _artifact_only_supports_causal_masking(self)

    def get_vocab(self) -> set[int]:
        return _artifact_only_vocab(self)

    def get_program(self) -> Any:
        return _artifact_only_program(self)

    def get_hl_gt_circuit(self, granularity: str = "acdc_hooks", *args, **kwargs) -> Any:
        del args, kwargs
        return _artifact_only_gt_circuit(self, granularity=granularity)

    def get_ll_gt_circuit(self, granularity: str = "acdc_hooks", *args, **kwargs) -> Any:
        del args, kwargs
        return self.get_hl_gt_circuit(granularity=granularity)

    def _normalize_sequence(self, values: Any) -> list[object]:
        if isinstance(values, list):
            return values
        if isinstance(values, tuple):
            return list(values)
        return [values]

    def _encode_input(self, raw_input: list[object]) -> torch.Tensor:
        n_ctx = int(self.max_seq_len)
        if len(raw_input) > n_ctx - 1:
            raise ValueError(
                f"Raw TracrBench input for case {self.case_id} has length {len(raw_input)}, "
                f"which exceeds the supported {n_ctx - 1} tokens."
            )
        padded_input = [
            self.input_encoder.bos_token,
            *raw_input,
            *([self.input_encoder.pad_token] * (n_ctx - 1 - len(raw_input))),
        ]
        return torch.tensor(self.input_encoder.encode(padded_input), dtype=torch.long)

    def _encode_inputs(self, examples: list[dict[str, list[object]]]) -> torch.Tensor:
        return torch.stack([self._encode_input(example["input"]) for example in examples], dim=0)

    def _compute_targets(
        self,
        encoded_inputs: torch.Tensor,
        examples: list[dict[str, list[object]]],
    ) -> torch.Tensor:
        model_device = next(self.published_model.parameters()).device
        self.published_model.eval()
        with torch.no_grad():
            outputs = self.published_model(encoded_inputs.to(model_device))
        return outputs.detach().to(device="cpu", dtype=torch.float32)

    def _select_examples(
        self,
        *,
        min_samples: Optional[int],
        max_samples: Optional[int],
        seed: Optional[int],
        unique_data: bool,
    ) -> list[dict[str, list[object]]]:
        example_pool = list(self.test_lists)
        if unique_data:
            seen_inputs: set[tuple[object, ...]] = set()
            deduped_examples: list[dict[str, list[object]]] = []
            for example in example_pool:
                input_key = tuple(example["input"])
                if input_key in seen_inputs:
                    continue
                seen_inputs.add(input_key)
                deduped_examples.append(example)
            example_pool = deduped_examples
        target_count = max_samples
        if target_count is None:
            target_count = min_samples
        if target_count is None:
            target_count = len(example_pool)
        target_count = int(target_count)
        if target_count <= 0:
            raise ValueError(f"Expected a positive sample count, got {target_count}.")
        rng = random.Random(seed)
        shuffled_examples = list(example_pool)
        rng.shuffle(shuffled_examples)
        if target_count <= len(shuffled_examples):
            return shuffled_examples[:target_count]
        if unique_data:
            return shuffled_examples
        if not shuffled_examples:
            raise ValueError(f"No TracrBench test examples are available for case {self.case_id}.")
        return [rng.choice(shuffled_examples) for _ in range(target_count)]

    def get_clean_data(
        self,
        min_samples: Optional[int] = 10,
        max_samples: Optional[int] = 10,
        seed: Optional[int] = 42,
        unique_data: Optional[bool] = False,
    ) -> TracrEncodedDataset:
        examples = self._select_examples(
            min_samples=min_samples,
            max_samples=max_samples,
            seed=seed,
            unique_data=bool(unique_data),
        )
        encoded_inputs = self._encode_inputs(examples)
        targets = self._compute_targets(encoded_inputs, examples)
        return TracrEncodedDataset(encoded_inputs, targets)

    def get_corrupted_data(
        self,
        min_samples: Optional[int] = 10,
        max_samples: Optional[int] = 10,
        seed: Optional[int] = 43,
        unique_data: Optional[bool] = False,
    ) -> TracrEncodedDataset:
        return self.get_clean_data(
            min_samples=min_samples,
            max_samples=max_samples,
            seed=seed,
            unique_data=unique_data,
        )


def _artifact_only_supports_causal_masking(case: ArtifactOnlyAdditionalTracrBenchCase) -> bool:
    cfg = getattr(case.published_model, "cfg", None)
    attention_dir = str(
        getattr(cfg, "attention_dir", "") or ""
    ).lower()
    if attention_dir:
        return attention_dir != "bidirectional"
    causal_flag = getattr(cfg, "causal", None)
    if causal_flag is not None:
        return bool(causal_flag)
    return True


def _artifact_only_vocab(case: ArtifactOnlyAdditionalTracrBenchCase) -> set[int]:
    raw_tokens = _artifact_only_encoder_raw_token_support(
        case.input_encoder,
        allow_negative=True,
    )
    if raw_tokens:
        return set(int(token) for token in raw_tokens)
    observed_tokens: set[int] = set()
    for example in case.test_lists:
        for value in _normalize_raw_sequence(example.get("input", [])):
            try:
                observed_tokens.add(_coerce_artifact_only_raw_numeric_token(value))
            except (TypeError, ValueError):
                continue
    if observed_tokens:
        return observed_tokens
    published_input_vocab_size = int(
        getattr(getattr(case.published_model, "cfg", None), "d_vocab", 0) or 0
    )
    if published_input_vocab_size >= 3:
        return set(range(published_input_vocab_size - 2))
    raise ValueError(
        f"Could not infer a raw Tracr vocabulary for ATB case {case.case_id}."
    )


def _artifact_only_program(case: ArtifactOnlyAdditionalTracrBenchCase) -> Any:
    from tracr.rasp import rasp

    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        np = None

    task_spec = case.task_spec
    if not isinstance(task_spec, Mapping):
        raise AttributeError(
            "artifact-only ATB case does not carry the raw task_spec needed to rebuild a circuit"
        )
    rasp_code = str(task_spec.get("rasp_code", "") or "").strip()
    if not rasp_code:
        raise AttributeError(
            f"artifact-only ATB case {case.case_id} has no raw rasp_code in task_spec"
        )
    cache_key = (str(case.task_name), rasp_code)
    program_builder = _ARTIFACT_ONLY_PROGRAM_BUILDER_CACHE.get(cache_key)
    if program_builder is None:
        exec_environment: dict[str, Any] = {
            "__builtins__": __builtins__,
            "rasp": rasp,
            "math": math,
            "np": np,
        }
        exec(rasp_code, exec_environment)
        program_builder = exec_environment.get(str(case.task_name))
        if not callable(program_builder):
            raise AttributeError(
                f"raw rasp_code for ATB case {case.case_id} does not define callable {case.task_name!r}"
            )
        _ARTIFACT_ONLY_PROGRAM_BUILDER_CACHE[cache_key] = program_builder
    if not callable(program_builder):
        raise AttributeError(
            f"raw rasp_code for ATB case {case.case_id} does not define callable {case.task_name!r}"
        )
    return program_builder()


def _artifact_only_tracr_output(case: ArtifactOnlyAdditionalTracrBenchCase) -> Any:
    from tracr.compiler import compiling
    from tracr.rasp.rasp import RASPExpr

    from circuits_benchmark.benchmark.vocabs import TRACR_BOS, TRACR_PAD

    vocab = tuple(sorted(_artifact_only_vocab(case)))
    max_seq_len = int(case.get_max_seq_len())
    if max_seq_len < 2:
        raise ValueError(
            f"ATB case {case.case_id} must have max_seq_len >= 2, got {max_seq_len}."
        )
    causal = bool(_artifact_only_supports_causal_masking(case))
    task_spec = case.task_spec
    rasp_code = (
        str(task_spec.get("rasp_code", "") or "")
        if isinstance(task_spec, Mapping)
        else ""
    )
    cache_key = (str(case.task_name), rasp_code, vocab, max_seq_len, causal)
    cached = _ARTIFACT_ONLY_TRACR_OUTPUT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    # Match the vendored TracrBenchmarkCase behavior so label ids stay stable.
    RASPExpr._ids = itertools.count(1)
    tracr_output = compiling.compile_rasp_to_model(
        _artifact_only_program(case),
        vocab=set(vocab),
        max_seq_len=max_seq_len - 1,
        compiler_bos=TRACR_BOS,
        compiler_pad=TRACR_PAD,
        causal=causal,
    )
    _ARTIFACT_ONLY_TRACR_OUTPUT_CACHE[cache_key] = tracr_output
    return tracr_output


def _artifact_only_gt_circuit(
    case: ArtifactOnlyAdditionalTracrBenchCase,
    *,
    granularity: str,
) -> Any:
    from circuits_benchmark.transformers.tracr_circuits_builder import build_tracr_circuits

    vocab = tuple(sorted(_artifact_only_vocab(case)))
    max_seq_len = int(case.get_max_seq_len())
    causal = bool(_artifact_only_supports_causal_masking(case))
    task_spec = case.task_spec
    rasp_code = (
        str(task_spec.get("rasp_code", "") or "")
        if isinstance(task_spec, Mapping)
        else ""
    )
    cache_key = (str(case.task_name), rasp_code, vocab, max_seq_len, causal, str(granularity))
    cached = _ARTIFACT_ONLY_GT_CIRCUIT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    tracr_output = _artifact_only_tracr_output(case)
    tracr_circuits = build_tracr_circuits(
        tracr_output.graph,
        tracr_output.craft_model,
        granularity=granularity,
    )
    circuit = tracr_circuits.tracr_transformer_circuit
    _ARTIFACT_ONLY_GT_CIRCUIT_CACHE[cache_key] = circuit
    return circuit


@dataclass(frozen=True)
class ArtifactOnlyAdditionalTracrBenchMatch:
    """One scored candidate mapping from an ATB case to a raw TracrBench task."""

    task_assets: AdditionalTracrBenchTaskAssets
    input_encoder: Any
    output_encoder: Any
    categorical: bool
    evaluated_examples: int
    exact_example_accuracy: float
    token_accuracy: float
    compatible_examples: tuple[dict[str, list[int]], ...]
    output_support_size: int
    used_generated_examples: bool
    structural_score: float
    discriminative_exact_example_accuracy: float = -1.0
    discriminative_token_accuracy: float = -1.0
    discriminative_evaluated_examples: int = 0


@dataclass(frozen=True)
class ArtifactOnlyAdditionalTracrBenchValidationResult:
    """Validation summary for one artifact-only curated ATB reconstruction."""

    case_id: str
    task_name: str
    canonical_task_name: str | None
    categorical: bool
    resolution_mode: str
    evaluated_examples: int
    exact_example_accuracy: float
    token_accuracy: float
    required_examples: int
    unique_examples_available: int
    replacement_examples_available: int
    output_support_size: int
    structural_score: float
    used_generated_examples: bool


class ArtifactOnlyTaskMatchError(ValueError):
    """Selection failure with structured top-candidate diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        top_candidates: list[dict[str, object]] | None = None,
    ) -> None:
        super().__init__(message)
        self.top_candidates = list(top_candidates or [])


def _artifact_only_candidate_best_exact(match: ArtifactOnlyAdditionalTracrBenchMatch) -> float:
    if match.discriminative_evaluated_examples > 0 and match.discriminative_exact_example_accuracy >= 0.0:
        return min(
            float(match.exact_example_accuracy),
            float(match.discriminative_exact_example_accuracy),
        )
    return float(match.exact_example_accuracy)


def _artifact_only_candidate_best_token(match: ArtifactOnlyAdditionalTracrBenchMatch) -> float:
    if match.discriminative_evaluated_examples > 0 and match.discriminative_token_accuracy >= 0.0:
        return min(
            float(match.token_accuracy),
            float(match.discriminative_token_accuracy),
        )
    return float(match.token_accuracy)


@dataclass(frozen=True)
class _DirectIntegerEncoder:
    """Direct integer encoder for reconstructed curated ATB token domains."""

    bos_token: int
    pad_token: int
    vocab_size: int

    def encode(self, values: list[object]) -> list[int]:
        encoded: list[int] = []
        for value in values:
            encoded.append(_coerce_artifact_only_token(value, vocab_size=self.vocab_size))
        return encoded


@dataclass(frozen=True)
class _DenseNumericEncoder:
    """Dense encoder over an explicit sorted numeric support."""

    encoding_map: dict[int, int]
    vocab_size: int
    bos_token: int | None = None
    pad_token: int | None = None

    def encode(self, values: list[object]) -> list[int]:
        encoded: list[int] = []
        for value in values:
            numeric_value = _coerce_artifact_only_raw_numeric_token(value)
            mapped_value = self.encoding_map.get(numeric_value)
            if mapped_value is None:
                raise ValueError(f"Raw token {numeric_value} is not encodable in the published ATB domain.")
            encoded.append(int(mapped_value))
        return encoded


def _normalize_raw_sequence(values: Any) -> list[object]:
    if isinstance(values, list):
        return values
    if isinstance(values, tuple):
        return list(values)
    return [values]


def _stable_artifact_only_seed(*parts: object) -> int:
    material = "::".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:8], 16)


def _coerce_artifact_only_token(
    value: Any,
    *,
    vocab_size: int,
) -> int:
    if isinstance(value, bool):
        token = int(value)
    elif isinstance(value, int):
        token = int(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Encountered non-finite token value {value!r}.")
        rounded = round(value)
        if abs(value - rounded) > 1e-6:
            raise ValueError(f"Encountered non-integral token value {value!r}.")
        token = int(rounded)
    else:
        raise TypeError(f"Unsupported token value type {type(value)!r}.")
    if token < 0 or token >= int(vocab_size):
        raise ValueError(f"Token value {token} is outside supported range [0, {vocab_size}).")
    return token


def _coerce_artifact_only_raw_numeric_token(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Encountered non-finite token value {value!r}.")
        rounded = round(value)
        if abs(value - rounded) > 1e-6:
            raise ValueError(f"Encountered non-integral token value {value!r}.")
        return int(rounded)
    raise TypeError(f"Unsupported token value type {type(value)!r}.")


def _published_task_output_vocab_size(task: InterpBenchTask) -> int:
    return int(task.config.get("d_vocab_out", 0) or getattr(task.model.cfg, "d_vocab_out", 0) or 0)


def _build_published_domain_encoders(task: InterpBenchTask) -> tuple[_DirectIntegerEncoder, _DirectIntegerEncoder]:
    ll_config = dict(task.config)
    input_vocab_size = int(ll_config.get("d_vocab", 0) or getattr(task.model.cfg, "d_vocab", 0) or 0)
    output_vocab_size = _published_task_output_vocab_size(task)
    if input_vocab_size < 3:
        raise ValueError(
            f"Expected published ATB task {task.case_id} to have d_vocab >= 3, got {input_vocab_size}."
        )
    if output_vocab_size <= 0:
        raise ValueError(
            f"Expected published ATB task {task.case_id} to have positive d_vocab_out, got {output_vocab_size}."
        )
    input_encoder = _DirectIntegerEncoder(
        bos_token=input_vocab_size - 2,
        pad_token=input_vocab_size - 1,
        vocab_size=input_vocab_size,
    )
    output_encoder = _DirectIntegerEncoder(
        bos_token=0,
        pad_token=0,
        vocab_size=output_vocab_size,
    )
    return input_encoder, output_encoder


def _load_artifact_only_task_encoders(
    task_assets: AdditionalTracrBenchTaskAssets,
) -> tuple[Any, Any]:
    cache_key = str(task_assets.encoder_path)
    cached = _ARTIFACT_ONLY_TASK_ENCODER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with open(task_assets.encoder_path, "rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Expected TracrBench encoder payload for {task_assets.task_name!r} to be a mapping, "
            f"got {type(payload)!r}."
        )
    input_encoder = payload.get("input_encoder")
    output_encoder = payload.get("output_encoder")
    if input_encoder is None or output_encoder is None:
        raise KeyError(
            f"Expected TracrBench encoder payload for {task_assets.task_name!r} to contain "
            "'input_encoder' and 'output_encoder'."
        )
    _ARTIFACT_ONLY_TASK_ENCODER_CACHE[cache_key] = (input_encoder, output_encoder)
    return input_encoder, output_encoder


def _artifact_only_encoder_raw_token_support(
    encoder: Any,
    *,
    allow_negative: bool = False,
) -> list[int]:
    encoding_map = getattr(encoder, "encoding_map", None)
    if not isinstance(encoding_map, Mapping):
        return []
    bos_token = getattr(encoder, "bos_token", None)
    pad_token = getattr(encoder, "pad_token", None)
    raw_tokens: set[int] = set()
    for raw_token in encoding_map:
        if raw_token == bos_token or raw_token == pad_token:
            continue
        try:
            numeric_token = _coerce_artifact_only_raw_numeric_token(raw_token)
        except (TypeError, ValueError):
            continue
        if not allow_negative and numeric_token < 0:
            continue
        raw_tokens.add(numeric_token)
    return sorted(raw_tokens)


def _artifact_only_task_input_token_support(
    task_assets: AdditionalTracrBenchTaskAssets,
) -> list[int]:
    input_encoder, _ = _load_artifact_only_task_encoders(task_assets)
    raw_tokens = _artifact_only_encoder_raw_token_support(input_encoder)
    if raw_tokens:
        return raw_tokens
    observed_tokens: set[int] = set()
    for example in task_assets.task_spec.get("test_lists", []):
        for value in _normalize_raw_sequence(example.get("input", [])):
            try:
                numeric_value = _coerce_artifact_only_raw_numeric_token(value)
            except (TypeError, ValueError):
                continue
            if numeric_value >= 0:
                observed_tokens.add(numeric_value)
    if observed_tokens:
        return sorted(observed_tokens)
    return list(range(10))


def _published_task_input_token_support(task: InterpBenchTask) -> list[int]:
    ll_config = dict(task.config)
    input_vocab_size = int(ll_config.get("d_vocab", 0) or getattr(task.model.cfg, "d_vocab", 0) or 0)
    if input_vocab_size < 3:
        return []
    return list(range(input_vocab_size - 2))


def _artifact_only_numeric_support_is_contiguous(raw_tokens: list[int]) -> bool:
    if not raw_tokens:
        return False
    return all((right - left) == 1 for left, right in zip(raw_tokens[:-1], raw_tokens[1:]))


def _build_published_numeric_support(
    *,
    raw_support: list[int],
    target_size: int,
) -> list[int]:
    if target_size <= 0:
        raise ValueError(f"Expected a positive published numeric support size, got {target_size}.")
    if not raw_support:
        return list(range(target_size))
    sorted_support = sorted(set(int(token) for token in raw_support))
    if not _artifact_only_numeric_support_is_contiguous(sorted_support):
        if len(sorted_support) != int(target_size):
            raise ValueError(
                f"Cannot extrapolate non-contiguous raw support {sorted_support!r} to size {target_size}."
            )
        return sorted_support
    if sorted_support[0] >= 0:
        return list(range(sorted_support[0], sorted_support[0] + int(target_size)))
    if sorted_support[-1] <= 0:
        return list(range(sorted_support[-1] - int(target_size) + 1, sorted_support[-1] + 1))
    if len(sorted_support) != int(target_size):
        raise ValueError(
            f"Cannot safely extrapolate signed raw support {sorted_support!r} to size {target_size}."
        )
    return sorted_support


def _build_published_domain_output_encoder(
    task_assets: AdditionalTracrBenchTaskAssets,
    *,
    published_output_vocab_size: int,
) -> Any:
    cache_key = (str(task_assets.encoder_path), int(published_output_vocab_size))
    cached = _ARTIFACT_ONLY_PUBLISHED_OUTPUT_ENCODER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    _, raw_output_encoder = _load_artifact_only_task_encoders(task_assets)
    raw_support = _artifact_only_encoder_raw_token_support(
        raw_output_encoder,
        allow_negative=True,
    )
    published_support = _build_published_numeric_support(
        raw_support=raw_support,
        target_size=int(published_output_vocab_size),
    )
    encoding_map = {
        int(raw_token): index
        for index, raw_token in enumerate(published_support)
    }
    dense_encoder = _DenseNumericEncoder(
        encoding_map=encoding_map,
        vocab_size=int(published_output_vocab_size),
    )
    _ARTIFACT_ONLY_PUBLISHED_OUTPUT_ENCODER_CACHE[cache_key] = dense_encoder
    return dense_encoder


def _artifact_only_filter_encodable_input_tokens(
    raw_tokens: list[int],
    *,
    input_encoder: Any,
) -> list[int]:
    encodable_tokens: list[int] = []
    seen_tokens: set[int] = set()
    for raw_token in raw_tokens:
        if raw_token == getattr(input_encoder, "bos_token", None):
            continue
        if raw_token == getattr(input_encoder, "pad_token", None):
            continue
        try:
            _coerce_artifact_only_token(raw_token, vocab_size=int(getattr(input_encoder, "vocab_size", 0) or 0))
        except (TypeError, ValueError):
            continue
        numeric_token = int(raw_token)
        if numeric_token in seen_tokens:
            continue
        seen_tokens.add(numeric_token)
        encodable_tokens.append(numeric_token)
    return encodable_tokens


def _encode_artifact_only_input(
    raw_input: list[object],
    *,
    input_encoder: Any,
    max_seq_len: int,
) -> torch.Tensor:
    if len(raw_input) > max_seq_len - 1:
        raise ValueError(
            f"Raw TracrBench input length {len(raw_input)} exceeds supported "
            f"{max_seq_len - 1} tokens."
        )
    padded_input = [
        input_encoder.bos_token,
        *raw_input,
        *([input_encoder.pad_token] * (max_seq_len - 1 - len(raw_input))),
    ]
    return torch.tensor(input_encoder.encode(padded_input), dtype=torch.long)


def _encode_artifact_only_expected_output_tokens(
    raw_output: Any,
    *,
    output_encoder: Any,
    published_output_vocab_size: int,
    max_seq_len: int,
) -> torch.Tensor:
    output_tokens = _normalize_raw_sequence(raw_output)
    if len(output_tokens) > max_seq_len - 1:
        raise ValueError(
            f"Raw TracrBench output length {len(output_tokens)} exceeds supported "
            f"{max_seq_len - 1} tokens."
        )
    encoded_tokens = output_encoder.encode(output_tokens)
    if len(encoded_tokens) != len(output_tokens):
        raise ValueError(
            f"Expected encoded output length {len(output_tokens)} for raw output {output_tokens!r}, "
            f"got {len(encoded_tokens)}."
        )
    return torch.tensor(
        [
            _coerce_artifact_only_token(token, vocab_size=published_output_vocab_size)
            for token in encoded_tokens
        ],
        dtype=torch.long,
    )


def _load_artifact_only_ground_truth_function(task_assets: AdditionalTracrBenchTaskAssets) -> Any | None:
    ground_truth_source = str(task_assets.task_spec.get("ground_truth_function", "") or "").strip()
    if not ground_truth_source:
        return None
    exec_environment: dict[str, Any] = {
        "__builtins__": __builtins__,
        "math": math,
    }
    exec(ground_truth_source, exec_environment)
    function = exec_environment.get("fun")
    return function if callable(function) else None


def _iter_valid_artifact_only_task_examples(
    *,
    task: InterpBenchTask,
    task_assets: AdditionalTracrBenchTaskAssets,
    input_encoder: Any,
    candidate_output_encoder: Any,
    max_seq_len: int,
    target_examples: int,
    seed: int,
) -> tuple[list[dict[str, list[int]]], bool]:
    valid_examples: list[dict[str, list[int]]] = []
    seen_inputs: set[tuple[int, ...]] = set()
    used_generated_examples = False
    published_output_vocab_size = int(getattr(candidate_output_encoder, "vocab_size", 0) or 0)
    if published_output_vocab_size <= 0:
        return valid_examples, used_generated_examples

    def _try_append(raw_input: Any, raw_output: Any) -> bool:
        normalized_input = _normalize_raw_sequence(raw_input)
        try:
            encoded_input = _encode_artifact_only_input(
                normalized_input,
                input_encoder=input_encoder,
                max_seq_len=max_seq_len,
            )
            expected_output = _encode_artifact_only_expected_output_tokens(
                raw_output,
                output_encoder=candidate_output_encoder,
                published_output_vocab_size=published_output_vocab_size,
                max_seq_len=max_seq_len,
            )
        except (TypeError, ValueError):
            return False
        input_key = tuple(int(token) for token in encoded_input.tolist())
        if input_key in seen_inputs:
            return False
        seen_inputs.add(input_key)
        valid_examples.append(
            {
                "input": [int(value) for value in normalized_input],
                "output": [int(value) for value in expected_output.tolist()],
            }
        )
        return True

    ground_truth_function = _load_artifact_only_ground_truth_function(task_assets)
    for example in task_assets.task_spec.get("test_lists", []):
        _try_append(example.get("input", []), example.get("output", []))
        if len(valid_examples) >= int(target_examples):
            return valid_examples, used_generated_examples
    if ground_truth_function is None:
        return valid_examples, used_generated_examples

    rng = random.Random(seed)
    candidate_input_tokens = _artifact_only_filter_encodable_input_tokens(
        _artifact_only_task_input_token_support(task_assets),
        input_encoder=input_encoder,
    )
    if not candidate_input_tokens:
        candidate_input_tokens = _artifact_only_filter_encodable_input_tokens(
            _published_task_input_token_support(task),
            input_encoder=input_encoder,
        )
    if not candidate_input_tokens:
        return valid_examples, used_generated_examples
    sequence_length = max_seq_len - 1
    if sequence_length <= 0:
        return valid_examples, used_generated_examples

    low_value = candidate_input_tokens[0]
    second_value = candidate_input_tokens[1] if len(candidate_input_tokens) > 1 else low_value
    mid_value = candidate_input_tokens[len(candidate_input_tokens) // 2]
    high_value = candidate_input_tokens[-1]
    structured_inputs: list[list[int]] = []
    seen_structured_inputs: set[tuple[int, ...]] = set()

    def _append_structured_input(values: list[int]) -> None:
        normalized = [int(value) for value in values[:sequence_length]]
        if len(normalized) != sequence_length:
            return
        input_key = tuple(normalized)
        if input_key in seen_structured_inputs:
            return
        seen_structured_inputs.add(input_key)
        structured_inputs.append(normalized)

    ascending = [
        candidate_input_tokens[min(index, len(candidate_input_tokens) - 1)]
        for index in range(sequence_length)
    ]
    descending = list(reversed(ascending))
    _append_structured_input([low_value] * sequence_length)
    _append_structured_input([second_value] * sequence_length)
    _append_structured_input([mid_value] * sequence_length)
    _append_structured_input([high_value] * sequence_length)
    _append_structured_input(ascending)
    _append_structured_input(descending)
    if sequence_length >= 2:
        _append_structured_input(
            [low_value if index % 2 == 0 else high_value for index in range(sequence_length)]
        )
        _append_structured_input(
            [high_value if index % 2 == 0 else low_value for index in range(sequence_length)]
        )
        tail_equal = [low_value] * sequence_length
        tail_equal[-2:] = [high_value, high_value]
        _append_structured_input(tail_equal)
        tail_distinct = [low_value] * sequence_length
        tail_distinct[-2:] = [high_value, second_value]
        _append_structured_input(tail_distinct)
    if sequence_length >= 3:
        duplicate_rich = [low_value, low_value] + [mid_value] * max(0, sequence_length - 2)
        all_unique = [
            candidate_input_tokens[min(index, len(candidate_input_tokens) - 1)]
            for index in range(sequence_length)
        ]
        _append_structured_input(duplicate_rich[:sequence_length])
        _append_structured_input(all_unique[:sequence_length])

    for raw_input in structured_inputs:
        try:
            raw_output = ground_truth_function(list(raw_input))
        except Exception:
            continue
        if _try_append(raw_input, raw_output):
            used_generated_examples = True
        if len(valid_examples) >= int(target_examples):
            return valid_examples, used_generated_examples

    max_attempts = max(int(target_examples) * 64, 1024)
    attempts = 0
    while len(valid_examples) < int(target_examples) and attempts < max_attempts:
        attempts += 1
        raw_input = [rng.choice(candidate_input_tokens) for _ in range(sequence_length)]
        try:
            raw_output = ground_truth_function(list(raw_input))
        except Exception:
            continue
        if _try_append(raw_input, raw_output):
            used_generated_examples = True
    return valid_examples, used_generated_examples


def _artifact_only_candidate_output_support_size(
    examples: list[dict[str, list[int]]],
) -> int:
    support: set[int] = set()
    for example in examples:
        support.update(int(token) for token in example["output"])
    return len(support)


def _published_task_uses_attention(task: InterpBenchTask) -> bool:
    return _published_task_attention_edge_count(task) > 0


def _published_task_attention_edge_count(task: InterpBenchTask) -> int:
    return sum(
        any(token in f"{src} {dst}" for token in ("hook_q_input", "hook_k_input", "hook_v_input", "attn.hook_"))
        for src, dst in task.gt_edges
    )


def _published_task_uses_mlp(task: InterpBenchTask) -> bool:
    return _published_task_mlp_edge_count(task) > 0


def _published_task_mlp_edge_count(task: InterpBenchTask) -> int:
    return sum(1 for src, dst in task.gt_edges if "hook_mlp" in f"{src} {dst}")


def _published_task_active_layer_count(task: InterpBenchTask) -> int:
    active_layers: set[int] = set()
    for src, dst in task.gt_edges:
        for endpoint in (src, dst):
            if not isinstance(endpoint, str):
                continue
            for token in endpoint.split("."):
                if token.isdigit():
                    active_layers.add(int(token))
                    break
    return len(active_layers)


def _artifact_only_candidate_structural_score(
    *,
    task: InterpBenchTask,
    task_assets: AdditionalTracrBenchTaskAssets,
    compatible_examples: list[dict[str, list[int]]],
) -> float:
    rasp_code = str(task_assets.task_spec.get("rasp_code", "") or "").lower()
    attention_like_ops = (
        rasp_code.count("rasp.select(")
        + rasp_code.count("rasp.aggregate(")
        + rasp_code.count("rasp.selectorwidth(")
    )
    map_like_ops = rasp_code.count("rasp.map(") + rasp_code.count("rasp.sequencemap(")
    number_of_rasp_functions = int(task_assets.task_spec.get("number_of_rasp_functions", 0) or 0)
    output_support_size = _artifact_only_candidate_output_support_size(compatible_examples)
    published_output_vocab_size = int(
        task.config.get("d_vocab_out", 0) or getattr(task.model.cfg, "d_vocab_out", 0) or 0
    )
    published_edge_count = max(1, len(task.gt_edges))
    published_attn_edges = _published_task_attention_edge_count(task)
    published_active_layers = _published_task_active_layer_count(task)
    expected_attention_ops = min(
        4,
        (1 if published_attn_edges > 0 else 0)
        + round(3.0 * (published_attn_edges / published_edge_count)),
    )
    if published_edge_count <= 6:
        expected_complexity = 4
    elif published_edge_count <= 15:
        expected_complexity = 7
    elif published_edge_count <= 30:
        expected_complexity = 10
    else:
        expected_complexity = 14

    score = 0.0
    if published_attn_edges > 0 and attention_like_ops == 0:
        score -= 1.5
    elif published_attn_edges == 0 and attention_like_ops > 0:
        score -= 1.0
    score -= 0.60 * abs(min(attention_like_ops, 4) - expected_attention_ops)
    if published_active_layers >= 3:
        score += 0.5 if attention_like_ops >= 2 else -0.5
    elif published_active_layers <= 1:
        score += 0.5 if attention_like_ops <= 1 else -0.5
    if _published_task_uses_mlp(task):
        score += 0.5 if map_like_ops > 0 else -0.5
    output_gap = abs(output_support_size - published_output_vocab_size)
    score -= 1.5 * output_gap / max(1, published_output_vocab_size)
    score -= abs(number_of_rasp_functions - expected_complexity) / 8.0
    score += min(len(compatible_examples), 128) / 512.0
    return score


def _compute_candidate_expected_outputs_for_inputs(
    *,
    task_assets: AdditionalTracrBenchTaskAssets,
    published_output_vocab_size: int,
    max_seq_len: int,
    raw_inputs: list[list[int]],
) -> list[torch.Tensor | None]:
    ground_truth_function = _load_artifact_only_ground_truth_function(task_assets)
    if ground_truth_function is None:
        return [None for _ in raw_inputs]
    candidate_output_encoder = _build_published_domain_output_encoder(
        task_assets,
        published_output_vocab_size=published_output_vocab_size,
    )
    outputs: list[torch.Tensor | None] = []
    for raw_input in raw_inputs:
        try:
            raw_output = ground_truth_function(list(raw_input))
            encoded_output = _encode_artifact_only_expected_output_tokens(
                raw_output,
                output_encoder=candidate_output_encoder,
                published_output_vocab_size=published_output_vocab_size,
                max_seq_len=max_seq_len,
            )
        except Exception:
            outputs.append(None)
            continue
        outputs.append(encoded_output)
    return outputs


def _build_discriminative_artifact_only_inputs(
    *,
    candidate_matches: list[ArtifactOnlyAdditionalTracrBenchMatch],
    input_encoder: Any,
    published_output_vocab_size: int,
    max_seq_len: int,
    seed: int,
    target_examples: int = 128,
    max_attempts: int = 4096,
) -> list[list[int]]:
    if not candidate_matches:
        return []
    rng = random.Random(seed)
    candidate_input_tokens = _artifact_only_filter_encodable_input_tokens(
        list(range(max(0, int(getattr(input_encoder, "vocab_size", 0) or 0)))),
        input_encoder=input_encoder,
    )
    if not candidate_input_tokens:
        return []
    candidate_lengths = {
        len(example["input"])
        for match in candidate_matches
        for example in match.compatible_examples
        if 0 < len(example["input"]) <= max_seq_len - 1
    }
    if not candidate_lengths:
        candidate_lengths = set(range(1, max_seq_len))

    def _build_structured_probe_inputs() -> list[list[int]]:
        if not candidate_input_tokens:
            return []
        low_value = candidate_input_tokens[0]
        second_value = candidate_input_tokens[1] if len(candidate_input_tokens) > 1 else low_value
        mid_value = candidate_input_tokens[len(candidate_input_tokens) // 2]
        high_value = candidate_input_tokens[-1]
        seen: set[tuple[int, ...]] = set()
        probes: list[list[int]] = []

        def _append_probe(values: list[int]) -> None:
            if not values:
                return
            normalized = [int(value) for value in values]
            probe_key = tuple(normalized)
            if probe_key in seen:
                return
            seen.add(probe_key)
            probes.append(normalized)

        for sequence_length in sorted(candidate_lengths):
            if sequence_length <= 0 or sequence_length > max_seq_len - 1:
                continue
            ascending = [
                candidate_input_tokens[min(idx, len(candidate_input_tokens) - 1)]
                for idx in range(sequence_length)
            ]
            descending = list(reversed(ascending))
            _append_probe([second_value] * sequence_length)
            _append_probe([low_value] * sequence_length)
            _append_probe([mid_value] * sequence_length)
            _append_probe([high_value] * sequence_length)
            _append_probe(ascending)
            _append_probe(descending)
            if sequence_length >= 2:
                _append_probe(
                    [low_value if idx % 2 == 0 else high_value for idx in range(sequence_length)]
                )
                _append_probe(
                    [high_value if idx % 2 == 0 else low_value for idx in range(sequence_length)]
                )
                distinctive = [low_value] * sequence_length
                distinctive[1] = high_value
                _append_probe(distinctive)
                tail_high = [low_value] * max(0, sequence_length - 2) + [low_value, high_value]
                tail_low = [low_value] * max(0, sequence_length - 2) + [high_value, low_value]
                _append_probe(tail_high)
                _append_probe(tail_low)
                duplicated_prefix = [low_value, low_value] + [mid_value] * max(0, sequence_length - 2)
                repeated_blocks = [low_value, low_value] + [high_value] * max(0, sequence_length - 2)
                mirrored_duplicates = [low_value, mid_value] * ((sequence_length + 1) // 2)
                _append_probe(duplicated_prefix[:sequence_length])
                _append_probe(repeated_blocks[:sequence_length])
                _append_probe(mirrored_duplicates[:sequence_length])
            if sequence_length >= 3:
                half = (sequence_length + 1) // 2
                prefix = [
                    candidate_input_tokens[min(idx, len(candidate_input_tokens) - 1)]
                    for idx in range(half)
                ]
                palindrome = prefix + prefix[-2::-1] if sequence_length % 2 else prefix + prefix[::-1]
                palindrome = palindrome[:sequence_length]
                near_palindrome = list(palindrome)
                near_palindrome[-1] = high_value if near_palindrome[-1] != high_value else low_value
                _append_probe(palindrome)
                _append_probe(near_palindrome)
        return probes[:target_examples]

    discriminative_inputs: dict[tuple[int, ...], int] = {}

    def _score_input(raw_input: list[int]) -> None:
        input_key = tuple(raw_input)
        if input_key in discriminative_inputs:
            return
        outputs_for_input: set[tuple[int, ...]] = set()
        valid_candidates = 0
        for match in candidate_matches:
            encoded_output = _compute_candidate_expected_outputs_for_inputs(
                task_assets=match.task_assets,
                published_output_vocab_size=published_output_vocab_size,
                max_seq_len=max_seq_len,
                raw_inputs=[raw_input],
            )[0]
            if encoded_output is None:
                continue
            valid_candidates += 1
            outputs_for_input.add(tuple(int(token) for token in encoded_output.tolist()))
        if valid_candidates >= 2 and len(outputs_for_input) >= 2:
            discriminative_inputs[input_key] = len(outputs_for_input)

    for raw_input in _build_structured_probe_inputs():
        _score_input(raw_input)

    attempts = 0
    while attempts < max_attempts and len(discriminative_inputs) < target_examples * 2:
        attempts += 1
        sequence_length = rng.choice(sorted(candidate_lengths))
        raw_input = [rng.choice(candidate_input_tokens) for _ in range(sequence_length)]
        _score_input(raw_input)

    ranked_inputs = sorted(discriminative_inputs.items(), key=lambda item: item[1], reverse=True)
    return [list(input_key) for input_key, _ in ranked_inputs[:target_examples]]


def _rerank_artifact_only_candidates_discriminatively(
    *,
    task: InterpBenchTask,
    candidate_matches: list[ArtifactOnlyAdditionalTracrBenchMatch],
    input_encoder: Any,
    published_output_vocab_size: int,
    max_seq_len: int,
) -> list[ArtifactOnlyAdditionalTracrBenchMatch]:
    scored_candidates = list(candidate_matches)
    discriminative_inputs = _build_discriminative_artifact_only_inputs(
        candidate_matches=scored_candidates,
        input_encoder=input_encoder,
        published_output_vocab_size=published_output_vocab_size,
        max_seq_len=max_seq_len,
        seed=_stable_artifact_only_seed(task.case_id, "discriminative"),
    )
    if not discriminative_inputs:
        return candidate_matches

    model_device = next(task.model.parameters()).device
    encoded_inputs = torch.stack(
        [
            _encode_artifact_only_input(
                raw_input,
                input_encoder=input_encoder,
                max_seq_len=max_seq_len,
            )
            for raw_input in discriminative_inputs
        ],
        dim=0,
    ).to(model_device)
    task.model.eval()
    with torch.no_grad():
        predicted = task.model(encoded_inputs).argmax(dim=-1).detach().to(device="cpu")

    candidate_scores: list[tuple[float, float, int, ArtifactOnlyAdditionalTracrBenchMatch]] = []
    for match in scored_candidates:
        expected_outputs = _compute_candidate_expected_outputs_for_inputs(
            task_assets=match.task_assets,
            published_output_vocab_size=published_output_vocab_size,
            max_seq_len=max_seq_len,
            raw_inputs=discriminative_inputs,
        )
        token_match_values: list[torch.Tensor] = []
        exact_match_values: list[torch.Tensor] = []
        valid_examples = 0
        for example_index, expected_output in enumerate(expected_outputs):
            if expected_output is None:
                continue
            valid_examples += 1
            expected_length = int(expected_output.shape[0])
            observed_output = predicted[example_index, 1 : 1 + expected_length]
            if int(observed_output.shape[0]) != expected_length:
                continue
            matches = observed_output.eq(expected_output)
            token_match_values.append(matches.float())
            exact_match_values.append(matches.all().float().reshape(1))
        if token_match_values and exact_match_values:
            discriminative_token_accuracy = float(torch.cat(token_match_values).mean().item())
            discriminative_exact_accuracy = float(torch.cat(exact_match_values).mean().item())
        else:
            discriminative_token_accuracy = -1.0
            discriminative_exact_accuracy = -1.0
        candidate_scores.append(
            (
                discriminative_exact_accuracy,
                discriminative_token_accuracy,
                valid_examples,
                replace(
                    match,
                    discriminative_exact_example_accuracy=discriminative_exact_accuracy,
                    discriminative_token_accuracy=discriminative_token_accuracy,
                    discriminative_evaluated_examples=valid_examples,
                ),
            )
        )

    candidate_scores.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[3].structural_score,
            item[3].exact_example_accuracy,
            item[3].token_accuracy,
            item[2],
        ),
        reverse=True,
    )
    return [match for _, _, _, match in candidate_scores]


def _build_artifact_only_equivalence_probe_inputs(
    *,
    candidate_matches: list[ArtifactOnlyAdditionalTracrBenchMatch],
    input_encoder: Any,
    max_seq_len: int,
) -> list[list[int]]:
    probe_inputs: list[list[int]] = []
    seen_inputs: set[tuple[int, ...]] = set()

    def _append_probe(raw_input: list[int]) -> None:
        if not raw_input or len(raw_input) > max_seq_len - 1:
            return
        input_key = tuple(raw_input)
        if input_key in seen_inputs:
            return
        seen_inputs.add(input_key)
        probe_inputs.append(raw_input)

    for match in candidate_matches:
        for example in match.compatible_examples:
            _append_probe(list(int(token) for token in example["input"]))
    return probe_inputs


def _group_artifact_only_equivalent_candidates(
    *,
    candidate_matches: list[ArtifactOnlyAdditionalTracrBenchMatch],
    input_encoder: Any,
    published_output_vocab_size: int,
    max_seq_len: int,
) -> list[list[ArtifactOnlyAdditionalTracrBenchMatch]]:
    top_candidates = list(candidate_matches[:8])
    if len(top_candidates) <= 1:
        return [top_candidates] if top_candidates else []

    probe_inputs = _build_artifact_only_equivalence_probe_inputs(
        candidate_matches=top_candidates,
        input_encoder=input_encoder,
        max_seq_len=max_seq_len,
    )
    if not probe_inputs:
        return [[match] for match in top_candidates]

    grouped_candidates: dict[tuple[tuple[int, ...] | None, ...], list[ArtifactOnlyAdditionalTracrBenchMatch]] = {}
    for match in top_candidates:
        expected_outputs = _compute_candidate_expected_outputs_for_inputs(
            task_assets=match.task_assets,
            published_output_vocab_size=published_output_vocab_size,
            max_seq_len=max_seq_len,
            raw_inputs=probe_inputs,
        )
        signature = tuple(
            None if encoded_output is None else tuple(int(token) for token in encoded_output.tolist())
            for encoded_output in expected_outputs
        )
        grouped_candidates.setdefault(signature, []).append(match)

    equivalence_groups = list(grouped_candidates.values())
    equivalence_groups.sort(
        key=lambda group: (
            max(_artifact_only_candidate_best_exact(match) for match in group),
            max(_artifact_only_candidate_best_token(match) for match in group),
            max(match.structural_score for match in group),
            max(match.evaluated_examples for match in group),
        ),
        reverse=True,
    )
    for group in equivalence_groups:
        group.sort(
            key=lambda match: (
                _artifact_only_candidate_best_exact(match),
                _artifact_only_candidate_best_token(match),
                match.structural_score,
                match.output_support_size,
                match.evaluated_examples,
                match.task_assets.task_name,
            ),
            reverse=True,
        )
    return equivalence_groups


def _score_artifact_only_candidate(
    *,
    task: InterpBenchTask,
    task_assets: AdditionalTracrBenchTaskAssets,
    input_encoder: Any,
    published_output_vocab_size: int,
    categorical: bool,
    sample_limit: int = 128,
    min_examples: int = 32,
) -> ArtifactOnlyAdditionalTracrBenchMatch | None:
    ll_config = dict(task.config)
    max_seq_len = int(ll_config.get("n_ctx", 0) or getattr(task.model.cfg, "n_ctx", 0) or 0)
    if max_seq_len <= 0:
        return None

    candidate_output_encoder = _build_published_domain_output_encoder(
        task_assets,
        published_output_vocab_size=published_output_vocab_size,
    )
    compatible_examples, used_generated_examples = _iter_valid_artifact_only_task_examples(
        task=task,
        task_assets=task_assets,
        input_encoder=input_encoder,
        candidate_output_encoder=candidate_output_encoder,
        max_seq_len=max_seq_len,
        target_examples=sample_limit,
        seed=_stable_artifact_only_seed(task.case_id, task_assets.task_name, "candidate"),
    )
    if len(compatible_examples) < int(min_examples):
        return None

    encoded_inputs = [
        _encode_artifact_only_input(
            example["input"],
            input_encoder=input_encoder,
            max_seq_len=max_seq_len,
        )
        for example in compatible_examples
    ]
    expected_outputs = [
        torch.tensor(example["output"], dtype=torch.long)
        for example in compatible_examples
    ]

    model_device = next(task.model.parameters()).device
    batch = torch.stack(encoded_inputs, dim=0).to(model_device)
    task.model.eval()
    with torch.no_grad():
        predicted = task.model(batch).argmax(dim=-1).detach().to(device="cpu")

    token_match_values: list[torch.Tensor] = []
    exact_match_values: list[torch.Tensor] = []
    for example_index, expected_output in enumerate(expected_outputs):
        expected_length = int(expected_output.shape[0])
        observed_output = predicted[example_index, 1 : 1 + expected_length]
        if int(observed_output.shape[0]) != expected_length:
            return None
        matches = observed_output.eq(expected_output)
        token_match_values.append(matches.float())
        exact_match_values.append(matches.all().float().reshape(1))
    token_matches = torch.cat(token_match_values)
    exact_matches = torch.cat(exact_match_values)
    return ArtifactOnlyAdditionalTracrBenchMatch(
        task_assets=task_assets,
        input_encoder=input_encoder,
        output_encoder=candidate_output_encoder,
        categorical=bool(categorical),
        evaluated_examples=len(expected_outputs),
        exact_example_accuracy=float(exact_matches.float().mean().item()),
        token_accuracy=float(token_matches.float().mean().item()),
        compatible_examples=tuple(compatible_examples),
        output_support_size=_artifact_only_candidate_output_support_size(compatible_examples),
        used_generated_examples=bool(used_generated_examples),
        structural_score=_artifact_only_candidate_structural_score(
            task=task,
            task_assets=task_assets,
            compatible_examples=compatible_examples,
        ),
    )


def _published_task_is_categorical(task: InterpBenchTask) -> bool:
    if task.task_type:
        return task.task_type != "regression"
    d_vocab_out = int(task.config.get("d_vocab_out", 0) or getattr(task.model.cfg, "d_vocab_out", 0) or 0)
    return d_vocab_out > 1


def _score_artifact_only_named_candidate(
    *,
    case_id: str,
    task: InterpBenchTask,
    input_encoder: Any,
    published_output_vocab_size: int,
    categorical: bool,
    task_name: str,
) -> ArtifactOnlyAdditionalTracrBenchMatch | None:
    try:
        task_assets = resolve_tracrbench_task_assets(task_name)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None
    try:
        return _score_artifact_only_candidate(
            task=task,
            task_assets=AdditionalTracrBenchTaskAssets(
                case_id=case_id,
                task_name=task_assets.task_name,
                task_spec=task_assets.task_spec,
                task_dir=task_assets.task_dir,
                encoder_path=task_assets.encoder_path,
                tl_model_path=task_assets.tl_model_path,
            ),
            input_encoder=input_encoder,
            published_output_vocab_size=published_output_vocab_size,
            categorical=bool(categorical),
        )
    except (ValueError, TypeError, KeyError):
        return None


def _artifact_only_candidate_is_high_confidence(
    match: ArtifactOnlyAdditionalTracrBenchMatch,
) -> bool:
    return (
        match.exact_example_accuracy >= 0.999
        or (
            match.exact_example_accuracy >= 0.95
            and match.token_accuracy >= 0.95
        )
    )


def _select_artifact_only_task_match(
    case_id: str,
    *,
    task: InterpBenchTask,
    resolution_mode: str = "strict",
) -> ArtifactOnlyAdditionalTracrBenchMatch:
    if resolution_mode not in {"strict", "canonical"}:
        raise ValueError(f"Unsupported ATB artifact-only resolution mode {resolution_mode!r}.")
    cache_key = (case_id, resolution_mode)
    cached = _ARTIFACT_ONLY_TASK_MATCH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    ll_config = dict(task.config)
    max_seq_len = int(ll_config.get("n_ctx", 0) or getattr(task.model.cfg, "n_ctx", 0) or 0)
    if max_seq_len <= 0:
        raise ValueError(f"Published ATB task {case_id!r} exposes no valid n_ctx.")

    input_encoder, output_encoder = _build_published_domain_encoders(task)
    published_output_vocab_size = int(getattr(output_encoder, "vocab_size", 0) or 0)
    categorical = _published_task_is_categorical(task)
    try:
        canonical_task_name = resolve_additional_tracrbench_task_name(case_id)
    except FileNotFoundError:
        canonical_task_name = None
    if resolution_mode == "canonical":
        if canonical_task_name is None:
            raise ValueError(
                f"Canonical artifact-only resolution requested for ATB case {case_id!r}, "
                "but no canonical raw task name is available."
            )
        canonical_match = _score_artifact_only_named_candidate(
            case_id=case_id,
            task=task,
            input_encoder=input_encoder,
            published_output_vocab_size=published_output_vocab_size,
            categorical=categorical,
            task_name=canonical_task_name,
        )
        if canonical_match is None:
            raise ValueError(
                f"Canonical raw task {canonical_task_name!r} for ATB case {case_id!r} "
                "could not be reconstructed."
            )
        _ARTIFACT_ONLY_TASK_MATCH_CACHE[cache_key] = canonical_match
        return canonical_match

    validation_manifest = load_additional_tracrbench_validation_manifest()
    validation_results = validation_manifest.get("results", {})
    validated_payload = validation_results.get(case_id)
    if isinstance(validated_payload, dict) and validated_payload.get("status") == "validated":
        manifest_task_name = validated_payload.get("task_name")
        manifest_categorical = bool(validated_payload.get("categorical", categorical))
        if canonical_task_name is not None and canonical_task_name != manifest_task_name:
            canonical_match = _score_artifact_only_named_candidate(
                case_id=case_id,
                task=task,
                input_encoder=input_encoder,
                published_output_vocab_size=published_output_vocab_size,
                categorical=manifest_categorical,
                task_name=canonical_task_name,
            )
            if (
                canonical_match is not None
                and _artifact_only_candidate_is_high_confidence(canonical_match)
            ):
                _ARTIFACT_ONLY_TASK_MATCH_CACHE[cache_key] = canonical_match
                return canonical_match
        if isinstance(manifest_task_name, str) and manifest_task_name:
            manifest_match = _score_artifact_only_named_candidate(
                case_id=case_id,
                task=task,
                input_encoder=input_encoder,
                published_output_vocab_size=published_output_vocab_size,
                categorical=manifest_categorical,
                task_name=manifest_task_name,
            )
            if manifest_match is not None:
                _ARTIFACT_ONLY_TASK_MATCH_CACHE[cache_key] = manifest_match
                return manifest_match
            raise ValueError(
                f"Validated ATB manifest entry for case {case_id!r} could not be reconstructed "
                f"for task {manifest_task_name!r}."
            )

    candidate_matches: list[ArtifactOnlyAdditionalTracrBenchMatch] = []
    task_names = list_tracrbench_task_names()
    if canonical_task_name is not None and canonical_task_name in task_names:
        task_names = [canonical_task_name] + [
            task_name for task_name in task_names if task_name != canonical_task_name
        ]
    for task_name in task_names:
        match = _score_artifact_only_named_candidate(
            case_id=case_id,
            task=task,
            input_encoder=input_encoder,
            published_output_vocab_size=published_output_vocab_size,
            categorical=categorical,
            task_name=task_name,
        )
        if match is not None:
            candidate_matches.append(match)

    if not candidate_matches:
        raise ArtifactOnlyTaskMatchError(
            f"Could not resolve any compatible raw TracrBench task for curated ATB case {case_id!r}.",
            top_candidates=[],
        )

    candidate_matches.sort(
        key=lambda match: (
            match.exact_example_accuracy,
            match.token_accuracy,
            match.structural_score,
            match.output_support_size,
            match.evaluated_examples,
        ),
        reverse=True,
    )
    candidate_matches = _rerank_artifact_only_candidates_discriminatively(
        task=task,
        candidate_matches=candidate_matches,
        input_encoder=input_encoder,
        published_output_vocab_size=published_output_vocab_size,
        max_seq_len=max_seq_len,
    )
    equivalence_groups = _group_artifact_only_equivalent_candidates(
        candidate_matches=candidate_matches,
        input_encoder=input_encoder,
        published_output_vocab_size=published_output_vocab_size,
        max_seq_len=max_seq_len,
    )
    best_group = equivalence_groups[0] if equivalence_groups else [candidate_matches[0]]
    best_group_leader = best_group[0]
    best = next(
        (
            match
            for match in best_group
            if canonical_task_name is not None and match.task_assets.task_name == canonical_task_name
        ),
        best_group_leader,
    )
    second = equivalence_groups[1][0] if len(equivalence_groups) > 1 else None
    best_exact = _artifact_only_candidate_best_exact(best_group_leader)
    best_token = _artifact_only_candidate_best_token(best_group_leader)
    best_discriminative_exact = float(best_group_leader.discriminative_exact_example_accuracy)
    second_exact = _artifact_only_candidate_best_exact(second) if second is not None else -1.0
    second_token = _artifact_only_candidate_best_token(second) if second is not None else -1.0
    second_discriminative_exact = (
        float(second.discriminative_exact_example_accuracy) if second is not None else -1.0
    )
    strong_best = (
        best_exact >= 0.999
        or (
            best_exact >= 0.95
            and (
                second is None
                or best_exact - second_exact >= 0.10
                or best_token - second_token >= 0.05
                or best_group_leader.structural_score - second.structural_score >= 0.50
            )
        )
        or (
            best_exact >= 0.70
            and best_token >= 0.75
            and best_discriminative_exact >= 0.75
            and (
                second is None
                or best_exact - second_exact >= 0.20
                or best_token - second_token >= 0.10
                or best_discriminative_exact - second_discriminative_exact >= 0.20
                or best_group_leader.structural_score - second.structural_score >= 0.75
            )
        )
    )
    if not strong_best:
        top_candidates = [
            {
                "task_name": match.task_assets.task_name,
                "exact_example_accuracy": float(match.exact_example_accuracy),
                "token_accuracy": float(match.token_accuracy),
                "discriminative_exact_example_accuracy": float(
                    match.discriminative_exact_example_accuracy
                ),
                "discriminative_token_accuracy": float(match.discriminative_token_accuracy),
                "structural_score": float(match.structural_score),
                "output_support_size": int(match.output_support_size),
                "evaluated_examples": int(match.evaluated_examples),
                "used_generated_examples": bool(match.used_generated_examples),
            }
            for match in candidate_matches[:5]
        ]
        top = ", ".join(
            f"{candidate['task_name']}: exact={candidate['exact_example_accuracy']:.3f} "
            f"token={candidate['token_accuracy']:.3f} "
            f"disc_exact={candidate['discriminative_exact_example_accuracy']:.3f} "
            f"disc_token={candidate['discriminative_token_accuracy']:.3f} "
            f"structural={candidate['structural_score']:.3f} "
            f"support={candidate['output_support_size']} n={candidate['evaluated_examples']}"
            for candidate in top_candidates
        )
        raise ArtifactOnlyTaskMatchError(
            f"Ambiguous or weak raw TracrBench mapping for curated ATB case {case_id!r}. "
            f"Top candidates: {top}",
            top_candidates=top_candidates,
        )

    _ARTIFACT_ONLY_TASK_MATCH_CACHE[cache_key] = best
    return best


def validate_artifact_only_additional_tracrbench_case(
    case_id: str,
    *,
    task: InterpBenchTask | None = None,
    train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    resolution_mode: str = "strict",
) -> ArtifactOnlyAdditionalTracrBenchValidationResult:
    """Validate one artifact-only curated ATB reconstruction end to end."""
    published_task = task if task is not None else load_interpbench_task(case_id, device="cpu")
    match = _select_artifact_only_task_match(
        case_id,
        task=published_task,
        resolution_mode=resolution_mode,
    )
    try:
        canonical_task_name = resolve_additional_tracrbench_task_name(case_id)
    except FileNotFoundError:
        canonical_task_name = None
    reconstructed_case = _load_artifact_only_additional_tracrbench_case(
        case_id,
        task=published_task,
        resolution_mode=resolution_mode,
    )
    required_examples = (
        int(train_support_size)
        + int(train_query_size)
        + int(val_support_size)
        + int(val_query_size)
    )
    unique_dataset = reconstructed_case.get_clean_data(
        max_samples=required_examples,
        unique_data=True,
    )
    replacement_dataset = reconstructed_case.get_clean_data(
        max_samples=required_examples,
        unique_data=False,
    )
    build_interpbench_example_pools(
        published_task,
        batch_size=max(1, min(required_examples, 8)),
        train_support_size=train_support_size,
        train_query_size=train_query_size,
        val_support_size=val_support_size,
        val_query_size=val_query_size,
        device="cpu",
        resolution_mode=resolution_mode,
    )
    return ArtifactOnlyAdditionalTracrBenchValidationResult(
        case_id=case_id,
        task_name=match.task_assets.task_name,
        canonical_task_name=canonical_task_name,
        categorical=bool(match.categorical),
        resolution_mode=resolution_mode,
        evaluated_examples=int(match.evaluated_examples),
        exact_example_accuracy=float(match.exact_example_accuracy),
        token_accuracy=float(match.token_accuracy),
        required_examples=int(required_examples),
        unique_examples_available=int(unique_dataset.get_inputs().shape[0]),
        replacement_examples_available=int(replacement_dataset.get_inputs().shape[0]),
        output_support_size=int(match.output_support_size),
        structural_score=float(match.structural_score),
        used_generated_examples=bool(match.used_generated_examples),
    )


def _load_artifact_only_additional_tracrbench_case(
    case_id: str,
    *,
    task: InterpBenchTask | None = None,
    resolution_mode: str = "strict",
) -> ArtifactOnlyAdditionalTracrBenchCase:
    published_task = task if task is not None else load_interpbench_task(case_id, device="cpu")
    match = _select_artifact_only_task_match(
        case_id,
        task=published_task,
        resolution_mode=resolution_mode,
    )
    ll_config = dict(published_task.config)
    max_seq_len = int(ll_config.get("n_ctx", 0) or getattr(published_task.model.cfg, "n_ctx", 0) or 0)
    output_vocab_size = int(
        ll_config.get("d_vocab_out", 0)
        or getattr(published_task.model.cfg, "d_vocab_out", 0)
        or getattr(match.output_encoder, "vocab_size", 0)
        or 0
    )
    task_description = str(
        match.task_assets.task_spec.get("instruction", "")
        or match.task_assets.task_spec.get("description", "")
        or match.task_assets.task_name
    )
    return ArtifactOnlyAdditionalTracrBenchCase(
        case_id=case_id,
        task_name=match.task_assets.task_name,
        task_description=task_description,
        test_lists=tuple(match.compatible_examples),
        input_encoder=match.input_encoder,
        output_encoder=match.output_encoder,
        published_model=published_task.model,
        max_seq_len=max_seq_len,
        output_vocab_size=output_vocab_size,
        categorical=bool(match.categorical),
        task_spec=dict(match.task_assets.task_spec),
    )


def _load_staged_interpbench_case_class(case_id: str) -> type["BenchmarkCase"] | None:
    from circuits_benchmark.benchmark.benchmark_case import BenchmarkCase

    case_module_path = resolve_additional_tracrbench_case_module_path(case_id)
    if case_module_path is None:
        return None

    module_name = f"mi.additional_tracrbench_cases.case_{case_id}"
    spec = importlib.util.spec_from_file_location(module_name, case_module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import spec for {case_module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    case_classes = [
        value
        for value in vars(module).values()
        if inspect.isclass(value)
        and issubclass(value, BenchmarkCase)
        and value is not BenchmarkCase
        and value.__module__ == module_name
    ]
    if len(case_classes) != 1:
        raise AttributeError(
            f"Expected staged AdditionalTracrBench module {case_module_path} "
            f"to define exactly one BenchmarkCase subclass, found {len(case_classes)}."
        )
    return case_classes[0]


def load_interpbench_benchmark_case(
    case_id: str,
    *,
    task: InterpBenchTask | None = None,
    resolution_mode: str = "strict",
) -> Any:
    """Instantiate a benchmark-native or experimental artifact-only case for one case ID."""
    from circuits_benchmark.utils.get_cases import get_cases

    cases = get_cases(indices=[case_id])
    if len(cases) == 1:
        return cases[0]
    if len(cases) > 1:
        raise ValueError(
            f"Expected exactly one InterpBench benchmark case for {case_id!r}, got {len(cases)}"
        )

    case_cls = _load_staged_interpbench_case_class(case_id)
    if case_cls is not None:
        return case_cls()

    try:
        return _load_artifact_only_additional_tracrbench_case(
            case_id,
            task=task,
            resolution_mode=resolution_mode,
        )
    except FileNotFoundError:
        staged_dir = get_additional_tracrbench_cases_dir()
        raise FileNotFoundError(
            f"No benchmark-native case generator is available for {case_id!r}. "
            f"Expected either a vendored circuits_benchmark case, a staged "
            "AdditionalTracrBench module under "
            f"{staged_dir}, or the experimental artifact-only TracrBench "
            "reconstruction path."
        ) from None


def interpbench_uses_last_seq_output(case_name: str) -> bool:
    """Return whether this InterpBench case uses last-token outputs."""
    return "ioi" in case_name.lower()


def _slice_single_target(target: torch.Tensor, *, use_last_seq: bool) -> torch.Tensor:
    if use_last_seq:
        return target[-1]
    return target[1:]


def _slice_batched_tensor(values: torch.Tensor, *, use_last_seq: bool) -> torch.Tensor:
    if use_last_seq:
        return values[:, -1]
    return values[:, 1:]


def _slice_targets(
    targets: torch.Tensor | list[torch.Tensor],
    *,
    use_last_seq: bool,
) -> torch.Tensor | list[torch.Tensor]:
    if torch.is_tensor(targets):
        return _slice_batched_tensor(targets, use_last_seq=use_last_seq)
    return [_slice_single_target(target, use_last_seq=use_last_seq) for target in targets]


def _prepare_prompt_targets(
    targets: torch.Tensor | list[torch.Tensor],
    *,
    is_categorical: bool,
    use_last_seq: bool,
) -> torch.Tensor | list[torch.Tensor]:
    if torch.is_tensor(targets):
        prepared = targets.argmax(dim=-1, keepdim=True) if is_categorical else targets
        return _slice_targets(prepared, use_last_seq=use_last_seq)

    prepared_list = []
    for target in targets:
        prepared_list.append(
            target.argmax(dim=-1, keepdim=True) if is_categorical else target
        )
    return _slice_targets(prepared_list, use_last_seq=use_last_seq)


def _materialize_case_tensors(
    dataset: Any,
    *,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor | list[torch.Tensor]]:
    inputs = dataset.get_inputs()
    targets = dataset.get_targets()
    if not torch.is_tensor(inputs):
        inputs = torch.as_tensor(inputs)
    inputs = inputs.to(device)
    if torch.is_tensor(targets):
        targets = targets.to(device)
    else:
        targets = [target.to(device) for target in targets]
    return inputs, targets


def _slice_examples(
    values: torch.Tensor | list[torch.Tensor],
    start: int,
    stop: int,
) -> torch.Tensor | list[torch.Tensor]:
    if torch.is_tensor(values):
        return values[start:stop]
    return values[start:stop]


def _concat_examples(
    left: torch.Tensor | list[torch.Tensor],
    right: torch.Tensor | list[torch.Tensor],
) -> torch.Tensor | list[torch.Tensor]:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return torch.cat([left, right], dim=0)
    if torch.is_tensor(left) or torch.is_tensor(right):
        raise TypeError("Cannot concatenate mixed tensor/list prompt targets.")
    return [*left, *right]


def _build_prompt_pool(
    *,
    clean_inputs: torch.Tensor,
    corrupt_inputs: torch.Tensor,
    answers: torch.Tensor | list[torch.Tensor],
    wrong_answers: torch.Tensor | list[torch.Tensor],
    batch_size: int,
    drop_last: bool = True,
) -> InterpBenchPromptPool:
    pool_size = int(clean_inputs.shape[0])
    if pool_size <= 0:
        raise ValueError("InterpBench prompt pools must contain at least one example.")
    effective_batch_size = min(int(batch_size), pool_size)
    dataset = PromptDataset(
        clean_prompts=clean_inputs,
        corrupt_prompts=corrupt_inputs,
        answers=answers,
        wrong_answers=wrong_answers,
    )
    prompt_dataloader = IndexedPromptDataLoader(
        dataset,
        seq_len=int(clean_inputs.shape[1]),
        diverge_idx=0,
        batch_size=effective_batch_size,
        shuffle=False,
        drop_last=drop_last,
    )
    return InterpBenchPromptPool(
        clean_inputs=clean_inputs,
        corrupt_inputs=corrupt_inputs,
        answers=answers,
        wrong_answers=wrong_answers,
        prompt_dataloader=prompt_dataloader,
    )


def subset_interpbench_prompt_pool(
    prompt_pool: InterpBenchPromptPool,
    *,
    example_indices: list[int] | tuple[int, ...],
    batch_size: int,
) -> InterpBenchPromptPool:
    """Take a deterministic subset of one fixed prompt pool."""
    if not example_indices:
        raise ValueError("Prompt-pool subsets require at least one selected example.")
    indices = [int(index) for index in example_indices]
    max_index = int(prompt_pool.clean_inputs.shape[0]) - 1
    invalid = [index for index in indices if index < 0 or index > max_index]
    if invalid:
        raise ValueError(
            "Prompt-pool subset indices are out of range: "
            + ", ".join(str(index) for index in invalid)
        )
    clean_inputs = prompt_pool.clean_inputs[indices]
    corrupt_inputs = prompt_pool.corrupt_inputs[indices]
    if torch.is_tensor(prompt_pool.answers):
        answers = prompt_pool.answers[indices]
    else:
        answers = [prompt_pool.answers[index] for index in indices]
    if torch.is_tensor(prompt_pool.wrong_answers):
        wrong_answers = prompt_pool.wrong_answers[indices]
    else:
        wrong_answers = [prompt_pool.wrong_answers[index] for index in indices]
    return _build_prompt_pool(
        clean_inputs=clean_inputs,
        corrupt_inputs=corrupt_inputs,
        answers=answers,
        wrong_answers=wrong_answers,
        batch_size=batch_size,
        drop_last=False,
    )


def _build_behavior_pool(
    *,
    task: InterpBenchTask,
    clean_inputs: torch.Tensor,
    corrupt_inputs: torch.Tensor,
    batch_size: int,
) -> InterpBenchBehaviorPool:
    task.model.eval()
    with torch.no_grad():
        baseline_outputs = task.model(clean_inputs)

    dataset = TensorDataset(clean_inputs, corrupt_inputs, baseline_outputs)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return InterpBenchBehaviorPool(
        clean_inputs=clean_inputs,
        corrupt_inputs=corrupt_inputs,
        baseline_outputs=baseline_outputs,
        dataloader=dataloader,
    )


def _prepare_interpbench_fixed_pool_material(
    task: InterpBenchTask,
    *,
    train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    include_prompt_targets: bool = True,
    seed: int = 42,
    device: str = "cpu",
    resolution_mode: str = "strict",
) -> tuple[
    Any,
    str,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | list[torch.Tensor] | None,
    torch.Tensor | list[torch.Tensor] | None,
    dict[str, slice],
]:
    """Prepare the fixed InterpBench support/query slices shared by loaders."""
    benchmark_case = load_interpbench_benchmark_case(
        task.case_id,
        task=task,
        resolution_mode=resolution_mode,
    )
    case_name = benchmark_case.get_name()
    use_last_seq = interpbench_uses_last_seq_output(case_name)
    required = (
        int(train_support_size)
        + int(train_query_size)
        + int(val_support_size)
        + int(val_query_size)
    )
    if required <= 0:
        raise ValueError(f"Expected a positive pool size, got total={required}")

    def _load_case_data(unique_data: bool) -> tuple[torch.Tensor, Any, torch.Tensor, Any]:
        clean_dataset = benchmark_case.get_clean_data(
            max_samples=required,
            seed=seed,
            unique_data=unique_data,
        )
        corrupt_dataset = benchmark_case.get_corrupted_data(
            max_samples=required,
            seed=seed + 1,
            unique_data=unique_data,
        )
        clean_inputs, clean_targets = _materialize_case_tensors(clean_dataset, device=device)
        corrupt_inputs, corrupt_targets = _materialize_case_tensors(corrupt_dataset, device=device)
        return clean_inputs, clean_targets, corrupt_inputs, corrupt_targets

    clean_inputs, clean_targets, corrupt_inputs, corrupt_targets = _load_case_data(
        unique_data=True
    )
    available = min(int(clean_inputs.shape[0]), int(corrupt_inputs.shape[0]))
    if available < required:
        clean_inputs, clean_targets, corrupt_inputs, corrupt_targets = _load_case_data(
            unique_data=False
        )
        available = min(int(clean_inputs.shape[0]), int(corrupt_inputs.shape[0]))

    if available < required:
        raise ValueError(
            f"InterpBench case {task.case_id} produced only {available} usable examples, "
            f"but {required} are required for fixed train/validation pools."
        )

    clean_inputs = clean_inputs[:required]
    corrupt_inputs = corrupt_inputs[:required]
    answers: torch.Tensor | list[torch.Tensor] | None = None
    wrong_answers: torch.Tensor | list[torch.Tensor] | None = None
    if include_prompt_targets:
        clean_targets = _slice_examples(clean_targets, 0, required)
        corrupt_targets = _slice_examples(corrupt_targets, 0, required)
        is_categorical = bool(benchmark_case.is_categorical())
        answers = _prepare_prompt_targets(
            clean_targets,
            is_categorical=is_categorical,
            use_last_seq=use_last_seq,
        )
        wrong_answers = _prepare_prompt_targets(
            corrupt_targets,
            is_categorical=is_categorical,
            use_last_seq=use_last_seq,
        )

    offsets: dict[str, slice] = {}
    cursor = 0
    for name, size in (
        ("train_support", int(train_support_size)),
        ("train_query", int(train_query_size)),
        ("val_support", int(val_support_size)),
        ("val_query", int(val_query_size)),
    ):
        offsets[name] = slice(cursor, cursor + size)
        cursor += size

    return (
        benchmark_case,
        case_name,
        clean_inputs,
        corrupt_inputs,
        answers,
        wrong_answers,
        offsets,
    )


def build_interpbench_validation_artifacts(
    task: InterpBenchTask,
    *,
    batch_size: int,
    train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    seed: int = 42,
    device: str = "cpu",
    resolution_mode: str = "strict",
) -> InterpBenchValidationArtifacts:
    """Build only the held-out validation behavior pool for one benchmark case."""
    (
        benchmark_case,
        case_name,
        clean_inputs,
        corrupt_inputs,
        _answers,
        _wrong_answers,
        offsets,
    ) = _prepare_interpbench_fixed_pool_material(
        task,
        train_query_size=train_query_size,
        val_query_size=val_query_size,
        train_support_size=train_support_size,
        val_support_size=val_support_size,
        include_prompt_targets=False,
        seed=seed,
        device=device,
        resolution_mode=resolution_mode,
    )
    val_query = offsets["val_query"]
    val_behavior = _build_behavior_pool(
        task=task,
        clean_inputs=clean_inputs[val_query],
        corrupt_inputs=corrupt_inputs[val_query],
        batch_size=batch_size,
    )
    return InterpBenchValidationArtifacts(
        benchmark_case=benchmark_case,
        case_name=case_name,
        val_behavior=val_behavior,
    )


def build_interpbench_example_pools(
    task: InterpBenchTask,
    *,
    batch_size: int,
    train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    seed: int = 42,
    device: str = "cpu",
    resolution_mode: str = "strict",
) -> InterpBenchExamplePools:
    """Build fixed train/validation prompt pools from the benchmark case generator."""
    (
        benchmark_case,
        case_name,
        clean_inputs,
        corrupt_inputs,
        answers,
        wrong_answers,
        offsets,
    ) = _prepare_interpbench_fixed_pool_material(
        task,
        train_query_size=train_query_size,
        val_query_size=val_query_size,
        train_support_size=train_support_size,
        val_support_size=val_support_size,
        include_prompt_targets=True,
        seed=seed,
        device=device,
        resolution_mode=resolution_mode,
    )
    if answers is None or wrong_answers is None:
        raise ValueError("InterpBench prompt-pool construction requires prompt targets.")

    def _pool_from_slice(item_slice: slice) -> InterpBenchPromptPool:
        return _build_prompt_pool(
            clean_inputs=clean_inputs[item_slice],
            corrupt_inputs=corrupt_inputs[item_slice],
            answers=_slice_examples(answers, item_slice.start, item_slice.stop),
            wrong_answers=_slice_examples(wrong_answers, item_slice.start, item_slice.stop),
            batch_size=batch_size,
        )

    train_support = _pool_from_slice(offsets["train_support"])
    train_query = _pool_from_slice(offsets["train_query"])
    val_support = _pool_from_slice(offsets["val_support"])
    val_query = _pool_from_slice(offsets["val_query"])

    train_all = _build_prompt_pool(
        clean_inputs=torch.cat([train_support.clean_inputs, train_query.clean_inputs], dim=0),
        corrupt_inputs=torch.cat([train_support.corrupt_inputs, train_query.corrupt_inputs], dim=0),
        answers=_concat_examples(train_support.answers, train_query.answers),
        wrong_answers=_concat_examples(train_support.wrong_answers, train_query.wrong_answers),
        batch_size=batch_size,
    )

    train_behavior = _build_behavior_pool(
        task=task,
        clean_inputs=train_query.clean_inputs,
        corrupt_inputs=train_query.corrupt_inputs,
        batch_size=batch_size,
    )
    val_behavior = _build_behavior_pool(
        task=task,
        clean_inputs=val_query.clean_inputs,
        corrupt_inputs=val_query.corrupt_inputs,
        batch_size=batch_size,
    )

    return InterpBenchExamplePools(
        benchmark_case=benchmark_case,
        case_name=case_name,
        train_support=train_support,
        train_query=train_query,
        train_all=train_all,
        train_behavior=train_behavior,
        val_support=val_support,
        val_query=val_query,
        val_behavior=val_behavior,
    )


def build_interpbench_requested_pools(
    task: InterpBenchTask,
    *,
    pools: Iterable[FeatureBankPool],
    batch_size: int,
    train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    seed: int = 42,
    device: str = "cpu",
    resolution_mode: str = "strict",
) -> InterpBenchRequestedPools:
    """Build only the requested fixed InterpBench prompt or behavior pools."""
    requested_pool_set = set(FeatureBankPool(pool) for pool in pools)
    supported_pools = (
        FeatureBankPool.TRAIN_SUPPORT,
        FeatureBankPool.TRAIN_QUERY,
        FeatureBankPool.VAL_SUPPORT,
        FeatureBankPool.VAL_QUERY,
        FeatureBankPool.TRAIN_BEHAVIOR,
        FeatureBankPool.VAL_BEHAVIOR,
    )
    invalid_pools = sorted(
        pool.value for pool in requested_pool_set if pool not in supported_pools
    )
    if invalid_pools:
        raise ValueError(
            "Runtime InterpBench fixed pools support only train/validation prompt "
            f"and behavior pools; got {invalid_pools}."
        )
    (
        benchmark_case,
        case_name,
        clean_inputs,
        corrupt_inputs,
        answers,
        wrong_answers,
        offsets,
    ) = _prepare_interpbench_fixed_pool_material(
        task,
        train_query_size=train_query_size,
        val_query_size=val_query_size,
        train_support_size=train_support_size,
        val_support_size=val_support_size,
        include_prompt_targets=True,
        seed=seed,
        device=device,
        resolution_mode=resolution_mode,
    )
    if answers is None or wrong_answers is None:
        raise ValueError("InterpBench prompt-pool construction requires prompt targets.")

    def _pool_from_name(name: str) -> InterpBenchPromptPool:
        item_slice = offsets[name]
        return _build_prompt_pool(
            clean_inputs=clean_inputs[item_slice],
            corrupt_inputs=corrupt_inputs[item_slice],
            answers=_slice_examples(answers, item_slice.start, item_slice.stop),
            wrong_answers=_slice_examples(wrong_answers, item_slice.start, item_slice.stop),
            batch_size=batch_size,
        )

    built: dict[FeatureBankPool, InterpBenchPromptPool | InterpBenchBehaviorPool] = {}
    prompt_names = {
        FeatureBankPool.TRAIN_SUPPORT: "train_support",
        FeatureBankPool.TRAIN_QUERY: "train_query",
        FeatureBankPool.VAL_SUPPORT: "val_support",
        FeatureBankPool.VAL_QUERY: "val_query",
    }
    for pool, name in prompt_names.items():
        if pool in requested_pool_set:
            built[pool] = _pool_from_name(name)

    behavior_specs = (
        (
            FeatureBankPool.TRAIN_BEHAVIOR,
            FeatureBankPool.TRAIN_QUERY,
            "train_query",
        ),
        (
            FeatureBankPool.VAL_BEHAVIOR,
            FeatureBankPool.VAL_QUERY,
            "val_query",
        ),
    )
    for behavior_pool, query_pool, query_name in behavior_specs:
        if behavior_pool not in requested_pool_set:
            continue
        query_prompt = built.get(query_pool)
        if query_prompt is None:
            query_prompt = _pool_from_name(query_name)
        if not isinstance(query_prompt, InterpBenchPromptPool):
            raise RuntimeError(f"Expected prompt pool for {query_pool.value}.")
        built[behavior_pool] = _build_behavior_pool(
            task=task,
            clean_inputs=query_prompt.clean_inputs,
            corrupt_inputs=query_prompt.corrupt_inputs,
            batch_size=batch_size,
        )

    ordered = {
        pool: built[pool]
        for pool in supported_pools
        if pool in requested_pool_set
    }
    return InterpBenchRequestedPools(
        benchmark_case=benchmark_case,
        case_name=case_name,
        pools=ordered,
    )


@contextmanager
def _seeded_interpbench_eval_sampling(seed: int):
    import numpy as np

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None
    )
    try:
        torch.random.manual_seed(int(seed))
        np.random.seed(int(seed))
        random.seed(int(seed))
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def build_interpbench_eval_prompt_pool(
    task: InterpBenchTask,
    *,
    example_count: int,
    batch_size: int,
    clean_seed: int = INTERPBENCH_CLEAN_SAMPLE_SEED,
    corrupt_seed: int = INTERPBENCH_CORRUPT_SAMPLE_SEED,
    device: str = "cpu",
    resolution_mode: str = "strict",
) -> InterpBenchPromptPool:
    """Build a deterministic sampled eval support set for one InterpBench case.

    This follows the InterpBench algorithm runners' data path: pass
    ``max_samples=N`` to the benchmark case sampler and use the official clean
    and corrupt default seeds.
    Small finite Tracr cases may return fewer than ``N`` examples when the
    upstream case generator elects to enumerate the whole finite input set.
    """
    resolved_example_count = int(example_count)
    if resolved_example_count <= 0:
        raise ValueError(
            "InterpBench eval prompt-pool construction requires a positive "
            f"example_count, got {example_count!r}."
        )
    details = (
        f"case={task.case_id} examples={resolved_example_count} "
        f"batch_size={batch_size} device={device}"
    )
    with profiled_stage(f"interpbench sampled_eval load_case {details}"):
        benchmark_case = load_interpbench_benchmark_case(
            task.case_id,
            task=task,
            resolution_mode=resolution_mode,
        )
    case_name = benchmark_case.get_name()
    use_last_seq = interpbench_uses_last_seq_output(case_name)
    with profiled_stage(
        f"interpbench sampled_eval clean_dataset {details}",
        fields={"seed": int(clean_seed), "case_name": case_name},
    ):
        with _seeded_interpbench_eval_sampling(int(clean_seed)):
            clean_dataset = benchmark_case.get_clean_data(
                max_samples=resolved_example_count,
                seed=int(clean_seed),
            )
    with profiled_stage(
        f"interpbench sampled_eval corrupt_dataset {details}",
        fields={"seed": int(corrupt_seed), "case_name": case_name},
    ):
        with _seeded_interpbench_eval_sampling(int(corrupt_seed)):
            corrupt_dataset = benchmark_case.get_corrupted_data(
                max_samples=resolved_example_count,
                seed=int(corrupt_seed),
            )
    with profiled_stage(
        f"interpbench sampled_eval clean_tensors {details}",
        fields={"case_name": case_name},
    ):
        clean_inputs, clean_targets = _materialize_case_tensors(clean_dataset, device=device)
    with profiled_stage(
        f"interpbench sampled_eval corrupt_tensors {details}",
        fields={"case_name": case_name},
    ):
        corrupt_inputs, corrupt_targets = _materialize_case_tensors(corrupt_dataset, device=device)
    available = min(int(clean_inputs.shape[0]), int(corrupt_inputs.shape[0]))
    if available <= 0:
        raise ValueError(
            f"InterpBench case {task.case_id} produced no usable examples for sampled evaluation."
        )
    profile_mark(
        "interpbench sampled_eval tensorized",
        clean_inputs,
        corrupt_inputs,
        case_id=task.case_id,
        case_name=case_name,
        requested_examples=int(resolved_example_count),
        available_examples=int(available),
        clean_examples=int(clean_inputs.shape[0]),
        corrupt_examples=int(corrupt_inputs.shape[0]),
    )
    with profiled_stage(
        f"interpbench sampled_eval targets {details}",
        clean_inputs,
        corrupt_inputs,
        fields={
            "requested_examples": int(resolved_example_count),
            "available_examples": int(available),
            "case_name": case_name,
            "is_categorical": bool(benchmark_case.is_categorical()),
            "use_last_seq": bool(use_last_seq),
        },
    ):
        clean_inputs = clean_inputs[:available]
        corrupt_inputs = corrupt_inputs[:available]
        clean_targets = _slice_examples(clean_targets, 0, available)
        corrupt_targets = _slice_examples(corrupt_targets, 0, available)
        answers = _prepare_prompt_targets(
            clean_targets,
            is_categorical=bool(benchmark_case.is_categorical()),
            use_last_seq=use_last_seq,
        )
        wrong_answers = _prepare_prompt_targets(
            corrupt_targets,
            is_categorical=bool(benchmark_case.is_categorical()),
            use_last_seq=use_last_seq,
        )
    with profiled_stage(
        f"interpbench sampled_eval build_prompt_pool {details}",
        clean_inputs,
        corrupt_inputs,
        fields={
            "requested_examples": int(resolved_example_count),
            "available_examples": int(available),
            "case_name": case_name,
            "batch_size": int(batch_size),
        },
    ):
        prompt_pool = _build_prompt_pool(
            clean_inputs=clean_inputs,
            corrupt_inputs=corrupt_inputs,
            answers=answers,
            wrong_answers=wrong_answers,
            batch_size=batch_size,
            drop_last=False,
        )
    profile_mark(
        "interpbench sampled_eval prompt_pool ready",
        prompt_pool.clean_inputs,
        prompt_pool.corrupt_inputs,
        case_id=task.case_id,
        case_name=case_name,
        requested_examples=int(resolved_example_count),
        num_examples=int(prompt_pool.clean_inputs.shape[0]),
        num_batches=len(prompt_pool.prompt_dataloader),
    )
    return prompt_pool
