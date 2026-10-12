"""Sample clean and corrupted examples from InterpBench and AdditionalTracrBench cases."""

from __future__ import annotations

import random
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from auto_circuit.data import PromptDataset
from torch.utils.data import DataLoader, TensorDataset

# The compatibility patches must load before circuits_benchmark and iit.
import mi.compat  # noqa: F401
from mi.data.feature_bank import (
    INTERPBENCH_CLEAN_SAMPLE_SEED,
    INTERPBENCH_CORRUPT_SAMPLE_SEED,
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    FeatureBankPool,
)
from mi.data.indexed_prompt_data import IndexedPromptDataLoader
from mi.data.interpbench import (
    InterpBenchTask,
    load_interpbench_task,
    resolve_interpbench_case_source,
)

# InterpBench rejects samples containing fewer than two distinct output values.
INTERPBENCH_MIN_SAMPLE_REQUEST = 128
INTERPBENCH_SAMPLE_REQUEST_STEPS = (128, 1024, 8192)


def _sample_case_data(
    sampler: Any, *, requested: int, case_id: str = "", **kwargs: Any
) -> Any:
    """Retry ``sampler`` with larger ``max_samples`` while InterpBench rejects equal outputs."""
    sizes = [
        size for size in INTERPBENCH_SAMPLE_REQUEST_STEPS if size >= int(requested)
    ]
    if not sizes or sizes[0] != int(requested):
        sizes = [int(requested), *sizes]
    last_error: AssertionError | None = None
    for size in sizes:
        try:
            return sampler(max_samples=size, **kwargs)
        except AssertionError as exc:
            if "outputs are the same" not in str(exc):
                raise
            last_error = exc
    raise ValueError(
        f"InterpBench case {case_id or '?'} produced only one distinct output "
        f"for every sample size up to {sizes[-1]}. Override sample_data for the "
        "case to return varied outputs (see mi.data.additional_tracrbench_cases.base)."
    ) from last_error


@dataclass(frozen=True)
class InterpBenchPromptPool:
    """Fixed clean and corrupted examples with an auto-circuit dataloader over them."""

    clean_inputs: torch.Tensor
    corrupt_inputs: torch.Tensor
    answers: torch.Tensor | list[torch.Tensor]
    wrong_answers: torch.Tensor | list[torch.Tensor]
    prompt_dataloader: IndexedPromptDataLoader


@dataclass(frozen=True)
class InterpBenchBehaviorPool:
    """Clean and corrupted inputs with the model outputs on the clean inputs."""

    clean_inputs: torch.Tensor
    corrupt_inputs: torch.Tensor
    baseline_outputs: torch.Tensor
    dataloader: DataLoader


@dataclass(frozen=True)
class InterpBenchExamplePools:
    """Fixed training and validation pools for one case."""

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
    """Selected fixed pools for one case."""

    benchmark_case: Any
    case_name: str
    pools: dict[FeatureBankPool, InterpBenchPromptPool | InterpBenchBehaviorPool]


@dataclass(frozen=True)
class InterpBenchBehaviorSplits:
    """Disjoint validation and test examples for the behavioral evaluation of circuits."""

    benchmark_case: Any
    case_name: str
    validation: InterpBenchBehaviorPool
    test: InterpBenchBehaviorPool
    requested_examples_per_split: int
    actual_examples_per_split: int
    clean_seed: int
    corrupt_seed: int
    sample_offset: int
    unique_data: bool


def load_interpbench_benchmark_case(
    case_id: str,
    *,
    task: InterpBenchTask | None = None,
    bind_published_model: bool = True,
) -> Any:
    """Load an InterpBench or AdditionalTracrBench case."""
    resolved_case_id = str(case_id)
    source = resolve_interpbench_case_source(resolved_case_id)
    if source == "courtney":
        from mi.data.additional_tracrbench_cases import load_additional_tracrbench_case
        from mi.data.additional_tracrbench_cases.base import AdditionalTracrBenchCase

        benchmark_case = load_additional_tracrbench_case(resolved_case_id)
        if not isinstance(benchmark_case, AdditionalTracrBenchCase):
            raise TypeError(
                f"AdditionalTracrBench case {resolved_case_id!r} must be an instance "
                "of AdditionalTracrBenchCase."
            )
        if bind_published_model:
            published_task = (
                load_interpbench_task(resolved_case_id, device="cpu")
                if task is None
                else task
            )
            benchmark_case.bind_published_model_cfg(published_task.model.cfg)
        return benchmark_case

    from circuits_benchmark.utils.get_cases import get_cases

    cases = get_cases(indices=[resolved_case_id])
    if len(cases) != 1 or str(cases[0].get_name()) != resolved_case_id:
        raise ValueError(
            f"Expected one InterpBench case named {resolved_case_id!r}, "
            f"got {len(cases)}."
        )
    return cases[0]


def interpbench_uses_last_seq_output(case_name: str) -> bool:
    """Return whether the case uses only the output at the last position."""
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
    return [
        _slice_single_target(target, use_last_seq=use_last_seq) for target in targets
    ]


def _prepare_prompt_targets(
    targets: torch.Tensor | list[torch.Tensor],
    *,
    is_categorical: bool,
    use_last_seq: bool,
) -> torch.Tensor | list[torch.Tensor]:
    if torch.is_tensor(targets):
        if is_categorical and torch.is_floating_point(targets):
            prepared = targets.argmax(dim=-1, keepdim=True)
        elif is_categorical and targets.ndim >= 1 and targets.shape[-1:] != (1,):
            prepared = targets.unsqueeze(dim=-1)
        else:
            prepared = targets
        return _slice_targets(prepared, use_last_seq=use_last_seq)

    prepared_list = []
    for target in targets:
        if is_categorical and torch.is_floating_point(target):
            prepared = target.argmax(dim=-1, keepdim=True)
        elif is_categorical and target.ndim >= 1 and target.shape[-1:] != (1,):
            prepared = target.unsqueeze(dim=-1)
        else:
            prepared = target
        prepared_list.append(prepared)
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
        raise TypeError(
            "Cannot concatenate a tensor of answers with a list of answers."
        )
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
    """Return a prompt pool with the examples at ``example_indices``."""
    if not example_indices:
        raise ValueError("example_indices must not be empty.")
    indices = [int(index) for index in example_indices]
    max_index = int(prompt_pool.clean_inputs.shape[0]) - 1
    invalid = [index for index in indices if index < 0 or index > max_index]
    if invalid:
        raise ValueError(
            "Example indices are out of range: "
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
) -> tuple[
    Any,
    str,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | list[torch.Tensor] | None,
    torch.Tensor | list[torch.Tensor] | None,
    dict[str, slice],
]:
    """Sample the examples of the fixed support and query pools and return their slices."""
    benchmark_case = load_interpbench_benchmark_case(
        task.case_id,
        task=task,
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

    requested = max(required, INTERPBENCH_MIN_SAMPLE_REQUEST)

    def _load_case_data(
        unique_data: bool,
    ) -> tuple[torch.Tensor, Any, torch.Tensor, Any]:
        clean_dataset = _sample_case_data(
            benchmark_case.get_clean_data,
            requested=requested,
            case_id=str(task.case_id),
            seed=seed,
            unique_data=unique_data,
        )
        corrupt_dataset = _sample_case_data(
            benchmark_case.get_corrupted_data,
            requested=requested,
            case_id=str(task.case_id),
            seed=seed + 1,
            unique_data=unique_data,
        )
        clean_inputs, clean_targets = _materialize_case_tensors(
            clean_dataset, device=device
        )
        corrupt_inputs, corrupt_targets = _materialize_case_tensors(
            corrupt_dataset, device=device
        )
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
            f"InterpBench case {task.case_id} produced {available} examples, "
            f"expected at least {required} for the training and validation pools."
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
) -> InterpBenchExamplePools:
    """Build the fixed training and validation pools for one case."""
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
    )
    if answers is None or wrong_answers is None:
        raise ValueError("Prompt pools require answers and wrong answers.")

    def _pool_from_slice(item_slice: slice) -> InterpBenchPromptPool:
        return _build_prompt_pool(
            clean_inputs=clean_inputs[item_slice],
            corrupt_inputs=corrupt_inputs[item_slice],
            answers=_slice_examples(answers, item_slice.start, item_slice.stop),
            wrong_answers=_slice_examples(
                wrong_answers, item_slice.start, item_slice.stop
            ),
            batch_size=batch_size,
        )

    train_support = _pool_from_slice(offsets["train_support"])
    train_query = _pool_from_slice(offsets["train_query"])
    val_support = _pool_from_slice(offsets["val_support"])
    val_query = _pool_from_slice(offsets["val_query"])

    train_all = _build_prompt_pool(
        clean_inputs=torch.cat(
            [train_support.clean_inputs, train_query.clean_inputs], dim=0
        ),
        corrupt_inputs=torch.cat(
            [train_support.corrupt_inputs, train_query.corrupt_inputs], dim=0
        ),
        answers=_concat_examples(train_support.answers, train_query.answers),
        wrong_answers=_concat_examples(
            train_support.wrong_answers, train_query.wrong_answers
        ),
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
) -> InterpBenchRequestedPools:
    """Build only the requested fixed pools of one case."""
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
        raise ValueError(f"Expected training or validation pools, got {invalid_pools}.")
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
    )
    if answers is None or wrong_answers is None:
        raise ValueError("Prompt pools require answers and wrong answers.")

    def _pool_from_name(name: str) -> InterpBenchPromptPool:
        item_slice = offsets[name]
        return _build_prompt_pool(
            clean_inputs=clean_inputs[item_slice],
            corrupt_inputs=corrupt_inputs[item_slice],
            answers=_slice_examples(answers, item_slice.start, item_slice.stop),
            wrong_answers=_slice_examples(
                wrong_answers, item_slice.start, item_slice.stop
            ),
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
        pool: built[pool] for pool in supported_pools if pool in requested_pool_set
    }
    return InterpBenchRequestedPools(
        benchmark_case=benchmark_case,
        case_name=case_name,
        pools=ordered,
    )


@contextmanager
def _seeded_interpbench_eval_sampling(seed: int):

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
) -> InterpBenchPromptPool:
    """Sample a prompt pool for evaluation with fixed clean and corrupted seeds.

    A case with few distinct inputs can return fewer examples than requested.
    """
    resolved_example_count = int(example_count)
    if resolved_example_count <= 0:
        raise ValueError(f"Expected a positive example_count, got {example_count!r}.")
    benchmark_case = load_interpbench_benchmark_case(
        task.case_id,
        task=task,
    )
    case_name = benchmark_case.get_name()
    use_last_seq = interpbench_uses_last_seq_output(case_name)
    with _seeded_interpbench_eval_sampling(int(clean_seed)):
        clean_dataset = _sample_case_data(
            benchmark_case.get_clean_data,
            requested=max(resolved_example_count, INTERPBENCH_MIN_SAMPLE_REQUEST),
            case_id=str(task.case_id),
            seed=int(clean_seed),
        )
    with _seeded_interpbench_eval_sampling(int(corrupt_seed)):
        corrupt_dataset = _sample_case_data(
            benchmark_case.get_corrupted_data,
            requested=max(resolved_example_count, INTERPBENCH_MIN_SAMPLE_REQUEST),
            case_id=str(task.case_id),
            seed=int(corrupt_seed),
        )
    clean_inputs, clean_targets = _materialize_case_tensors(
        clean_dataset, device=device
    )
    corrupt_inputs, corrupt_targets = _materialize_case_tensors(
        corrupt_dataset, device=device
    )
    available = min(
        int(clean_inputs.shape[0]),
        int(corrupt_inputs.shape[0]),
        resolved_example_count,
    )
    if available <= 0:
        raise ValueError(
            f"InterpBench case {task.case_id} produced no evaluation examples."
        )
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
    prompt_pool = _build_prompt_pool(
        clean_inputs=clean_inputs,
        corrupt_inputs=corrupt_inputs,
        answers=answers,
        wrong_answers=wrong_answers,
        batch_size=batch_size,
        drop_last=False,
    )
    return prompt_pool


def build_interpbench_behavior_splits(
    task: InterpBenchTask,
    *,
    examples_per_split: int,
    batch_size: int,
    clean_seed: int = INTERPBENCH_CLEAN_SAMPLE_SEED,
    corrupt_seed: int = INTERPBENCH_CORRUPT_SAMPLE_SEED,
    sample_offset: int = 0,
    unique_data: bool = True,
    device: str = "cpu",
) -> InterpBenchBehaviorSplits:
    """Split sampled examples of one case into disjoint validation and test pools.

    The function skips the first ``sample_offset`` examples.
    If the case has too few examples, each pool gets half of the remaining examples.
    """
    requested_per_split = int(examples_per_split)
    if requested_per_split <= 0:
        raise ValueError(
            f"Expected a positive examples_per_split, got {examples_per_split!r}."
        )
    benchmark_case = load_interpbench_benchmark_case(task.case_id, task=task)
    case_name = benchmark_case.get_name()
    resolved_offset = int(sample_offset)
    if resolved_offset < 0:
        raise ValueError("Behavioral evaluation sample_offset cannot be negative.")
    total_requested = resolved_offset + 2 * requested_per_split
    with _seeded_interpbench_eval_sampling(int(clean_seed)):
        clean_dataset = _sample_case_data(
            benchmark_case.get_clean_data,
            requested=max(total_requested, INTERPBENCH_MIN_SAMPLE_REQUEST),
            case_id=str(task.case_id),
            seed=int(clean_seed),
            unique_data=bool(unique_data),
        )
    with _seeded_interpbench_eval_sampling(int(corrupt_seed)):
        corrupt_dataset = _sample_case_data(
            benchmark_case.get_corrupted_data,
            requested=max(total_requested, INTERPBENCH_MIN_SAMPLE_REQUEST),
            case_id=str(task.case_id),
            seed=int(corrupt_seed),
            unique_data=bool(unique_data),
        )
    clean_inputs, _clean_targets = _materialize_case_tensors(
        clean_dataset,
        device=device,
    )
    corrupt_inputs, _corrupt_targets = _materialize_case_tensors(
        corrupt_dataset,
        device=device,
    )
    total_available = min(int(clean_inputs.shape[0]), int(corrupt_inputs.shape[0]))
    available = max(total_available - resolved_offset, 0)
    actual_per_split = min(requested_per_split, available // 2)
    if actual_per_split <= 0:
        raise ValueError(
            f"InterpBench case {task.case_id} has fewer than two examples after "
            f"sample offset {resolved_offset}."
        )
    start = resolved_offset
    stop = start + 2 * actual_per_split
    clean_inputs = clean_inputs[start:stop]
    corrupt_inputs = corrupt_inputs[start:stop]
    validation = _build_behavior_pool(
        task=task,
        clean_inputs=clean_inputs[:actual_per_split],
        corrupt_inputs=corrupt_inputs[:actual_per_split],
        batch_size=min(int(batch_size), actual_per_split),
    )
    test = _build_behavior_pool(
        task=task,
        clean_inputs=clean_inputs[actual_per_split:],
        corrupt_inputs=corrupt_inputs[actual_per_split:],
        batch_size=min(int(batch_size), actual_per_split),
    )
    return InterpBenchBehaviorSplits(
        benchmark_case=benchmark_case,
        case_name=case_name,
        validation=validation,
        test=test,
        requested_examples_per_split=requested_per_split,
        actual_examples_per_split=actual_per_split,
        clean_seed=int(clean_seed),
        corrupt_seed=int(corrupt_seed),
        sample_offset=resolved_offset,
        unique_data=bool(unique_data),
    )
