"""Load InterpBench cases with fixed validation and test splits for behavioral evaluation."""

from dataclasses import dataclass
from typing import Any

from mi.data.interpbench import load_interpbench_task
from mi.data.interpbench_case_adapter import build_interpbench_behavior_splits
from mi.evaluation.interpbench_mib_cmd_cpr import interpbench_mib_behavior_metric
from mi.evaluation.official_interpbench_evaluation import (
    build_official_interpbench_model_context,
)

SECONDARY_METRIC_CLEAN_SAMPLE_SEED = 52
SECONDARY_METRIC_CORRUPT_SAMPLE_SEED = 53
BEHAVIORAL_PROTOCOL = "MIB-style integration of InterpBench clean-model fidelity"


@dataclass(frozen=True)
class CaseRuntime:
    """One loaded InterpBench case and its evaluation data, shared by all seeds."""

    task: Any
    context: Any
    behavior_splits: Any
    metric: Any
    case_name: str
    categorical: bool
    settings: dict[str, Any]


def _require_exact_behavior_split(
    behavior_splits: Any,
    *,
    requested_examples_per_split: int,
) -> None:
    actual = int(behavior_splits.actual_examples_per_split)
    requested = int(requested_examples_per_split)
    if actual != requested:
        raise ValueError(
            "The behavioral evaluation needs exactly "
            f"{requested} validation and {requested} test examples, but the case "
            f"provided {actual} per split."
        )


def load_case_runtime(
    *,
    case_id: str,
    device: str,
    examples_per_split: int = 100,
    batch_size: int = 32,
) -> CaseRuntime:
    task = load_interpbench_task(str(case_id), device=device)
    behavior_splits = build_interpbench_behavior_splits(
        task,
        examples_per_split=int(examples_per_split),
        batch_size=int(batch_size),
        clean_seed=SECONDARY_METRIC_CLEAN_SAMPLE_SEED,
        corrupt_seed=SECONDARY_METRIC_CORRUPT_SAMPLE_SEED,
        sample_offset=0,
        unique_data=False,
        device=device,
    )
    _require_exact_behavior_split(
        behavior_splits,
        requested_examples_per_split=examples_per_split,
    )
    benchmark_case = behavior_splits.benchmark_case
    get_correspondence = getattr(benchmark_case, "get_correspondence", None)
    if not callable(get_correspondence):
        raise TypeError("The InterpBench case does not expose its correspondence.")
    context = build_official_interpbench_model_context(
        case=benchmark_case,
        ll_model=task.model,
        hl_ll_corr=get_correspondence(same_size=False),
        device=device,
    )
    for model in (context.ll_model, context.patch_model):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    case_name = str(behavior_splits.case_name)
    categorical = bool(benchmark_case.is_categorical())
    metric = interpbench_mib_behavior_metric(
        case_name=case_name,
        categorical=categorical,
    )
    return CaseRuntime(
        task=task,
        context=context,
        behavior_splits=behavior_splits,
        metric=metric,
        case_name=case_name,
        categorical=categorical,
        settings={
            "case_name": case_name,
            "metric": "negative_kl" if categorical else "negative_mse",
            "examples_per_split": examples_per_split,
            "batch_size": batch_size,
            "clean_seed": SECONDARY_METRIC_CLEAN_SAMPLE_SEED,
            "corrupt_seed": SECONDARY_METRIC_CORRUPT_SAMPLE_SEED,
            "sample_offset": 0,
            "unique_data": False,
        },
    )
