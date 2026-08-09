"""auto-circuit's own EAP, EAP-IG, and Subnetwork Probing.

These are convenience wrappers for inspecting a case quickly: they take a
loaded model and dataloader and return edge scores, without the pinned model
loading, the fixed sampling, or the thresholding that a measured result needs.

They are not the implementations the reported baselines run through, which are
in ``mi.evaluation.official_interpbench_baselines``.
Because the two differ in data handling and stopping criteria, scores from
here are not comparable to reported ones and must not reach a result artifact.
"""

from __future__ import annotations

import sys
from typing import Dict, Optional

import torch
from dataclasses import dataclass

from mi.utils.paths import get_repo_root

AUTO_CIRCUIT_PATH = get_repo_root() / "submodules" / "auto-circuit"
if str(AUTO_CIRCUIT_PATH) not in sys.path:
    sys.path.insert(0, str(AUTO_CIRCUIT_PATH))

from auto_circuit.data import PromptDataLoader
from auto_circuit.prune_algos.mask_gradient import mask_gradient_prune_scores
from auto_circuit.prune_algos.subnetwork_probing import subnetwork_probing_prune_scores
from auto_circuit.types import PruneScores
from auto_circuit.utils.patchable_model import PatchableModel

from mi.data.interpbench import InterpBenchTask
from mi.evaluation.runtime_timing import (
    METRICS_STAGE,
    PREDICTION_STAGE,
    PREPROCESS_STAGE,
    RuntimeTimingRecorder,
    runtime_timing_total,
)


@dataclass
class GradientBaselineResult:
    """One method's scores, both as auto-circuit returns them and flattened.

    ``edge_scores`` follows the model's edge iteration order.
    """
    method: str
    prune_scores: PruneScores
    edge_scores: torch.Tensor
    timing_seconds: float = 0.0
    runtime_timing: Optional[Dict[str, object]] = None


def compute_eap_scores(
    model: PatchableModel,
    dataloader: PromptDataLoader,
    integrated_grad_samples: Optional[int] = None,
    grad_function: str = "logit",
    answer_function: str = "avg_diff",
) -> PruneScores:
    """Attribute edges by gradient, integrating over the path when asked.

    Supplying ``integrated_grad_samples`` selects EAP-IG with that many
    interpolation steps; omitting it takes the single-point gradient of plain
    EAP.
    ``grad_function`` is one of ``"logit"``, ``"prob"``, or ``"logprob"``, and
    ``answer_function`` one of ``"avg_diff"``, ``"avg_val"``, or ``"mse"``.
    """
    if integrated_grad_samples is not None:
        scores = mask_gradient_prune_scores(
            model=model,
            dataloader=dataloader,
            official_edges=None,
            grad_function=grad_function,
            answer_function=answer_function,
            integrated_grad_samples=integrated_grad_samples,
        )
    else:
        scores = mask_gradient_prune_scores(
            model=model,
            dataloader=dataloader,
            official_edges=None,
            grad_function=grad_function,
            answer_function=answer_function,
            mask_val=0.0,
        )

    return scores


def prune_scores_to_edge_tensor(
    prune_scores: PruneScores,
    model: PatchableModel,
) -> torch.Tensor:
    """Flatten per-module score tensors into one ``[n_edges]`` vector.

    The order is the model's own edge iteration order, which is what every
    other flat score vector here assumes.
    """
    edges = list(model.edges)
    n_edges = len(edges)

    edge_scores = torch.zeros(n_edges)

    for i, edge in enumerate(edges):
        score = edge.prune_score(prune_scores)
        edge_scores[i] = score.item() if score.numel() == 1 else score.mean().item()

    return edge_scores


def evaluate_eap_from_dataloader(
    *,
    task: InterpBenchTask,
    model: PatchableModel,
    dataloader: PromptDataLoader,
    method: str = "eap",
    integrated_grad_samples: Optional[int] = None,
    timing: RuntimeTimingRecorder | None = None,
) -> GradientBaselineResult:
    """Score one case's edges, timing each stage separately.

    Not a reported result; see the module docstring.
    """
    timing = timing or RuntimeTimingRecorder(
        metadata={"method": method, "benchmark": "interpbench"}
    )

    with timing.stage(PREPROCESS_STAGE):
        answer_function = _answer_function_for_task(task)

    with timing.stage(PREDICTION_STAGE):
        prune_scores = compute_eap_scores(
            model=model,
            dataloader=dataloader,
            integrated_grad_samples=integrated_grad_samples,
            answer_function=answer_function,
        )
    with timing.stage(METRICS_STAGE):
        edge_scores = prune_scores_to_edge_tensor(prune_scores, model)
    timing_payload = timing.to_dict()
    return GradientBaselineResult(
        method=method,
        prune_scores=prune_scores,
        edge_scores=edge_scores,
        timing_seconds=runtime_timing_total(timing_payload),
        runtime_timing=timing_payload,
    )


def compute_subnetwork_probing_scores(
    model: PatchableModel,
    dataloader: PromptDataLoader,
    epochs: int = 100,
    learning_rate: float = 0.1,
    regularize_lambda: float = 1.0,
    faithfulness_target: str = "kl_div",
) -> PruneScores:
    """Optimize a continuous edge mask, trading faithfulness against sparsity.

    ``regularize_lambda`` weights the expected edge count against divergence
    from the unmasked model, so it sets where on that trade-off the fit lands
    rather than tuning convergence.
    ``faithfulness_target`` is one of ``"kl_div"``, ``"mse"``, or ``"answer"``.
    """
    _require_uniform_prompt_batches(
        dataloader,
        method_name="Subnetwork Probing",
    )
    scores = subnetwork_probing_prune_scores(
        model=model,
        dataloader=dataloader,
        official_edges=None,
        learning_rate=learning_rate,
        epochs=epochs,
        regularize_lambda=regularize_lambda,
        mask_fn="hard_concrete",
        faithfulness_target=faithfulness_target,
        show_train_graph=False,
    )

    return scores


def _require_uniform_prompt_batches(
    dataloader: PromptDataLoader,
    *,
    method_name: str,
) -> None:
    """Raise unless every batch has the same shape, which auto-circuit assumes."""
    batch_size = getattr(dataloader, "batch_size", None)
    dataset = getattr(dataloader, "dataset", None)
    if batch_size is None or dataset is None:
        return
    try:
        dataset_size = len(dataset)
    except TypeError:
        return
    if int(batch_size) <= 0:
        raise ValueError(f"{method_name} requires a positive prompt batch size.")
    if bool(getattr(dataloader, "drop_last", False)):
        return
    remainder = int(dataset_size) % int(batch_size)
    if remainder != 0:
        raise ValueError(
            f"{method_name} requires uniform prompt batches, but dataset size "
            f"{int(dataset_size)} is not divisible by batch size {int(batch_size)}. "
            "Rewrap the exact sampled prompt pool with a batch size that divides "
            "the available example count, or use a dataloader that deliberately "
            "drops the final partial batch."
        )


def evaluate_subnetwork_probing_from_dataloader(
    *,
    task: InterpBenchTask | None = None,
    model: PatchableModel,
    dataloader: PromptDataLoader,
    method: str = "subnetwork_probing",
    epochs: int = 100,
    learning_rate: float = 0.1,
    regularize_lambda: float = 1.0,
    timing: RuntimeTimingRecorder | None = None,
) -> GradientBaselineResult:
    """Fit a mask over one case's edges, timing each stage separately.

    Not a reported result; see the module docstring.
    """
    timing = timing or RuntimeTimingRecorder(
        metadata={"method": method, "benchmark": "interpbench"}
    )

    with timing.stage(PREDICTION_STAGE):
        faithfulness_target = "kl_div"
        if task is not None and _answer_function_for_task(task) == "mse":
            faithfulness_target = "mse"
        prune_scores = compute_subnetwork_probing_scores(
            model=model,
            dataloader=dataloader,
            epochs=epochs,
            learning_rate=learning_rate,
            regularize_lambda=regularize_lambda,
            faithfulness_target=faithfulness_target,
        )
    with timing.stage(METRICS_STAGE):
        edge_scores = prune_scores_to_edge_tensor(prune_scores, model)
    timing_payload = timing.to_dict()
    return GradientBaselineResult(
        method=method,
        prune_scores=prune_scores,
        edge_scores=edge_scores,
        timing_seconds=runtime_timing_total(timing_payload),
        runtime_timing=timing_payload,
    )


def _answer_function_for_task(task: InterpBenchTask) -> str:
    d_vocab_out = task.config.get("d_vocab_out", task.config.get("d_vocab", 10))
    return "mse" if int(d_vocab_out) == 1 else "avg_diff"
