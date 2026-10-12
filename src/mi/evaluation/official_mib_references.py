"""Compute MIB's metric values for the full model and the empty circuit."""

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from mi.evaluation.mib_methods import patched_eap_runtime
from mi.evaluation.official_mib_api import load_official_mib_api


@torch.inference_mode()
def official_mib_references(
    model: Any,
    dataloader: Any,
    metric: Callable[..., Tensor],
    *,
    quiet: bool = True,
) -> tuple[Tensor, Tensor]:
    """Return the metric value of each example for the full model and for the empty circuit."""
    namespace = load_official_mib_api().evaluate_area_under_curve.__globals__
    evaluate_baseline = namespace["evaluate_baseline"]
    evaluate_graph = namespace["evaluate_graph"]
    graph = namespace["Graph"].from_model(model)
    with patched_eap_runtime(model):
        full = evaluate_baseline(model, dataloader, metric, quiet=quiet)
        graph.apply_topn(0, True)
        empty = evaluate_graph(
            model,
            graph,
            dataloader,
            metric,
            quiet=quiet,
            intervention="patching",
            intervention_dataloader=None,
            optimal_ablation_path=None,
        )
    return full, empty
