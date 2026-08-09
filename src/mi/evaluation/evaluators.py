"""One interface over the benchmarks' differing scoring schemes.

A discovery method produces edge scores in one of several shapes, and each
benchmark scores them differently: behaviorally where no ground-truth circuit
exists, structurally where one does.
An evaluator absorbs both differences, so a caller ranks methods without
knowing which benchmark it is on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from torch import Tensor

if TYPE_CHECKING:
    from eap.graph import Graph as EAPGraph
    from torch.utils.data import DataLoader
    from transformer_lens import HookedTransformer


def _area_under_curve(X: list, Y: list) -> float:
    """Return the area under the curve by the trapezoidal rule, as MIB computes it."""
    area_under = 0.0
    for idx in range(len(X) - 1):
        x_1, x_2 = X[idx] / X[-1], X[idx + 1] / X[-1]
        trapezoidal = (x_2 - x_1) * ((Y[idx + 1] + Y[idx]) / 2)
        area_under += trapezoidal
    return area_under


@dataclass
class EvaluationResult:
    """Metrics from one evaluation, and which of them ranks methods.

    ``primary_metric_name`` is ``None`` when the evaluation reports several
    endpoints that no single number summarizes, as MIB's CPR and CMD do.
    Reading :attr:`primary_metric` then raises rather than silently ranking by
    one endpoint.
    """

    metrics: Dict[str, float]
    primary_metric_name: str | None

    @property
    def primary_metric(self) -> float:
        if self.primary_metric_name is None:
            raise ValueError(
                "This evaluation reports multiple primary endpoints and has no "
                "singular ranking metric."
            )
        return self.metrics[self.primary_metric_name]

    def __getitem__(self, key: str) -> float:
        return self.metrics[key]

    def to_dict(self) -> Dict[str, float]:
        """Return a copy of the metrics, safe to serialize or mutate."""
        return self.metrics.copy()


class CircuitEvaluator(ABC):
    """Scores edge importances however the benchmark behind it requires.

    Subclasses accept the score shapes a discovery method can produce and
    return them as comparable metrics.
    """

    @property
    @abstractmethod
    def primary_metric_name(self) -> str | None:
        """Name of the scalar ranking metric, or ``None`` for multiple endpoints."""
        pass

    @property
    @abstractmethod
    def higher_is_better(self) -> bool | None:
        """Scalar ranking direction, or ``None`` for multiple endpoints."""
        pass

    @abstractmethod
    def evaluate_eap_scores(
        self,
        eap_scores: Tensor,
        graph_data: Any,
        eap_graph: "EAPGraph",
        **kwargs,
    ) -> EvaluationResult:
        """Score a node-to-node attribution matrix."""
        pass

    @abstractmethod
    def evaluate_log_alpha(
        self,
        log_alpha: Tensor,
        graph_data: Any,
        **kwargs,
    ) -> EvaluationResult:
        """Score learned ``[n_edges]`` mask parameters."""
        pass

    @abstractmethod
    def evaluate_edge_scores(
        self,
        edge_scores: Tensor,
        graph_data: Any,
        **kwargs,
    ) -> EvaluationResult:
        """Score a flat ``[n_edges]`` importance tensor."""
        pass


class CMDCPREvaluator(CircuitEvaluator):
    """Scores MIB targets by how far the circuit preserves model behavior.

    Most MIB targets have no ground-truth circuit, so there is nothing to
    measure a prediction against structurally.
    CPR and CMD are reported as separate endpoints, higher and lower being
    better respectively, alongside their difference as a diagnostic.
    """

    def __init__(
        self,
        model: "HookedTransformer",
        dataloader: "DataLoader",
        task: str,
        eap_graph: "EAPGraph",
        metric_fn: Optional[Any] = None,
    ):
        """Bind one model, evaluation split, and template graph.

        Without ``metric_fn`` the task's registered MIB metric is used, which
        is what makes results comparable to the benchmark's own.
        """
        self.model = model
        self.dataloader = dataloader
        self.task = task
        self.eap_graph = eap_graph
        self.metric_fn = metric_fn

    @property
    def primary_metric_name(self) -> None:
        return None

    @property
    def higher_is_better(self) -> None:
        return None

    def with_dataloader(self, dataloader: "DataLoader") -> "CMDCPREvaluator":
        """Return an evaluator over a different split, sharing nothing mutable.

        Scoring writes into the EAP graph, so the copy keeps the two
        evaluators from overwriting each other's scores.
        """
        from mi.evaluation.mib_methods import copy_eap_graph

        return CMDCPREvaluator(
            model=self.model,
            dataloader=dataloader,
            task=self.task,
            eap_graph=copy_eap_graph(self.eap_graph),
            metric_fn=self.metric_fn,
        )

    def evaluate_eap_scores(
        self,
        eap_scores: Tensor,
        graph_data: Any,
        eap_graph: Optional["EAPGraph"] = None,
        **kwargs,
    ) -> EvaluationResult:
        from mi.evaluation.cmd_cpr import compute_cmd_cpr_from_eap

        graph = eap_graph if eap_graph is not None else self.eap_graph

        result = compute_cmd_cpr_from_eap(
            model=self.model,
            eap_scores=eap_scores,
            graph_data=graph_data,
            dataloader=self.dataloader,
            task=self.task,
            eap_graph=graph,
            metric_fn=self.metric_fn,
        )

        metrics = {
            "cmd": result.cmd,
            "cpr": result.cpr,
            "cmd_minus_cpr": result.cmd_minus_cpr,
        }
        return EvaluationResult(metrics=metrics, primary_metric_name=self.primary_metric_name)

    def evaluate_log_alpha(
        self,
        log_alpha: Tensor,
        graph_data: Any,
        **kwargs,
    ) -> EvaluationResult:
        from mi.evaluation.cmd_cpr import compute_cmd_cpr_from_log_alpha

        result = compute_cmd_cpr_from_log_alpha(
            model=self.model,
            log_alpha=log_alpha,
            graph_data=graph_data,
            dataloader=self.dataloader,
            task=self.task,
            eap_graph=self.eap_graph,
            metric_fn=self.metric_fn,
        )

        metrics = {
            "cmd": result.cmd,
            "cpr": result.cpr,
            "cmd_minus_cpr": result.cmd_minus_cpr,
        }
        return EvaluationResult(metrics=metrics, primary_metric_name=self.primary_metric_name)

    def evaluate_edge_scores(
        self,
        edge_scores: Tensor,
        graph_data: Any,
        **kwargs,
    ) -> EvaluationResult:
        from mi.evaluation.cmd_cpr import compute_cmd_cpr_from_edge_scores

        result = compute_cmd_cpr_from_edge_scores(
            model=self.model,
            edge_scores=edge_scores,
            graph_data=graph_data,
            dataloader=self.dataloader,
            task=self.task,
            eap_graph=self.eap_graph,
            metric_fn=self.metric_fn,
        )

        metrics = {
            "cmd": result.cmd,
            "cpr": result.cpr,
            "cmd_minus_cpr": result.cmd_minus_cpr,
        }
        return EvaluationResult(metrics=metrics, primary_metric_name=self.primary_metric_name)


class OfficialMIBBehaviorEvaluator(CircuitEvaluator):
    """Run official CPR and CMD only from an authenticated score artifact."""

    def __init__(
        self,
        model: "HookedTransformer",
        dataloader_factory: Callable[[], "DataLoader"],
        task: str,
        metric_fn: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.dataloader_factory = dataloader_factory
        self.task = task
        self.metric_fn = metric_fn

    @property
    def primary_metric_name(self) -> None:
        return None

    @property
    def higher_is_better(self) -> None:
        return None

    def evaluate_importances_json(self, path: str) -> EvaluationResult:
        """Invoke the pinned official evaluator on a frozen graph file."""
        from mi.evaluation.cmd_cpr import evaluate_official_mib_cmd_cpr

        dataloader = self.dataloader_factory()
        result = evaluate_official_mib_cmd_cpr(
            model=self.model,
            importances_path=path,
            dataloader=dataloader,
            task=self.task,
            metric_fn=self.metric_fn,
        )
        return EvaluationResult(
            metrics={"cpr": result.cpr, "cmd": result.cmd},
            primary_metric_name=None,
        )

    @staticmethod
    def _require_artifact() -> EvaluationResult:
        raise RuntimeError(
            "Canonical MIB behavior evaluation requires a frozen importances.json."
        )

    def evaluate_eap_scores(
        self,
        eap_scores: Tensor,
        graph_data: Any,
        eap_graph: "EAPGraph",
        **kwargs,
    ) -> EvaluationResult:
        del eap_scores, graph_data, eap_graph, kwargs
        return self._require_artifact()

    def evaluate_log_alpha(
        self,
        log_alpha: Tensor,
        graph_data: Any,
        **kwargs,
    ) -> EvaluationResult:
        del log_alpha, graph_data, kwargs
        return self._require_artifact()

    def evaluate_edge_scores(
        self,
        edge_scores: Tensor,
        graph_data: Any,
        **kwargs,
    ) -> EvaluationResult:
        del edge_scores, graph_data, kwargs
        return self._require_artifact()


class MIBAUROCEvaluator(CircuitEvaluator):
    """Run official InterpBench AUROC only from an authenticated score artifact."""

    def __init__(self, gt_graph: "EAPGraph"):
        """Initialize with the official InterpBench ground-truth graph."""
        self.gt_graph = gt_graph

    @property
    def primary_metric_name(self) -> str:
        return "auroc"

    @property
    def higher_is_better(self) -> bool:
        return True

    def _compute_auroc(self, hypothesis_graph: "EAPGraph") -> Dict[str, float]:
        """Score a predicted graph against the ground truth, through MIB's own AUROC."""
        from mi.evaluation.official_mib_api import load_official_mib_api

        result = load_official_mib_api().evaluate_area_under_roc(
            self.gt_graph,
            hypothesis_graph,
        )
        auroc = _area_under_curve(result["FPR"], result["TPR"])
        return {"auroc": auroc}

    def evaluate_importances_json(self, path: str) -> EvaluationResult:
        """Evaluate the frozen hypothesis graph without target-model execution."""
        from mi.evaluation.official_mib_api import load_official_mib_api

        official = load_official_mib_api()
        hypothesis_graph = official.load_graph_from_json(path)
        return EvaluationResult(
            metrics=self._compute_auroc(hypothesis_graph),
            primary_metric_name=self.primary_metric_name,
        )

    def evaluate_eap_scores(
        self,
        eap_scores: Tensor,
        graph_data: Any,
        eap_graph: Optional["EAPGraph"] = None,
        **kwargs,
    ) -> EvaluationResult:
        del eap_scores, graph_data, eap_graph, kwargs
        return self._require_artifact()

    def evaluate_log_alpha(
        self,
        log_alpha: Tensor,
        graph_data: Any,
        **kwargs,
    ) -> EvaluationResult:
        del log_alpha, graph_data, kwargs
        return self._require_artifact()

    def evaluate_edge_scores(
        self,
        edge_scores: Tensor,
        graph_data: Any,
        **kwargs,
    ) -> EvaluationResult:
        del edge_scores, graph_data, kwargs
        return self._require_artifact()

    @staticmethod
    def _require_artifact() -> EvaluationResult:
        raise RuntimeError(
            "Canonical MIB InterpBench evaluation requires a frozen "
            "importances.json."
        )
