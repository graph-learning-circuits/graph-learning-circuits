"""Evaluation contexts for scoring a learner mid-training, per case.

A context binds one case's evaluator to the edge ordering its cached graph
already fixed, so validation does not rebuild a patchable model per epoch.
"""

from __future__ import annotations

import os
from contextlib import redirect_stdout
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

import torch
from torch_geometric.data import Data

from auto_circuit.types import DestNode, Edge, SrcNode
from eap.graph import Graph as EAPGraph
from auto_circuit.utils.graph_utils import patchable_model

from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.data.mib_localization_identity import (
    MIBLocalizationIdentity,
    validate_mib_runtime_localization_identity,
)
from mi.data.mib_protocol import validate_supervised_mib_evaluation_splits
from mi.evaluation.evaluators import (
    MIBAUROCEvaluator,
    OfficialMIBBehaviorEvaluator,
)
from mi.graphs.from_auto_circuit import CircuitGraphBuilder, CircuitGraphData
from mi.graphs.raw_graph_artifact import RawGraphArtifact
from mi.utils.memory_profile import (
    log_cuda_devices,
    log_model_device_bytes,
    log_model_devices,
    profiled_stage,
    reset_cuda_peak_memory_stats,
)
from mi.utils.progress import progress_log, progress_stage


@dataclass(frozen=True)
class AutocircuitLineGraphValidationContext:
    """One evaluator plus graph mapping for line-graph edge scores."""

    case_id: str
    graph_data: Any
    evaluator: Any
    eap_graph: Any | None = None

    def evaluate_edge_scores(self, edge_scores: torch.Tensor) -> dict[str, float]:
        """Evaluate one flat edge score tensor on this case."""
        result = self.evaluator.evaluate_edge_scores(edge_scores, self.graph_data)
        return result.to_dict()

    def evaluate_importances_json(self, path: Any) -> dict[str, float]:
        """Evaluate one frozen MIB score artifact with the official evaluator."""
        result = self.evaluator.evaluate_importances_json(path)
        return result.to_dict()


def load_mib_task(*args: Any, **kwargs: Any) -> Any:
    """Lazily load a MIB task while keeping the dependency injectable."""
    from mi.data.mib import load_mib_task as _load_mib_task

    return _load_mib_task(*args, **kwargs)


def build_mib_official_evaluation_population(*args: Any, **kwargs: Any) -> Any:
    """Lazily build the official population while keeping the adapter injectable."""
    from mi.data.mib_case_adapter import (
        build_mib_official_evaluation_population as _build_population,
    )

    return _build_population(*args, **kwargs)


def _layer_from_module_name(module_name: str) -> int:
    parts = module_name.split(".")
    for part in parts:
        if part.isdigit():
            return int(part)
    return 0


def build_cached_circuit_graph_data(raw_graph: RawGraphArtifact) -> CircuitGraphData:
    """Rebuild only the edge names and ordering an evaluator needs.

    The feature bank already fixed the topology, so constructing a full
    patchable auto-circuit graph would reload the benchmark model to recover
    something the cache holds.
    """
    src_nodes: list[SrcNode] = []
    dest_nodes: list[DestNode] = []
    nodes: list[SrcNode | DestNode] = []
    node_to_idx: dict[tuple[str, int | None], int] = {}
    src_cache: dict[tuple[str, str, int | None, int], SrcNode] = {}
    min_src_idx_by_dest: dict[tuple[str, str, int | None], int] = {}
    for record in raw_graph.edge_records:
        dest_key = (record.dst_name, record.dst_module_name, record.dst_head_idx)
        min_src_idx_by_dest[dest_key] = min(
            min_src_idx_by_dest.get(dest_key, record.src_idx),
            int(record.src_idx),
        )

    dest_cache: dict[tuple[str, str, int | None], DestNode] = {}
    edge_to_idx: dict[Edge, int] = {}
    idx_to_edge: dict[int, Edge] = {}

    for record in raw_graph.edge_records:
        src_key = (record.src_name, record.src_module_name, record.src_head_idx, record.src_idx)
        if src_key not in src_cache:
            src_node = SrcNode(
                name=record.src_name,
                module_name=record.src_module_name,
                layer=_layer_from_module_name(record.src_module_name),
                head_idx=record.src_head_idx,
                src_idx=int(record.src_idx),
            )
            src_cache[src_key] = src_node
            src_nodes.append(src_node)
            if (record.src_module_name, record.src_head_idx) not in node_to_idx:
                node_to_idx[(record.src_module_name, record.src_head_idx)] = len(nodes)
                nodes.append(src_node)
        src_node = src_cache[src_key]

        dest_key = (record.dst_name, record.dst_module_name, record.dst_head_idx)
        if dest_key not in dest_cache:
            dest_node = DestNode(
                name=record.dst_name,
                module_name=record.dst_module_name,
                layer=_layer_from_module_name(record.dst_module_name),
                head_idx=record.dst_head_idx,
                min_src_idx=int(min_src_idx_by_dest[dest_key]),
            )
            dest_cache[dest_key] = dest_node
            dest_nodes.append(dest_node)
            if (record.dst_module_name, record.dst_head_idx) not in node_to_idx:
                node_to_idx[(record.dst_module_name, record.dst_head_idx)] = len(nodes)
                nodes.append(dest_node)
        dest_node = dest_cache[dest_key]

        edge = Edge(
            src=src_node,
            dest=dest_node,
            seq_idx=getattr(record, "seq_idx", None),
        )
        edge_to_idx[edge] = int(record.edge_idx)
        idx_to_edge[int(record.edge_idx)] = edge

    data = Data(
        x=torch.zeros(raw_graph.num_nodes, 0),
        edge_index=raw_graph.edge_index,
        y=raw_graph.ground_truth_mask,
        num_nodes=raw_graph.num_nodes,
    )
    return CircuitGraphData(
        data=data,
        node_to_idx=node_to_idx,
        edge_to_idx=edge_to_idx,
        idx_to_edge=idx_to_edge,
        src_nodes=src_nodes,
        dest_nodes=dest_nodes,
        nodes=nodes,
    )


def load_interpbench_validation_context(
    case_id: str,
    *,
    raw_graph: RawGraphArtifact | None = None,
    graph_data: CircuitGraphData | None = None,
    device: str = "cpu",
) -> AutocircuitLineGraphValidationContext:
    """Always raises.

    InterpBench predictions are evaluated through the official evaluator in
    ``mi.evaluation.official_interpbench_evaluation``, which is the only path
    whose numbers are comparable to published ones.
    """
    del case_id, raw_graph, graph_data, device
    raise RuntimeError(
        "Local InterpBench validation is retired. The held composition slice must "
        "pass its complete score vector to evaluate_official_interpbench_scores()."
    )


def load_mib_validation_context(
    task_id: str,
    *,
    expected_identity: MIBLocalizationIdentity,
    split: LineGraphSplit = LineGraphSplit.TEST,
    batch_size: int,
    device: str = "cpu",
    n_devices: int = 1,
    graph_data: Any | None = None,
) -> AutocircuitLineGraphValidationContext:
    """Load one MIB evaluation context with the shared split semantics."""
    return load_mib_validation_contexts(
        task_id,
        expected_identity=expected_identity,
        splits=[split],
        batch_size=batch_size,
        device=device,
        n_devices=n_devices,
        graph_data=graph_data,
    )[split]


def load_mib_validation_contexts(
    task_id: str,
    *,
    expected_identity: MIBLocalizationIdentity,
    splits: Sequence[LineGraphSplit],
    batch_size: int,
    device: str = "cpu",
    n_devices: int = 1,
    graph_data: Any | None = None,
) -> dict[LineGraphSplit, AutocircuitLineGraphValidationContext]:
    """Load one or more MIB evaluation contexts while reusing the held-out model."""
    requested_splits = tuple(LineGraphSplit(split) for split in splits)
    if not requested_splits:
        raise ValueError("Expected at least one MIB validation split.")
    validate_supervised_mib_evaluation_splits(requested_splits)

    split_names = ",".join(split.value for split in requested_splits)
    details = f"task={task_id} splits={split_names} device={device} n_devices={n_devices}"
    progress_log(f"Load MIB validation context start: {details}")
    with progress_stage("MIB validation load_task", details=details):
        with profiled_stage(f"mib validation load_task {details}", device):
            with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
                task = load_mib_task(task_id, device=device, n_devices=n_devices)

    model = task.model
    if model is None:
        raise ValueError(f"MIB task {task_id!r} did not load a model.")
    validate_mib_runtime_localization_identity(task, expected_identity)
    log_model_devices("mib validation loaded model", task_model=model)
    log_model_device_bytes("mib validation loaded model", task_model=model)
    reset_cuda_peak_memory_stats(model)
    if graph_data is None:
        with progress_stage("MIB validation patchable graph", details=details):
            with profiled_stage(f"mib validation patchable graph {details}", model):
                patch_model = patchable_model(
                    model,
                    factorized=True,
                    separate_qkv=True,
                    device=torch.device(device),
                )
                builder = CircuitGraphBuilder()
                graph_data = builder.build(patch_model)
        reset_cuda_peak_memory_stats(model)
    else:
        progress_log(f"MIB validation graph reused from cache: {details}")
    with progress_stage("MIB validation eap_graph", details=details):
        with profiled_stage(f"mib validation eap_graph {details}", model):
            eval_graph = EAPGraph.from_model(model, node_scores=True)
    contexts: dict[LineGraphSplit, AutocircuitLineGraphValidationContext] = {}
    for requested_split in requested_splits:
        split_details = f"{details} split={requested_split.value}"
        if task.has_ground_truth:
            with progress_stage("MIB validation evaluator", details=split_details):
                with profiled_stage(f"mib validation evaluator {split_details}", model):
                    evaluator = MIBAUROCEvaluator(task.gt_graph)
        else:
            def _official_dataloader(
                *,
                _task: Any = task,
                _batch_size: int = batch_size,
                _details: str = split_details,
            ) -> Any:
                with progress_stage(
                    "MIB official population",
                    details=_details,
                ):
                    population = build_mib_official_evaluation_population(
                        _task,
                        batch_size=_batch_size,
                    )
                return population.dataloader

            with progress_stage("MIB validation evaluator", details=split_details):
                with profiled_stage(f"mib validation evaluator {split_details}", model):
                    evaluator = OfficialMIBBehaviorEvaluator(
                        model=model,
                        dataloader_factory=_official_dataloader,
                        task=task.task_name,
                    )
        contexts[requested_split] = AutocircuitLineGraphValidationContext(
            case_id=task_id,
            graph_data=graph_data,
            evaluator=evaluator,
            eap_graph=eval_graph,
        )
    log_cuda_devices(f"mib validation context ready {details}", model)
    progress_log(f"Load MIB validation context done: {details}")
    return contexts


__all__ = [
    "AutocircuitLineGraphValidationContext",
    "build_cached_circuit_graph_data",
    "load_interpbench_validation_context",
    "load_mib_validation_context",
    "load_mib_validation_contexts",
]
