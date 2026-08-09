"""Strict MIB ``importances.json`` export and reload helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import torch

from mi.data.mib_protocol import validate_supervised_mib_evaluation_splits
from mi.file_io import atomic_write_json, sha256_file
_MIB_GRAPH_CONFIG_FIELDS = (
    "n_layers",
    "n_heads",
    "parallel_attn_mlp",
    "d_model",
)
_SAFE_PATH_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class MIBImportancesArtifact:
    """One validated MIB submission file."""

    path: Path
    sha256: str
    num_edges: int


class MIBArtifactEvaluationContext:
    """Freeze a complete score artifact before invoking official MIB evaluation."""

    def __init__(
        self,
        delegate: Any,
        *,
        evaluation_path: Path | str,
        split: object,
        task_id: str | None = None,
    ) -> None:
        self.delegate = delegate
        self.evaluation_path = Path(evaluation_path)
        self.split = split
        self.task_id = task_id
        self.artifact: MIBImportancesArtifact | None = None

    @property
    def case_id(self) -> str:
        return str(self.delegate.case_id)

    @property
    def graph_data(self) -> Any:
        return self.delegate.graph_data

    @property
    def eap_graph(self) -> Any:
        graph = getattr(self.delegate, "eap_graph", None)
        if graph is None:
            raise ValueError(
                f"MIB validation context for {self.case_id!r} exposes no template EAP graph."
            )
        return graph

    def evaluate_edge_scores(self, edge_scores: torch.Tensor) -> dict[str, float]:
        """Write scores, round-trip them, then invoke the official evaluator."""
        if self.artifact is not None:
            raise RuntimeError(
                f"MIB score artifact for {self.case_id!r} has already been frozen."
            )
        self.artifact = write_mib_importances_json(
            mib_importances_output_path(
                self.evaluation_path,
                self.split,
                task_id=self.task_id,
            ),
            edge_scores,
            graph_data=self.graph_data,
            eap_graph=self.eap_graph,
        )
        if sha256_file(self.artifact.path) != self.artifact.sha256:
            raise RuntimeError(
                f"Frozen MIB score artifact for {self.case_id!r} changed before "
                "official evaluation."
            )
        evaluator = getattr(self.delegate, "evaluate_importances_json", None)
        if not callable(evaluator):
            raise TypeError(
                f"MIB validation context for {self.case_id!r} does not expose "
                "evaluate_importances_json()."
            )
        try:
            result = evaluator(self.artifact.path)
        finally:
            if sha256_file(self.artifact.path) != self.artifact.sha256:
                raise RuntimeError(
                    f"Frozen MIB score artifact for {self.case_id!r} changed "
                    "during official evaluation."
                )
        return result


def _split_name(split: object) -> str:
    value = getattr(split, "value", split)
    resolved = str(value).strip()
    if not resolved:
        raise ValueError("MIB submission split names must be non-empty.")
    return resolved


def build_mib_artifact_evaluation_contexts(
    split_contexts: Mapping[object, Any],
    *,
    evaluation_path: Path | str,
    task_id: str | None = None,
) -> dict[object, MIBArtifactEvaluationContext]:
    """Bind each split to its canonical score path before prediction starts."""
    validate_supervised_mib_evaluation_splits(tuple(split_contexts))
    return {
        split: MIBArtifactEvaluationContext(
            context,
            evaluation_path=evaluation_path,
            split=split,
            task_id=task_id,
        )
        for split, context in split_contexts.items()
    }


def _validated_graph_config(
    raw_config: object,
    *,
    field_name: str,
) -> dict[str, int | bool]:
    if not isinstance(raw_config, Mapping):
        raise ValueError(f"MIB {field_name} has no configuration mapping.")
    missing = [
        config_field
        for config_field in _MIB_GRAPH_CONFIG_FIELDS
        if config_field not in raw_config
    ]
    if missing:
        raise ValueError(
            f"MIB {field_name} configuration is missing fields: "
            + ", ".join(missing)
            + "."
        )
    n_layers = raw_config["n_layers"]
    n_heads = raw_config["n_heads"]
    d_model = raw_config["d_model"]
    parallel_attn_mlp = raw_config["parallel_attn_mlp"]
    if type(n_layers) is not int or n_layers <= 0:
        raise ValueError(f"MIB {field_name} n_layers must be a positive integer.")
    if type(n_heads) is not int or n_heads < 0:
        raise ValueError(f"MIB {field_name} n_heads must be a non-negative integer.")
    if type(d_model) is not int or d_model <= 0:
        raise ValueError(f"MIB {field_name} d_model must be a positive integer.")
    if type(parallel_attn_mlp) is not bool:
        raise ValueError(f"MIB {field_name} parallel_attn_mlp must be a boolean.")
    return {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "parallel_attn_mlp": parallel_attn_mlp,
        "d_model": d_model,
    }


def _template_config(eap_graph: Any) -> dict[str, int | bool]:
    return _validated_graph_config(
        getattr(eap_graph, "cfg", None),
        field_name="template EAP graph",
    )


def _template_nodes(eap_graph: Any) -> tuple[str, ...]:
    nodes = getattr(eap_graph, "nodes", None)
    if not isinstance(nodes, Mapping) or not nodes:
        raise ValueError("MIB template EAP graph has no nodes mapping.")
    names = tuple(str(name) for name in nodes)
    if len(set(names)) != len(names):
        raise ValueError("MIB template EAP graph contains duplicate node names.")
    if "logits" not in names:
        raise ValueError("MIB template EAP graph must contain the logits node.")
    return names


def _template_edges(eap_graph: Any) -> tuple[str, ...]:
    edges = getattr(eap_graph, "edges", None)
    if not isinstance(edges, Mapping) or not edges:
        raise ValueError("MIB template EAP graph has no edges mapping.")
    names = tuple(str(name) for name in edges)
    if len(set(names)) != len(names):
        raise ValueError("MIB template EAP graph contains duplicate edge names.")
    return names


def _flat_finite_scores(edge_scores: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(edge_scores):
        raise TypeError("MIB edge scores must be provided as a torch.Tensor.")
    if edge_scores.ndim != 1:
        raise ValueError(
            f"MIB edge scores must be one-dimensional, got shape {tuple(edge_scores.shape)}."
        )
    scores = edge_scores.detach().to(device="cpu")
    if not torch.is_floating_point(scores):
        scores = scores.float()
    if not bool(torch.isfinite(scores).all().item()):
        raise ValueError("MIB edge scores must all be finite.")
    return scores


def _edge_name_to_index(graph_data: Any, *, expected_score_count: int) -> dict[str, int]:
    from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name

    edge_to_idx = getattr(graph_data, "edge_to_idx", None)
    if not isinstance(edge_to_idx, Mapping):
        raise ValueError("MIB graph data has no edge_to_idx mapping.")
    indices: list[int] = []
    name_to_index: dict[str, int] = {}
    for edge, raw_index in edge_to_idx.items():
        if type(raw_index) is not int:
            raise ValueError("MIB graph edge indices must be exact integers.")
        edge_index = raw_index
        indices.append(edge_index)
        edge_name = autocircuit_edge_to_mib_name(edge)
        if not isinstance(edge_name, str) or not edge_name.strip():
            raise ValueError(
                f"AutoCircuit edge at index {edge_index} has no canonical MIB edge name."
            )
        if edge_name in name_to_index:
            raise ValueError(
                "MIB edge naming is not one-to-one: multiple local edges map to "
                f"{edge_name!r}."
            )
        name_to_index[edge_name] = edge_index
    expected_indices = list(range(expected_score_count))
    if sorted(indices) != expected_indices:
        raise ValueError(
            "MIB graph edge_to_idx indices must cover the score vector exactly once: "
            f"expected {expected_indices[:5]}... with {expected_score_count} entries, "
            f"got {sorted(indices)[:5]}... with {len(indices)} entries."
        )
    return name_to_index


def _validated_edge_alignment(
    edge_scores: torch.Tensor,
    *,
    graph_data: Any,
    eap_graph: Any,
) -> tuple[torch.Tensor, tuple[str, ...], dict[str, int]]:
    scores = _flat_finite_scores(edge_scores)
    template_edges = _template_edges(eap_graph)
    name_to_index = _edge_name_to_index(
        graph_data,
        expected_score_count=int(scores.numel()),
    )
    mapped_names = set(name_to_index)
    template_names = set(template_edges)
    if mapped_names != template_names:
        missing = sorted(template_names - mapped_names)
        unexpected = sorted(mapped_names - template_names)
        raise ValueError(
            "MIB submission requires complete edge coverage; "
            f"missing={missing[:5]} unexpected={unexpected[:5]} "
            f"mapped={len(mapped_names)} expected={len(template_names)}."
        )
    return scores, template_edges, name_to_index


def build_mib_importances_payload(
    edge_scores: torch.Tensor,
    *,
    graph_data: Any,
    eap_graph: Any,
) -> dict[str, object]:
    """Build one complete canonical MIB graph without transforming score values."""
    scores, template_edges, name_to_index = _validated_edge_alignment(
        edge_scores,
        graph_data=graph_data,
        eap_graph=eap_graph,
    )
    template_nodes = _template_nodes(eap_graph)
    return {
        "cfg": _template_config(eap_graph),
        "nodes": {
            node_name: {"in_graph": False}
            for node_name in template_nodes
        },
        "edges": {
            edge_name: {
                "score": float(scores[name_to_index[edge_name]].item()),
                "in_graph": False,
            }
            for edge_name in template_edges
        },
    }


def write_mib_importances_json(
    path: Path | str,
    edge_scores: torch.Tensor,
    *,
    graph_data: Any,
    eap_graph: Any,
) -> MIBImportancesArtifact:
    """Validate a complete MIB submission before atomically promoting it."""
    destination = Path(path)
    payload = build_mib_importances_payload(
        edge_scores,
        graph_data=graph_data,
        eap_graph=eap_graph,
    )
    expected_scores = _flat_finite_scores(edge_scores)
    destination.parent.mkdir(parents=True, exist_ok=True)
    candidate_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".candidate",
            delete=False,
        ) as handle:
            candidate_path = Path(handle.name)
        atomic_write_json(
            candidate_path,
            payload,
            indent=2,
            sort_keys=False,
            allow_nan=False,
        )
        reloaded_scores = load_mib_importances_json(
            candidate_path,
            graph_data=graph_data,
            eap_graph=eap_graph,
            dtype=expected_scores.dtype,
        )
        if not torch.equal(reloaded_scores, expected_scores):
            raise RuntimeError(
                "MIB importances round-trip changed the complete edge-score vector."
            )
        candidate_sha256 = sha256_file(candidate_path)
        os.replace(candidate_path, destination)
        candidate_path = None
        return MIBImportancesArtifact(
            path=destination,
            sha256=candidate_sha256,
            num_edges=len(payload["edges"]),
        )
    finally:
        if candidate_path is not None:
            try:
                candidate_path.unlink(missing_ok=True)
            except OSError:
                pass


def _require_exact_keys(
    value: object,
    expected_keys: set[str],
    *,
    field_name: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"MIB importances field {field_name!r} must be a JSON object.")
    actual_keys = {str(key) for key in value}
    if actual_keys != expected_keys:
        raise ValueError(
            f"MIB importances field {field_name!r} has keys {sorted(actual_keys)}, "
            f"expected {sorted(expected_keys)}."
        )
    return value


def load_mib_importances_json(
    path: Path | str,
    *,
    graph_data: Any,
    eap_graph: Any,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reload one MIB file into canonical local score-vector order."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load MIB importances JSON from {source}.") from exc
    root = _require_exact_keys(
        payload,
        {"cfg", "nodes", "edges"},
        field_name="<root>",
    )
    raw_config = _require_exact_keys(
        root["cfg"],
        set(_MIB_GRAPH_CONFIG_FIELDS),
        field_name="cfg",
    )
    loaded_config = _validated_graph_config(
        raw_config,
        field_name="importances",
    )
    if loaded_config != _template_config(eap_graph):
        raise ValueError("MIB importances configuration does not match the template EAP graph.")

    template_nodes = _template_nodes(eap_graph)
    raw_nodes = _require_exact_keys(
        root["nodes"],
        set(template_nodes),
        field_name="nodes",
    )
    for node_name in template_nodes:
        node_payload = _require_exact_keys(
            raw_nodes[node_name],
            {"in_graph"},
            field_name=f"nodes.{node_name}",
        )
        if node_payload["in_graph"] is not False:
            raise ValueError(
                f"MIB importances node {node_name!r} must record in_graph=false."
            )

    template_edges = _template_edges(eap_graph)
    raw_edges = _require_exact_keys(
        root["edges"],
        set(template_edges),
        field_name="edges",
    )
    name_to_index = _edge_name_to_index(
        graph_data,
        expected_score_count=len(template_edges),
    )
    if set(name_to_index) != set(template_edges):
        missing = sorted(set(template_edges) - set(name_to_index))
        unexpected = sorted(set(name_to_index) - set(template_edges))
        raise ValueError(
            "MIB importances cannot be reloaded with partial local edge coverage; "
            f"missing={missing[:5]} unexpected={unexpected[:5]}."
        )
    scores = torch.empty(len(template_edges), dtype=dtype, device="cpu")
    for edge_name in template_edges:
        edge_payload = _require_exact_keys(
            raw_edges[edge_name],
            {"score", "in_graph"},
            field_name=f"edges.{edge_name}",
        )
        raw_score = edge_payload["score"]
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ValueError(f"MIB edge {edge_name!r} has a non-numeric score.")
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError(f"MIB edge {edge_name!r} has a non-finite score.")
        if edge_payload["in_graph"] is not False:
            raise ValueError(f"MIB edge {edge_name!r} must record in_graph=false.")
        scores[name_to_index[edge_name]] = score
    return scores


def mib_importances_output_path(
    evaluation_path: Path | str,
    split: object,
    *,
    task_id: str | None = None,
) -> Path:
    """Return the canonical task/split submission path beside one metrics file."""
    metrics_path = Path(evaluation_path)
    split_name = _split_name(split)
    validate_supervised_mib_evaluation_splits((split_name,))
    task_parts: tuple[str, ...] = ()
    if task_id is not None:
        task_name = str(task_id).strip()
        if (
            not task_name
            or task_name in {".", ".."}
            or _SAFE_PATH_COMPONENT.fullmatch(task_name) is None
        ):
            raise ValueError(f"Unsafe MIB task ID for submission path: {task_id!r}.")
        task_parts = (task_name,)
    return (
        metrics_path.parent
        / metrics_path.stem
        / Path(*task_parts)
        / split_name
        / "importances.json"
    )


__all__ = [
    "MIBArtifactEvaluationContext",
    "MIBImportancesArtifact",
    "build_mib_artifact_evaluation_contexts",
    "build_mib_importances_payload",
    "load_mib_importances_json",
    "mib_importances_output_path",
    "write_mib_importances_json",
]
