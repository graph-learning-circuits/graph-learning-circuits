"""Checking a materialized InterpBench feature bank against its own contract."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import mean, median
from typing import Any, Mapping, Sequence

import torch

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankLayout,
    FeatureBankPool,
    list_feature_bank_manifests,
)
from mi.data.interpbench import (
    ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME,
    InterpBenchTask,
    load_interpbench_task,
)
from mi.data.interpbench_case_adapter import build_interpbench_example_pools
from mi.data.interpbench_case_adapter import interpbench_uses_last_seq_output
from mi.data.line_graph_feature_bank import FeatureBankCaseStore
from mi.data.interpbench_program_analysis import (
    SOURCE_LABELS,
    build_feature_bank_structural_program_split_manifest,
    load_structural_split_spec,
)
from mi.data.interpbench_training_labels import (
    build_interpbench_training_label_graph,
    is_internal_edge,
    parse_hook_name,
)
from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name
from mi.graphs.edge_payload import (
    build_edge_shape_groups,
    grouped_edge_payload_keys,
    grouped_edge_position_mask_key,
)
from mi.graphs.line_graph import build_directed_line_graph
from mi.graphs.raw_graph_artifact import RawGraphArtifact, coerce_raw_graph_artifact
from mi.utils.paths import get_output_dir


_ATTN_SRC_RE = re.compile(r"^a(\d+)\.h(\d+)$")
_ATTN_DST_RE = re.compile(r"^a(\d+)\.h(\d+)\.(q|k|v)$")
_MLP_WRITER_RE = re.compile(r"^m(\d+)\.out$")
_MLP_READER_RE = re.compile(r"^m(\d+)\.in$")
_NUMERIC_CASE_RE = re.compile(r"^\d+$")

_OUR_FEATURE_CONTRACT = {
    "graph_extraction": {
        "entrypoint": (
            "mi.data.interpbench_training_labels."
            "build_interpbench_training_label_graph"
        ),
        "builder": "mi.graphs.from_auto_circuit.CircuitGraphBuilder",
        "patchable_model": {
            "factorized": True,
            "separate_qkv": True,
            "seq_len": None,
            "slice_output": {
                "ioi_like": "last_seq",
                "other_cases": "not_first_seq",
            },
        },
        "serialized_graph_artifact": {
            "path": "graph.pt",
            "fields": [
                "edge_index",
                "ground_truth_mask",
                "node_names",
                "edge_records",
                "num_nodes",
                "num_edges",
            ],
        },
    },
    "feature_extraction": {
        "entrypoint": "mi.graphs.component_space_features.extract_component_features",
        "position_axis_kind": "explicit_masked",
        "source_states": [
            "input boundary: exact token_position_coefficients over embed || pos",
            "attention writers: attn.hook_z",
            "mlp writers: mlp.hook_post",
        ],
        "destination_gradients": [
            "attention readers: attn.hook_q",
            "attention readers: attn.hook_k",
            "attention readers: attn.hook_v",
            "mlp readers: mlp.hook_pre",
            "output boundary: logits gradient",
        ],
        "stored_prompt_tensors": [
            "position_mask",
            "source_clean_group_*",
            "source_corrupt_group_*",
            "dest_grad_group_*",
            "source_clean_token_ids_group_*",
            "source_corrupt_token_ids_group_*",
            "source_vocab_size_group_*",
            "source_pos_size_group_*",
        ],
    },
}

_INTERPBENCH_UPSTREAM_CONTRACT = {
    "graph_extraction": {
        "entrypoint": "submodules/interpbench/circuits_benchmark/commands/algorithms/eap.py",
        "builder": "auto_circuit.utils.graph_utils.patchable_model",
        "patchable_model": {
            "factorized": True,
            "separate_qkv": True,
            "seq_len": None,
            "slice_output": {
                "ioi_like": "last_seq",
                "other_cases": "not_first_seq",
            },
        },
    },
    "features": {
        "storage": "PromptDataset clean/corrupted inputs plus clean/corrupted outputs",
        "attribution": "auto-circuit prune scores computed internally from prompt batches",
        "pooling": "no learned pooling module; attribution runs directly on prompt batches",
    },
}


def _case_sort_key(case_id: str) -> tuple[int, int | str]:
    case_text = str(case_id)
    if _NUMERIC_CASE_RE.match(case_text):
        return (0, int(case_text))
    return (1, case_text)


def _case_source(case_id: str) -> str:
    return "new" if str(case_id) in ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME else "original"


def _case_source_label(case_id: str) -> str:
    return SOURCE_LABELS[_case_source(case_id)]


def _raw_node_name_to_mib(name: str) -> str:
    if name == "input":
        return "input"
    if name == "resid_post":
        return "logits"
    attn_src_match = _ATTN_SRC_RE.match(name)
    if attn_src_match:
        layer, head = attn_src_match.groups()
        return f"a{layer}.h{head}"
    attn_dst_match = _ATTN_DST_RE.match(name)
    if attn_dst_match:
        layer, head, qkv = attn_dst_match.groups()
        return f"a{layer}.h{head}<{qkv}>"
    mlp_writer_match = _MLP_WRITER_RE.match(name)
    if mlp_writer_match:
        return f"m{mlp_writer_match.group(1)}"
    mlp_reader_match = _MLP_READER_RE.match(name)
    if mlp_reader_match:
        return f"m{mlp_reader_match.group(1)}"
    return name


def cached_raw_edge_to_reference_name(src_name: str, dst_name: str) -> str:
    """Convert one cached raw-graph edge-name pair into the benchmark/reference format."""
    return f"{_raw_node_name_to_mib(src_name)}->{_raw_node_name_to_mib(dst_name)}"


def _hook_name_to_mib_node(
    hook_name: str,
    *,
    include_qkv: bool = False,
) -> str | None:
    if "embed" in hook_name or hook_name == "blocks.0.hook_resid_pre":
        return "input"
    if "hook_resid_post" in hook_name or "logits" in hook_name.lower():
        return "logits"

    layer_match = re.search(r"blocks\.(\d+)", hook_name)
    if layer_match is None:
        return None
    layer = int(layer_match.group(1))

    if "mlp" in hook_name:
        return f"m{layer}"

    is_attn = (
        "attn" in hook_name
        or "hook_result" in hook_name
        or "hook_q" in hook_name
        or "hook_k" in hook_name
        or "hook_v" in hook_name
    )
    if not is_attn:
        return None

    head_match = re.search(r"\[(\d+)\]", hook_name)
    if head_match is None:
        return None
    head = int(head_match.group(1))
    if not include_qkv:
        return f"a{layer}.h{head}"
    qkv = None
    for letter in ("q", "k", "v"):
        if f"hook_{letter}" in hook_name or f"_{letter}_input" in hook_name:
            qkv = letter
            break
    return f"a{layer}.h{head}" if qkv is None else f"a{layer}.h{head}<{qkv}>"


def _mib_edge_matches(mib_edge: str, target_src: str, target_dst: str) -> bool:
    src_part, dst_part = mib_edge.split("->", 1)
    dst_base = dst_part.split("<", 1)[0]
    return src_part == target_src and dst_base == target_dst


def analyze_ground_truth_edge_compatibility(
    gt_edges: Sequence[tuple[str, str]],
    *,
    model_mib_edges: set[str],
) -> dict[str, object]:
    """Audit how raw InterpBench GT edges map into the model graph."""
    counts: Counter[str] = Counter()
    missing_examples: list[dict[str, str]] = []
    unmappable_examples: list[dict[str, str]] = []

    for src_hook, dst_hook in gt_edges:
        counts["raw_total"] += 1
        src_module, _src_head = parse_hook_name(src_hook)
        dst_module, _dst_head = parse_hook_name(dst_hook)
        if is_internal_edge(src_module, dst_module):
            counts["internal"] += 1
            continue

        src_mib = _hook_name_to_mib_node(src_hook, include_qkv=False)
        dst_mib = _hook_name_to_mib_node(dst_hook, include_qkv=False)
        if src_mib is None or dst_mib is None:
            counts["unmappable"] += 1
            if len(unmappable_examples) < 12:
                unmappable_examples.append(
                    {
                        "src_hook": src_hook,
                        "dst_hook": dst_hook,
                    }
                )
            continue

        counts["mappable"] += 1
        found = any(_mib_edge_matches(edge_name, src_mib, dst_mib) for edge_name in model_mib_edges)
        if found:
            counts["found_in_model_graph"] += 1
        else:
            counts["missing_from_model_graph"] += 1
            if len(missing_examples) < 12:
                missing_examples.append(
                    {
                        "src_hook": src_hook,
                        "dst_hook": dst_hook,
                        "src_mib": src_mib,
                        "dst_mib": dst_mib,
                    }
                )

    return {
        "counts": {
            "raw_total": int(counts["raw_total"]),
            "internal": int(counts["internal"]),
            "mappable": int(counts["mappable"]),
            "found_in_model_graph": int(counts["found_in_model_graph"]),
            "missing_from_model_graph": int(counts["missing_from_model_graph"]),
            "unmappable": int(counts["unmappable"]),
        },
        "missing_examples": missing_examples,
        "unmappable_examples": unmappable_examples,
    }


def _node_type_from_name(name: str) -> str:
    if name == "input":
        return "input_boundary"
    if name == "resid_post":
        return "output_boundary"
    if _ATTN_SRC_RE.match(name):
        return "attention_writer"
    if _ATTN_DST_RE.match(name):
        suffix = name.rsplit(".", 1)[-1]
        return f"attention_{suffix}_reader"
    if _MLP_WRITER_RE.match(name):
        return "mlp_writer"
    if _MLP_READER_RE.match(name):
        return "mlp_reader"
    return "unknown"


def _summarize_numeric(values: Sequence[int | float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "median": None,
            "mean": None,
            "p90": None,
            "max": None,
        }
    ordered = sorted(float(value) for value in values)
    count = len(ordered)

    def percentile(fraction: float) -> float:
        if count == 1:
            return ordered[0]
        index = min(max(int(round((count - 1) * fraction)), 0), count - 1)
        return ordered[index]

    return {
        "count": count,
        "min": ordered[0],
        "p10": percentile(0.10),
        "median": float(median(ordered)),
        "mean": float(mean(ordered)),
        "p90": percentile(0.90),
        "max": ordered[-1],
    }


def _counter_histogram(counter: Counter[int | str]) -> dict[str, int]:
    numeric_items: list[tuple[int, int]] = []
    text_items: list[tuple[str, int]] = []
    for key, value in counter.items():
        if isinstance(key, int):
            numeric_items.append((key, value))
        else:
            text_items.append((str(key), value))
    output: dict[str, int] = {}
    for key, value in sorted(numeric_items):
        output[str(key)] = int(value)
    for key, value in sorted(text_items):
        output[key] = int(value)
    return output


def _tensor_spec_map(
    manifest: FeatureBankCaseManifest,
    pool: FeatureBankPool,
) -> dict[str, tuple[int, ...]]:
    for shard in manifest.shards:
        if shard.pool != pool:
            continue
        return {
            str(spec.key): tuple(int(dim) for dim in spec.shape)
            for spec in shard.tensors
        }
    return {}


def _pool_example_count(
    manifest: FeatureBankCaseManifest,
    pool: FeatureBankPool,
) -> int | None:
    for shard in manifest.shards:
        if shard.pool == pool:
            return int(shard.example_count)
    return None


def _structure_role_by_case(
    split_manifest,
) -> dict[str, str]:
    roles: dict[str, str] = {}
    for case_id in split_manifest.trainval_case_ids:
        roles[str(case_id)] = "trainval"
    for case_id in split_manifest.test_case_ids:
        roles[str(case_id)] = "test"
    for case_id in split_manifest.excluded_case_ids:
        roles[str(case_id)] = "excluded"
    return roles


def _load_raw_graph(layout: FeatureBankLayout, manifest: FeatureBankCaseManifest) -> RawGraphArtifact:
    try:
        payload = torch.load(
            layout.graph_path(manifest.benchmark, manifest.case_id),
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        payload = torch.load(
            layout.graph_path(manifest.benchmark, manifest.case_id),
            map_location="cpu",
        )
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Expected graph payload mapping for {manifest.case_id}, got {type(payload).__name__}."
        )
    return coerce_raw_graph_artifact(payload)


def _case_row(
    manifest: FeatureBankCaseManifest,
    raw_graph: RawGraphArtifact,
    *,
    structural_role: str,
    top_ks: Sequence[int],
) -> dict[str, object]:
    groups = build_edge_shape_groups(raw_graph)
    line_graph = build_directed_line_graph(raw_graph)
    full_ranks = [
        min(group.source_dim, group.shared_dim, group.dest_dim)
        for group in groups
    ]
    source_dims = [group.source_dim for group in groups]
    dest_dims = [group.dest_dim for group in groups]
    shared_dims = [group.shared_dim for group in groups]
    state_kinds = sorted({group.src_state_kind for group in groups})

    prompt_pools = [
        FeatureBankPool.TRAIN_SUPPORT,
        FeatureBankPool.TRAIN_QUERY,
        FeatureBankPool.VAL_SUPPORT,
        FeatureBankPool.VAL_QUERY,
    ]
    pool_counts = {
        pool.value: _pool_example_count(manifest, pool)
        for pool in prompt_pools
    }
    position_counts = {}
    for pool in prompt_pools:
        spec_map = _tensor_spec_map(manifest, pool)
        position_shape = spec_map.get(grouped_edge_position_mask_key())
        position_counts[pool.value] = (
            int(position_shape[1]) if position_shape and len(position_shape) >= 2 else None
        )

    top_k_coverage = {
        str(top_k): {
            "groups_with_rank_at_least_k": int(sum(rank >= top_k for rank in full_ranks)),
            "groups_total": len(full_ranks),
            "case_all_groups_rank_at_least_k": bool(full_ranks) and all(
                rank >= top_k for rank in full_ranks
            ),
            "mean_group_rank_fraction": (
                float(mean(min(rank, top_k) / top_k for rank in full_ranks))
                if full_ranks
                else 0.0
            ),
        }
        for top_k in top_ks
    }

    return {
        "case_id": manifest.case_id,
        "source": _case_source(manifest.case_id),
        "source_label": _case_source_label(manifest.case_id),
        "structural_role": structural_role,
        "num_nodes": raw_graph.num_nodes,
        "num_edges": raw_graph.num_edges,
        "num_ground_truth_edges": (
            0
            if raw_graph.ground_truth_mask is None
            else int(raw_graph.ground_truth_mask.sum().item())
        ),
        "num_line_graph_edges": line_graph.num_edges,
        "num_edge_shape_groups": len(groups),
        "source_state_kinds": ",".join(state_kinds),
        "group_rank_min": min(full_ranks) if full_ranks else None,
        "group_rank_median": float(median(full_ranks)) if full_ranks else None,
        "group_rank_mean": float(mean(full_ranks)) if full_ranks else None,
        "group_rank_max": max(full_ranks) if full_ranks else None,
        "source_dim_min": min(source_dims) if source_dims else None,
        "source_dim_max": max(source_dims) if source_dims else None,
        "shared_dim_min": min(shared_dims) if shared_dims else None,
        "shared_dim_max": max(shared_dims) if shared_dims else None,
        "dest_dim_min": min(dest_dims) if dest_dims else None,
        "dest_dim_max": max(dest_dims) if dest_dims else None,
        "train_support_examples": pool_counts[FeatureBankPool.TRAIN_SUPPORT.value],
        "train_query_examples": pool_counts[FeatureBankPool.TRAIN_QUERY.value],
        "val_support_examples": pool_counts[FeatureBankPool.VAL_SUPPORT.value],
        "val_query_examples": pool_counts[FeatureBankPool.VAL_QUERY.value],
        "train_support_positions": position_counts[FeatureBankPool.TRAIN_SUPPORT.value],
        "train_query_positions": position_counts[FeatureBankPool.TRAIN_QUERY.value],
        "val_support_positions": position_counts[FeatureBankPool.VAL_SUPPORT.value],
        "val_query_positions": position_counts[FeatureBankPool.VAL_QUERY.value],
        "top_k_coverage": top_k_coverage,
    }


def _node_rows(
    manifest: FeatureBankCaseManifest,
    raw_graph: RawGraphArtifact,
    *,
    structural_role: str,
) -> list[dict[str, object]]:
    source_records_by_node: dict[int, list[Any]] = defaultdict(list)
    dest_records_by_node: dict[int, list[Any]] = defaultdict(list)
    for record in raw_graph.edge_records:
        source_records_by_node[int(record.src_idx)].append(record)
        dest_records_by_node[int(record.dst_idx)].append(record)

    rows: list[dict[str, object]] = []
    for node_idx, node_name in enumerate(raw_graph.node_names):
        source_records = source_records_by_node.get(node_idx, [])
        dest_records = dest_records_by_node.get(node_idx, [])
        role = (
            "source_and_dest"
            if source_records and dest_records
            else "source_only"
            if source_records
            else "dest_only"
            if dest_records
            else "isolated"
        )
        source_dim = source_records[0].source_dim if source_records else None
        dest_dim = dest_records[0].dest_dim if dest_records else None
        shared_dim = source_records[0].shared_dim if source_records else (
            dest_records[0].shared_dim if dest_records else None
        )
        source_state_kind = source_records[0].src_state_kind if source_records else ""
        rows.append(
            {
                "case_id": manifest.case_id,
                "source": _case_source(manifest.case_id),
                "structural_role": structural_role,
                "node_index": node_idx,
                "node_name": node_name,
                "node_type": _node_type_from_name(node_name),
                "role": role,
                "out_degree_raw": len(source_records),
                "in_degree_raw": len(dest_records),
                "source_feature_dim": source_dim,
                "dest_gradient_dim": dest_dim,
                "shared_operator_dim": shared_dim,
                "source_state_kind": source_state_kind,
            }
        )
    return rows


def _edge_rows(
    manifest: FeatureBankCaseManifest,
    raw_graph: RawGraphArtifact,
    *,
    structural_role: str,
) -> list[dict[str, object]]:
    gt_mask = raw_graph.ground_truth_mask
    rows: list[dict[str, object]] = []
    for record in raw_graph.edge_records:
        gt_label = None if gt_mask is None else float(gt_mask[int(record.edge_idx)].item())
        rows.append(
            {
                "case_id": manifest.case_id,
                "source": _case_source(manifest.case_id),
                "structural_role": structural_role,
                "edge_index": int(record.edge_idx),
                "src_node_index": int(record.src_idx),
                "dst_node_index": int(record.dst_idx),
                "src_name": record.src_name,
                "dst_name": record.dst_name,
                "edge_name": cached_raw_edge_to_reference_name(record.src_name, record.dst_name),
                "src_module_name": record.src_module_name,
                "dst_module_name": record.dst_module_name,
                "src_head_idx": record.src_head_idx,
                "dst_head_idx": record.dst_head_idx,
                "source_dim": int(record.source_dim),
                "shared_dim": int(record.shared_dim),
                "dest_dim": int(record.dest_dim),
                "full_rank": int(min(record.source_dim, record.shared_dim, record.dest_dim)),
                "src_state_kind": record.src_state_kind,
                "src_vocab_size": int(record.src_vocab_size),
                "src_pos_size": int(record.src_pos_size),
                "ground_truth_label": gt_label,
            }
        )
    return rows


def _group_rows(
    manifest: FeatureBankCaseManifest,
    raw_graph: RawGraphArtifact,
    *,
    structural_role: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group in build_edge_shape_groups(raw_graph):
        rows.append(
            {
                "case_id": manifest.case_id,
                "source": _case_source(manifest.case_id),
                "structural_role": structural_role,
                "group_index": int(group.group_index),
                "num_edges": len(group.edge_indices),
                "num_unique_source_states": len(set(group.src_node_indices)),
                "num_unique_dest_states": len(set(group.dst_node_indices)),
                "source_dim": int(group.source_dim),
                "shared_dim": int(group.shared_dim),
                "dest_dim": int(group.dest_dim),
                "full_rank": int(min(group.source_dim, group.shared_dim, group.dest_dim)),
                "src_state_kind": group.src_state_kind,
                "src_vocab_size": int(group.src_vocab_size),
                "src_pos_size": int(group.src_pos_size),
            }
        )
    return rows


def _pool_rows(
    manifest: FeatureBankCaseManifest,
    raw_graph: RawGraphArtifact,
    *,
    structural_role: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    prompt_rows: list[dict[str, object]] = []
    prompt_group_rows: list[dict[str, object]] = []
    groups = {group.group_index: group for group in build_edge_shape_groups(raw_graph)}

    for shard in manifest.shards:
        tensor_map = {
            str(spec.key): tuple(int(dim) for dim in spec.shape)
            for spec in shard.tensors
        }
        position_shape = tensor_map.get(grouped_edge_position_mask_key())
        prompt_rows.append(
            {
                "case_id": manifest.case_id,
                "source": _case_source(manifest.case_id),
                "structural_role": structural_role,
                "pool": shard.pool.value,
                "example_count": int(shard.example_count),
                "num_tensors": len(shard.tensors),
                "position_count": (
                    int(position_shape[1]) if position_shape and len(position_shape) >= 2 else None
                ),
                "has_position_mask": grouped_edge_position_mask_key() in tensor_map,
                "relative_path": shard.relative_path,
            }
        )

        if shard.pool not in {
            FeatureBankPool.TRAIN_SUPPORT,
            FeatureBankPool.TRAIN_QUERY,
            FeatureBankPool.VAL_SUPPORT,
            FeatureBankPool.VAL_QUERY,
            FeatureBankPool.TEST_SUPPORT,
            FeatureBankPool.TEST_QUERY,
        }:
            continue

        for group_index, group in groups.items():
            keys = grouped_edge_payload_keys(group_index)
            prompt_group_rows.append(
                {
                    "case_id": manifest.case_id,
                    "source": _case_source(manifest.case_id),
                    "structural_role": structural_role,
                    "pool": shard.pool.value,
                    "group_index": int(group_index),
                    "num_edges": len(group.edge_indices),
                    "src_state_kind": group.src_state_kind,
                    "source_dim": int(group.source_dim),
                    "shared_dim": int(group.shared_dim),
                    "dest_dim": int(group.dest_dim),
                    "full_rank": int(min(group.source_dim, group.shared_dim, group.dest_dim)),
                    "position_count": (
                        int(position_shape[1]) if position_shape and len(position_shape) >= 2 else None
                    ),
                    "source_clean_shape": json.dumps(tensor_map.get(keys["source_clean"])),
                    "source_corrupt_shape": json.dumps(tensor_map.get(keys["source_corrupt"])),
                    "dest_grad_shape": json.dumps(tensor_map.get(keys["dest_grad"])),
                    "source_clean_token_ids_shape": json.dumps(
                        tensor_map.get(keys["source_clean_token_ids"])
                    ),
                    "source_corrupt_token_ids_shape": json.dumps(
                        tensor_map.get(keys["source_corrupt_token_ids"])
                    ),
                }
            )
    return prompt_rows, prompt_group_rows


def _json_shape_to_list(value: object) -> list[int] | None:
    if value in {None, "", "null"}:
        return None
    if isinstance(value, list):
        return [int(item) for item in value]
    if isinstance(value, tuple):
        return [int(item) for item in value]
    if isinstance(value, str):
        parsed = json.loads(value)
        if parsed is None:
            return None
        return [int(item) for item in parsed]
    raise TypeError(f"Unsupported shape payload {type(value).__name__}.")


def _shape_matches_expected(
    actual: list[int] | None,
    expected: list[int] | None,
) -> bool | None:
    if actual is None or expected is None:
        return None
    return list(actual) == list(expected)


def _load_case_manifest(layout: FeatureBankLayout, case_id: str) -> FeatureBankCaseManifest:
    manifest = next(
        (
            item
            for item in list_feature_bank_manifests(layout, benchmark="interpbench")
            if item.case_id == case_id
        ),
        None,
    )
    if manifest is None:
        raise FileNotFoundError(
            f"No cached InterpBench feature-bank manifest is available for case {case_id!r} under {layout.root}."
        )
    return manifest


def build_interpbench_case_dynamic_feature_audit(
    *,
    feature_bank_root: Path,
    case_id: str,
    device: str = "cpu",
) -> dict[str, object]:
    """Build dynamic prompt-pool equivalence and tensor-shape checks for one case."""
    layout = FeatureBankLayout(Path(feature_bank_root))
    manifest = _load_case_manifest(layout, case_id)
    store = FeatureBankCaseStore(layout, manifest)
    raw_graph = store.load_raw_graph()
    groups = {group.group_index: group for group in build_edge_shape_groups(raw_graph)}
    group_rows_by_index = {
        int(row["group_index"]): row
        for row in _group_rows(manifest, raw_graph, structural_role="dynamic_check")
    }
    pool_rows, pool_group_rows = _pool_rows(manifest, raw_graph, structural_role="dynamic_check")

    pool_contract = {
        shard.pool: int(shard.example_count)
        for shard in manifest.shards
        if shard.pool
        in {
            FeatureBankPool.TRAIN_SUPPORT,
            FeatureBankPool.TRAIN_QUERY,
            FeatureBankPool.VAL_SUPPORT,
            FeatureBankPool.VAL_QUERY,
        }
    }
    task = load_interpbench_task(case_id, device=device)
    reconstructed = build_interpbench_example_pools(
        task,
        batch_size=max(1, max(pool_contract.values(), default=1)),
        train_support_size=pool_contract.get(FeatureBankPool.TRAIN_SUPPORT, 0),
        train_query_size=pool_contract.get(FeatureBankPool.TRAIN_QUERY, 0),
        val_support_size=pool_contract.get(FeatureBankPool.VAL_SUPPORT, 0),
        val_query_size=pool_contract.get(FeatureBankPool.VAL_QUERY, 0),
        device=device,
    )
    reconstructed_by_pool = {
        FeatureBankPool.TRAIN_SUPPORT: reconstructed.train_support,
        FeatureBankPool.TRAIN_QUERY: reconstructed.train_query,
        FeatureBankPool.VAL_SUPPORT: reconstructed.val_support,
        FeatureBankPool.VAL_QUERY: reconstructed.val_query,
    }

    dynamic_pool_rows: list[dict[str, object]] = []
    for pool in (
        FeatureBankPool.TRAIN_SUPPORT,
        FeatureBankPool.TRAIN_QUERY,
        FeatureBankPool.VAL_SUPPORT,
        FeatureBankPool.VAL_QUERY,
    ):
        cached_payload = store.load_pool_payload(pool)
        reconstructed_pool = reconstructed_by_pool[pool]
        cached_clean = cached_payload["clean_inputs"].detach().cpu()
        cached_corrupt = cached_payload["corrupt_inputs"].detach().cpu()
        reconstructed_clean = reconstructed_pool.clean_inputs.detach().cpu()
        reconstructed_corrupt = reconstructed_pool.corrupt_inputs.detach().cpu()
        dynamic_pool_rows.append(
            {
                "case_id": case_id,
                "pool": pool.value,
                "cached_example_count": int(cached_clean.shape[0]),
                "reconstructed_example_count": int(reconstructed_clean.shape[0]),
                "clean_inputs_match": bool(torch.equal(cached_clean, reconstructed_clean)),
                "corrupt_inputs_match": bool(torch.equal(cached_corrupt, reconstructed_corrupt)),
                "clean_inputs_shape": [int(dim) for dim in cached_clean.shape],
                "corrupt_inputs_shape": [int(dim) for dim in cached_corrupt.shape],
            }
        )

    dynamic_pool_group_rows: list[dict[str, object]] = []
    for row in pool_group_rows:
        group = groups[int(row["group_index"])]
        group_row = group_rows_by_index[int(row["group_index"])]
        example_count = next(
            (
                pool_row["example_count"]
                for pool_row in pool_rows
                if str(pool_row["pool"]) == str(row["pool"])
            ),
            None,
        )
        position_count = row["position_count"]
        source_state_count = int(group_row["num_unique_source_states"])
        dest_state_count = int(group_row["num_unique_dest_states"])
        uses_token_position_source = group.src_state_kind != "dense"
        # Dense grouped tensors are serialized as [examples, local_states, positions, dim].
        expected_source_clean = (
            None
            if example_count is None or position_count is None
            else [
                int(example_count),
                int(source_state_count),
                int(position_count),
                int(group.source_dim),
            ]
        )
        expected_source_corrupt = (
            None if expected_source_clean is None else list(expected_source_clean)
        )
        expected_dest_grad = (
            None
            if example_count is None or position_count is None
            else [
                int(example_count),
                int(dest_state_count),
                int(position_count),
                int(group.dest_dim),
            ]
        )
        expected_token_ids = (
            None
            if (
                example_count is None
                or position_count is None
                or not uses_token_position_source
            )
            else [int(example_count), int(position_count)]
        )
        source_clean_actual = _json_shape_to_list(row["source_clean_shape"])
        source_corrupt_actual = _json_shape_to_list(row["source_corrupt_shape"])
        dest_grad_actual = _json_shape_to_list(row["dest_grad_shape"])
        clean_ids_actual = _json_shape_to_list(row["source_clean_token_ids_shape"])
        corrupt_ids_actual = _json_shape_to_list(row["source_corrupt_token_ids_shape"])
        dynamic_pool_group_rows.append(
            {
                "case_id": case_id,
                "pool": row["pool"],
                "group_index": row["group_index"],
                "expected_source_clean_shape": expected_source_clean,
                "expected_source_corrupt_shape": expected_source_corrupt,
                "expected_dest_grad_shape": expected_dest_grad,
                "expected_source_clean_token_ids_shape": expected_token_ids,
                "expected_source_corrupt_token_ids_shape": expected_token_ids,
                "source_clean_matches_expected": _shape_matches_expected(
                    source_clean_actual,
                    expected_source_clean,
                ),
                "source_corrupt_matches_expected": _shape_matches_expected(
                    source_corrupt_actual,
                    expected_source_corrupt,
                ),
                "dest_grad_matches_expected": _shape_matches_expected(
                    dest_grad_actual,
                    expected_dest_grad,
                ),
                "source_clean_token_ids_matches_expected": _shape_matches_expected(
                    clean_ids_actual,
                    expected_token_ids,
                ),
                "source_corrupt_token_ids_matches_expected": _shape_matches_expected(
                    corrupt_ids_actual,
                    expected_token_ids,
                ),
            }
        )

    return {
        "case_id": case_id,
        "dynamic_pool_rows": dynamic_pool_rows,
        "dynamic_pool_group_rows": dynamic_pool_group_rows,
    }


def _graph_comparison_row(
    manifest: FeatureBankCaseManifest,
    raw_graph: RawGraphArtifact,
    *,
    structural_role: str,
    task: InterpBenchTask,
) -> dict[str, object]:
    patch_model, matched_gt_edges = build_interpbench_training_label_graph(
        task,
        device="cpu",
    )
    patchable_edges = {autocircuit_edge_to_mib_name(edge) for edge in patch_model.edges}

    from eap.graph import Graph

    mib_graph = Graph.from_model(task.model)
    mib_edges = set(mib_graph.edges.keys())
    raw_edges = {
        cached_raw_edge_to_reference_name(record.src_name, record.dst_name)
        for record in raw_graph.edge_records
    }

    gt_compat = analyze_ground_truth_edge_compatibility(
        task.gt_edges,
        model_mib_edges=patchable_edges,
    )
    gt_counts = gt_compat["counts"]
    gt_mask_edges = (
        0
        if raw_graph.ground_truth_mask is None
        else int(raw_graph.ground_truth_mask.sum().item())
    )
    slice_output = "last_seq" if interpbench_uses_last_seq_output(task.case_id) else "not_first_seq"
    return {
        "case_id": manifest.case_id,
        "source": _case_source(manifest.case_id),
        "structural_role": structural_role,
        "slice_output": slice_output,
        "patchable_edge_count": len(patchable_edges),
        "reference_graph_edge_count": len(mib_edges),
        "cached_raw_edge_count": len(raw_edges),
        "cached_matches_patchable": raw_edges == patchable_edges,
        "reference_matches_patchable": mib_edges == patchable_edges,
        "reference_matches_cached_raw": mib_edges == raw_edges,
        "cached_only_vs_patchable": len(raw_edges - patchable_edges),
        "patchable_only_vs_cached": len(patchable_edges - raw_edges),
        "reference_only_vs_patchable": len(mib_edges - patchable_edges),
        "patchable_only_vs_reference": len(patchable_edges - mib_edges),
        "gt_raw_total": int(gt_counts["raw_total"]),
        "gt_internal": int(gt_counts["internal"]),
        "gt_mappable": int(gt_counts["mappable"]),
        "gt_found_in_model_graph": int(gt_counts["found_in_model_graph"]),
        "gt_missing_from_model_graph": int(gt_counts["missing_from_model_graph"]),
        "gt_unmappable": int(gt_counts["unmappable"]),
        "gt_matched_to_patchable": int(len(matched_gt_edges)),
        "gt_cached_mask_edges": gt_mask_edges,
        "gt_missing_preview_json": json.dumps(gt_compat["missing_examples"]),
        "gt_unmappable_preview_json": json.dumps(gt_compat["unmappable_examples"]),
    }


def _latest_default_audit_output_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%SZ")
    return get_output_dir() / f"interpbench_feature_graph_audit_{timestamp}"


def build_interpbench_feature_graph_audit(
    *,
    feature_bank_root: Path,
    case_ids: Sequence[str] | None = None,
    structural_split_spec: Mapping[str, object] | None = None,
    top_ks: Sequence[int] = (4, 8, 16),
    compare_upstream: bool = True,
    include_dynamic_prompt_audit: bool = False,
    dynamic_audit_device: str = "cpu",
) -> dict[str, object]:
    """Build a comprehensive audit over one InterpBench feature-bank root."""
    layout = FeatureBankLayout(Path(feature_bank_root))
    manifests = sorted(
        list_feature_bank_manifests(layout, benchmark="interpbench"),
        key=lambda item: _case_sort_key(item.case_id),
    )
    manifest_by_case = {manifest.case_id: manifest for manifest in manifests}
    available_case_ids = list(manifest_by_case)
    selected_case_ids = (
        sorted((str(case_id) for case_id in case_ids), key=_case_sort_key)
        if case_ids
        else sorted(available_case_ids, key=_case_sort_key)
    )
    missing_case_ids = [
        case_id for case_id in selected_case_ids if case_id not in manifest_by_case
    ]
    if missing_case_ids:
        preview = ", ".join(missing_case_ids[:8])
        raise ValueError(
            "Selected cases are missing from the feature bank: "
            f"{preview}."
        )

    split_spec = (
        dict(load_structural_split_spec())
        if structural_split_spec is None
        else dict(structural_split_spec)
    )
    split_manifest = build_feature_bank_structural_program_split_manifest(
        layout,
        benchmark="interpbench",
        case_ids=selected_case_ids,
        split_spec=split_spec,
        require_test_cases=case_ids is None,
    )
    structural_role = _structure_role_by_case(split_manifest)

    case_rows: list[dict[str, object]] = []
    node_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    pool_rows: list[dict[str, object]] = []
    pool_group_rows: list[dict[str, object]] = []
    graph_comparison_rows: list[dict[str, object]] = []
    dynamic_pool_rows: list[dict[str, object]] = []
    dynamic_pool_group_rows: list[dict[str, object]] = []

    full_ranks_all: list[int] = []
    source_dims_all: list[int] = []
    shared_dims_all: list[int] = []
    dest_dims_all: list[int] = []
    state_kind_counter: Counter[str] = Counter()
    node_type_counter: Counter[str] = Counter()
    structural_role_counter: Counter[str] = Counter()

    comparison_mismatches = {
        "cached_vs_patchable": [],
        "reference_vs_patchable": [],
        "gt_mapping": [],
    }

    for case_id in selected_case_ids:
        manifest = manifest_by_case[case_id]
        raw_graph = _load_raw_graph(layout, manifest)
        role = structural_role.get(case_id, "out_of_split")
        structural_role_counter[role] += 1

        case_rows.append(
            _case_row(
                manifest,
                raw_graph,
                structural_role=role,
                top_ks=tuple(int(top_k) for top_k in top_ks),
            )
        )
        node_rows.extend(_node_rows(manifest, raw_graph, structural_role=role))
        edge_rows.extend(_edge_rows(manifest, raw_graph, structural_role=role))

        current_group_rows = _group_rows(manifest, raw_graph, structural_role=role)
        group_rows.extend(current_group_rows)
        current_pool_rows, current_pool_group_rows = _pool_rows(
            manifest,
            raw_graph,
            structural_role=role,
        )
        pool_rows.extend(current_pool_rows)
        pool_group_rows.extend(current_pool_group_rows)

        node_type_counter.update(row["node_type"] for row in node_rows[-raw_graph.num_nodes:])
        for row in current_group_rows:
            full_ranks_all.append(int(row["full_rank"]))
            source_dims_all.append(int(row["source_dim"]))
            shared_dims_all.append(int(row["shared_dim"]))
            dest_dims_all.append(int(row["dest_dim"]))
            state_kind_counter.update([str(row["src_state_kind"])])

        if compare_upstream:
            task = load_interpbench_task(case_id, device="cpu")
            comparison_row = _graph_comparison_row(
                manifest,
                raw_graph,
                structural_role=role,
                task=task,
            )
            graph_comparison_rows.append(comparison_row)
            if not bool(comparison_row["cached_matches_patchable"]):
                comparison_mismatches["cached_vs_patchable"].append(case_id)
            if not bool(comparison_row["reference_matches_patchable"]):
                comparison_mismatches["reference_vs_patchable"].append(case_id)
            if int(comparison_row["gt_missing_from_model_graph"]) > 0:
                comparison_mismatches["gt_mapping"].append(case_id)

        if include_dynamic_prompt_audit:
            dynamic_audit = build_interpbench_case_dynamic_feature_audit(
                feature_bank_root=layout.root,
                case_id=case_id,
                device=dynamic_audit_device,
            )
            dynamic_pool_rows.extend(
                list(dynamic_audit.get("dynamic_pool_rows", []))
            )
            dynamic_pool_group_rows.extend(
                list(dynamic_audit.get("dynamic_pool_group_rows", []))
            )

    top_k_group_coverage = {
        str(top_k): {
            "groups_with_rank_at_least_k": int(sum(rank >= top_k for rank in full_ranks_all)),
            "groups_total": len(full_ranks_all),
            "cases_with_all_groups_rank_at_least_k": int(
                sum(
                    bool(case_row["top_k_coverage"][str(top_k)]["case_all_groups_rank_at_least_k"])
                    for case_row in case_rows
                )
            ),
            "mean_group_rank_fraction": (
                float(mean(min(rank, top_k) / top_k for rank in full_ranks_all))
                if full_ranks_all
                else 0.0
            ),
        }
        for top_k in top_ks
    }
    top_k_case_coverage = {
        str(top_k): {
            "covered_case_ids": [
                str(case_row["case_id"])
                for case_row in case_rows
                if bool(case_row["top_k_coverage"][str(top_k)]["case_all_groups_rank_at_least_k"])
            ],
            "uncovered_case_ids": [
                str(case_row["case_id"])
                for case_row in case_rows
                if not bool(case_row["top_k_coverage"][str(top_k)]["case_all_groups_rank_at_least_k"])
            ],
        }
        for top_k in top_ks
    }
    for coverage in top_k_case_coverage.values():
        coverage["covered_case_count"] = len(coverage["covered_case_ids"])
        coverage["uncovered_case_count"] = len(coverage["uncovered_case_ids"])
        coverage["total_case_count"] = coverage["covered_case_count"] + coverage["uncovered_case_count"]

    ground_truth_case_ids = [
        str(case_row["case_id"])
        for case_row in case_rows
        if int(case_row["num_ground_truth_edges"]) > 0
    ]

    dynamic_pool_exact_match_count = int(
        sum(bool(row["clean_inputs_match"]) and bool(row["corrupt_inputs_match"]) for row in dynamic_pool_rows)
    )
    dynamic_pool_clean_match_count = int(
        sum(bool(row["clean_inputs_match"]) for row in dynamic_pool_rows)
    )
    dynamic_pool_corrupt_match_count = int(
        sum(bool(row["corrupt_inputs_match"]) for row in dynamic_pool_rows)
    )
    dynamic_pool_group_source_clean_match_count = int(
        sum(bool(row["source_clean_matches_expected"]) for row in dynamic_pool_group_rows)
    )
    dynamic_pool_group_source_clean_applicable_count = int(
        sum(row["source_clean_matches_expected"] is not None for row in dynamic_pool_group_rows)
    )
    dynamic_pool_group_source_corrupt_match_count = int(
        sum(bool(row["source_corrupt_matches_expected"]) for row in dynamic_pool_group_rows)
    )
    dynamic_pool_group_source_corrupt_applicable_count = int(
        sum(row["source_corrupt_matches_expected"] is not None for row in dynamic_pool_group_rows)
    )
    dynamic_pool_group_dest_grad_match_count = int(
        sum(bool(row["dest_grad_matches_expected"]) for row in dynamic_pool_group_rows)
    )
    dynamic_pool_group_dest_grad_applicable_count = int(
        sum(row["dest_grad_matches_expected"] is not None for row in dynamic_pool_group_rows)
    )
    dynamic_pool_group_clean_ids_match_count = int(
        sum(bool(row["source_clean_token_ids_matches_expected"]) for row in dynamic_pool_group_rows)
    )
    dynamic_pool_group_clean_ids_applicable_count = int(
        sum(
            row["source_clean_token_ids_matches_expected"] is not None
            for row in dynamic_pool_group_rows
        )
    )
    dynamic_pool_group_corrupt_ids_match_count = int(
        sum(bool(row["source_corrupt_token_ids_matches_expected"]) for row in dynamic_pool_group_rows)
    )
    dynamic_pool_group_corrupt_ids_applicable_count = int(
        sum(
            row["source_corrupt_token_ids_matches_expected"] is not None
            for row in dynamic_pool_group_rows
        )
    )
    dynamic_pool_group_all_match_count = int(
        sum(
            all(
                bool(value)
                for value in (
                    row["source_clean_matches_expected"],
                    row["source_corrupt_matches_expected"],
                    row["dest_grad_matches_expected"],
                    row["source_clean_token_ids_matches_expected"],
                    row["source_corrupt_token_ids_matches_expected"],
                )
                if value is not None
            )
            for row in dynamic_pool_group_rows
        )
    )

    summary = {
        "n_available_feature_bank_cases": len(available_case_ids),
        "n_selected_cases": len(selected_case_ids),
        "selected_case_ids": selected_case_ids,
        "ground_truth_case_ids": ground_truth_case_ids,
        "structural_split": {
            "n_trainval_cases": len(split_manifest.trainval_case_ids),
            "n_test_cases": len(split_manifest.test_case_ids),
            "n_excluded_cases": len(split_manifest.excluded_case_ids),
            "test_case_ids": list(split_manifest.test_case_ids),
            "excluded_case_ids": list(split_manifest.excluded_case_ids),
            "fold_details": [
                {
                    "fold_index": int(fold.fold_index),
                    "train_case_ids": list(fold.train_case_ids),
                    "train_case_count": len(fold.train_case_ids),
                    "val_case_ids": list(fold.val_case_ids),
                    "val_case_count": len(fold.val_case_ids),
                    "train_group_ids": list(fold.train_group_ids),
                    "train_group_count": len(fold.train_group_ids),
                    "val_group_ids": list(fold.val_group_ids),
                    "val_group_count": len(fold.val_group_ids),
                    "diagnostics": dict(fold.diagnostics),
                }
                for fold in getattr(split_manifest, "folds", ())
            ],
        },
        "structural_role_counts": _counter_histogram(structural_role_counter),
        "source_counts": _counter_histogram(Counter(_case_source_label(case_id) for case_id in selected_case_ids)),
        "graph_and_feature_counts": {
            "n_node_rows": len(node_rows),
            "n_edge_rows": len(edge_rows),
            "n_group_rows": len(group_rows),
            "n_pool_rows": len(pool_rows),
            "n_pool_group_rows": len(pool_group_rows),
        },
        "node_type_histogram": _counter_histogram(node_type_counter),
        "source_state_kind_histogram": _counter_histogram(state_kind_counter),
        "source_dim_stats": _summarize_numeric(source_dims_all),
        "shared_dim_stats": _summarize_numeric(shared_dims_all),
        "dest_dim_stats": _summarize_numeric(dest_dims_all),
        "full_rank_stats": _summarize_numeric(full_ranks_all),
        "top_k_group_coverage": top_k_group_coverage,
        "top_k_case_coverage": top_k_case_coverage,
        "graph_comparison_mismatches": {
            "cached_vs_patchable_case_ids": comparison_mismatches["cached_vs_patchable"],
            "reference_vs_patchable_case_ids": comparison_mismatches["reference_vs_patchable"],
            "gt_mapping_case_ids": comparison_mismatches["gt_mapping"],
        },
    }
    if include_dynamic_prompt_audit:
        summary["dynamic_prompt_pool_equivalence"] = {
            "n_dynamic_pool_rows": len(dynamic_pool_rows),
            "n_dynamic_pool_group_rows": len(dynamic_pool_group_rows),
            "pools_with_matching_clean_inputs": dynamic_pool_clean_match_count,
            "pools_with_matching_corrupt_inputs": dynamic_pool_corrupt_match_count,
            "pools_with_exact_prompt_match": dynamic_pool_exact_match_count,
            "groups_with_applicable_source_clean_shape_check": dynamic_pool_group_source_clean_applicable_count,
            "groups_with_matching_source_clean_shape": dynamic_pool_group_source_clean_match_count,
            "groups_with_applicable_source_corrupt_shape_check": dynamic_pool_group_source_corrupt_applicable_count,
            "groups_with_matching_source_corrupt_shape": dynamic_pool_group_source_corrupt_match_count,
            "groups_with_applicable_dest_grad_shape_check": dynamic_pool_group_dest_grad_applicable_count,
            "groups_with_matching_dest_grad_shape": dynamic_pool_group_dest_grad_match_count,
            "groups_with_applicable_clean_token_ids_shape_check": dynamic_pool_group_clean_ids_applicable_count,
            "groups_with_matching_clean_token_ids_shape": dynamic_pool_group_clean_ids_match_count,
            "groups_with_applicable_corrupt_token_ids_shape_check": dynamic_pool_group_corrupt_ids_applicable_count,
            "groups_with_matching_corrupt_token_ids_shape": dynamic_pool_group_corrupt_ids_match_count,
        }
        summary["dynamic_prompt_pool_mismatch_counts"] = {
            "n_dynamic_pool_rows": len(dynamic_pool_rows),
            "n_dynamic_pool_group_rows": len(dynamic_pool_group_rows),
            "pools_with_clean_input_mismatch": len(dynamic_pool_rows) - dynamic_pool_clean_match_count,
            "pools_with_corrupt_input_mismatch": len(dynamic_pool_rows) - dynamic_pool_corrupt_match_count,
            "pools_with_any_prompt_mismatch": len(dynamic_pool_rows) - dynamic_pool_exact_match_count,
            "groups_with_source_clean_shape_mismatch": dynamic_pool_group_source_clean_applicable_count
            - dynamic_pool_group_source_clean_match_count,
            "groups_with_source_corrupt_shape_mismatch": dynamic_pool_group_source_corrupt_applicable_count
            - dynamic_pool_group_source_corrupt_match_count,
            "groups_with_dest_grad_shape_mismatch": dynamic_pool_group_dest_grad_applicable_count
            - dynamic_pool_group_dest_grad_match_count,
            "groups_with_clean_token_ids_shape_mismatch": dynamic_pool_group_clean_ids_applicable_count
            - dynamic_pool_group_clean_ids_match_count,
            "groups_with_corrupt_token_ids_shape_mismatch": dynamic_pool_group_corrupt_ids_applicable_count
            - dynamic_pool_group_corrupt_ids_match_count,
            "groups_with_any_shape_mismatch": len(dynamic_pool_group_rows)
            - dynamic_pool_group_all_match_count,
        }

    return {
        "summary": summary,
        "contract_reference": {
            "ours": _OUR_FEATURE_CONTRACT,
            "interpbench_upstream": _INTERPBENCH_UPSTREAM_CONTRACT,
        },
        "case_rows": case_rows,
        "node_rows": node_rows,
        "edge_rows": edge_rows,
        "group_rows": group_rows,
        "pool_rows": pool_rows,
        "pool_group_rows": pool_group_rows,
        "graph_comparison_rows": graph_comparison_rows,
        "dynamic_pool_rows": dynamic_pool_rows,
        "dynamic_pool_group_rows": dynamic_pool_group_rows,
        "structural_split_spec": split_spec,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            key_text = str(key)
            if key_text in seen:
                continue
            seen.add(key_text)
            fieldnames.append(key_text)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def write_interpbench_feature_graph_audit(
    payload: Mapping[str, object],
    *,
    output_dir: Path | None = None,
) -> Path:
    """Write one audit payload to disk."""
    resolved_output_dir = _latest_default_audit_output_dir() if output_dir is None else Path(output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = resolved_output_dir / "audit_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "summary": payload["summary"],
                "structural_split_spec": payload["structural_split_spec"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (resolved_output_dir / "contract_reference.json").write_text(
        json.dumps(payload["contract_reference"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(resolved_output_dir / "case_rows.csv", payload["case_rows"])
    _write_csv(resolved_output_dir / "node_rows.csv", payload["node_rows"])
    _write_csv(resolved_output_dir / "edge_rows.csv", payload["edge_rows"])
    _write_csv(resolved_output_dir / "group_rows.csv", payload["group_rows"])
    _write_csv(resolved_output_dir / "pool_rows.csv", payload["pool_rows"])
    _write_csv(resolved_output_dir / "pool_group_rows.csv", payload["pool_group_rows"])
    _write_csv(
        resolved_output_dir / "dynamic_pool_rows.csv",
        payload.get("dynamic_pool_rows", []),
    )
    _write_csv(
        resolved_output_dir / "dynamic_pool_group_rows.csv",
        payload.get("dynamic_pool_group_rows", []),
    )
    _write_csv(
        resolved_output_dir / "graph_comparison_rows.csv",
        payload["graph_comparison_rows"],
    )
    return resolved_output_dir


__all__ = [
    "analyze_ground_truth_edge_compatibility",
    "build_interpbench_case_dynamic_feature_audit",
    "build_interpbench_feature_graph_audit",
    "cached_raw_edge_to_reference_name",
    "write_interpbench_feature_graph_audit",
]
