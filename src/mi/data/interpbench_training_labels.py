"""Projecting InterpBench's ground-truth edges onto the factorized graph.

Benchmark labels name hooks; training needs them as edges of the auto-circuit
graph, and the two namings do not line up exactly.
Where an exact match fails, the mapping falls back to comparing normalized
names, which can pair edges the benchmark did not intend.

That approximation is why nothing here may be used to report results.
The official evaluator has its own exact path and does not import this module.
"""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

import torch

from mi.data.interpbench import InterpBenchTask
from mi.data.interpbench_case_adapter import interpbench_uses_last_seq_output

from auto_circuit.utils.graph_utils import patchable_model
from auto_circuit.utils.patchable_model import PatchableModel
from auto_circuit.types import Edge


def build_interpbench_training_label_graph(
    task: InterpBenchTask,
    factorized: bool = True,
    separate_qkv: bool = True,
    device: str = "cpu",
) -> Tuple[PatchableModel, Set[Edge]]:
    """Return the patchable graph and the edges its ground truth maps onto.

    Ground-truth edges that find no counterpart in the factorized graph are
    dropped, so the returned set can be smaller than the benchmark's.
    """
    model = task.model
    _configure_model_for_patchable_graph(
        model,
        factorized=factorized,
        separate_qkv=separate_qkv,
    )
    slice_output = (
        "last_seq"
        if interpbench_uses_last_seq_output(task.case_id)
        else "not_first_seq"
    )

    patch_model = patchable_model(
        model,
        factorized=factorized,
        slice_output=slice_output,
        seq_len=None,
        separate_qkv=separate_qkv,
        device=torch.device(device),
    )

    gt_edge_set = _map_interpbench_edges_to_auto_circuit(task.gt_edges, patch_model)

    return patch_model, gt_edge_set


def _set_model_cfg_flag(model: object, name: str, value: bool) -> None:
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        return
    setter = getattr(model, f"set_{name}", None)
    if callable(setter):
        setter(value)
        return
    setattr(cfg, name, value)


def _configure_model_for_patchable_graph(
    model: object,
    *,
    factorized: bool,
    separate_qkv: bool,
) -> None:
    """Turn on the hooks auto-circuit needs to see individual heads and MLPs."""
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        return

    _set_model_cfg_flag(model, "use_attn_result", True)
    if not factorized:
        return

    if separate_qkv:
        _set_model_cfg_flag(model, "use_split_qkv_input", True)
    else:
        _set_model_cfg_flag(model, "use_attn_in", True)
    if not getattr(cfg, "attn_only", False):
        _set_model_cfg_flag(model, "use_hook_mlp_in", True)
    if getattr(cfg, "n_key_value_heads", None) is not None:
        _set_model_cfg_flag(model, "ungroup_grouped_query_attention", True)


def _map_interpbench_edges_to_auto_circuit(
    interpbench_edges: List[Tuple[str, str]],
    patch_model: PatchableModel,
) -> Set[Edge]:
    """Match InterpBench hook-name edge pairs to auto-circuit edges.

    InterpBench names an edge by its two hooks, with an attention head in
    brackets: ``("blocks.1.attn.hook_result[2]", "blocks.1.hook_resid_post")``.
    Both embedding hooks fold onto ``blocks.0.hook_resid_pre``, which is where
    the factorized graph starts.

    Edges internal to one component -- an MLP's input to its own output, or an
    attention head's Q input to its own Q hook -- have no factorized
    counterpart and are dropped.
    Anything else that fails to match is dropped too, after a normalized-name
    retry.
    """
    matched_edges = set()

    # Keyed by (module name, head index).
    src_lookup = {}
    for src in patch_model.srcs:
        key = (src.module_name, src.head_idx)
        src_lookup[key] = src

    dest_lookup = {}
    for dest in patch_model.dests:
        key = (dest.module_name, dest.head_idx)
        dest_lookup[key] = dest

    edge_lookup = {}
    for edge in patch_model.edges:
        edge_lookup[(edge.src, edge.dest)] = edge

    for src_name, dst_name in interpbench_edges:
        src_module, src_head = parse_hook_name(src_name)
        dst_module, dst_head = parse_hook_name(dst_name)

        if is_internal_edge(src_module, dst_module):
            continue

        src_ac_module = map_to_auto_circuit_src(src_module)
        dst_ac_module = map_to_auto_circuit_dest(dst_module)

        if src_ac_module is None or dst_ac_module is None:
            continue

        src_node = _find_node_by_module(
            src_ac_module, src_head, src_lookup, patch_model.srcs
        )
        dst_node = _find_node_by_module(
            dst_ac_module, dst_head, dest_lookup, patch_model.dests
        )

        if src_node is not None and dst_node is not None:
            edge = edge_lookup.get((src_node, dst_node))
            if edge is not None:
                matched_edges.add(edge)

    return matched_edges


def parse_hook_name(hook_name: str) -> Tuple[str, Optional[int]]:
    """Split a trailing ``[head]`` off a hook name, as in ``hook_result[2]``."""
    if "[" in hook_name and "]" in hook_name:
        bracket_start = hook_name.rindex("[")
        bracket_end = hook_name.rindex("]")
        head_idx = int(hook_name[bracket_start + 1 : bracket_end])
        module_name = hook_name[:bracket_start]
        return module_name, head_idx

    return hook_name, None


def is_internal_edge(src_module: str, dst_module: str) -> bool:
    """Whether both endpoints sit inside one component, which the graph elides.

    The factorized graph treats an MLP block or an attention head as a single
    node, so an edge from its input hook to its output hook has nothing to
    connect.
    """
    if "hook_mlp_in" in src_module and "hook_mlp_out" in dst_module:
        return True

    if "hook_q_input" in src_module and "attn.hook_q" in dst_module:
        return True
    if "hook_k_input" in src_module and "attn.hook_k" in dst_module:
        return True
    if "hook_v_input" in src_module and "attn.hook_v" in dst_module:
        return True

    return False


def map_to_auto_circuit_src(interpbench_module: str) -> Optional[str]:
    """Map a hook onto its auto-circuit source, or ``None`` if it is not one.

    ``attn.hook_result`` and ``hook_mlp_out`` are the writers, and
    ``hook_resid_pre`` is the graph's starting point, which both embedding
    hooks fold onto.
    Anything a component only reads from returns ``None``.
    """
    if interpbench_module in ("hook_embed", "hook_pos_embed"):
        return "blocks.0.hook_resid_pre"

    if "attn.hook_result" in interpbench_module:
        return interpbench_module

    if "hook_mlp_out" in interpbench_module:
        return interpbench_module

    if "hook_resid_pre" in interpbench_module:
        return interpbench_module

    return None


def map_to_auto_circuit_dest(interpbench_module: str) -> Optional[str]:
    """Map a hook onto its auto-circuit destination, or ``None`` if it is not one.

    The readers are the attention Q, K, and V inputs and the MLP input;
    ``hook_resid_post`` is the graph's end point.
    """
    if any(
        x in interpbench_module
        for x in [
            "hook_q_input",
            "hook_k_input",
            "hook_v_input",
            "hook_mlp_in",
            "hook_resid_post",
        ]
    ):
        return interpbench_module

    return None


def _find_node_by_module(
    module_name: str,
    head_idx: Optional[int],
    lookup: dict[tuple[str, Optional[int]], object],
    nodes,
) -> Optional[object]:
    """Look up one node, widening the search when the exact key misses.

    An exact ``(module, head)`` hit is preferred.
    Failing that, the head index is dropped, since not every node records one,
    and only then are names compared after normalization.
    """
    key = (module_name, head_idx)
    if key in lookup:
        return lookup[key]

    # Not every node records a head index.
    if head_idx is not None:
        key_no_head = (module_name, None)
        if key_no_head in lookup:
            return lookup[key_no_head]

    # Last resort: compare names after normalization.
    for node in nodes:
        if modules_match(module_name, node.module_name):
            if head_idx is None or node.head_idx is None or node.head_idx == head_idx:
                return node

    return None


def normalize_hook_name(name: str) -> str:
    """Fold the spellings that differ only in word order or case."""
    name = name.lower()
    name = name.replace("hook_attn_result", "attn.hook_result")
    return name


def modules_match(name1: str, name2: str) -> bool:
    """Whether two hook names name the same component.

    Substring containment counts as a match, so an unrelated pair of names
    where one happens to contain the other will be treated as equal.
    """
    n1 = normalize_hook_name(name1)
    n2 = normalize_hook_name(name2)

    if n1 == n2:
        return True

    if n1 in n2 or n2 in n1:
        return True

    return False


def describe_interpbench_behavior_metric(case_name: str, is_categorical: bool) -> str:
    """Return the feature-record label for an InterpBench behavior distance."""
    if "ioi" in case_name.lower():
        return "ioi_kl"
    return "kl" if is_categorical else "l2"
