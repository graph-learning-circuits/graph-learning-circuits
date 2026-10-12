"""Test that DirGNN forward passes move their inputs to the CUDA device of the model.

The grouped feature tensors may stay on the CPU, but the selected chunks must reach CUDA.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.line_graph import build_directed_line_graph
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.learned.backends.directed_graph_adapter import (
    DirGNNConfig,
    DirGNNLineGraphClassifier,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


def _assert_finite_cuda_gradient(parameter: torch.nn.Parameter) -> None:
    gradient = parameter.grad
    assert gradient is not None
    assert gradient.device.type == "cuda"
    assert torch.isfinite(gradient).all()


def _raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0], dtype=torch.float32),
        node_names=("src", "dst"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="src",
                dst_name="dst",
                src_module_name="hook_embed",
                dst_module_name="blocks.0.hook_resid_post",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2, dtype=torch.float32),
                read_matrix=torch.eye(2, dtype=torch.float32),
            ),
        ),
        num_nodes=2,
        num_edges=1,
    )


def _two_edge_raw_graph(*, composed: bool) -> RawGraphArtifact:
    edge_index = torch.tensor(
        [[0, 1], [1, 2]] if composed else [[0, 2], [1, 3]],
        dtype=torch.long,
    )
    node_count = 3 if composed else 4
    records = tuple(
        RawGraphEdgeRecord(
            edge_idx=edge,
            src_idx=int(edge_index[0, edge]),
            dst_idx=int(edge_index[1, edge]),
            src_name=f"n{int(edge_index[0, edge])}",
            dst_name=f"n{int(edge_index[1, edge])}",
            src_module_name=f"n{int(edge_index[0, edge])}",
            dst_module_name=f"n{int(edge_index[1, edge])}",
            src_head_idx=None,
            dst_head_idx=None,
            write_matrix=torch.eye(2, dtype=torch.float32),
            read_matrix=torch.eye(2, dtype=torch.float32),
        )
        for edge in range(2)
    )
    return RawGraphArtifact(
        edge_index=edge_index,
        ground_truth_mask=torch.tensor([1.0, 0.0], dtype=torch.float32),
        node_names=tuple(f"n{node}" for node in range(node_count)),
        edge_records=records,
        num_nodes=node_count,
        num_edges=2,
    )


def _context_pool() -> SimpleNamespace:
    """Return a context pool whose line graph has no edges."""
    raw_graph = _two_edge_raw_graph(composed=False)
    return SimpleNamespace(
        raw_graph=raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        context_features=torch.randn(1, 2, 4),
        position_mask=torch.ones(1, 1, dtype=torch.bool),
    )


def _context_pool_with_edges() -> SimpleNamespace:
    """Return a context pool with raw edges 0 to 1 and 1 to 2, which form one line graph edge."""

    raw_graph = _two_edge_raw_graph(composed=True)
    return SimpleNamespace(
        raw_graph=raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        context_features=torch.randn(1, 2, 4),
        position_mask=torch.ones(1, 1, dtype=torch.bool),
    )


def test_line_dirgnn_coerces_cpu_features_when_model_is_on_cuda(
    run_line_context_pool,
) -> None:
    prompt_pool = _context_pool()
    assert prompt_pool.context_features.device.type == "cpu"
    line_graph = build_directed_line_graph(prompt_pool.raw_graph)
    assert line_graph.edge_index.device.type == "cpu"

    model = DirGNNLineGraphClassifier(
        input_dim=4,
        config=DirGNNConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            dropout=0.0,
        ),
    ).to("cuda")

    logits, auxiliary_outputs = run_line_context_pool(model, prompt_pool)
    logits.sum().backward()

    assert logits.device.type == "cuda", (
        "DirGNNLineGraphClassifier output must be on CUDA"
    )
    assert tuple(logits.shape) == (2, 1)
    assert auxiliary_outputs == []
    _assert_finite_cuda_gradient(model.input_projection.weight)


def test_line_dirgnn_coerces_cpu_edge_index_with_edges_when_model_is_on_cuda(
    run_line_context_pool,
) -> None:
    prompt_pool = _context_pool_with_edges()
    line_graph = build_directed_line_graph(prompt_pool.raw_graph)
    assert line_graph.edge_index.shape[1] >= 1, (
        "The fixture must have at least one directed line graph edge."
    )
    assert prompt_pool.context_features.device.type == "cpu"
    assert line_graph.edge_index.device.type == "cpu"

    model = DirGNNLineGraphClassifier(
        input_dim=4,
        config=DirGNNConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            dropout=0.0,
        ),
    ).to("cuda")

    logits, auxiliary_outputs = run_line_context_pool(model, prompt_pool)
    logits.sum().backward()

    assert logits.device.type == "cuda", (
        "DirGNNLineGraphClassifier output must be on CUDA when edge_index is non-empty"
    )
    assert tuple(logits.shape) == (2, 1)
    assert auxiliary_outputs == []
    _assert_finite_cuda_gradient(model.layers[0].message_passing.conv_in.lin_rel.weight)


def test_dirgnn_smpnn_scaffolding_parameters_move_to_cuda() -> None:
    line_model = DirGNNLineGraphClassifier(
        input_dim=4,
        config=DirGNNConfig(
            hidden_channels=4, out_channels=1, num_layers=2, dropout=0.0
        ),
    ).to("cuda")
    for core in line_model.layers:
        assert core.alpha1.device.type == "cuda"
        assert core.alpha2.device.type == "cuda"
        assert core.norm2.weight.device.type == "cuda"
        assert core.ffn.weight.device.type == "cuda"
        assert core.message_passing.lin.weight.device.type == "cuda"
        assert core.message_passing.conv_in.lin_root is None
        assert core.message_passing.conv_out.lin_root is None
    assert line_model.final_norm.weight.device.type == "cuda"
