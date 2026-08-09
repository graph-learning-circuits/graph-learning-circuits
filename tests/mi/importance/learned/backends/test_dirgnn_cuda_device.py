"""The shared-core DirGNN classifiers — ``NeuronDirectedGraphClassifier``,
``DirGNNLineGraphClassifier``, and ``StructuralHeterographDirGNNClassifier`` — must move
their inputs to the model's device inside their own forward paths, rather than requiring
every caller to pre-move each tensor.

A caller that forgets one tensor gets a device-mismatch error at the first operator that
touches it, which surfaces deep in a training run rather than at the boundary.
The forward-path tests run the numerical path on ``cuda`` and assert that the output and
the graph tensors stay there; the remaining tests check placement after ``.to("cuda")``
alone.
Grouped state banks may sit on the host as streaming storage, but the selected chunks
must reach CUDA before feature construction.
"""

from __future__ import annotations

import pytest
import torch

from mi.data.feature_bank import FeatureBankPool
from mi.data.line_graph_feature_bank import DensePromptPool, NeuronPromptPool
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.neuron_graph import NeuronGraphArtifact, build_neuron_graph_artifact
from mi.graphs.structural_heterograph import build_structural_heterograph
from mi.graphs.edge_payload import EdgeShapeGroupPayload
from mi.graphs.line_graph import DirectedLineGraph
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.learned.backends.directed_graph_adapter import (
    DirGNNConfig,
    DirGNNLineGraphClassifier,
    StructuralHeterographDirGNNClassifier,
)
from mi.importance.learned.backends.neuron_graph_adapter import (
    NeuronDirectedGraphClassifier,
    NeuronDirectedGraphConfig,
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


# ---------------------------------------------------------------------------
# Shared toy graph fixtures (CPU tensors throughout)
# ---------------------------------------------------------------------------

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


def _neuron_prompt_pool(
    *,
    device: str | torch.device = "cpu",
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
) -> NeuronPromptPool:
    """Minimal neuron pool with CPU storage and active tensors on ``device``."""
    target = torch.device(device)
    raw_graph = _raw_graph()
    neuron_graph = build_neuron_graph_artifact(
        raw_graph,
        graph_connectivity=graph_connectivity,
        device=target,
    )

    def _role(values: list[float]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, 2)

    group_payload = EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([0], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0], dtype=torch.long),
        source_clean=_role([1.0, 2.0]),
        source_corrupt=_role([3.0, 4.0]),
        dest_grad=_role([5.0, 6.0]),
        position_mask=torch.ones(1, 1, dtype=torch.bool),
        source_grad=_role([7.0, 8.0]),
        dest_clean=_role([9.0, 10.0]),
        dest_corrupt=_role([11.0, 12.0]),
    )
    return NeuronPromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        raw_graph=raw_graph,
        neuron_graph=neuron_graph,
        edge_labels=torch.tensor([1.0], dtype=torch.float32, device=target),
        group_payloads=(group_payload,),
        position_mask=torch.ones(1, 1, dtype=torch.bool, device=target),
        clean_inputs=torch.tensor([[1, 2]], dtype=torch.long, device=target),
        corrupt_inputs=torch.tensor([[3, 4]], dtype=torch.long, device=target),
    )


def _dense_prompt_pool() -> DensePromptPool:
    """Zero line-digraph edges, so this pool never reaches the edge-message path.
    ``_dense_prompt_pool_with_edges`` is the one that covers it.
    """
    line_graph = DirectedLineGraph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        pivot_node_index=torch.empty(0, dtype=torch.long),
        num_nodes=2,
    )
    return DensePromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        line_graph=line_graph,
        dense_features=torch.randn(1, 2, 4),
        node_labels=torch.tensor([1.0, 0.0], dtype=torch.float32),
        original_edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        position_mask=torch.ones(1, 1, dtype=torch.bool),
        clean_inputs=torch.tensor([[1, 2]], dtype=torch.long),
        corrupt_inputs=torch.tensor([[3, 4]], dtype=torch.long),
    )


def _dense_prompt_pool_with_edges() -> DensePromptPool:
    """Three raw nodes and two directed edges, 0→1 and 1→2.

    Each raw edge becomes a line-digraph node, and the one line-digraph edge between them
    is the composition of 0→1 with 1→2 through pivot node 1.
    A non-empty ``edge_index`` is what puts ``GraphConv`` message passing, and the
    backend's edge-tensor coercion, on the executed path.
    """
    line_graph = DirectedLineGraph(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        pivot_node_index=torch.tensor([1], dtype=torch.long),
        num_nodes=2,
    )
    return DensePromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        line_graph=line_graph,
        dense_features=torch.randn(1, 2, 4),
        node_labels=torch.tensor([1.0, 0.0], dtype=torch.float32),
        original_edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        position_mask=torch.ones(1, 1, dtype=torch.bool),
        clean_inputs=torch.tensor([[1, 2]], dtype=torch.long),
        corrupt_inputs=torch.tensor([[3, 4]], dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "graph_connectivity",
    (GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES),
)
def test_neuron_dirgnn_runs_full_cuda_contract_without_per_edge_host_access(
    graph_connectivity: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt_pool = _neuron_prompt_pool(
        device="cuda",
        graph_connectivity=graph_connectivity,
    )
    assert prompt_pool.neuron_graph.neuron_edge_index.device.type == "cuda"
    assert prompt_pool.neuron_graph.neuron_edge_weight.device.type == "cuda"
    assert prompt_pool.position_mask.device.type == "cuda"
    assert prompt_pool.group_payloads[0].dest_grad.device.type == "cpu"

    def _reject_per_edge_host_access(*_args, **_kwargs):
        raise AssertionError("CUDA forward must use vectorized endpoint tensors.")

    monkeypatch.setattr(
        NeuronGraphArtifact,
        "source_neurons_for_edge",
        _reject_per_edge_host_access,
    )
    monkeypatch.setattr(
        NeuronGraphArtifact,
        "dest_neurons_for_edge",
        _reject_per_edge_host_access,
    )

    model = NeuronDirectedGraphClassifier(
        NeuronDirectedGraphConfig(
            hidden_channels=4,
            num_layers=1,
            max_contexts_per_batch=1,
            dropout=0.0,
        )
    ).to("cuda")

    logits, auxiliary_outputs = model.forward_prompt_pool(prompt_pool)
    logits.sum().backward()

    assert logits.device.type == "cuda", (
        "NeuronDirectedGraphClassifier output must be on CUDA"
    )
    assert tuple(logits.shape) == (1, 1)
    assert auxiliary_outputs == []
    _assert_finite_cuda_gradient(model.input_projection.weight)
    endpoint_parameters = tuple(model.endpoint_readout.parameters())
    pipeline_parameters = tuple(model.component_edge_pipeline.parameters())
    assert endpoint_parameters
    assert pipeline_parameters
    for parameter in (*endpoint_parameters, *pipeline_parameters):
        assert parameter.device.type == "cuda"
        _assert_finite_cuda_gradient(parameter)
    assert any(bool((parameter.grad != 0).any()) for parameter in endpoint_parameters)
    assert any(bool((parameter.grad != 0).any()) for parameter in pipeline_parameters)


def test_zero_component_edge_endpoint_and_shared_pipeline_stay_on_cuda() -> None:
    model = NeuronDirectedGraphClassifier(
        NeuronDirectedGraphConfig(
            hidden_channels=4,
            num_layers=1,
            max_contexts_per_batch=1,
            dropout=0.0,
        )
    ).to("cuda")
    hidden = torch.randn(2, 4, device="cuda", requires_grad=True)
    empty_ptr = torch.zeros(1, dtype=torch.long, device="cuda")
    empty_indices = torch.empty(0, dtype=torch.long, device="cuda")

    component_edge_hidden = model.endpoint_readout(
        hidden,
        source_ptr=empty_ptr,
        source_indices=empty_indices,
        destination_ptr=empty_ptr,
        destination_indices=empty_indices,
    )
    logits = model.component_edge_pipeline.score_singleton_prompt(
        component_edge_hidden
    )
    logits.sum().backward()

    assert tuple(component_edge_hidden.shape) == (0, 4)
    assert tuple(logits.shape) == (0, 1)
    assert component_edge_hidden.device.type == "cuda"
    assert logits.device.type == "cuda"
    assert logits.dtype == next(model.parameters()).dtype
    assert hidden.grad is not None
    assert hidden.grad.device.type == "cuda"
    for parameter in (
        *model.endpoint_readout.parameters(),
        *model.component_edge_pipeline.parameters(),
    ):
        assert parameter.device.type == "cuda"
        _assert_finite_cuda_gradient(parameter)


def test_line_dirgnn_coerces_cpu_features_when_model_is_on_cuda() -> None:
    prompt_pool = _dense_prompt_pool()
    assert prompt_pool.dense_features.device.type == "cpu"
    assert prompt_pool.line_graph.edge_index.device.type == "cpu"

    model = DirGNNLineGraphClassifier(
        input_dim=4,
        config=DirGNNConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            dropout=0.0,
        ),
    ).to("cuda")

    logits, auxiliary_outputs = model.forward_prompt_pool(prompt_pool)
    logits.sum().backward()

    assert logits.device.type == "cuda", (
        "DirGNNLineGraphClassifier output must be on CUDA"
    )
    assert tuple(logits.shape) == (2, 1)
    assert auxiliary_outputs == []
    _assert_finite_cuda_gradient(model.input_projection.weight)


def test_line_dirgnn_coerces_cpu_edge_index_with_edges_when_model_is_on_cuda() -> None:
    """The edgeless pool above never enters PyG's ``GraphConv`` neighbour path.
    One edge exercises it on both the forward and the reversed edge index.
    """
    prompt_pool = _dense_prompt_pool_with_edges()
    assert prompt_pool.line_graph.edge_index.shape[1] >= 1, (
        "fixture must have at least one line-digraph edge"
    )
    assert prompt_pool.dense_features.device.type == "cpu"
    assert prompt_pool.line_graph.edge_index.device.type == "cpu"

    model = DirGNNLineGraphClassifier(
        input_dim=4,
        config=DirGNNConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            dropout=0.0,
        ),
    ).to("cuda")

    logits, auxiliary_outputs = model.forward_prompt_pool(prompt_pool)
    logits.sum().backward()

    assert logits.device.type == "cuda", (
        "DirGNNLineGraphClassifier output must be on CUDA when edge_index is non-empty"
    )
    assert tuple(logits.shape) == (2, 1)
    assert auxiliary_outputs == []
    _assert_finite_cuda_gradient(
        model.layers[0].message_passing.conv_in.lin_rel.weight
    )


def test_structural_dirgnn_coerces_cpu_features_when_model_is_on_cuda() -> None:
    raw_graph = _raw_graph()
    structural_graph = build_structural_heterograph(raw_graph)
    assert structural_graph.edge_index.device.type == "cpu"
    assert all(
        relation_edges.device.type == "cpu"
        for relation_edges in structural_graph.relation_edge_indices
    )

    num_original = int(structural_graph.num_original_nodes)
    num_edge_nodes = int(structural_graph.num_edge_nodes)
    input_dim = 4

    node_features = torch.randn(1, 1, num_original, input_dim)
    edge_features = torch.randn(1, 1, num_edge_nodes, input_dim)
    position_mask = torch.ones(1, 1, dtype=torch.bool)

    assert node_features.device.type == "cpu"
    assert edge_features.device.type == "cpu"

    model = StructuralHeterographDirGNNClassifier(
        input_dim=input_dim,
        config=DirGNNConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            dropout=0.0,
        ),
    ).to("cuda")

    logits, auxiliary_outputs = model.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=position_mask,
    )
    logits.sum().backward()

    assert logits.device.type == "cuda", (
        "StructuralHeterographDirGNNClassifier output must be on CUDA"
    )
    assert tuple(logits.shape) == (num_edge_nodes, 1)
    assert auxiliary_outputs == []
    _assert_finite_cuda_gradient(model.input_projection.weight)


def test_structural_graph_moves_canonical_relation_partitions_to_cuda() -> None:
    structural_graph = build_structural_heterograph(_raw_graph())

    moved_structural_graph = structural_graph.to("cuda")

    assert moved_structural_graph.edge_index.device.type == "cuda"
    assert all(
        relation_edges.device.type == "cuda"
        for relation_edges in moved_structural_graph.relation_edge_indices
    )


def test_dirgnn_smpnn_scaffolding_parameters_move_to_cuda() -> None:
    """Every tensor the Pre-LN dual-residual block added has to be reachable by
    ``.to("cuda")``: the residual scalars ``alpha1`` and ``alpha2``, the second pre-norm
    ``norm2``, the feed-forward ``ffn``, and each classifier's stack-level ``final_norm``.

    Checking placement directly reports which one is on the wrong device, where a forward
    pass would only raise on the first operator to reach a mismatched pair.
    """
    line_model = DirGNNLineGraphClassifier(
        input_dim=4,
        config=DirGNNConfig(hidden_channels=4, out_channels=1, num_layers=2, dropout=0.0),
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

    structural_model = StructuralHeterographDirGNNClassifier(
        input_dim=4,
        config=DirGNNConfig(hidden_channels=4, out_channels=1, num_layers=2, dropout=0.0),
    ).to("cuda")
    for core in structural_model.layers:
        assert core.alpha1.device.type == "cuda"
        assert core.alpha2.device.type == "cuda"
        assert core.norm2.weight.device.type == "cuda"
        assert core.ffn.weight.device.type == "cuda"
        assert core.message_passing.root_linear.weight.device.type == "cuda"
        for relation_conv in core.message_passing.relation_convs:
            assert relation_conv.conv_in.lin_root is None
            assert relation_conv.conv_out.lin_root is None
    assert structural_model.final_norm.weight.device.type == "cuda"

    neuron_model = NeuronDirectedGraphClassifier(
        NeuronDirectedGraphConfig(
            hidden_channels=4,
            num_layers=2,
            max_contexts_per_batch=1,
            dropout=0.0,
        )
    ).to("cuda")
    for layer in neuron_model.layers:
        assert layer.core.alpha1.device.type == "cuda"
        assert layer.core.alpha2.device.type == "cuda"
        assert layer.core.norm2.weight.device.type == "cuda"
        assert layer.core.ffn.weight.device.type == "cuda"
        assert layer.core.message_passing.lin.weight.device.type == "cuda"
        assert layer.core.message_passing.conv_in.lin_root is None
        assert layer.core.message_passing.conv_out.lin_root is None
    assert neuron_model.final_norm.weight.device.type == "cuda"
