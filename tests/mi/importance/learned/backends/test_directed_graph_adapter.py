from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import DirGNNConv, GATConv, GCNConv, GraphConv, SAGEConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from mi.graphs.component_graph import build_component_graph
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.learned.backends.directed_graph_adapter import (
    DEFAULT_RESIDUAL_SCALE_INIT,
    DIRGNN_AGGREGATION,
    DIRGNN_CONVOLUTION_GAT,
    DIRGNN_CONVOLUTION_GCN,
    DIRGNN_CONVOLUTION_GRAPHCONV,
    DIRGNN_CONVOLUTION_SAGE,
    DIRGNN_DIRECTION_ALPHA,
    DIRGNN_GAT_ADD_SELF_LOOPS,
    DIRGNN_GAT_ATTENTION_DROPOUT,
    DIRGNN_GAT_CONCAT,
    DIRGNN_GAT_EDGE_DIM,
    DIRGNN_GAT_HEADS,
    DIRGNN_GAT_NEGATIVE_SLOPE,
    DIRGNN_GAT_RESIDUAL,
    DIRGNN_GCN_ADD_SELF_LOOPS,
    DIRGNN_GCN_CACHED,
    DIRGNN_GCN_FLOW,
    DIRGNN_GCN_IMPROVED,
    DIRGNN_NEIGHBOR_BIAS,
    DIRGNN_ROOT_BIAS,
    DIRGNN_SAGE_AGGREGATION,
    DIRGNN_SAGE_NORMALIZE,
    DIRGNN_SAGE_PROJECT,
    DIRGNN_SAGE_ROOT_WEIGHT,
    ComponentGraphDirGNNClassifier,
    DirectedGraphConvCore,
    DirGNNConfig,
    DirGNNLineGraphClassifier,
    _one_way_degree_normalization,
    _OneWayNormalizedGCNConv,
)


def _raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0], dtype=torch.float32),
        node_names=("input", "resid_post"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="input",
                dst_name="resid_post",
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


def _chain_raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0], dtype=torch.float32),
        node_names=("input", "blocks.0.h.0", "resid_post"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="input",
                dst_name="blocks.0.h.0",
                src_module_name="hook_embed",
                dst_module_name="blocks.0.attn.hook_result",
                src_head_idx=None,
                dst_head_idx=0,
                write_matrix=torch.eye(2, dtype=torch.float32),
                read_matrix=torch.eye(2, dtype=torch.float32),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=1,
                dst_idx=2,
                src_name="blocks.0.h.0",
                dst_name="resid_post",
                src_module_name="blocks.0.attn.hook_result",
                dst_module_name="blocks.0.hook_resid_post",
                src_head_idx=0,
                dst_head_idx=None,
                write_matrix=torch.eye(2, dtype=torch.float32),
                read_matrix=torch.eye(2, dtype=torch.float32),
            ),
        ),
        num_nodes=3,
        num_edges=2,
    )


def _disjoint_writer_reader_raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [2, 3]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0], dtype=torch.float32),
        node_names=("writer.0", "writer.1", "reader.0", "reader.1"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=2,
                src_name="writer.0",
                dst_name="reader.0",
                src_module_name="hook_embed",
                dst_module_name="blocks.0.attn.hook_q_input",
                src_head_idx=None,
                dst_head_idx=0,
                write_matrix=torch.eye(2, dtype=torch.float32),
                read_matrix=torch.eye(2, dtype=torch.float32),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=1,
                dst_idx=3,
                src_name="writer.1",
                dst_name="reader.1",
                src_module_name="blocks.0.attn.hook_result",
                dst_module_name="blocks.0.hook_mlp_in",
                src_head_idx=0,
                dst_head_idx=None,
                write_matrix=torch.eye(2, dtype=torch.float32),
                read_matrix=torch.eye(2, dtype=torch.float32),
            ),
        ),
        num_nodes=4,
        num_edges=2,
    )


def _set_identity_weight(linear: nn.Module) -> None:
    with torch.no_grad():
        linear.weight.copy_(torch.eye(*linear.weight.shape))
        if linear.bias is not None:
            linear.bias.zero_()


def test_line_dirgnn_uses_official_rootless_bias_free_graphconv() -> None:
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=5, num_layers=1, dropout=0.0),
    )
    operator = model.layers[0].message_passing

    assert isinstance(operator, DirGNNConv)
    assert operator.alpha == DIRGNN_DIRECTION_ALPHA == 0.5
    assert operator.root_weight
    assert (operator.lin.bias is not None) is DIRGNN_ROOT_BIAS
    for branch in (operator.conv_in, operator.conv_out):
        assert isinstance(branch, GraphConv)
        assert branch.aggr == DIRGNN_AGGREGATION == "add"
        assert (branch.lin_rel.bias is not None) is DIRGNN_NEIGHBOR_BIAS
        assert branch.lin_root is None
        assert not any(
            "lin_root" in name for name, _parameter in branch.named_parameters()
        )

    operator.reset_parameters()
    assert operator.conv_in.lin_root is None
    assert operator.conv_out.lin_root is None
    assert not any("lin_root" in key for key in operator.state_dict())


def test_line_dirgnn_gcn_uses_normalized_rootless_directed_branches() -> None:
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=5,
            num_layers=1,
            dropout=0.0,
            convolution=DIRGNN_CONVOLUTION_GCN,
        ),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(4, 5)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)

    assert isinstance(operator, DirGNNConv)
    assert operator.alpha == DIRGNN_DIRECTION_ALPHA
    assert operator.root_weight
    for branch in (operator.conv_in, operator.conv_out):
        assert isinstance(branch, GCNConv)
        # The branch computes its own coefficients, so the ``normalize`` flag
        # of ``GCNConv`` is off.
        assert isinstance(branch, _OneWayNormalizedGCNConv)
        assert not branch.normalize
        assert branch.add_self_loops is DIRGNN_GCN_ADD_SELF_LOOPS is False
        assert branch.cached is DIRGNN_GCN_CACHED is False
        assert branch.improved is DIRGNN_GCN_IMPROVED is False
        assert branch.flow == DIRGNN_GCN_FLOW == "source_to_target"
        assert branch.bias is None
    expected = (
        (1.0 - DIRGNN_DIRECTION_ALPHA) * operator.conv_in(hidden, edge_index)
        + DIRGNN_DIRECTION_ALPHA * operator.conv_out(hidden, edge_index.flip([0]))
        + operator.lin(hidden)
    )
    torch.testing.assert_close(operator(hidden, edge_index), expected)
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    torch.testing.assert_close(
        operator(hidden, empty_edges),
        operator.lin(hidden),
    )


@pytest.mark.parametrize(
    "convolution",
    (DIRGNN_CONVOLUTION_SAGE, DIRGNN_CONVOLUTION_GAT),
)
def test_line_dirgnn_sage_and_gat_use_fixed_rootless_branches(
    convolution: str,
) -> None:
    hidden_channels = 8
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=hidden_channels,
            num_layers=1,
            dropout=0.0,
            convolution=convolution,
        ),
    )
    operator = model.layers[0].message_passing

    assert isinstance(operator, DirGNNConv)
    assert operator.alpha == DIRGNN_DIRECTION_ALPHA
    assert operator.root_weight
    assert operator.lin.in_features == operator.lin.out_features == hidden_channels
    assert (operator.lin.bias is not None) is DIRGNN_ROOT_BIAS
    for branch in (operator.conv_in, operator.conv_out):
        if convolution == DIRGNN_CONVOLUTION_SAGE:
            assert isinstance(branch, SAGEConv)
            assert branch.aggr == DIRGNN_SAGE_AGGREGATION == "mean"
            assert branch.root_weight is DIRGNN_SAGE_ROOT_WEIGHT is False
            assert branch.project is DIRGNN_SAGE_PROJECT is False
            assert branch.normalize is DIRGNN_SAGE_NORMALIZE is False
            assert branch.lin_l.bias is None
            assert not hasattr(branch, "lin_r")
        else:
            assert isinstance(branch, GATConv)
            assert branch.heads == DIRGNN_GAT_HEADS == 4
            assert branch.concat is DIRGNN_GAT_CONCAT is True
            assert branch.out_channels == hidden_channels // DIRGNN_GAT_HEADS
            assert branch.add_self_loops is DIRGNN_GAT_ADD_SELF_LOOPS is False
            assert branch.dropout == DIRGNN_GAT_ATTENTION_DROPOUT == 0.0
            assert branch.edge_dim is DIRGNN_GAT_EDGE_DIM is None
            assert branch.bias is None
            assert branch.res is None
            assert DIRGNN_GAT_RESIDUAL is False
            assert branch.negative_slope == DIRGNN_GAT_NEGATIVE_SLOPE == 0.2
            assert branch.lin_edge is None


@pytest.mark.parametrize(
    "convolution",
    (DIRGNN_CONVOLUTION_SAGE, DIRGNN_CONVOLUTION_GAT),
)
@pytest.mark.parametrize("with_edges", (False, True))
def test_line_dirgnn_sage_and_gat_forward_backward_and_no_edge_root(
    convolution: str,
    with_edges: bool,
) -> None:
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=1,
            dropout=0.0,
            convolution=convolution,
        ),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(5, 8, requires_grad=True)
    edge_index = (
        torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        if with_edges
        else torch.empty((2, 0), dtype=torch.long)
    )

    output = operator(hidden, edge_index)

    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    if not with_edges:
        torch.testing.assert_close(output, operator.lin(hidden))
    output.square().sum().backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in operator.parameters()
    )
    if with_edges:
        assert any(
            parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
            for parameter in operator.conv_in.parameters()
        )
        assert any(
            parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
            for parameter in operator.conv_out.parameters()
        )


def test_line_dirgnn_gat_requires_hidden_width_divisible_by_head_count() -> None:
    with pytest.raises(ValueError, match="must be divisible by 4"):
        DirGNNLineGraphClassifier(
            input_dim=3,
            config=DirGNNConfig(
                hidden_channels=5,
                num_layers=1,
                dropout=0.0,
                convolution=DIRGNN_CONVOLUTION_GAT,
            ),
        )


@pytest.mark.parametrize(
    "convolution",
    (
        DIRGNN_CONVOLUTION_GRAPHCONV,
        DIRGNN_CONVOLUTION_GCN,
        DIRGNN_CONVOLUTION_SAGE,
        DIRGNN_CONVOLUTION_GAT,
    ),
)
def test_component_graph_dirgnn_late_ordered_readout_forward_backward(
    convolution: str,
) -> None:
    torch.manual_seed(0)
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
            convolution=convolution,
        ),
    )
    node_features = torch.randn(3, 3, requires_grad=True)
    component_edge_index = _chain_raw_graph().edge_index

    logits, auxiliary_outputs = model(
        node_features,
        component_edge_index,
        component_edge_index,
    )

    assert auxiliary_outputs == []
    assert logits.shape == (2, 1)
    assert torch.isfinite(logits).all()
    logits.square().sum().backward()
    assert node_features.grad is not None
    assert torch.isfinite(node_features.grad).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_component_graph_dirgnn_readout_receives_ordered_source_destination_states() -> (
    None
):
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=4,
            num_layers=1,
            dropout=0.0,
        ),
    )
    hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    component_edge_index = torch.tensor([[1, 0], [2, 1]], dtype=torch.long)
    captured: list[torch.Tensor] = []
    handle = model.component_edge_readout.mlp[0].register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach().clone())
    )

    model.read_component_edges(hidden, component_edge_index)
    handle.remove()

    assert len(captured) == 1
    torch.testing.assert_close(
        captured[0],
        torch.cat((hidden[[1, 0]], hidden[[2, 1]]), dim=-1),
    )


def test_component_graph_dirgnn_accepts_the_fully_connected_control() -> None:
    model = ComponentGraphDirGNNClassifier(input_dim=4)
    node_features = torch.zeros((1, 3, 4))
    message_edge_index = torch.tensor(
        [[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]],
        dtype=torch.long,
    )
    component_edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

    logits, auxiliary_outputs = model.encode_component_prompt_pool_context_batch(
        node_features,
        message_edge_index=message_edge_index,
        component_edge_index=component_edge_index,
        graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    )

    assert logits.shape == (1, 2, model.config.hidden_channels)
    assert auxiliary_outputs == []


@pytest.mark.parametrize(
    "convolution",
    (
        DIRGNN_CONVOLUTION_GRAPHCONV,
        DIRGNN_CONVOLUTION_GCN,
        DIRGNN_CONVOLUTION_SAGE,
        DIRGNN_CONVOLUTION_GAT,
    ),
)
def test_component_graph_dirgnn_no_edges_retains_endpoint_only_predictions(
    convolution: str,
) -> None:
    """Without graph edges, component features affect only their incident edge predictions."""
    torch.manual_seed(0)
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
            convolution=convolution,
        ),
    ).eval()
    node_features = torch.randn(3, 3)
    component_edge_index = _chain_raw_graph().edge_index
    no_message_edges = torch.empty((2, 0), dtype=torch.long)

    with torch.no_grad():
        reference_logits, _ = model(
            node_features,
            no_message_edges,
            component_edge_index,
        )
        changed_features = node_features.clone()
        changed_features[2, 0].add_(10.0)
        changed_logits, _ = model(
            changed_features,
            no_message_edges,
            component_edge_index,
        )

    torch.testing.assert_close(changed_logits[0], reference_logits[0])
    assert not torch.allclose(changed_logits[1], reference_logits[1])


def test_component_graph_dirgnn_is_equivariant_to_node_and_edge_relabeling() -> None:
    torch.manual_seed(0)
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
        ),
    ).eval()
    edge_index = _chain_raw_graph().edge_index
    node_features = torch.randn(3, 3, requires_grad=True)
    cotangent = torch.tensor([[0.25], [-1.5]])

    logits, _ = model(node_features, edge_index, edge_index)
    (logits * cotangent).sum().backward()
    input_gradient = node_features.grad.detach().clone()
    parameter_gradients = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }

    model.zero_grad(set_to_none=True)
    old_to_new = torch.tensor([1, 2, 0], dtype=torch.long)
    edge_order = torch.tensor([1, 0], dtype=torch.long)
    transported_features = torch.empty_like(node_features.detach())
    transported_features[old_to_new] = node_features.detach()
    transported_features.requires_grad_(True)
    transported_message_edges = old_to_new[edge_index]
    transported_component_edges = transported_message_edges.index_select(
        1,
        edge_order,
    )
    transported_logits, _ = model(
        transported_features,
        transported_message_edges,
        transported_component_edges,
    )
    (transported_logits * cotangent.index_select(0, edge_order)).sum().backward()

    torch.testing.assert_close(
        transported_logits,
        logits.detach().index_select(0, edge_order),
    )
    torch.testing.assert_close(
        transported_features.grad.index_select(0, old_to_new),
        input_gradient,
    )
    for name, parameter in model.named_parameters():
        expected = parameter_gradients[name]
        if expected is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, expected)


def test_component_graph_gcn_transports_neighbors_on_raw_writer_reader_edges() -> None:
    """Check that one-way GCN messages and gradients reach neighboring components."""
    torch.manual_seed(0)
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=1,
            dropout=0.0,
            convolution=DIRGNN_CONVOLUTION_GCN,
        ),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(4, 8, requires_grad=True)
    edge_index = _disjoint_writer_reader_raw_graph().edge_index
    writers, readers = edge_index[0], edge_index[1]

    incoming = operator.conv_in(hidden, edge_index)
    outgoing = operator.conv_out(hidden, edge_index.flip([0]))

    # Every reader receives a message from its writer, and every writer receives
    # one from its reader through the reversed edges. The other rows stay zero.
    assert torch.count_nonzero(incoming[readers]) == incoming[readers].numel()
    assert torch.count_nonzero(outgoing[writers]) == outgoing[writers].numel()
    torch.testing.assert_close(incoming[writers], torch.zeros_like(incoming[writers]))
    torch.testing.assert_close(outgoing[readers], torch.zeros_like(outgoing[readers]))
    neighbor_update = (1.0 - operator.alpha) * incoming + operator.alpha * outgoing
    input_gradient = torch.autograd.grad(neighbor_update.square().sum(), hidden)[0]
    assert torch.count_nonzero(input_gradient) > 0
    assert torch.isfinite(input_gradient).all()


def test_line_dirgnn_no_edges_is_exactly_the_one_shared_root() -> None:
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=5, num_layers=1, dropout=0.0),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(4, 5)
    edge_index = torch.empty((2, 0), dtype=torch.long)

    torch.testing.assert_close(operator(hidden, edge_index), operator.lin(hidden))


@pytest.mark.parametrize("direction_alpha", [0.0, 0.5, 1.0])
def test_line_dirgnn_directional_mixing_equation(direction_alpha: float) -> None:
    model = DirGNNLineGraphClassifier(
        input_dim=2,
        config=DirGNNConfig(hidden_channels=2, num_layers=1, dropout=0.0),
    )
    operator = model.layers[0].message_passing
    _set_identity_weight(operator.conv_in.lin_rel)
    _set_identity_weight(operator.conv_out.lin_rel)
    with torch.no_grad():
        operator.lin.weight.zero_()
        operator.lin.bias.zero_()
    operator.alpha = direction_alpha
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    edge_index = torch.tensor([[0], [1]], dtype=torch.long)

    expected = torch.stack(
        (
            direction_alpha * hidden[1],
            (1.0 - direction_alpha) * hidden[0],
        )
    )
    torch.testing.assert_close(operator(hidden, edge_index), expected)


def test_one_way_degree_normalization_matches_pyg_on_an_undirected_relation() -> None:
    undirected_edges = torch.tensor(
        [[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]],
        dtype=torch.long,
    )

    _, expected = gcn_norm(
        undirected_edges,
        None,
        3,
        DIRGNN_GCN_IMPROVED,
        DIRGNN_GCN_ADD_SELF_LOOPS,
        DIRGNN_GCN_FLOW,
        torch.float32,
    )
    torch.testing.assert_close(
        _one_way_degree_normalization(
            undirected_edges,
            num_nodes=3,
            dtype=torch.float32,
            flow=DIRGNN_GCN_FLOW,
            edge_weight=None,
        ),
        expected,
    )


def test_one_way_degree_normalization_is_positive_and_finite_on_one_way_edges() -> None:
    one_way_edges = torch.tensor([[0, 0, 1], [2, 3, 3]], dtype=torch.long)

    normalization = _one_way_degree_normalization(
        one_way_edges,
        num_nodes=4,
        dtype=torch.float32,
        flow=DIRGNN_GCN_FLOW,
        edge_weight=None,
    )

    # d_out(0)=2, d_out(1)=1, d_in(2)=1, d_in(3)=2.
    torch.testing.assert_close(
        normalization,
        torch.tensor([2.0**-0.5, 0.5, 2.0**-0.5], dtype=torch.float32),
    )
    assert torch.isfinite(normalization).all()
    assert (normalization > 0).all()


def test_one_way_degree_normalization_keeps_signed_weights_out_of_the_degree() -> None:
    edges = torch.tensor([[0, 1], [2, 2]], dtype=torch.long)
    signed_weights = torch.tensor([1.5, -1.5], dtype=torch.float32)

    normalization = _one_way_degree_normalization(
        edges,
        num_nodes=3,
        dtype=torch.float32,
        flow=DIRGNN_GCN_FLOW,
        edge_weight=signed_weights,
    )

    # Both sources have out-degree 1 and the shared target has in-degree 2, so a
    # weighted degree would have summed to exactly zero and normalized to inf.
    torch.testing.assert_close(
        normalization,
        signed_weights * (2.0**-0.5),
    )
    assert torch.isfinite(normalization).all()


def test_dirgnn_config_rejects_unknown_convolution() -> None:
    with pytest.raises(ValueError, match="Unsupported DirGNN convolution"):
        DirGNNConfig(convolution="graphsage")


_COMPONENT_DIRGNN_CONVOLUTIONS = (
    DIRGNN_CONVOLUTION_GRAPHCONV,
    DIRGNN_CONVOLUTION_GCN,
    DIRGNN_CONVOLUTION_SAGE,
    DIRGNN_CONVOLUTION_GAT,
)


@pytest.mark.parametrize("convolution", _COMPONENT_DIRGNN_CONVOLUTIONS)
def test_component_graph_evaluation_budget_preserves_order_and_context_isolation(
    convolution: str,
) -> None:
    torch.manual_seed(0)
    edge_index = _chain_raw_graph().edge_index
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
            max_context_edges_per_batch=1,
            convolution=convolution,
        ),
    ).eval()
    context_features = torch.randn(3, 3, 3)

    with torch.no_grad():
        serial_hidden, serial_auxiliary = (
            model.encode_component_prompt_pool_context_batch(
                context_features,
                message_edge_index=edge_index,
                component_edge_index=edge_index,
            )
        )
        model.configure_evaluation_context_edge_budget(1_000)
        assert model.prompt_pool_context_chunk_size(
            num_contexts=int(context_features.shape[0]),
            num_nodes=int(context_features.shape[1]),
            edge_index=edge_index,
        ) == int(context_features.shape[0])
        batched_hidden, batched_auxiliary = (
            model.encode_component_prompt_pool_context_batch(
                context_features,
                message_edge_index=edge_index,
                component_edge_index=edge_index,
            )
        )
        changed_features = context_features.clone()
        changed_features[1].add_(100.0)
        changed_hidden, _ = model.encode_component_prompt_pool_context_batch(
            changed_features,
            message_edge_index=edge_index,
            component_edge_index=edge_index,
        )

    assert serial_auxiliary == batched_auxiliary == []
    torch.testing.assert_close(batched_hidden, serial_hidden)
    torch.testing.assert_close(changed_hidden[0], batched_hidden[0])
    torch.testing.assert_close(changed_hidden[2], batched_hidden[2])
    assert not torch.allclose(changed_hidden[1], batched_hidden[1])


def _two_node_context_pool() -> SimpleNamespace:
    """Return a pool with three valid contexts over one line graph edge.

    ``position_mask`` masks the second position of the second batch row.
    """
    generator = torch.Generator().manual_seed(17)
    raw_graph = _chain_raw_graph()
    return SimpleNamespace(
        raw_graph=raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        context_features=torch.randn(
            (2, 2, 2, 8), generator=generator, dtype=torch.float32
        ),
        position_mask=torch.tensor([[True, True], [True, False]]),
    )


@pytest.mark.parametrize("convolution", _COMPONENT_DIRGNN_CONVOLUTIONS)
def test_line_evaluation_context_budget_preserves_ordered_logits(
    run_line_context_pool,
    convolution: str,
) -> None:
    torch.manual_seed(0)
    pool = _two_node_context_pool()
    model = DirGNNLineGraphClassifier(
        input_dim=8,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
            max_context_edges_per_batch=1,
            convolution=convolution,
        ),
    ).eval()

    with torch.no_grad():
        serial_logits, serial_auxiliary = run_line_context_pool(model, pool)
        model.configure_evaluation_context_edge_budget(64)
        batched_logits, batched_auxiliary = run_line_context_pool(model, pool)

    assert serial_auxiliary == batched_auxiliary == []
    torch.testing.assert_close(batched_logits, serial_logits)


def test_evaluation_context_budget_disconnected_batches_do_not_leak() -> None:
    torch.manual_seed(0)
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    line_model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
            max_context_edges_per_batch=1,
        ),
    ).eval()
    line_model.configure_evaluation_context_edge_budget(1_000)
    line_features = torch.randn(3, 3, 3)

    with torch.no_grad():
        line_reference, _ = line_model._encode_graph_context_batch(
            line_features,
            edge_index,
        )
        changed_line_features = line_features.clone()
        changed_line_features[1].add_(100.0)
        line_changed, _ = line_model._encode_graph_context_batch(
            changed_line_features,
            edge_index,
        )

    for context_index in (0, 2):
        torch.testing.assert_close(
            line_changed[context_index],
            line_reference[context_index],
        )
    assert not torch.allclose(line_changed[1], line_reference[1])


def test_evaluation_context_budget_requires_eval_mode_and_no_grad() -> None:
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=1,
            dropout=0.0,
            max_context_edges_per_batch=1,
        ),
    )
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    model.configure_evaluation_context_edge_budget(100)

    model.eval()
    with torch.enable_grad():
        assert (
            model.prompt_pool_context_chunk_size(
                num_contexts=3,
                num_nodes=3,
                edge_index=edge_index,
            )
            == 1
        )
    model.train()
    with torch.no_grad():
        assert (
            model.prompt_pool_context_chunk_size(
                num_contexts=3,
                num_nodes=3,
                edge_index=edge_index,
            )
            == 1
        )
    model.eval()
    with torch.no_grad():
        assert (
            model.prompt_pool_context_chunk_size(
                num_contexts=3,
                num_nodes=3,
                edge_index=edge_index,
            )
            == 3
        )


def test_evaluation_context_budget_is_not_serialized_and_rejects_invalid_values() -> (
    None
):
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=1,
            dropout=0.0,
            max_context_edges_per_batch=1,
        ),
    )
    config_before = asdict(model.config)
    state_before = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }

    with pytest.raises(TypeError, match="not a boolean"):
        model.configure_evaluation_context_edge_budget(True)
    for invalid in (0, -1):
        with pytest.raises(ValueError, match="must be positive"):
            model.configure_evaluation_context_edge_budget(invalid)
    model.configure_evaluation_context_edge_budget(100)

    assert asdict(model.config) == config_before
    assert set(model.state_dict()) == set(state_before)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state_before[key], rtol=0.0, atol=0.0)
    assert all("evaluation" not in key for key in model.state_dict())


# The tests below check the SMPNN block, which uses pre-normalization and two
# residual connections (arXiv:2411.00835, Section 3.1).


class _RecordingMessagePassing(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received: torch.Tensor | None = None

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        self.received = hidden
        return torch.zeros_like(hidden)


def test_directed_graph_conv_core_is_identity_at_zero_residual_scale() -> None:
    # With alpha1 == alpha2 == 0, the block returns its input for any messages.
    torch.manual_seed(0)
    core = DirectedGraphConvCore(
        hidden_channels=6,
        message_passing=nn.Linear(6, 6),
        dropout=0.0,
        residual_scale_init=0.0,
    ).double()
    hidden = torch.randn(5, 6, dtype=torch.float64)

    out = core(hidden)

    torch.testing.assert_close(out, hidden, rtol=0.0, atol=0.0)
    assert out.dtype == hidden.dtype
    assert out.device == hidden.device


def test_directed_graph_conv_core_default_residual_scale_is_learnable_scalar() -> None:
    core = DirectedGraphConvCore(
        hidden_channels=4,
        message_passing=nn.Identity(),
        dropout=0.0,
    )

    for alpha in (core.alpha1, core.alpha2):
        assert isinstance(alpha, nn.Parameter)
        assert alpha.requires_grad
        assert alpha.numel() == 1
        torch.testing.assert_close(alpha.detach(), torch.tensor(0.1))


def test_directed_graph_conv_core_contribution_scales_linearly_in_residual_scale() -> (
    None
):
    # Without the feed-forward sublayer, the residual change scales linearly with alpha1.
    torch.manual_seed(0)
    core = DirectedGraphConvCore(
        hidden_channels=4,
        message_passing=nn.Identity(),
        dropout=0.0,
    )
    core.eval()
    hidden = torch.randn(6, 4)

    def _run(scale: float) -> torch.Tensor:
        with torch.no_grad():
            core.alpha1.fill_(float(scale))
            core.alpha2.fill_(0.0)
        return core(hidden)

    baseline = _run(0.0)
    torch.testing.assert_close(baseline, hidden)
    delta_1 = _run(0.1) - baseline
    delta_2 = _run(0.2) - baseline

    assert not torch.allclose(delta_1, torch.zeros_like(delta_1))
    torch.testing.assert_close(delta_2, 2.0 * delta_1)


def test_directed_graph_conv_core_aggregates_over_prenorm_features() -> None:
    # The operator receives ``norm1(hidden)``. The block applies no normalization
    # after the residual addition, so a large input keeps its scale in the output.
    torch.manual_seed(0)
    message_passing = _RecordingMessagePassing()
    core = DirectedGraphConvCore(
        hidden_channels=4,
        message_passing=message_passing,
        dropout=0.0,
    )
    core.eval()
    assert hasattr(core, "norm1") and hasattr(core, "norm2")
    hidden = torch.randn(6, 4) * 100.0
    out = core(hidden)

    assert message_passing.received is not None
    torch.testing.assert_close(message_passing.received, core.norm1(hidden))
    assert out.abs().max() > 10.0


def test_directed_graph_conv_core_ffn_is_square() -> None:
    core = DirectedGraphConvCore(
        hidden_channels=7,
        message_passing=nn.Identity(),
        dropout=0.0,
    )

    assert isinstance(core.ffn, nn.Linear)
    assert core.ffn.in_features == core.ffn.out_features == 7


def test_directed_graph_conv_core_uses_silu_not_gelu() -> None:
    # Reconstruct the forward with SiLU, then check that GELU gives a different result.
    torch.manual_seed(0)
    core = DirectedGraphConvCore(
        hidden_channels=4,
        message_passing=nn.Identity(),
        dropout=0.0,
    )
    core.eval()
    hidden = torch.randn(5, 4)

    out = core(hidden)

    normalized = core.norm1(hidden)
    update = core.message_passing(normalized)

    def _reconstruct(activation) -> torch.Tensor:
        message_passing = hidden + core.alpha1 * activation(update)
        feed_forward_input = core.norm2(message_passing)
        return message_passing + core.alpha2 * activation(core.ffn(feed_forward_input))

    torch.testing.assert_close(out, _reconstruct(F.silu))
    assert not torch.allclose(out, _reconstruct(F.gelu))


def test_directed_graph_conv_core_validates_operator_and_update_shape() -> None:
    with pytest.raises(TypeError, match="message_passing"):
        DirectedGraphConvCore(
            hidden_channels=4,
            message_passing=object(),
            dropout=0.0,
        )
    core = DirectedGraphConvCore(
        hidden_channels=4,
        message_passing=nn.Linear(4, 5),
        dropout=0.0,
    )
    hidden = torch.randn(3, 4)

    with pytest.raises(ValueError, match="update shape mismatch"):
        core(hidden)


def test_dirgnn_config_residual_scale_init_reaches_cores() -> None:
    assert DirGNNConfig().residual_scale_init == DEFAULT_RESIDUAL_SCALE_INIT
    assert DEFAULT_RESIDUAL_SCALE_INIT == pytest.approx(0.1)

    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=4,
            num_layers=2,
            dropout=0.0,
            residual_scale_init=0.3,
        ),
    )

    for core in model.layers:
        torch.testing.assert_close(core.alpha1.detach(), torch.tensor(0.3))
        torch.testing.assert_close(core.alpha2.detach(), torch.tensor(0.3))


def test_dirgnn_classifiers_route_through_upgraded_shared_core() -> None:
    line_model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=5, num_layers=2, dropout=0.0),
    )
    assert isinstance(line_model.final_norm, nn.LayerNorm)
    assert len(line_model.layers) == 2
    for core in line_model.layers:
        assert isinstance(core, DirectedGraphConvCore)
        assert isinstance(core.ffn, nn.Linear)
        assert isinstance(core.norm1, nn.LayerNorm)
        assert isinstance(core.norm2, nn.LayerNorm)
        assert core.alpha1.numel() == 1 and core.alpha2.numel() == 1


def test_line_dirgnn_applies_final_norm_before_readout() -> None:
    torch.manual_seed(0)
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=6, out_channels=1, num_layers=2, dropout=0.0
        ),
    )
    model.eval()
    captured: dict[str, torch.Tensor] = {}

    def _hook(_module, inputs, output) -> None:
        captured["input"] = inputs[0]
        captured["output"] = output

    handle = model.final_norm.register_forward_hook(_hook)
    node_features = torch.randn(4, 3) * 50.0
    edge_index = torch.empty((2, 0), dtype=torch.long)

    hidden, _ = model._encode_graph_slice(node_features, edge_index)
    handle.remove()

    # The readout consumes the final_norm output, applied after the layer loop.
    torch.testing.assert_close(hidden, captured["output"])
    # final_norm changes its input, because the residual stream is not normalized.
    assert not torch.allclose(captured["input"], captured["output"])
    # LayerNorm bounds the readout stream even though the residual stream was large.
    assert hidden.abs().max() < 10.0


def _chunk_sizes_in_both_modes(model, **kwargs: object) -> tuple[int, int]:
    """Return the chunk size one model picks while training and evaluating."""
    model.train()
    with torch.enable_grad():
        training = int(model.prompt_pool_context_chunk_size(**kwargs))
    model.eval()
    with torch.no_grad():
        evaluation = int(model.prompt_pool_context_chunk_size(**kwargs))
    return training, evaluation


@pytest.mark.parametrize(
    "graph_connectivity",
    [GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES],
)
def test_zero_edge_budget_batches_every_context_in_both_modes(
    graph_connectivity: str,
) -> None:
    # A limit of zero keeps all contexts in one batch during training and evaluation.

    component_graph = build_component_graph(
        _chain_raw_graph(),
        graph_connectivity=graph_connectivity,
    )
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=1,
            dropout=0.0,
            max_context_edges_per_batch=0,
        ),
    )

    training, evaluation = _chunk_sizes_in_both_modes(
        model,
        num_contexts=4096,
        num_nodes=int(component_graph.raw_graph.num_nodes),
        edge_index=component_graph.message_edge_index,
    )

    assert training == evaluation == 4096


def test_positive_edge_budget_binds_identically_in_both_modes() -> None:
    component_graph = build_component_graph(
        _chain_raw_graph(),
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )
    message_edges = int(component_graph.message_edge_index.shape[1])
    assert message_edges > 0
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=1,
            dropout=0.0,
            max_context_edges_per_batch=4 * message_edges,
        ),
    )

    training, evaluation = _chunk_sizes_in_both_modes(
        model,
        num_contexts=4096,
        num_nodes=int(component_graph.raw_graph.num_nodes),
        edge_index=component_graph.message_edge_index,
    )

    assert training == evaluation == 4
