from __future__ import annotations

from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import DirGNNConv, GATConv, GCNConv, GraphConv, SAGEConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from mi.data.feature_bank import FeatureBankPool
from mi.data.line_graph_feature_bank import DensePromptPool
from mi.graphs.connectivity_controls import GRAPH_CONNECTIVITY_NO_EDGES
from mi.graphs.line_graph import DirectedLineGraph
from mi.graphs.structural_heterograph import (
    RELATION_SOURCE_INCIDENCE,
    RELATION_TARGET_INCIDENCE,
    build_structural_heterograph,
)
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.learned.backends.directed_graph_adapter import (
    ComponentGraphDirGNNClassifier,
    DEFAULT_RESIDUAL_SCALE_INIT,
    DIRGNN_AGGREGATION,
    DIRGNN_CONVOLUTION_GRAPHCONV,
    DIRGNN_CONVOLUTION_GAT,
    DIRGNN_CONVOLUTION_GCN,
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
    DirGNNConfig,
    DirGNNLineGraphClassifier,
    DirectedGraphConvCore,
    RelationAwareDirGNNConv,
    StructuralHeterographDirGNNClassifier,
    WeightedDirGNNConv,
    _OneWayNormalizedGCNConv,
    _one_way_degree_normalization,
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
        assert not any("lin_root" in name for name, _parameter in branch.named_parameters())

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
        # The branch normalizes; it supplies the coefficient itself instead of
        # PyG's ``gcn_norm``, which is why the inherited flag is off.
        assert isinstance(branch, _OneWayNormalizedGCNConv)
        assert not branch.normalize
        assert branch.add_self_loops is DIRGNN_GCN_ADD_SELF_LOOPS is False
        assert branch.cached is DIRGNN_GCN_CACHED is False
        assert branch.improved is DIRGNN_GCN_IMPROVED is False
        assert branch.flow == DIRGNN_GCN_FLOW == "source_to_target"
        assert branch.bias is None
    expected = (
        (1.0 - DIRGNN_DIRECTION_ALPHA) * operator.conv_in(hidden, edge_index)
        + DIRGNN_DIRECTION_ALPHA
        * operator.conv_out(hidden, edge_index.flip([0]))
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
            assert (
                branch.add_self_loops
                is DIRGNN_GAT_ADD_SELF_LOOPS
                is False
            )
            assert (
                branch.dropout
                == DIRGNN_GAT_ATTENTION_DROPOUT
                == 0.0
            )
            assert branch.edge_dim is DIRGNN_GAT_EDGE_DIM is None
            assert branch.bias is None
            assert branch.res is None
            assert DIRGNN_GAT_RESIDUAL is False
            assert (
                branch.negative_slope
                == DIRGNN_GAT_NEGATIVE_SLOPE
                == 0.2
            )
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


def test_component_graph_dirgnn_readout_receives_ordered_source_destination_states() -> None:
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

    model._read_component_edges(hidden, component_edge_index)
    handle.remove()

    assert len(captured) == 1
    torch.testing.assert_close(
        captured[0],
        torch.cat((hidden[[1, 0]], hidden[[2, 1]]), dim=-1),
    )


def test_component_graph_dirgnn_no_edges_retains_endpoint_only_predictions() -> None:
    torch.manual_seed(0)
    model = ComponentGraphDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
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
    """Writer-to-reader edges are one-way between disjoint node sets.

    PyG's ``gcn_norm`` reduces exactly this topology to all-zero coefficients, and a model
    whose messages are all zero still trains, still reports a loss, and still produces
    scores.
    The assertions are that the neighbour branches move features and that the gradient
    reaches the source features.
    The zeros on the unaddressed rows are the contract rather than the same symptom: with
    ``bias=False``, no self-loops, and no root transform inside ``GCNConv``, a node with no
    in-edges on a branch has nothing to receive.
    """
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

    # Every reader receives from its writer, and every writer receives from its
    # reader on the reversed branch. The unaddressed rows stay empty.
    assert torch.count_nonzero(incoming[readers]) == incoming[readers].numel()
    assert torch.count_nonzero(outgoing[writers]) == outgoing[writers].numel()
    torch.testing.assert_close(incoming[writers], torch.zeros_like(incoming[writers]))
    torch.testing.assert_close(outgoing[readers], torch.zeros_like(outgoing[readers]))
    neighbor_update = (
        (1.0 - operator.alpha) * incoming + operator.alpha * outgoing
    )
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


def test_weighted_dirgnn_unit_weights_match_official_unweighted_path() -> None:
    line_model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=3, num_layers=1, dropout=0.0),
    )
    unweighted = line_model.layers[0].message_passing
    weighted = WeightedDirGNNConv(3)
    weighted.load_state_dict(unweighted.state_dict())
    hidden = torch.randn(4, 3)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)

    torch.testing.assert_close(
        weighted(hidden, edge_index, torch.ones(edge_index.shape[1])),
        unweighted(hidden, edge_index),
    )


def test_structural_dirgnn_consumes_each_canonical_relation_once() -> None:
    structural_graph = build_structural_heterograph(_chain_raw_graph())
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=3, num_layers=1, dropout=0.0),
    )
    operator = model.layers[0].message_passing
    assert isinstance(operator, RelationAwareDirGNNConv)
    assert len(structural_graph.relation_edge_indices) == len(operator.relation_convs) == 3
    assert (operator.root_linear.bias is not None) is DIRGNN_ROOT_BIAS
    assert all(
        relation_conv.alpha == DIRGNN_DIRECTION_ALPHA
        and not relation_conv.root_weight
        and relation_conv.lin is None
        for relation_conv in operator.relation_convs
    )

    incoming_edges: list[torch.Tensor] = []
    outgoing_edges: list[torch.Tensor] = []
    handles = []
    for relation_conv in operator.relation_convs:
        handles.append(
            relation_conv.conv_in.register_forward_pre_hook(
                lambda _module, inputs: incoming_edges.append(inputs[1].detach().clone())
            )
        )
        handles.append(
            relation_conv.conv_out.register_forward_pre_hook(
                lambda _module, inputs: outgoing_edges.append(inputs[1].detach().clone())
            )
        )
    hidden = torch.randn(int(structural_graph.num_nodes), 3)
    operator(hidden, structural_graph.relation_edge_indices)
    for handle in handles:
        handle.remove()

    assert len(incoming_edges) == len(outgoing_edges) == 3
    for relation_edges, incoming, outgoing in zip(
        structural_graph.relation_edge_indices,
        incoming_edges,
        outgoing_edges,
        strict=True,
    ):
        assert torch.equal(incoming, relation_edges)
        assert torch.equal(outgoing, relation_edges.flip([0]))


def test_structural_dirgnn_no_edges_is_exactly_the_one_shared_root() -> None:
    structural_graph = build_structural_heterograph(
        _raw_graph(),
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=5, num_layers=1, dropout=0.0),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(int(structural_graph.num_nodes), 5)

    assert all(int(edges.shape[1]) == 0 for edges in structural_graph.relation_edge_indices)
    torch.testing.assert_close(
        operator(hidden, structural_graph.relation_edge_indices),
        operator.root_linear(hidden),
    )


def test_structural_dirgnn_gcn_keeps_one_shared_root_across_relations() -> None:
    structural_graph = build_structural_heterograph(_chain_raw_graph())
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=5,
            num_layers=1,
            dropout=0.0,
            convolution=DIRGNN_CONVOLUTION_GCN,
        ),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(int(structural_graph.num_nodes), 5)

    assert isinstance(operator, RelationAwareDirGNNConv)
    assert operator.convolution == DIRGNN_CONVOLUTION_GCN
    assert all(
        not relation_conv.root_weight
        and relation_conv.lin is None
        and isinstance(relation_conv.conv_in, GCNConv)
        and isinstance(relation_conv.conv_out, GCNConv)
        and relation_conv.conv_in.add_self_loops is False
        and relation_conv.conv_out.add_self_loops is False
        for relation_conv in operator.relation_convs
    )
    expected = operator.root_linear(hidden)
    for relation_conv, relation_edges in zip(
        operator.relation_convs,
        structural_graph.relation_edge_indices,
        strict=True,
    ):
        expected = expected + relation_conv(hidden, relation_edges)
    torch.testing.assert_close(
        operator(hidden, structural_graph.relation_edge_indices),
        expected,
    )
    empty_relations = tuple(
        torch.empty((2, 0), dtype=torch.long)
        for _ in operator.relation_convs
    )
    torch.testing.assert_close(
        operator(hidden, empty_relations),
        operator.root_linear(hidden),
    )


@pytest.mark.parametrize(
    "convolution",
    (DIRGNN_CONVOLUTION_SAGE, DIRGNN_CONVOLUTION_GAT),
)
@pytest.mark.parametrize("with_edges", (False, True))
def test_structural_dirgnn_sage_and_gat_forward_backward_and_shared_root(
    convolution: str,
    with_edges: bool,
) -> None:
    structural_graph = build_structural_heterograph(_chain_raw_graph())
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=1,
            dropout=0.0,
            convolution=convolution,
        ),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(
        int(structural_graph.num_nodes),
        8,
        requires_grad=True,
    )
    relation_edges = (
        structural_graph.relation_edge_indices
        if with_edges
        else tuple(
            torch.empty((2, 0), dtype=torch.long)
            for _ in operator.relation_convs
        )
    )

    output = operator(hidden, relation_edges)

    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    if not with_edges:
        torch.testing.assert_close(output, operator.root_linear(hidden))
    for relation_conv in operator.relation_convs:
        assert not relation_conv.root_weight
        assert relation_conv.lin is None
        expected_branch_type = (
            SAGEConv
            if convolution == DIRGNN_CONVOLUTION_SAGE
            else GATConv
        )
        assert isinstance(relation_conv.conv_in, expected_branch_type)
        assert isinstance(relation_conv.conv_out, expected_branch_type)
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
            for relation_conv in operator.relation_convs
            for parameter in relation_conv.parameters()
        )


def test_one_way_degree_normalization_matches_pyg_on_an_undirected_relation() -> None:
    """The one-way rule generalizes PyG's rather than replacing it.

    On an undirected relation in-degree and out-degree coincide, so the coefficient must
    agree with ``gcn_norm`` without self-loops.
    """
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
    """The degree counts incident edges; ``edge_weight`` multiplies the coefficient after.

    Summing the weights into the degree instead would let the two opposite-signed edges
    into the shared target cancel to a degree of zero, whose inverse square root is
    ``inf``, and a negative sum has no real root at all.
    """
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


def test_structural_dirgnn_gcn_incidence_relations_transport_nonzero_messages() -> None:
    """Both incidence relations must move features in both direction branches.

    They point one way between disjoint node sets, the topology PyG's ``gcn_norm``
    normalizes to zero without raising anything.
    """
    torch.manual_seed(0)
    structural_graph = build_structural_heterograph(_chain_raw_graph())
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=5,
            num_layers=1,
            dropout=0.0,
            convolution=DIRGNN_CONVOLUTION_GCN,
        ),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(int(structural_graph.num_nodes), 5)
    incidence_relations = (
        RELATION_SOURCE_INCIDENCE,
        RELATION_TARGET_INCIDENCE,
    )

    for relation_id in incidence_relations:
        relation_edges = structural_graph.relation_edge_indices[relation_id]
        relation_conv = operator.relation_convs[relation_id]
        sources, targets = relation_edges[0], relation_edges[1]

        assert int(relation_edges.shape[1]) > 0
        # Strictly one-way between disjoint sets: no node is both endpoint.
        assert not set(sources.tolist()) & set(targets.tolist())

        incoming = relation_conv.conv_in(hidden, relation_edges)
        outgoing = relation_conv.conv_out(hidden, relation_edges.flip([0]))

        assert torch.count_nonzero(incoming[targets]) == incoming[targets].numel()
        assert torch.count_nonzero(outgoing[sources]) == outgoing[sources].numel()
        assert torch.isfinite(incoming).all()
        assert torch.isfinite(outgoing).all()


def test_structural_dirgnn_gcn_output_depends_on_the_incidence_relations() -> None:
    """Under PyG's normalization the emptied and populated relations give an identical
    output, because the relations contribute exactly nothing either way.
    """
    torch.manual_seed(0)
    structural_graph = build_structural_heterograph(_chain_raw_graph())
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=5,
            num_layers=1,
            dropout=0.0,
            convolution=DIRGNN_CONVOLUTION_GCN,
        ),
    )
    operator = model.layers[0].message_passing
    hidden = torch.randn(int(structural_graph.num_nodes), 5)
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    without_incidence = tuple(
        empty_edges
        if relation_id in (RELATION_SOURCE_INCIDENCE, RELATION_TARGET_INCIDENCE)
        else relation_edges
        for relation_id, relation_edges in enumerate(
            structural_graph.relation_edge_indices
        )
    )

    with_incidence_output = operator(hidden, structural_graph.relation_edge_indices)
    without_incidence_output = operator(hidden, without_incidence)

    assert not torch.allclose(with_incidence_output, without_incidence_output)
    for relation_id in (RELATION_SOURCE_INCIDENCE, RELATION_TARGET_INCIDENCE):
        relation_edges = structural_graph.relation_edge_indices[relation_id]
        contribution = operator.relation_convs[relation_id](hidden, relation_edges)
        assert torch.count_nonzero(contribution) > 0


def test_graphconv_arms_aggregate_unnormalized_neighbor_sums() -> None:
    """Every DIRGNN arm in the study runs through GraphConv, not the GCN path.

    Their aggregation is a plain neighbour sum with no degree factor, pinned here against
    an independent dense reference so that normalization leaking across from the GCN path
    fails rather than quietly rescaling every DIRGNN result.
    """
    torch.manual_seed(0)
    structural_graph = build_structural_heterograph(_chain_raw_graph())
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=4,
            num_layers=1,
            dropout=0.0,
            convolution=DIRGNN_CONVOLUTION_GRAPHCONV,
        ),
    )
    operator = model.layers[0].message_passing
    num_nodes = int(structural_graph.num_nodes)
    hidden = torch.randn(num_nodes, 4)

    expected = operator.root_linear(hidden)
    for relation_conv, relation_edges in zip(
        operator.relation_convs,
        structural_graph.relation_edge_indices,
        strict=True,
    ):
        assert isinstance(relation_conv.conv_in, GraphConv)
        assert not isinstance(relation_conv.conv_in, GCNConv)
        assert not isinstance(relation_conv.conv_out, GCNConv)
        adjacency = torch.zeros(num_nodes, num_nodes)
        adjacency[relation_edges[1], relation_edges[0]] = 1.0
        incoming = relation_conv.conv_in.lin_rel(adjacency @ hidden)
        outgoing = relation_conv.conv_out.lin_rel(adjacency.t() @ hidden)
        expected = expected + (
            (1.0 - DIRGNN_DIRECTION_ALPHA) * incoming
            + DIRGNN_DIRECTION_ALPHA * outgoing
        )

    torch.testing.assert_close(
        operator(hidden, structural_graph.relation_edge_indices),
        expected,
    )


def test_dirgnn_config_rejects_unknown_convolution() -> None:
    with pytest.raises(ValueError, match="Unsupported DirGNN convolution"):
        DirGNNConfig(convolution="graphsage")


def test_structural_dirgnn_single_absent_relation_contributes_exactly_zero() -> None:
    """Zero is the contract here, not a normalization collapsing: the branch convolutions
    are bias-free with their root update suppressed, so an empty relation has nothing left
    to contribute and the shared root term arrives separately.
    """
    operator = RelationAwareDirGNNConv(4, num_relations=3)
    hidden = torch.randn(5, 4)
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    relation_edge_indices = (
        torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        empty_edges,
        torch.tensor([[2, 3], [3, 4]], dtype=torch.long),
    )

    absent_contribution = operator.relation_convs[1](hidden, empty_edges)
    expected = operator.root_linear(hidden)
    expected = expected + operator.relation_convs[0](hidden, relation_edge_indices[0])
    expected = expected + operator.relation_convs[2](hidden, relation_edge_indices[2])

    torch.testing.assert_close(absent_contribution, torch.zeros_like(hidden))
    torch.testing.assert_close(operator(hidden, relation_edge_indices), expected)


def test_structural_dirgnn_observed_connectivity_changes_the_encoding() -> None:
    torch.manual_seed(0)
    raw_graph = _chain_raw_graph()
    observed_graph = build_structural_heterograph(raw_graph)
    no_edge_graph = build_structural_heterograph(
        raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=5, num_layers=1, dropout=0.0),
    )
    node_features = torch.randn(int(observed_graph.num_original_nodes), 3)
    edge_features = torch.randn(int(observed_graph.num_edge_nodes), 3)

    observed_hidden, observed_auxiliary = model._encode_structural_graph_slice(
        observed_graph,
        node_features,
        edge_features,
    )
    no_edge_hidden, no_edge_auxiliary = model._encode_structural_graph_slice(
        no_edge_graph,
        node_features,
        edge_features,
    )

    assert observed_auxiliary == no_edge_auxiliary == []
    assert not torch.allclose(observed_hidden, no_edge_hidden)


def test_structural_dirgnn_context_batch_matches_isolated_slices_and_gradients() -> None:
    torch.manual_seed(0)
    structural_graph = build_structural_heterograph(_chain_raw_graph())
    assert all(
        int(relation_edges.shape[1]) > 0
        for relation_edges in structural_graph.relation_edge_indices
    )
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=5,
            num_layers=2,
            dropout=0.0,
            max_context_edges_per_batch=0,
        ),
    )
    num_contexts = 3
    node_features = torch.randn(
        num_contexts,
        int(structural_graph.num_original_nodes),
        3,
        requires_grad=True,
    )
    edge_features = torch.randn(
        num_contexts,
        int(structural_graph.num_edge_nodes),
        3,
        requires_grad=True,
    )

    batched_hidden, batched_auxiliary = model._encode_structural_graph_context_batch(
        structural_graph,
        node_features,
        edge_features,
    )
    isolated_hidden = torch.stack(
        [
            model._encode_structural_graph_slice(
                structural_graph,
                node_features[context_index],
                edge_features[context_index],
            )[0]
            for context_index in range(num_contexts)
        ]
    )

    assert batched_auxiliary == []
    torch.testing.assert_close(batched_hidden, isolated_hidden)

    cotangent = torch.randn_like(batched_hidden)
    (batched_hidden * cotangent).sum().backward()
    batched_node_gradient = node_features.grad.detach().clone()
    batched_edge_gradient = edge_features.grad.detach().clone()
    batched_parameter_gradients = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }

    model.zero_grad(set_to_none=True)
    node_features.grad = None
    edge_features.grad = None
    (isolated_hidden * cotangent).sum().backward()

    torch.testing.assert_close(node_features.grad, batched_node_gradient)
    torch.testing.assert_close(edge_features.grad, batched_edge_gradient)
    for name, parameter in model.named_parameters():
        expected_gradient = batched_parameter_gradients[name]
        if expected_gradient is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, expected_gradient)

    with torch.no_grad():
        perturbed_node_features = node_features.detach().clone()
        perturbed_edge_features = edge_features.detach().clone()
        perturbed_node_features[1, :, 0].add_(100.0)
        perturbed_edge_features[1, :, 0].sub_(100.0)
        perturbed_hidden, _ = model._encode_structural_graph_context_batch(
            structural_graph,
            perturbed_node_features,
            perturbed_edge_features,
        )
    torch.testing.assert_close(perturbed_hidden[0], batched_hidden.detach()[0])
    torch.testing.assert_close(perturbed_hidden[2], batched_hidden.detach()[2])
    assert not torch.allclose(perturbed_hidden[1], batched_hidden.detach()[1])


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
    assert model.evaluation_context_batch_diagnostics() == {
        "evaluation_max_context_edges_per_batch_requested": 1_000,
        "evaluation_max_context_edges_per_batch_effective": 1_000,
        "evaluation_context_count": 3,
        "evaluation_budgeted_edges_per_context": 2,
        "evaluation_contexts_per_graph_batch": 3,
        "evaluation_graph_batch_count": 1,
        "evaluation_budgeted_edges_per_full_graph_batch": 6,
    }


def _two_node_dense_prompt_pool() -> DensePromptPool:
    """``position_mask`` masks the second position of the second batch row, leaving
    exactly three valid contexts over a single line-digraph edge.
    """
    generator = torch.Generator().manual_seed(17)
    line_graph = DirectedLineGraph(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        pivot_node_index=torch.tensor([1], dtype=torch.long),
        num_nodes=2,
    )
    return DensePromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        line_graph=line_graph,
        dense_features=torch.randn(
            (2, 2, 2, 8),
            generator=generator,
            dtype=torch.float32,
        ),
        node_labels=torch.tensor([1.0, 0.0], dtype=torch.float32),
        original_edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        position_mask=torch.tensor([[True, True], [True, False]]),
        clean_inputs=torch.zeros(2, 0, dtype=torch.long),
        corrupt_inputs=torch.zeros(2, 0, dtype=torch.long),
    )


@pytest.mark.parametrize("convolution", _COMPONENT_DIRGNN_CONVOLUTIONS)
def test_line_evaluation_context_budget_preserves_ordered_logits(
    convolution: str,
) -> None:
    torch.manual_seed(0)
    pool = _two_node_dense_prompt_pool()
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
        serial_logits, serial_auxiliary = model.forward_prompt_pool(pool)
        model.configure_evaluation_context_edge_budget(64)
        batched_logits, batched_auxiliary = model.forward_prompt_pool(pool)

    assert serial_auxiliary == batched_auxiliary == []
    torch.testing.assert_close(batched_logits, serial_logits)
    assert model.evaluation_context_batch_diagnostics() == {
        "evaluation_max_context_edges_per_batch_requested": 64,
        "evaluation_max_context_edges_per_batch_effective": 64,
        "evaluation_context_count": 3,
        "evaluation_budgeted_edges_per_context": 1,
        "evaluation_contexts_per_graph_batch": 3,
        "evaluation_graph_batch_count": 1,
        "evaluation_budgeted_edges_per_full_graph_batch": 3,
    }


@pytest.mark.parametrize("convolution", _COMPONENT_DIRGNN_CONVOLUTIONS)
def test_incidence_evaluation_context_budget_preserves_ordered_logits(
    convolution: str,
) -> None:
    torch.manual_seed(0)
    structural_graph = build_structural_heterograph(_chain_raw_graph())
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
            max_context_edges_per_batch=1,
            convolution=convolution,
        ),
    ).eval()
    node_features = torch.randn(
        2,
        2,
        int(structural_graph.num_original_nodes),
        3,
    )
    edge_features = torch.randn(
        2,
        2,
        int(structural_graph.num_edge_nodes),
        3,
    )
    position_mask = torch.tensor([[True, True], [True, False]])

    with torch.no_grad():
        serial_logits, serial_auxiliary = (
            model.forward_structural_heterograph_prompt_features(
                structural_graph=structural_graph,
                node_features=node_features,
                edge_features=edge_features,
                position_mask=position_mask,
            )
        )
        model.configure_evaluation_context_edge_budget(1_000)
        batched_logits, batched_auxiliary = (
            model.forward_structural_heterograph_prompt_features(
                structural_graph=structural_graph,
                node_features=node_features,
                edge_features=edge_features,
                position_mask=position_mask,
            )
        )

    assert serial_auxiliary == batched_auxiliary == []
    torch.testing.assert_close(batched_logits, serial_logits)
    diagnostics = model.evaluation_context_batch_diagnostics()
    assert diagnostics["evaluation_context_count"] == 3
    assert diagnostics["evaluation_contexts_per_graph_batch"] == 3
    assert diagnostics["evaluation_graph_batch_count"] == 1
    assert diagnostics["evaluation_budgeted_edges_per_context"] == (
        2 * int(structural_graph.edge_index.shape[1])
    )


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

    structural_graph = build_structural_heterograph(_chain_raw_graph())
    incidence_model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
            max_context_edges_per_batch=1,
        ),
    ).eval()
    incidence_model.configure_evaluation_context_edge_budget(1_000)
    node_features = torch.randn(
        3,
        int(structural_graph.num_original_nodes),
        3,
    )
    edge_features = torch.randn(
        3,
        int(structural_graph.num_edge_nodes),
        3,
    )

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
        incidence_reference, _ = (
            incidence_model._encode_structural_graph_context_batch(
                structural_graph,
                node_features,
                edge_features,
            )
        )
        changed_node_features = node_features.clone()
        changed_edge_features = edge_features.clone()
        changed_node_features[1].add_(100.0)
        changed_edge_features[1].sub_(100.0)
        incidence_changed, _ = (
            incidence_model._encode_structural_graph_context_batch(
                structural_graph,
                changed_node_features,
                changed_edge_features,
            )
        )

    for context_index in (0, 2):
        torch.testing.assert_close(
            line_changed[context_index],
            line_reference[context_index],
        )
        torch.testing.assert_close(
            incidence_changed[context_index],
            incidence_reference[context_index],
        )
    assert not torch.allclose(line_changed[1], line_reference[1])
    assert not torch.allclose(incidence_changed[1], incidence_reference[1])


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
        assert model.prompt_pool_context_chunk_size(
            num_contexts=3,
            num_nodes=3,
            edge_index=edge_index,
        ) == 1
    model.train()
    with torch.no_grad():
        assert model.prompt_pool_context_chunk_size(
            num_contexts=3,
            num_nodes=3,
            edge_index=edge_index,
        ) == 1
    model.eval()
    with torch.no_grad():
        assert model.prompt_pool_context_chunk_size(
            num_contexts=3,
            num_nodes=3,
            edge_index=edge_index,
        ) == 3


def test_evaluation_context_budget_is_not_serialized_and_rejects_invalid_values() -> None:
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
        key: value.detach().clone()
        for key, value in model.state_dict().items()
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


# ---------------------------------------------------------------------------
# SMPNN Pre-LN dual-residual core (arXiv:2411.00835 Section 3.1)
# ---------------------------------------------------------------------------


class _RecordingMessagePassing(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received: torch.Tensor | None = None

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        self.received = hidden
        return torch.zeros_like(hidden)


def test_directed_graph_conv_core_is_identity_at_zero_residual_scale() -> None:
    # Both residual paths collapse to identity when alpha1 == alpha2 == 0,
    # regardless of the aggregated messages (SMPNN identity-style init limit).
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


def test_directed_graph_conv_core_contribution_scales_linearly_in_residual_scale() -> None:
    # Property 2 (mandated default): with the feed-forward sublayer disabled,
    # the block contribution is exactly ``alpha1 * SiLU(update)`` and therefore
    # scales linearly in the residual scale (delta at 0.2 == 2x delta at 0.1).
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
    # Pre-LN placement: the operator receives ``norm1(hidden)``; there is
    # no post-residual normalization inside the core, so a large-magnitude input
    # passes through the residual path un-normalized at the core level.
    torch.manual_seed(0)
    message_passing = _RecordingMessagePassing()
    core = DirectedGraphConvCore(
        hidden_channels=4,
        message_passing=message_passing,
        dropout=0.0,
    )
    core.eval()
    assert hasattr(core, "norm1") and hasattr(core, "norm2")
    assert not hasattr(core, "norm")  # old Post-LN attribute removed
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
    # Reconstruct the Pre-LN dual-residual forward with the core's own weights.
    # The SiLU reconstruction matches exactly; the GELU reconstruction differs,
    # guarding against a regression back to the old GELU activation.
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

    structural_model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=5, num_layers=3, dropout=0.0),
    )
    assert isinstance(structural_model.final_norm, nn.LayerNorm)
    assert len(structural_model.layers) == 3
    for core in structural_model.layers:
        assert isinstance(core, DirectedGraphConvCore)
        assert core.alpha1.numel() == 1 and core.alpha2.numel() == 1


def test_line_dirgnn_applies_final_norm_before_readout() -> None:
    torch.manual_seed(0)
    model = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=6, out_channels=1, num_layers=2, dropout=0.0),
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
    # final_norm is not a no-op: the residual stream feeding it is un-normalized.
    assert not torch.allclose(captured["input"], captured["output"])
    # LayerNorm bounds the readout stream even though the residual stream was large.
    assert hidden.abs().max() < 10.0


def test_structural_dirgnn_applies_final_norm_before_readout() -> None:
    torch.manual_seed(0)
    raw_graph = _chain_raw_graph()
    structural_graph = build_structural_heterograph(raw_graph)
    model = StructuralHeterographDirGNNClassifier(
        input_dim=3,
        config=DirGNNConfig(hidden_channels=6, out_channels=1, num_layers=2, dropout=0.0),
    )
    model.eval()
    captured: dict[str, torch.Tensor] = {}

    def _hook(_module, inputs, output) -> None:
        captured["input"] = inputs[0]
        captured["output"] = output

    handle = model.final_norm.register_forward_hook(_hook)
    node_features = torch.randn(int(structural_graph.num_original_nodes), 3)
    edge_features = torch.randn(int(structural_graph.num_edge_nodes), 3)

    hidden, _ = model._encode_structural_graph_slice(
        structural_graph,
        node_features,
        edge_features,
    )
    handle.remove()

    torch.testing.assert_close(hidden, captured["output"])
    assert not torch.allclose(captured["input"], captured["output"])
    assert hidden.abs().max() < 10.0
