from __future__ import annotations

import pytest
import torch
from torch import nn

from mi.data.feature_bank import FeatureBankPool
from mi.data.line_graph_feature_bank import DensePromptPool
from mi.graphs.line_graph import DirectedLineGraph
from mi.graphs.structural_heterograph import StructuralHeterograph
from mi.importance.learned.backends.dagformer_adapter import (
    DAGformerConfig,
    DAGformerLineGraphClassifier,
    StructuralHeterographDAGformerClassifier,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DirGNNConfig,
    DirGNNLineGraphClassifier,
    StructuralHeterographDirGNNClassifier,
)
from mi.importance.learned.backends.neuron_graph_adapter import (
    NeuronDirectedGraphClassifier,
    NeuronDirectedGraphConfig,
)
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    ENDPOINT_COMBINE_LEGACY_INTERACTIONS,
    ENDPOINT_COMBINE_ORDERED_MLP,
    ENDPOINT_POOL_FIXED_MEAN,
    ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS,
    FixedMeanEndpointPool,
    IdentityComponentEdgeReadout,
    IndexedComponentEdgeReadout,
    LegacyInteractionEndpointMLP,
    NeuronEndpointReadout,
    RoleConditionedEndpointDeepSets,
    SOURCE_ENDPOINT_ROLE,
)


def _endpoint_metadata() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor([0, 2, 4], dtype=torch.long),
        torch.tensor([0, 1, 2, 3], dtype=torch.long),
        torch.tensor([0, 2, 4], dtype=torch.long),
        torch.tensor([2, 3, 0, 1], dtype=torch.long),
    )


def test_canonical_endpoint_readout_is_permutation_invariant_within_endpoints() -> None:
    torch.manual_seed(0)
    readout = NeuronEndpointReadout(hidden_channels=5, dropout=0.0).eval()
    hidden = torch.randn(2, 4, 5)
    source_ptr, source_indices, destination_ptr, destination_indices = _endpoint_metadata()

    expected = readout(
        hidden,
        source_ptr=source_ptr,
        source_indices=source_indices,
        destination_ptr=destination_ptr,
        destination_indices=destination_indices,
    )
    actual = readout(
        hidden,
        source_ptr=source_ptr,
        source_indices=torch.tensor([1, 0, 3, 2], dtype=torch.long),
        destination_ptr=destination_ptr,
        destination_indices=torch.tensor([3, 2, 1, 0], dtype=torch.long),
    )

    torch.testing.assert_close(actual, expected)


def test_canonical_endpoint_readout_is_sensitive_to_source_destination_order() -> None:
    torch.manual_seed(1)
    readout = NeuronEndpointReadout(hidden_channels=5, dropout=0.0).eval()
    assert readout.endpoint_pooling == ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS
    assert readout.endpoint_combiner == ENDPOINT_COMBINE_ORDERED_MLP
    hidden = torch.randn(4, 5)
    source_ptr, source_indices, destination_ptr, destination_indices = _endpoint_metadata()

    forward = readout(
        hidden,
        source_ptr=source_ptr,
        source_indices=source_indices,
        destination_ptr=destination_ptr,
        destination_indices=destination_indices,
    )
    reversed_roles = readout(
        hidden,
        source_ptr=destination_ptr,
        source_indices=destination_indices,
        destination_ptr=source_ptr,
        destination_indices=source_indices,
    )

    assert not torch.allclose(forward, reversed_roles)


def test_role_conditioned_endpoint_pool_retains_cardinality_signal() -> None:
    pooler = RoleConditionedEndpointDeepSets(hidden_channels=3).eval()
    with torch.no_grad():
        pooler.role_embedding.weight.zero_()
        for parameter in pooler.phi.parameters():
            parameter.zero_()
        for parameter in pooler.rho.parameters():
            parameter.zero_()
        pooler.rho[0].weight[0, -1] = 1.0
        pooler.rho[2].weight[0, 0] = 1.0
    hidden = torch.ones(2, 3)

    singleton = pooler(
        hidden,
        ptr=torch.tensor([0, 1], dtype=torch.long),
        indices=torch.tensor([0], dtype=torch.long),
        role=SOURCE_ENDPOINT_ROLE,
    )
    duplicate = pooler(
        hidden,
        ptr=torch.tensor([0, 2], dtype=torch.long),
        indices=torch.tensor([0, 1], dtype=torch.long),
        role=SOURCE_ENDPOINT_ROLE,
    )

    assert not torch.allclose(singleton, duplicate)


def test_endpoint_readout_preserves_leading_shapes_dtype_and_gradients() -> None:
    torch.manual_seed(2)
    readout = NeuronEndpointReadout(
        hidden_channels=4,
        dropout=0.0,
    ).double()
    hidden = torch.randn(3, 4, 4, dtype=torch.float64, requires_grad=True)
    source_ptr, source_indices, destination_ptr, destination_indices = _endpoint_metadata()

    output = readout(
        hidden,
        source_ptr=source_ptr,
        source_indices=source_indices,
        destination_ptr=destination_ptr,
        destination_indices=destination_indices,
    )
    output.square().sum().backward()

    assert tuple(output.shape) == (3, 2, 4)
    assert output.dtype == torch.float64
    assert hidden.grad is not None and bool((hidden.grad != 0).any())
    assert all(parameter.grad is not None for parameter in readout.parameters())


def test_vectorized_endpoint_readout_matches_context_by_context_materialization() -> None:
    torch.manual_seed(3)
    readout = NeuronEndpointReadout(hidden_channels=4, dropout=0.0).eval()
    hidden = torch.randn(3, 4, 4)
    source_ptr, source_indices, destination_ptr, destination_indices = _endpoint_metadata()

    vectorized = readout(
        hidden,
        source_ptr=source_ptr,
        source_indices=source_indices,
        destination_ptr=destination_ptr,
        destination_indices=destination_indices,
    )
    materialized = torch.stack(
        [
            readout(
                context_hidden,
                source_ptr=source_ptr,
                source_indices=source_indices,
                destination_ptr=destination_ptr,
                destination_indices=destination_indices,
            )
            for context_hidden in hidden
        ]
    )

    torch.testing.assert_close(vectorized, materialized)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        (
            {"source_ptr": torch.tensor([0, 0]), "source_indices": torch.empty(0, dtype=torch.long)},
            ValueError,
            "source endpoint sets must be nonempty",
        ),
        (
            {"source_ptr": torch.tensor([0, 1]), "source_indices": torch.tensor([4])},
            IndexError,
            "source endpoint indices",
        ),
        (
            {"source_ptr": torch.tensor([1, 2]), "source_indices": torch.tensor([0, 1])},
            ValueError,
            "source endpoint ptr must start at zero",
        ),
    ],
)
def test_endpoint_readout_rejects_invalid_ragged_metadata(
    kwargs: dict[str, torch.Tensor],
    error: type[Exception],
    match: str,
) -> None:
    readout = NeuronEndpointReadout(hidden_channels=3, dropout=0.0)
    source_ptr, source_indices, destination_ptr, destination_indices = (
        torch.tensor([0, 2]),
        torch.tensor([0, 1]),
        torch.tensor([0, 2]),
        torch.tensor([1, 2]),
    )
    arguments = {
        "source_ptr": source_ptr,
        "source_indices": source_indices,
        "destination_ptr": destination_ptr,
        "destination_indices": destination_indices,
    }
    arguments.update(kwargs)

    with pytest.raises(error, match=match):
        readout(torch.randn(3, 3), **arguments)


def test_fixed_mean_and_interaction_combiner_are_explicit_noncanonical_settings() -> None:
    readout = NeuronEndpointReadout(
        hidden_channels=4,
        dropout=0.0,
        endpoint_pooling=ENDPOINT_POOL_FIXED_MEAN,
        endpoint_combiner=ENDPOINT_COMBINE_LEGACY_INTERACTIONS,
    )

    assert isinstance(readout.pooler, FixedMeanEndpointPool)
    assert isinstance(readout.combiner, LegacyInteractionEndpointMLP)
    assert NeuronDirectedGraphConfig().endpoint_pooling == (
        ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS
    )
    assert NeuronDirectedGraphConfig().endpoint_combiner == ENDPOINT_COMBINE_ORDERED_MLP


def test_thin_identity_and_indexed_component_edge_readouts() -> None:
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)

    assert IdentityComponentEdgeReadout(3)(hidden).data_ptr() == hidden.data_ptr()
    selected = IndexedComponentEdgeReadout(3)(
        hidden,
        component_edge_indices=torch.tensor([4, 1], dtype=torch.long),
    )
    torch.testing.assert_close(selected, hidden[:, [4, 1]])


def test_shared_pipeline_supports_zero_component_edges() -> None:
    pipeline = ComponentEdgePromptClassifier(hidden_channels=3, out_channels=1)

    pooled = pipeline.pool_singleton_prompt(torch.empty(0, 3))
    logits = pipeline.score(pooled)

    assert tuple(pooled.shape) == (0, 3)
    assert tuple(logits.shape) == (0, 1)


def _singleton_prompt_pool(component_edge_states: torch.Tensor) -> DensePromptPool:
    num_component_edges = int(component_edge_states.shape[0])
    return DensePromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        line_graph=DirectedLineGraph(
            edge_index=torch.empty((2, 0), dtype=torch.long),
            pivot_node_index=torch.zeros(num_component_edges, dtype=torch.long),
            num_nodes=num_component_edges,
        ),
        dense_features=component_edge_states.unsqueeze(0).unsqueeze(0),
        node_labels=torch.zeros(num_component_edges),
        original_edge_index=torch.empty((2, 0), dtype=torch.long),
        position_mask=torch.ones((1, 1), dtype=torch.bool),
        clean_inputs=torch.empty((1, 0), dtype=torch.long),
        corrupt_inputs=torch.empty((1, 0), dtype=torch.long),
    )


_EXPECTED_PIPELINE_EVENTS = (
    "graph_learning",
    "component_edge_readout",
    "position_phi",
    "position_rho",
    "support_phi",
    "support_rho",
    "classifier",
)


def _register_pipeline_event_hooks(
    *,
    pipeline: ComponentEdgePromptClassifier,
    readout: nn.Module,
    events: list[str],
) -> list[torch.utils.hooks.RemovableHandle]:
    stages = (
        (readout, "component_edge_readout"),
        (pipeline.position_pool.phi, "position_phi"),
        (pipeline.position_pool.rho, "position_rho"),
        (pipeline.support_pool.phi, "support_phi"),
        (pipeline.support_pool.rho, "support_rho"),
        (pipeline.classifier, "classifier"),
    )
    return [
        module.register_forward_hook(
            lambda _module, _inputs, _output, stage=stage: events.append(stage)
        )
        for module, stage in stages
    ]


@pytest.mark.parametrize(
    ("model_type", "config"),
    [
        (
            DAGformerLineGraphClassifier,
            DAGformerConfig(
                hidden_channels=3,
                out_channels=1,
                num_layers=1,
                num_heads=1,
                dropout=0.0,
                use_bn=False,
                use_gumbel=False,
                use_edge_loss=False,
            ),
        ),
        (
            DirGNNLineGraphClassifier,
            DirGNNConfig(
                hidden_channels=3,
                out_channels=1,
                num_layers=1,
                dropout=0.0,
            ),
        ),
    ],
    ids=("dagformer", "dirgnn"),
)
def test_public_line_forward_matches_singleton_prompt_path(
    model_type: type[nn.Module],
    config: DAGformerConfig | DirGNNConfig,
) -> None:
    torch.manual_seed(4)
    model = model_type.__new__(model_type)
    nn.Module.__init__(model)
    model.config = config
    model.component_edge_pipeline = ComponentEdgePromptClassifier(
        hidden_channels=3,
        out_channels=1,
    )
    model.component_edge_readout = IdentityComponentEdgeReadout(3)
    if model_type is DAGformerLineGraphClassifier:
        model.model = nn.Linear(1, 1)
    else:
        model._initialize_evaluation_context_edge_budget()

    def _encode_graph_slice(
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        del edge_index
        events.append("graph_learning")
        return node_features, []

    def _encode_graph_context_batch(
        context_features: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        graph_connectivity: str | None = None,
        topological_order: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        del edge_index, graph_connectivity, topological_order
        events.append("graph_learning")
        return context_features, []

    model._encode_graph_slice = _encode_graph_slice
    model._encode_graph_context_batch = _encode_graph_context_batch
    model.eval()
    component_edge_states = torch.randn(4, 3)
    prompt_pool = _singleton_prompt_pool(component_edge_states)
    events: list[str] = []
    handles = _register_pipeline_event_hooks(
        pipeline=model.component_edge_pipeline,
        readout=model.component_edge_readout,
        events=events,
    )

    direct_logits, direct_auxiliary = model(
        component_edge_states,
        prompt_pool.line_graph.edge_index,
    )
    assert tuple(events) == _EXPECTED_PIPELINE_EVENTS
    events.clear()
    prompt_logits, prompt_auxiliary = model.forward_prompt_pool(prompt_pool)
    assert tuple(events) == _EXPECTED_PIPELINE_EVENTS
    for handle in handles:
        handle.remove()

    assert direct_auxiliary == prompt_auxiliary == []
    torch.testing.assert_close(direct_logits, prompt_logits, rtol=0.0, atol=0.0)


class _PipelineBackbone(nn.Module):
    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.config = DAGformerConfig(
            hidden_channels=hidden_channels,
            out_channels=1,
            num_layers=1,
            num_heads=1,
            dropout=0.0,
            use_bn=False,
            use_gumbel=False,
            use_edge_loss=False,
        )
        self.model = nn.Linear(1, 1)
        self.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=hidden_channels,
            out_channels=1,
        )

    def prompt_pool_device(self) -> torch.device:
        return next(self.parameters()).device

    def prompt_pool_reducer(self):
        return self.component_edge_pipeline.prompt_pool_reducer()


@pytest.mark.parametrize(
    "model_type",
    (
        StructuralHeterographDAGformerClassifier,
        StructuralHeterographDirGNNClassifier,
    ),
    ids=("dagformer", "dirgnn"),
)
def test_structural_graph_learners_apply_one_ordered_shared_pipeline(
    model_type: type[nn.Module],
) -> None:
    model = model_type.__new__(model_type)
    nn.Module.__init__(model)
    if model_type is StructuralHeterographDAGformerClassifier:
        model.backbone = _PipelineBackbone(hidden_channels=3)
        pipeline = model.backbone.component_edge_pipeline
    else:
        model.config = DirGNNConfig(
            hidden_channels=3,
            out_channels=1,
            num_layers=1,
            dropout=0.0,
        )
        model.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=3,
            out_channels=1,
        )
        model._initialize_evaluation_context_edge_budget()
        pipeline = model.component_edge_pipeline
    model.component_edge_readout = IndexedComponentEdgeReadout(3)
    structural_graph = StructuralHeterograph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        relation_type=torch.empty(0, dtype=torch.long),
        message_passing_edge_index=torch.empty((2, 0), dtype=torch.long),
        message_passing_relation_type=torch.empty(0, dtype=torch.long),
        node_type_ids=torch.zeros(4, dtype=torch.long),
        num_nodes=4,
        num_original_nodes=2,
        num_edge_nodes=2,
        original_node_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_node_indices=torch.tensor([2, 3], dtype=torch.long),
    )
    events: list[str] = []

    def _encode_structural_graph_context_batch(
        graph: StructuralHeterograph,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        events.append("graph_learning")
        hidden = edge_features.new_zeros(
            int(edge_features.shape[0]),
            int(graph.num_nodes),
            int(edge_features.shape[-1]),
        )
        hidden[:, graph.original_node_indices] = node_features
        hidden[:, graph.edge_node_indices] = edge_features
        return hidden, []

    model._encode_structural_graph_context_batch = (
        _encode_structural_graph_context_batch
    )
    handles = _register_pipeline_event_hooks(
        pipeline=pipeline,
        readout=model.component_edge_readout,
        events=events,
    )
    model.eval()

    logits, auxiliary_outputs = model.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=torch.randn(1, 1, 2, 3),
        edge_features=torch.randn(1, 1, 2, 3),
        position_mask=torch.ones((1, 1), dtype=torch.bool),
    )
    for handle in handles:
        handle.remove()

    assert tuple(events) == _EXPECTED_PIPELINE_EVENTS
    assert tuple(logits.shape) == (2, 1)
    assert auxiliary_outputs == []


def test_graph_learners_invoke_the_same_registered_downstream_module_interface() -> None:
    dagformer = DAGformerLineGraphClassifier(
        input_dim=3,
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=1,
            dropout=0.0,
            use_bn=False,
            use_gumbel=False,
        ),
    )
    component_dirgnn = DirGNNLineGraphClassifier(
        input_dim=3,
        config=DirGNNConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            dropout=0.0,
        ),
    )
    neuron_dirgnn = NeuronDirectedGraphClassifier(
        NeuronDirectedGraphConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            dropout=0.0,
        )
    )
    models = (dagformer, component_dirgnn, neuron_dirgnn)
    pipelines = tuple(model.component_edge_pipeline for model in models)

    assert all(isinstance(pipeline, ComponentEdgePromptClassifier) for pipeline in pipelines)
    assert len({id(pipeline) for pipeline in pipelines}) == len(pipelines)
    assert len({pipeline.classifier.weight.data_ptr() for pipeline in pipelines}) == len(pipelines)
    pooled_hidden = torch.randn(2, 4)
    for model, pipeline in zip(models, pipelines, strict=True):
        reducer = model.prompt_pool_reducer()
        assert reducer.position_pool is pipeline.position_pool
        assert reducer.support_pool is pipeline.support_pool
        torch.testing.assert_close(
            model.score_prompt_pool_hidden(pooled_hidden),
            pipeline.score(pooled_hidden),
        )
        state_keys = tuple(model.state_dict())
        assert any("component_edge_pipeline.position_pool" in key for key in state_keys)
        assert not any(key.startswith("position_pool.") for key in state_keys)
