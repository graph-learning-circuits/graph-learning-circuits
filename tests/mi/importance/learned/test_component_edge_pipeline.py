from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mi.graphs.connectivity_controls import GRAPH_CONNECTIVITY_OBSERVED
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.learned.backends.dagformer_adapter import (
    DAGformerConfig,
    DAGformerLineGraphClassifier,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DirGNNConfig,
    DirGNNLineGraphClassifier,
)
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    IdentityComponentEdgeReadout,
)


def test_identity_component_edge_readout_preserves_storage() -> None:
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)

    assert IdentityComponentEdgeReadout(3)(hidden).data_ptr() == hidden.data_ptr()


def test_shared_pipeline_supports_zero_component_edges() -> None:
    pipeline = ComponentEdgePromptClassifier(hidden_channels=3, out_channels=1)

    pooled = pipeline.pool_singleton_prompt(torch.empty(0, 3))
    logits = pipeline.score(pooled)

    assert tuple(pooled.shape) == (0, 3)
    assert tuple(logits.shape) == (0, 1)


def test_component_pipeline_appends_canonical_six_role_edge_skip_late() -> None:
    pipeline = ComponentEdgePromptClassifier(
        hidden_channels=3,
        edge_skip_channels=6,
        out_channels=1,
    )
    endpoint_states = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    six_role_skip = torch.tensor(
        [
            [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            [20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
        ]
    )

    combined = pipeline.combine_edge_skip(endpoint_states, six_role_skip)

    torch.testing.assert_close(
        combined,
        torch.cat((endpoint_states, six_role_skip), dim=-1),
    )
    assert pipeline.state_channels == 3
    assert pipeline.edge_skip_channels == 6
    assert pipeline.hidden_channels == 9


def _singleton_prompt_pool(component_edge_states: torch.Tensor) -> SimpleNamespace:
    num_component_edges = int(component_edge_states.shape[0])
    edge_index = torch.tensor(
        [
            [2 * edge for edge in range(num_component_edges)],
            [2 * edge + 1 for edge in range(num_component_edges)],
        ],
        dtype=torch.long,
    )
    records = tuple(
        RawGraphEdgeRecord(
            edge_idx=edge,
            src_idx=2 * edge,
            dst_idx=2 * edge + 1,
            src_name=f"src{edge}",
            dst_name=f"dst{edge}",
            src_module_name=f"src{edge}",
            dst_module_name=f"dst{edge}",
            src_head_idx=None,
            dst_head_idx=None,
            write_matrix=torch.ones(1, 1),
            read_matrix=torch.ones(1, 1),
        )
        for edge in range(num_component_edges)
    )
    raw_graph = RawGraphArtifact(
        edge_index=edge_index,
        ground_truth_mask=torch.zeros(num_component_edges),
        node_names=tuple(
            name
            for edge in range(num_component_edges)
            for name in (f"src{edge}", f"dst{edge}")
        ),
        edge_records=records,
        num_nodes=2 * num_component_edges,
        num_edges=num_component_edges,
    )
    return SimpleNamespace(
        raw_graph=raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        context_features=component_edge_states.unsqueeze(0).unsqueeze(0),
        position_mask=torch.ones((1, 1), dtype=torch.bool),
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
    run_line_context_pool,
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
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        del edge_index, graph_connectivity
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
        torch.empty((2, 0), dtype=torch.long),
    )
    assert tuple(events) == _EXPECTED_PIPELINE_EVENTS
    events.clear()
    prompt_logits, prompt_auxiliary = run_line_context_pool(model, prompt_pool)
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


def test_graph_learners_invoke_the_same_registered_downstream_module_interface() -> (
    None
):
    dagformer = DAGformerLineGraphClassifier(
        input_dim=3,
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=1,
            dropout=0.0,
            use_bn=False,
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
    models = (dagformer, component_dirgnn)
    pipelines = tuple(model.component_edge_pipeline for model in models)

    assert all(
        isinstance(pipeline, ComponentEdgePromptClassifier) for pipeline in pipelines
    )
    assert len({id(pipeline) for pipeline in pipelines}) == len(pipelines)
    assert len(
        {pipeline.classifier.weight.data_ptr() for pipeline in pipelines}
    ) == len(pipelines)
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
