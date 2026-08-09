from __future__ import annotations

import gc
import inspect
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from weakref import ref as weakref_ref

import pytest
import torch
from torch import nn

from mi.data.feature_bank import FeatureBankPool
from mi.data.line_graph_feature_bank import DensePromptPool, RawPromptPool
from mi.graphs.edge_payload import EdgeShapeGroupPayload
from mi.graphs.line_graph import DirectedLineGraph, build_directed_line_graph
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
import mi.importance.learned.backends.dagformer_adapter as dagformer_adapter
import mi.importance.learned.backends.feature_attention_adapter as feature_attention_adapter
import mi.utils.memory_profile as memory_profile
from mi.importance.learned.backends.feature_attention_adapter import (
    FeatureAttentionConfig,
    FeatureAttentionComponentGraphClassifier,
    FeatureAttentionHeterographClassifier as _FeatureAttentionHeterographClassifier,
    FeatureAttentionLineGraphClassifier as _FeatureAttentionLineGraphClassifier,
    FeatureAttentionMixin,
    _RAW_FEATURE_ROLE_IDS,
    _ROLE_CLEAN,
    _ROLE_CORRUPT,
    _ROLE_GRAD,
    _ROLE_WT_GRAD,
    _ROLE_W_CLEAN,
    _ROLE_W_CORRUPT,
    _edge_operator_transports,
    _module_tensor_device,
)
from mi.importance.learned.backends.dagformer_adapter import (
    DAGformerConfig,
    DAGformerLineGraphClassifier,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DirGNNConfig,
    DirGNNLineGraphClassifier,
    StructuralHeterographDirGNNClassifier,
)
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    IdentityComponentEdgeReadout,
    IndexedComponentEdgeReadout,
)
from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer
from mi.importance.modular_pipeline import (
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)

_TEST_ROLE_DIM = 4
_TEST_COMPONENT_NODE_INPUT_DIM = 3 * _TEST_ROLE_DIM
_TEST_RAW_INPUT_DIM = 6 * _TEST_ROLE_DIM


def test_feature_attention_config_uses_official_tabpfn_layer_recompute() -> None:
    config = FeatureAttentionConfig(output_dim=8, num_layers=1, num_heads=2)
    tabpfn_config = config.to_tabpfn_config()

    assert tabpfn_config.input_dim == 8
    assert tabpfn_config.num_layers == 1
    assert tabpfn_config.resolved_num_heads == 2
    assert tabpfn_config.features_per_group == 1
    assert tabpfn_config.feature_positional_embedding == "subspace"
    assert tabpfn_config.max_batch_size == 8
    assert tabpfn_config.max_feature_axis_attention_score_elements == 1_250_000_000
    assert tabpfn_config.recompute_layer is True
    assert tabpfn_config.recompute_attn is False
    assert tabpfn_config.train_upstream is True
    assert tabpfn_config.train_output_residual is False


def test_feature_attention_config_rejects_disabled_positional_embeddings() -> None:
    with pytest.raises(ValueError, match="must be enabled"):
        FeatureAttentionConfig(output_dim=8, feature_positional_embedding=None)


def test_feature_attention_config_requires_one_scalar_per_tabpfn_feature() -> None:
    with pytest.raises(ValueError, match="features_per_group must be 1"):
        FeatureAttentionConfig(output_dim=8, features_per_group=2)


def test_feature_attention_config_rejects_nonpositive_attention_score_budget() -> None:
    with pytest.raises(ValueError, match="max_feature_axis_attention_score_elements"):
        FeatureAttentionConfig(output_dim=8, max_feature_axis_attention_score_elements=0)


def test_module_tensor_device_uses_fallback_for_non_module_aligner() -> None:
    fallback = torch.device("cuda:3")

    assert _module_tensor_device(SimpleNamespace(), fallback) == fallback


def test_module_tensor_device_prefers_module_parameter_device() -> None:
    module = nn.Linear(1, 1)

    assert _module_tensor_device(module, torch.device("cuda")) == torch.device("cpu")


def test_module_tensor_device_uses_module_buffer_before_fallback() -> None:
    module = nn.Module()
    module.register_buffer("device_anchor", torch.empty(0))

    assert _module_tensor_device(module, torch.device("cuda")) == torch.device("cpu")


def _raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0]),
        node_names=("u", "v"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="u",
                dst_name="v",
                src_module_name="u",
                dst_module_name="v",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                read_matrix=torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
            ),
        ),
        num_nodes=2,
        num_edges=1,
    )


def _payload() -> EdgeShapeGroupPayload:
    return EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([0], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0], dtype=torch.long),
        source_clean=torch.tensor([[[[2.0, -1.0]]]]),
        source_corrupt=torch.tensor([[[[-1.0, 3.0]]]]),
        dest_grad=torch.tensor([[[[0.5, -2.0]]]]),
        position_mask=torch.tensor([[True]]),
    )


def _complete_raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0]),
        node_names=("u", "v"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="u",
                dst_name="v",
                src_module_name="u",
                dst_module_name="v",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
        ),
        num_nodes=2,
        num_edges=1,
    )


def _complete_payload() -> EdgeShapeGroupPayload:
    return EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([0], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0], dtype=torch.long),
        source_clean=torch.tensor([[[[1.0, 2.0]]]]),
        source_corrupt=torch.tensor([[[[5.0, 6.0]]]]),
        dest_grad=torch.tensor([[[[13.0, 14.0]]]]),
        position_mask=torch.tensor([[True]]),
        source_grad=torch.tensor([[[[11.0, 12.0]]]]),
        dest_clean=torch.tensor([[[[3.0, 4.0]]]]),
        dest_corrupt=torch.tensor([[[[7.0, 8.0]]]]),
    )


def _multi_edge_raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 2], [1, 3]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=("u0", "v0", "u1", "v1"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="u0",
                dst_name="v0",
                src_module_name="u0",
                dst_module_name="v0",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=2,
                dst_idx=3,
                src_name="u1",
                dst_name="v1",
                src_module_name="u1",
                dst_module_name="v1",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
        ),
        num_nodes=4,
        num_edges=2,
    )


def _multi_edge_payload() -> EdgeShapeGroupPayload:
    return EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([1, 0], dtype=torch.long),
        edge_source_state_indices=torch.tensor([1, 0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([1, 0], dtype=torch.long),
        source_clean=torch.tensor(
            [[[[1.0, 2.0], [101.0, 102.0]], [[3.0, 4.0], [103.0, 104.0]]]]
        ),
        source_corrupt=torch.tensor(
            [[[[5.0, 6.0], [105.0, 106.0]], [[7.0, 8.0], [107.0, 108.0]]]]
        ),
        dest_grad=torch.tensor(
            [[[[9.0, 10.0], [109.0, 110.0]], [[11.0, 12.0], [111.0, 112.0]]]]
        ),
        position_mask=torch.tensor([[True, False]], dtype=torch.bool),
        source_grad=torch.tensor(
            [[[[13.0, 14.0], [113.0, 114.0]], [[15.0, 16.0], [115.0, 116.0]]]]
        ),
        dest_clean=torch.tensor(
            [[[[17.0, 18.0], [117.0, 118.0]], [[19.0, 20.0], [119.0, 120.0]]]]
        ),
        dest_corrupt=torch.tensor(
            [[[[21.0, 22.0], [121.0, 122.0]], [[23.0, 24.0], [123.0, 124.0]]]]
        ),
    )


def _shared_source_raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 0], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=("src", "dst0", "dst1"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="src",
                dst_name="dst0",
                src_module_name="src",
                dst_module_name="dst0",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=0,
                dst_idx=2,
                src_name="src",
                dst_name="dst1",
                src_module_name="src",
                dst_module_name="dst1",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
        ),
        num_nodes=3,
        num_edges=2,
    )


def _shared_source_payload(*, disagree: bool = False) -> EdgeShapeGroupPayload:
    second_source_clean = [9.0, 9.0] if disagree else [1.0, 2.0]
    return EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0, 1], dtype=torch.long),
        source_clean=torch.tensor(
            [[[[1.0, 2.0]], [second_source_clean]]],
            dtype=torch.float32,
        ),
        source_corrupt=torch.tensor(
            [[[[3.0, 4.0]], [[3.0, 4.0]]]],
            dtype=torch.float32,
        ),
        dest_grad=torch.tensor(
            [[[[11.0, 12.0]], [[13.0, 14.0]]]],
            dtype=torch.float32,
        ),
        position_mask=torch.tensor([[True]], dtype=torch.bool),
        source_grad=torch.tensor(
            [[[[5.0, 6.0]], [[5.0, 6.0]]]],
            dtype=torch.float32,
        ),
        dest_clean=torch.tensor(
            [[[[21.0, 22.0]], [[23.0, 24.0]]]],
            dtype=torch.float32,
        ),
        dest_corrupt=torch.tensor(
            [[[[31.0, 32.0]], [[33.0, 34.0]]]],
            dtype=torch.float32,
        ),
    )


def _shared_source_raw_prompt_pool(*, disagree: bool = False) -> RawPromptPool:
    raw_graph = _shared_source_raw_graph()
    line_graph = DirectedLineGraph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        pivot_node_index=torch.empty((0,), dtype=torch.long),
        num_nodes=2,
    )
    payload = _shared_source_payload(disagree=disagree)
    return RawPromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        raw_graph=raw_graph,
        line_graph=line_graph,
        node_labels=raw_graph.ground_truth_mask,
        group_payloads=(payload,),
        position_mask=payload.position_mask,
        clean_inputs=torch.tensor([[1]], dtype=torch.long),
        corrupt_inputs=torch.tensor([[3]], dtype=torch.long),
    )


def _chain_raw_prompt_pool_with_no_edge_line_graph() -> RawPromptPool:
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=("src", "mid", "dst"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="src",
                dst_name="mid",
                src_module_name="src",
                dst_module_name="mid",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=1,
                dst_idx=2,
                src_name="mid",
                dst_name="dst",
                src_module_name="mid",
                dst_module_name="dst",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
        ),
        num_nodes=3,
        num_edges=2,
    )
    position_mask = torch.tensor([[True]], dtype=torch.bool)
    payload = EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0, 1], dtype=torch.long),
        source_clean=torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]]),
        source_corrupt=torch.tensor([[[[5.0, 6.0]], [[7.0, 8.0]]]]),
        source_grad=torch.tensor([[[[9.0, 10.0]], [[11.0, 12.0]]]]),
        dest_clean=torch.tensor([[[[3.0, 4.0]], [[13.0, 14.0]]]]),
        dest_corrupt=torch.tensor([[[[7.0, 8.0]], [[15.0, 16.0]]]]),
        dest_grad=torch.tensor([[[[11.0, 12.0]], [[17.0, 18.0]]]]),
        position_mask=position_mask,
    )
    stale_line_graph = DirectedLineGraph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        pivot_node_index=torch.empty((0,), dtype=torch.long),
        num_nodes=2,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    return RawPromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        raw_graph=raw_graph,
        line_graph=stale_line_graph,
        node_labels=raw_graph.ground_truth_mask,
        group_payloads=(payload,),
        position_mask=position_mask,
        clean_inputs=torch.tensor([[1]], dtype=torch.long),
        corrupt_inputs=torch.tensor([[3]], dtype=torch.long),
    )


def _multi_edge_raw_prompt_pool() -> RawPromptPool:
    raw_graph = _multi_edge_raw_graph()
    line_graph = DirectedLineGraph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        pivot_node_index=torch.empty((0,), dtype=torch.long),
        num_nodes=2,
    )
    return RawPromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        raw_graph=raw_graph,
        line_graph=line_graph,
        node_labels=raw_graph.ground_truth_mask,
        group_payloads=(_multi_edge_payload(),),
        position_mask=torch.tensor([[True, False]], dtype=torch.bool),
        clean_inputs=torch.tensor([[1, 2]], dtype=torch.long),
        corrupt_inputs=torch.tensor([[3, 4]], dtype=torch.long),
    )


def _with_two_valid_contexts(prompt_pool: RawPromptPool) -> RawPromptPool:
    position_mask = torch.tensor([[True, True]], dtype=torch.bool)
    return replace(
        prompt_pool,
        position_mask=position_mask,
        group_payloads=(
            replace(prompt_pool.group_payloads[0], position_mask=position_mask),
        ),
    )


def _two_group_raw_prompt_pool() -> RawPromptPool:
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0, 2], [1, 3]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=("u0", "v0", "u1", "v1"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="u0",
                dst_name="v0",
                src_module_name="u0",
                dst_module_name="v0",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=2,
                dst_idx=3,
                src_name="u1",
                dst_name="v1",
                src_module_name="u1",
                dst_module_name="v1",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.ones(1, 1),
                read_matrix=torch.ones(1, 1),
            ),
        ),
        num_nodes=4,
        num_edges=2,
    )
    line_graph = DirectedLineGraph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        pivot_node_index=torch.empty((0,), dtype=torch.long),
        num_nodes=2,
    )
    position_mask = torch.tensor([[True, False]], dtype=torch.bool)
    group_small = EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([1], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0], dtype=torch.long),
        source_clean=torch.tensor([[[[10.0], [110.0]]]]),
        source_corrupt=torch.tensor([[[[20.0], [120.0]]]]),
        dest_grad=torch.tensor([[[[30.0], [130.0]]]]),
        position_mask=position_mask,
        source_grad=torch.tensor([[[[40.0], [140.0]]]]),
        dest_clean=torch.tensor([[[[50.0], [150.0]]]]),
        dest_corrupt=torch.tensor([[[[60.0], [160.0]]]]),
    )
    group_wide = EdgeShapeGroupPayload(
        group_index=1,
        edge_indices=torch.tensor([0], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0], dtype=torch.long),
        source_clean=torch.tensor([[[[1.0, 2.0], [101.0, 102.0]]]]),
        source_corrupt=torch.tensor([[[[3.0, 4.0], [103.0, 104.0]]]]),
        dest_grad=torch.tensor([[[[5.0, 6.0], [105.0, 106.0]]]]),
        position_mask=position_mask,
        source_grad=torch.tensor([[[[7.0, 8.0], [107.0, 108.0]]]]),
        dest_clean=torch.tensor([[[[9.0, 10.0], [109.0, 110.0]]]]),
        dest_corrupt=torch.tensor([[[[11.0, 12.0], [111.0, 112.0]]]]),
    )
    return RawPromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        raw_graph=raw_graph,
        line_graph=line_graph,
        node_labels=raw_graph.ground_truth_mask,
        group_payloads=(group_small, group_wide),
        position_mask=position_mask,
        clean_inputs=torch.tensor([[1, 2]], dtype=torch.long),
        corrupt_inputs=torch.tensor([[3, 4]], dtype=torch.long),
    )


class _Config:
    input_dim = 4


class _Aligner:
    config = _Config()


class _Probe(FeatureAttentionMixin):
    def __init__(self) -> None:
        self.feature_creation = FEATURE_CREATION_RAW
        self.aligner = _Aligner()


class _CaptureContextAligner(nn.Module):
    def __init__(
        self,
        output_dim: int,
        *,
        embedding_offset: int = 0,
        max_batch_size: int | None = 8,
        max_feature_axis_attention_score_elements: int = 1_250_000_000,
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            input_dim=int(output_dim),
            max_batch_size=max_batch_size,
            max_feature_axis_attention_score_elements=(
                int(max_feature_axis_attention_score_elements)
            ),
            resolved_num_heads=int(num_heads),
        )
        self.embedding_offset = int(embedding_offset)
        self.calls: list[dict[str, torch.Tensor | None]] = []

    def feature_positional_embeddings_for_ids(
        self,
        feature_ids: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return (feature_ids + self.embedding_offset).to(dtype=dtype).unsqueeze(-1).expand(
            *feature_ids.shape,
            int(self.config.input_dim),
        )

    def align_context_feature_tensor(
        self,
        features: torch.Tensor,
        *,
        position_mask: torch.Tensor,
        feature_embeddings: torch.Tensor | None = None,
        feature_embedding_chunker=None,
        feature_embedding_requires_grad: bool = False,
    ) -> torch.Tensor:
        del feature_embedding_requires_grad
        if feature_embeddings is None and feature_embedding_chunker is not None:
            object_indices = torch.arange(
                int(features.shape[2]),
                dtype=torch.long,
                device=features.device,
            )
            feature_embeddings = feature_embedding_chunker(
                object_indices,
                0,
                int(features.shape[-1]),
                features.dtype,
                features.device,
            )
        self.calls.append(
            {
                "features": features.detach().clone(),
                "position_mask": position_mask.detach().clone(),
                "feature_embeddings": (
                    None if feature_embeddings is None else feature_embeddings.detach().clone()
                ),
            }
        )
        output = torch.zeros(
            *features.shape[:-1],
            int(self.config.input_dim),
            dtype=features.dtype,
            device=features.device,
        )
        keep = min(int(features.shape[-1]), int(self.config.input_dim))
        output[..., :keep] = features[..., :keep]
        return output


class _CaptureLineGraphLearner(nn.Module):
    def __init__(self, *, input_dim: int, config: object | None = None) -> None:
        super().__init__()
        del config
        self.input_dim = int(input_dim)
        self.last_pool: DensePromptPool | None = None
        self.last_reduce: str | None = None
        self.last_context_features: torch.Tensor | None = None
        self.last_edge_index: torch.Tensor | None = None
        self.context_batches: list[torch.Tensor] = []
        self.context_batch_sizes: list[int] = []
        self.model = nn.Linear(1, 1)
        self.output_head = nn.Identity()
        self._reducer = _identity_reducer(int(input_dim))

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self._reducer

    def prompt_pool_device(self) -> torch.device:
        return next(self.model.parameters()).device

    def prompt_pool_must_preserve_full_context_batch(self) -> bool:
        return False

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: torch.Tensor,
    ) -> int:
        del num_nodes, edge_index
        return max(1, int(num_contexts))

    def encode_prompt_pool_context_batch(
        self,
        context_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.context_batch_sizes.append(int(context_features.shape[0]))
        self.last_edge_index = edge_index.detach().clone()
        captured = context_features.detach().clone()
        self.context_batches.append(captured)
        self.last_context_features = (
            captured
            if self.last_context_features is None
            else torch.cat((self.last_context_features, captured), dim=0)
        )
        return context_features, []

    def score_prompt_pool_hidden(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.output_head(pooled_hidden)

    def forward_prompt_pool(
        self,
        prompt_pool: DensePromptPool,
        *,
        reduce: str = "mean",
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.last_pool = prompt_pool
        self.last_reduce = reduce
        return torch.zeros((prompt_pool.dense_features.shape[2], 1)), []


class _CaptureComponentGraphLearner(nn.Module):
    def __init__(self, *, input_dim: int) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.model_anchor = nn.Linear(1, 1)
        self.output_head = nn.Identity()
        self._reducer = _identity_reducer(self.input_dim)
        self.context_batch_sizes: list[int] = []
        self.last_node_features: torch.Tensor | None = None
        self.last_message_edge_index: torch.Tensor | None = None
        self.last_component_edge_index: torch.Tensor | None = None

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self._reducer

    def prompt_pool_device(self) -> torch.device:
        return next(self.model_anchor.parameters()).device

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: torch.Tensor,
    ) -> int:
        del num_nodes, edge_index
        return max(1, int(num_contexts))

    def encode_component_prompt_pool_context_batch(
        self,
        node_features: torch.Tensor,
        *,
        message_edge_index: torch.Tensor,
        component_edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.context_batch_sizes.append(int(node_features.shape[0]))
        self.last_node_features = node_features.detach().clone()
        self.last_message_edge_index = message_edge_index.detach().clone()
        self.last_component_edge_index = component_edge_index.detach().clone()
        endpoints = component_edge_index.to(
            device=node_features.device,
            dtype=torch.long,
        )
        source = node_features.index_select(1, endpoints[0])
        destination = node_features.index_select(1, endpoints[1])
        return source + 10.0 * destination, []

    def score_prompt_pool_hidden(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.output_head(pooled_hidden)


class _ContractLineGraphLearner(_CaptureLineGraphLearner):
    def __init__(self, *, input_dim: int, config: object | None = None) -> None:
        super().__init__(input_dim=input_dim, config=config)
        del self.output_head
        self.events: list[str] = []
        self.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=int(input_dim),
            out_channels=1,
        )
        self.component_edge_readout = IdentityComponentEdgeReadout(int(input_dim))

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self.component_edge_pipeline.prompt_pool_reducer()

    def encode_prompt_pool_context_batch(
        self,
        context_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.events.append("graph_learning")
        hidden, auxiliary_outputs = super().encode_prompt_pool_context_batch(
            context_features,
            edge_index,
        )
        return self.component_edge_readout(hidden), auxiliary_outputs

    def score_prompt_pool_hidden(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.component_edge_pipeline.score(pooled_hidden)


class _StreamingLineGraphLearner(_CaptureLineGraphLearner):
    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        num_nodes: int,
        edge_index: torch.Tensor,
    ) -> int:
        del num_contexts, num_nodes, edge_index
        return 1


class _FullContextLineGraphLearner(_CaptureLineGraphLearner):
    def __init__(self, *, input_dim: int, config: object | None = None) -> None:
        super().__init__(input_dim=input_dim, config=config)
        self.config = DAGformerConfig(dropout=0.1, use_edge_loss=False)


class _FactorizedTopologyCaptureLineGraphLearner(_CaptureLineGraphLearner):
    _factorized_prompt_pool_kwargs = (
        DAGformerLineGraphClassifier._factorized_prompt_pool_kwargs
    )
    prompt_pool_topology_kwargs = (
        DAGformerLineGraphClassifier.prompt_pool_topology_kwargs
    )

    def __init__(self, *, input_dim: int, config: object | None = None) -> None:
        super().__init__(input_dim=input_dim, config=config)
        self.config = SimpleNamespace(attention_backend="factorized")
        self.last_topology_kwargs: dict[str, object] | None = None

    def encode_prompt_pool_context_batch(
        self,
        context_features: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        graph_connectivity: str,
        topological_order: torch.Tensor | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.last_topology_kwargs = {
            "graph_connectivity": graph_connectivity,
            "topological_order": topological_order,
        }
        return super().encode_prompt_pool_context_batch(
            context_features,
            edge_index,
        )


class _CaptureHeterographLearner(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        config: object | None = None,
        use_node_type_embedding: bool = False,
    ) -> None:
        super().__init__()
        self.use_node_type_embedding = bool(use_node_type_embedding)
        self.last_call: dict[str, object] | None = None
        self.context_batch_sizes: list[int] = []
        self.model_anchor = nn.Linear(1, 1)
        self.output_head = nn.Identity()
        reducer = _identity_reducer(int(input_dim))
        self._reducer = reducer
        self.backbone = SimpleNamespace(
            model=self.model_anchor,
        )

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        structural_graph: object,
    ) -> int:
        del structural_graph
        return max(1, int(num_contexts))

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self._reducer

    def prompt_pool_device(self) -> torch.device:
        return next(self.model_anchor.parameters()).device

    def prompt_pool_must_preserve_full_context_batch(self) -> bool:
        return False

    def encode_structural_prompt_pool_context_batch(
        self,
        structural_graph: object,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.context_batch_sizes.append(int(node_features.shape[0]))
        self.last_call = {
            "structural_graph": structural_graph,
            "node_features": node_features.detach().clone(),
            "edge_features": edge_features.detach().clone(),
            "position_mask": torch.ones(
                (int(node_features.shape[0]), 1),
                dtype=torch.bool,
                device=node_features.device,
            ),
            "reduce": "streamed",
        }
        return edge_features, []

    def score_prompt_pool_hidden(
        self,
        pooled_hidden: torch.Tensor,
    ) -> torch.Tensor:
        return self.output_head(pooled_hidden)

    def forward_structural_heterograph_prompt_features(
        self,
        *,
        structural_graph: object,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        position_mask: torch.Tensor,
        reduce: str = "mean",
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.last_call = {
            "structural_graph": structural_graph,
            "node_features": node_features.detach().clone(),
            "edge_features": edge_features.detach().clone(),
            "position_mask": position_mask.detach().clone(),
            "reduce": reduce,
        }
        return torch.zeros((edge_features.shape[2], 1)), []


class _ContractHeterographLearner(_CaptureHeterographLearner):
    def __init__(
        self,
        *,
        input_dim: int,
        config: object | None = None,
        use_node_type_embedding: bool = False,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            config=config,
            use_node_type_embedding=use_node_type_embedding,
        )
        del self.output_head
        self.events: list[str] = []
        self.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=int(input_dim),
            out_channels=1,
        )
        self.component_edge_readout = IndexedComponentEdgeReadout(int(input_dim))

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self.component_edge_pipeline.prompt_pool_reducer()

    def encode_structural_prompt_pool_context_batch(
        self,
        structural_graph: object,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.events.append("graph_learning")
        super().encode_structural_prompt_pool_context_batch(
            structural_graph,
            node_features,
            edge_features,
        )
        hidden = edge_features.new_zeros(
            int(edge_features.shape[0]),
            int(structural_graph.num_nodes),
            int(edge_features.shape[-1]),
        )
        hidden[:, structural_graph.original_node_indices] = node_features
        hidden[:, structural_graph.edge_node_indices] = edge_features
        return self.component_edge_readout(
            hidden,
            component_edge_indices=structural_graph.edge_node_indices,
        ), []

    def score_prompt_pool_hidden(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.component_edge_pipeline.score(pooled_hidden)


def _identity_deepsets_pool(feature_dim: int) -> DeepSetsPool:
    pool = DeepSetsPool(feature_dim)
    with torch.no_grad():
        pool.phi.weight.copy_(torch.eye(feature_dim))
        pool.phi.bias.zero_()
        pool.rho.weight.copy_(torch.eye(feature_dim))
        pool.rho.bias.zero_()
    return pool


def _identity_reducer(feature_dim: int) -> PromptPoolDeepSetsReducer:
    return PromptPoolDeepSetsReducer(
        position_pool=_identity_deepsets_pool(feature_dim),
        support_pool=_identity_deepsets_pool(feature_dim),
    )


class _StreamingHeterographLearner(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        config: object | None = None,
        use_node_type_embedding: bool = False,
    ) -> None:
        super().__init__()
        del config
        self.use_node_type_embedding = bool(use_node_type_embedding)
        self.input_dim = int(input_dim)
        self.output_head = nn.Identity()
        self.model_anchor = nn.Linear(1, 1)
        reducer = _identity_reducer(int(input_dim))
        self._reducer = reducer
        self.backbone = SimpleNamespace(
            model=self.model_anchor,
        )
        self.context_batch_sizes: list[int] = []

    def prompt_pool_context_chunk_size(
        self,
        *,
        num_contexts: int,
        structural_graph: object,
    ) -> int:
        del num_contexts, structural_graph
        return 1

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self._reducer

    def prompt_pool_device(self) -> torch.device:
        return next(self.model_anchor.parameters()).device

    def prompt_pool_must_preserve_full_context_batch(self) -> bool:
        return False

    def encode_structural_prompt_pool_context_batch(
        self,
        structural_graph: object,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.context_batch_sizes.append(int(node_features.shape[0]))
        return edge_features, []

    def score_prompt_pool_hidden(
        self,
        pooled_hidden: torch.Tensor,
    ) -> torch.Tensor:
        return self.output_head(pooled_hidden)

    def forward_structural_heterograph_prompt_features(
        self,
        *,
        structural_graph: object,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        position_mask: torch.Tensor,
        reduce: str = "mean",
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        batch_size, num_positions = map(int, position_mask.shape)
        hidden = torch.zeros(
            batch_size,
            num_positions,
            int(structural_graph.num_nodes),
            int(node_features.shape[-1]),
            dtype=node_features.dtype,
            device=node_features.device,
        )
        hidden[:, :, structural_graph.original_node_indices.to(device=hidden.device)] = node_features
        hidden[:, :, structural_graph.edge_node_indices.to(device=hidden.device)] = edge_features
        pooled = self.prompt_pool_reducer().pool_graph_slice_states(
            hidden,
            position_mask=position_mask,
            reduce=reduce,
        )
        return pooled.index_select(
            0,
            structural_graph.edge_node_indices.to(device=pooled.device),
        ), []


class _FullContextHeterographLearner(_CaptureHeterographLearner):
    def __init__(
        self,
        *,
        input_dim: int,
        config: object | None = None,
        use_node_type_embedding: bool = False,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            config=config,
            use_node_type_embedding=use_node_type_embedding,
        )
        self.backbone.config = DAGformerConfig(dropout=0.1, use_edge_loss=False)


class _GradientContextAligner(nn.Module):
    def __init__(
        self,
        output_dim: int,
        *,
        max_batch_size: int | None = 8,
        max_feature_axis_attention_score_elements: int = 1_250_000_000,
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            input_dim=int(output_dim),
            max_batch_size=max_batch_size,
            max_feature_axis_attention_score_elements=(
                int(max_feature_axis_attention_score_elements)
            ),
            resolved_num_heads=int(num_heads),
        )
        self.scale = nn.Parameter(torch.tensor(0.5))

    def feature_positional_embeddings_for_ids(
        self,
        feature_ids: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return feature_ids.to(dtype=dtype).unsqueeze(-1).expand(
            *feature_ids.shape,
            int(self.config.input_dim),
        )

    def align_context_feature_tensor(
        self,
        features: torch.Tensor,
        *,
        position_mask: torch.Tensor,
        feature_embeddings: torch.Tensor | None = None,
        feature_embedding_chunker=None,
        feature_embedding_requires_grad: bool = False,
    ) -> torch.Tensor:
        del position_mask, feature_embedding_requires_grad
        if feature_embeddings is None and feature_embedding_chunker is not None:
            object_indices = torch.arange(
                int(features.shape[2]),
                dtype=torch.long,
                device=features.device,
            )
            feature_embeddings = feature_embedding_chunker(
                object_indices,
                0,
                int(features.shape[-1]),
                features.dtype,
                features.device,
            )
        output = features.sum(dim=-1, keepdim=True).expand(
            *features.shape[:-1],
            int(self.config.input_dim),
        )
        output = output * self.scale
        if feature_embeddings is not None:
            output = output + 0.01 * feature_embeddings.mean(dim=-2).unsqueeze(0).unsqueeze(0)
        return output


class _GradientHeterographLearner(_CaptureHeterographLearner):
    def encode_structural_prompt_pool_context_batch(
        self,
        structural_graph: object,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.context_batch_sizes.append(int(node_features.shape[0]))
        node_summary = node_features.mean(dim=1, keepdim=True)
        edge_hidden = edge_features + node_summary
        return edge_hidden, []


class _FullContextGradientHeterographLearner(_GradientHeterographLearner):
    def __init__(
        self,
        *,
        input_dim: int,
        config: object | None = None,
        use_node_type_embedding: bool = False,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            config=config,
            use_node_type_embedding=use_node_type_embedding,
        )
        self.backbone.config = DAGformerConfig(dropout=0.1, use_edge_loss=False)


def _graph_learner_input_dim(
    *,
    input_dim: int,
    aligner_config: FeatureAttentionConfig | None,
    slot_role_ids: tuple[int, ...],
) -> int:
    _, graph_input_dim = feature_attention_adapter._infer_role_slot_config(
        input_dim=int(input_dim),
        aligner_config=aligner_config,
        slot_role_ids=slot_role_ids,
    )
    return int(graph_input_dim)


def FeatureAttentionLineGraphClassifier(
    **kwargs: object,
) -> _FeatureAttentionLineGraphClassifier:
    params = dict(kwargs)
    if "graph_learner" not in params:
        params["graph_learner"] = dagformer_adapter.DAGformerLineGraphClassifier(
            input_dim=_graph_learner_input_dim(
                input_dim=int(params["input_dim"]),
                aligner_config=params.get("aligner_config"),
                slot_role_ids=feature_attention_adapter._line_graph_slot_role_ids(
                    str(params["feature_creation"])
                ),
            )
        )
    return _FeatureAttentionLineGraphClassifier(**params)


def FeatureAttentionHeterographClassifier(
    **kwargs: object,
) -> _FeatureAttentionHeterographClassifier:
    params = dict(kwargs)
    if "graph_learner" not in params:
        learner_cls = dagformer_adapter.StructuralHeterographDAGformerClassifier
        params["graph_learner"] = learner_cls(
            input_dim=_graph_learner_input_dim(
                input_dim=int(params["input_dim"]),
                aligner_config=params.get("aligner_config"),
                slot_role_ids=feature_attention_adapter._heterograph_slot_role_ids(
                    str(params["feature_creation"])
                ),
            ),
            use_node_type_embedding=False,
        )
    return _FeatureAttentionHeterographClassifier(**params)


def _patch_classifier_dependencies(monkeypatch: pytest.MonkeyPatch, *, output_dim: int) -> list[_CaptureContextAligner]:
    aligners: list[_CaptureContextAligner] = []

    def _make_capture_aligner(config: FeatureAttentionConfig) -> _CaptureContextAligner:
        aligner = _CaptureContextAligner(
            output_dim=output_dim,
            embedding_offset=1000 * len(aligners),
            max_batch_size=config.max_batch_size,
            max_feature_axis_attention_score_elements=(
                config.max_feature_axis_attention_score_elements
            ),
            num_heads=1 if config.num_heads is None else int(config.num_heads),
        )
        aligners.append(aligner)
        return aligner

    monkeypatch.setattr(feature_attention_adapter, "_make_aligner", _make_capture_aligner)
    monkeypatch.setattr(
        dagformer_adapter,
        "DAGformerLineGraphClassifier",
        _CaptureLineGraphLearner,
    )
    monkeypatch.setattr(
        dagformer_adapter,
        "StructuralHeterographDAGformerClassifier",
        _CaptureHeterographLearner,
    )
    return aligners


@pytest.mark.parametrize(
    ("no_edges", "expected_message_edges"),
    ((False, 2), (True, 0)),
)
def test_feature_attention_component_graph_preserves_readout_inventory_and_controls_messages(
    monkeypatch: pytest.MonkeyPatch,
    no_edges: bool,
    expected_message_edges: int,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=_TEST_ROLE_DIM)
    prompt_pool = (
        _chain_raw_prompt_pool_with_no_edge_line_graph()
        if no_edges
        else _multi_edge_raw_prompt_pool()
    )
    graph_learner = _CaptureComponentGraphLearner(
        input_dim=_TEST_COMPONENT_NODE_INPUT_DIM,
    )
    model = FeatureAttentionComponentGraphClassifier(
        input_dim=_TEST_COMPONENT_NODE_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        graph_learner=graph_learner,
        aligner_config=FeatureAttentionConfig(
            output_dim=_TEST_ROLE_DIM,
            max_batch_size=1,
        ),
    )

    logits, auxiliary_outputs = model.forward_prompt_pool(
        prompt_pool,
        reduce="mean",
    )

    assert model.graph_slot_role_ids == (0, 1, 2)
    assert graph_learner.last_node_features is not None
    assert tuple(graph_learner.last_node_features.shape) == (
        1,
        prompt_pool.raw_graph.num_nodes,
        _TEST_COMPONENT_NODE_INPUT_DIM,
    )
    assert graph_learner.last_message_edge_index is not None
    assert tuple(graph_learner.last_message_edge_index.shape) == (
        2,
        expected_message_edges,
    )
    assert graph_learner.last_component_edge_index is not None
    assert torch.equal(
        graph_learner.last_component_edge_index,
        prompt_pool.raw_graph.edge_index,
    )
    assert tuple(logits.shape) == (
        prompt_pool.raw_graph.num_edges,
        _TEST_COMPONENT_NODE_INPUT_DIM,
    )
    assert auxiliary_outputs == []


def test_feature_attention_component_graph_excludes_rich_edge_operator_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=_TEST_ROLE_DIM)
    prompt_pool = _multi_edge_raw_prompt_pool()
    graph_learner = _CaptureComponentGraphLearner(
        input_dim=_TEST_COMPONENT_NODE_INPUT_DIM,
    )
    model = FeatureAttentionComponentGraphClassifier(
        input_dim=_TEST_COMPONENT_NODE_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        graph_learner=graph_learner,
        aligner_config=FeatureAttentionConfig(
            output_dim=_TEST_ROLE_DIM,
            max_batch_size=1,
        ),
    ).eval()
    changed_records = tuple(
        replace(
            record,
            write_matrix=record.write_matrix * 7.0,
            read_matrix=record.read_matrix * -3.0,
        )
        for record in prompt_pool.raw_graph.edge_records
    )
    changed_pool = replace(
        prompt_pool,
        raw_graph=replace(
            prompt_pool.raw_graph,
            edge_records=changed_records,
        ),
    )

    with torch.no_grad():
        reference_logits, _ = model.forward_prompt_pool(prompt_pool)
        changed_logits, _ = model.forward_prompt_pool(changed_pool)

    assert torch.equal(changed_logits, reference_logits)


_EXPECTED_COMPONENT_EDGE_PIPELINE_EVENTS = (
    "graph_learning",
    "component_edge_readout",
    "position_phi",
    "position_rho",
    "support_phi",
    "support_rho",
    "classifier",
)


def _register_component_edge_pipeline_hooks(
    learner: _ContractLineGraphLearner | _ContractHeterographLearner,
) -> list[torch.utils.hooks.RemovableHandle]:
    pipeline = learner.component_edge_pipeline
    stages = (
        (learner.component_edge_readout, "component_edge_readout"),
        (pipeline.position_pool.phi, "position_phi"),
        (pipeline.position_pool.rho, "position_rho"),
        (pipeline.support_pool.phi, "support_phi"),
        (pipeline.support_pool.rho, "support_rho"),
        (pipeline.classifier, "classifier"),
    )
    return [
        module.register_forward_hook(
            lambda _module, _inputs, _output, stage=stage: learner.events.append(stage)
        )
        for module, stage in stages
    ]


def test_feature_attention_line_wrapper_uses_one_ordered_shared_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    monkeypatch.setattr(
        dagformer_adapter,
        "DAGformerLineGraphClassifier",
        _ContractLineGraphLearner,
    )
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    ).eval()
    handles = _register_component_edge_pipeline_hooks(model.graph_learner)

    logits, auxiliary_outputs = model.forward_prompt_pool(
        _multi_edge_raw_prompt_pool(),
        reduce="mean",
    )
    for handle in handles:
        handle.remove()

    assert tuple(model.graph_learner.events) == (
        _EXPECTED_COMPONENT_EDGE_PIPELINE_EVENTS
    )
    assert tuple(logits.shape) == (2, 1)
    assert auxiliary_outputs == []


def test_feature_attention_heterograph_wrapper_uses_one_ordered_shared_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    monkeypatch.setattr(
        dagformer_adapter,
        "StructuralHeterographDAGformerClassifier",
        _ContractHeterographLearner,
    )
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    ).eval()
    handles = _register_component_edge_pipeline_hooks(model.graph_learner)

    logits, auxiliary_outputs = model.forward_prompt_pool(
        _multi_edge_raw_prompt_pool(),
        reduce="mean",
    )
    for handle in handles:
        handle.remove()

    assert tuple(model.graph_learner.events) == (
        _EXPECTED_COMPONENT_EDGE_PIPELINE_EVENTS
    )
    assert tuple(logits.shape) == (2, 1)
    assert auxiliary_outputs == []


def test_line_feature_attention_forwards_factorized_complete_topology(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=_TEST_ROLE_DIM)
    base_pool = _multi_edge_raw_prompt_pool()
    implicit_complete_line_graph = build_directed_line_graph(
        base_pool.raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        materialize_complete_dag=False,
    )
    prompt_pool = replace(
        base_pool,
        line_graph=implicit_complete_line_graph,
    )
    graph_learner = _FactorizedTopologyCaptureLineGraphLearner(
        input_dim=_TEST_RAW_INPUT_DIM,
    )
    model = _FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        graph_learner=graph_learner,
        aligner_config=FeatureAttentionConfig(
            output_dim=_TEST_ROLE_DIM,
            max_batch_size=1,
        ),
    )

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert graph_learner.last_edge_index is not None
    assert graph_learner.last_edge_index.numel() == 0
    assert graph_learner.last_topology_kwargs is not None
    assert (
        graph_learner.last_topology_kwargs["graph_connectivity"]
        == GRAPH_CONNECTIVITY_COMPLETE_DAG
    )
    assert torch.equal(
        graph_learner.last_topology_kwargs["topological_order"],
        implicit_complete_line_graph.topological_order,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_token_position_context_coefficients_materialize_on_compute_device() -> None:
    payload = EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([0], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0], dtype=torch.long),
        source_clean=None,
        source_corrupt=None,
        dest_grad=torch.tensor([[[[0.5, 1.5], [2.5, 3.5]]]]),
        position_mask=torch.tensor([[True, True]], dtype=torch.bool),
        source_clean_token_ids=torch.tensor([[1, 2]], dtype=torch.long),
        source_corrupt_token_ids=torch.tensor([[0, 1]], dtype=torch.long),
        source_vocab_size=3,
        source_pos_size=2,
    )

    selected = feature_attention_adapter._select_payload_group_contexts(
        payload,
        torch.tensor([0, 1], dtype=torch.long, device="cuda"),
        num_positions=2,
        compute_device=torch.device("cuda"),
    )

    assert selected.dest_grad.device.type == "cpu"
    assert selected.position_mask.device.type == "cuda"
    assert selected.source_clean is not None
    assert selected.source_corrupt is not None
    assert selected.source_clean.device.type == "cuda"
    assert selected.source_corrupt.device.type == "cuda"
    torch.testing.assert_close(
        selected.source_clean[:, 0],
        torch.tensor(
            [[0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0]],
            device="cuda",
        ),
    )


def _raw_cuda_training_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    representation: str,
    graph_connectivity: str,
) -> SimpleNamespace:
    aligners: list[_GradientContextAligner] = []

    def _make_gradient_aligner(config: FeatureAttentionConfig) -> _GradientContextAligner:
        aligner = _GradientContextAligner(
            output_dim=_TEST_ROLE_DIM,
            max_batch_size=config.max_batch_size,
        )
        aligners.append(aligner)
        return aligner

    monkeypatch.setattr(
        feature_attention_adapter,
        "_make_aligner",
        _make_gradient_aligner,
    )
    base_pool = _multi_edge_raw_prompt_pool()
    base_payload = base_pool.group_payloads[0]
    payload = replace(
        base_payload,
        source_clean=base_payload.source_clean.clone().requires_grad_(True),
        source_corrupt=base_payload.source_corrupt.clone().requires_grad_(True),
        dest_grad=base_payload.dest_grad.clone().requires_grad_(True),
        source_grad=base_payload.source_grad.clone().requires_grad_(True),
        dest_clean=base_payload.dest_clean.clone().requires_grad_(True),
        dest_corrupt=base_payload.dest_corrupt.clone().requires_grad_(True),
    )
    prompt_pool = replace(
        base_pool,
        line_graph=build_directed_line_graph(
            base_pool.raw_graph,
            graph_connectivity=graph_connectivity,
        ),
        group_payloads=(payload,),
    )
    if representation == "line":
        graph_learner = DirGNNLineGraphClassifier(
            input_dim=_TEST_RAW_INPUT_DIM,
            config=DirGNNConfig(
                hidden_channels=4,
                out_channels=1,
                num_layers=1,
                dropout=0.0,
                max_context_edges_per_batch=0,
            ),
        )
        graph_input_devices: list[torch.device] = []
        original_encode = graph_learner.encode_prompt_pool_context_batch

        def _capture_line_graph_inputs(
            context_features: torch.Tensor,
            edge_index: torch.Tensor,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            graph_input_devices.append(context_features.device)
            return original_encode(context_features, edge_index)

        graph_learner.encode_prompt_pool_context_batch = _capture_line_graph_inputs
        model = _FeatureAttentionLineGraphClassifier(
            input_dim=_TEST_RAW_INPUT_DIM,
            feature_creation=FEATURE_CREATION_RAW,
            graph_learner=graph_learner,
            aligner_config=FeatureAttentionConfig(
                output_dim=_TEST_ROLE_DIM,
                max_batch_size=1,
            ),
        )
    else:
        graph_learner = StructuralHeterographDirGNNClassifier(
            input_dim=_TEST_RAW_INPUT_DIM,
            config=DirGNNConfig(
                hidden_channels=4,
                out_channels=1,
                num_layers=1,
                dropout=0.0,
                max_context_edges_per_batch=0,
            ),
            use_node_type_embedding=False,
        )
        graph_input_devices = []
        original_encode = graph_learner.encode_structural_prompt_pool_context_batch

        def _capture_heterograph_inputs(
            structural_graph: object,
            node_features: torch.Tensor,
            edge_features: torch.Tensor,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            graph_input_devices.extend(
                (node_features.device, edge_features.device)
            )
            return original_encode(
                structural_graph,
                node_features,
                edge_features,
            )

        graph_learner.encode_structural_prompt_pool_context_batch = (
            _capture_heterograph_inputs
        )
        model = _FeatureAttentionHeterographClassifier(
            input_dim=_TEST_RAW_INPUT_DIM,
            feature_creation=FEATURE_CREATION_RAW,
            graph_learner=graph_learner,
            aligner_config=FeatureAttentionConfig(
                output_dim=_TEST_ROLE_DIM,
                max_batch_size=1,
            ),
        )

    return SimpleNamespace(
        aligners=aligners,
        graph_input_devices=graph_input_devices,
        model=model.to("cuda").train(),
        payload=payload,
        prompt_pool=prompt_pool,
    )


def _configure_profile_jsonl(
    monkeypatch: pytest.MonkeyPatch,
    profile_path: Path,
) -> None:
    for variable in (
        "MI_MEMORY_PROFILE",
        "MI_PROFILE",
        "MI_PROFILE_PATH",
        "MI_PROFILE_MAX_DEPTH",
        "MI_PROFILE_MAX_TENSOR_ITEMS",
        "MI_PROFILE_STAGE_INTERVAL_S",
        "MI_PROFILE_SAMPLE_INTERVAL_S",
        "MI_PROFILE_INTERVAL_S",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_JSONL", str(profile_path))
    monkeypatch.setenv("MI_PROFILE_STDOUT", "0")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("representation", ("line", "heterograph"))
@pytest.mark.parametrize(
    "graph_connectivity",
    (GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES),
)
def test_raw_feature_attention_streams_cpu_payload_into_cuda_training(
    monkeypatch: pytest.MonkeyPatch,
    representation: str,
    graph_connectivity: str,
) -> None:
    case = _raw_cuda_training_case(
        monkeypatch,
        representation=representation,
        graph_connectivity=graph_connectivity,
    )
    aligners = case.aligners
    graph_input_devices = case.graph_input_devices
    model = case.model
    payload = case.payload
    prompt_pool = case.prompt_pool
    assert prompt_pool.position_mask.device.type == "cpu"
    assert payload.dest_grad.device.type == "cpu"

    original_bmm = torch.bmm
    original_transport = feature_attention_adapter._edge_operator_transports
    inside_transport = False
    transport_bmm_devices: list[tuple[torch.device, torch.device]] = []

    def _capture_bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if inside_transport:
            transport_bmm_devices.append((left.device, right.device))
        return original_bmm(left, right)

    def _capture_transport(*args: object, **kwargs: object):
        nonlocal inside_transport
        inside_transport = True
        try:
            return original_transport(*args, **kwargs)
        finally:
            inside_transport = False

    monkeypatch.setattr(feature_attention_adapter.torch, "bmm", _capture_bmm)
    monkeypatch.setattr(
        feature_attention_adapter,
        "_edge_operator_transports",
        _capture_transport,
    )
    logits, edge_losses = model.forward_prompt_pool(prompt_pool, reduce="mean")
    logits.square().sum().backward()

    assert edge_losses == []
    assert logits.device.type == "cuda"
    assert transport_bmm_devices
    assert all(
        left.type == "cuda" and right.type == "cuda"
        for left, right in transport_bmm_devices
    )
    assert len(aligners) == 1
    assert aligners[0].scale.grad is not None
    assert aligners[0].scale.grad.device.type == "cuda"
    assert model.feature_role_embeddings.weight.grad is not None
    assert model.feature_role_embeddings.weight.grad.device.type == "cuda"
    differentiable_payload_roles = [
        "source_clean",
        "source_corrupt",
        "dest_grad",
    ]
    if representation == "heterograph":
        differentiable_payload_roles.extend(
            ("source_grad", "dest_clean", "dest_corrupt")
        )
    for attr in differentiable_payload_roles:
        gradient = getattr(payload, attr).grad
        assert gradient is not None
        assert gradient.device.type == "cpu"
        assert torch.isfinite(gradient).all()
    assert graph_input_devices
    assert all(device.type == "cuda" for device in graph_input_devices)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("representation", ("line", "heterograph"))
def test_raw_feature_attention_cuda_profile_jsonl_forward_backward(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    representation: str,
) -> None:
    profile_path = tmp_path / f"raw_{representation}_cuda_profile.jsonl"
    _configure_profile_jsonl(monkeypatch, profile_path)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        case = _raw_cuda_training_case(
            monkeypatch,
            representation=representation,
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        )
    model = case.model
    payload = case.payload
    prompt_pool = case.prompt_pool
    required_payload_roles = ["source_clean", "source_corrupt", "dest_grad"]
    if representation == "heterograph":
        required_payload_roles.extend(
            ("source_grad", "dest_clean", "dest_corrupt")
        )

    first_logits, first_edge_losses = model.forward_prompt_pool(
        prompt_pool,
        reduce="mean",
    )
    first_logits.sum().backward()
    assert first_edge_losses == []
    model.zero_grad(set_to_none=True)
    for role in required_payload_roles:
        getattr(payload, role).grad = None

    original_item = torch.Tensor.item
    original_tolist = torch.Tensor.tolist
    original_cpu = torch.Tensor.cpu
    original_numpy = torch.Tensor.numpy
    original_to = torch.Tensor.to
    original_check = feature_attention_adapter._checked_host_scalar_condition
    structural_validation_boundaries = {
        "Grouped raw chunk state-index validation",
        "Grouped raw destination state-index validation",
        "Grouped raw destination-gradient state-index validation",
        "Grouped raw source-clean state-index validation",
        "Grouped raw source-corrupt state-index validation",
        "Grouped raw source-gradient state-index validation",
        "encoded feature object-index validation",
        "feature-attention context-index validation",
        "raw payload position-mask validation",
    }
    cuda_validation_boundaries = {
        "component-node duplicate-observation validation",
        "feature_attention tabpfn canonical raw edges role=w_clean finite raw-feature validation",
        "feature_attention tabpfn canonical raw edges role=w_corrupt finite raw-feature validation",
        "feature_attention tabpfn canonical raw edges role=wt_grad finite raw-feature validation",
        "feature_attention tabpfn canonical raw nodes role=clean finite raw-feature validation",
        "feature_attention tabpfn canonical raw nodes role=corrupt finite raw-feature validation",
        "feature_attention tabpfn canonical raw nodes role=gradient finite raw-feature validation",
    }
    approved_validation_boundaries = (
        structural_validation_boundaries | cuda_validation_boundaries
    )
    validation_checks: list[tuple[str, torch.Tensor]] = []

    def _read_approved_validation_scalar(
        condition: torch.Tensor,
        *,
        message: str,
        boundary: str,
    ) -> None:
        if boundary not in approved_validation_boundaries:
            raise AssertionError(
                f"unapproved CUDA host-scalar validation boundary: {boundary}"
            )
        validation_checks.append((boundary, condition))
        with monkeypatch.context() as scalar_read:
            scalar_read.setattr(torch.Tensor, "to", original_to)
            scalar_read.setattr(torch.Tensor, "item", original_item)
            original_check(condition, message=message, boundary=boundary)

    def _reject_cuda_item(values: torch.Tensor, *args: object, **kwargs: object):
        if values.device.type == "cuda":
            raise AssertionError("second raw CUDA forward read a device scalar on the host")
        return original_item(values, *args, **kwargs)

    def _reject_cuda_tolist(values: torch.Tensor, *args: object, **kwargs: object):
        if values.device.type == "cuda":
            raise AssertionError("second raw CUDA forward copied a device tensor to a host list")
        return original_tolist(values, *args, **kwargs)

    def _reject_cuda_cpu(values: torch.Tensor, *args: object, **kwargs: object):
        if values.device.type == "cuda":
            raise AssertionError("second raw CUDA forward called cpu() on device data")
        return original_cpu(values, *args, **kwargs)

    def _reject_cuda_numpy(values: torch.Tensor, *args: object, **kwargs: object):
        if values.device.type == "cuda":
            raise AssertionError("second raw CUDA forward converted device data to NumPy")
        return original_numpy(values, *args, **kwargs)

    def _reject_cuda_to(values: torch.Tensor, *args: object, **kwargs: object):
        requested_device = kwargs.get("device")
        if requested_device is None and args and isinstance(args[0], (str, torch.device)):
            requested_device = args[0]
        if (
            values.device.type == "cuda"
            and requested_device is not None
            and torch.device(requested_device).type == "cpu"
        ):
            raise AssertionError("second raw CUDA forward transferred device data to the host")
        return original_to(values, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(
            feature_attention_adapter,
            "_checked_host_scalar_condition",
            _read_approved_validation_scalar,
        )
        guard.setattr(torch.Tensor, "item", _reject_cuda_item)
        guard.setattr(torch.Tensor, "tolist", _reject_cuda_tolist)
        guard.setattr(torch.Tensor, "cpu", _reject_cuda_cpu)
        guard.setattr(torch.Tensor, "numpy", _reject_cuda_numpy)
        guard.setattr(torch.Tensor, "to", _reject_cuda_to)
        with pytest.raises(AssertionError, match="unapproved CUDA host-scalar"):
            feature_attention_adapter._checked_host_scalar_condition(
                torch.tensor(True, device="cuda"),
                message="must remain blocked",
                boundary="arbitrary validation",
            )
        with pytest.raises(
            ValueError,
            match="component-node duplicate-observation validation",
        ):
            feature_attention_adapter._checked_host_scalar_condition(
                torch.tensor(False, device="cuda"),
                message="expected attack-path failure",
                boundary="component-node duplicate-observation validation",
            )
        with pytest.raises(AssertionError, match="transferred device data"):
            torch.tensor(True, device="cuda").to(device="cpu")
        validation_checks.clear()
        second_logits, second_edge_losses = model.forward_prompt_pool(
            prompt_pool,
            reduce="mean",
        )
        second_logits.sum().backward()

    assert second_edge_losses == []
    assert validation_checks
    assert all(
        boundary in approved_validation_boundaries
        and condition.shape == torch.Size([])
        and condition.dtype == torch.bool
        for boundary, condition in validation_checks
    )
    compute_validation_checks = [
        condition
        for boundary, condition in validation_checks
        if boundary in cuda_validation_boundaries
    ]
    observed_compute_boundaries = {
        boundary
        for boundary, _condition in validation_checks
        if boundary in cuda_validation_boundaries
    }
    assert compute_validation_checks
    assert any(
        boundary.endswith("finite raw-feature validation")
        for boundary in observed_compute_boundaries
    )
    assert all(
        condition.device.type == "cuda"
        for condition in compute_validation_checks
    )
    assert all(
        condition.device.type == "cuda"
        or boundary in structural_validation_boundaries
        for boundary, condition in validation_checks
    )
    assert torch.isfinite(second_logits).all()
    for role in required_payload_roles:
        gradient = getattr(payload, role).grad
        assert gradient is not None
        assert gradient.device.type == "cpu"
        assert torch.isfinite(gradient).all()
        assert float(gradient.abs().sum().item()) > 0.0
    parameter_gradients = {
        "aligner scale": case.aligners[0].scale.grad,
        "feature-role embeddings": model.feature_role_embeddings.weight.grad,
        "DirGNN input projection": model.graph_learner.input_projection.weight.grad,
        "component-edge classifier": model.graph_learner.output_head.weight.grad,
    }
    for label, gradient in parameter_gradients.items():
        assert gradient is not None, label
        assert torch.isfinite(gradient).all(), label
        assert float(gradient.abs().sum().item()) > 0.0, label

    events = [
        json.loads(line)
        for line in profile_path.read_text(encoding="utf-8").splitlines()
    ]
    factor_starts = [
        event
        for event in events
        if event.get("tag") == "feature_attention operator factor staging"
        and event.get("phase") == "start"
    ]
    factor_ends = [
        event
        for event in events
        if event.get("tag") == "feature_attention operator factor staging"
        and event.get("phase") == "end"
    ]
    edge_count = int(payload.edge_indices.numel())
    assert edge_count == 2
    max_batch_sizes = {
        int(aligner.config.max_batch_size) for aligner in case.aligners
    }
    assert max_batch_sizes == {1}
    max_batch_size = next(iter(max_batch_sizes))
    expected_chunk_count = (edge_count + max_batch_size - 1) // max_batch_size
    expected_stage_count = 2 * expected_chunk_count
    assert len(factor_starts) == expected_stage_count
    miss_starts = factor_starts[:expected_chunk_count]
    hit_starts = factor_starts[expected_chunk_count:]
    assert all(not event["fields"]["cache_hit"] for event in miss_starts)
    assert all(event["fields"]["cache_hit"] for event in hit_starts)
    factor_contract_fields = (
        "edge_count",
        "source_device",
        "source_dtypes",
        "target_device",
        "target_dtype",
        "source_bytes",
        "factor_bytes",
    )
    for miss_event, hit_event in zip(miss_starts, hit_starts, strict=True):
        assert {
            field: miss_event["fields"][field]
            for field in factor_contract_fields
        } == {
            field: hit_event["fields"][field]
            for field in factor_contract_fields
        }
        assert miss_event["fields"]["staged_bytes"] > 0
        assert hit_event["fields"]["staged_bytes"] == 0
        assert hit_event["fields"]["transfer_bytes"] == 0
    assert len(factor_ends) == expected_stage_count
    assert [event["profile_id"] for event in factor_ends] == [
        event["profile_id"] for event in factor_starts
    ]

    expected_operations = {
        "feature_attention operator layout preparation": (
            "permute, reshape, contiguous input and transpose materialization"
        ),
        "feature_attention operator algebra": "batched matrix multiplication",
        "feature_attention operator output layout": (
            "reshape and permute graph-facing outputs"
        ),
    }
    for tag, operation in expected_operations.items():
        starts = [
            event
            for event in events
            if event.get("tag") == tag and event.get("phase") == "start"
        ]
        ends = [
            event
            for event in events
            if event.get("tag") == tag and event.get("phase") == "end"
        ]
        assert len(starts) == len(ends) == expected_stage_count
        assert [event["profile_id"] for event in ends] == [
            event["profile_id"] for event in starts
        ]
        for event in (*starts, *ends):
            assert event["fields"]["operation"] == operation
            assert event["fields"]["compute_device"] == "cuda:0"
            assert event["fields"]["payload_storage_device"] == "cpu"
            assert event["fields"]["factor_device"] == "cuda:0"


def test_feature_attention_wrappers_require_explicit_graph_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)

    with pytest.raises(ValueError, match="explicit graph_learner"):
        _FeatureAttentionLineGraphClassifier(
            input_dim=_TEST_RAW_INPUT_DIM,
            feature_creation=FEATURE_CREATION_RAW,
            graph_learner=None,
            aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
        )
    with pytest.raises(ValueError, match="explicit graph_learner"):
        _FeatureAttentionHeterographClassifier(
            input_dim=_TEST_RAW_INPUT_DIM,
            feature_creation=FEATURE_CREATION_RAW,
            graph_learner=None,
            aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
        )


def _set_role_embedding_offsets(model: nn.Module, *, scale: float = 100.0) -> None:
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
        for role_id in range(model.feature_role_embeddings.num_embeddings):
            model.feature_role_embeddings.weight[role_id].fill_(scale * float(role_id))


def _pad_role_features(values: torch.Tensor, output_dim: int) -> torch.Tensor:
    padded = torch.zeros(
        (*values.shape[:-1], int(output_dim)),
        dtype=values.dtype,
        device=values.device,
    )
    keep = min(int(values.shape[-1]), int(output_dim))
    padded[..., :keep] = values[..., :keep]
    return padded


def _fixed_role_slot_vector(
    role_values_by_id: dict[int, torch.Tensor],
    *,
    output_dim: int,
    slot_role_ids: tuple[int, ...] = _RAW_FEATURE_ROLE_IDS,
) -> torch.Tensor:
    slots = []
    for role_id in slot_role_ids:
        value = role_values_by_id.get(int(role_id))
        if value is None:
            value = torch.zeros((int(output_dim),), dtype=torch.float32)
        slots.append(_pad_role_features(value, output_dim).reshape(-1))
    return torch.cat(slots, dim=0)


def _fixed_role_slot_vector_from_calls(
    calls: list[dict[str, torch.Tensor | None]],
    *,
    object_index: int,
    output_dim: int,
    offset: int = 0,
    role_ids: tuple[int, ...] = _RAW_FEATURE_ROLE_IDS,
    slot_role_ids: tuple[int, ...] = _RAW_FEATURE_ROLE_IDS,
) -> torch.Tensor:
    role_values_by_id: dict[int, torch.Tensor] = {}
    for role_offset, role_id in enumerate(role_ids):
        features = calls[int(offset) + role_offset]["features"]
        assert isinstance(features, torch.Tensor)
        role_values_by_id[int(role_id)] = features[0, 0, int(object_index)]
    return _fixed_role_slot_vector(
        role_values_by_id,
        output_dim=output_dim,
        slot_role_ids=slot_role_ids,
    )


def _fixed_line_edge_slot_vector_from_canonical_calls(
    calls: list[dict[str, torch.Tensor | None]],
    *,
    raw_graph: RawGraphArtifact,
    edge_index: int,
    edge_object_index: int,
    output_dim: int,
    node_offset: int = 0,
    edge_offset: int = 3,
    slot_role_ids: tuple[int, ...] = _RAW_FEATURE_ROLE_IDS,
) -> torch.Tensor:
    record = raw_graph.edge_records[int(edge_index)]
    role_values_by_id: dict[int, torch.Tensor] = {}
    for role_offset, role_id in enumerate((_ROLE_CLEAN, _ROLE_CORRUPT)):
        features = calls[int(node_offset) + role_offset]["features"]
        assert isinstance(features, torch.Tensor)
        role_values_by_id[int(role_id)] = features[0, 0, int(record.src_idx)]
    grad_features = calls[int(node_offset) + 2]["features"]
    assert isinstance(grad_features, torch.Tensor)
    role_values_by_id[_ROLE_GRAD] = grad_features[0, 0, int(record.dst_idx)]
    for role_offset, role_id in enumerate(
        (_ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD)
    ):
        features = calls[int(edge_offset) + role_offset]["features"]
        assert isinstance(features, torch.Tensor)
        role_values_by_id[int(role_id)] = features[0, 0, int(edge_object_index)]
    return _fixed_role_slot_vector(
        role_values_by_id,
        output_dim=output_dim,
        slot_role_ids=slot_role_ids,
    )


def test_operator_transport_matches_virtual_weight_orientation() -> None:
    raw_graph = _raw_graph()
    payload = _payload()
    clean = payload.source_clean.permute(0, 2, 1, 3)
    corrupt = payload.source_corrupt.permute(0, 2, 1, 3)
    grad = payload.dest_grad.permute(0, 2, 1, 3)

    w_clean, w_corrupt, wt_grad = _edge_operator_transports(
        raw_graph,
        payload,
        clean=clean,
        corrupt=corrupt,
        grad=grad,
    )

    record = raw_graph.edge_records[0]
    expected_w_clean = clean @ record.write_matrix @ record.read_matrix
    expected_w_corrupt = corrupt @ record.write_matrix @ record.read_matrix
    expected_wt_grad = grad @ record.read_matrix.T @ record.write_matrix.T
    assert torch.allclose(w_clean, expected_w_clean)
    assert torch.allclose(w_corrupt, expected_w_corrupt)
    assert torch.allclose(wt_grad, expected_wt_grad)


def test_operator_transport_promotes_mixed_payload_dtypes() -> None:
    raw_graph = _raw_graph()
    payload = _payload()
    clean = payload.source_clean.permute(0, 2, 1, 3).to(dtype=torch.float64)
    corrupt = payload.source_corrupt.permute(0, 2, 1, 3)
    grad = payload.dest_grad.permute(0, 2, 1, 3)

    w_clean, w_corrupt, wt_grad = _edge_operator_transports(
        raw_graph,
        payload,
        clean=clean,
        corrupt=corrupt,
        grad=grad,
    )

    record = raw_graph.edge_records[0]
    write = record.write_matrix.to(dtype=torch.float64)
    read = record.read_matrix.to(dtype=torch.float64)
    assert w_clean.dtype == torch.float64
    assert w_corrupt.dtype == torch.float64
    assert wt_grad.dtype == torch.float64
    torch.testing.assert_close(w_clean, clean @ write @ read)
    torch.testing.assert_close(w_corrupt, corrupt.to(dtype=torch.float64) @ write @ read)
    torch.testing.assert_close(
        wt_grad,
        grad.to(dtype=torch.float64) @ read.T @ write.T,
    )


def test_operator_transport_passes_contiguous_native_bmm_operands(monkeypatch) -> None:
    raw_graph = _raw_graph()
    record = raw_graph.edge_records[0]
    raw_graph = replace(
        raw_graph,
        edge_records=(
            replace(
                record,
                write_matrix=record.write_matrix.t(),
                read_matrix=record.read_matrix.t(),
            ),
        ),
    )
    payload = _payload()
    clean = payload.source_clean.permute(0, 2, 1, 3)
    corrupt = payload.source_corrupt.permute(0, 2, 1, 3)
    grad = payload.dest_grad.permute(0, 2, 1, 3)
    original_bmm = torch.bmm

    def assert_contiguous_bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        assert left.is_contiguous()
        assert right.is_contiguous()
        return original_bmm(left, right)

    monkeypatch.setattr(feature_attention_adapter.torch, "bmm", assert_contiguous_bmm)

    w_clean, w_corrupt, wt_grad = _edge_operator_transports(
        raw_graph,
        payload,
        clean=clean,
        corrupt=corrupt,
        grad=grad,
    )

    write = raw_graph.edge_records[0].write_matrix
    read = raw_graph.edge_records[0].read_matrix
    torch.testing.assert_close(w_clean, clean @ write @ read)
    torch.testing.assert_close(w_corrupt, corrupt @ write @ read)
    torch.testing.assert_close(wt_grad, grad @ read.T @ write.T)


def test_raw_operator_factor_cache_reuses_invalidates_and_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[dict[str, object]] = []
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_STDOUT", "0")
    monkeypatch.setattr(
        "mi.utils.memory_profile._write_profile_payload",
        lambda payload: events.append(dict(payload)),
    )
    probe = _Probe()
    prompt_pool = _multi_edge_raw_prompt_pool()
    raw_graph = prompt_pool.raw_graph
    payload = prompt_pool.group_payloads[0]

    first = probe._edge_operator_group_role_features(
        raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    first_factors = next(iter(probe._raw_operator_factor_cache.values()))
    second = probe._edge_operator_group_role_features(
        raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    second_factors = next(iter(probe._raw_operator_factor_cache.values()))

    assert second_factors is first_factors
    for first_spec, second_spec in zip(first, second, strict=True):
        torch.testing.assert_close(second_spec.values, first_spec.values)

    with torch.no_grad():
        raw_graph.edge_records[0].write_matrix.add_(1.0)
    third = probe._edge_operator_group_role_features(
        raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    third_factors = next(iter(probe._raw_operator_factor_cache.values()))

    assert third_factors is not second_factors
    assert third_factors.source_signature != second_factors.source_signature
    assert not torch.equal(third[0].values, second[0].values)

    factor_starts = [
        event
        for event in events
        if event.get("tag") == "feature_attention operator factor staging"
        and event.get("phase") == "start"
    ]
    algebra_starts = [
        event
        for event in events
        if event.get("tag") == "feature_attention operator algebra"
        and event.get("phase") == "start"
    ]
    layout_starts = [
        event
        for event in events
        if event.get("tag") == "feature_attention operator layout preparation"
        and event.get("phase") == "start"
    ]
    output_layout_starts = [
        event
        for event in events
        if event.get("tag") == "feature_attention operator output layout"
        and event.get("phase") == "start"
    ]
    assert [event["fields"]["cache_hit"] for event in factor_starts] == [
        False,
        True,
        False,
    ]
    assert len(algebra_starts) == 3
    assert len(layout_starts) == 3
    assert len(output_layout_starts) == 3
    assert all(
        event["fields"]["operation"] == "batched matrix multiplication"
        for event in algebra_starts
    )
    assert all(
        event["fields"]["operation"]
        == "permute, reshape, contiguous input and transpose materialization"
        for event in layout_starts
    )
    assert all(
        event["fields"]["operation"] == "reshape and permute graph-facing outputs"
        for event in output_layout_starts
    )
    for event in factor_starts:
        fields = event["fields"]
        assert fields["source_device"] == "cpu"
        assert fields["target_device"] == "cpu"
        assert fields["factor_bytes"] > 0
        assert fields["source_bytes"] > 0
        assert fields["transfer_bytes"] == 0
    assert factor_starts[0]["fields"]["staged_bytes"] > 0
    assert factor_starts[1]["fields"]["staged_bytes"] == 0

    probe.clear_raw_operator_factor_cache(prompt_pool)
    assert probe._raw_operator_factor_cache == {}


def test_eval_operator_factor_cache_defaults_to_reuse_and_can_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[dict[str, object]] = []
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_STDOUT", "0")
    monkeypatch.setattr(
        "mi.utils.memory_profile._write_profile_payload",
        lambda payload: events.append(dict(payload)),
    )
    _patch_classifier_dependencies(monkeypatch, output_dim=_TEST_ROLE_DIM)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    prompt_pool = _multi_edge_raw_prompt_pool()
    payload = prompt_pool.group_payloads[0]

    model.train()
    training_specs = model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    assert model._raw_operator_factor_cache

    model.eval()
    cached_eval_specs = model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    assert model._raw_operator_factor_cache

    model.configure_eval_raw_operator_factor_cache(enabled=True)
    assert model._raw_operator_factor_cache == {}
    configured_cached_specs = model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    assert model._raw_operator_factor_cache

    model.configure_eval_raw_operator_factor_cache(enabled=False)
    assert model._raw_operator_factor_cache == {}
    first_streamed_specs = model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    assert model._raw_operator_factor_cache == {}
    second_streamed_specs = model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    assert model._raw_operator_factor_cache == {}

    for (
        training_spec,
        cached_spec,
        configured_cached,
        first_streamed,
        second_streamed,
    ) in zip(
        training_specs,
        cached_eval_specs,
        configured_cached_specs,
        first_streamed_specs,
        second_streamed_specs,
        strict=True,
    ):
        torch.testing.assert_close(cached_spec.values, training_spec.values)
        torch.testing.assert_close(configured_cached.values, training_spec.values)
        torch.testing.assert_close(first_streamed.values, training_spec.values)
        torch.testing.assert_close(second_streamed.values, training_spec.values)

    factor_starts = [
        event
        for event in events
        if event.get("tag") == "feature_attention operator factor staging"
        and event.get("phase") == "start"
    ]
    assert [event["fields"]["cache_hit"] for event in factor_starts] == [
        False,
        True,
        False,
        False,
        False,
    ]

    with pytest.raises(TypeError, match="must be boolean"):
        model.configure_eval_raw_operator_factor_cache(enabled=1)


def test_feature_attention_model_delegates_evaluation_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ObservationAligner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enabled = False

        def configure_eval_feature_attention_observation(
            self,
            *,
            enabled: bool,
        ) -> None:
            self.enabled = enabled

        def eval_feature_attention_observation(self) -> dict[str, int]:
            assert self.enabled
            return {
                "realized_chunk_count": 0,
                "realized_item_count": 0,
                "realized_bytes": 0,
            }

    _patch_classifier_dependencies(monkeypatch, output_dim=_TEST_ROLE_DIM)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    model.aligner = _ObservationAligner()

    model.configure_eval_feature_attention_observation(enabled=True)

    assert model.eval_feature_attention_observation() == {
        "realized_chunk_count": 0,
        "realized_item_count": 0,
        "realized_bytes": 0,
    }


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires at least two CUDA devices",
)
def test_raw_operator_factor_staging_profiles_two_cuda_devices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source_device = torch.device("cuda:0")
    target_device = torch.device("cuda:1")
    base_pool = _multi_edge_raw_prompt_pool()
    raw_graph = replace(
        base_pool.raw_graph,
        edge_records=tuple(
            replace(
                record,
                write_matrix=record.write_matrix.to(source_device),
                read_matrix=record.read_matrix.to(source_device),
            )
            for record in base_pool.raw_graph.edge_records
        ),
    )
    prompt_pool = replace(base_pool, raw_graph=raw_graph)
    payload = prompt_pool.group_payloads[0]
    assert payload.dest_grad.device.type == "cpu"
    profile_path = tmp_path / "two_cuda_operator_staging.jsonl"
    _configure_profile_jsonl(monkeypatch, profile_path)

    active_factor_staging_syncs: list[list[frozenset[torch.device]]] = []
    successful_factor_staging_syncs: list[
        tuple[frozenset[torch.device], ...]
    ] = []
    active_measurement_syncs: list[set[torch.device]] = []
    original_synchronize = memory_profile.torch.cuda.synchronize
    original_synchronize_devices = memory_profile.synchronize_cuda_devices
    original_profiled_stage = feature_attention_adapter.profiled_stage

    @contextmanager
    def _capture_profiled_stage(
        tag: str,
        *items: object,
        fields: Mapping[str, object] | None = None,
    ) -> Iterator[None]:
        boundary_syncs = (
            []
            if tag == "feature_attention operator factor staging"
            else None
        )
        if boundary_syncs is not None:
            active_factor_staging_syncs.append(boundary_syncs)
        try:
            with original_profiled_stage(tag, *items, fields=fields):
                yield
        finally:
            if boundary_syncs is not None:
                assert active_factor_staging_syncs.pop() is boundary_syncs
                successful_factor_staging_syncs.append(
                    tuple(boundary_syncs)
                )

    def _capture_synchronize_devices(*items: object) -> None:
        caller = inspect.currentframe()
        caller = None if caller is None else caller.f_back
        is_stage_measurement = (
            bool(active_factor_staging_syncs)
            and caller is not None
            and caller.f_code is original_profiled_stage.__wrapped__.__code__
        )
        if not is_stage_measurement:
            original_synchronize_devices(*items)
            return
        successful_devices: set[torch.device] = set()
        active_measurement_syncs.append(successful_devices)
        try:
            original_synchronize_devices(*items)
        finally:
            assert active_measurement_syncs.pop() is successful_devices
            active_factor_staging_syncs[-1].append(
                frozenset(successful_devices)
            )

    def _capture_synchronize(device: object | None = None) -> None:
        resolved = torch.device("cuda" if device is None else device)
        if resolved.index is None:
            resolved = torch.device(f"cuda:{torch.cuda.current_device()}")
        original_synchronize(device)
        if active_measurement_syncs:
            active_measurement_syncs[-1].add(resolved)

    monkeypatch.setattr(
        feature_attention_adapter,
        "profiled_stage",
        _capture_profiled_stage,
    )
    monkeypatch.setattr(
        memory_profile,
        "synchronize_cuda_devices",
        _capture_synchronize_devices,
    )
    monkeypatch.setattr(
        memory_profile.torch.cuda,
        "synchronize",
        _capture_synchronize,
    )
    probe = _Probe()
    position_mask = payload.position_mask.to(target_device)
    probe._edge_operator_group_role_features(
        raw_graph,
        payload,
        position_mask=position_mask,
        device=target_device,
        operator_cache_owner=prompt_pool,
    )
    first_factors = next(iter(probe._raw_operator_factor_cache.values()))
    probe._edge_operator_group_role_features(
        raw_graph,
        payload,
        position_mask=position_mask,
        device=target_device,
        operator_cache_owner=prompt_pool,
    )
    second_factors = next(iter(probe._raw_operator_factor_cache.values()))

    assert second_factors is first_factors
    assert first_factors.source_device == source_device
    assert first_factors.write.device == target_device
    assert first_factors.read.device == target_device
    events = [
        json.loads(line)
        for line in profile_path.read_text(encoding="utf-8").splitlines()
    ]
    factor_starts = [
        event
        for event in events
        if event.get("tag") == "feature_attention operator factor staging"
        and event.get("phase") == "start"
    ]
    assert [event["fields"]["cache_hit"] for event in factor_starts] == [
        False,
        True,
    ]
    assert all(
        event["fields"]["source_device"] == "cuda:0"
        and event["fields"]["target_device"] == "cuda:1"
        for event in factor_starts
    )
    assert factor_starts[0]["fields"]["transfer_bytes"] > 0
    assert factor_starts[0]["fields"]["staged_bytes"] > 0
    assert factor_starts[1]["fields"]["transfer_bytes"] == 0
    assert factor_starts[1]["fields"]["staged_bytes"] == 0
    for event in factor_starts:
        telemetry_keys = set(event["cuda"])
        assert any(key.startswith("cuda:0/") for key in telemetry_keys)
        assert any(key.startswith("cuda:1/") for key in telemetry_keys)
    assert len(successful_factor_staging_syncs) == 2
    assert all(
        len(boundary_syncs) == 2
        and all(
            {source_device, target_device}.issubset(devices)
            for devices in boundary_syncs
        )
        for boundary_syncs in successful_factor_staging_syncs
    )


def test_operator_factor_profile_items_include_both_cuda_devices() -> None:
    source_device = torch.device("cuda:1")
    target_device = torch.device("cuda:3")
    items = feature_attention_adapter._operator_factor_profile_items(
        torch.zeros(1),
        source_device=source_device,
        target_device=target_device,
    )

    assert items[-2:] == (source_device, target_device)


def test_checked_host_scalar_condition_rejects_false_without_device_assert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch,
        "_assert_async",
        lambda *_args, **_kwargs: pytest.fail("device assertion must not be called"),
        raising=False,
    )

    with pytest.raises(
        ValueError,
        match="test validation on cpu: payloads disagree",
    ):
        feature_attention_adapter._checked_host_scalar_condition(
            torch.tensor(False),
            message="payloads disagree",
            boundary="test validation",
        )


@pytest.mark.parametrize(
    "condition",
    [
        pytest.param(torch.tensor([True, False]), id="non-scalar"),
        pytest.param(torch.tensor([True]), id="one-element-vector"),
        pytest.param(torch.tensor(1.0), id="non-boolean"),
    ],
)
def test_checked_host_scalar_condition_rejects_malformed_predicates(
    condition: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match="scalar boolean tensors"):
        feature_attention_adapter._checked_host_scalar_condition(
            condition,
            message="malformed",
            boundary="test validation",
        )


@pytest.mark.parametrize(
    "context_indices",
    [
        pytest.param(torch.tensor([-1], dtype=torch.long), id="negative"),
        pytest.param(torch.tensor([1], dtype=torch.long), id="upper-bound"),
        pytest.param(torch.tensor([0.0]), id="floating-dtype"),
    ],
)
def test_payload_context_indices_fail_safely_before_indexing(
    context_indices: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch,
        "_assert_async",
        lambda *_args, **_kwargs: pytest.fail("device assertion must not be called"),
        raising=False,
    )
    with pytest.raises(ValueError, match="context-index validation"):
        feature_attention_adapter._select_payload_group_contexts(
            _payload(),
            context_indices,
            num_positions=1,
        )


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(torch.zeros(1, 1), id="rank-2"),
        pytest.param(torch.zeros(1, 1, 1, 1), id="rank-4"),
    ],
)
def test_context_position_shape_fails_before_advanced_indexing(
    values: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection = feature_attention_adapter._validated_context_selection(
        torch.tensor([1], dtype=torch.long),
        batch_size=1,
        num_positions=2,
        boundary="test context-index validation",
    )

    def _forbidden_indexing(*_args: object, **_kwargs: object) -> None:
        pytest.fail("advanced indexing must not run before position validation")

    monkeypatch.setattr(torch.Tensor, "__getitem__", _forbidden_indexing)
    monkeypatch.setattr(
        torch,
        "_assert_async",
        lambda *_args, **_kwargs: pytest.fail("device assertion must not be called"),
        raising=False,
    )
    with pytest.raises(ValueError, match="position dimension"):
        feature_attention_adapter._select_context_tensor(values, selection)


def test_ambiguous_rank_three_context_shape_fails_before_index_select(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection = feature_attention_adapter._validated_context_selection(
        torch.tensor([1], dtype=torch.long),
        batch_size=1,
        num_positions=2,
        boundary="test context-index validation",
    )
    values = torch.zeros(1, 3, 2)
    monkeypatch.setattr(
        torch.Tensor,
        "index_select",
        lambda *_args, **_kwargs: pytest.fail(
            "index_select must not run before position validation"
        ),
    )
    monkeypatch.setattr(
        torch,
        "_assert_async",
        lambda *_args, **_kwargs: pytest.fail("device assertion must not be called"),
        raising=False,
    )
    with pytest.raises(ValueError, match="position dimension"):
        feature_attention_adapter._select_context_tensor(values, selection)


@pytest.mark.parametrize(
    "state_indices",
    [
        pytest.param(torch.tensor([-1], dtype=torch.long), id="negative"),
        pytest.param(torch.tensor([2], dtype=torch.long), id="upper-bound"),
        pytest.param(torch.tensor([0.0]), id="floating-dtype"),
    ],
)
def test_state_axis_indices_fail_safely_before_index_select(
    state_indices: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.Tensor,
        "index_select",
        lambda *_args, **_kwargs: pytest.fail(
            "index_select must not run before state-index validation"
        ),
    )
    monkeypatch.setattr(
        torch,
        "_assert_async",
        lambda *_args, **_kwargs: pytest.fail("device assertion must not be called"),
        raising=False,
    )
    with pytest.raises(ValueError, match="state-index validation"):
        feature_attention_adapter._select_validated_state_axis(
            torch.zeros(1, 2, 1),
            state_indices,
            boundary="test state-index validation",
        )


def test_encoded_object_indices_fail_safely_before_index_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch,
        "_assert_async",
        lambda *_args, **_kwargs: pytest.fail("device assertion must not be called"),
        raising=False,
    )
    with pytest.raises(ValueError, match="object-index validation"):
        feature_attention_adapter._scatter_encoded_objects(
            pieces=[
                (
                    torch.tensor([2], dtype=torch.long),
                    torch.zeros(1, 1, 2),
                )
            ],
            base_shape=(1, 1, 2),
            object_dim=1,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )


def test_production_feature_attention_source_contains_no_device_assertion() -> None:
    assert "_assert_async" not in inspect.getsource(feature_attention_adapter)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "boundary",
    [
        pytest.param("raw payload position-mask validation", id="raw-payload-position-mask"),
        pytest.param(
            "component-node duplicate-observation validation",
            id="duplicate-observation",
        ),
        pytest.param(
            "raw feature finite raw-feature validation",
            id="finite-raw-feature",
        ),
    ],
)
def test_cuda_validation_false_predicates_fail_safely_without_device_assert(
    boundary: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as guard:
        guard.setattr(
            torch,
            "_assert_async",
            lambda *_args, **_kwargs: pytest.fail("device assertion must not be called"),
            raising=False,
        )
        with pytest.raises(ValueError, match=boundary):
            if boundary == "raw payload position-mask validation":
                feature_attention_adapter._validate_group_position_mask(
                    torch.tensor([[True]], device="cuda:0"),
                    SimpleNamespace(
                        position_mask=torch.tensor([[False]], device="cuda:0")
                    ),
                )
            elif boundary == "component-node duplicate-observation validation":
                feature_attention_adapter._assert_component_node_observations_close(
                    role_name="source",
                    values=torch.tensor([[[1.0]]], device="cuda:0"),
                    reference=torch.tensor([[[2.0]]], device="cuda:0"),
                    position_mask=torch.tensor([[True]], device="cuda:0"),
                )
            else:
                feature_attention_adapter._align_context_features(
                    _CaptureContextAligner(output_dim=2),
                    torch.tensor([[[[float("nan")]]]], device="cuda:0"),
                    position_mask=torch.tensor([[True]], device="cuda:0"),
                    tag="raw feature",
                )

    parent_result = torch.tensor([2.0, 3.0], device="cuda:0").square()
    torch.cuda.synchronize(torch.device("cuda:0"))
    torch.testing.assert_close(
        parent_result,
        torch.tensor([4.0, 9.0], device="cuda:0"),
    )


def test_raw_operator_factor_cache_clears_and_rebuilds_on_module_transform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=_TEST_ROLE_DIM)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    prompt_pool = _multi_edge_raw_prompt_pool()
    payload = prompt_pool.group_payloads[0]
    model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    assert model._raw_operator_factor_cache
    initial = next(iter(model._raw_operator_factor_cache.values()))

    model.to(dtype=torch.float64)

    assert model._raw_operator_factor_cache == {}
    model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    rebuilt = next(iter(model._raw_operator_factor_cache.values()))
    assert rebuilt is not initial


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_raw_operator_factor_cache_rebuilds_after_module_device_migration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=_TEST_ROLE_DIM)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    prompt_pool = _multi_edge_raw_prompt_pool()
    payload = prompt_pool.group_payloads[0]
    model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    assert model._raw_operator_factor_cache

    model.to("cuda")

    assert model._raw_operator_factor_cache == {}
    model._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask.to("cuda"),
        device=torch.device("cuda"),
        operator_cache_owner=prompt_pool,
    )
    rebuilt = next(iter(model._raw_operator_factor_cache.values()))
    assert rebuilt.write.device.type == "cuda"
    assert rebuilt.read.device.type == "cuda"

    model.cpu()

    assert model._raw_operator_factor_cache == {}


def test_raw_operator_factor_cache_keys_dtype_and_rejects_spoofed_ownership() -> None:
    probe = _Probe()
    prompt_pool = _multi_edge_raw_prompt_pool()
    raw_graph = prompt_pool.raw_graph
    payload = prompt_pool.group_payloads[0]
    probe._edge_operator_group_role_features(
        raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    double_payload = replace(
        payload,
        source_clean=payload.source_clean.to(dtype=torch.float64),
        source_corrupt=payload.source_corrupt.to(dtype=torch.float64),
        dest_grad=payload.dest_grad.to(dtype=torch.float64),
    )
    double_specs = probe._edge_operator_group_role_features(
        raw_graph,
        double_payload,
        position_mask=double_payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )

    assert len(probe._raw_operator_factor_cache) == 2
    assert all(spec.values.dtype == torch.float64 for spec in double_specs)

    spoofed_payload = replace(payload, edge_indices=payload.edge_indices.clone())
    with pytest.raises(ValueError, match="not owned by the prompt-pool group"):
        probe._edge_operator_group_role_features(
            raw_graph,
            spoofed_payload,
            position_mask=spoofed_payload.position_mask,
            device=torch.device("cpu"),
            operator_cache_owner=prompt_pool,
        )


def test_raw_operator_factor_cache_does_not_retain_prompt_pool_owner() -> None:
    probe = _Probe()
    prompt_pool = _multi_edge_raw_prompt_pool()
    payload = prompt_pool.group_payloads[0]
    probe._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=prompt_pool,
    )
    owner_reference = weakref_ref(prompt_pool)

    del prompt_pool
    gc.collect()

    assert owner_reference() is None
    replacement_pool = _multi_edge_raw_prompt_pool()
    replacement_payload = replacement_pool.group_payloads[0]
    probe._edge_operator_group_role_features(
        replacement_pool.raw_graph,
        replacement_payload,
        position_mask=replacement_payload.position_mask,
        device=torch.device("cpu"),
        operator_cache_owner=replacement_pool,
    )
    assert len(probe._raw_operator_factor_cache) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_component_node_collection_repeated_cuda_uses_bounded_validation_scalar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = _Probe()
    probe.aligner = _CaptureContextAligner(output_dim=4).to("cuda")
    raw_graph = _shared_source_raw_graph()
    base_payload = _shared_source_payload()
    differentiable_roles = (
        "source_clean",
        "source_corrupt",
        "source_grad",
        "dest_clean",
        "dest_corrupt",
        "dest_grad",
    )
    payload = replace(
        base_payload,
        **{
            role: getattr(base_payload, role).clone().requires_grad_(True)
            for role in differentiable_roles
        },
    )
    position_mask = payload.position_mask.to("cuda")

    list(
        probe._collect_component_node_groups(
            raw_graph,
            (payload,),
            aligner=probe.aligner,
            position_mask=position_mask,
        )
    )

    checks: list[tuple[str, torch.Tensor]] = []
    original_check = feature_attention_adapter._checked_host_scalar_condition

    def _record_check(
        condition: torch.Tensor,
        *,
        message: str,
        boundary: str,
    ) -> None:
        checks.append((boundary, condition))
        original_check(condition, message=message, boundary=boundary)

    with monkeypatch.context() as guard:
        guard.setattr(
            feature_attention_adapter,
            "_checked_host_scalar_condition",
            _record_check,
        )
        repeated_groups = list(
            probe._collect_component_node_groups(
                raw_graph,
                (payload,),
                aligner=probe.aligner,
                position_mask=position_mask,
            )
        )
        sum(values.sum() for _indices, values in repeated_groups).backward()

    assert checks
    assert all(condition.shape == torch.Size([]) for _boundary, condition in checks)
    assert all(condition.dtype == torch.bool for _boundary, condition in checks)
    duplicate_observation_checks = [
        condition
        for boundary, condition in checks
        if boundary == "component-node duplicate-observation validation"
    ]
    assert duplicate_observation_checks
    assert all(
        condition.device.type == "cuda"
        for condition in duplicate_observation_checks
    )
    structural_index_boundaries = {
        "Grouped raw chunk state-index validation",
        "Grouped raw destination state-index validation",
        "Grouped raw destination-gradient state-index validation",
        "Grouped raw source-clean state-index validation",
        "Grouped raw source-corrupt state-index validation",
        "Grouped raw source-gradient state-index validation",
        "raw payload position-mask validation",
    }
    assert all(
        boundary == "component-node duplicate-observation validation"
        or boundary in structural_index_boundaries
        for boundary, _condition in checks
    )

    for role in differentiable_roles:
        gradient = getattr(payload, role).grad
        assert gradient is not None
        assert gradient.device.type == "cpu"
        assert torch.isfinite(gradient).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_raw_operator_factor_cache_reuses_cuda_factors_and_preserves_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = _Probe()
    prompt_pool = _multi_edge_raw_prompt_pool()
    base_payload = prompt_pool.group_payloads[0]
    payload = replace(
        base_payload,
        source_clean=base_payload.source_clean.clone().requires_grad_(True),
        source_corrupt=base_payload.source_corrupt.clone().requires_grad_(True),
        dest_grad=base_payload.dest_grad.clone().requires_grad_(True),
    )
    prompt_pool = replace(prompt_pool, group_payloads=(payload,))
    position_mask = payload.position_mask.to("cuda")
    first = probe._edge_operator_group_role_features(
        prompt_pool.raw_graph,
        payload,
        position_mask=position_mask,
        device=torch.device("cuda"),
        operator_cache_owner=prompt_pool,
    )
    del first
    cached = next(iter(probe._raw_operator_factor_cache.values()))

    original_item = torch.Tensor.item
    original_tolist = torch.Tensor.tolist
    original_cpu = torch.Tensor.cpu

    def _reject_cuda_host_read(values: torch.Tensor, *args: object, **kwargs: object):
        if values.device.type == "cuda":
            raise AssertionError("repeated operator forward read CUDA data on the host")
        return original_item(values, *args, **kwargs)

    def _reject_cuda_host_list(values: torch.Tensor, *args: object, **kwargs: object):
        if values.device.type == "cuda":
            raise AssertionError("repeated operator forward copied CUDA data to a host list")
        return original_tolist(values, *args, **kwargs)

    def _reject_cuda_cpu(values: torch.Tensor, *args: object, **kwargs: object):
        if values.device.type == "cuda":
            raise AssertionError("repeated operator forward called cpu() on CUDA data")
        return original_cpu(values, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "item", _reject_cuda_host_read)
        guard.setattr(torch.Tensor, "tolist", _reject_cuda_host_list)
        guard.setattr(torch.Tensor, "cpu", _reject_cuda_cpu)
        repeated = probe._edge_operator_group_role_features(
            prompt_pool.raw_graph,
            payload,
            position_mask=position_mask,
            device=torch.device("cuda"),
            operator_cache_owner=prompt_pool,
        )
        sum(spec.values.sum() for spec in repeated).backward()

    assert next(iter(probe._raw_operator_factor_cache.values())) is cached
    assert cached.write.device.type == "cuda"
    assert cached.read.device.type == "cuda"
    for role in ("source_clean", "source_corrupt", "dest_grad"):
        gradient = getattr(payload, role).grad
        assert gradient is not None
        assert gradient.device.type == "cpu"
        assert torch.isfinite(gradient).all()


def test_heterograph_component_node_collection_accepts_equal_duplicate_observations() -> None:
    model = _FeatureAttentionHeterographClassifier.__new__(
        _FeatureAttentionHeterographClassifier
    )
    nn.Module.__init__(model)
    model.aligner = SimpleNamespace(config=SimpleNamespace(max_batch_size=None))
    raw_graph = _shared_source_raw_graph()
    payload = _shared_source_payload()

    groups = list(
        model._collect_component_node_groups(
            raw_graph,
            (payload,),
            aligner=model.aligner,
            position_mask=payload.position_mask,
        )
    )

    assert len(groups) == 1
    node_indices, values = groups[0]
    assert torch.equal(node_indices, torch.tensor([0, 1, 2], dtype=torch.long))
    assert values.shape == (1, 1, 3, 6)
    expected = torch.tensor(
        [
            [
                [
                    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    [21.0, 22.0, 31.0, 32.0, 11.0, 12.0],
                    [23.0, 24.0, 33.0, 34.0, 13.0, 14.0],
                ]
            ]
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(values, expected)


def test_heterograph_component_node_collection_preserves_promoted_dtype() -> None:
    probe = _Probe()
    payload = _complete_payload()
    payload = replace(
        payload,
        source_clean=payload.source_clean.to(dtype=torch.float64),
        source_corrupt=payload.source_corrupt.to(dtype=torch.float64),
        dest_grad=payload.dest_grad.to(dtype=torch.float64),
        source_grad=payload.source_grad.to(dtype=torch.float64),
        dest_clean=payload.dest_clean.to(dtype=torch.float64),
        dest_corrupt=payload.dest_corrupt.to(dtype=torch.float64),
    )

    groups = list(
        probe._collect_component_node_groups(
            _complete_raw_graph(),
            (payload,),
            aligner=probe.aligner,
            position_mask=payload.position_mask,
        )
    )

    assert groups[0][1].dtype == torch.float64


def test_component_node_collection_yields_each_chunk_before_collecting_next() -> None:
    probe = _Probe()
    aligner = SimpleNamespace(
        config=SimpleNamespace(
            max_batch_size=1,
            max_feature_axis_attention_score_elements=1_250_000_000,
            resolved_num_heads=1,
        )
    )
    payload_with_invalid_second_chunk = replace(_complete_payload(), dest_clean=None)

    groups = probe._collect_component_node_groups(
        _complete_raw_graph(),
        (payload_with_invalid_second_chunk,),
        aligner=aligner,
        position_mask=torch.tensor([[True]]),
    )

    assert not isinstance(groups, list)
    assert iter(groups) is groups
    node_indices, values = next(groups)
    assert torch.equal(node_indices, torch.tensor([0], dtype=torch.long))
    torch.testing.assert_close(
        values,
        torch.tensor([[[[1.0, 2.0, 5.0, 6.0, 11.0, 12.0]]]]),
    )
    with pytest.raises(ValueError, match="missing clean"):
        next(groups)


def test_role_slot_packing_promotes_mixed_role_output_dtypes() -> None:
    probe = _Probe()
    probe.feature_role_embeddings = nn.Embedding(10, 4)
    with torch.no_grad():
        probe.feature_role_embeddings.weight.zero_()
    aligner = _CaptureContextAligner(output_dim=4)
    position_mask = torch.tensor([[True, True]], dtype=torch.bool)
    role_specs = (
        feature_attention_adapter._FeatureRoleSpec(
            name="clean",
            role_id=_ROLE_CLEAN,
            values=torch.tensor([[[[1.0]], [[2.0]]]], dtype=torch.float32),
            coordinate_ids=torch.zeros((1, 1), dtype=torch.long),
        ),
        feature_attention_adapter._FeatureRoleSpec(
            name="corrupt",
            role_id=_ROLE_CORRUPT,
            values=torch.tensor([[[[3.0]], [[4.0]]]], dtype=torch.float64),
            coordinate_ids=torch.zeros((1, 1), dtype=torch.long),
        ),
    )

    encoded = probe._align_role_specs(
        aligner,
        role_specs=role_specs,
        slot_role_ids=(_ROLE_CLEAN, _ROLE_CORRUPT),
        position_mask=position_mask,
        tag="test mixed role dtypes",
    )

    assert encoded.dtype == torch.float64
    assert encoded.shape == (1, 2, 1, 8)
    torch.testing.assert_close(
        encoded[0, :, 0, 0],
        torch.tensor([1.0, 2.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        encoded[0, :, 0, 4],
        torch.tensor([3.0, 4.0], dtype=torch.float64),
    )


def test_heterograph_component_node_collection_rejects_disagreeing_duplicate_observations() -> None:
    model = _FeatureAttentionHeterographClassifier.__new__(
        _FeatureAttentionHeterographClassifier
    )
    nn.Module.__init__(model)
    model.aligner = SimpleNamespace(config=SimpleNamespace(max_batch_size=None))
    raw_graph = _shared_source_raw_graph()
    payload = _shared_source_payload(disagree=True)

    with pytest.raises(ValueError, match="component node observations disagree"):
        list(
            model._collect_component_node_groups(
                raw_graph,
                (payload,),
                aligner=model.aligner,
                position_mask=payload.position_mask,
            )
        )


def test_operator_transport_uses_per_edge_batched_matmul(monkeypatch: pytest.MonkeyPatch) -> None:
    def _reject_einsum(*args: object, **kwargs: object) -> None:
        raise AssertionError("operator transport must not materialize einsum temporaries")

    monkeypatch.setattr(feature_attention_adapter.torch, "einsum", _reject_einsum)
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0, 2], [1, 3]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0]),
        node_names=("u0", "v0", "u1", "v1"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="u0",
                dst_name="v0",
                src_module_name="u0",
                dst_module_name="v0",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.arange(39, dtype=torch.float32).reshape(3, 13) / 17.0,
                read_matrix=torch.arange(65, dtype=torch.float32).reshape(13, 5) / 19.0,
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=2,
                dst_idx=3,
                src_name="u1",
                dst_name="v1",
                src_module_name="u1",
                dst_module_name="v1",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.arange(39, 78, dtype=torch.float32).reshape(3, 13) / 23.0,
                read_matrix=torch.arange(65, 130, dtype=torch.float32).reshape(13, 5) / 29.0,
            ),
        ),
        num_nodes=4,
        num_edges=2,
    )
    payload = EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0, 1], dtype=torch.long),
        source_clean=torch.empty((1, 1, 1, 1)),
        source_corrupt=torch.empty((1, 1, 1, 1)),
        dest_grad=torch.empty((1, 1, 1, 1)),
        position_mask=torch.ones((2, 3), dtype=torch.bool),
    )
    clean = torch.arange(36, dtype=torch.float32).reshape(2, 3, 2, 3) / 31.0
    corrupt = torch.arange(36, 72, dtype=torch.float32).reshape(2, 3, 2, 3) / 37.0
    grad = torch.arange(60, dtype=torch.float32).reshape(2, 3, 2, 5) / 41.0

    w_clean, w_corrupt, wt_grad = _edge_operator_transports(
        raw_graph,
        payload,
        clean=clean,
        corrupt=corrupt,
        grad=grad,
    )

    expected_w_clean = torch.stack(
        [
            clean[:, :, edge_idx] @ record.write_matrix @ record.read_matrix
            for edge_idx, record in enumerate(raw_graph.edge_records)
        ],
        dim=2,
    )
    expected_w_corrupt = torch.stack(
        [
            corrupt[:, :, edge_idx] @ record.write_matrix @ record.read_matrix
            for edge_idx, record in enumerate(raw_graph.edge_records)
        ],
        dim=2,
    )
    expected_wt_grad = torch.stack(
        [
            grad[:, :, edge_idx] @ record.read_matrix.T @ record.write_matrix.T
            for edge_idx, record in enumerate(raw_graph.edge_records)
        ],
        dim=2,
    )
    torch.testing.assert_close(w_clean, expected_w_clean)
    torch.testing.assert_close(w_corrupt, expected_w_corrupt)
    torch.testing.assert_close(wt_grad, expected_wt_grad)


def test_edge_operator_tokens_have_exact_operator_modified_values() -> None:
    specs = _Probe()._edge_operator_group_role_features(
        _raw_graph(),
        _payload(),
        position_mask=torch.tensor([[True]]),
        device=torch.device("cpu"),
    )

    assert [spec.role_id for spec in specs] == [
        _ROLE_W_CLEAN,
        _ROLE_W_CORRUPT,
        _ROLE_WT_GRAD,
    ]
    expected = {
        "w_clean": torch.tensor([-5.0, -6.0]),
        "w_corrupt": torch.tensor([110.0, 128.0]),
        "wt_grad": torch.tensor([-34.5, -78.5]),
    }
    for spec in specs:
        torch.testing.assert_close(spec.values[0, 0, 0], expected[spec.name])


def test_edge_operator_role_specs_reuse_coordinate_ids_across_roles() -> None:
    specs = _Probe()._edge_operator_group_role_features(
        _raw_graph(),
        _payload(),
        position_mask=torch.tensor([[True]]),
        device=torch.device("cpu"),
    )

    assert [spec.role_id for spec in specs] == [
        _ROLE_W_CLEAN,
        _ROLE_W_CORRUPT,
        _ROLE_WT_GRAD,
    ]
    assert [spec.coordinate_ids.tolist() for spec in specs] == [
        [[2, 3]],
        [[2, 3]],
        [[0, 1]],
    ]


def test_heterograph_edge_node_tokens_exclude_unmodified_node_features() -> None:
    specs = _Probe()._edge_operator_group_role_features(
        _raw_graph(),
        _payload(),
        position_mask=torch.tensor([[True]]),
        device=torch.device("cpu"),
    )

    assert [spec.role_id for spec in specs] == [
        _ROLE_W_CLEAN,
        _ROLE_W_CORRUPT,
        _ROLE_WT_GRAD,
    ]
    expected = {
        "w_clean": torch.tensor([-5.0, -6.0]),
        "w_corrupt": torch.tensor([110.0, 128.0]),
        "wt_grad": torch.tensor([-34.5, -78.5]),
    }
    for spec in specs:
        torch.testing.assert_close(spec.values[0, 0, 0], expected[spec.name])


def test_heterograph_edge_role_specs_exclude_unmodified_node_roles() -> None:
    specs = _Probe()._edge_operator_group_role_features(
        _raw_graph(),
        _payload(),
        position_mask=torch.tensor([[True]]),
        device=torch.device("cpu"),
    )

    assert [spec.role_id for spec in specs] == [
        _ROLE_W_CLEAN,
        _ROLE_W_CORRUPT,
        _ROLE_WT_GRAD,
    ]
    assert [spec.coordinate_ids.tolist() for spec in specs] == [
        [[2, 3]],
        [[2, 3]],
        [[0, 1]],
    ]


def test_component_nodes_fail_closed_when_raw_roles_are_missing() -> None:
    probe = _Probe()
    with pytest.raises(ValueError, match="missing gradient"):
        list(
            probe._collect_component_node_groups(
                _raw_graph(),
                (_payload(),),
                aligner=probe.aligner,
                position_mask=torch.tensor([[True]]),
            )
        )


def test_component_nodes_fail_closed_when_original_node_has_no_coordinate_width() -> None:
    probe = _Probe()
    isolated_graph = replace(
        _complete_raw_graph(),
        node_names=("u", "v", "isolated"),
        num_nodes=3,
    )

    with pytest.raises(ValueError, match="Missing widths for nodes \\[2\\]"):
        list(
            probe._collect_component_node_groups(
                isolated_graph,
                (_complete_payload(),),
                aligner=probe.aligner,
                position_mask=torch.tensor([[True]]),
            )
        )


def test_component_nodes_pack_complete_raw_roles_without_padding_same_width() -> None:
    probe = _Probe()
    groups = list(
        probe._collect_component_node_groups(
            _complete_raw_graph(),
            (_complete_payload(),),
            aligner=probe.aligner,
            position_mask=torch.tensor([[True]]),
        )
    )

    assert len(groups) == 1
    node_indices, values = groups[0]
    assert node_indices.tolist() == [0, 1]
    assert values.shape == (1, 1, 2, 6)
    assert torch.allclose(values[0, 0, 0], torch.tensor([1.0, 2.0, 5.0, 6.0, 11.0, 12.0]))
    assert torch.allclose(values[0, 0, 1], torch.tensor([3.0, 4.0, 7.0, 8.0, 13.0, 14.0]))


def test_component_node_role_specs_reuse_one_coordinate_table_per_original_node() -> None:
    probe = _Probe()
    groups = list(
        probe._collect_component_node_groups(
            _complete_raw_graph(),
            (_complete_payload(),),
            aligner=probe.aligner,
            position_mask=torch.tensor([[True]]),
        )
    )
    node_indices, values = groups[0]

    specs = probe._component_node_role_specs(
        _complete_raw_graph(),
        node_indices,
        values,
        device=torch.device("cpu"),
    )

    assert [spec.role_id for spec in specs] == [_ROLE_CLEAN, _ROLE_CORRUPT, _ROLE_GRAD]
    assert [spec.coordinate_ids.tolist() for spec in specs] == [
        [[0, 1], [2, 3]],
        [[0, 1], [2, 3]],
        [[0, 1], [2, 3]],
    ]


def test_component_nodes_fail_closed_when_repeated_raw_values_disagree() -> None:
    probe = _Probe()
    conflicting_payload = replace(
        _complete_payload(),
        source_clean=torch.tensor([[[[99.0, 2.0]]]]),
    )

    with pytest.raises(ValueError, match="observations disagree.*node 0 clean"):
        list(
            probe._collect_component_node_groups(
                _complete_raw_graph(),
                (_complete_payload(), conflicting_payload),
                aligner=probe.aligner,
                position_mask=torch.tensor([[True]]),
            )
        )


def test_feature_attention_rejects_group_position_mask_mismatch() -> None:
    with pytest.raises(ValueError, match="position_mask does not match"):
        _Probe()._edge_operator_group_role_features(
            _raw_graph(),
            _payload(),
            position_mask=torch.tensor([[False]]),
            device=torch.device("cpu"),
        )


def test_line_graph_forward_rejects_original_group_position_mask_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    base_pool = _multi_edge_raw_prompt_pool()
    prompt_pool = replace(
        base_pool,
        position_mask=torch.tensor([[True, True]], dtype=torch.bool),
    )
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )

    with pytest.raises(ValueError, match="position_mask does not match"):
        model.forward_prompt_pool(prompt_pool, reduce="mean")


def test_heterograph_forward_rejects_original_group_position_mask_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    base_pool = _multi_edge_raw_prompt_pool()
    prompt_pool = replace(
        base_pool,
        position_mask=torch.tensor([[True, True]], dtype=torch.bool),
    )
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )

    with pytest.raises(ValueError, match="position_mask does not match"):
        model.forward_prompt_pool(prompt_pool, reduce="mean")


def test_feature_attention_reads_3d_grouped_banks_as_single_state_axis() -> None:
    payload = replace(
        _payload(),
        source_clean=torch.tensor([[[2.0, -1.0]]]),
        source_corrupt=torch.tensor([[[-1.0, 3.0]]]),
        dest_grad=torch.tensor([[[0.5, -2.0]]]),
        edge_source_state_indices=torch.tensor([0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0], dtype=torch.long),
    )

    specs = _Probe()._edge_operator_group_role_features(
        _raw_graph(),
        payload,
        position_mask=torch.tensor([[True]]),
        device=torch.device("cpu"),
    )
    values = torch.cat([spec.values for spec in specs], dim=-1)

    assert values.shape == (1, 1, 1, 6)
    assert torch.allclose(
        values[0, 0, 0],
        torch.tensor([-5.0, -6.0, 110.0, 128.0, -34.5, -78.5]),
    )


def test_feature_attention_reads_single_position_3d_banks_as_state_axis() -> None:
    payload = replace(
        _multi_edge_payload(),
        source_clean=torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]),
        source_corrupt=torch.tensor([[[5.0, 6.0], [7.0, 8.0]]]),
        dest_grad=torch.tensor([[[9.0, 10.0], [11.0, 12.0]]]),
        source_grad=torch.tensor([[[13.0, 14.0], [15.0, 16.0]]]),
        dest_clean=torch.tensor([[[17.0, 18.0], [19.0, 20.0]]]),
        dest_corrupt=torch.tensor([[[21.0, 22.0], [23.0, 24.0]]]),
        position_mask=torch.tensor([[True]], dtype=torch.bool),
    )

    specs = _Probe()._edge_operator_group_role_features(
        _multi_edge_raw_graph(),
        payload,
        position_mask=torch.tensor([[True]], dtype=torch.bool),
        device=torch.device("cpu"),
    )
    values = torch.cat([spec.values for spec in specs], dim=-1)

    assert values.shape == (1, 1, 2, 6)
    assert torch.allclose(
        values[0, 0, 0],
        torch.tensor([3.0, 4.0, 7.0, 8.0, 11.0, 12.0]),
    )
    assert torch.allclose(
        values[0, 0, 1],
        torch.tensor([1.0, 2.0, 5.0, 6.0, 9.0, 10.0]),
    )


def test_line_graph_classifier_rejects_missing_or_duplicate_group_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    prompt_pool = _multi_edge_raw_prompt_pool()

    missing_pool = replace(
        prompt_pool,
        group_payloads=(
            replace(prompt_pool.group_payloads[0], edge_indices=torch.tensor([0], dtype=torch.long)),
        ),
    )
    with pytest.raises(ValueError, match="cover every original edge exactly once.*missing=\\[1\\]"):
        model.forward_prompt_pool(missing_pool)

    duplicated_pool = replace(
        prompt_pool,
        group_payloads=(
            replace(prompt_pool.group_payloads[0], edge_indices=torch.tensor([0, 0], dtype=torch.long)),
        ),
    )
    with pytest.raises(ValueError, match="duplicated=\\[0\\]"):
        model.forward_prompt_pool(duplicated_pool)


def test_heterograph_classifier_rejects_missing_or_duplicate_group_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    prompt_pool = _multi_edge_raw_prompt_pool()

    missing_pool = replace(
        prompt_pool,
        group_payloads=(
            replace(prompt_pool.group_payloads[0], edge_indices=torch.tensor([0], dtype=torch.long)),
        ),
    )
    with pytest.raises(ValueError, match="cover every original edge exactly once.*missing=\\[1\\]"):
        model.forward_prompt_pool(missing_pool)

    duplicated_pool = replace(
        prompt_pool,
        group_payloads=(
            replace(prompt_pool.group_payloads[0], edge_indices=torch.tensor([0, 0], dtype=torch.long)),
        ),
    )
    with pytest.raises(ValueError, match="duplicated=\\[0\\]"):
        model.forward_prompt_pool(duplicated_pool)


def test_line_graph_classifier_rejects_dense_prompt_pool_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    line_graph = DirectedLineGraph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        pivot_node_index=torch.empty((0,), dtype=torch.long),
        num_nodes=2,
    )
    dense_pool = DensePromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        line_graph=line_graph,
        dense_features=torch.ones((1, 2, 2, 4)),
        node_labels=torch.tensor([1.0, 0.0]),
        original_edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        position_mask=torch.tensor([[True, True]], dtype=torch.bool),
        clean_inputs=torch.tensor([[1, 2]], dtype=torch.long),
        corrupt_inputs=torch.tensor([[3, 4]], dtype=torch.long),
    )

    with pytest.raises(TypeError, match="requires raw grouped prompt support"):
        model.forward_prompt_pool(dense_pool)


def test_line_graph_classifier_preserves_prompt_pool_line_graph_connectivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    prompt_pool = _chain_raw_prompt_pool_with_no_edge_line_graph()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert model.graph_learner.last_edge_index is not None
    torch.testing.assert_close(
        model.graph_learner.last_edge_index,
        prompt_pool.line_graph.edge_index,
    )
    assert prompt_pool.line_graph.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES


def test_line_graph_classifier_packs_canonical_raw_slots_in_global_edge_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    _set_role_embedding_offsets(model)
    prompt_pool = _multi_edge_raw_prompt_pool()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert len(aligners) == 1
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (1, 1, 4, 2),
        (1, 1, 4, 2),
        (1, 1, 4, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
    ]
    assert all(torch.equal(call["position_mask"], torch.ones((1, 1), dtype=torch.bool)) for call in aligners[0].calls)
    assert all(call["feature_embeddings"] is not None for call in aligners[0].calls)
    assert aligners[0].calls[0]["feature_embeddings"][:, :, 0].tolist() == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
    ]
    assert aligners[0].calls[1]["feature_embeddings"][:, :, 0].tolist() == [
        [100, 101],
        [102, 103],
        [104, 105],
        [106, 107],
    ]
    assert aligners[0].calls[2]["feature_embeddings"][:, :, 0].tolist() == [
        [200, 201],
        [202, 203],
        [204, 205],
        [206, 207],
    ]
    assert aligners[0].calls[3]["feature_embeddings"][:, :, 0].tolist() == [
        [306, 307],
        [302, 303],
    ]
    assert aligners[0].calls[4]["feature_embeddings"][:, :, 0].tolist() == [
        [406, 407],
        [402, 403],
    ]
    assert aligners[0].calls[5]["feature_embeddings"][:, :, 0].tolist() == [
        [504, 505],
        [500, 501],
    ]
    captured_features = model.graph_learner.last_context_features
    assert captured_features is not None
    assert captured_features.shape == (1, 2, 24)
    torch.testing.assert_close(
        captured_features[0, 0],
        _fixed_line_edge_slot_vector_from_canonical_calls(
            aligners[0].calls,
            raw_graph=prompt_pool.raw_graph,
            edge_index=0,
            edge_object_index=1,
            output_dim=4,
        ),
    )
    torch.testing.assert_close(
        captured_features[0, 1],
        _fixed_line_edge_slot_vector_from_canonical_calls(
            aligners[0].calls,
            raw_graph=prompt_pool.raw_graph,
            edge_index=1,
            edge_object_index=0,
            output_dim=4,
        ),
    )


def test_line_graph_classifier_reuses_shared_canonical_node_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
    prompt_pool = _shared_source_raw_prompt_pool()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert len(aligners) == 1
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (1, 1, 3, 2),
        (1, 1, 3, 2),
        (1, 1, 3, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
    ]
    captured_features = model.graph_learner.last_context_features
    assert captured_features is not None
    assert captured_features.shape == (1, 2, 24)
    torch.testing.assert_close(
        captured_features[0, 0],
        _fixed_line_edge_slot_vector_from_canonical_calls(
            aligners[0].calls,
            raw_graph=prompt_pool.raw_graph,
            edge_index=0,
            edge_object_index=0,
            output_dim=4,
        ),
    )
    torch.testing.assert_close(
        captured_features[0, 1],
        _fixed_line_edge_slot_vector_from_canonical_calls(
            aligners[0].calls,
            raw_graph=prompt_pool.raw_graph,
            edge_index=1,
            edge_object_index=1,
            output_dim=4,
        ),
    )
    torch.testing.assert_close(captured_features[0, 0, 0:8], captured_features[0, 1, 0:8])


def test_line_graph_classifier_rejects_disagreeing_shared_node_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )

    with pytest.raises(ValueError, match="component node observations disagree.*node 0 clean"):
        model.forward_prompt_pool(_shared_source_raw_prompt_pool(disagree=True), reduce="mean")


def test_heterograph_classifier_reuses_shared_canonical_node_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
    prompt_pool = _shared_source_raw_prompt_pool()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert len(aligners) == 1
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (1, 1, 3, 2),
        (1, 1, 3, 2),
        (1, 1, 3, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
    ]
    captured = model.graph_learner.last_call
    assert captured is not None
    node_features = captured["node_features"]
    edge_features = captured["edge_features"]
    assert isinstance(node_features, torch.Tensor)
    assert isinstance(edge_features, torch.Tensor)
    assert node_features.shape == (1, 3, 24)
    assert edge_features.shape == (1, 2, 24)
    torch.testing.assert_close(
        node_features[0, 0],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=0,
            output_dim=4,
            role_ids=(_ROLE_CLEAN, _ROLE_CORRUPT, _ROLE_GRAD),
        ),
    )
    torch.testing.assert_close(
        node_features[0, 1],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=1,
            output_dim=4,
            role_ids=(_ROLE_CLEAN, _ROLE_CORRUPT, _ROLE_GRAD),
        ),
    )
    torch.testing.assert_close(
        edge_features[0, 0],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=0,
            output_dim=4,
            offset=3,
            role_ids=(_ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD),
        ),
    )


def test_heterograph_classifier_rejects_disagreeing_shared_node_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )

    with pytest.raises(ValueError, match="component node observations disagree.*node 0 clean"):
        model.forward_prompt_pool(_shared_source_raw_prompt_pool(disagree=True), reduce="mean")


def test_line_graph_classifier_chunks_raw_groups_before_operator_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    transport_edge_counts: list[int] = []
    dense_bank_shapes: list[tuple[str, tuple[int, ...]]] = []
    original_transport = feature_attention_adapter._edge_operator_transports
    original_dense_bank = feature_attention_adapter._dense_payload_bank

    def _capture_transport(
        raw_graph: RawGraphArtifact,
        payload_group: EdgeShapeGroupPayload,
        *,
        clean: torch.Tensor,
        corrupt: torch.Tensor,
        grad: torch.Tensor,
        operator_factors: feature_attention_adapter._RawOperatorFactorBatch | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        transport_edge_counts.append(int(payload_group.edge_indices.numel()))
        return original_transport(
            raw_graph,
            payload_group,
            clean=clean,
            corrupt=corrupt,
            grad=grad,
            operator_factors=operator_factors,
        )

    monkeypatch.setattr(feature_attention_adapter, "_edge_operator_transports", _capture_transport)

    def _capture_dense_bank(
        values: torch.Tensor,
        *,
        payload_group: EdgeShapeGroupPayload,
        role: str,
        device: torch.device,
    ) -> torch.Tensor:
        dense_bank_shapes.append((role, tuple(values.shape)))
        return original_dense_bank(
            values,
            payload_group=payload_group,
            role=role,
            device=device,
        )

    monkeypatch.setattr(feature_attention_adapter, "_dense_payload_bank", _capture_dense_bank)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
        for role_id in (_ROLE_CLEAN, _ROLE_CORRUPT, _ROLE_GRAD, _ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD):
            model.feature_role_embeddings.weight[role_id, 0] = 100.0 * float(role_id)
    prompt_pool = _multi_edge_raw_prompt_pool()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert transport_edge_counts == [1, 1]
    assert dense_bank_shapes
    assert max(shape[1] for _role, shape in dense_bank_shapes if len(shape) >= 2) == 1
    assert len(aligners) == 1
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (1, 1, 1, 2),
    ] * 18
    assert aligners[0].calls[0]["feature_embeddings"] is not None
    assert aligners[0].calls[0]["feature_embeddings"][0, :, 0].tolist() == [0.0, 1.0]
    assert aligners[0].calls[1]["feature_embeddings"][0, :, 0].tolist() == [100.0, 101.0]
    assert aligners[0].calls[2]["feature_embeddings"][0, :, 0].tolist() == [200.0, 201.0]
    assert aligners[0].calls[12]["feature_embeddings"][0, :, 0].tolist() == [306.0, 307.0]
    assert aligners[0].calls[15]["feature_embeddings"][0, :, 0].tolist() == [302.0, 303.0]
    captured_features = model.graph_learner.last_context_features
    assert captured_features is not None
    assert captured_features.shape == (1, 2, 24)
    calls = aligners[0].calls
    expected_edge0 = _fixed_role_slot_vector(
        {
            _ROLE_CLEAN: calls[0]["features"][0, 0, 0],
            _ROLE_CORRUPT: calls[1]["features"][0, 0, 0],
            _ROLE_GRAD: calls[5]["features"][0, 0, 0],
            _ROLE_W_CLEAN: calls[15]["features"][0, 0, 0],
            _ROLE_W_CORRUPT: calls[16]["features"][0, 0, 0],
            _ROLE_WT_GRAD: calls[17]["features"][0, 0, 0],
        },
        output_dim=4,
    )
    expected_edge1 = _fixed_role_slot_vector(
        {
            _ROLE_CLEAN: calls[6]["features"][0, 0, 0],
            _ROLE_CORRUPT: calls[7]["features"][0, 0, 0],
            _ROLE_GRAD: calls[11]["features"][0, 0, 0],
            _ROLE_W_CLEAN: calls[12]["features"][0, 0, 0],
            _ROLE_W_CORRUPT: calls[13]["features"][0, 0, 0],
            _ROLE_WT_GRAD: calls[14]["features"][0, 0, 0],
        },
        output_dim=4,
    )
    torch.testing.assert_close(
        captured_features[0, 0],
        expected_edge0,
    )
    torch.testing.assert_close(
        captured_features[0, 1],
        expected_edge1,
    )


def test_line_graph_classifier_wires_token_position_source_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    monkeypatch.setattr(
        feature_attention_adapter,
        "build_token_position_source_coefficients",
        lambda **_kwargs: pytest.fail(
            "token-position coefficients should be built only for selected contexts"
        ),
    )
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
    raw_graph = RawGraphArtifact(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0]),
        node_names=("tokens", "dst"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="tokens",
                dst_name="dst",
                src_module_name="tokens",
                dst_module_name="dst",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(5, 2),
                read_matrix=torch.eye(2),
                src_state_kind="token_position_coefficients",
                src_vocab_size=3,
                src_pos_size=2,
            ),
        ),
        num_nodes=2,
        num_edges=1,
    )
    payload_group = EdgeShapeGroupPayload(
        group_index=0,
        edge_indices=torch.tensor([0], dtype=torch.long),
        edge_source_state_indices=torch.tensor([0], dtype=torch.long),
        edge_dest_state_indices=torch.tensor([0], dtype=torch.long),
        source_clean=None,
        source_corrupt=None,
        dest_grad=torch.tensor([[[[0.5, 1.5], [2.5, 3.5]]]]),
        position_mask=torch.tensor([[True, True]], dtype=torch.bool),
        source_clean_token_ids=torch.tensor([[1, 2]], dtype=torch.long),
        source_corrupt_token_ids=torch.tensor([[0, 1]], dtype=torch.long),
        source_vocab_size=3,
        source_pos_size=2,
        source_grad=torch.zeros((1, 1, 2, 5), dtype=torch.float32),
        dest_clean=torch.tensor([[[[10.0, 11.0], [12.0, 13.0]]]]),
        dest_corrupt=torch.tensor([[[[14.0, 15.0], [16.0, 17.0]]]]),
    )
    prompt_pool = RawPromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        raw_graph=raw_graph,
        line_graph=DirectedLineGraph(
            edge_index=torch.empty((2, 0), dtype=torch.long),
            pivot_node_index=torch.empty((0,), dtype=torch.long),
            num_nodes=1,
        ),
        node_labels=raw_graph.ground_truth_mask,
        group_payloads=(payload_group,),
        position_mask=payload_group.position_mask,
        clean_inputs=torch.tensor([[1, 2]], dtype=torch.long),
        corrupt_inputs=torch.tensor([[0, 1]], dtype=torch.long),
    )

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert len(aligners) == 1
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (2, 1, 1, 2),
        (2, 1, 1, 2),
        (2, 1, 1, 2),
        (2, 1, 1, 5),
        (2, 1, 1, 5),
        (2, 1, 1, 5),
        (2, 1, 1, 2),
        (2, 1, 1, 2),
        (2, 1, 1, 5),
    ]
    clean_call = aligners[0].calls[3]
    corrupt_call = aligners[0].calls[4]
    assert clean_call["features"][0, 0, 0].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]
    assert clean_call["features"][1, 0, 0].tolist() == [0.0, 0.0, 1.0, 0.0, 1.0]
    assert corrupt_call["features"][0, 0, 0].tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]
    assert corrupt_call["features"][1, 0, 0].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0]


def test_line_graph_classifier_reassembles_multiple_shape_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
    prompt_pool = _two_group_raw_prompt_pool()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert len(aligners) == 1
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (1, 1, 2, 1),
        (1, 1, 2, 1),
        (1, 1, 2, 1),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
        (1, 1, 1, 1),
        (1, 1, 1, 1),
        (1, 1, 1, 1),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
    ]
    captured_features = model.graph_learner.last_context_features
    assert captured_features is not None
    assert captured_features.shape == (1, 2, 24)
    calls = aligners[0].calls
    expected_edge0 = _fixed_role_slot_vector(
        {
            _ROLE_CLEAN: calls[3]["features"][0, 0, 0],
            _ROLE_CORRUPT: calls[4]["features"][0, 0, 0],
            _ROLE_GRAD: calls[5]["features"][0, 0, 1],
            _ROLE_W_CLEAN: calls[9]["features"][0, 0, 0],
            _ROLE_W_CORRUPT: calls[10]["features"][0, 0, 0],
            _ROLE_WT_GRAD: calls[11]["features"][0, 0, 0],
        },
        output_dim=4,
    )
    expected_edge1 = _fixed_role_slot_vector(
        {
            _ROLE_CLEAN: calls[0]["features"][0, 0, 0],
            _ROLE_CORRUPT: calls[1]["features"][0, 0, 0],
            _ROLE_GRAD: calls[2]["features"][0, 0, 1],
            _ROLE_W_CLEAN: calls[6]["features"][0, 0, 0],
            _ROLE_W_CORRUPT: calls[7]["features"][0, 0, 0],
            _ROLE_WT_GRAD: calls[8]["features"][0, 0, 0],
        },
        output_dim=4,
    )
    torch.testing.assert_close(
        captured_features[0, 0],
        expected_edge0,
    )
    torch.testing.assert_close(
        captured_features[0, 1],
        expected_edge1,
    )


def test_line_graph_classifier_uses_real_tabpfn_custom_embedding_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dagformer_adapter,
        "DAGformerLineGraphClassifier",
        _CaptureLineGraphLearner,
    )
    model = FeatureAttentionLineGraphClassifier(
        input_dim=6 * 8,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=1,
            max_batch_size=16,
            train_upstream=False,
        ),
    )
    prompt_pool = _multi_edge_raw_prompt_pool()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    captured_features = model.graph_learner.last_context_features
    assert captured_features is not None
    assert captured_features.shape == (1, 2, 48)
    assert torch.isfinite(captured_features).all()
    assert "add_embeddings" not in model.aligner.model.__dict__


def test_line_graph_feature_attention_query_chunks_single_wide_raw_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dagformer_adapter,
        "DAGformerLineGraphClassifier",
        _CaptureLineGraphLearner,
    )
    events: list[dict[str, object]] = []
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_STDOUT", "0")
    monkeypatch.setattr(
        "mi.utils.memory_profile._write_profile_payload",
        lambda payload: events.append(dict(payload)),
    )
    model = FeatureAttentionLineGraphClassifier(
        input_dim=6 * 8,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=1,
            max_batch_size=100,
            max_feature_axis_attention_score_elements=6,
            train_upstream=False,
        ),
    )
    prompt_pool = _multi_edge_raw_prompt_pool()

    with torch.no_grad():
        logits, edge_losses = model.forward_prompt_pool(prompt_pool, reduce="mean")

    captured_features = model.graph_learner.last_context_features
    summary_stream_starts = [
        event
        for event in events
        if event.get("tag")
        == "tabpfn 1d feature attention summary-token streamed attention"
        and event.get("phase") == "start"
    ]
    model_call_starts = [
        event
        for event in events
        if event.get("tag") == "tabpfn 1d feature attention model call"
        and event.get("phase") == "start"
        and event["fields"]["feature_axis_tokens"] == 3
    ]
    assert edge_losses == []
    assert logits.shape == (2, 48)
    assert torch.isfinite(logits).all()
    assert model.graph_learner.context_batch_sizes == [1]
    assert captured_features is not None
    assert captured_features.shape == (1, 2, 48)
    assert torch.isfinite(captured_features).all()
    assert summary_stream_starts
    assert model_call_starts
    assert all(
        event["fields"]["feature_axis_token_state_streaming_applied"] is True
        for event in model_call_starts
    )
    assert all(
        event["fields"]["feature_axis_query_chunking_applied"] is True
        for event in model_call_starts
    )
    assert all(
        event["fields"]["feature_axis_key_value_chunking_applied"] is True
        for event in model_call_starts
    )
    assert all(
        event["fields"]["feature_axis_key_value_chunk_tokens"]
        == event["fields"]["feature_axis_query_chunk_tokens"]
        for event in model_call_starts
    )


def test_heterograph_feature_attention_query_chunks_single_wide_raw_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dagformer_adapter,
        "StructuralHeterographDAGformerClassifier",
        _CaptureHeterographLearner,
    )
    events: list[dict[str, object]] = []
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_STDOUT", "0")
    monkeypatch.setattr(
        "mi.utils.memory_profile._write_profile_payload",
        lambda payload: events.append(dict(payload)),
    )
    model = FeatureAttentionHeterographClassifier(
        input_dim=6 * 8,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=1,
            max_batch_size=100,
            max_feature_axis_attention_score_elements=6,
            train_upstream=False,
        ),
    )
    prompt_pool = _multi_edge_raw_prompt_pool()

    with torch.no_grad():
        logits, edge_losses = model.forward_prompt_pool(prompt_pool, reduce="mean")

    summary_stream_starts = [
        event
        for event in events
        if event.get("tag")
        == "tabpfn 1d feature attention summary-token streamed attention"
        and event.get("phase") == "start"
    ]
    model_call_starts = [
        event
        for event in events
        if event.get("tag") == "tabpfn 1d feature attention model call"
        and event.get("phase") == "start"
        and event["fields"]["feature_axis_tokens"] == 3
    ]
    assert edge_losses == []
    assert logits.shape == (2, 48)
    assert torch.isfinite(logits).all()
    assert model.graph_learner.context_batch_sizes == [1]
    assert model.graph_learner.last_call is not None
    assert torch.isfinite(model.graph_learner.last_call["node_features"]).all()
    assert torch.isfinite(model.graph_learner.last_call["edge_features"]).all()
    assert summary_stream_starts
    assert model_call_starts
    assert all(
        event["fields"]["feature_axis_token_state_streaming_applied"] is True
        for event in model_call_starts
    )
    assert all(
        event["fields"]["feature_axis_query_chunking_applied"] is True
        for event in model_call_starts
    )
    assert all(
        event["fields"]["feature_axis_key_value_chunking_applied"] is True
        for event in model_call_starts
    )
    assert all(
        event["fields"]["feature_axis_key_value_chunk_tokens"]
        == event["fields"]["feature_axis_query_chunk_tokens"]
        for event in model_call_starts
    )


def test_heterograph_classifier_wires_component_and_edge_tokens_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
    )
    assert model.graph_learner.use_node_type_embedding is False
    _set_role_embedding_offsets(model)
    prompt_pool = _multi_edge_raw_prompt_pool()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert len(aligners) == 1
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (1, 1, 4, 2),
        (1, 1, 4, 2),
        (1, 1, 4, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
        (1, 1, 2, 2),
    ]
    assert aligners[0].calls[0]["feature_embeddings"][:, :, 0].tolist() == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
    ]
    assert aligners[0].calls[1]["feature_embeddings"][:, :, 0].tolist() == [
        [100, 101],
        [102, 103],
        [104, 105],
        [106, 107],
    ]
    assert aligners[0].calls[3]["feature_embeddings"][:, :, 0].tolist() == [
        [306, 307],
        [302, 303],
    ]
    captured = model.graph_learner.last_call
    assert captured is not None
    node_features = captured["node_features"]
    edge_features = captured["edge_features"]
    assert isinstance(node_features, torch.Tensor)
    assert isinstance(edge_features, torch.Tensor)
    assert node_features.shape == (1, 4, 24)
    assert edge_features.shape == (1, 2, 24)
    torch.testing.assert_close(
        node_features[0, 0],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=0,
            output_dim=4,
            role_ids=(_ROLE_CLEAN, _ROLE_CORRUPT, _ROLE_GRAD),
        ),
    )
    torch.testing.assert_close(
        node_features[0, 3],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=3,
            output_dim=4,
            role_ids=(_ROLE_CLEAN, _ROLE_CORRUPT, _ROLE_GRAD),
        ),
    )
    torch.testing.assert_close(
        edge_features[0, 0],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=1,
            output_dim=4,
            offset=3,
            role_ids=(_ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD),
        ),
    )
    torch.testing.assert_close(
        edge_features[0, 1],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=0,
            output_dim=4,
            offset=3,
            role_ids=(_ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD),
        ),
    )


def test_heterograph_classifier_chunks_edge_groups_before_operator_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    transport_edge_counts: list[int] = []
    dense_bank_shapes: list[tuple[str, tuple[int, ...]]] = []
    original_transport = feature_attention_adapter._edge_operator_transports
    original_dense_bank = feature_attention_adapter._dense_payload_bank

    def _capture_transport(
        raw_graph: RawGraphArtifact,
        payload_group: EdgeShapeGroupPayload,
        *,
        clean: torch.Tensor,
        corrupt: torch.Tensor,
        grad: torch.Tensor,
        operator_factors: feature_attention_adapter._RawOperatorFactorBatch | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        transport_edge_counts.append(int(payload_group.edge_indices.numel()))
        return original_transport(
            raw_graph,
            payload_group,
            clean=clean,
            corrupt=corrupt,
            grad=grad,
            operator_factors=operator_factors,
        )

    monkeypatch.setattr(feature_attention_adapter, "_edge_operator_transports", _capture_transport)

    def _capture_dense_bank(
        values: torch.Tensor,
        *,
        payload_group: EdgeShapeGroupPayload,
        role: str,
        device: torch.device,
    ) -> torch.Tensor:
        dense_bank_shapes.append((role, tuple(values.shape)))
        return original_dense_bank(
            values,
            payload_group=payload_group,
            role=role,
            device=device,
        )

    monkeypatch.setattr(feature_attention_adapter, "_dense_payload_bank", _capture_dense_bank)
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
        for role_id in (_ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD):
            model.feature_role_embeddings.weight[role_id, 0] = 100.0 * float(role_id)
    prompt_pool = _multi_edge_raw_prompt_pool()

    model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert transport_edge_counts == [1, 1]
    assert dense_bank_shapes
    assert max(shape[1] for _role, shape in dense_bank_shapes if len(shape) >= 2) == 1
    node_groups = list(
        model._collect_component_node_groups(
            _multi_edge_raw_graph(),
            prompt_pool.group_payloads,
            aligner=model.aligner,
            position_mask=prompt_pool.position_mask,
        )
    )
    assert node_groups
    assert max(int(values.shape[2]) for _node_indices, values in node_groups) == 1
    assert len(aligners) == 1
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
        (1, 1, 1, 2),
    ]
    assert aligners[0].calls[12]["feature_embeddings"] is not None
    assert aligners[0].calls[12]["feature_embeddings"][0, :, 0].tolist() == [
        306.0,
        307.0,
    ]
    assert aligners[0].calls[13]["feature_embeddings"][0, :, 0].tolist() == [
        406.0,
        407.0,
    ]
    assert aligners[0].calls[14]["feature_embeddings"][0, :, 0].tolist() == [
        504.0,
        505.0,
    ]
    assert aligners[0].calls[15]["feature_embeddings"][0, :, 0].tolist() == [
        302.0,
        303.0,
    ]
    captured = model.graph_learner.last_call
    assert captured is not None
    edge_features = captured["edge_features"]
    assert isinstance(edge_features, torch.Tensor)
    assert edge_features.shape == (1, 2, 24)
    torch.testing.assert_close(
        edge_features[0, 0],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=0,
            output_dim=4,
            offset=15,
            role_ids=(_ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD),
        ),
    )
    torch.testing.assert_close(
        edge_features[0, 1],
        _fixed_role_slot_vector_from_calls(
            aligners[0].calls,
            object_index=0,
            output_dim=4,
            offset=12,
            role_ids=(_ROLE_W_CLEAN, _ROLE_W_CORRUPT, _ROLE_WT_GRAD),
        ),
    )


def test_heterograph_classifier_streamed_eval_matches_full_context_feature_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners: list[_CaptureContextAligner] = []

    def _make_capture_aligner(config: FeatureAttentionConfig) -> _CaptureContextAligner:
        aligner = _CaptureContextAligner(
            output_dim=4,
            embedding_offset=1000 * len(aligners),
            max_batch_size=config.max_batch_size,
        )
        aligners.append(aligner)
        return aligner

    monkeypatch.setattr(feature_attention_adapter, "_make_aligner", _make_capture_aligner)
    prompt_pool = _with_two_valid_contexts(_multi_edge_raw_prompt_pool())
    monkeypatch.setattr(
        dagformer_adapter,
        "StructuralHeterographDAGformerClassifier",
        _CaptureHeterographLearner,
    )
    reference = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=None),
    )
    monkeypatch.setattr(
        dagformer_adapter,
        "StructuralHeterographDAGformerClassifier",
        _StreamingHeterographLearner,
    )
    streamed = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )
    with torch.no_grad():
        reference.feature_role_embeddings.weight.zero_()
        streamed.feature_role_embeddings.weight.zero_()

    reference.eval()
    streamed.eval()
    with torch.no_grad():
        reference_logits, reference_losses = reference.forward_prompt_pool(
            prompt_pool,
            reduce="mean",
        )
        streamed_logits, streamed_losses = streamed.forward_prompt_pool(
            prompt_pool,
            reduce="mean",
        )

    assert reference_losses == []
    assert streamed_losses == []
    torch.testing.assert_close(streamed_logits, reference_logits)
    assert reference.graph_learner.context_batch_sizes == [2]
    assert streamed.graph_learner.context_batch_sizes == [1, 1]
    assert all(
        int(call["features"].shape[0]) == 1
        for call in streamed.aligner.calls
    )


def test_line_graph_classifier_streamed_eval_matches_full_context_feature_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners: list[_CaptureContextAligner] = []

    def _make_capture_aligner(config: FeatureAttentionConfig) -> _CaptureContextAligner:
        aligner = _CaptureContextAligner(
            output_dim=4,
            embedding_offset=1000 * len(aligners),
            max_batch_size=config.max_batch_size,
        )
        aligners.append(aligner)
        return aligner

    monkeypatch.setattr(feature_attention_adapter, "_make_aligner", _make_capture_aligner)
    base_pool = _multi_edge_raw_prompt_pool()
    position_mask = torch.tensor([[True, True]], dtype=torch.bool)
    prompt_pool = replace(
        base_pool,
        position_mask=position_mask,
        group_payloads=(
            replace(base_pool.group_payloads[0], position_mask=position_mask),
        ),
    )

    monkeypatch.setattr(
        dagformer_adapter,
        "DAGformerLineGraphClassifier",
        _CaptureLineGraphLearner,
    )
    reference = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=None),
    )
    monkeypatch.setattr(
        dagformer_adapter,
        "DAGformerLineGraphClassifier",
        _StreamingLineGraphLearner,
    )
    streamed = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )
    with torch.no_grad():
        reference.feature_role_embeddings.weight.zero_()
        streamed.feature_role_embeddings.weight.zero_()

    reference.eval()
    streamed.eval()
    with torch.no_grad():
        reference_logits, reference_losses = reference.forward_prompt_pool(
            prompt_pool,
            reduce="mean",
        )
        streamed_logits, streamed_losses = streamed.forward_prompt_pool(
            prompt_pool,
            reduce="mean",
        )

    assert reference_losses == []
    assert streamed_losses == []
    torch.testing.assert_close(streamed_logits, reference_logits)
    assert streamed.graph_learner.context_batch_sizes == [1, 1]
    assert all(int(call["features"].shape[0]) == 1 for call in streamed.aligner.calls)


def test_line_graph_feature_attention_max_batch_bounds_inner_alignment_not_graph_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    base_pool = _multi_edge_raw_prompt_pool()
    position_mask = torch.tensor([[True, True]], dtype=torch.bool)
    first_edge_payload = feature_attention_adapter._slice_payload_group_edges(
        replace(base_pool.group_payloads[0], position_mask=position_mask),
        start=0,
        stop=1,
    )
    second_edge_payload = feature_attention_adapter._slice_payload_group_edges(
        replace(base_pool.group_payloads[0], position_mask=position_mask),
        start=1,
        stop=2,
    )
    prompt_pool = replace(
        base_pool,
        position_mask=position_mask,
        group_payloads=(first_edge_payload, second_edge_payload),
    )
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=2),
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
    model.eval()

    with torch.no_grad():
        model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert model.graph_learner.context_batch_sizes == [2]
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (2, 1, 1, 2),
    ] * 18


def test_heterograph_feature_attention_max_batch_bounds_inner_alignment_not_graph_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    base_pool = _multi_edge_raw_prompt_pool()
    position_mask = torch.tensor([[True, True]], dtype=torch.bool)
    first_edge_payload = feature_attention_adapter._slice_payload_group_edges(
        replace(base_pool.group_payloads[0], position_mask=position_mask),
        start=0,
        stop=1,
    )
    second_edge_payload = feature_attention_adapter._slice_payload_group_edges(
        replace(base_pool.group_payloads[0], position_mask=position_mask),
        start=1,
        stop=2,
    )
    prompt_pool = replace(
        base_pool,
        position_mask=position_mask,
        group_payloads=(first_edge_payload, second_edge_payload),
    )
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=8),
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
    model.eval()

    with torch.no_grad():
        model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert model.graph_learner.context_batch_sizes == [2]
    assert all(int(call["features"].shape[0]) == 2 for call in aligners[0].calls)
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (2, 1, 4, 2),
        (2, 1, 4, 2),
        (2, 1, 4, 2),
    ] + [
        (2, 1, 1, 2),
    ] * 6


def test_line_graph_feature_attention_token_budget_chunks_inner_contexts_not_graph_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    events: list[dict[str, object]] = []
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_STDOUT", "0")
    monkeypatch.setattr(
        "mi.utils.memory_profile._write_profile_payload",
        lambda payload: events.append(dict(payload)),
    )
    prompt_pool = _with_two_valid_contexts(_multi_edge_raw_prompt_pool())
    model = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(
            output_dim=4,
            max_batch_size=100,
            max_feature_axis_attention_score_elements=18,
        ),
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
    model.eval()

    with torch.no_grad():
        model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert model.graph_learner.context_batch_sizes == [2]
    assert len(aligners[0].calls) == 18
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (2, 1, 1, 2),
    ] * 18
    plan_event = next(
        event
        for event in events
        if event.get("tag") == "feature_attention line streamed plan"
        and event.get("phase") == "mark"
    )
    actual_object_chunk_size = max(int(call["features"].shape[2]) for call in aligners[0].calls)
    assert actual_object_chunk_size == 1
    assert plan_event["fields"]["feature_attention_max_object_count"] == actual_object_chunk_size


def test_heterograph_feature_attention_token_budget_chunks_inner_contexts_not_graph_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    events: list[dict[str, object]] = []
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_STDOUT", "0")
    monkeypatch.setattr(
        "mi.utils.memory_profile._write_profile_payload",
        lambda payload: events.append(dict(payload)),
    )
    prompt_pool = _with_two_valid_contexts(_multi_edge_raw_prompt_pool())
    model = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(
            output_dim=4,
            max_batch_size=100,
            max_feature_axis_attention_score_elements=18,
        ),
    )
    with torch.no_grad():
        model.feature_role_embeddings.weight.zero_()
    model.eval()

    with torch.no_grad():
        model.forward_prompt_pool(prompt_pool, reduce="mean")

    assert model.graph_learner.context_batch_sizes == [2]
    assert len(aligners[0].calls) == 18
    assert [tuple(call["features"].shape) for call in aligners[0].calls] == [
        (2, 1, 1, 2),
    ] * 18
    plan_event = next(
        event
        for event in events
        if event.get("tag") == "feature_attention component_edge_incidence streamed plan"
        and event.get("phase") == "mark"
    )
    actual_object_chunk_size = max(int(call["features"].shape[2]) for call in aligners[0].calls)
    assert actual_object_chunk_size == 1
    assert plan_event["fields"]["feature_attention_max_object_count"] == actual_object_chunk_size


def test_line_graph_feature_attention_chunks_inner_contexts_when_graph_batch_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    monkeypatch.setattr(
        dagformer_adapter,
        "DAGformerLineGraphClassifier",
        _FullContextLineGraphLearner,
    )
    prompt_pool = _with_two_valid_contexts(_multi_edge_raw_prompt_pool())
    reference = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=None),
    )
    chunked = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )
    with torch.no_grad():
        reference.feature_role_embeddings.weight.zero_()
        chunked.feature_role_embeddings.weight.zero_()
    reference.train()
    chunked.train()

    reference_logits, reference_losses = reference.forward_prompt_pool(prompt_pool, reduce="mean")
    chunked_logits, chunked_losses = chunked.forward_prompt_pool(prompt_pool, reduce="mean")

    assert reference_losses == []
    assert chunked_losses == []
    torch.testing.assert_close(chunked_logits, reference_logits)
    assert reference.graph_learner.context_batch_sizes == [2]
    assert chunked.graph_learner.context_batch_sizes == [2]
    assert [tuple(call["features"].shape) for call in aligners[1].calls] == [
        (1, 1, 1, 2),
    ] * 36


def test_heterograph_feature_attention_chunks_inner_contexts_when_graph_batch_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners = _patch_classifier_dependencies(monkeypatch, output_dim=4)
    monkeypatch.setattr(
        dagformer_adapter,
        "StructuralHeterographDAGformerClassifier",
        _FullContextHeterographLearner,
    )
    prompt_pool = _with_two_valid_contexts(_multi_edge_raw_prompt_pool())
    reference = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=None),
    )
    chunked = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )
    with torch.no_grad():
        reference.feature_role_embeddings.weight.zero_()
        chunked.feature_role_embeddings.weight.zero_()
    reference.train()
    chunked.train()

    reference_logits, reference_losses = reference.forward_prompt_pool(prompt_pool, reduce="mean")
    chunked_logits, chunked_losses = chunked.forward_prompt_pool(prompt_pool, reduce="mean")

    assert reference_losses == []
    assert chunked_losses == []
    torch.testing.assert_close(chunked_logits, reference_logits)
    assert reference.graph_learner.context_batch_sizes == [2]
    assert chunked.graph_learner.context_batch_sizes == [2]
    assert [tuple(call["features"].shape) for call in aligners[1].calls] == [
        (1, 1, 1, 2),
    ] * 36


def test_line_graph_feature_attention_training_backward_reaches_payload_and_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners: list[_GradientContextAligner] = []

    def _make_gradient_aligner(config: FeatureAttentionConfig) -> _GradientContextAligner:
        aligner = _GradientContextAligner(
            output_dim=4,
            max_batch_size=config.max_batch_size,
        )
        aligners.append(aligner)
        return aligner

    monkeypatch.setattr(feature_attention_adapter, "_make_aligner", _make_gradient_aligner)
    monkeypatch.setattr(
        dagformer_adapter,
        "DAGformerLineGraphClassifier",
        _FullContextLineGraphLearner,
    )
    base_pool = _with_two_valid_contexts(_multi_edge_raw_prompt_pool())
    base_payload = base_pool.group_payloads[0]
    reference_payload = replace(
        base_payload,
        source_clean=base_payload.source_clean.clone().requires_grad_(True),
        source_corrupt=base_payload.source_corrupt.clone().requires_grad_(True),
        dest_grad=base_payload.dest_grad.clone().requires_grad_(True),
    )
    chunked_payload = replace(
        base_payload,
        source_clean=base_payload.source_clean.clone().requires_grad_(True),
        source_corrupt=base_payload.source_corrupt.clone().requires_grad_(True),
        dest_grad=base_payload.dest_grad.clone().requires_grad_(True),
    )
    reference_pool = replace(base_pool, group_payloads=(reference_payload,))
    chunked_pool = replace(base_pool, group_payloads=(chunked_payload,))
    reference = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=None),
    )
    chunked = FeatureAttentionLineGraphClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )
    chunked.load_state_dict(reference.state_dict())
    reference.train()
    chunked.train()

    reference_logits, reference_losses = reference.forward_prompt_pool(
        reference_pool,
        reduce="mean",
    )
    chunked_logits, chunked_losses = chunked.forward_prompt_pool(
        chunked_pool,
        reduce="mean",
    )
    reference_logits.square().sum().backward()
    chunked_logits.square().sum().backward()

    assert reference_losses == []
    assert chunked_losses == []
    torch.testing.assert_close(chunked_logits, reference_logits)
    assert reference.graph_learner.context_batch_sizes == [2]
    assert chunked.graph_learner.context_batch_sizes == [2]
    for attr in ("source_clean", "source_corrupt", "dest_grad"):
        reference_grad = getattr(reference_payload, attr).grad
        chunked_grad = getattr(chunked_payload, attr).grad
        assert reference_grad is not None
        assert chunked_grad is not None
        assert float(reference_grad.abs().sum().item()) > 0.0
        torch.testing.assert_close(chunked_grad, reference_grad)
    assert reference.feature_role_embeddings.weight.grad is not None
    assert chunked.feature_role_embeddings.weight.grad is not None
    assert float(reference.feature_role_embeddings.weight.grad.abs().sum().item()) > 0.0
    torch.testing.assert_close(
        chunked.feature_role_embeddings.weight.grad,
        reference.feature_role_embeddings.weight.grad,
    )
    assert aligners[0].scale.grad is not None
    assert aligners[1].scale.grad is not None
    assert float(aligners[0].scale.grad.abs().item()) > 0.0
    torch.testing.assert_close(aligners[1].scale.grad, aligners[0].scale.grad)


def test_heterograph_feature_attention_training_backward_reaches_payload_and_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligners: list[_GradientContextAligner] = []

    def _make_gradient_aligner(config: FeatureAttentionConfig) -> _GradientContextAligner:
        aligner = _GradientContextAligner(
            output_dim=4,
            max_batch_size=config.max_batch_size,
        )
        aligners.append(aligner)
        return aligner

    monkeypatch.setattr(feature_attention_adapter, "_make_aligner", _make_gradient_aligner)
    monkeypatch.setattr(
        dagformer_adapter,
        "StructuralHeterographDAGformerClassifier",
        _FullContextGradientHeterographLearner,
    )
    base_pool = _with_two_valid_contexts(_multi_edge_raw_prompt_pool())
    base_payload = base_pool.group_payloads[0]
    reference_payload = replace(
        base_payload,
        source_clean=base_payload.source_clean.clone().requires_grad_(True),
        source_corrupt=base_payload.source_corrupt.clone().requires_grad_(True),
        dest_grad=base_payload.dest_grad.clone().requires_grad_(True),
        source_grad=base_payload.source_grad.clone().requires_grad_(True),
        dest_clean=base_payload.dest_clean.clone().requires_grad_(True),
        dest_corrupt=base_payload.dest_corrupt.clone().requires_grad_(True),
    )
    chunked_payload = replace(
        base_payload,
        source_clean=base_payload.source_clean.clone().requires_grad_(True),
        source_corrupt=base_payload.source_corrupt.clone().requires_grad_(True),
        dest_grad=base_payload.dest_grad.clone().requires_grad_(True),
        source_grad=base_payload.source_grad.clone().requires_grad_(True),
        dest_clean=base_payload.dest_clean.clone().requires_grad_(True),
        dest_corrupt=base_payload.dest_corrupt.clone().requires_grad_(True),
    )
    reference_pool = replace(base_pool, group_payloads=(reference_payload,))
    chunked_pool = replace(base_pool, group_payloads=(chunked_payload,))
    reference = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=None),
    )
    chunked = FeatureAttentionHeterographClassifier(
        input_dim=_TEST_RAW_INPUT_DIM,
        feature_creation=FEATURE_CREATION_RAW,
        aligner_config=FeatureAttentionConfig(output_dim=4, max_batch_size=1),
    )
    chunked.load_state_dict(reference.state_dict())
    reference.train()
    chunked.train()

    reference_logits, reference_losses = reference.forward_prompt_pool(
        reference_pool,
        reduce="mean",
    )
    chunked_logits, chunked_losses = chunked.forward_prompt_pool(
        chunked_pool,
        reduce="mean",
    )
    reference_logits.square().sum().backward()
    chunked_logits.square().sum().backward()

    assert reference_losses == []
    assert chunked_losses == []
    torch.testing.assert_close(chunked_logits, reference_logits)
    assert reference.graph_learner.context_batch_sizes == [2]
    assert chunked.graph_learner.context_batch_sizes == [2]
    for attr in (
        "source_clean",
        "source_corrupt",
        "dest_grad",
        "source_grad",
        "dest_clean",
        "dest_corrupt",
    ):
        reference_grad = getattr(reference_payload, attr).grad
        chunked_grad = getattr(chunked_payload, attr).grad
        assert reference_grad is not None
        assert chunked_grad is not None
        assert float(reference_grad.abs().sum().item()) > 0.0
        torch.testing.assert_close(chunked_grad, reference_grad)
    assert reference.feature_role_embeddings.weight.grad is not None
    assert chunked.feature_role_embeddings.weight.grad is not None
    assert float(reference.feature_role_embeddings.weight.grad.abs().sum().item()) > 0.0
    torch.testing.assert_close(
        chunked.feature_role_embeddings.weight.grad,
        reference.feature_role_embeddings.weight.grad,
    )
    assert aligners[0].scale.grad is not None
    assert aligners[1].scale.grad is not None
    assert float(aligners[0].scale.grad.abs().item()) > 0.0
    torch.testing.assert_close(aligners[1].scale.grad, aligners[0].scale.grad)


def test_context_feature_alignment_ignores_nonfinite_masked_positions() -> None:
    class _ValidOnlyAligner(nn.Module):
        config = SimpleNamespace(input_dim=2, max_batch_size=8)

        def align_context_feature_tensor(
            self,
            features: torch.Tensor,
            *,
            position_mask: torch.Tensor,
            feature_embeddings: torch.Tensor | None = None,
            feature_embedding_chunker=None,
            feature_embedding_requires_grad: bool = False,
        ) -> torch.Tensor:
            del feature_embeddings, feature_embedding_chunker, feature_embedding_requires_grad
            assert torch.isfinite(features[position_mask]).all()
            return torch.zeros(
                *features.shape[:-1],
                2,
                dtype=features.dtype,
                device=features.device,
            )

    features = torch.tensor(
        [
            [
                [[1.0, 2.0]],
                [[float("nan"), float("inf")]],
            ]
        ],
        dtype=torch.float32,
    )
    position_mask = torch.tensor([[True, False]], dtype=torch.bool)

    aligned = feature_attention_adapter._align_context_features(
        _ValidOnlyAligner(),
        features,
        position_mask=position_mask,
        tag="test feature attention",
    )

    assert torch.equal(aligned, torch.zeros(1, 2, 1, 2))


def test_context_feature_alignment_suppresses_repeated_mark_when_aggregated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _AggregatingAligner(_CaptureContextAligner):
        def eval_feature_attention_observation_enabled(self) -> bool:
            return True

    features = torch.tensor([[[[1.0, 2.0]]]], dtype=torch.float32)
    position_mask = torch.tensor([[True]], dtype=torch.bool)
    monkeypatch.setattr(
        feature_attention_adapter,
        "profile_mark",
        lambda *_args, **_kwargs: pytest.fail(
            "aggregate evaluation mode must suppress the repeated alignment mark"
        ),
    )

    aligned = feature_attention_adapter._align_context_features(
        _AggregatingAligner(output_dim=2),
        features,
        position_mask=position_mask,
        tag="test feature attention",
    )

    assert tuple(aligned.shape) == (1, 1, 1, 2)


def test_context_feature_alignment_delegates_bounded_finite_scalar_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    features = torch.tensor([[[[1.0, 2.0]]]], dtype=torch.float32)
    position_mask = torch.tensor([[True]], dtype=torch.bool)
    checks: list[tuple[torch.Tensor, str, str]] = []

    def _record_checked_condition(
        condition: torch.Tensor,
        *,
        message: str,
        boundary: str,
    ) -> None:
        checks.append((condition, message, boundary))

    with monkeypatch.context() as guard:
        guard.setattr(
            feature_attention_adapter,
            "_checked_host_scalar_condition",
            _record_checked_condition,
        )
        aligned = feature_attention_adapter._align_context_features(
            _CaptureContextAligner(output_dim=2),
            features,
            position_mask=position_mask,
            tag="test feature attention",
        )

    assert tuple(aligned.shape) == (1, 1, 1, 2)
    assert len(checks) == 1
    condition, message, boundary = checks[0]
    assert condition.shape == torch.Size([])
    assert condition.dtype == torch.bool
    assert torch.equal(condition, torch.tensor(True))
    assert message == "test feature attention received non-finite raw feature values."
    assert boundary == "test feature attention finite raw-feature validation"


def test_context_feature_alignment_rejects_nonfinite_valid_positions() -> None:
    features = torch.tensor(
        [
            [
                [[float("nan"), 2.0]],
                [[3.0, 4.0]],
            ]
        ],
        dtype=torch.float32,
    )
    position_mask = torch.tensor([[True, False]], dtype=torch.bool)

    with pytest.raises(ValueError, match="non-finite raw feature values"):
        feature_attention_adapter._align_context_features(
            _CaptureContextAligner(output_dim=2),
            features,
            position_mask=position_mask,
            tag="test feature attention",
        )
