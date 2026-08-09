from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mi.graphs.operator_features import (
    OPERATOR_FEATURE_DIM,
    build_read_edge_feature,
    build_read_edge_feature_from_projections,
    build_write_edge_feature,
    project_read_matrix_for_composed_sketch,
    project_write_matrix_for_composed_sketch,
    resolve_auto_write_matrix,
    sketch_composed_operator,
    sketch_matrix,
)


def test_sketch_matrix_returns_cpu_tensor_for_cpu_input() -> None:
    matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    sketch = sketch_matrix(matrix)

    assert sketch.device.type == "cpu"
    assert sketch.dtype == torch.float32


def test_build_read_edge_feature_has_expected_flat_dim() -> None:
    write = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    read = torch.arange(20, dtype=torch.float32).reshape(4, 5)

    feature = build_read_edge_feature(write, read)

    assert feature.device.type == "cpu"
    assert feature.shape == (OPERATOR_FEATURE_DIM,)


def test_cached_composed_operator_projections_match_direct_feature() -> None:
    write = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    read = torch.arange(20, dtype=torch.float32).reshape(4, 5)

    direct = build_read_edge_feature(write, read)
    projected = build_read_edge_feature_from_projections(
        project_write_matrix_for_composed_sketch(write),
        project_read_matrix_for_composed_sketch(read),
    )

    assert torch.allclose(projected, direct)


def test_build_write_edge_feature_has_expected_flat_dim() -> None:
    write = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    feature = build_write_edge_feature(write)

    assert feature.device.type == "cpu"
    assert feature.shape == (OPERATOR_FEATURE_DIM,)


def test_resolve_auto_input_writer_concatenates_token_and_position_embeddings() -> None:
    token_embed = torch.ones(3, 2)
    pos_embed = torch.full((4, 2), 2.0)
    model = SimpleNamespace(
        wrapped_model=SimpleNamespace(
            embed=SimpleNamespace(W_E=token_embed),
            pos_embed=SimpleNamespace(W_pos=pos_embed),
        )
    )
    node = SimpleNamespace(weight="embed.W_E", head_idx=None, weight_head_dim=None)

    matrix = resolve_auto_write_matrix(model, node)

    assert torch.equal(matrix, torch.cat([token_embed, pos_embed], dim=0))


def test_resolve_auto_input_writer_fails_when_position_embedding_is_not_tensor() -> None:
    model = SimpleNamespace(
        wrapped_model=SimpleNamespace(
            embed=SimpleNamespace(W_E=torch.ones(3, 2)),
            pos_embed=SimpleNamespace(W_pos="not-a-tensor"),
        )
    )
    node = SimpleNamespace(weight="embed.W_E", head_idx=None, weight_head_dim=None)

    with pytest.raises(TypeError, match="not a tensor"):
        resolve_auto_write_matrix(model, node)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_composed_operator_sketch_keeps_heavy_projection_on_cuda() -> None:
    write = torch.randn(32, 48, device="cuda", dtype=torch.float32)
    read = torch.randn(48, 24, device="cuda", dtype=torch.float32)

    write_projected = project_write_matrix_for_composed_sketch(write)
    read_projected = project_read_matrix_for_composed_sketch(read)
    sketch = sketch_composed_operator(write, read)
    feature = build_read_edge_feature(write, read)

    assert write_projected.device.type == "cuda"
    assert read_projected.device.type == "cuda"
    assert sketch.device.type == "cuda"
    assert feature.device.type == "cuda"
    assert sketch.dtype == torch.float32
