from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from mi.importance.learned.backends import tabpfn_adapter
from mi.importance.learned.backends.tabpfn_adapter import (
    FeatureAttentionConfig,
    TabPFNFeatureAligner,
    _install_tabpfn_package_shim,
    load_tabpfn_model_config_class,
    load_tabpfn_module,
    tabpfn_src_root,
)


def _assert_module_origin_under_tabpfn_src(module_name: str) -> None:
    module = sys.modules[module_name]
    module_file = getattr(module, "__file__", None)
    assert isinstance(module_file, str)
    Path(module_file).resolve().relative_to(tabpfn_src_root().resolve())


def test_tabpfn_import_boundary_loads_base_architecture():
    transformer_class = load_tabpfn_module(
        "tabpfn.architectures.base.transformer"
    ).PerFeatureTransformer
    config_class = load_tabpfn_model_config_class()
    attention_module = load_tabpfn_module("tabpfn.architectures.base.attention")

    assert transformer_class.__name__ == "PerFeatureTransformer"
    assert config_class.__name__ == "ModelConfig"
    assert hasattr(attention_module, "__file__")
    _assert_module_origin_under_tabpfn_src(transformer_class.__module__)
    _assert_module_origin_under_tabpfn_src(config_class.__module__)
    _assert_module_origin_under_tabpfn_src(attention_module.__name__)


def test_tabpfn_import_boundary_rejects_preimported_non_submodule_package(
    tmp_path,
    monkeypatch,
):
    fake_module = ModuleType("tabpfn.external_conflict")
    fake_module.__file__ = str(tmp_path / "site-packages" / "tabpfn" / "other.py")
    monkeypatch.setitem(sys.modules, "tabpfn.external_conflict", fake_module)

    with pytest.raises(ImportError, match="checked-out TabPFN submodule"):
        _install_tabpfn_package_shim()


def test_tabpfn_import_boundary_rejects_mixed_origin_package(
    tmp_path,
    monkeypatch,
):
    fake_package = ModuleType("tabpfn")
    fake_package.__path__ = [  # type: ignore[attr-defined]
        str(tabpfn_src_root() / "tabpfn"),
        str(tmp_path / "site-packages" / "tabpfn"),
    ]
    monkeypatch.setitem(sys.modules, "tabpfn", fake_package)

    with pytest.raises(ImportError, match="checked-out TabPFN submodule"):
        _install_tabpfn_package_shim()


def test_tabpfn_feature_positional_embeddings_match_official_subspace_prefix_above_2000_ids() -> (
    None
):
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=192,
            num_layers=1,
            num_heads=6,
        )
    )
    feature_ids = torch.tensor([0, 1999], dtype=torch.long)

    explicit_embeddings = aligner.feature_positional_embeddings_for_ids(
        feature_ids,
        dtype=torch.float32,
    )
    embedded_x = torch.zeros(1, 1, 2001, 192)
    embedded_y = torch.zeros(1, 1, 192)
    official_x, _ = aligner.model.add_embeddings(
        embedded_x,
        embedded_y,
        data_dags=None,
        num_features=2001,
        seq_len=1,
    )

    torch.testing.assert_close(
        explicit_embeddings,
        official_x[0, 0, feature_ids],
        rtol=1e-5,
        atol=1e-6,
    )


def test_tabpfn_feature_positional_embeddings_match_official_sparse_positions_for_role_dim_16_path() -> (
    None
):
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=16,
            num_layers=1,
            num_heads=8,
        )
    )
    feature_ids = torch.tensor([0, 7, 31, 511], dtype=torch.long)

    explicit_embeddings = aligner.feature_positional_embeddings_for_ids(
        feature_ids,
        dtype=torch.float32,
    )
    embedded_x = torch.zeros(1, 1, 512, 16)
    embedded_y = torch.zeros(1, 1, 16)
    official_x, _ = aligner.model.add_embeddings(
        embedded_x,
        embedded_y,
        data_dags=None,
        num_features=512,
        seq_len=1,
    )

    torch.testing.assert_close(
        explicit_embeddings,
        official_x[0, 0, feature_ids],
        rtol=1e-5,
        atol=1e-6,
    )


def test_tabpfn_feature_positional_embeddings_are_stable_for_sparse_ids() -> None:
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=192,
            num_layers=1,
            num_heads=6,
        )
    )

    compact = aligner.feature_positional_embeddings_for_ids(
        torch.tensor([2000], dtype=torch.long),
        dtype=torch.float32,
    )
    sparse = aligner.feature_positional_embeddings_for_ids(
        torch.tensor([0, 2000, 100_000], dtype=torch.long),
        dtype=torch.float32,
    )

    torch.testing.assert_close(compact[0], sparse[1], rtol=1e-5, atol=1e-6)


def test_tabpfn_feature_positional_embeddings_allocate_only_required_upstream_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=192,
            num_layers=1,
            num_heads=6,
        )
    )
    randn_shapes: list[tuple[int, ...]] = []
    original_randn = torch.randn

    def _recording_randn(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size", ())
        if isinstance(shape, int):
            randn_shapes.append((shape,))
        else:
            randn_shapes.append(tuple(int(dim) for dim in shape))
        return original_randn(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", _recording_randn)

    embeddings = aligner.feature_positional_embeddings_for_ids(
        torch.tensor([0, 1_000], dtype=torch.long),
        dtype=torch.float32,
    )

    assert embeddings.shape == (2, 192)
    assert randn_shapes == [(1_001, 48)]


def test_tabpfn_feature_positional_embeddings_match_upstream_sparse_prefix_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=192,
            num_layers=1,
            num_heads=6,
        )
    )
    randn_shapes: list[tuple[int, ...]] = []
    original_randn = torch.randn

    def _recording_randn(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size", ())
        if isinstance(shape, int):
            randn_shapes.append((shape,))
        else:
            randn_shapes.append(tuple(int(dim) for dim in shape))
        return original_randn(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", _recording_randn)

    first = aligner.feature_positional_embeddings_for_ids(
        torch.tensor([1_000, 1_001], dtype=torch.long),
        dtype=torch.float32,
    )
    second = aligner.feature_positional_embeddings_for_ids(
        torch.tensor([1_001, 1_000], dtype=torch.long),
        dtype=torch.float32,
    )

    assert randn_shapes == [(1_002, 48), (1_002, 48)]
    torch.testing.assert_close(first[0], second[1], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(first[1], second[0], rtol=1e-5, atol=1e-6)


def test_tabpfn_context_alignment_flattens_independent_context_object_items() -> None:
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.config = FeatureAttentionConfig(
        output_dim=2,
        num_layers=1,
        num_heads=1,
        max_batch_size=7,
    )
    calls: list[torch.Tensor] = []

    def _fake_align_1d_feature_attention_chunk(
        features: torch.Tensor, **_kwargs
    ) -> torch.Tensor:
        calls.append(features.detach().clone())
        return features[:, :2]

    aligner._align_1d_feature_attention_chunk = (  # type: ignore[method-assign]
        _fake_align_1d_feature_attention_chunk
    )
    features = torch.arange(2 * 3 * 5 * 4, dtype=torch.float32).reshape(2, 3, 5, 4)
    position_mask = torch.tensor(
        [[True, False, True], [True, False, True]],
        dtype=torch.bool,
    )

    aligned = aligner.align_context_feature_tensor(
        features, position_mask=position_mask
    )

    assert aligned.shape == (2, 3, 5, 2)
    assert [tuple(call.shape) for call in calls] == [(7, 4), (7, 4), (6, 4)]
    assert torch.equal(aligned[:, 1], torch.zeros_like(aligned[:, 1]))
    valid_features = features.reshape(6, 5, 4)[position_mask.reshape(6)]
    valid_aligned = aligned.reshape(6, 5, 2)[position_mask.reshape(6)]
    assert torch.equal(
        valid_aligned, valid_features.reshape(20, 4)[:, :2].reshape(4, 5, 2)
    )


def test_tabpfn_context_alignment_keeps_independent_items_isolated() -> None:
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.config = FeatureAttentionConfig(
        output_dim=2,
        num_layers=1,
        num_heads=1,
        max_batch_size=None,
    )

    def _fake_align_1d_feature_attention_chunk(
        features: torch.Tensor, **_kwargs
    ) -> torch.Tensor:
        return features[:, :2] + features[:, 2:].sum(dim=1, keepdim=True)

    aligner._align_1d_feature_attention_chunk = (  # type: ignore[method-assign]
        _fake_align_1d_feature_attention_chunk
    )
    features = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).reshape(2, 2, 3, 4)
    position_mask = torch.tensor([[True, True], [False, True]], dtype=torch.bool)

    aligned = aligner.align_context_feature_tensor(
        features, position_mask=position_mask
    )
    mutated_features = features.clone()
    mutated_features[0, 1, 2, :] += 10_000.0
    mutated_aligned = aligner.align_context_feature_tensor(
        mutated_features,
        position_mask=position_mask,
    )

    unchanged_mask = torch.ones(features.shape[:3], dtype=torch.bool)
    unchanged_mask[0, 1, 2] = False
    assert torch.allclose(aligned[unchanged_mask], mutated_aligned[unchanged_mask])
    assert not torch.allclose(aligned[0, 1, 2], mutated_aligned[0, 1, 2])


def test_tabpfn_1d_feature_attention_batch_plan_accounts_for_feature_axis_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        tabpfn_adapter,
        "_TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET",
        200,
    )

    plan = tabpfn_adapter._resolve_1d_feature_attention_item_batch_plan(
        independent_item_count=20,
        feature_count=4,
        max_batch_size=50,
        num_heads=2,
    )

    assert plan.configured_item_batch_limit == 50
    assert plan.item_only_batch_limit == 20
    assert plan.token_aware_item_batch_limit == 4
    assert plan.item_batch_limit == 4
    assert plan.attention_score_element_budget == 200
    assert plan.single_item_attention_score_elements == 50
    assert plan.single_query_attention_score_elements == 10
    assert plan.feature_axis_query_chunk_tokens == 5
    assert plan.feature_axis_query_chunk_count == 1
    assert plan.feature_axis_query_chunking_applied is False
    assert plan.feature_axis_key_value_chunk_tokens == 5
    assert plan.feature_axis_key_value_chunk_count == 1
    assert plan.feature_axis_key_value_chunking_applied is False
    assert plan.max_attention_score_elements_per_chunk == 200


def test_tabpfn_1d_feature_attention_batch_plan_query_chunks_single_item_over_budget() -> (
    None
):
    plan = tabpfn_adapter._resolve_1d_feature_attention_item_batch_plan(
        independent_item_count=20,
        feature_count=4,
        max_batch_size=50,
        num_heads=2,
        attention_score_element_budget=49,
    )

    assert plan.configured_item_batch_limit == 50
    assert plan.item_only_batch_limit == 20
    assert plan.token_aware_item_batch_limit == 1
    assert plan.item_batch_limit == 1
    assert plan.attention_score_element_budget == 49
    assert plan.single_item_attention_score_elements == 50
    assert plan.single_query_attention_score_elements == 10
    assert plan.feature_axis_query_chunk_tokens == 4
    assert plan.feature_axis_query_chunk_count == 2
    assert plan.feature_axis_query_chunking_applied is True
    assert plan.feature_axis_key_value_chunk_tokens == 4
    assert plan.feature_axis_key_value_chunk_count == 2
    assert plan.feature_axis_key_value_chunking_applied is True
    assert plan.max_attention_score_elements_per_chunk == 32


def test_tabpfn_1d_feature_attention_batch_plan_streams_single_token_blocks() -> None:
    plan = tabpfn_adapter._resolve_1d_feature_attention_item_batch_plan(
        independent_item_count=20,
        feature_count=4,
        max_batch_size=50,
        num_heads=2,
        attention_score_element_budget=9,
    )

    assert plan.item_batch_limit == 1
    assert plan.feature_axis_query_chunk_tokens == 1
    assert plan.feature_axis_query_chunk_count == 5
    assert plan.feature_axis_query_chunking_applied is True
    assert plan.feature_axis_key_value_chunk_tokens == 1
    assert plan.feature_axis_key_value_chunk_count == 5
    assert plan.feature_axis_key_value_chunking_applied is True
    assert plan.max_attention_score_elements_per_chunk == 2


def test_tabpfn_1d_feature_attention_batch_plan_rejects_impossible_score_budget() -> (
    None
):
    with pytest.raises(ValueError, match="query and key token block"):
        tabpfn_adapter._resolve_1d_feature_attention_item_batch_plan(
            independent_item_count=20,
            feature_count=4,
            max_batch_size=50,
            num_heads=2,
            attention_score_element_budget=1,
        )


def test_tabpfn_context_alignment_token_aware_chunking_matches_unchunked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.config = FeatureAttentionConfig(
        output_dim=2,
        num_layers=1,
        num_heads=2,
        max_batch_size=50,
        max_feature_axis_attention_score_elements=1_000_000,
    )

    def _fake_align_1d_feature_attention_chunk(
        features: torch.Tensor, **_kwargs
    ) -> torch.Tensor:
        return features[:, :2] * 3.0 + features[:, 2:].sum(dim=1, keepdim=True)

    aligner._align_1d_feature_attention_chunk = (  # type: ignore[method-assign]
        _fake_align_1d_feature_attention_chunk
    )
    features = torch.arange(2 * 3 * 5 * 4, dtype=torch.float32).reshape(2, 3, 5, 4)
    position_mask = torch.tensor(
        [[True, False, True], [True, False, True]],
        dtype=torch.bool,
    )

    unchunked = aligner.align_context_feature_tensor(
        features,
        position_mask=position_mask,
    )
    aligner.config = replace(
        aligner.config,
        max_feature_axis_attention_score_elements=200,
    )
    chunked = aligner.align_context_feature_tensor(
        features,
        position_mask=position_mask,
    )

    torch.testing.assert_close(chunked, unchunked)
    assert torch.equal(chunked[:, 1], torch.zeros_like(chunked[:, 1]))


def test_tabpfn_context_alignment_accepts_single_feature_item_over_full_axis_budget() -> (
    None
):
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.config = FeatureAttentionConfig(
        output_dim=2,
        num_layers=1,
        num_heads=2,
        max_batch_size=50,
        max_feature_axis_attention_score_elements=49,
    )
    calls: list[torch.Tensor] = []

    def _fake_align_1d_feature_attention_chunk(
        features: torch.Tensor, **_kwargs
    ) -> torch.Tensor:
        calls.append(features.detach().clone())
        return features[:, :2]

    aligner._align_1d_feature_attention_chunk = (  # type: ignore[method-assign]
        _fake_align_1d_feature_attention_chunk
    )
    features = torch.arange(1 * 1 * 1 * 4, dtype=torch.float32).reshape(1, 1, 1, 4)
    position_mask = torch.tensor([[True]], dtype=torch.bool)

    aligned = aligner.align_context_feature_tensor(
        features, position_mask=position_mask
    )

    assert len(calls) == 1
    assert tuple(calls[0].shape) == (1, 4)
    assert torch.equal(aligned, features[..., :2])


def test_tabpfn_context_alignment_batches_1d_feature_attention_items() -> None:
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.model = nn.Linear(1, 1, bias=False)
    aligner.config = FeatureAttentionConfig(
        output_dim=2,
        num_layers=1,
        num_heads=1,
        max_batch_size=2,
    )
    calls: list[torch.Tensor] = []

    def _value_embeddings(features: torch.Tensor) -> torch.Tensor:
        calls.append(features.detach().clone())
        return torch.ones(
            int(features.shape[0]),
            int(features.shape[1]),
            2,
            dtype=features.dtype,
            device=features.device,
        )

    def _summary_embedding(
        *,
        item_count: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.zeros(item_count, 1, 2, dtype=dtype, device=device)

    def _run_layers(state: torch.Tensor) -> torch.Tensor:
        return state

    aligner._feature_axis_value_embeddings = _value_embeddings  # type: ignore[method-assign]
    aligner._feature_axis_summary_embedding = _summary_embedding  # type: ignore[method-assign]
    aligner._run_1d_feature_attention_layers = _run_layers  # type: ignore[method-assign]
    features = torch.arange(2 * 3 * 5 * 4, dtype=torch.float32).reshape(2, 3, 5, 4)
    position_mask = torch.tensor(
        [[True, False, True], [True, False, True]],
        dtype=torch.bool,
    )
    feature_embeddings = torch.zeros(5, 4, 2)

    aligner.align_context_feature_tensor(
        features,
        position_mask=position_mask,
        feature_embeddings=feature_embeddings,
    )

    assert len(calls) == 10
    assert [tuple(call.shape) for call in calls[:3]] == [(2, 4), (2, 4), (2, 4)]


def test_tabpfn_context_alignment_repeats_custom_feature_embeddings_per_independent_item() -> (
    None
):
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.config = FeatureAttentionConfig(
        output_dim=2,
        num_layers=1,
        num_heads=1,
        max_batch_size=2,
    )
    embedding_calls: list[torch.Tensor] = []

    def _fake_align_1d_feature_attention_chunk(
        features: torch.Tensor,
        *,
        feature_embeddings: torch.Tensor | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        assert feature_embeddings is not None
        embedding_calls.append(feature_embeddings.detach().clone())
        return features[:, :2] + feature_embeddings[:, : features.shape[-1], :].mean(
            dim=1
        )

    aligner._align_1d_feature_attention_chunk = (  # type: ignore[method-assign]
        _fake_align_1d_feature_attention_chunk
    )
    features = torch.arange(1 * 2 * 5 * 3, dtype=torch.float32).reshape(1, 2, 5, 3)
    position_mask = torch.tensor([[True, True]], dtype=torch.bool)
    feature_embeddings = torch.arange(5 * 3 * 2, dtype=torch.float32).reshape(5, 3, 2)

    aligned = aligner.align_context_feature_tensor(
        features,
        position_mask=position_mask,
        feature_embeddings=feature_embeddings,
    )

    assert [tuple(call.shape) for call in embedding_calls] == [
        (2, 3, 2),
        (2, 3, 2),
        (2, 3, 2),
        (2, 3, 2),
        (2, 3, 2),
    ]
    expected_embeddings = (
        feature_embeddings.unsqueeze(0).expand(2, -1, -1, -1).reshape(10, 3, 2)
    )
    assert torch.equal(torch.cat(embedding_calls, dim=0), expected_embeddings)
    expected = features[..., :2] + feature_embeddings.mean(dim=1).view(1, 1, 5, 2)
    assert torch.equal(aligned, expected)


def test_tabpfn_1d_value_and_summary_embeddings_use_upstream_projection_steps() -> None:
    torch.manual_seed(0)
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=2,
        )
    )
    features = torch.randn(2, 3)
    value_projection = aligner._last_projection_encoder_step(aligner.model.encoder)
    value_reference = next(value_projection.parameters())
    encoded_main = features.reshape(1, -1, 1).to(
        device=value_reference.device,
        dtype=value_reference.dtype,
    )
    expected_values = aligner._projection_step_output(
        value_projection,
        {"main": encoded_main, "nan_indicators": torch.zeros_like(encoded_main)},
    ).reshape(2, 3, 8)

    value_embeddings = aligner._feature_axis_value_embeddings(features)

    assert torch.allclose(value_embeddings, expected_values)

    summary_projection = aligner._last_projection_encoder_step(aligner.model.y_encoder)
    summary_reference = next(summary_projection.parameters())
    summary_main = torch.zeros(
        1,
        2,
        1,
        dtype=summary_reference.dtype,
        device=summary_reference.device,
    )
    summary_indicators = torch.full_like(summary_main, -2.0)
    expected_summary = (
        aligner._projection_step_output(
            summary_projection,
            {"main": summary_main, "nan_indicators": summary_indicators},
        )
        .reshape(2, 8)
        .unsqueeze(1)
    )

    summary_embeddings = aligner._feature_axis_summary_embedding(
        item_count=2,
        dtype=features.dtype,
        device=features.device,
    )

    assert torch.allclose(summary_embeddings, expected_summary)


def test_tabpfn_1d_feature_attention_runs_feature_attention_and_token_mlps_only() -> (
    None
):
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.config = FeatureAttentionConfig(
        output_dim=1,
        num_layers=1,
        num_heads=1,
    )
    calls: list[str] = []

    class _AddBlock(nn.Module):
        def __init__(self, name: str, increment: float) -> None:
            super().__init__()
            self.name = name
            self.increment = increment

        def forward(self, state: torch.Tensor, **_kwargs) -> torch.Tensor:
            calls.append(self.name)
            return state + self.increment

    class _Norm(nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, state: torch.Tensor, **_kwargs) -> torch.Tensor:
            calls.append(self.name)
            return state

    class _UnexpectedItemAttention(nn.Module):
        def forward(self, *_args, **_kwargs):
            raise AssertionError("1D feature module must not call item attention")

    layer = SimpleNamespace(
        self_attn_between_features=_AddBlock("feature_attention", 1.0),
        self_attn_between_items=_UnexpectedItemAttention(),
        second_mlp=_AddBlock("second_mlp", 10.0),
        mlp=_AddBlock("token_mlp", 100.0),
        layer_norms=nn.ModuleList(
            [
                _Norm("feature_norm"),
                _Norm("second_mlp_norm"),
                _Norm("unused_item_norm"),
                _Norm("token_mlp_norm"),
            ]
        ),
    )
    aligner.model = SimpleNamespace(transformer_encoder=SimpleNamespace(layers=[layer]))
    state = torch.zeros(2, 1, 3, 1)

    updated = aligner._run_1d_feature_attention_layers(state)

    assert torch.equal(updated, torch.full_like(state, 111.0))
    assert calls == [
        "feature_attention",
        "feature_norm",
        "second_mlp",
        "second_mlp_norm",
        "token_mlp",
        "token_mlp_norm",
    ]


def test_tabpfn_1d_feature_attention_honors_recompute_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.config = FeatureAttentionConfig(
        output_dim=1,
        num_layers=1,
        num_heads=1,
    )
    checkpoint_calls: list[dict[str, object]] = []

    class _AddBlock(nn.Module):
        def forward(self, state: torch.Tensor, **_kwargs) -> torch.Tensor:
            return state + 1.0

    class _Norm(nn.Module):
        def forward(self, state: torch.Tensor, **_kwargs) -> torch.Tensor:
            return state

    layer = SimpleNamespace(
        self_attn_between_features=_AddBlock(),
        second_mlp=None,
        mlp=_AddBlock(),
        layer_norms=nn.ModuleList([_Norm(), _Norm(), _Norm()]),
    )
    aligner.model = SimpleNamespace(transformer_encoder=SimpleNamespace(layers=[layer]))

    def _checkpoint(function, state: torch.Tensor, **kwargs):
        checkpoint_calls.append(dict(kwargs))
        return function(state)

    monkeypatch.setattr(
        "mi.importance.learned.backends.tabpfn_adapter.checkpoint",
        _checkpoint,
    )
    state = torch.zeros(1, 1, 2, 1, requires_grad=True)

    updated = aligner._run_1d_feature_attention_layers(state)

    assert torch.equal(updated, torch.full_like(state, 2.0))
    assert checkpoint_calls == [{"use_reentrant": False}]


def test_tabpfn_1d_feature_attention_adds_custom_embeddings_only_to_feature_tokens() -> (
    None
):
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.model = nn.Linear(1, 1, bias=False)
    aligner.config = FeatureAttentionConfig(
        output_dim=2,
        num_layers=1,
        num_heads=1,
    )
    captured_states: list[torch.Tensor] = []

    def _value_embeddings(features: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (features.shape[0], features.shape[1], 2),
            10.0,
            dtype=features.dtype,
            device=features.device,
        )

    def _summary_embedding(
        *,
        item_count: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.full((item_count, 1, 2), 99.0, dtype=dtype, device=device)

    def _run_layers(state: torch.Tensor) -> torch.Tensor:
        captured_states.append(state.detach().clone())
        return state

    def _unexpected_default_embeddings(*_args, **_kwargs):
        raise AssertionError("custom feature embeddings should bypass default ids")

    aligner._feature_axis_value_embeddings = _value_embeddings  # type: ignore[method-assign]
    aligner._feature_axis_summary_embedding = _summary_embedding  # type: ignore[method-assign]
    aligner._run_1d_feature_attention_layers = _run_layers  # type: ignore[method-assign]
    aligner.feature_positional_embeddings_for_ids = (  # type: ignore[method-assign]
        _unexpected_default_embeddings
    )
    features = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
    feature_embeddings = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)

    aligned = aligner._align_1d_feature_attention_chunk(
        features,
        feature_embeddings=feature_embeddings,
    )

    assert torch.equal(aligned, torch.full((2, 2), 99.0))
    assert len(captured_states) == 1
    state = captured_states[0]
    assert state.shape == (2, 1, 4, 2)
    assert torch.equal(
        state[:, 0, :3], torch.full((2, 3, 2), 10.0) + feature_embeddings
    )
    assert torch.equal(state[:, 0, 3], torch.full((2, 2), 99.0))


def test_tabpfn_1d_feature_attention_uses_default_feature_positional_ids() -> None:
    aligner = TabPFNFeatureAligner.__new__(TabPFNFeatureAligner)
    nn.Module.__init__(aligner)
    aligner.model = nn.Linear(1, 1, bias=False)
    aligner.config = FeatureAttentionConfig(
        output_dim=2,
        num_layers=1,
        num_heads=1,
    )
    captured_ids: list[torch.Tensor] = []
    captured_states: list[torch.Tensor] = []

    def _value_embeddings(features: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            features.shape[0],
            features.shape[1],
            2,
            dtype=features.dtype,
            device=features.device,
        )

    def _default_embeddings(
        feature_ids: torch.Tensor, *, dtype: torch.dtype
    ) -> torch.Tensor:
        captured_ids.append(feature_ids.detach().clone())
        return (
            feature_ids.to(dtype=dtype).unsqueeze(-1).expand(*feature_ids.shape, 2)
            * 100.0
        )

    def _summary_embedding(
        *,
        item_count: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.full((item_count, 1, 2), -5.0, dtype=dtype, device=device)

    def _run_layers(state: torch.Tensor) -> torch.Tensor:
        captured_states.append(state.detach().clone())
        return state

    aligner._feature_axis_value_embeddings = _value_embeddings  # type: ignore[method-assign]
    aligner.feature_positional_embeddings_for_ids = _default_embeddings  # type: ignore[method-assign]
    aligner._feature_axis_summary_embedding = _summary_embedding  # type: ignore[method-assign]
    aligner._run_1d_feature_attention_layers = _run_layers  # type: ignore[method-assign]
    features = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)

    aligned = aligner._align_1d_feature_attention_chunk(features)

    assert torch.equal(aligned, torch.full((2, 2), -5.0))
    assert len(captured_ids) == 1
    assert torch.equal(captured_ids[0], torch.tensor([[0, 1, 2], [0, 1, 2]]))
    assert len(captured_states) == 1
    expected_feature_tokens = torch.tensor(
        [
            [[0.0, 0.0], [100.0, 100.0], [200.0, 200.0]],
            [[0.0, 0.0], [100.0, 100.0], [200.0, 200.0]],
        ],
    )
    assert torch.equal(captured_states[0][:, 0, :3], expected_feature_tokens)
    assert torch.equal(captured_states[0][:, 0, 3], torch.full((2, 2), -5.0))


def test_tabpfn_context_alignment_live_model_uses_1d_feature_attention_not_tabpfn_forward() -> (
    None
):
    torch.manual_seed(0)
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=2,
            max_batch_size=2,
        )
    )
    features = torch.randn(1, 3, 2, 3)
    position_mask = torch.tensor([[True, False, True]], dtype=torch.bool)
    zero_embeddings = torch.zeros(2, 3, 8)
    patterned_embeddings = (
        torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8) / 10.0
    )
    original_forward = aligner.model.forward

    def _forward_guard(*_args, **_kwargs):
        raise RuntimeError("full TabPFN forward should not be used")

    aligner.model.forward = _forward_guard  # type: ignore[method-assign]
    try:
        zero_aligned = aligner.align_context_feature_tensor(
            features,
            position_mask=position_mask,
            feature_embeddings=zero_embeddings,
        )
        patterned_aligned = aligner.align_context_feature_tensor(
            features,
            position_mask=position_mask,
            feature_embeddings=patterned_embeddings,
        )
    finally:
        aligner.model.forward = original_forward  # type: ignore[method-assign]

    assert zero_aligned.shape == (1, 3, 2, 8)
    assert patterned_aligned.shape == (1, 3, 2, 8)
    assert torch.isfinite(zero_aligned).all()
    assert torch.isfinite(patterned_aligned).all()
    assert torch.equal(zero_aligned[:, 1], torch.zeros_like(zero_aligned[:, 1]))
    assert torch.equal(
        patterned_aligned[:, 1], torch.zeros_like(patterned_aligned[:, 1])
    )


def test_tabpfn_1d_feature_axis_query_chunking_matches_full_attention_outputs_and_gradients() -> (
    None
):
    torch.manual_seed(0)
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=2,
            max_batch_size=50,
            max_feature_axis_attention_score_elements=1_000_000,
        )
    )
    position_mask = torch.tensor([[True]], dtype=torch.bool)
    base_features = torch.randn(1, 1, 2, 7)
    base_feature_embeddings = torch.randn(2, 7, 8)

    features_full = base_features.detach().clone().requires_grad_(True)
    embeddings_full = base_feature_embeddings.detach().clone().requires_grad_(True)
    full_output = aligner.align_context_feature_tensor(
        features_full,
        position_mask=position_mask,
        feature_embeddings=embeddings_full,
    )
    full_grad_features, full_grad_embeddings = torch.autograd.grad(
        full_output.square().sum(),
        (features_full, embeddings_full),
    )

    aligner.config = replace(
        aligner.config,
        max_feature_axis_attention_score_elements=64,
    )
    features_chunked = base_features.detach().clone().requires_grad_(True)
    embeddings_chunked = base_feature_embeddings.detach().clone().requires_grad_(True)
    chunked_output = aligner.align_context_feature_tensor(
        features_chunked,
        position_mask=position_mask,
        feature_embeddings=embeddings_chunked,
    )
    chunked_grad_features, chunked_grad_embeddings = torch.autograd.grad(
        chunked_output.square().sum(),
        (features_chunked, embeddings_chunked),
    )

    torch.testing.assert_close(chunked_output, full_output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        chunked_grad_features,
        full_grad_features,
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        chunked_grad_embeddings,
        full_grad_embeddings,
        atol=1e-5,
        rtol=1e-5,
    )


def test_tabpfn_1d_feature_axis_streaming_matches_full_attention_outputs_and_gradients() -> (
    None
):
    torch.manual_seed(0)
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=2,
            max_batch_size=50,
            max_feature_axis_attention_score_elements=1_000_000,
        )
    )
    position_mask = torch.tensor([[True]], dtype=torch.bool)
    base_features = torch.randn(1, 1, 1, 7)
    base_feature_embeddings = torch.randn(1, 7, 8)

    features_full = base_features.detach().clone().requires_grad_(True)
    embeddings_full = base_feature_embeddings.detach().clone().requires_grad_(True)
    full_output = aligner.align_context_feature_tensor(
        features_full,
        position_mask=position_mask,
        feature_embeddings=embeddings_full,
    )
    full_grad_features, full_grad_embeddings = torch.autograd.grad(
        full_output.square().sum(),
        (features_full, embeddings_full),
    )

    aligner.config = replace(
        aligner.config,
        max_feature_axis_attention_score_elements=64,
    )
    features_chunked = base_features.detach().clone().requires_grad_(True)
    embeddings_chunked = base_feature_embeddings.detach().clone().requires_grad_(True)
    chunked_output = aligner.align_context_feature_tensor(
        features_chunked,
        position_mask=position_mask,
        feature_embeddings=embeddings_chunked,
    )
    chunked_grad_features, chunked_grad_embeddings = torch.autograd.grad(
        chunked_output.square().sum(),
        (features_chunked, embeddings_chunked),
    )

    torch.testing.assert_close(chunked_output, full_output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        chunked_grad_features,
        full_grad_features,
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        chunked_grad_embeddings,
        full_grad_embeddings,
        atol=1e-5,
        rtol=1e-5,
    )


def test_tabpfn_1d_feature_axis_query_chunking_matches_full_attention_for_multiple_items() -> (
    None
):
    torch.manual_seed(0)
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=2,
            max_feature_axis_attention_score_elements=1_000_000,
        )
    )
    base_features = torch.randn(2, 7)
    base_feature_embeddings = torch.randn(2, 7, 8)

    features_full = base_features.detach().clone().requires_grad_(True)
    embeddings_full = base_feature_embeddings.detach().clone().requires_grad_(True)
    full_output = aligner._align_1d_feature_attention_chunk(
        features_full,
        feature_embeddings=embeddings_full,
    )
    full_grad_features, full_grad_embeddings = torch.autograd.grad(
        full_output.square().sum(),
        (features_full, embeddings_full),
    )

    aligner.config = replace(
        aligner.config,
        max_feature_axis_attention_score_elements=64,
    )
    features_chunked = base_features.detach().clone().requires_grad_(True)
    embeddings_chunked = base_feature_embeddings.detach().clone().requires_grad_(True)
    chunked_output = aligner._align_1d_feature_attention_chunk(
        features_chunked,
        feature_embeddings=embeddings_chunked,
    )
    chunked_grad_features, chunked_grad_embeddings = torch.autograd.grad(
        chunked_output.square().sum(),
        (features_chunked, embeddings_chunked),
    )

    torch.testing.assert_close(chunked_output, full_output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        chunked_grad_features,
        full_grad_features,
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        chunked_grad_embeddings,
        full_grad_embeddings,
        atol=1e-5,
        rtol=1e-5,
    )


def test_tabpfn_1d_feature_axis_streaming_does_not_request_full_qkv_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=2,
            max_batch_size=50,
            max_feature_axis_attention_score_elements=64,
        )
    )
    feature_axis_tokens = 8
    layer = aligner.model.transformer_encoder.layers[0]
    feature_attention = layer.self_attn_between_features
    original_compute_qkv = feature_attention.compute_qkv
    original_value_embeddings = aligner._feature_axis_value_embeddings
    original_default_embeddings = aligner.feature_positional_embeddings_for_ids
    projection_token_counts: list[int] = []
    value_feature_counts: list[int] = []
    default_embedding_feature_counts: list[int] = []

    def _recording_compute_qkv(x: torch.Tensor, *args, **kwargs):
        projection_token_counts.append(int(x.shape[1]))
        if int(x.shape[1]) >= feature_axis_tokens:
            raise AssertionError(
                "Streamed feature attention requested full query, key, and value projections."
            )
        return original_compute_qkv(x, *args, **kwargs)

    monkeypatch.setattr(feature_attention, "compute_qkv", _recording_compute_qkv)

    def _recording_value_embeddings(features: torch.Tensor) -> torch.Tensor:
        value_feature_counts.append(int(features.shape[1]))
        if int(features.shape[1]) >= feature_axis_tokens - 1:
            raise AssertionError(
                "Streamed feature attention requested full value embeddings."
            )
        return original_value_embeddings(features)

    def _recording_default_embeddings(
        feature_ids: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        default_embedding_feature_counts.append(int(feature_ids.shape[1]))
        if int(feature_ids.shape[1]) >= feature_axis_tokens - 1:
            raise AssertionError(
                "Streamed feature attention requested full positional embeddings."
            )
        return original_default_embeddings(feature_ids, dtype=dtype)

    monkeypatch.setattr(
        aligner, "_feature_axis_value_embeddings", _recording_value_embeddings
    )
    monkeypatch.setattr(
        aligner,
        "feature_positional_embeddings_for_ids",
        _recording_default_embeddings,
    )
    features = torch.randn(1, feature_axis_tokens - 1)

    aligned = aligner._align_1d_feature_attention_chunk(features)

    assert aligned.shape == (1, 8)
    assert projection_token_counts
    assert max(projection_token_counts) == 4
    assert value_feature_counts
    assert max(value_feature_counts) == 4
    assert default_embedding_feature_counts
    assert max(default_embedding_feature_counts) == 4


def test_tabpfn_1d_feature_axis_streaming_custom_chunker_preserves_gradients() -> None:
    torch.manual_seed(0)
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=2,
            max_batch_size=50,
            max_feature_axis_attention_score_elements=1_000_000,
        )
    )
    base_features = torch.randn(1, 7)
    base_feature_embeddings = torch.randn(1, 7, 8)

    features_full = base_features.detach().clone().requires_grad_(True)
    embeddings_full = base_feature_embeddings.detach().clone().requires_grad_(True)
    full_output = aligner._align_1d_feature_attention_chunk(
        features_full,
        feature_embeddings=embeddings_full,
    )
    full_grad_features, full_grad_embeddings = torch.autograd.grad(
        full_output.square().sum(),
        (features_full, embeddings_full),
    )

    aligner.config = replace(
        aligner.config,
        max_feature_axis_attention_score_elements=64,
    )
    features_chunked = base_features.detach().clone().requires_grad_(True)
    embeddings_chunked = base_feature_embeddings.detach().clone().requires_grad_(True)
    requested_widths: list[int] = []

    def _embedding_chunker(
        feature_start: int,
        feature_stop: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        requested_widths.append(int(feature_stop) - int(feature_start))
        if int(feature_stop) - int(feature_start) >= int(
            base_feature_embeddings.shape[1]
        ):
            raise AssertionError(
                "streamed custom embedding chunker requested all features"
            )
        return embeddings_chunked[:, feature_start:feature_stop].to(
            device=device,
            dtype=dtype,
        )

    chunked_output = aligner._align_1d_feature_attention_chunk(
        features_chunked,
        feature_embedding_chunker=_embedding_chunker,
    )
    chunked_grad_features, chunked_grad_embeddings = torch.autograd.grad(
        chunked_output.square().sum(),
        (features_chunked, embeddings_chunked),
    )

    assert requested_widths
    assert max(requested_widths) == 4
    torch.testing.assert_close(chunked_output, full_output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        chunked_grad_features,
        full_grad_features,
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        chunked_grad_embeddings,
        full_grad_embeddings,
        atol=1e-5,
        rtol=1e-5,
    )


def test_tabpfn_1d_feature_axis_summary_streaming_honors_recompute_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    aligner = TabPFNFeatureAligner(
        config=FeatureAttentionConfig(
            output_dim=8,
            num_layers=1,
            num_heads=2,
            max_batch_size=50,
            max_feature_axis_attention_score_elements=64,
        )
    )
    original_checkpoint = tabpfn_adapter.checkpoint
    checkpoint_calls: list[dict[str, object]] = []

    def _recording_checkpoint(function, *args, **kwargs):
        checkpoint_calls.append(dict(kwargs))
        return original_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(tabpfn_adapter, "checkpoint", _recording_checkpoint)
    features = torch.randn(1, 7, requires_grad=True)
    feature_embeddings = torch.randn(1, 7, 8, requires_grad=True)

    output = aligner._align_1d_feature_attention_chunk(
        features,
        feature_embeddings=feature_embeddings,
    )
    grad_features, grad_embeddings = torch.autograd.grad(
        output.square().sum(),
        (features, feature_embeddings),
    )

    assert checkpoint_calls == [{"use_reentrant": False}]
    assert torch.isfinite(grad_features).all()
    assert torch.isfinite(grad_embeddings).all()


def test_feature_attention_config_rejects_nonpositive_heads() -> None:
    from mi.importance.learned.backends.feature_attention_adapter import (
        FeatureAttentionConfig,
    )

    with pytest.raises(ValueError, match="num_heads must be positive"):
        FeatureAttentionConfig(output_dim=8, num_heads=0)


def test_tabpfn_feature_aligner_config_rejects_non_positive_chunk_size() -> None:
    with pytest.raises(ValueError, match="max_batch_size must be positive"):
        FeatureAttentionConfig(output_dim=4, max_batch_size=0)


def test_tabpfn_feature_aligner_config_rejects_nonpositive_attention_score_budget() -> (
    None
):
    with pytest.raises(ValueError, match="max_feature_axis_attention_score_elements"):
        FeatureAttentionConfig(
            output_dim=4,
            max_feature_axis_attention_score_elements=0,
        )
