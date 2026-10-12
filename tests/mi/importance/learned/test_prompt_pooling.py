import torch

from mi.importance.learned.prompt_pooling import (
    DeepSetsPool,
    PromptPoolDeepSetsReducer,
)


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


def test_deepsets_prompt_pool_mean_is_nested_not_global_mean() -> None:
    reducer = _identity_reducer(feature_dim=1)
    slice_states = torch.tensor(
        [
            [
                [[10.0]],
                [[999.0]],
                [[999.0]],
            ],
            [
                [[0.0]],
                [[0.0]],
                [[0.0]],
            ],
        ]
    )
    position_mask = torch.tensor(
        [
            [True, False, False],
            [True, True, True],
        ]
    )

    pooled = reducer.pool_graph_slice_states(
        slice_states,
        position_mask=position_mask,
        reduce="mean",
    )

    torch.testing.assert_close(pooled, torch.tensor([[5.0]]))
    assert not torch.allclose(pooled, torch.tensor([[2.5]]))


def test_deepsets_prompt_pool_excludes_empty_support_examples(
    stream_context_features,
) -> None:
    reducer = _identity_reducer(feature_dim=1)
    slice_states = torch.tensor(
        [
            [
                [[10.0]],
                [[999.0]],
            ],
            [
                [[1000.0]],
                [[2000.0]],
            ],
            [
                [[20.0]],
                [[40.0]],
            ],
        ]
    )
    position_mask = torch.tensor(
        [
            [True, False],
            [False, False],
            [True, True],
        ]
    )

    materialized = reducer.pool_graph_slice_states(
        slice_states,
        position_mask=position_mask,
        reduce="mean",
    )
    streamed, _ = stream_context_features(
        reducer,
        slice_states,
        position_mask=position_mask,
        encode_contexts=lambda context_chunk: (context_chunk, []),
        chunk_size=1,
        target_device="cpu",
        reduce="mean",
    )

    torch.testing.assert_close(materialized, torch.tensor([[20.0]]))
    torch.testing.assert_close(streamed, torch.tensor([[20.0]]))


def test_deepsets_prompt_pool_ignores_nonfinite_masked_positions(
    stream_context_features,
) -> None:
    reducer = _identity_reducer(feature_dim=1)
    slice_states = torch.tensor(
        [
            [
                [[10.0]],
                [[float("nan")]],
            ],
            [
                [[float("inf")]],
                [[20.0]],
            ],
        ]
    )
    position_mask = torch.tensor(
        [
            [True, False],
            [False, True],
        ]
    )

    materialized = reducer.pool_graph_slice_states(
        slice_states,
        position_mask=position_mask,
        reduce="mean",
    )
    streamed, _ = stream_context_features(
        reducer,
        slice_states,
        position_mask=position_mask,
        encode_contexts=lambda context_chunk: (context_chunk, []),
        chunk_size=1,
        target_device="cpu",
        reduce="mean",
    )

    torch.testing.assert_close(materialized, torch.tensor([[15.0]]))
    torch.testing.assert_close(streamed, torch.tensor([[15.0]]))


def test_deepsets_prompt_pool_treats_position_mask_as_boolean_validity(
    stream_context_features,
) -> None:
    reducer = _identity_reducer(feature_dim=1)
    slice_states = torch.tensor(
        [
            [
                [[10.0]],
                [[30.0]],
            ],
        ]
    )
    position_mask = torch.tensor([[2, 1]], dtype=torch.long)

    materialized = reducer.pool_graph_slice_states(
        slice_states,
        position_mask=position_mask,
        reduce="mean",
    )
    streamed, _ = stream_context_features(
        reducer,
        slice_states,
        position_mask=position_mask,
        encode_contexts=lambda context_chunk: (context_chunk, []),
        chunk_size=1,
        target_device="cpu",
        reduce="mean",
    )

    torch.testing.assert_close(materialized, torch.tensor([[20.0]]))
    torch.testing.assert_close(streamed, torch.tensor([[20.0]]))


def test_deepsets_pool_backend_imports_preserve_class_identity() -> None:
    from mi.importance.learned.backends.dagformer_adapter import (
        DeepSetsPool as AdapterDeepSetsPool,
    )
    from mi.importance.learned.prompt_pooling import (
        DeepSetsPool as BackendsDeepSetsPool,
    )

    assert BackendsDeepSetsPool is DeepSetsPool
    assert AdapterDeepSetsPool is DeepSetsPool


def test_streamed_deepsets_prompt_pool_matches_materialized_mean_and_sum(
    stream_context_features,
) -> None:
    torch.manual_seed(7)
    reducer = PromptPoolDeepSetsReducer(
        position_pool=DeepSetsPool(2),
        support_pool=DeepSetsPool(2),
    )
    slice_states = torch.arange(3 * 3 * 2 * 2, dtype=torch.float32).reshape(3, 3, 2, 2)
    position_mask = torch.tensor(
        [
            [True, False, True],
            [False, False, False],
            [True, True, True],
        ]
    )

    for reduce in ("mean", "sum"):
        encoded_chunk_sizes: list[int] = []

        def _encode_contexts(context_chunk: torch.Tensor):
            encoded_chunk_sizes.append(int(context_chunk.shape[0]))
            return context_chunk, [torch.tensor(int(context_chunk.shape[0]))]

        materialized = reducer.pool_graph_slice_states(
            slice_states,
            position_mask=position_mask,
            reduce=reduce,
        )
        streamed, auxiliary_outputs = stream_context_features(
            reducer,
            slice_states,
            position_mask=position_mask,
            encode_contexts=_encode_contexts,
            chunk_size=2,
            target_device="cpu",
            reduce=reduce,
        )

        torch.testing.assert_close(streamed, materialized)
        assert encoded_chunk_sizes == [2, 2, 1]
        assert [int(value.item()) for value in auxiliary_outputs] == [2, 2, 1]


def test_streamed_deepsets_prompt_pool_matches_materialized_gradients(
    stream_context_features,
) -> None:
    torch.manual_seed(11)
    materialized_reducer = PromptPoolDeepSetsReducer(
        position_pool=DeepSetsPool(3),
        support_pool=DeepSetsPool(3),
    )
    streamed_reducer = PromptPoolDeepSetsReducer(
        position_pool=DeepSetsPool(3),
        support_pool=DeepSetsPool(3),
    )
    streamed_reducer.position_pool.load_state_dict(
        materialized_reducer.position_pool.state_dict()
    )
    streamed_reducer.support_pool.load_state_dict(
        materialized_reducer.support_pool.state_dict()
    )
    materialized_states = torch.randn(3, 4, 2, 3, requires_grad=True)
    streamed_states = materialized_states.detach().clone().requires_grad_(True)
    position_mask = torch.tensor(
        [
            [True, True, False, True],
            [False, False, False, False],
            [True, False, True, True],
        ]
    )

    materialized = materialized_reducer.pool_graph_slice_states(
        materialized_states,
        position_mask=position_mask,
        reduce="mean",
    )
    streamed, auxiliary_outputs = stream_context_features(
        streamed_reducer,
        streamed_states,
        position_mask=position_mask,
        encode_contexts=lambda context_chunk: (context_chunk, []),
        chunk_size=2,
        target_device="cpu",
        reduce="mean",
    )
    materialized.square().sum().backward()
    streamed.square().sum().backward()

    assert auxiliary_outputs == []
    torch.testing.assert_close(streamed, materialized)
    torch.testing.assert_close(streamed_states.grad, materialized_states.grad)
    for materialized_parameter, streamed_parameter in zip(
        materialized_reducer.position_pool.parameters(),
        streamed_reducer.position_pool.parameters(),
    ):
        torch.testing.assert_close(streamed_parameter.grad, materialized_parameter.grad)
    for materialized_parameter, streamed_parameter in zip(
        materialized_reducer.support_pool.parameters(),
        streamed_reducer.support_pool.parameters(),
    ):
        torch.testing.assert_close(streamed_parameter.grad, materialized_parameter.grad)


def test_streamed_deepsets_prompt_pool_handles_chunk_split_inside_example(
    stream_context_features,
) -> None:
    reducer = _identity_reducer(feature_dim=1)
    slice_states = torch.tensor(
        [
            [
                [[1.0]],
                [[3.0]],
                [[5.0]],
            ],
            [
                [[10.0]],
                [[999.0]],
                [[20.0]],
            ],
        ]
    )
    position_mask = torch.tensor(
        [
            [True, True, True],
            [True, False, True],
        ]
    )

    streamed, _ = stream_context_features(
        reducer,
        slice_states,
        position_mask=position_mask,
        encode_contexts=lambda context_chunk: (context_chunk, []),
        chunk_size=2,
        target_device="cpu",
        reduce="mean",
    )

    torch.testing.assert_close(streamed, torch.tensor([[9.0]]))


def test_streamed_deepsets_prompt_pool_empty_mask_matches_materialized(
    stream_context_features,
) -> None:
    reducer = PromptPoolDeepSetsReducer(
        position_pool=DeepSetsPool(2),
        support_pool=DeepSetsPool(2),
    )
    slice_states = torch.randn(2, 3, 4, 2)
    position_mask = torch.zeros(2, 3, dtype=torch.bool)

    materialized = reducer.pool_graph_slice_states(
        slice_states,
        position_mask=position_mask,
        reduce="mean",
    )
    streamed, auxiliary_outputs = stream_context_features(
        reducer,
        slice_states,
        position_mask=position_mask,
        encode_contexts=lambda context_chunk: (context_chunk, []),
        chunk_size=2,
        target_device="cpu",
        reduce="mean",
    )

    torch.testing.assert_close(streamed, materialized)
    assert auxiliary_outputs == []
