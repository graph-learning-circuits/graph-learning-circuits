import pytest

from mi.graphs.line_graph import build_directed_line_graph


@pytest.fixture
def stream_context_features():
    def stream(reducer, context_features, *, encode_contexts, **options):
        flat = context_features.reshape(-1, *context_features.shape[-2:])
        return reducer.stream_context_indices(
            encode_context_indices=lambda indices: encode_contexts(
                flat.index_select(0, indices.to(flat.device))
            ),
            num_nodes=int(context_features.shape[-2]),
            **options,
        )

    return stream


@pytest.fixture
def run_line_context_pool(stream_context_features):
    def run(model, pool, *, reduce="mean"):
        contexts = pool.context_features
        line_graph = build_directed_line_graph(
            pool.raw_graph, graph_connectivity=pool.graph_connectivity
        )
        topology = (
            model.prompt_pool_topology_kwargs(line_graph)
            if hasattr(model, "prompt_pool_topology_kwargs")
            else {}
        )
        options = {"graph_connectivity": pool.graph_connectivity} if topology else {}
        chunk_size = model.prompt_pool_context_chunk_size(
            num_contexts=int(pool.position_mask.bool().sum().item()),
            num_nodes=int(contexts.shape[-2]),
            edge_index=line_graph.edge_index,
            **options,
        )
        if contexts.ndim == 3:
            hidden, auxiliary = model.encode_prompt_pool_context_batch(
                contexts, line_graph.edge_index, **topology
            )
            hidden = model.prompt_pool_reducer().pool_graph_slice_states(
                hidden, position_mask=None, reduce=reduce
            )
            return model.score_prompt_pool_hidden(hidden), auxiliary
        hidden, auxiliary = stream_context_features(
            model.prompt_pool_reducer(),
            contexts,
            position_mask=pool.position_mask,
            encode_contexts=lambda chunk: model.encode_prompt_pool_context_batch(
                chunk, line_graph.edge_index, **topology
            ),
            chunk_size=chunk_size,
            target_device=model.prompt_pool_device(),
            reduce=reduce,
        )
        return model.score_prompt_pool_hidden(hidden), auxiliary

    return run
