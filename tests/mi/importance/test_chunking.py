"""Chunking exists so a reduction too large for memory can be taken in blocks.
It is only usable if the blocked result matches the unblocked one, so these tests compare
against a direct reference at block size 1, at a size that straddles the boundary, and at
a single block covering the whole axis.
"""

from __future__ import annotations

import math

import pytest
import torch

from mi.importance.chunking import (
    ChunkAxis,
    ChunkBlock,
    ChunkPlan,
    ExactnessCertificate,
    ReducerState,
    SumCountReducer,
    plan_equal_blocks,
    stream_map,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_cert(
    axis: ChunkAxis = ChunkAxis.PAIRWISE_COLUMN,
    property: str = "additive_sum",
) -> ExactnessCertificate:
    return ExactnessCertificate(
        axis=axis,
        reducer="SumCountReducer",
        property=property,
        preconditions=(
            "blocks tile [0, total) with no gaps or overlaps",
            "reducer accumulates via floating-point addition in block order",
        ),
    )


# ---------------------------------------------------------------------------
# test_chunk_plan_blocks_cover_range_exactly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "total, block_limit",
    [
        # exact division
        (6, 2),
        (9, 3),
        # non-divisible (last block is short)
        (7, 2),
        (10, 3),
        (1, 2),
        # single element
        (1, 1),
        # block_limit >= total -> one full block
        (4, 4),
        (4, 10),
        # total == 0 -> no blocks
        (0, 3),
        (0, 1),
    ],
)
def test_chunk_plan_blocks_cover_range_exactly(total: int, block_limit: int) -> None:
    cert = _make_cert()
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=total,
        block_limit=block_limit,
        exactness=cert,
    )
    blocks = list(plan.blocks())

    if total == 0:
        assert blocks == [], f"total=0 must yield no blocks, got {blocks}"
        return

    # Blocks must be contiguous and non-overlapping
    covered = []
    for b in blocks:
        assert b.start >= 0
        assert b.stop <= total
        assert b.start < b.stop, f"Block {b} is empty"
        covered.extend(range(b.start, b.stop))

    # Exactly [0, total) covered, once each
    assert covered == list(range(total)), (
        f"Blocks do not tile [0, {total}) exactly: covered={covered}"
    )

    # Specific boundary: total=7, block_limit=2 -> [0,2)[2,4)[4,6)[6,7)
    if total == 7 and block_limit == 2:
        expected = [(0, 2), (2, 4), (4, 6), (6, 7)]
        actual = [(b.start, b.stop) for b in blocks]
        assert actual == expected, f"Expected {expected}, got {actual}"


def test_chunk_plan_blocks_single_full_block_when_limit_gte_total() -> None:
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=5,
        block_limit=10,
        exactness=_make_cert(),
    )
    blocks = list(plan.blocks())
    assert len(blocks) == 1
    assert blocks[0].start == 0
    assert blocks[0].stop == 5


def test_chunk_plan_blocks_zero_total_yields_no_blocks() -> None:
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=0,
        block_limit=4,
        exactness=_make_cert(),
    )
    assert list(plan.blocks()) == []


# ---------------------------------------------------------------------------
# test_plan_equal_blocks_block_count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "total, block_limit, expected_count",
    [
        (0, 1, 0),
        (0, 5, 0),
        (1, 1, 1),
        (6, 2, 3),
        (7, 2, 4),       # ceil(7/2)=4
        (10, 3, 4),      # ceil(10/3)=4
        (9, 3, 3),
        (1, 100, 1),
        (100, 100, 1),
        (101, 100, 2),   # ceil(101/100)=2
    ],
)
def test_plan_equal_blocks_block_count(
    total: int, block_limit: int, expected_count: int
) -> None:
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=total,
        block_limit=block_limit,
        exactness=_make_cert(),
    )
    assert plan.block_count == expected_count, (
        f"total={total}, block_limit={block_limit}: "
        f"expected block_count={expected_count}, got {plan.block_count}"
    )
    # Also verify that math.ceil formula holds
    if total > 0:
        assert plan.block_count == math.ceil(total / block_limit)


def test_plan_equal_blocks_rejects_block_limit_zero() -> None:
    with pytest.raises(ValueError, match="block_limit must be >= 1"):
        plan_equal_blocks(
            axis=ChunkAxis.PAIRWISE_COLUMN,
            total=10,
            block_limit=0,
            exactness=_make_cert(),
        )


def test_plan_equal_blocks_rejects_negative_block_limit() -> None:
    with pytest.raises(ValueError, match="block_limit must be >= 1"):
        plan_equal_blocks(
            axis=ChunkAxis.PAIRWISE_COLUMN,
            total=10,
            block_limit=-1,
            exactness=_make_cert(),
        )


def test_plan_equal_blocks_rejects_negative_total() -> None:
    with pytest.raises(ValueError, match="total must be >= 0"):
        plan_equal_blocks(
            axis=ChunkAxis.PAIRWISE_COLUMN,
            total=-1,
            block_limit=3,
            exactness=_make_cert(),
        )


# ---------------------------------------------------------------------------
# test_sum_count_reducer_direct_sum_matches_torch_sum
# ---------------------------------------------------------------------------


def _direct_sum_via_stream(
    data: torch.Tensor,
    *,
    axis: int,
    block_limit: int,
) -> torch.Tensor:
    total = data.shape[axis]
    cert = _make_cert(property="additive_sum")
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=total,
        block_limit=block_limit,
        exactness=cert,
    )

    # sum_shape is data.shape with the chunked axis removed
    sum_shape = tuple(s for i, s in enumerate(data.shape) if i != axis)
    reducer = SumCountReducer(
        sum_shape=sum_shape,
        dtype=data.dtype,
        device=data.device,
        exactness=cert,
    )

    def map_block(block: ChunkBlock) -> torch.Tensor:
        slices: list[slice | int] = [slice(None)] * data.ndim
        slices[axis] = slice(block.start, block.stop)
        return data[tuple(slices)].sum(dim=axis)

    return stream_map(plan, map_block, reducer)


@pytest.mark.parametrize("block_limit_name, total", [
    ("block_1", 12),
    ("block_3", 12),
    ("block_full", 12),
    ("block_1", 7),      # non-divisible
    ("block_3", 7),
    ("block_full", 7),
])
def test_sum_count_reducer_direct_sum_matches_torch_sum(
    block_limit_name: str, total: int
) -> None:
    torch.manual_seed(42)
    data = torch.randn(total, 5, dtype=torch.float32)
    block_limit = {"block_1": 1, "block_3": 3, "block_full": total}[block_limit_name]

    result = _direct_sum_via_stream(data, axis=0, block_limit=block_limit)
    reference = data.sum(dim=0)

    torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# test_sum_count_reducer_index_add_matches_reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_limit", [1, 3, 17])
def test_sum_count_reducer_index_add_matches_reference(block_limit: int) -> None:
    torch.manual_seed(7)
    num_edges = 17
    num_nodes = 6
    feat_dim = 4

    edge_values = torch.randn(num_edges, feat_dim, dtype=torch.float32)
    edge_to_node = torch.randint(0, num_nodes, (num_edges,))

    # Reference: single index_add_
    reference = torch.zeros(num_nodes, feat_dim, dtype=torch.float32)
    reference.index_add_(0, edge_to_node, edge_values)

    # Chunked accumulation
    cert = _make_cert(axis=ChunkAxis.NEURON_MESSAGE_EDGE, property="additive_sum")
    plan = plan_equal_blocks(
        axis=ChunkAxis.NEURON_MESSAGE_EDGE,
        total=num_edges,
        block_limit=block_limit,
        exactness=cert,
    )
    reducer = SumCountReducer(
        sum_shape=(num_nodes, feat_dim),
        dtype=torch.float32,
        device=torch.device("cpu"),
        exactness=cert,
    )

    def map_block(block: ChunkBlock) -> torch.Tensor:
        return edge_values[block.start:block.stop]

    def add_block(block: ChunkBlock) -> None:
        value = map_block(block)
        idx = edge_to_node[block.start:block.stop]
        reducer.add(value, block=block, index=idx)

    for block in plan.blocks():
        add_block(block)

    result = reducer.finalize()
    torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# test_sum_count_reducer_mean_matches_reference
# ---------------------------------------------------------------------------


def test_sum_count_reducer_mean_matches_reference() -> None:
    torch.manual_seed(13)
    num_edges = 20
    num_nodes = 8
    feat_dim = 3

    edge_values = torch.randn(num_edges, feat_dim, dtype=torch.float32)
    # Node 7 gets no edges, which is the empty-bucket -> 0 case
    edge_to_node = torch.randint(0, num_nodes - 1, (num_edges,))

    # Reference: sum / count, with count=0 -> 0
    ref_sum = torch.zeros(num_nodes, feat_dim, dtype=torch.float32)
    ref_count = torch.zeros(num_nodes, feat_dim, dtype=torch.float32)
    ones = torch.ones(num_edges, feat_dim, dtype=torch.float32)
    ref_sum.index_add_(0, edge_to_node, edge_values)
    ref_count.index_add_(0, edge_to_node, ones)
    safe_count = ref_count.clamp_min_(1.0)
    reference = ref_sum / safe_count
    # Node 7 has no edges: reference must be zero
    assert reference[num_nodes - 1].eq(0.0).all(), "Empty bucket node must be 0 in reference"

    cert = _make_cert(
        axis=ChunkAxis.ENDPOINT_NEURON, property="additive_sum_with_count"
    )
    plan = plan_equal_blocks(
        axis=ChunkAxis.ENDPOINT_NEURON,
        total=num_edges,
        block_limit=5,
        exactness=cert,
    )
    reducer = SumCountReducer(
        sum_shape=(num_nodes, feat_dim),
        dtype=torch.float32,
        device=torch.device("cpu"),
        count_shape=(num_nodes, feat_dim),
        exactness=cert,
    )

    for block in plan.blocks():
        value = edge_values[block.start:block.stop]
        idx = edge_to_node[block.start:block.stop]
        cnt = torch.ones(block.stop - block.start, feat_dim, dtype=torch.float32)
        reducer.add(value, block=block, index=idx, count=cnt)

    result = reducer.finalize_mean()

    # Empty bucket must be zero (no NaN)
    assert not result.isnan().any(), "finalize_mean must not produce NaN"
    assert result[num_nodes - 1].eq(0.0).all(), "Empty bucket must finalize to 0"

    torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# test_stream_map_invokes_blocks_in_order_and_reduces
# ---------------------------------------------------------------------------


def test_stream_map_invokes_blocks_in_order_and_reduces() -> None:
    torch.manual_seed(99)
    total = 10
    block_limit = 3
    feat_dim = 2

    data = torch.randn(total, feat_dim, dtype=torch.float32)
    cert = _make_cert(property="additive_sum")
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=total,
        block_limit=block_limit,
        exactness=cert,
    )

    call_log: list[tuple[int, int, int]] = []  # (index, start, stop)

    def map_block(block: ChunkBlock) -> torch.Tensor:
        call_log.append((block.index, block.start, block.stop))
        return data[block.start:block.stop].sum(dim=0)

    reducer = SumCountReducer(
        sum_shape=(feat_dim,),
        dtype=torch.float32,
        device=torch.device("cpu"),
        exactness=cert,
    )

    result = stream_map(plan, map_block, reducer)

    # Exactly one call per block
    assert len(call_log) == plan.block_count

    # Called in ascending index order
    for i, (idx, start, stop) in enumerate(call_log):
        assert idx == i, f"Block index out of order: expected {i}, got {idx}"
        assert start == i * block_limit
        assert stop == min((i + 1) * block_limit, total)

    # Result equals torch.sum
    reference = data.sum(dim=0)
    torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# test_exactness_certificate_is_carried_through
# ---------------------------------------------------------------------------


def test_exactness_certificate_carried_through_chunk_plan() -> None:
    cert = ExactnessCertificate(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        reducer="SumCountReducer",
        property="additive_sum",
        preconditions=("blocks tile [0, total) with no gaps or overlaps",),
    )
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=8,
        block_limit=3,
        exactness=cert,
    )
    assert plan.exactness is cert
    assert plan.exactness.axis == ChunkAxis.PAIRWISE_COLUMN
    assert plan.exactness.reducer == "SumCountReducer"
    assert plan.exactness.property == "additive_sum"
    assert "blocks tile [0, total) with no gaps or overlaps" in plan.exactness.preconditions


def test_exactness_certificate_carried_through_sum_count_reducer() -> None:
    cert = ExactnessCertificate(
        axis=ChunkAxis.NEURON_MESSAGE_EDGE,
        reducer="SumCountReducer",
        property="additive_sum_with_count",
        preconditions=(
            "blocks tile [0, total) with no gaps or overlaps",
            "counts are accumulated with the same index as values",
        ),
    )
    reducer = SumCountReducer(
        sum_shape=(5, 3),
        dtype=torch.float32,
        device=torch.device("cpu"),
        count_shape=(5, 3),
        exactness=cert,
    )
    assert reducer.exactness is cert
    assert reducer.exactness.axis == ChunkAxis.NEURON_MESSAGE_EDGE
    assert reducer.exactness.property == "additive_sum_with_count"
    assert "counts are accumulated with the same index as values" in reducer.exactness.preconditions


def test_exactness_certificate_axis_and_property_round_trip() -> None:
    for axis in ChunkAxis:
        cert = _make_cert(axis=axis)
        plan = plan_equal_blocks(
            axis=axis,
            total=5,
            block_limit=2,
            exactness=cert,
        )
        reducer = SumCountReducer(
            sum_shape=(4,),
            dtype=torch.float32,
            device=torch.device("cpu"),
            exactness=cert,
        )
        assert plan.axis == axis
        assert plan.exactness.axis == axis
        assert reducer.exactness.axis == axis


# ---------------------------------------------------------------------------
# Edge cases for SumCountReducer
# ---------------------------------------------------------------------------


def test_sum_count_reducer_finalize_mean_raises_without_count_shape() -> None:
    cert = _make_cert()
    reducer = SumCountReducer(
        sum_shape=(4,),
        dtype=torch.float32,
        device=torch.device("cpu"),
        exactness=cert,
    )
    with pytest.raises(RuntimeError, match="count_shape was not provided"):
        reducer.finalize_mean()


def test_sum_count_reducer_add_count_raises_without_count_shape() -> None:
    cert = _make_cert()
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=3,
        block_limit=3,
        exactness=cert,
    )
    reducer = SumCountReducer(
        sum_shape=(4,),
        dtype=torch.float32,
        device=torch.device("cpu"),
        exactness=cert,
    )
    block = next(plan.blocks())
    with pytest.raises(ValueError, match="count_shape was not set at init"):
        reducer.add(
            torch.ones(4, dtype=torch.float32),
            block=block,
            count=torch.ones(4, dtype=torch.float32),
        )


def test_sum_count_reducer_empty_plan_produces_zero_sum() -> None:
    cert = _make_cert()
    plan = plan_equal_blocks(
        axis=ChunkAxis.PAIRWISE_COLUMN,
        total=0,
        block_limit=4,
        exactness=cert,
    )
    reducer = SumCountReducer(
        sum_shape=(3,),
        dtype=torch.float32,
        device=torch.device("cpu"),
        exactness=cert,
    )

    def map_block(block: ChunkBlock) -> torch.Tensor:
        return torch.zeros(3, dtype=torch.float32)  # should never be called

    result = stream_map(plan, map_block, reducer)
    assert result.shape == (3,)
    assert result.eq(0.0).all()
