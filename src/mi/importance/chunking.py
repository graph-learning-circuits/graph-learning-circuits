"""Chunked additive reduction over axes too large to process at once.

A caller tiles one axis into contiguous blocks, maps each block, and
accumulates the results.
Because the blocks tile ``[0, total)`` with no overlaps and no gaps, no term is
dropped or approximated: the reduction is the one that operating on the whole
axis would give.

The additions are nonetheless reassociated relative to an unchunked
``torch.sum``, which uses its own internal pairwise summation.
Reassociation costs a few ULP, so chunked and unchunked results agree to
floating-point tolerance -- the tests assert ``rtol=1e-5, atol=1e-6`` -- rather
than bit-for-bit.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, TypeVar

import torch
from torch import Tensor


T = TypeVar("T")


# ---------------------------------------------------------------------------
# Axis and certificate
# ---------------------------------------------------------------------------


class ChunkAxis(StrEnum):
    """The logical axis being chunked.

    Values are serialized and logged, so they are stable.
    """

    PAIRWISE_COLUMN = "pairwise_column"
    """Column-block axis of the SPE pairwise forward pass."""

    NEURON_MESSAGE_EDGE = "neuron_message_edge"
    """Edge axis of neuron-path message-passing (index_add_ scatter)."""

    ENDPOINT_NEURON = "endpoint_neuron"
    """Neuron axis of endpoint pooling (mean over endpoint neurons)."""


@dataclass(frozen=True)
class ExactnessCertificate:
    """The exactness property one axis-reducer pair satisfies, and under what.

    Carried through :class:`ChunkPlan` and :class:`SumCountReducer` so the
    claim can be inspected and asserted on rather than assumed.
    ``preconditions`` states the conditions under which the property holds.
    """

    axis: ChunkAxis
    reducer: str
    property: str
    preconditions: tuple[str, ...]


# ---------------------------------------------------------------------------
# Block and plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkBlock:
    """One contiguous block of a chunked axis, covering ``[start, stop)``."""

    axis: ChunkAxis
    index: int
    start: int
    stop: int


@dataclass(frozen=True)
class ChunkPlan:
    """How to tile one axis of ``total`` elements into blocks of ``block_limit``.

    ``block_count`` is ``ceil(total / block_limit)``, and only the last block
    is short.
    ``estimated_block_bytes`` is a peak-memory estimate per block; both
    estimates are advisory and never constrain the tiling.
    """

    axis: ChunkAxis
    total: int
    block_limit: int
    block_count: int
    estimated_block_bytes: int | None
    estimated_score_elements: int | None
    exactness: ExactnessCertificate

    def blocks(self) -> Iterator[ChunkBlock]:
        """Yield blocks in ascending index order, tiling ``[0, total)``.

        The yielded intervals have no overlaps and no gaps, which is the
        precondition every additive-exactness claim here rests on.
        A ``total`` of zero yields nothing.
        """
        for i in range(self.block_count):
            start = i * self.block_limit
            stop = min(start + self.block_limit, self.total)
            yield ChunkBlock(axis=self.axis, index=i, start=start, stop=stop)


# ---------------------------------------------------------------------------
# Plan constructor
# ---------------------------------------------------------------------------


def plan_equal_blocks(
    *,
    axis: ChunkAxis,
    total: int,
    block_limit: int,
    estimated_block_bytes: int | None = None,
    estimated_score_elements: int | None = None,
    exactness: ExactnessCertificate,
) -> ChunkPlan:
    """Raises ``ValueError`` unless ``block_limit >= 1`` and ``total >= 0``."""
    if block_limit < 1:
        raise ValueError(
            f"plan_equal_blocks: block_limit must be >= 1, got {block_limit}."
        )
    if total < 0:
        raise ValueError(
            f"plan_equal_blocks: total must be >= 0, got {total}."
        )
    block_count = math.ceil(total / block_limit) if total > 0 else 0
    return ChunkPlan(
        axis=axis,
        total=total,
        block_limit=block_limit,
        block_count=block_count,
        estimated_block_bytes=estimated_block_bytes,
        estimated_score_elements=estimated_score_elements,
        exactness=exactness,
    )


# ---------------------------------------------------------------------------
# Reducer protocol
# ---------------------------------------------------------------------------


class ReducerState(Protocol[T]):
    """Stateful accumulator over per-block values, driven by :func:`stream_map`."""

    @property
    def exactness(self) -> ExactnessCertificate:
        ...

    def add(self, value: T, *, block: ChunkBlock) -> None:
        ...

    def finalize(self) -> T:
        ...


# ---------------------------------------------------------------------------
# Streaming driver
# ---------------------------------------------------------------------------


def stream_map(
    plan: ChunkPlan,
    map_block: Callable[[ChunkBlock], T],
    reducer: ReducerState[T],
) -> T:
    """Map every block of ``plan`` and accumulate the values into ``reducer``.

    ``map_block`` must be pure: it is called once per block, in order, and its
    result is handed straight to ``reducer.add``.
    Exactness survives this driver as long as the plan tiles its axis and the
    reducer meets its own preconditions.
    """
    for block in plan.blocks():
        reducer.add(map_block(block), block=block)
    return reducer.finalize()


# ---------------------------------------------------------------------------
# SumCountReducer
# ---------------------------------------------------------------------------


class SumCountReducer(ReducerState[Tensor]):
    """Additive accumulator for tensor values over a chunked axis.

    Blocks either add directly into the accumulator, where they must broadcast
    to ``sum_shape``, or scatter rows into it along dimension 0 when
    :meth:`add` is given an ``index``.
    Passing ``count_shape`` allocates a parallel count accumulator, which
    :meth:`finalize_mean` needs; pass ``sum_shape`` again for an elementwise
    mean.

    Results match an unchunked ``torch.sum`` to floating-point tolerance rather
    than bit-for-bit: no term is dropped, but the additions are reassociated.
    """

    def __init__(
        self,
        *,
        sum_shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device | str,
        count_shape: tuple[int, ...] | None = None,
        exactness: ExactnessCertificate,
    ) -> None:
        self._exactness = exactness
        resolved_device = torch.device(device)
        self._sum = torch.zeros(sum_shape, dtype=dtype, device=resolved_device)
        if count_shape is not None:
            self._count: Tensor | None = torch.zeros(
                count_shape, dtype=dtype, device=resolved_device
            )
        else:
            self._count = None

    @property
    def exactness(self) -> ExactnessCertificate:
        return self._exactness

    def add(
        self,
        value: Tensor,
        *,
        block: ChunkBlock,
        index: Tensor | None = None,
        count: Tensor | None = None,
    ) -> None:
        """Add one block's contribution, scattering by ``index`` when given.

        ``count`` accumulates in whichever mode the sum uses.
        Omitting it accumulates no counts at all, which silently leaves
        :meth:`finalize_mean` dividing by the wrong denominator, so a caller
        that intends to call it must pass counts on every block.
        Raises ``ValueError`` when ``count`` arrives without a ``count_shape``.
        """
        if index is None:
            self._sum.add_(value)
            if count is not None:
                if self._count is None:
                    raise ValueError(
                        "SumCountReducer: received count but count_shape was not set at init."
                    )
                self._count.add_(count)
        else:
            self._sum.index_add_(0, index, value)
            if count is not None:
                if self._count is None:
                    raise ValueError(
                        "SumCountReducer: received count but count_shape was not set at init."
                    )
                self._count.index_add_(0, index, count)

    def finalize(self) -> Tensor:
        return self._sum

    def finalize_mean(self) -> Tensor:
        """Return the elementwise ``sum / count``.

        The denominator is floored at one, so an entry that accumulated
        nothing comes out zero rather than NaN.
        Raises ``RuntimeError`` when the reducer was built without a
        ``count_shape``.
        """
        if self._count is None:
            raise RuntimeError(
                "SumCountReducer.finalize_mean: count_shape was not provided at init."
            )
        safe_count = self._count.clamp(min=1.0)
        return self._sum / safe_count


__all__ = [
    "ChunkAxis",
    "ChunkBlock",
    "ChunkPlan",
    "ExactnessCertificate",
    "ReducerState",
    "SumCountReducer",
    "plan_equal_blocks",
    "stream_map",
]
