"""Upstream source seam: cheap columns are present immediately; slow columns
arrive as positioned blocks on a timeline (optionally shuffled / delayed).

:class:`ScriptedColumnSource` is a deterministic, virtual-time implementation
used by tests and the benchmark.  It is also the adapter boundary: a real
upstream (async queue, RPC stream, threaded reader) only needs to feed
:class:`~vecbatch.types.Block` objects into the same ``poll_due`` /
``next_arrival`` contract.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence

from .types import Block, Column


class Clock:
    """Monotonic virtual clock in arbitrary time units (benchmark uses ms)."""

    __slots__ = ("t",)

    def __init__(self, start: float = 0.0) -> None:
        self.t = float(start)

    def now(self) -> float:
        return self.t

    def advance_to(self, t: float) -> None:
        if t < self.t:
            raise ValueError(f"clock cannot move backwards: {self.t} -> {t}")
        self.t = float(t)

    def advance(self, dt: float) -> None:
        self.advance_to(self.t + dt)


class ColumnSource(Protocol):
    n_rows: int

    def cheap_columns(self) -> Mapping[str, Column]: ...

    def slow_column_names(self) -> Sequence[str]: ...

    def poll_due(self, now: float) -> list[Block]: ...

    def next_arrival(self) -> float | None: ...

    def close(self) -> None: ...


@dataclass
class ScriptedColumnSource:
    """A source whose slow blocks each have an absolute ``arrival_at`` time.

    Blocks are held in a min-heap keyed by ``(arrival_at, seq)``; the operator
    advances the clock to the next arrival when it needs more data.  Because
    arrival times and row offsets are independent, blocks can arrive in
    arbitrary (out-of-order) row-position order.
    """

    n_rows: int
    cheap: Mapping[str, Column]
    slow_blocks: Sequence[Block] = field(default_factory=list)
    slow_names: Sequence[str] | None = None

    def __post_init__(self) -> None:
        self._heap: list[tuple[float, int, Block]] = []
        for b in self.slow_blocks:
            heapq.heappush(self._heap, (float(b.arrival_at), int(b.seq), b))
        self._delivered: list[Block] = []
        self._closed = False
        if self.slow_names is None:
            seen: list[str] = []
            for b in self.slow_blocks:
                if b.column not in seen:
                    seen.append(b.column)
            self.slow_names = seen
        # Sanity: cheap columns must cover the whole batch.
        for name, col in self.cheap.items():
            if col.nrows != self.n_rows:
                raise ValueError(
                    f"cheap column {name!r} has {col.nrows} rows, source n_rows={self.n_rows}"
                )

    def cheap_columns(self) -> Mapping[str, Column]:
        return self.cheap

    def slow_column_names(self) -> Sequence[str]:
        return list(self.slow_names)  # type: ignore[arg-type]

    def poll_due(self, now: float) -> list[Block]:
        due: list[Block] = []
        while self._heap and self._heap[0][0] <= now:
            _, _, block = heapq.heappop(self._heap)
            due.append(block)
            self._delivered.append(block)
        return due

    def next_arrival(self) -> float | None:
        return self._heap[0][0] if self._heap else None

    @property
    def delivered_blocks(self) -> Sequence[Block]:
        return self._delivered

    @property
    def pending_count(self) -> int:
        return len(self._heap)

    def close(self) -> None:
        self._closed = True
        self._heap.clear()

    @property
    def closed(self) -> bool:
        return self._closed
