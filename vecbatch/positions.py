"""Row positions and position-aware assembly of shuffled column blocks.

Every row in an upstream batch has a stable global position in ``[0, n_rows)``.
Blocks carry a ``row_offset`` so their local indices map back to global
positions via ``global = row_offset + local``.  :class:`ColumnAssembler`
accepts blocks in arbitrary arrival order, detects overlaps/gaps, merges
coverage intervals and can gather fields at an arbitrary set of global
positions (the "field read" seam used by the operator).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Iterable, Sequence

from .types import Block, Column, NullMask


@dataclass(frozen=True)
class Selection:
    """An ordered, deduped set of surviving global row positions."""

    positions: tuple[int, ...]

    def __post_init__(self) -> None:
        # Normalise: selections are always stored sorted and unique.
        pos = tuple(sorted(set(self.positions)))
        if pos != self.positions:
            object.__setattr__(self, "positions", pos)

    @classmethod
    def from_mask(cls, mask: Sequence[int]) -> "Selection":
        return cls(tuple(i for i, flag in enumerate(mask) if flag))

    @classmethod
    def all_rows(cls, n: int) -> "Selection":
        return cls(tuple(range(n)))

    def __len__(self) -> int:
        return len(self.positions)

    def __iter__(self):
        return iter(self.positions)

    def __getitem__(self, index):
        return self.positions[index]

    def __contains__(self, pos: object) -> bool:
        return isinstance(pos, int) and bisect.bisect_left(self.positions, pos) < len(
            self.positions
        ) and self.positions[bisect.bisect_left(self.positions, pos)] == pos

    def to_mask(self, n: int) -> bytearray:
        mask = bytearray(n)
        for p in self.positions:
            mask[p] = 1
        return mask

    def rank_after(self, global_end: int) -> int:
        """Number of selected positions strictly below ``global_end``."""
        return bisect.bisect_left(self.positions, global_end)

    def __repr__(self) -> str:  # pragma: no cover
        head = self.positions[:8]
        return f"Selection(n={len(self.positions)}, head={head})"


class BlockOverlap(ValueError):
    """Two delivered blocks of the same column cover overlapping row ranges."""


class CoverageGap(RuntimeError):
    """A read was requested at positions whose blocks have not all arrived."""


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge ``[lo, hi)`` intervals, returning sorted disjoint intervals."""
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = []
    for lo, hi in ordered:
        if lo >= hi:
            continue
        if not merged:
            merged.append([lo, hi])  # type: ignore[list-item]
        elif lo <= merged[-1][1]:
            if hi > merged[-1][1]:
                merged[-1][1] = hi  # type: ignore[index]
        else:
            merged.append([lo, hi])  # type: ignore[list-item]
    return [(lo, hi) for lo, hi in merged]


class ColumnAssembler:
    """Assembles one column from positioned blocks arriving out of order."""

    def __init__(self, name: str, n_rows: int) -> None:
        self.name = name
        self.n_rows = n_rows
        self.blocks: list[Block] = []
        self._intervals: list[tuple[int, int]] = []
        self._aligned: Column | None = None

    def add(self, block: Block) -> None:
        if block.column != self.name:
            raise ValueError(f"block column {block.column!r} != assembler {self.name!r}")
        if block.row_offset < 0 or block.end > self.n_rows:
            raise ValueError(
                f"block {block} out of bounds for column {self.name!r} with n={self.n_rows}"
            )
        for lo, hi in self._intervals:
            if block.row_offset < hi and lo < block.end:
                raise BlockOverlap(
                    f"block [{block.row_offset},{block.end}) overlaps existing "
                    f"interval [{lo},{hi}) of column {self.name!r}"
                )
        self.blocks.append(block)
        self._intervals = merge_intervals(
            [(b.row_offset, b.end) for b in self.blocks]
        )
        self._aligned = None

    @property
    def intervals(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._intervals)

    def covered(self, pos: int) -> bool:
        """True if the block covering global position ``pos`` has arrived."""
        idx = bisect.bisect_right(self._intervals, (pos, float("inf"))) - 1
        if idx < 0:
            return False
        lo, hi = self._intervals[idx]
        return lo <= pos < hi

    def all_covered(self, positions: Sequence[int]) -> bool:
        return all(self.covered(p) for p in positions)

    def is_complete(self) -> bool:
        return self._intervals == [(0, self.n_rows)]

    def missing_positions(self, positions: Sequence[int]) -> list[int]:
        return [p for p in positions if not self.covered(p)]

    def assemble(self) -> Column:
        """Materialise the full aligned column (rows not covered stay null)."""
        if self._aligned is not None:
            return self._aligned
        values: list = [None] * self.n_rows
        flags = [False] * self.n_rows
        dtype: str | None = None
        for block in self.blocks:
            if dtype is None:
                dtype = block.dtype
            for local, value in enumerate(block.values):
                p = block.row_offset + local
                values[p] = value
                flags[p] = block.valid.is_valid(local) if block.valid is not None else value is not None
        self._aligned = Column(
            self.name, dtype or "int64", values, NullMask(self.n_rows, flags)
        )
        return self._aligned

    def take(self, positions: Sequence[int]) -> Column:
        """Field read: gather this column at global ``positions``.

        Raises :class:`CoverageGap` if any requested position is not yet
        covered by a delivered block.
        """
        missing = self.missing_positions(positions)
        if missing:
            raise CoverageGap(
                f"column {self.name!r}: {len(missing)} requested positions not "
                f"yet covered, e.g. {missing[:5]}"
            )
        return self.assemble().gather(positions)

    def block_covering(self, pos: int) -> Block | None:
        for b in self.blocks:
            if b.row_offset <= pos < b.end:
                return b
        return None
