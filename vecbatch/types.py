"""Columnar vector primitives: typed columns, null bitmaps and positioned blocks.

The whole implementation is stdlib-only.  A :class:`Column` is a batch of
values with a compact validity bitmap (``bit i == 1`` means row *i* is
non-null).  :class:`Block` is a positioned chunk of a (usually slow) column
that upstream may deliver in any order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

INT64 = "int64"
FLOAT64 = "float64"
BOOL = "bool"
STRING = "string"

# Logical width in bytes for fixed-width types.  Strings are variable width
# and priced per value (UTF-8 payload + 4 byte length prefix).
FIXED_WIDTH = {INT64: 8, FLOAT64: 8, BOOL: 1}
BATCH_FRAMING_BYTES = 64  # per output batch: schema/metadata/framing overhead


def infer_dtype(values: Sequence[Any]) -> str:
    """Infer a column dtype from a sequence of Python values (``None`` = null)."""
    seen_int = seen_float = seen_bool = seen_str = False
    for v in values:
        if v is None:
            continue
        if isinstance(v, bool):
            seen_bool = True
        elif isinstance(v, int):
            seen_int = True
        elif isinstance(v, float):
            seen_float = True
        elif isinstance(v, str):
            seen_str = True
        else:
            return STRING
    if seen_str:
        return STRING
    if seen_float:
        return FLOAT64
    if seen_int:
        return INT64
    if seen_bool:
        return BOOL
    # All-null column: default to int64; callers may pass dtype explicitly.
    return INT64


def value_bytes(dtype: str, value: Any) -> int:
    """Logical on-the-wire size of one non-null value."""
    if dtype in FIXED_WIDTH:
        return FIXED_WIDTH[dtype]
    if dtype == STRING:
        if value is None:
            return 0
        return 4 + len(str(value).encode("utf-8"))
    # Unknown dtype: fall back to a conservative object estimate.
    return max(1, _object_size(value))


def _object_size(value: Any) -> int:
    try:
        import sys

        return sys.getsizeof(value)
    except Exception:  # pragma: no cover
        return 8


class NullMask:
    """Compact validity bitmap.

    ``bits`` holds one bit per row; set => valid (non-null).  A plain
    ``bytearray`` of 0/1 flags is also supported via :meth:`from_flags`.
    """

    __slots__ = ("n", "bits", "null_count")

    def __init__(self, n: int, valid: Sequence[bool] | None = None) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.n = n
        self.bits = bytearray((n + 7) // 8)
        self.null_count = 0
        if valid is not None:
            if len(valid) != n:
                raise ValueError(f"valid length {len(valid)} != n {n}")
            for i, ok in enumerate(valid):
                if ok:
                    self.bits[i >> 3] |= 1 << (i & 7)
                else:
                    self.null_count += 1

    def __len__(self) -> int:
        return self.n

    @classmethod
    def all_valid(cls, n: int) -> "NullMask":
        mask = cls(n)
        full_bytes, rem = divmod(n, 8)
        for k in range(full_bytes):
            mask.bits[k] = 0xFF
        if rem:
            mask.bits[full_bytes] = (1 << rem) - 1
        mask.null_count = 0
        return mask

    @classmethod
    def from_null_positions(cls, n: int, null_positions: Sequence[int]) -> "NullMask":
        valid = [True] * n
        for p in null_positions:
            valid[p] = False
        return cls(n, valid)

    def is_valid(self, i: int) -> bool:
        return bool((self.bits[i >> 3] >> (i & 7)) & 1)

    def is_null(self, i: int) -> bool:
        return not self.is_valid(i)

    def logical_bytes(self) -> int:
        """Bytes used by the validity bitmap itself."""
        return len(self.bits)

    def copy(self) -> "NullMask":
        m = NullMask(self.n)
        m.bits = bytearray(self.bits)
        m.null_count = self.null_count
        return m

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"NullMask(n={self.n}, nulls={self.null_count})"


@dataclass
class Column:
    """A named, typed, columnar vector aligned to rows ``0..nrows-1``."""

    name: str
    dtype: str
    values: list[Any]
    valid: NullMask

    def __post_init__(self) -> None:
        if len(self.values) != self.valid.n:
            raise ValueError(
                f"Column {self.name!r}: {len(self.values)} values vs mask n={self.valid.n}"
            )
        if not self.dtype:
            self.dtype = infer_dtype(self.values)

    @classmethod
    def from_values(
        cls, name: str, values: Sequence[Any], dtype: str | None = None
    ) -> "Column":
        """Build a column where ``None`` entries become nulls."""
        vals = list(values)
        mask = NullMask(len(vals), [v is not None for v in vals])
        return cls(name, dtype or infer_dtype(vals), vals, mask)

    @property
    def nrows(self) -> int:
        return self.valid.n

    @property
    def null_count(self) -> int:
        return self.valid.null_count

    def get(self, i: int) -> Any:
        """Return the value at ``i`` or ``None`` when the row is null."""
        return self.values[i] if self.valid.is_valid(i) else None

    def logical_bytes(self) -> int:
        """Logical columnar payload for budget/payload accounting.

        Values are priced by their fixed width (or UTF-8 length + prefix for
        strings); the validity vector is priced at one byte per row.  This
        per-row basis is deliberately additive over gathers/slices/concats,
        so budget charges and releases stay exactly balanced when batches are
        split or merged.  (The compact bitmap itself stores ``ceil(n/8)``
        bits via :meth:`NullMask.logical_bytes`.)
        """
        total = self.valid.n
        for i, v in enumerate(self.values):
            if self.valid.is_valid(i):
                total += value_bytes(self.dtype, v)
        return total

    def gather(self, positions: Sequence[int]) -> "Column":
        """Return a new column containing rows at the given global positions."""
        pos = list(positions)
        vals = [self.values[p] for p in pos]
        mask = NullMask(len(pos), [self.valid.is_valid(p) for p in pos])
        return Column(self.name, self.dtype, vals, mask)

    def slice_rows(self, start: int, end: int) -> "Column":
        return self.gather(range(start, end))

    def to_list(self) -> list[Any]:
        return [self.get(i) for i in range(self.nrows)]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        head = self.to_list()[:8]
        return f"Column({self.name!r}, {self.dtype}, n={self.nrows}, nulls={self.null_count}, head={head})"


@dataclass
class Block:
    """A positioned chunk of one column.

    The block covers global row positions ``[row_offset, row_offset + len(values))``.
    Blocks for one column form a (possibly shuffled) partition of the column;
    ``arrival_at`` is the simulated/virtual time at which upstream delivers it
    and ``seq`` is the tie-break / send order.
    """

    column: str
    row_offset: int
    values: list[Any]
    dtype: str | None = None
    valid: NullMask | None = None
    arrival_at: float = 0.0
    seq: int = 0

    def __post_init__(self) -> None:
        if self.row_offset < 0:
            raise ValueError("row_offset must be >= 0")
        if self.valid is None:
            # Values may contain None even without an explicit mask.
            self.valid = NullMask(len(self.values), [v is not None for v in self.values])
        elif self.valid.n != len(self.values):
            raise ValueError("Block validity mask length does not match values")
        if self.dtype is None:
            self.dtype = infer_dtype(self.values)

    @property
    def nrows(self) -> int:
        return len(self.values)

    @property
    def end(self) -> int:
        """Exclusive end position."""
        return self.row_offset + self.nrows

    def logical_bytes(self) -> int:
        # One validity byte per row (additive accounting basis); see
        # Column.logical_bytes.
        total = self.valid.n if self.valid is not None else len(self.values)
        for i, v in enumerate(self.values):
            if self.valid is None or self.valid.is_valid(i):
                total += value_bytes(self.dtype or infer_dtype(self.values), v)
        return total

    def as_column(self) -> Column:
        return Column(self.column, self.dtype or infer_dtype(self.values),
                       list(self.values), self.valid.copy() if self.valid else NullMask.all_valid(self.nrows))

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Block({self.column!r} [{self.row_offset},{self.end}) "
            f"at={self.arrival_at:.2f} seq={self.seq} n={self.nrows})"
        )


def concat_columns(columns: Sequence[Column]) -> Column:
    """Concatenate aligned columns (same name/dtype) end-to-end."""
    if not columns:
        raise ValueError("cannot concat zero columns")
    name = columns[0].name
    dtype = columns[0].dtype
    values: list[Any] = []
    flags: list[bool] = []
    for c in columns:
        if c.name != name:
            raise ValueError(f"cannot concat columns with names {name!r} and {c.name!r}")
        values.extend(c.values)
        flags.extend(c.valid.is_valid(i) for i in range(c.nrows))
    return Column(name, dtype, values, NullMask(len(values), flags))
