"""Shared hand-built fixtures with exact, hand-verifiable semantics.

Layout (N=10)
-------------
cheap column ``c`` (cheap predicate ``c >= 5``; NULL at positions 1 and 6):

    pos:   0  1    2  3  4  5  6    7  8  9
    c:     1 NULL 3  4  5  6 NULL  8  9  10
    candidate after cheap filter:        4  5     7  8  9

slow column ``s`` (slow predicate ``s >= 200``), three positioned blocks:

    Block A [0,4)  : 100 200 300 400   -> no candidate inside -> pruned
    Block B [4,7)  : 250 300 NULL       -> candidates 4,5 pass
    Block C [7,10) : 100 NULL 500        -> candidate 7 fails, 8 null, 9 passes

Expected final positions / rows: (4,5,9) with s values (250, 300, 500).
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vecbatch.predicate import All, ColCmp  # noqa: E402
from vecbatch.types import Block, Column  # noqa: E402


N = 10
EXPECTED_POSITIONS = (4, 5, 9)
EXPECTED_ROWS = [
    {"id": 4, "c": 5, "s": 250},
    {"id": 5, "c": 6, "s": 300},
    {"id": 9, "c": 10, "s": 500},
]


def cheap_columns() -> dict[str, Column]:
    return {
        "id": Column.from_values("id", list(range(N)), dtype="int64"),
        "c": Column.from_values(
            "c", [1, None, 3, 4, 5, 6, None, 8, 9, 10], dtype="int64"
        ),
    }


def cheap_predicate():
    return ColCmp("c", ">=", 5)


def slow_predicate():
    return ColCmp("s", ">=", 200)


def project():
    return ["id", "c", "s"]


def _block(name, offset, values, arrival_at, seq):
    return Block(
        column="s",
        row_offset=offset,
        values=list(values),
        dtype="int64",
        arrival_at=float(arrival_at),
        seq=seq,
    )


def shuffled_blocks() -> list[Block]:
    """Later range C arrives first (t=1), pruned A at t=0, prefix B last (t=4).

    Send order (seq) is also shuffled: C, A, B.
    """
    return [
        _block("s", 7, [100, None, 500], arrival_at=1.0, seq=0),   # C
        _block("s", 0, [100, 200, 300, 400], arrival_at=0.0, seq=1),  # A pruned
        _block("s", 4, [250, 300, None], arrival_at=4.0, seq=2),     # B
    ]


def staged_blocks() -> list[Block]:
    """Prefix block B arrives early (t=2), tail block C is the straggler (t=8).

    A is delivered at t=0 and pruned.  This yields two ordered segments in
    segmented mode: positions (4,5) at t=2 then position (9) at t=8.
    """
    return [
        _block("s", 0, [100, 200, 300, 400], arrival_at=0.0, seq=0),  # A pruned
        _block("s", 4, [250, 300, None], arrival_at=2.0, seq=1),      # B prefix
        _block("s", 7, [100, None, 500], arrival_at=8.0, seq=2),      # C tail
    ]


def make_source(blocks):
    from vecbatch.source import ScriptedColumnSource

    return ScriptedColumnSource(N, cheap_columns(), blocks, slow_names=["s"])
