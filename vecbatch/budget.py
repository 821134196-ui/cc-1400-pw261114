"""Memory budget accounting and cancellation.

The operator charges the *logical* payload of every resident piece of data
(incoming slow-column blocks, buffered output rows) against a
:class:`MemoryBudget`.  Charges are released when blocks are consumed by
ordered output segments or when the operator is closed/cancelled.

A budget is a hard ceiling: a charge that would exceed the limit raises
:class:`BudgetExceeded`.  The operator responds by flushing ready segments
first (which releases consumed blocks and buffered output); if the working
set still does not fit, the error propagates to the downstream driver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


class BudgetExceeded(RuntimeError):
    """Raised when a reservation would push resident bytes over the budget."""

    def __init__(self, requested: int, available: int, limit: int, what: str = "") -> None:
        self.requested = requested
        self.available = available
        self.limit = limit
        self.what = what
        super().__init__(
            f"memory budget exceeded: request {requested} B for {what!r}, "
            f"available {available} B of limit {limit} B"
        )


class OperationCancelled(RuntimeError):
    """Raised when the downstream cancel token fires while the operator runs."""

    def __init__(self, reason: str = "operation cancelled") -> None:
        self.reason = reason
        super().__init__(reason)


class CancelToken:
    """Cooperative cancellation signal shared by downstream and operator.

    The token is polled at every state-machine step (between block arrivals
    and before emitting a batch), so cancellation latency is bounded by the
    cost of one event pump.
    """

    __slots__ = ("_cancelled", "reason", "cancel_seq")

    def __init__(self) -> None:
        self._cancelled = False
        self.reason: Optional[str] = None
        self.cancel_seq = 0

    def cancel(self, reason: str = "downstream cancelled") -> None:
        if not self._cancelled:
            self._cancelled = True
            self.reason = reason
            self.cancel_seq += 1

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise OperationCancelled(self.reason or "operation cancelled")

    def __repr__(self) -> str:  # pragma: no cover
        return f"CancelToken(cancelled={self._cancelled}, reason={self.reason!r})"


@dataclass
class MemoryBudget:
    """Byte ceiling with used/peak accounting.

    ``limit_bytes=None`` means unlimited (the default for simple runs).
    All amounts are *logical columnar bytes* as computed by
    :meth:`Column.logical_bytes` / :meth:`Block.logical_bytes`.
    """

    limit_bytes: Optional[int] = None
    name: str = "default"
    used: int = field(default=0, init=False)
    peak: int = field(default=0, init=False)
    charge_count: int = field(default=0, init=False)
    release_count: int = field(default=0, init=False)
    denied: int = field(default=0, init=False)

    @classmethod
    def unlimited(cls, name: str = "unlimited") -> "MemoryBudget":
        return cls(limit_bytes=None, name=name)

    @property
    def limit(self) -> Optional[int]:
        return self.limit_bytes

    @property
    def available(self) -> Optional[int]:
        if self.limit_bytes is None:
            return None
        return max(0, self.limit_bytes - self.used)

    def charge(self, nbytes: int, what: str = "") -> None:
        """Reserve ``nbytes``; raise :class:`BudgetExceeded` if over limit."""
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError("charge amount must be non-negative")
        if self.limit_bytes is not None and self.used + nbytes > self.limit_bytes:
            self.denied += 1
            raise BudgetExceeded(
                requested=nbytes,
                available=self.limit_bytes - self.used,
                limit=self.limit_bytes,
                what=what,
            )
        self.used += nbytes
        self.charge_count += 1
        if self.used > self.peak:
            self.peak = self.used

    def release(self, nbytes: int, what: str = "") -> None:
        """Return ``nbytes`` to the budget; never drives used below zero."""
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError("release amount must be non-negative")
        self.used = max(0, self.used - nbytes)
        self.release_count += 1

    def snapshot(self) -> dict:
        return {
            "name": self.name,
            "limit_bytes": self.limit_bytes,
            "used_bytes": self.used,
            "peak_bytes": self.peak,
            "charge_count": self.charge_count,
            "release_count": self.release_count,
            "denied_count": self.denied,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"MemoryBudget({self.name!r}, limit={self.limit_bytes}, "
            f"used={self.used}, peak={self.peak})"
        )
