"""Small numeric helpers for benchmark aggregation (stdlib only)."""

from __future__ import annotations

import math
from typing import Sequence


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile on an already-sorted sequence (q in [0,100])."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    k = (q / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(sorted_values[int(k)])
    frac = k - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def summarize(values: Sequence[float]) -> dict[str, float]:
    """Count/mean/min/p50/p95/p99/max for a latency/metric sample."""
    if not values:
        return {"n": 0, "mean": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    s = sorted(float(v) for v in values)
    return {
        "n": len(s),
        "mean": sum(s) / len(s),
        "min": s[0],
        "p50": percentile(s, 50),
        "p95": percentile(s, 95),
        "p99": percentile(s, 99),
        "max": s[-1],
    }


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
