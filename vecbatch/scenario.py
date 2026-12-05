"""Reproducible scenarios, an independent oracle and the run harness.

The scenario generator builds a realistic late-filter workload:

* cheap columns ``id`` / ``c_score`` (with nulls) / ``c_active`` are available
  immediately and drive a conjunctive cheap filter;
* slow columns ``s_latency`` (float, nulls) and ``s_tag`` (string, nulls)
  are split into positioned blocks whose arrival times are shuffled relative
  to their row ranges, with one straggler block.

The oracle evaluates both predicates directly over the full columns and is
used by tests and the benchmark to prove that barrier and segmented delivery
produce exactly the same rows in exactly the same order.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from .budget import BudgetExceeded, CancelToken, MemoryBudget, OperationCancelled
from .operator import LateFilterOperator, Mode, OperatorConfig, OutputBatch
from .predicate import All, ColCmp, Predicate
from .source import ScriptedColumnSource
from .types import Block, Column


@dataclass
class Scenario:
    seed: int
    n_rows: int
    cheap_columns: dict[str, Column]
    slow_full_columns: dict[str, Column]
    slow_blocks: list[Block]
    slow_names: list[str]
    cheap_predicate: Predicate
    slow_predicate: Predicate | None
    project: list[str]
    expected_positions: tuple[int, ...]
    expected_rows: list[dict[str, Any]]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOutcome:
    mode: str
    batches: list[OutputBatch]
    stats: Any
    error: BaseException | None = None
    cancelled: bool = False
    budget_failed: bool = False
    budget_snapshot: dict[str, Any] = field(default_factory=dict)
    read_log: list[Any] = field(default_factory=list)

    @property
    def positions(self) -> tuple[int, ...]:
        out: list[int] = []
        for b in self.batches:
            out.extend(b.positions)
        return tuple(out)

    def rows(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for b in self.batches:
            out.extend(b.to_rows())
        return out


def _quantile_cut(sorted_values: list[float], keep_fraction: float) -> float:
    """Return a threshold ``cut`` such that roughly ``keep_fraction`` values are >= cut."""
    if not sorted_values:
        return 0.0
    idx = int((1.0 - keep_fraction) * (len(sorted_values) - 1))
    return sorted_values[max(0, min(len(sorted_values) - 1, idx))]


def _inject_nulls(rng: random.Random, values: list[Any], null_fraction: float) -> list[Any]:
    if null_fraction <= 0:
        return values
    n_null = round(len(values) * null_fraction)
    for p in rng.sample(range(len(values)), n_null):
        values[p] = None
    return values


def build_scenario(
    seed: int = 0,
    *,
    n_rows: int = 2048,
    blocks_per_column: int = 8,
    cheap_score_selectivity: float = 0.45,
    active_probability: float = 0.85,
    slow_selectivity: float = 0.6,
    null_fraction: float = 0.06,
    time_span_ms: float = 120.0,
    straggler_ms: float = 220.0,
    out_of_order: bool = True,
    cheap_id_range: tuple[int, int] | None = None,
) -> Scenario:
    """Build one deterministic workload.  All times are in virtual milliseconds.

    ``cheap_id_range=(lo, hi)`` adds a cheap ``id >= lo AND id < hi`` range
    predicate, which models cheap-column partition pruning: slow blocks whose
    row ranges lie outside the range contain no survivors and are never read.
    """
    rng = random.Random(seed)

    # ------------------------------------------------------------- cheap cols
    id_values = list(range(n_rows))
    score_values = [rng.randint(0, 100) for _ in range(n_rows)]
    _inject_nulls(rng, score_values, null_fraction)
    score_nonnull = sorted(v for v in score_values if v is not None)
    score_cut = _quantile_cut(score_nonnull, cheap_score_selectivity)

    active_values = [1 if rng.random() < active_probability else 0 for _ in range(n_rows)]

    cheap_columns = {
        "id": Column.from_values("id", id_values, dtype="int64"),
        "c_score": Column.from_values("c_score", score_values, dtype="int64"),
        "c_active": Column.from_values("c_active", active_values, dtype="int64"),
    }
    cheap_children: list[Predicate] = [
        ColCmp("c_score", ">=", int(score_cut)),
        ColCmp("c_active", "==", 1),
    ]
    if cheap_id_range is not None:
        lo, hi = cheap_id_range
        cheap_children = [
            ColCmp("id", ">=", int(lo)),
            ColCmp("id", "<", int(hi)),
            *cheap_children,
        ]
    cheap_predicate = All(cheap_children)

    # -------------------------------------------------------------- slow cols
    latency_values = [round(rng.uniform(10.0, 100.0), 2) for _ in range(n_rows)]
    _inject_nulls(rng, latency_values, null_fraction)
    latency_nonnull = sorted(v for v in latency_values if v is not None)
    latency_cut = _quantile_cut(latency_nonnull, slow_selectivity)

    tag_choices = ["alpha", "beta", "gamma", "delta"]
    tag_weights = [0.40, 0.30, 0.20, 0.10]
    tag_values = [rng.choices(tag_choices, weights=tag_weights, k=1)[0] for _ in range(n_rows)]
    _inject_nulls(rng, tag_values, null_fraction)

    slow_full_columns = {
        "s_latency": Column.from_values("s_latency", latency_values, dtype="float64"),
        "s_tag": Column.from_values("s_tag", tag_values, dtype="string"),
    }
    slow_predicate = ColCmp("s_latency", ">=", round(float(latency_cut), 2))
    project = ["id", "c_score", "c_active", "s_latency", "s_tag"]

    # ------------------------------------------------------- positioned blocks
    boundaries = [round(i * n_rows / blocks_per_column) for i in range(blocks_per_column + 1)]
    slow_blocks: list[Block] = []
    schedule_info: dict[str, list[dict[str, Any]]] = {}
    for col_name, full in slow_full_columns.items():
        perm = list(range(blocks_per_column))
        if out_of_order:
            rng.shuffle(perm)
        step = time_span_ms / max(1, blocks_per_column)
        col_schedule: list[dict[str, Any]] = []
        for k in range(blocks_per_column):
            off, end = boundaries[k], boundaries[k + 1]
            sub = full.gather(range(off, end))
            rank = perm[k]
            arrival = 4.0 + rank * step + rng.uniform(0.0, step * 0.6)
            block = Block(
                column=col_name,
                row_offset=off,
                values=list(sub.values),
                dtype=sub.dtype,
                valid=sub.valid.copy(),
                arrival_at=round(arrival, 3),
                seq=0,
            )
            slow_blocks.append(block)
            col_schedule.append(
                {"block_index": k, "offset": off, "end": end, "arrival_at": block.arrival_at}
            )
        schedule_info[col_name] = col_schedule

    # One straggler block per scenario: a single slow range dominates tail.
    straggler_col = rng.choice(list(slow_full_columns.keys()))
    straggler_k = rng.randrange(blocks_per_column)
    for b in slow_blocks:
        if b.column == straggler_col and b.row_offset == boundaries[straggler_k]:
            b.arrival_at = round(b.arrival_at + straggler_ms, 3)
            break

    # Send order = shuffled block list; seq is the tie-break / send sequence.
    rng.shuffle(slow_blocks)
    for seq, b in enumerate(slow_blocks):
        b.seq = seq

    # ----------------------------------------------------------------- oracle
    all_cols: dict[str, Column] = {**cheap_columns, **slow_full_columns}
    cheap_sel = cheap_predicate.select(all_cols, n_rows)
    slow_codes = slow_predicate.tristate(all_cols, n_rows)
    expected_positions = tuple(
        p for p in cheap_sel.positions if slow_codes[p] == 1  # TRUE
    )
    expected_rows = [
        {name: all_cols[name].get(p) for name in project} for p in expected_positions
    ]

    params = {
        "seed": seed,
        "n_rows": n_rows,
        "blocks_per_column": blocks_per_column,
        "cheap_score_selectivity": cheap_score_selectivity,
        "active_probability": active_probability,
        "slow_selectivity": slow_selectivity,
        "null_fraction": null_fraction,
        "time_span_ms": time_span_ms,
        "straggler_ms": straggler_ms,
        "out_of_order": out_of_order,
        "cheap_id_range": cheap_id_range,
        "score_cut": int(score_cut),
        "latency_cut": round(float(latency_cut), 2),
        "straggler": {"column": straggler_col, "block_index": straggler_k},
    }

    return Scenario(
        seed=seed,
        n_rows=n_rows,
        cheap_columns=cheap_columns,
        slow_full_columns=slow_full_columns,
        slow_blocks=slow_blocks,
        slow_names=list(slow_full_columns.keys()),
        cheap_predicate=cheap_predicate,
        slow_predicate=slow_predicate,
        project=project,
        expected_positions=expected_positions,
        expected_rows=expected_rows,
        params=params,
    )


def run_scenario(
    scenario: Scenario,
    mode: str | Mode = Mode.SEGMENTED,
    *,
    max_rows: int = 256,
    budget_limit: int | None = None,
    cancel_after_batches: int | None = None,
    cancel_token: CancelToken | None = None,
    size_schedule: Sequence[int] | None = None,
) -> RunOutcome:
    """Run one scenario through the operator with a downstream driver.

    ``size_schedule[i]`` (clamped to its last entry) gives the ``max_rows``
    for pull call ``i`` — used to model downstream batch-size compression.
    ``cancel_after_batches`` fires a shared cancel token after N batches.
    """
    token = cancel_token if cancel_token is not None else CancelToken()
    budget = (
        MemoryBudget(budget_limit, name="scenario-budget")
        if budget_limit is not None
        else MemoryBudget.unlimited()
    )
    source = ScriptedColumnSource(
        scenario.n_rows, scenario.cheap_columns, scenario.slow_blocks, scenario.slow_names
    )
    cfg = OperatorConfig(
        mode=Mode(mode) if isinstance(mode, str) else mode,
        cheap_predicate=scenario.cheap_predicate,
        slow_predicate=scenario.slow_predicate,
        project=scenario.project,
        default_batch_size=max_rows,
    )
    op = LateFilterOperator(source, cfg, budget=budget, cancel=token)

    batches: list[OutputBatch] = []
    error: BaseException | None = None
    cancelled = False
    budget_failed = False
    pull_calls = 0
    try:
        while True:
            if size_schedule is not None:
                cap = size_schedule[min(pull_calls, len(size_schedule) - 1)]
            else:
                cap = max_rows
            pull_calls += 1
            batch = op.pull(cap)
            if batch is None:
                break
            batches.append(batch)
            if cancel_after_batches is not None and len(batches) >= cancel_after_batches:
                if not token.cancelled:
                    token.cancel(f"downstream cancelled after {len(batches)} batches")
    except OperationCancelled as exc:
        error = exc
        cancelled = True
    except BudgetExceeded as exc:
        error = exc
        budget_failed = True
    finally:
        op.close()

    return RunOutcome(
        mode=cfg.mode.value,
        batches=batches,
        stats=op.stats,
        error=error,
        cancelled=cancelled,
        budget_failed=budget_failed,
        budget_snapshot=budget.snapshot(),
        read_log=list(op.read_log),
    )


def check_matches_oracle(outcome: RunOutcome, scenario: Scenario) -> list[str]:
    """Return a list of correctness problems (empty == exact match)."""
    problems: list[str] = []
    if outcome.error is not None and not outcome.cancelled:
        problems.append(f"run ended with error: {outcome.error!r}")

    positions = outcome.positions
    if positions != scenario.expected_positions:
        if len(positions) != len(scenario.expected_positions):
            problems.append(
                f"position count {len(positions)} != oracle {len(scenario.expected_positions)}"
            )
        else:
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(positions, scenario.expected_positions)) if a != b),
                None,
            )
            problems.append(f"position order/content mismatch at index {first_diff}")

    rows = outcome.rows()
    if rows != scenario.expected_rows:
        for i, (got, want) in enumerate(zip(rows, scenario.expected_rows)):
            if got != want:
                problems.append(f"row {i} mismatch: got {got!r} want {want!r}")
                break
        if len(rows) != len(scenario.expected_rows):
            problems.append(f"row count {len(rows)} != oracle {len(scenario.expected_rows)}")

    # Per-batch ordering invariant.
    for b in outcome.batches:
        if any(b.positions[i] >= b.positions[i + 1] for i in range(b.nrows - 1)):
            problems.append(f"batch {b.batch_seq} is not strictly ordered")
    return problems
