"""Tests for memory budgets, cancellation and downstream batch compression."""

import unittest

from vecbatch.budget import (
    BudgetExceeded,
    CancelToken,
    MemoryBudget,
    OperationCancelled,
)
from vecbatch.operator import LateFilterOperator, Mode, OperatorConfig
from vecbatch.scenario import build_scenario, run_scenario
from vecbatch.source import ScriptedColumnSource

from . import _fixtures as fx


class TestMemoryBudgetPrimitives(unittest.TestCase):
    def test_charge_release_and_peak(self):
        b = MemoryBudget(100)
        b.charge(40, "a")
        b.charge(30, "b")
        self.assertEqual(b.used, 70)
        self.assertEqual(b.peak, 70)
        b.release(20)
        self.assertEqual(b.used, 50)
        self.assertEqual(b.peak, 70)

    def test_exceeded_raises_and_does_not_charge(self):
        b = MemoryBudget(100)
        b.charge(80)
        with self.assertRaises(BudgetExceeded) as ctx:
            b.charge(30, "too-big")
        self.assertEqual(b.used, 80)
        self.assertEqual(ctx.exception.available, 20)
        self.assertEqual(b.denied, 1)

    def test_release_clamps_at_zero(self):
        b = MemoryBudget(10)
        b.charge(5)
        b.release(99)
        self.assertEqual(b.used, 0)


class TestBudgetWiring(unittest.TestCase):
    def _peaks(self, blocks):
        seg = run_scenario_like(blocks, "segmented")
        bar = run_scenario_like(blocks, "barrier")
        return seg, bar

    def test_peaks_reflect_mode_working_set(self):
        seg = run_scenario_like(fx.staged_blocks(), "segmented")
        bar = run_scenario_like(fx.staged_blocks(), "barrier")
        self.assertIsNone(seg.error)
        self.assertIsNone(bar.error)
        seg_peak = seg.budget_snapshot["peak_bytes"]
        bar_peak = bar.budget_snapshot["peak_bytes"]
        # Barrier holds every slow block plus the full result at once;
        # segmented releases consumed blocks and only buffers one segment.
        self.assertGreater(bar_peak, seg_peak)
        # All reservations are returned after close in both modes.
        self.assertEqual(seg.budget_snapshot["used_bytes"], 0)
        self.assertEqual(bar.budget_snapshot["used_bytes"], 0)

    def test_tight_budget_kills_barrier_but_segmented_survives(self):
        seg_unlimited = run_scenario_like(fx.staged_blocks(), "segmented")
        bar_unlimited = run_scenario_like(fx.staged_blocks(), "barrier")
        seg_peak = seg_unlimited.budget_snapshot["peak_bytes"]
        bar_peak = bar_unlimited.budget_snapshot["peak_bytes"]
        limit = (seg_peak + bar_peak) // 2
        self.assertGreater(limit, seg_peak)
        self.assertLess(limit, bar_peak)

        seg = run_scenario_like(fx.staged_blocks(), "segmented", budget_limit=limit)
        bar = run_scenario_like(fx.staged_blocks(), "barrier", budget_limit=limit)

        self.assertIsNone(seg.error, msg=repr(seg.error))
        # Verify segmented content directly against the fixture expectation.
        self.assertEqual(seg.positions, fx.EXPECTED_POSITIONS)
        self.assertTrue(bar.budget_failed)
        self.assertIsInstance(bar.error, BudgetExceeded)
        # Budget counter is clean after the failed run is closed.
        self.assertEqual(bar.budget_snapshot["used_bytes"], 0)

    def test_one_byte_budget_denies_every_block(self):
        for mode in ("segmented", "barrier"):
            out = run_scenario_like(fx.shuffled_blocks(), mode, budget_limit=1)
            self.assertTrue(out.budget_failed, mode)
            self.assertIsInstance(out.error, BudgetExceeded, mode)
            self.assertEqual(out.budget_snapshot["used_bytes"], 0, mode)

    def test_budget_records_block_payload_accounting(self):
        out = run_scenario_like(fx.shuffled_blocks(), "segmented")
        st = out.stats
        expected_used = sum(b.logical_bytes() for b in fx.shuffled_blocks()
                           if b.column == "s" and not (b.row_offset == 0 and b.end == 4))
        # Two used blocks (B [4,7), C [7,10)).
        self.assertEqual(st.slow_bytes_used, expected_used)
        self.assertGreater(st.slow_bytes_received, st.slow_bytes_used)
        self.assertGreater(st.slow_bytes_skipped, 0)


class TestCancellation(unittest.TestCase):
    def test_cancel_before_start_yields_nothing_and_releases(self):
        token = CancelToken()
        token.cancel("preempted")
        out = run_scenario_like(fx.staged_blocks(), "segmented", token=token)
        self.assertTrue(out.cancelled)
        self.assertIsInstance(out.error, OperationCancelled)
        self.assertEqual(out.batches, [])
        self.assertEqual(out.budget_snapshot["used_bytes"], 0)

    def test_cancel_after_first_segment_segmented_keeps_early_output(self):
        token = CancelToken()
        out = run_scenario_like(
            fx.staged_blocks(), "segmented", token=token, cancel_after=1
        )
        self.assertTrue(out.cancelled)
        self.assertEqual(len(out.batches), 1)
        self.assertEqual(out.batches[0].positions, (4, 5))
        # First segment was delivered at the early t=2 readiness time.
        self.assertAlmostEqual(out.batches[0].emitted_at, 2.0, places=6)
        self.assertEqual(out.budget_snapshot["used_bytes"], 0)

    def test_cancel_after_first_batch_barrier_paid_full_wait(self):
        token = CancelToken()
        out = run_scenario_like(
            fx.staged_blocks(), "barrier", token=token, cancel_after=1, max_rows=100
        )
        self.assertTrue(out.cancelled)
        self.assertEqual(len(out.batches), 1)
        # Barrier's single chunk contains the whole result and was emitted
        # only at the straggler time t=8.
        self.assertEqual(out.batches[0].positions, fx.EXPECTED_POSITIONS)
        self.assertAlmostEqual(out.batches[0].emitted_at, 8.0, places=6)

    def test_cancel_checked_mid_pump_via_source_hook(self):
        token = CancelToken()
        source = fx.make_source(fx.staged_blocks())

        original_poll = source.poll_due

        def poll_and_cancel(now):
            due = original_poll(now)
            if any(b.row_offset == 7 for b in due):  # straggler C delivered
                token.cancel("cancel while waiting on tail block")
            return due

        source.poll_due = poll_and_cancel  # type: ignore[method-assign]
        cfg = OperatorConfig(
            mode=Mode.SEGMENTED,
            cheap_predicate=fx.cheap_predicate(),
            slow_predicate=fx.slow_predicate(),
            project=fx.project(),
        )
        op = LateFilterOperator(source, cfg, cancel=token)
        with self.assertRaises(OperationCancelled):
            while True:
                batch = op.pull(100)
                if batch is None:
                    break
        op.close()
        self.assertTrue(op.stats.cancelled)
        self.assertEqual(op.budget.used, 0)

    def test_stream_generator_propagates_cancel(self):
        token = CancelToken()
        source = fx.make_source(fx.staged_blocks())
        cfg = OperatorConfig(
            mode=Mode.SEGMENTED,
            cheap_predicate=fx.cheap_predicate(),
            slow_predicate=fx.slow_predicate(),
            project=fx.project(),
        )
        op = LateFilterOperator(source, cfg, cancel=token)
        gen = op.stream(100)
        first = next(gen)
        self.assertEqual(first.positions, (4, 5))
        token.cancel()
        with self.assertRaises(OperationCancelled):
            next(gen)
        gen.close()  # ensure generator cleanup is safe


class TestBatchCompression(unittest.TestCase):
    def test_shrinking_size_schedule_respected_and_complete(self):
        sc = build_scenario(seed=11, n_rows=400, blocks_per_column=4)
        schedule = [64, 32, 16, 8, 4, 2, 1]
        out = run_scenario(sc, "segmented", size_schedule=schedule)
        self.assertIsNone(out.error, repr(out.error))
        # Each returned batch obeys the cap active at that pull call.
        for i, b in enumerate(out.batches):
            cap = schedule[min(i, len(schedule) - 1)]
            self.assertLessEqual(b.nrows, cap, f"batch {i} has {b.nrows} > cap {cap}")
        from vecbatch import check_matches_oracle

        self.assertEqual(check_matches_oracle(out, sc), [])

    def test_shrink_does_not_duplicate_or_lose_rows(self):
        sc = build_scenario(seed=12, n_rows=300, blocks_per_column=5)
        out = run_scenario(sc, "barrier", size_schedule=[100, 50, 25, 10, 1])
        from vecbatch import check_matches_oracle

        self.assertEqual(check_matches_oracle(out, sc), [])


# ---------------------------------------------------------------------------
# Small harness adapter for the hand-built fixture (mirrors run_scenario but
# accepts the fixture's explicit block list).
# ---------------------------------------------------------------------------
def run_scenario_like(blocks, mode, *, max_rows=100, budget_limit=None,
                      token=None, cancel_after=None):
    budget = MemoryBudget(budget_limit) if budget_limit is not None else MemoryBudget.unlimited()
    tok = token if token is not None else CancelToken()
    source = ScriptedColumnSource(fx.N, fx.cheap_columns(), blocks, ["s"])
    cfg = OperatorConfig(
        mode=Mode(mode),
        cheap_predicate=fx.cheap_predicate(),
        slow_predicate=fx.slow_predicate(),
        project=fx.project(),
        default_batch_size=max_rows,
    )
    op = LateFilterOperator(source, cfg, budget=budget, cancel=tok)
    batches = []
    error = None
    cancelled = False
    budget_failed = False
    try:
        while True:
            b = op.pull(max_rows)
            if b is None:
                break
            batches.append(b)
            if cancel_after is not None and len(batches) >= cancel_after and not tok.cancelled:
                tok.cancel(f"after {len(batches)} batches")
    except OperationCancelled as exc:
        error = exc
        cancelled = True
    except BudgetExceeded as exc:
        error = exc
        budget_failed = True
    finally:
        op.close()

    from vecbatch.scenario import RunOutcome

    return RunOutcome(
        mode=mode,
        batches=batches,
        stats=op.stats,
        error=error,
        cancelled=cancelled,
        budget_failed=budget_failed,
        budget_snapshot=budget.snapshot(),
        read_log=list(op.read_log),
    )


if __name__ == "__main__":
    unittest.main()
