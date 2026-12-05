#!/usr/bin/env python3
"""Paired benchmark: whole-batch barrier vs segmented output delivery.

For every seeded workload the script:
  1. runs BOTH modes against the same scenario and checks every output row
     against the independent oracle (content + global order);
  2. collects payload (rows, bytes, batch count/framing, slow-column bytes,
     budget peak), ordering invariants and virtual-time tail latency;
  3. runs downstream batch-size compression and cancellation experiments;
  4. runs a memory-budget sweep and a cheap-range block-pruning workload;
  5. writes ``results.json``, ``summary.md`` and ``latency_timeline.svg``
     next to this script.

Time units in the simulation are virtual milliseconds driven by the scripted
block arrival schedule; ``wall_seconds`` additionally measures engine CPU
time.  Run:  python3 benchmark/run_comparison.py
"""

from __future__ import annotations

import html
import json
import os
import sys
import time
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from vecbatch import Scenario, build_scenario, check_matches_oracle, run_scenario  # noqa: E402
from vecbatch.budget import CancelToken, MemoryBudget, OperationCancelled  # noqa: E402
from vecbatch.metrics import summarize  # noqa: E402
from vecbatch.operator import LateFilterOperator, Mode, OperatorConfig  # noqa: E402
from vecbatch.source import Clock, ScriptedColumnSource  # noqa: E402

SEED_COUNT = 16
BASE_PARAMS = dict(n_rows=4096, blocks_per_column=8, null_fraction=0.06)
MAX_ROWS = 256

# Validated dataviz categorical pair (light surface #fcfcfb); palette
# validator: ALL CHECKS PASS (CVD dE 24.7, normal dE 33.6, contrast >= 3:1).
C_BARRIER = "#2a78d6"   # slot 1 blue
C_SEGMENTED = "#eb6834"  # slot 2 orange
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"


# ---------------------------------------------------------------------------
# Running + recording
# ---------------------------------------------------------------------------
def run_record(scenario, mode, **kwargs):
    wall_start = time.perf_counter()
    out = run_scenario(scenario, mode, max_rows=MAX_ROWS, **kwargs)
    wall = time.perf_counter() - wall_start
    problems = check_matches_oracle(out, scenario)
    st = out.stats
    rec = {
        "mode": mode,
        "seed": scenario.seed,
        "correct": not problems,
        "problems": problems,
        "error": repr(out.error) if out.error is not None else None,
        "cancelled": out.cancelled,
        "budget_failed": out.budget_failed,
        "n_input": st.n_rows,
        "n_cheap_survivors": st.n_cheap_survivors,
        "n_output_rows": st.n_output_rows,
        "n_batches": st.n_output_batches,
        "batch_sizes": [b.nrows for b in out.batches],
        "output_logical_bytes": st.output_logical_bytes,
        "output_wire_bytes": st.output_wire_bytes,
        "framing_bytes": st.output_wire_bytes - st.output_logical_bytes,
        "blocks_received": st.blocks_received,
        "blocks_used": st.blocks_used,
        "blocks_skipped": st.blocks_skipped,
        "slow_offered_bytes": sum(b.logical_bytes() for b in scenario.slow_blocks),
        "slow_used_bytes": st.slow_bytes_used,
        "slow_skipped_bytes": st.slow_bytes_skipped,
        "slow_field_read_bytes": st.slow_field_read_bytes,
        "slow_full_column_bytes": sum(
            c.logical_bytes() for c in scenario.slow_full_columns.values()
        ),
        "budget_peak_bytes": out.budget_snapshot.get("peak_bytes"),
        "budget_used_after_close": out.budget_snapshot.get("used_bytes"),
        "first_output_ms": st.first_output_at,
        "last_batch_ms": st.batch_emitted_at[-1] if st.batch_emitted_at else None,
        "batch_emit_ms": list(st.batch_emitted_at),
        "row_latency_ms": list(st.row_emit_latency),
        "wall_seconds": st.wall_seconds or wall,
        "positions": list(out.positions),
        "rows": out.rows(),
        # kept for the chart / cancel experiment
        "_out": out,
    }
    return rec


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else 0.0


class CancelAtClock(Clock):
    """Virtual clock that fires the shared cancel token once time crosses."""

    def __init__(self, token: CancelToken, cancel_at_ms: float) -> None:
        super().__init__(0.0)
        self._token = token
        self._cancel_at = float(cancel_at_ms)

    def advance_to(self, t: float) -> None:
        super().advance_to(t)
        if t >= self._cancel_at and not self._token.cancelled:
            self._token.cancel(
                f"downstream cancellation at simulated t={t:.0f} ms "
                f"(threshold {self._cancel_at:.0f} ms)"
            )


def run_cancel_at(scenario, mode: str, cancel_at_ms: float = 150.0,
                  max_rows: int = 256) -> dict:
    """Drive one mode with a cancel fired at a virtual-time threshold.

    The threshold sits after all ordinary block arrivals (~120 ms) but before
    the injected straggler (~224 ms+), so segmented has already emitted ordered
    prefixes while barrier has emitted nothing.
    """
    token = CancelToken()
    clock = CancelAtClock(token, cancel_at_ms)
    budget = MemoryBudget.unlimited(name="cancel-budget")
    source = ScriptedColumnSource(
        scenario.n_rows, scenario.cheap_columns, scenario.slow_blocks, scenario.slow_names
    )
    cfg = OperatorConfig(
        mode=Mode(mode),
        cheap_predicate=scenario.cheap_predicate,
        slow_predicate=scenario.slow_predicate,
        project=scenario.project,
        default_batch_size=max_rows,
    )
    op = LateFilterOperator(source, cfg, budget=budget, cancel=token, clock=clock)
    batches = []
    cancelled = False
    try:
        while True:
            batch = op.pull(max_rows)
            if batch is None:
                break
            batches.append(batch)
    except OperationCancelled:
        cancelled = True
    finally:
        op.close()

    positions = tuple(p for b in batches for p in b.positions)
    # Whatever was handed out before cancellation must be an exact ordered
    # prefix of the oracle result (no reordering / gap-skipping under cancel).
    prefix_ok = positions == scenario.expected_positions[: len(positions)]
    snap = budget.snapshot()
    return {
        "mode": mode,
        "cancel_at_ms": cancel_at_ms,
        "clock_at_cancel_ms": round(clock.now(), 2),
        "last_block_ms": max(b.arrival_at for b in scenario.slow_blocks),
        "n_batches": len(batches),
        "n_rows": sum(b.nrows for b in batches),
        "emit_times": [round(b.emitted_at, 2) for b in batches],
        "cancelled": cancelled,
        "prefix_order_ok": prefix_ok,
        "budget_used_after_close": snap["used_bytes"],
        "budget_peak": snap["peak_bytes"],
    }


def build_cancel_scenario() -> Scenario:
    """Seed-0 workload with a *controlled* cancellation timeline.

    The generated straggler is normalised back into the ordinary arrival band
    and the LAST row-range block of ``s_tag`` is delayed to 260 ms.  Because
    ordered emission cannot skip a coverage gap, both modes can only finish
    the prefix ``[0, n - n/K)`` before the cancel threshold (150 ms):
    segmented has already shipped that prefix; barrier waits for the delayed
    final-range block (and everything after it) and ships nothing.
    """
    sc = build_scenario(seed=0, n_rows=2048, blocks_per_column=8)
    k_blocks = sc.params["blocks_per_column"]
    last_offset = sc.n_rows - sc.n_rows // k_blocks
    delayed = next(
        b for b in sc.slow_blocks
        if b.column == "s_tag" and b.row_offset == last_offset
    )
    for b in sc.slow_blocks:
        if b is not delayed and b.arrival_at > 200.0:
            # Undo the generator's +straggler_ms injection.
            b.arrival_at = round(b.arrival_at - sc.params["straggler_ms"], 3)
    delayed.arrival_at = 260.0
    return sc


def aggregate(records):
    row_pool: list[float] = []
    batch_pool: list[float] = []
    batch_sizes: list[int] = []
    for r in records:
        row_pool.extend(r["row_latency_ms"])
        batch_pool.extend(r["batch_emit_ms"])
        batch_sizes.extend(r["batch_sizes"])
    scalar_keys = [
        "n_output_rows", "n_batches", "output_logical_bytes", "output_wire_bytes",
        "framing_bytes", "slow_offered_bytes", "slow_used_bytes",
        "slow_skipped_bytes", "slow_field_read_bytes", "slow_full_column_bytes",
        "budget_peak_bytes", "first_output_ms", "last_batch_ms", "wall_seconds",
        "n_cheap_survivors", "blocks_used", "blocks_skipped",
    ]
    agg = {k: mean_or_none([r[k] for r in records]) for k in scalar_keys}
    agg["row_latency_percentiles_ms"] = summarize(row_pool)
    agg["batch_latency_percentiles_ms"] = summarize(batch_pool)
    agg["batch_size"] = summarize([float(x) for x in batch_sizes])
    agg["n_runs"] = len(records)
    agg["all_correct"] = all(r["correct"] for r in records)
    return agg


def kb(nbytes):
    return nbytes / 1024.0


def fmt_ms(x):
    return f"{x:.1f}"


def fmt_kb(x):
    return f"{kb(x):,.1f}"


# ---------------------------------------------------------------------------
# SVG timeline chart (cumulative delivered rows vs virtual time)
# ---------------------------------------------------------------------------
def _svg_text(x, y, text, *, size=13, fill=INK_SECONDARY, anchor="start",
              weight="400", family="system-ui, -apple-system, 'Segoe UI', sans-serif"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
        f'{html.escape(str(text))}</text>'
    )


def _estimate_text_width(text: str, font_size: float, mono: bool = False) -> float:
    """Conservative advance-width estimate for the audit (no font engine)."""
    factor = 0.60 if mono else 0.58
    return sum(font_size * (0.62 if ch.isupper() or ch in "—·" else factor)
               for ch in text)


def _audit_svg_geometry(svg_text: str, W: int, H: int) -> None:
    """Fail loudly if any text box escapes the canvas (we cannot rasterise here).

    Understands the ``translate(...)`` transforms used to group the legend and
    skips the rotated y-axis title (its box is a vertical strip by design).
    """
    import re
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg_text)
    svg_ns = "{http://www.w3.org/2000/svg}"
    problems = []

    def walk(elem, dx: float, dy: float):
        tag = elem.tag.replace(svg_ns, "")
        t_dx = t_dy = 0.0
        transform = elem.get("transform", "")
        mt = re.search(r"translate\(\s*([-\d.]+)[ ,]+([-\d.]+)\s*\)", transform)
        if mt:
            t_dx, t_dy = float(mt.group(1)), float(mt.group(2))
        ndx, ndy = dx + t_dx, dy + t_dy

        if tag == "text":
            if "rotate(" in transform:
                return  # rotated axis title: vertical strip, checked by construction
            content = "".join(elem.itertext())
            size = float(elem.get("font-size", "12"))
            x = float(elem.get("x", "0")) + ndx
            y = float(elem.get("y", "0")) + ndy
            anchor = elem.get("text-anchor", "start")
            mono = "monospace" in (elem.get("font-family", "") or "")
            width = _estimate_text_width(content, size, mono)
            if anchor == "end":
                x0, x1 = x - width, x
            elif anchor == "middle":
                x0, x1 = x - width / 2, x + width / 2
            else:
                x0, x1 = x, x + width
            if x0 < -2 or x1 > W + 2 or y - size < -2 or y + size * 0.35 > H + 2:
                problems.append(
                    f"text out of canvas: {content!r} box x[{x0:.0f},{x1:.0f}] "
                    f"baseline y={y:.0f}"
                )
        for child in elem:
            walk(child, ndx, ndy)

    walk(root, 0.0, 0.0)
    if problems:
        raise AssertionError("SVG geometry audit failed:\n  " + "\n  ".join(problems))


def write_timeline_svg(path, seg_rec, bar_rec, scenario):
    W, H = 960, 470
    ml, mr, mt, mb = 72, 210, 64, 64
    px0, px1 = ml, W - mr
    py0, py1 = mt, H - mb
    plot_w, plot_h = px1 - px0, py1 - py0

    t_max = max(
        max(seg_rec["batch_emit_ms"] or [0]),
        max(bar_rec["batch_emit_ms"] or [0]),
        max(b.arrival_at for b in scenario.slow_blocks),
    )
    t_max = max(t_max * 1.08, 10.0)
    # Nice x ceiling (steps of 50 ms).
    import math
    x_ceiling = math.ceil(t_max / 50.0) * 50.0
    n_rows = max(seg_rec["n_output_rows"], bar_rec["n_output_rows"], 1)
    y_ceiling = math.ceil(n_rows * 1.08 / 100.0) * 100

    def X(t):
        return px0 + (t / x_ceiling) * plot_w

    def Y(cum):
        return py1 - (cum / y_ceiling) * plot_h

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="Cumulative output rows versus simulated time for barrier '
        f'and segmented delivery on seed {scenario.seed}.">'
    )
    parts.append(
        f'<title>Delivery timeline: barrier vs segmented (seed {scenario.seed})</title>'
        f'<desc>Step lines show cumulative delivered rows over virtual milliseconds. '
        f'Barrier delivers all chunks only after the slowest block; segmented '
        f'delivers ordered segments as blocks arrive.</desc>'
    )
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{SURFACE}"/>')

    # Title + subtitle.
    parts.append(_svg_text(ml, 30,
                           "Output delivery timeline — cumulative rows vs simulated time",
                           size=17, fill=INK_PRIMARY, weight="650"))
    parts.append(_svg_text(ml, 50,
                           f"seed {scenario.seed} · n={scenario.n_rows} · "
                           f"{len(scenario.slow_names)} slow columns × "
                           f"{scenario.params['blocks_per_column']} blocks · max batch {MAX_ROWS}",
                           size=12, fill=INK_MUTED))

    # Grid + y ticks (5 horizontal divisions).
    y_ticks = 5
    for i in range(y_ticks + 1):
        val = y_ceiling * i / y_ticks
        y = Y(val)
        parts.append(
            f'<line x1="{px0}" y1="{y:.1f}" x2="{px1}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_svg_text(px0 - 10, y + 4, f"{int(round(val))}", size=11,
                               fill=INK_MUTED, anchor="end",
                               family="ui-monospace, SFMono-Regular, Menlo, monospace"))
    # X ticks (every 50 ms).
    x_step = 50
    for t in range(0, int(x_ceiling) + 1, x_step):
        x = X(t)
        parts.append(
            f'<line x1="{x:.1f}" y1="{py1}" x2="{x:.1f}" y2="{py1 + 5}" '
            f'stroke="{AXIS}" stroke-width="1"/>'
        )
        parts.append(_svg_text(x, py1 + 20, f"{t}", size=11, fill=INK_MUTED,
                               anchor="middle",
                               family="ui-monospace, SFMono-Regular, Menlo, monospace"))
    # Axes.
    parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="{AXIS}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{AXIS}" stroke-width="1.2"/>')
    parts.append(
        f'<text x="20" y="{(py0 + py1) / 2:.0f}" font-family="system-ui, sans-serif" '
        f'font-size="12" fill="{INK_SECONDARY}" text-anchor="middle" '
        f'transform="rotate(-90 20 {(py0 + py1) / 2:.0f})">cumulative output rows</text>'
    )
    parts.append(_svg_text((px0 + px1) / 2, H - 18, "simulated time (ms, scripted slow-block arrivals)",
                           size=12, fill=INK_SECONDARY, anchor="middle"))

    # Straggler / last block arrival annotation.
    t_last_block = max(b.arrival_at for b in scenario.slow_blocks)
    xs = X(t_last_block)
    parts.append(
        f'<line x1="{xs:.1f}" y1="{py0}" x2="{xs:.1f}" y2="{py1}" '
        f'stroke="{INK_MUTED}" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.7"/>'
    )
    parts.append(_svg_text(xs + 6, py0 + 14, f"last slow block {t_last_block:.0f} ms",
                           size=11, fill=INK_MUTED))

    def series_points(rec):
        """Cumulative step points ``(t, cum_rows, batch_index)``."""
        batches = rec["_out"].batches
        pts: list[tuple[float, int, int]] = []
        cum = 0
        for i, b in enumerate(batches):
            cum += b.nrows
            pts.append((b.emitted_at, cum, i))
        return batches, pts

    def append_path(pts, color):
        # Start at (0,0); for each point draw h (if time advanced) then v.
        # Consecutive batches sharing one emission time stack as a pure run.
        d = f"M {X(0):.1f} {Y(0):.1f}"
        prev_t, prev_c = 0.0, 0
        for t, c, _i in pts:
            if t != prev_t:
                d += f" L {X(t):.1f} {Y(prev_c):.1f}"
            d += f" L {X(t):.1f} {Y(c):.1f}"
            prev_t, prev_c = t, c
        parts.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def append_markers(batches, pts, color, label):
        # All markers are drawn AFTER both paths so a later series' line can
        # never cross an earlier series' dot (marks sit on top of marks/lines).
        for t, c, i in pts:
            b = batches[i]
            tip = (f"{label} batch #{i + 1}: {b.nrows} rows "
                   f"(cum {c}) emitted at {t:.1f} ms")
            parts.append(
                f'<circle cx="{X(t):.1f}" cy="{Y(c):.1f}" r="4.5" fill="{color}" '
                f'stroke="{SURFACE}" stroke-width="2"><title>{html.escape(tip)}</title></circle>'
            )

    def endpoint_geom(pts):
        t_end, c_end, _ = pts[-1]
        return {
            "x": X(t_end), "y": Y(c_end), "t_end": t_end, "c_end": c_end,
            "first_t": pts[0][0], "n_batches": len(pts),
        }

    def append_leader(geom, color, name_y):
        mid_y = name_y + 7  # visual center of the two-line label block
        parts.append(
            f'<path d="M {geom["x"]:.1f} {geom["y"]:.1f} '
            f'L {px1 + 6:.1f} {mid_y:.1f}" fill="none" stroke="{color}" '
            f'stroke-width="1.2" opacity="0.55"/>'
        )

    def append_label(name, detail, name_y):
        text_x = px1 + 14
        parts.append(
            f'<text x="{text_x}" y="{name_y:.1f}" font-family="system-ui, sans-serif" '
            f'font-size="13" font-weight="650" fill="{INK_PRIMARY}">{html.escape(name)}</text>'
        )
        parts.append(
            f'<text x="{text_x}" y="{name_y + 16:.1f}" font-family="system-ui, sans-serif" '
            f'font-size="11.5" fill="{INK_SECONDARY}">{html.escape(detail)}</text>'
        )

    bar_batches, bar_pts = series_points(bar_rec)
    seg_batches, seg_pts = series_points(seg_rec)
    bar_geom = endpoint_geom(bar_pts) if bar_pts else None
    seg_geom = endpoint_geom(seg_pts) if seg_pts else None

    # 1) Lines first: barrier (recessive) then segmented.
    if bar_pts:
        append_path(bar_pts, C_BARRIER)
    if seg_pts:
        append_path(seg_pts, C_SEGMENTED)

    # 2) Leader lines from the shared finish point to the margin label slots.
    bar_slot_y = py0 + 30
    seg_slot_y = py0 + 78
    if bar_geom is not None:
        append_leader(bar_geom, C_BARRIER, bar_slot_y)
    if seg_geom is not None:
        append_leader(seg_geom, C_SEGMENTED, seg_slot_y)

    # 3) Markers on top of every line, with native hover tooltips.
    if bar_pts:
        append_markers(bar_batches, bar_pts, C_BARRIER, "Barrier (wait all)")
    if seg_pts:
        append_markers(seg_batches, seg_pts, C_SEGMENTED, "Segmented (stream)")

    # 4) Direct labels in stacked right-margin slots (the two modes share the
    #    same finish point, so labels cannot sit beside the point itself).
    if bar_geom is not None:
        append_label(
            "Barrier — wait all",
            f"{bar_geom['c_end']} rows · first {bar_geom['first_t']:.0f} ms",
            bar_slot_y,
        )
    if seg_geom is not None:
        append_label(
            "Segmented — stream",
            f"{seg_geom['c_end']} rows · first {seg_geom['first_t']:.0f} ms",
            seg_slot_y,
        )

    # Legend (top-right inside plot, above the direct labels column is outside
    # plot; place legend at top-left under subtitle).
    lx, ly = ml + 8, py0 + 18
    parts.append(
        f'<g transform="translate({lx},{ly})">'
        f'<line x1="0" y1="0" x2="26" y2="0" stroke="{C_BARRIER}" stroke-width="2.6"/>'
        f'<circle cx="13" cy="0" r="4" fill="{C_BARRIER}" stroke="{SURFACE}" stroke-width="1.5"/>'
        + _svg_text(34, 4, "Barrier — wait for whole batch", size=12.5, fill=INK_PRIMARY)
        + f'<line x1="0" y1="22" x2="26" y2="22" stroke="{C_SEGMENTED}" stroke-width="2.6"/>'
        f'<circle cx="13" cy="22" r="4" fill="{C_SEGMENTED}" stroke="{SURFACE}" stroke-width="1.5"/>'
        + _svg_text(34, 26, "Segmented — emit ordered segments", size=12.5, fill=INK_PRIMARY)
        + "</g>"
    )

    parts.append("</svg>")
    svg_text = "\n".join(parts)
    _audit_svg_geometry(svg_text, W, H)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg_text)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def build_markdown(report):
    m = report["main"]
    ab, asg = m["barrier"], m["segmented"]
    lines: list[str] = []
    lines.append("# VecBatch operator — barrier vs segmented delivery comparison")
    lines.append("")
    lines.append(
        f"Generated by `benchmark/run_comparison.py` · {SEED_COUNT} seeded workloads "
        f"(n={BASE_PARAMS['n_rows']} rows, {BASE_PARAMS['blocks_per_column']} blocks per slow "
        f"column, null fraction {BASE_PARAMS['null_fraction']}, max downstream batch "
        f"{MAX_ROWS}). Time is virtual milliseconds from the scripted arrival schedule "
        f"(one straggler block per scenario, +{report['params']['straggler_ms']:.0f} ms). "
        f"Every run is checked against an independent full-column oracle; "
        f"**all {SEED_COUNT * 2} runs match exactly** and the two modes agree row-for-row "
        f"and position-for-position."
    )
    lines.append("")
    lines.append("## 1. Payload")
    lines.append("")
    lines.append(md_table(
        ["Metric (mean over seeds)", "Barrier (whole-batch wait)", "Segmented (incremental)", "Read"],
        [
            ["Output rows", f"{ab['n_output_rows']:,.0f}", f"{asg['n_output_rows']:,.0f}", "identical"],
            ["Output batches", f"{ab['n_batches']:.1f}", f"{asg['n_batches']:.1f}", "seg splits at readiness"],
            ["Batch size — median / min / max",
             f"{ab['batch_size']['p50']:.0f} / {ab['batch_size']['min']:.0f} / {ab['batch_size']['max']:.0f}",
             f"{asg['batch_size']['p50']:.0f} / {asg['batch_size']['min']:.0f} / {asg['batch_size']['max']:.0f}",
             "rows/batch"],
            ["Result logical payload", f"{fmt_kb(ab['output_logical_bytes'])} KB",
             f"{fmt_kb(asg['output_logical_bytes'])} KB", "identical"],
            ["Wire payload incl. 64 B/batch framing", f"{fmt_kb(ab['output_wire_bytes'])} KB",
             f"{fmt_kb(asg['output_wire_bytes'])} KB",
             f"+{fmt_kb(asg['framing_bytes'] - ab['framing_bytes'])} KB framing for seg"],
            ["Slow columns offered (all blocks)", f"{fmt_kb(ab['slow_offered_bytes'])} KB",
             f"{fmt_kb(asg['slow_offered_bytes'])} KB", "same schedule"],
            ["Slow block bytes retained (touch survivors)",
             f"{fmt_kb(ab['slow_used_bytes'])} KB", f"{fmt_kb(asg['slow_used_bytes'])} KB",
             "block pruning after cheap filter"],
            ["Slow field-read bytes through reader seam",
             f"{fmt_kb(ab['slow_field_read_bytes'])} KB",
             f"{fmt_kb(asg['slow_field_read_bytes'])} KB", "gathers at survivor positions"],
            ["Operator budget peak (resident bytes)",
             f"{fmt_kb(ab['budget_peak_bytes'])} KB", f"{fmt_kb(asg['budget_peak_bytes'])} KB",
             f"seg peak {asg['budget_peak_bytes'] / ab['budget_peak_bytes'] * 100:.0f}% of barrier"],
            ["Engine CPU wall time", f"{ab['wall_seconds'] * 1000:.1f} ms",
             f"{asg['wall_seconds'] * 1000:.1f} ms", "scheduling overhead only"],
        ],
    ))
    lines.append("")
    lines.append("## 2. Ordering")
    lines.append("")
    lines.append(
        "Concatenated `OutputBatch.positions` are strictly increasing in every run and "
        "equal the oracle's survivor sequence; across modes the position tuples and row "
        "dicts are identical for each seed (verified in the benchmark and in "
        "`tests/test_randomized_equivalence.py`). Out-of-order block arrival is re-ordered "
        "by `(column, row_offset)` in `ColumnAssembler`; segmented emission uses an ordered "
        "frontier so a late low-range block still blocks emission of earlier-prefix rows."
    )
    lines.append("")
    lines.append("## 3. Tail latency (virtual ms, pooled over seeds)")
    lines.append("")
    rbp, rsp = ab["row_latency_percentiles_ms"], asg["row_latency_percentiles_ms"]
    bbp, bsp = ab["batch_latency_percentiles_ms"], asg["batch_latency_percentiles_ms"]
    lines.append(md_table(
        ["Latency metric", "Barrier", "Segmented"],
        [
            ["First output — mean across seeds (ms)", fmt_ms(ab["first_output_ms"]),
             fmt_ms(asg["first_output_ms"])],
            ["Per-row delivery p50 (ms)", fmt_ms(rbp["p50"]), fmt_ms(rsp["p50"])],
            ["Per-row delivery p95 (ms)", fmt_ms(rbp["p95"]), fmt_ms(rsp["p95"])],
            ["Per-row delivery p99 (ms)", fmt_ms(rbp["p99"]), fmt_ms(rsp["p99"])],
            ["Per-row delivery max (ms)", fmt_ms(rbp["max"]), fmt_ms(rsp["max"])],
            ["Per-batch emit p50 (ms)", fmt_ms(bbp["p50"]), fmt_ms(bsp["p50"])],
            ["Per-batch emit p99 (ms)", fmt_ms(bbp["p99"]), fmt_ms(bsp["p99"])],
            ["Last batch emit — mean (ms)", fmt_ms(ab["last_batch_ms"]),
             fmt_ms(asg["last_batch_ms"])],
        ],
    ))
    lines.append("")
    ch = report.get("chart", {})
    lines.append("![Delivery timeline](latency_timeline.svg)")
    lines.append("")
    lines.append(
        f"The timeline above is the selected exemplar (seed {ch.get('seed')}, chosen for "
        f"the richest visible staircase): the barrier line stays at zero rows until the "
        f"final slow block lands at {ch.get('barrier_first_ms', 0):.0f} ms and then stacks "
        f"its {ch.get('barrier_batches')} downstream-sized chunks; the segmented line "
        f"staircase-delivers ordered prefixes starting at "
        f"{ch.get('segmented_first_ms', 0):.0f} ms across {ch.get('segmented_batches')} "
        f"batches, with early steps at "
        f"{', '.join(f'{t:.0f}' for t in ch.get('segmented_emit_ms', [])[:-1])} ms. "
        f"Both modes finish at the same straggler time — segmentation moves the "
        f"*distribution* of delivery latencies left rather than removing the global tail. "
        f"Seed 0 is the complementary edge case: its straggler covers the first row "
        f"range, so even segmented cannot emit a prefix early and the two curves coincide; "
        f"the aggregate table above averages over all 16 seeds including it."
    )
    lines.append("")

    # Shrink experiment
    sh = report["shrink"]
    lines.append("## 4. Downstream batch-size compression")
    lines.append("")
    lines.append(md_table(
        ["Schedule (max_rows per pull)", "Mode", "Runs correct", "Batches (mean)",
         "Max batch rows observed", "First output mean ms"],
        [
            [", ".join(map(str, sh["schedule"])), "segmented",
             f"{sh['segmented']['correct']}/{sh['n_seeds']}",
             f"{sh['segmented']['n_batches']:.1f}",
             f"{sh['segmented']['max_batch']}",
             fmt_ms(sh["segmented"]["first_output_ms"])],
            [", ".join(map(str, sh["schedule"])), "barrier",
             f"{sh['barrier']['correct']}/{sh['n_seeds']}",
             f"{sh['barrier']['n_batches']:.1f}",
             f"{sh['barrier']['max_batch']}",
             fmt_ms(sh["barrier"]["first_output_ms"])],
            [", ".join(map(str, sh["aggressive"])), "segmented",
             f"{sh['aggr_segmented']['correct']}/{sh['aggr_n_seeds']}",
             f"{sh['aggr_segmented']['n_batches']:.1f}",
             f"{sh['aggr_segmented']['max_batch']}",
             fmt_ms(sh["aggr_segmented"]["first_output_ms"])],
            [", ".join(map(str, sh["aggressive"])), "barrier",
             f"{sh['aggr_barrier']['correct']}/{sh['aggr_n_seeds']}",
             f"{sh['aggr_barrier']['n_batches']:.1f}",
             f"{sh['aggr_barrier']['max_batch']}",
             fmt_ms(sh["aggr_barrier"]["first_output_ms"])],
        ],
    ))
    lines.append("")
    lines.append("Every returned batch respects the cap active on that pull call; shrinking "
                 "the cap between pulls only re-slices the carry and never duplicates or "
                 "drops rows (asserted per batch in the script and in tests).")
    lines.append("")

    # Budget sweep
    bs = report["budget_sweep"]
    lines.append("## 5. Memory-budget sweep")
    lines.append("")
    lines.append(
        "For each seed the unlimited-run barrier peak defines the reference working set "
        "`P_bar`; budgets are `f · P_bar`. A run is counted successful only if it "
        "completes and matches the oracle."
    )
    lines.append("")
    rows = []
    for frac in bs["fractions"]:
        cell = bs["by_fraction"][str(frac)]
        rows.append([
            f"{frac:.2f} · P_bar",
            f"{cell['barrier_ok']}/{bs['n_seeds']}",
            f"{cell['segmented_ok']}/{bs['n_seeds']}",
            fmt_kb(cell["barrier_peak_bytes"]),
            fmt_kb(cell["segmented_peak_bytes"]),
        ])
    lines.append(md_table(
        ["Budget limit", "Barrier OK", "Segmented OK", "Barrier peak KB (ok runs)",
         "Segmented peak KB (ok runs)"],
        rows,
    ))
    lines.append("")
    lines.append(
        "Barrier must resident-hold all retained blocks plus the full result at once; "
        "segmented releases each consumed block and hands out segments, so it completes "
        "under budgets that reject the barrier run (the operator raises "
        "`BudgetExceeded` after one flush-and-retry; `close()` returns every reservation)."
    )
    lines.append("")

    # Cancellation
    cx = report["cancel"]
    lines.append(f"## 6. Downstream cancellation (cooperative cancel at t={cx['segmented']['cancel_at_ms']:.0f} ms)")
    lines.append("")
    lines.append(
        f"A dedicated cancel workload places the delayed block (the LAST row-range "
        f"block of one slow column) at {cx['segmented']['last_block_ms']:.0f} ms; the "
        f"clock-wrapped token fires when the clock crosses "
        f"{cx['segmented']['cancel_at_ms']:.0f} ms — after every ordinary block "
        f"(≤ ~120 ms) but before that straggler. The driver keeps pulling until "
        f"`OperationCancelled`."
    )
    lines.append("")
    lines.append(md_table(
        ["Mode", "Batches before cancel", "Rows delivered", "Emission times (ms)",
         "Clock at cancel (ms)", "Ordered prefix OK", "Budget used after close"],
        [
            ["segmented", cx["segmented"]["n_batches"], cx["segmented"]["n_rows"],
             ", ".join(f"{t:.1f}" for t in cx["segmented"]["emit_times"]) or "—",
             f"{cx['segmented']['clock_at_cancel_ms']:.0f}",
             str(cx["segmented"]["prefix_order_ok"]),
             f"{cx['segmented']['budget_used_after_close']} B"],
            ["barrier", cx["barrier"]["n_batches"], cx["barrier"]["n_rows"],
             ", ".join(f"{t:.1f}" for t in cx["barrier"]["emit_times"]) or "—",
             f"{cx['barrier']['clock_at_cancel_ms']:.0f}",
             str(cx["barrier"]["prefix_order_ok"]),
             f"{cx['barrier']['budget_used_after_close']} B"],
        ],
    ))
    lines.append("")
    lines.append(
        "Cancellation is cooperative and polled at every pump step; `pull()` maps the "
        "token failure to `OperationCancelled` and the operator aborts, closing the source "
        "and releasing every block/carry reservation (used bytes return to 0). The "
        "segmented run has already handed over early, ordered prefix segments (with their "
        "budget released on emission) before the cancel lands; the barrier run can only "
        "produce chunks after the full wait, so a cancel in this window discards the entire "
        "wait and delivers zero rows. Any rows delivered before cancel are an exact prefix "
        "of the oracle order."
    )
    lines.append("")

    # Pruning
    pr = report["pruning"]
    lines.append("## 7. Cheap-column range pruning payload")
    lines.append("")
    lines.append(
        f"Workload adds `id in [{pr['range'][0]}, {pr['range'][1]})` to the cheap "
        f"predicate on n={pr['n_rows']} rows with {pr['k']} blocks/column. Only the blocks "
        f"covering that range can contain survivors."
    )
    lines.append("")
    lines.append(md_table(
        ["Quantity", "Value"],
        [
            ["Oracle output rows", f"{pr['expected_rows']:,}"],
            ["Slow blocks offered (2 columns × K)", f"{pr['blocks_offered']}"],
            ["Slow blocks retained/used", f"{pr['blocks_used']}"],
            ["Slow blocks skipped at delivery", f"{pr['blocks_skipped']}"],
            ["Full slow columns payload", f"{fmt_kb(pr['full_bytes'])} KB"],
            ["Retained slow block payload", f"{fmt_kb(pr['used_bytes'])} KB"],
            ["Block-level payload ratio used/offered", f"{pr['used_ratio']:.1%}"],
            ["First output latency segmented / barrier (ms)",
             f"{pr['seg_first']:.1f} / {pr['bar_first']:.1f}"],
            ["Correctness", "both match oracle"],
        ],
    ))
    lines.append("")
    lines.append("## 8. Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 run_tests.py          # 55 unittest cases")
    lines.append("python3 benchmark/run_comparison.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    t_start = time.perf_counter()
    print("== VecBatch paired comparison ==")

    # ---- Experiment 1: main paired matrix --------------------------------
    main_records: dict[str, list[dict]] = {"barrier": [], "segmented": []}
    for seed in range(SEED_COUNT):
        sc = build_scenario(seed=seed, **BASE_PARAMS)
        for mode in ("barrier", "segmented"):
            rec = run_record(sc, mode)
            main_records[mode].append(rec)
            if not rec["correct"]:
                print(f"CORRECTNESS FAILURE seed={seed} mode={mode}: {rec['problems'][:3]}")
                return 2
        # Mode-to-mode agreement on the same scenario.
        seg_r = main_records["segmented"][-1]
        bar_r = main_records["barrier"][-1]
        if seg_r["positions"] != bar_r["positions"] or seg_r["rows"] != bar_r["rows"]:
            print(f"MODE DISAGREEMENT at seed {seed}")
            return 2
    print(f"  correctness: {SEED_COUNT * 2} runs match oracle; modes agree pairwise")

    # Pick the chart exemplar with the richest visible segmented staircase:
    # most DISTINCT early emission times before the barrier completion, then
    # most early batches, then the largest first-output gap.  Seed 0 is the
    # deliberate degenerate case (straggler covers range 0 -> no prefix).
    def chart_score(seed: int):
        seg = main_records["segmented"][seed]
        bar = main_records["barrier"][seed]
        bar_first = bar["first_output_ms"] or 0.0
        early_times = [t for t in seg["batch_emit_ms"] if t < bar_first - 1.0]
        distinct_early = len({round(t, 1) for t in early_times})
        gap = bar_first - (seg["first_output_ms"] or 0.0)
        return (distinct_early, len(early_times), gap)

    chart_seed = max(range(SEED_COUNT), key=chart_score)
    chart_seg_rec = main_records["segmented"][chart_seed]
    chart_bar_rec = main_records["barrier"][chart_seed]
    chart_info = {
        "seed": chart_seed,
        "segmented_first_ms": chart_seg_rec["first_output_ms"],
        "barrier_first_ms": chart_bar_rec["first_output_ms"],
        "segmented_batches": chart_seg_rec["n_batches"],
        "barrier_batches": chart_bar_rec["n_batches"],
        "output_rows": chart_seg_rec["n_output_rows"],
        "segmented_emit_ms": chart_seg_rec["batch_emit_ms"],
    }
    print(f"  chart exemplar: seed {chart_seed} "
          f"(seg first {chart_seg_rec['first_output_ms']:.1f} ms / "
          f"{chart_seg_rec['n_batches']} batches; bar first "
          f"{chart_bar_rec['first_output_ms']:.1f} ms / {chart_bar_rec['n_batches']} batches)")

    main_agg = {mode: aggregate(recs) for mode, recs in main_records.items()}

    # ---- Experiment 2: shrink schedules ----------------------------------
    shrink_schedule = [512, 256, 128, 64, 32, 16]
    aggr_schedule = [128, 64, 32, 16, 8, 4, 2, 1]
    shrink = {"schedule": shrink_schedule, "aggressive": aggr_schedule, "n_seeds": 6,
              "aggr_n_seeds": 4}

    def shrink_run(seeds, schedule):
        per_mode = {"barrier": [], "segmented": []}
        max_batch = {"barrier": 0, "segmented": 0}
        correct = {"barrier": 0, "segmented": 0}
        firsts = {"barrier": [], "segmented": []}
        for seed in seeds:
            sc = build_scenario(seed=100 + seed, n_rows=2048, blocks_per_column=6)
            for mode in ("barrier", "segmented"):
                rec = run_record(sc, mode, size_schedule=schedule)
                per_mode[mode].append(rec)
                correct[mode] += int(rec["correct"])
                max_batch[mode] = max(max_batch[mode], max(rec["batch_sizes"] or [0]))
                if rec["first_output_ms"] is not None:
                    firsts[mode].append(rec["first_output_ms"])
                # Cap compliance: batch i obeyed schedule[min(i, last)].
                for i, size in enumerate(rec["batch_sizes"]):
                    cap = schedule[min(i, len(schedule) - 1)]
                    if size > cap:
                        raise AssertionError(
                            f"shrink cap violated seed={seed} {mode} batch={i} "
                            f"size={size} cap={cap}"
                        )
        return {
            "correct": correct,
            "max_batch": max_batch,
            "n_batches": {m: mean([r["n_batches"] for r in recs]) for m, recs in per_mode.items()},
            "first_output_ms": {m: mean(firsts[m]) for m in firsts},
        }

    res_main_shrink = shrink_run(range(6), shrink_schedule)
    res_aggr = shrink_run(range(4), aggr_schedule)

    def flatten_shrink(res: dict, mode: str) -> dict:
        return {
            "correct": res["correct"][mode],
            "max_batch": res["max_batch"][mode],
            "n_batches": res["n_batches"][mode],
            "first_output_ms": res["first_output_ms"][mode],
        }

    shrink["barrier"] = flatten_shrink(res_main_shrink, "barrier")
    shrink["segmented"] = flatten_shrink(res_main_shrink, "segmented")
    shrink["aggr_barrier"] = flatten_shrink(res_aggr, "barrier")
    shrink["aggr_segmented"] = flatten_shrink(res_aggr, "segmented")
    print("  shrink schedules verified (cap compliance + oracle)")

    # ---- Experiment 3: budget sweep (self-calibrated per seed) -----------
    sweep_seeds = list(range(4))
    fractions = [0.25, 0.5, 0.75, 1.0]
    by_fraction: dict[str, dict] = {str(f): {"barrier_ok": 0, "segmented_ok": 0,
                                             "barrier_peaks": [], "segmented_peaks": []}
                                 for f in fractions}
    for seed in sweep_seeds:
        sc = build_scenario(seed=seed, **BASE_PARAMS)
        bar_peak = next(r["budget_peak_bytes"] for r in main_records["barrier"] if r["seed"] == seed)
        for f in fractions:
            limit = int(f * bar_peak)
            for mode, key in (("barrier", "barrier"), ("segmented", "segmented")):
                out = run_scenario(sc, mode, max_rows=MAX_ROWS, budget_limit=limit)
                cell = by_fraction[str(f)]
                if out.error is None and check_matches_oracle(out, sc) == []:
                    cell[f"{key}_ok"] += 1
                    cell[f"{key}_peaks"].append(out.budget_snapshot["peak_bytes"])
    for f in fractions:
        cell = by_fraction[str(f)]
        cell["barrier_peak_bytes"] = mean(cell.pop("barrier_peaks")) if cell["barrier_peaks"] else 0
        cell["segmented_peak_bytes"] = mean(cell.pop("segmented_peaks")) if cell["segmented_peaks"] else 0
    budget_sweep = {"fractions": fractions, "by_fraction": by_fraction, "n_seeds": len(sweep_seeds)}
    print("  budget sweep done")

    # ---- Experiment 4: time-based downstream cancellation ---------------
    sc_cx = build_cancel_scenario()
    cancel_at = 150.0
    cancel = {}
    for mode in ("segmented", "barrier"):
        cancel[mode] = run_cancel_at(sc_cx, mode, cancel_at_ms=cancel_at)
        assert cancel[mode]["cancelled"], f"{mode} cancel experiment did not cancel"
        assert cancel[mode]["prefix_order_ok"], f"{mode} canceled output is not an ordered prefix"
        assert cancel[mode]["budget_used_after_close"] == 0, "cancel leaked budget"
    assert cancel["segmented"]["n_rows"] > 0, "segmented should deliver prefix before cancel"
    assert cancel["barrier"]["n_rows"] == 0, "barrier should emit nothing before the straggler"
    print(f"  cancellation experiment done (cancel at t={cancel_at:.0f} ms, "
          f"straggler at {cancel['segmented']['last_block_ms']:.0f} ms): "
          f"seg {cancel['segmented']['n_batches']} batches / "
          f"{cancel['segmented']['n_rows']} rows at "
          f"{cancel['segmented']['emit_times']}; "
          f"barrier {cancel['barrier']['n_batches']} batches / "
          f"{cancel['barrier']['n_rows']} rows")

    # ---- Experiment 5: cheap range pruning -------------------------------
    pr_range = (0, 1024)
    sc_pr = build_scenario(seed=3, n_rows=4096, blocks_per_column=8, cheap_id_range=pr_range)
    pr_runs = {m: run_record(sc_pr, m) for m in ("barrier", "segmented")}
    pr = {
        "range": pr_range,
        "n_rows": sc_pr.n_rows,
        "k": sc_pr.params["blocks_per_column"],
        "expected_rows": len(sc_pr.expected_positions),
        "blocks_offered": len(sc_pr.slow_blocks),
        "blocks_used": pr_runs["segmented"]["blocks_used"],
        "blocks_skipped": pr_runs["segmented"]["blocks_skipped"],
        "full_bytes": pr_runs["segmented"]["slow_full_column_bytes"],
        "used_bytes": pr_runs["segmented"]["slow_used_bytes"],
        "used_ratio": (pr_runs["segmented"]["slow_used_bytes"]
                       / max(1, pr_runs["segmented"]["slow_full_column_bytes"])),
        "seg_first": pr_runs["segmented"]["first_output_ms"],
        "bar_first": pr_runs["barrier"]["first_output_ms"],
        "correct": all(r["correct"] for r in pr_runs.values()),
    }
    assert pr["correct"]
    print("  pruning experiment done")

    # ---- Artifacts --------------------------------------------------------
    report = {
        "params": {"seed_count": SEED_COUNT, **BASE_PARAMS, "max_rows": MAX_ROWS,
                   "straggler_ms": 220.0, "chart_seed": chart_seed},
        "chart": chart_info,
        "main": main_agg,
        "shrink": shrink,
        "budget_sweep": budget_sweep,
        "cancel": cancel,
        "pruning": pr,
        "elapsed_seconds": time.perf_counter() - t_start,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    md = build_markdown(report)
    with open(os.path.join(HERE, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)

    write_timeline_svg(
        os.path.join(HERE, "latency_timeline.svg"),
        chart_seg_rec, chart_bar_rec,
        build_scenario(seed=chart_seed, **BASE_PARAMS),
    )

    # ---- Console summary --------------------------------------------------
    a, s = main_agg["barrier"], main_agg["segmented"]
    print("\n== Main results (mean over %d seeds) ==" % SEED_COUNT)
    print(f"{'metric':38s} {'barrier':>14s} {'segmented':>14s}")
    for label, key, fmt in [
        ("output rows", "n_output_rows", lambda v: f"{v:,.0f}"),
        ("output batches", "n_batches", lambda v: f"{v:.1f}"),
        ("logical payload KB", "output_logical_bytes", lambda v: f"{kb(v):,.1f}"),
        ("wire payload KB", "output_wire_bytes", lambda v: f"{kb(v):,.1f}"),
        ("budget peak KB", "budget_peak_bytes", lambda v: f"{kb(v):,.1f}"),
        ("first output ms", "first_output_ms", lambda v: f"{v:.1f}"),
        ("row latency p50 ms", None, None),
        ("row latency p99 ms", None, None),
        ("row latency max ms", None, None),
    ]:
        if key:
            print(f"{label:38s} {fmt(a[key]):>14s} {fmt(s[key]):>14s}")
    print(f"{'row latency p50/p95/p99/max (ms)':38s} "
          f"{a['row_latency_percentiles_ms']['p50']:7.1f}/"
          f"{a['row_latency_percentiles_ms']['p95']:5.1f}/"
          f"{a['row_latency_percentiles_ms']['p99']:5.1f}/"
          f"{a['row_latency_percentiles_ms']['max']:6.1f}  "
          f"{s['row_latency_percentiles_ms']['p50']:7.1f}/"
          f"{s['row_latency_percentiles_ms']['p95']:5.1f}/"
          f"{s['row_latency_percentiles_ms']['p99']:5.1f}/"
          f"{s['row_latency_percentiles_ms']['max']:6.1f}")
    print(f"\nArtifacts written to {HERE}")
    print(f"Elapsed: {report['elapsed_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
