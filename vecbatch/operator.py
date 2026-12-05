"""Late-materialization vector batch operator.

Execution plan
--------------
1. **Cheap phase (t = 0).**  All cheap columns are already readable through
   the :class:`~vecbatch.source.ColumnSource`.  Cheap predicates are evaluated
   with three-valued null semantics and produce the ordered *candidate*
   selection of global row positions.
2. **Slow phase (event driven).**  Only candidate positions need slow fields.
   Slow column blocks arrive (possibly in shuffled row-range order) and are
   assembled by :class:`~vecbatch.positions.ColumnAssembler`, which maps
   block-local indices back to global positions.  A candidate row is
   "slow-ready" once every required slow column covers its position.
3. **Slow filter + projection.**  Ready candidate runs are gathered through
   the field-read seam (logged), slow predicates are evaluated, and output
   columns are built in global position order.
4. **Delivery.**
   - ``Mode.BARRIER`` waits until *all* candidates are slow-ready, then
     materialises the full result and hands out downstream-sized chunks.
   - ``Mode.SEGMENTED`` emits an ordered segment as soon as the next
     prefix of candidates is slow-ready, slicing each hand-off to the
     downstream's current ``max_rows`` (which may shrink between pulls).

Memory budget, cancellation and row positions are threaded through every
step; see :class:`RunStats` for the measured accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator, Mapping, Sequence

from .budget import BudgetExceeded, CancelToken, MemoryBudget, OperationCancelled
from .predicate import Predicate, TRUE
from .positions import ColumnAssembler, Selection
from .source import Clock, ColumnSource
from .types import BATCH_FRAMING_BYTES, Column, concat_columns


class Mode(str, Enum):
    BARRIER = "barrier"
    SEGMENTED = "segmented"


@dataclass
class OperatorConfig:
    mode: Mode = Mode.SEGMENTED
    cheap_predicate: Predicate | None = None
    slow_predicate: Predicate | None = None
    project: Sequence[str] | None = None  # None => every known field, schema order
    default_batch_size: int = 256

    def __post_init__(self) -> None:
        if isinstance(self.mode, str):
            self.mode = Mode(self.mode)
        if self.default_batch_size < 1:
            raise ValueError("default_batch_size must be >= 1")


@dataclass(frozen=True)
class ReadRecord:
    """One field read through the operator's reader seam."""

    field: str
    phase: str  # cheap-predicate | cheap-project | slow-predicate | slow-project
    positions: tuple[int, ...] | None  # None = full-column read
    logical_bytes: int


@dataclass
class OutputBatch:
    """An ordered columnar result chunk.

    ``positions[i]`` is the original global row position of output row ``i``;
    positions are strictly increasing (the input order is preserved).
    """

    positions: tuple[int, ...]
    columns: dict[str, Column]
    emitted_at: float = 0.0
    batch_seq: int = -1
    mode: str = ""

    def __post_init__(self) -> None:
        n = len(self.positions)
        for name, col in self.columns.items():
            if col.nrows != n:
                raise ValueError(f"output column {name!r} has {col.nrows} rows != {n}")
        if any(self.positions[i] >= self.positions[i + 1] for i in range(n - 1)):
            raise ValueError("OutputBatch positions must be strictly increasing")

    @property
    def nrows(self) -> int:
        return len(self.positions)

    @property
    def field_names(self) -> list[str]:
        return list(self.columns.keys())

    def logical_bytes(self) -> int:
        """Columnar payload plus position vector (no framing)."""
        total = 8 * self.nrows  # int64 position vector
        for col in self.columns.values():
            total += col.logical_bytes()
        return total

    def wire_bytes(self, framing: int = BATCH_FRAMING_BYTES) -> int:
        """Estimated bytes on the wire, including per-batch framing."""
        return self.logical_bytes() + framing

    def slice(self, start: int, end: int) -> "OutputBatch":
        """Return a contiguous row slice ``[start, end)`` (copies columns)."""
        if start < 0 or end > self.nrows or start > end:
            raise IndexError(f"slice [{start},{end}) out of range for n={self.nrows}")
        if start == 0 and end == self.nrows:
            return self
        positions = self.positions[start:end]
        cols = {
            name: col.gather(range(start, end))  # gather by local indices
            for name, col in self.columns.items()
        }
        return OutputBatch(
            positions=positions,
            columns=cols,
            emitted_at=self.emitted_at,
            batch_seq=self.batch_seq,
            mode=self.mode,
        )

    def to_rows(self) -> list[dict[str, Any]]:
        return [
            {name: col.get(i) for name, col in self.columns.items()}
            for i in range(self.nrows)
        ]

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"OutputBatch(seq={self.batch_seq}, n={self.nrows}, "
            f"at={self.emitted_at:.2f}, positions={self.positions[:6]}...)"
        )


@dataclass
class RunStats:
    mode: str
    n_rows: int = 0
    n_cheap_survivors: int = 0
    n_output_rows: int = 0
    n_output_batches: int = 0
    blocks_received: int = 0
    blocks_used: int = 0
    blocks_skipped: int = 0
    slow_bytes_received: int = 0
    slow_bytes_used: int = 0
    slow_bytes_skipped: int = 0
    slow_field_read_bytes: int = 0
    cheap_field_read_bytes: int = 0
    output_logical_bytes: int = 0
    output_wire_bytes: int = 0
    first_output_at: float | None = None
    batch_emitted_at: list[float] = field(default_factory=list)
    row_emit_latency: list[float] = field(default_factory=list)
    cancelled: bool = False
    cancel_reason: str | None = None
    completed: bool = False
    wall_seconds: float = 0.0
    budget_snapshot: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["batch_emitted_at"] = list(self.batch_emitted_at)
        d["row_emit_latency"] = list(self.row_emit_latency)
        return d


class LateFilterOperator:
    """Pull-based late-filter vector batch operator.

    Typical use::

        op = LateFilterOperator(source, config, budget=budget, cancel=token)
        for batch in op.stream(max_rows=256):
            handle(batch)
    """

    def __init__(
        self,
        source: ColumnSource,
        config: OperatorConfig | None = None,
        *,
        budget: MemoryBudget | None = None,
        cancel: CancelToken | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.source = source
        self.cfg = config or OperatorConfig()
        self.budget = budget if budget is not None else MemoryBudget.unlimited()
        self.token = cancel if cancel is not None else CancelToken()
        self.clock = clock if clock is not None else Clock(0.0)

        self.stats = RunStats(mode=self.cfg.mode.value, n_rows=source.n_rows)
        self.read_log: list[ReadRecord] = []

        self._started = False
        self._closed = False
        self._done = False

        self._cheap_cols: dict[str, Column] = {}
        self._candidates: tuple[int, ...] = ()
        self._project_fields: list[str] = []
        self._slow_project: set[str] = set()
        self._needed_slow: list[str] = []
        self._needed_slow_set: frozenset[str] = frozenset()
        self._assemblers: dict[str, ColumnAssembler] = {}

        self._pointer = 0  # index into _candidates already processed
        self._carry: OutputBatch | None = None

        # Budget accounting for retained blocks: id(block) -> charged bytes.
        self._block_charges: dict[int, int] = {}
        self._block_by_id: dict[int, Any] = {}
        self._released_block_ids: set[int] = set()

        self._batch_seq = 0
        self._wall_start: float | None = None

    # ------------------------------------------------------------------ setup
    def _ensure_started(self) -> None:
        if self._started:
            return
        self._started = True
        import time

        self._wall_start = time.perf_counter()

        self._cheap_cols = dict(self.source.cheap_columns())
        slow_names = list(self.source.slow_column_names())
        slow_name_set = set(slow_names)

        # ---- cheap phase: evaluate cheap predicates first -----------------
        cheap_pred = self.cfg.cheap_predicate
        if cheap_pred is not None:
            for ref in sorted(cheap_pred.refs()):
                if ref not in self._cheap_cols:
                    raise ValueError(
                        f"cheap predicate references {ref!r} but it is not an "
                        f"immediately-available cheap column "
                        f"(cheap={sorted(self._cheap_cols)}, slow={slow_names})"
                    )
            col_map = {name: self._read_cheap(name, phase="cheap-predicate")
                       for name in sorted(cheap_pred.refs())}
            selection = cheap_pred.select(col_map, self.source.n_rows)
        else:
            selection = Selection.all_rows(self.source.n_rows)
        self._candidates = selection.positions
        self.stats.n_cheap_survivors = len(self._candidates)

        # ---- projection / required slow fields ----------------------------
        all_fields = list(self._cheap_cols.keys())
        for name in slow_names:
            if name not in self._cheap_cols and name not in all_fields:
                all_fields.append(name)
        project = list(self.cfg.project) if self.cfg.project is not None else all_fields
        for name in project:
            if name not in self._cheap_cols and name not in slow_name_set:
                raise ValueError(f"project field {name!r} is not provided by the source")
        self._project_fields = project
        self._slow_project = {n for n in project if n in slow_name_set and n not in self._cheap_cols}

        needed: list[str] = []
        needed_set: set[str] = set(self._slow_project)
        if self.cfg.slow_predicate is not None:
            for ref in self.cfg.slow_predicate.refs():
                if ref in slow_name_set and ref not in self._cheap_cols:
                    needed_set.add(ref)
                elif ref not in self._cheap_cols and ref not in slow_name_set:
                    raise ValueError(
                        f"slow predicate references unknown column {ref!r}"
                    )
        for name in slow_names:
            if name in needed_set and name not in needed:
                needed.append(name)
        # Include needed names declared via project even if feed lists order.
        for name in sorted(needed_set):
            if name not in needed:
                needed.append(name)
        self._needed_slow = needed
        self._needed_slow_set = frozenset(needed)
        for name in self._needed_slow:
            self._assemblers[name] = ColumnAssembler(name, self.source.n_rows)

    # ------------------------------------------------------------- read seam
    def _read_cheap(self, name: str, phase: str) -> Column:
        col = self._cheap_cols[name]
        rec = ReadRecord(field=name, phase=phase, positions=None,
                         logical_bytes=col.logical_bytes())
        self.read_log.append(rec)
        self.stats.cheap_field_read_bytes += rec.logical_bytes
        return col

    def _read_slow(self, name: str, positions: Sequence[int], phase: str) -> Column:
        asm = self._assemblers[name]
        col = asm.take(positions)  # raises CoverageGap if blocks missing
        rec = ReadRecord(
            field=name,
            phase=phase,
            positions=tuple(positions),
            logical_bytes=col.logical_bytes(),
        )
        self.read_log.append(rec)
        self.stats.slow_field_read_bytes += rec.logical_bytes
        return col

    # ------------------------------------------------------------- event pump
    def _deliver_due(self) -> None:
        now = self.clock.now()
        for block in self.source.poll_due(now):
            self.stats.blocks_received += 1
            self.stats.slow_bytes_received += block.logical_bytes()

            # Blocks for columns we never need (or ranges with no cheap
            # survivor) are discarded immediately: the cheap filter already
            # proved those rows dead.
            touches = (
                block.column in self._needed_slow_set
                and self._block_touches_candidates(block)
            )
            if not touches:
                self.stats.blocks_skipped += 1
                self.stats.slow_bytes_skipped += block.logical_bytes()
                continue

            nbytes = block.logical_bytes()
            try:
                self.budget.charge(nbytes, what=f"block:{block.column}@{block.row_offset}")
            except BudgetExceeded:
                # Flush/process whatever is ready so consumed block charges
                # are released and ready segments enter the carry, then retry
                # the reservation once.
                self._process_ready()
                self.budget.charge(
                    nbytes, what=f"block-retry:{block.column}@{block.row_offset}"
                )
            self._assemblers[block.column].add(block)
            self._block_charges[id(block)] = nbytes
            self._block_by_id[id(block)] = block
            self.stats.blocks_used += 1
            self.stats.slow_bytes_used += nbytes

    def _block_touches_candidates(self, block) -> bool:
        """True if the block's range contains at least one candidate position."""
        cand = self._candidates
        if not cand:
            return False
        # first candidate >= block.row_offset
        import bisect

        i = bisect.bisect_left(cand, block.row_offset)
        return i < len(cand) and cand[i] < block.end

    # ------------------------------------------------------- processing core
    def _ready_run_end(self, start: int) -> int:
        """First index ``j`` such that candidates[start:j] are all slow-ready."""
        cand = self._candidates
        j = start
        assemblers = list(self._assemblers.values())
        while j < len(cand):
            p = cand[j]
            for asm in assemblers:
                if not asm.covered(p):
                    return j
            j += 1
        return j

    def _process_ready(self) -> None:
        """Advance the ordered candidate frontier over all ready runs.

        In BARRIER mode nothing is processed until every candidate's slow
        fields are present.  In SEGMENTED mode every ready prefix-run is
        finalized into columnar output and appended to the carry buffer.
        """
        if self._done or not self._candidates:
            return
        cand = self._candidates

        if self.cfg.mode == Mode.BARRIER:
            if self._pointer != 0:
                return  # pragma: no cover - barrier processes in one shot
            if self._ready_run_end(0) < len(cand):
                return
            end = len(cand)
        else:
            end = self._ready_run_end(self._pointer)
            if end == self._pointer:
                return

        run_positions = cand[self._pointer:end]

        # Assemble the column map for the slow predicate: cheap refs come
        # from the cheap reader; slow refs are gathered at the run positions
        # through the logged field-read seam.
        pred_cols: dict[str, Column] = {}
        slow_pred = self.cfg.slow_predicate
        if slow_pred is not None:
            for ref in sorted(slow_pred.refs()):
                if ref in self._cheap_cols:
                    # Cheap field, but only the run's survivor positions are
                    # read for the slow-phase evaluation.
                    gathered = self._cheap_cols[ref].gather(run_positions)
                    self.read_log.append(
                        ReadRecord(ref, "slow-predicate-cheap", tuple(run_positions),
                                   gathered.logical_bytes())
                    )
                    self.stats.cheap_field_read_bytes += gathered.logical_bytes()
                    pred_cols[ref] = gathered
                else:
                    pred_cols[ref] = self._read_slow(ref, run_positions, phase="slow-predicate")
            codes = slow_pred.tristate(pred_cols, len(run_positions))
            pass_local = [i for i, code in enumerate(codes) if code == TRUE]
        else:
            pass_local = list(range(len(run_positions)))

        pass_positions = tuple(run_positions[i] for i in pass_local)

        batch = self._build_output_batch(pass_positions)

        # Advance the frontier BEFORE releasing blocks that are now fully
        # consumed by position.  Charge output while block bytes are still
        # resident so the budget peak reflects the true overlap.
        self._pointer = end
        if batch.nrows > 0:
            self.budget.charge(batch.logical_bytes(), what="output-buffer")
            self._carry = batch if self._carry is None else _concat_batches(self._carry, batch)

        self._release_consumed_blocks()

    def _build_output_batch(self, positions: Sequence[int]) -> OutputBatch:
        cols: dict[str, Column] = {}
        for name in self._project_fields:
            if name in self._cheap_cols:
                gathered = self._cheap_cols[name].gather(positions)
                self.read_log.append(
                    ReadRecord(
                        field=name,
                        phase="cheap-project",
                        positions=tuple(positions),
                        logical_bytes=gathered.logical_bytes(),
                    )
                )
                self.stats.cheap_field_read_bytes += gathered.logical_bytes()
                cols[name] = gathered
            else:
                cols[name] = self._read_slow(name, positions, phase="slow-project")
        return OutputBatch(
            positions=tuple(positions),
            columns=cols,
            emitted_at=0.0,
            batch_seq=-1,
            mode=self.cfg.mode.value,
        )

    def _release_consumed_blocks(self) -> None:
        """Release budget for blocks whose candidate rows are all processed."""
        import bisect

        cand = self._candidates
        for block_id, nbytes in list(self._block_charges.items()):
            if block_id in self._released_block_ids:
                continue
            # Find the block object: stored via id() only; recover range from
            # the assembler blocks list by matching id.
            block = self._block_by_id.get(block_id)
            if block is None:
                continue
            consumed_up_to = bisect.bisect_left(cand, block.end)
            if consumed_up_to <= self._pointer:
                self.budget.release(nbytes, what=f"block-done:{block.column}")
                self._released_block_ids.add(block_id)

    # ------------------------------------------------------------- emission
    def _emit_slice(self, cap: int) -> OutputBatch:
        assert self._carry is not None
        n = min(cap, self._carry.nrows)
        chunk = self._carry.slice(0, n)
        if n < self._carry.nrows:
            self._carry = self._carry.slice(n, self._carry.nrows)
        else:
            self._carry = None

        # The chunk transfers ownership to the downstream caller: release its
        # logical bytes from the operator's budget reservation.
        self.budget.release(chunk.logical_bytes(), what="emit")

        chunk.batch_seq = self._batch_seq
        self._batch_seq += 1
        chunk.emitted_at = self.clock.now()

        st = self.stats
        st.n_output_batches += 1
        st.n_output_rows += chunk.nrows
        st.output_logical_bytes += chunk.logical_bytes()
        st.output_wire_bytes += chunk.wire_bytes()
        st.batch_emitted_at.append(chunk.emitted_at)
        if st.first_output_at is None:
            st.first_output_at = chunk.emitted_at
        st.row_emit_latency.extend(
            [chunk.emitted_at] * chunk.nrows  # t0 == clock start == 0
        )
        return chunk

    # ------------------------------------------------------------- public API
    def pull(self, max_rows: int | None = None) -> OutputBatch | None:
        """Return the next output batch (at most ``max_rows`` rows), or ``None``.

        Drives the virtual clock and upstream delivery until one batch is
        ready or the source is exhausted.  Raises :class:`OperationCancelled`
        if the cancel token is set and :class:`BudgetExceeded` if the budget
        cannot cover the working set.  Cancellation releases all operator
        budget reservations before the exception propagates.
        """
        try:
            return self._pull(max_rows)
        except OperationCancelled as exc:
            self._abort(exc.reason)
            raise

    def _all_candidates_processed(self) -> bool:
        return self._pointer >= len(self._candidates)

    def _pull(self, max_rows: int | None = None) -> OutputBatch | None:
        if self._closed:
            return None
        self.token.raise_if_cancelled()
        self._ensure_started()

        cap = self.cfg.default_batch_size if max_rows is None else int(max_rows)
        if cap < 1:
            raise ValueError("max_rows must be >= 1")

        # Drain an already-materialised carry first (downstream may shrink
        # the batch size between pulls).
        if self._carry is not None and self._carry.nrows > 0:
            self.token.raise_if_cancelled()
            return self._emit_slice(cap)

        # All candidate rows have been finalized and handed out: the operator
        # does not need to wait for (or pump through) any further upstream
        # blocks, including blocks covering ranges the cheap filter killed.
        if self._all_candidates_processed():
            self._finish()
            return None

        while True:
            self.token.raise_if_cancelled()

            # Process data delivered at the current clock time first.
            self._process_ready()
            if self._carry is not None and self._carry.nrows > 0:
                return self._emit_slice(cap)
            if self._all_candidates_processed():
                self._finish()
                return None

            self._deliver_due()
            self.token.raise_if_cancelled()

            self._process_ready()
            if self._carry is not None and self._carry.nrows > 0:
                return self._emit_slice(cap)
            if self._all_candidates_processed():
                self._finish()
                return None

            nxt = self.source.next_arrival()
            if nxt is None:
                self._finish()
                return None

            if nxt < self.clock.now():
                nxt = self.clock.now()
            self.clock.advance_to(nxt)

    def stream(self, max_rows: int | None = None) -> Iterator[OutputBatch]:
        """Iterate output batches until completion, cancellation or close."""
        try:
            while True:
                batch = self.pull(max_rows)
                if batch is None:
                    break
                yield batch
        except OperationCancelled as exc:
            self._abort(exc.reason)
            raise
        finally:
            self.close()

    def _finish(self) -> None:
        if self._done:
            return
        self._done = True
        self.stats.completed = True
        self._record_wall_and_budget()

    def _abort(self, reason: str) -> None:
        self.stats.cancelled = True
        self.stats.cancel_reason = reason
        self._record_wall_and_budget()
        self.close()

    def _record_wall_and_budget(self) -> None:
        if self._wall_start is not None and self.stats.wall_seconds == 0.0:
            import time

            self.stats.wall_seconds = time.perf_counter() - self._wall_start
        self.stats.budget_snapshot = self.budget.snapshot()

    def close(self) -> None:
        """Release all budget reservations and close the upstream source."""
        if self._closed:
            return
        self._closed = True
        # Release any block charges not yet released (e.g. cancelled mid-run).
        held_blocks = sum(
            nbytes
            for bid, nbytes in self._block_charges.items()
            if bid not in self._released_block_ids
        )
        if held_blocks:
            self.budget.release(held_blocks, what="close-blocks")
        if self._carry is not None and self._carry.nrows > 0:
            self.budget.release(self._carry.logical_bytes(), what="close-carry")
            self._carry = None
        self.source.close()
        self._record_wall_and_budget()
        self.stats.budget_snapshot = self.budget.snapshot()

    # ------------------------------------------------------------- introspection
    @property
    def candidate_positions(self) -> tuple[int, ...]:
        self._ensure_started()
        return self._candidates

    @property
    def frontier_index(self) -> int:
        return self._pointer

    def __enter__(self) -> "LateFilterOperator":
        self._ensure_started()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _concat_batches(a: OutputBatch, b: OutputBatch) -> OutputBatch:
    if a.field_names != b.field_names:
        raise ValueError("cannot concat batches with different projection fields")
    positions = a.positions + b.positions
    cols = {
        name: concat_columns([a.columns[name], b.columns[name]])
        for name in a.field_names
    }
    return OutputBatch(
        positions=positions,
        columns=cols,
        emitted_at=a.emitted_at,
        batch_seq=a.batch_seq,
        mode=a.mode,
    )
