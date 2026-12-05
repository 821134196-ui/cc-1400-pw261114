"""vecbatch — a stdlib-only vectorized late-filter batch operator.

Public entry points::

    from vecbatch import (
        Column, Block, NullMask,
        MemoryBudget, BudgetExceeded, CancelToken, OperationCancelled,
        Selection, ColumnAssembler,
        Predicate, ColCmp, IsNull, All, Any, Not,
        Clock, ScriptedColumnSource,
        Mode, OperatorConfig, LateFilterOperator, OutputBatch, RunStats,
        build_scenario, run_scenario, verify_outcome,
    )
"""

from .budget import (
    BudgetExceeded,
    CancelToken,
    MemoryBudget,
    OperationCancelled,
)
from .operator import (
    LateFilterOperator,
    Mode,
    OperatorConfig,
    OutputBatch,
    ReadRecord,
    RunStats,
)
from .predicate import All, Any, ColCmp, IsNull, Not, Predicate
from .positions import BlockOverlap, ColumnAssembler, CoverageGap, Selection
from .scenario import Scenario, RunOutcome, build_scenario, check_matches_oracle, run_scenario
from .source import Clock, ScriptedColumnSource
from .types import (
    BATCH_FRAMING_BYTES,
    Block,
    Column,
    NullMask,
    concat_columns,
    infer_dtype,
)

__version__ = "0.1.0"

__all__ = [
    # types
    "Column",
    "Block",
    "NullMask",
    "concat_columns",
    "infer_dtype",
    "BATCH_FRAMING_BYTES",
    # budget / cancellation
    "MemoryBudget",
    "BudgetExceeded",
    "CancelToken",
    "OperationCancelled",
    # positions
    "Selection",
    "ColumnAssembler",
    "BlockOverlap",
    "CoverageGap",
    # predicates
    "Predicate",
    "ColCmp",
    "IsNull",
    "All",
    "Any",
    "Not",
    # source / clock
    "Clock",
    "ScriptedColumnSource",
    # operator
    "Mode",
    "OperatorConfig",
    "LateFilterOperator",
    "OutputBatch",
    "RunStats",
    "ReadRecord",
    # scenario + harness
    "Scenario",
    "RunOutcome",
    "build_scenario",
    "run_scenario",
    "check_matches_oracle",
]
