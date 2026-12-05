# VecBatch — 迟物化向量批处理算子：整批等齐 vs 分段输出

一个**零第三方依赖**（Python 3.11 标准库）的列存向量批处理算子实现与配套基准。
核心场景：先在**便宜列**上完成筛选，只有幸存的行才去等待/读取**慢列**；慢列由
上游以**定位块（positioned blocks）**分批、且可能**乱序**补送；下游会**取消结果**、
会在两次 pull 之间**压缩批大小**。内存预算、全局行位置、字段读取三条横切机制全部
接通并有计数/日志；空值三值逻辑与乱序列块由 55 个 unittest 和 16 种子的独立
oracle 对比覆盖。

- 运行测试：`python3 run_tests.py`（当前 **55 tests OK**）
- 运行对比基准：`python3 benchmark/run_comparison.py`（约 2 秒，产出
  `benchmark/results.json`、`benchmark/summary.md`、`benchmark/latency_timeline.svg`）

---

## 1. 需求 → 实现对应

| 任务要求 | 实现位置 | 关键机制 |
| --- | --- | --- |
| 先算便宜列筛选，活行才等慢列 | `vecbatch/operator.py` `_ensure_started` / `_process_ready` | 便宜谓词在 t=0 对便宜列求值得到有序候选位置 `_candidates`；慢列只在候选位置上 gather，读取缝 `ReadRecord` 记录每次慢读的 positions |
| 慢列分批补送、乱序到达 | `vecbatch/source.py` `ScriptedColumnSource`（最小堆 `(arrival_at, seq)`）、`vecbatch/positions.py` `ColumnAssembler` | 每个 `Block` 带 `row_offset`；按合并区间做重叠/缺口检测，bisect 覆盖查询；`assemble()` 按全局位置对齐，乱序块不影响输出顺序 |
| 行位置 / 次序 | `vecbatch/positions.py` `Selection`、`operator.OutputBatch.positions` | 全局行号 `[0, n_rows)`；块内局部下标 + `row_offset` 映射全局位置；所有输出位置严格递增；分段输出维护有序 frontier `_pointer`，**低区间缺口未齐时绝不先发高区间行** |
| 内存预算 | `vecbatch/budget.py` `MemoryBudget` | charge/release/peak/denied 计数；块驻留与输出缓冲**同时计费**（峰值反映真实重叠）；超限时先 `_process_ready()` flush 已就绪段并释放已消费块，再重试一次；取消/关闭时释放全部残留 |
| 下游取消 | `vecbatch/budget.py` `CancelToken`、`operator.LateFilterOperator.pull` | 每个状态机步骤轮询 token；`pull()` 捕获 `OperationCancelled` → `_abort()` → 关源 + 释放预算后重抛；基准用时钟包裹器在虚拟 t=150 ms 触发取消 |
| 批大小压缩 | `pull(max_rows)`、`OutputBatch.slice`、operator `_carry` | 每次 pull 的 cap 可不同；就绪段先并入 carry，`_emit_slice(cap)` 切出不超过 cap 的块，余量留 carry 并在下一次 pull（可能更小的 cap）继续切；行不重不漏 |
| 字段读取接线 | `operator.ReadRecord` / `op.read_log` | 每条记录 `(field, phase, positions, logical_bytes)`，phase 含 `cheap-predicate / slow-predicate / cheap-project / slow-project`；测试断言慢读位置全部 ⊆ 便宜候选、且不碰被剪枝区间 |
| 空值语义 | `vecbatch/types.py` `NullMask`（位图）、`vecbatch/predicate.py` | 比较运算 SQL 三值逻辑（TRUE/FALSE/UNKNOWN），NULL 传播；`IS NULL / IS NOT NULL` 为二值；`AND/OR/NOT` 显式真值表 |
| 比较两种交付策略的载荷/次序/尾延迟 | `benchmark/run_comparison.py` | 同一场景双模式配对运行，独立全列 oracle 校验，聚合字节/批次/预算/延迟分位数，输出 JSON + Markdown 表 + SVG 时间线 |

## 2. 两种交付策略

- **`Mode.BARRIER`（整批等齐）**：所有候选行所需的慢列块全部覆盖后，一次性完成
  慢过滤与投影，再按下游当前 `max_rows` 切成块发出。首输出时间 ≈ 最后一个慢块
  （straggler）到达时间，预算峰值最高（全部块 + 完整结果同时驻留）。
- **`Mode.SEGMENTED`（分段输出）**：维护候选有序 frontier；只要下一段连续候选的
  所有必需慢列都已覆盖，就立即完成该段的慢过滤/投影并发出（再受 cap 切片）。
  已消费的块随即释放预算。结果与 barrier **逐行、逐位置完全相同**，但首批提前、
  驻留峰值更低；全局最后一行仍受同一个 straggler 约束。

## 3. 代码结构

```
vecbatch/
  types.py        Column / Block / NullMask / 逻辑字节计费 / 拼接
  budget.py       MemoryBudget、BudgetExceeded、CancelToken、OperationCancelled
  predicate.py    三值谓词：ColCmp / IsNull / All / Any / Not
  positions.py    Selection、区间合并、ColumnAssembler（乱序组装/覆盖/取数）
  source.py       Clock（单调虚拟时钟）、ColumnSource 协议、ScriptedColumnSource
  operator.py     LateFilterOperator（状态机 + 预算 + 取消 + carry/slice）、
                  OperatorConfig、Mode、OutputBatch、ReadRecord、RunStats
  metrics.py      百分位数汇总
  scenario.py    确定性场景生成 + 独立 oracle + run_scenario 驱动 + 校验
benchmark/
  run_comparison.py  配对基准：正确性矩阵 / 载荷 / 延迟 / 压缩 / 预算扫描 /
                     取消 / 剪枝；写 results.json、summary.md、latency_timeline.svg
tests/
  _fixtures.py                 手工可核验小夹具（N=10，期望位置 (4,5,9)）
  test_types_predicates.py     位图空值 + 三值逻辑（14）
  test_assembler.py            乱序组装/覆盖/缺口/越界（11）
  test_operator_contract.py     双模式等价、时序、压缩、读日志、空值、剪枝（13）
  test_budget_cancel_shrink.py  预算峰/自校准限额、取消、收缩调度（14）
  test_randomized_equivalence.py 3 个参数化用例，内部覆盖 12 种子随机配置 +
                               收缩 schedule + 取消种子
run_tests.py                   unittest 发现入口（可传单个测试文件）
```

合计 **55 个测试方法全部通过**；随机等价性在 12 个种子
（n ∈ {128…2048}、K ∈ {1…16}、空值率 0–0.25、乱序开关、cap 1–256）上对
两种模式逐一比对独立 oracle。

## 4. 快速使用

```python
from vecbatch import build_scenario, run_scenario, check_matches_oracle

sc = build_scenario(seed=0, n_rows=2048, blocks_per_column=8)

for mode in ("barrier", "segmented"):
    out = run_scenario(sc, mode, max_rows=256)
    assert check_matches_oracle(out, sc) == []   # 空列表 = 与 oracle 完全一致
    print(mode, out.stats.n_output_rows, out.stats.first_output_at)
```

直接接自定义上游时，只需实现 `ColumnSource` 协议（`cheap_columns()`、
`slow_column_names()`、`poll_due(now)`、`next_arrival()`、`close()`），
把带 `row_offset / arrival_at` 的 `Block` 喂给算子即可；真实异步/RPC/线程 reader
是同一适配边界。也可以用 `op.stream(max_rows=...)` 迭代，或手动 `op.pull(cap)`
驱动（便于在 pull 之间更换 cap、注入取消）。

## 5. 实测对比结果（本次运行）

配置：16 个确定性种子，`n_rows=4096`，每慢列 8 个定位块（两列共 16 块），
空值率 6%，每个场景注入 1 个 +220 ms 的 straggler 块，下游 `max_rows=256`。
时间为脚本调度的**虚拟毫秒**（时钟 t0=0）；`wall_seconds` 另测引擎 CPU 时间。
**32 次运行（16 种子 × 2 模式）全部通过独立 oracle 校验，两模式位置/行内容两两
一致。** 完整数字见 `benchmark/summary.md` 与 `results.json`。

### 载荷（16 种子均值）

| 指标 | Barrier | Segmented |
| --- | ---: | ---: |
| 输出行数 | 840 | 840（相同） |
| 输出批次数 | 4.0 | 4.9 |
| 批次大小 中位 / 最小 / 最大 | 256 / 33 / 256 | 196 / 12 / 256 |
| 结果逻辑载荷 | 43.7 KB | 43.7 KB（相同） |
| 含 64 B/批 framing 的线上载荷 | 43.9 KB | 44.0 KB（仅 +0.1 KB 帧开销） |
| 算子预算峰值（驻留字节） | **114.4 KB** | **71.4 KB（barrier 的 62%）** |
| 引擎 CPU wall 时间 | 15.5 ms | 17.0 ms（调度开销） |

cheap 区间剪枝工作负载（`id ∈ [0,1024)`，n=4096）：16 个慢块中只有覆盖该区间的
**4 块**触及幸存行并被使用，保留块载荷 17.7 KB vs 全慢列 70.8 KB —— **块级载荷
降到 25%**；所有慢读位置均 `< 1024`。

### 次序

- 所有运行的拼接位置严格递增且等于 oracle 幸存序列；乱序到达（如尾部区间块先到、
  低区间块后到）不会提前发出高位置行（手工夹具断言 segmented 在 t=4 才发出
  `(4,5)`，而 t=1 的 C 块 `[7,10)` 被压住）。
- 取消时已交付部分是 oracle 序列的**精确前缀**（基准断言）；动态收缩 cap 下
  每批行数都不超过当次 pull 的 cap（脚本逐批断言 + 测试）。

### 尾延迟（虚拟 ms，16 种子行级延迟池化）

| 指标 | Barrier | Segmented |
| --- | ---: | ---: |
| 首批输出（种子均值） | 291.0 | **88.9** |
| 行交付 p50 | 286.6 | **117.9** |
| 行交付 p95 | 335.7 | 332.6 |
| 行交付 p99 / max | 335.7 / 335.7 | 335.7 / 335.7 |
| 末批发出（均值） | 291.0 | 291.0 |

`benchmark/latency_timeline.svg` 取代表性的 **seed 5**（评分选出的最丰富阶梯）：
segmented 在 **68 / 70 / 87 / 97 / 115 ms** 发出 5 个有序前缀段（累计 101 →
618 行），barrier 全程为 0，直到 **317 ms** straggler 到达才一次性叠出 4 个
256/256/256/70 块（共 838 行）；segmented 最后 220 行同样在 317 ms 收尾。
结论：**分段把延迟分布整体左移（p50 从 287 → 118 ms，首批从 291 → 89 ms），
但全局 max 尾延迟由同一个 straggler 决定、两模式相同**——分段不消除尾部，
而是让大多数行不必等尾部。

两个补充实验：

- **预算扫描**（限额 = `f · P_bar`，`P_bar` 为同种子 barrier 无限预算峰值）：
  `f=0.75` 时 barrier 0/4 成功、segmented 2/4 成功（成功段峰值均值 57.6 KB）；
  `f=1.0` 两者 4/4（barrier 峰值 115.1 KB、segmented 80.2 KB）。所有运行关闭后
  `used_bytes == 0`。
- **取消**（专用 workload：最后一个行区间的 s_tag 块延迟到 260 ms，token 在
  t=150 ms 经时钟包裹器触发）：segmented 已在 83.9 / 98.8 / 109.7 ms 发出
  3 批共 380 行（精确前缀）；barrier 发出 **0 行**；两者取消后预算占用均归 0。
- **批大小压缩**：`[512,256,128,64,32,16]` 与激进 schedule
  `[128,64,32,16,8,4,2,1]`（末值钳制）下 10 个种子全部与 oracle 一致且
  cap 零违规；激进 schedule 下 segmented 平均 221 个小批、barrier 185 批。

### 一个诚实的边界用例

seed 0 的随机 straggler 恰好落在**第 0 个行区间**（`block_index=0`，s_tag）：
有序 frontier 无法越过这个缺口，于是 segmented 也只能在 242 ms 一次性产出，
两条曲线重合。这正是“次序优先于提前量”的语义保证；16 种子均值包含该情形，
图表选择时也刻意避开了这个退化样本并在报告中说明。

## 6. 计费与时间口径

- 字节为**逻辑列存字节**：定宽列按宽度（int64/float64=8、bool=1）+ 每行 1 字节
  validity 基（空值位图按行分区可加）；字符串按 UTF-8 字节 + 每行 validity。
  该口径让块、gather、slice、concat、批次之间严格可加，预算借还守恒。
- 延迟单位是场景脚本的**虚拟毫秒**（事件驱动虚拟时钟，非真实睡眠）；
  `RunStats.wall_seconds` 与基准控制台的 `wall time` 是真实 CPU 耗时，
  仅反映 Python 实现开销。
- 基准脚本内置 SVG 几何审计（文本不越界、translate 分组坐标感知）；本环境无
  浏览器/光栅化器与网络，SVG 未做位图截图，但 XML 合法且几何经程序校验。

## 7. 复现实验入口

```bash
python3 run_tests.py                 # 55 个 unittest
python3 benchmark/run_comparison.py  # 重新生成 results.json / summary.md / svg
```

可选：`python3 run_tests.py tests/test_randomized_equivalence.py` 只跑随机等价性
（加 `-q` 减少输出）。所有随机数均由固定 seed 的 `random.Random` 派生，结果可逐位复现。
