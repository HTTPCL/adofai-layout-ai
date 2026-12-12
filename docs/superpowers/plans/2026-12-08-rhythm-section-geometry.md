# 分段定速与排版优化实施计划

> **For agentic workers:** Implement the checkboxes in order using `superpowers:executing-plans` or `superpowers:subagent-driven-development` when available. Each task ends with a regression check.

**目标：** 保持整谱只加速、只减速或不变速，让等速段的排列持续向前，并找出混合节奏中迫使整片选低 BPM 的间隔。

**实现思路：** 先给现有规划加可复核的速度可行性报告，再按控制变量实验分别改分段、BPM 候选和重复排列。每组实验以真实导出重读为准，最终让 `from-ticks` 与选路实验共用节奏约束。

**技术栈：** 现有 Python、pytest、`.adofai` 解析与计时器、确定性 beam 搜索。模型训练不在本轮范围。

**依据：** 本文的约束和两首开发谱；沿用 [排版设计中的长谱目标](2026-12-07-intent-driven-layout.md#3-目标形态可验收) 和[模型切换门槛](../specs/2026-12-06-small-layout-ranker-design.md)。

## 现状与约束

| 开发谱 | 当前 `from-ticks`：SetSpeed / Twirl / Pause | 当前 far / 总交叉 / 微交叉 | 上一轮几何基线：SetSpeed / Twirl / Pause，far / 总交叉 / 微交叉 |
|---|---:|---:|---:|
| Side Story，646 砖 | 4 / 525 / 4 | 0 / 33 / 25 | 49 / 181 / 4，0 / 15 / 10（`chain8`） |
| First Town，1875 砖 | 1 / 1691 / 0 | 0 / 74 / 65 | 131 / 292 / 2，0 / 12 / 11（`chain8-bucket`） |

First Town 的 1691 次 Twirl 有 1503 次落在识别出的同速段之外；只改同速段的模板处理不了大多数 Twirl。

- 保持整谱有效 BPM 单调，首个变速也计入。持续同速段固定 BPM，并保持可辨认的重复排列；窗口切分不重置排列相位。输入是原始 ticks，重读后砖数相同、逐砖最大误差 ≤ `0.001 ms`、loader 无错误。
- `Pause` 只用于有静音证据的间隔，计入事件和持续时间预算；禁止把长常规拍或高低交替节奏批量标成暂停。单个偏拍、暂停、数值抖动与搜索窗口本身都不构成变速理由。
- First Town 第 367–398 砖的间隔约 `44.118 ms`，当前 `94.444 BPM` 对应几何转角 `±167.5°`。按 `rotation = gapMs × 3 × BPM / 1000`，这段要把几何转角压到 `≤90°`，需要至少 `680 BPM`。它前后的第 187、782 砖各有约 `705.882 ms` 的普通间隔；按现有 `300°` 播放旋转上限，各自的 BPM 上限约为 `141.7`，就算上限放宽到 `360°` 也约为 `170`。两侧都比中间所需 BPM 低，所以按当前普通拍的表达方式，移动分段线不能让这一段在单向变速下达到 `90°`。`90°` 是可行性探针，不是所有转角的硬上限。
- 比较统一使用完整谱砖号。报告里区分播放旋转和几何转角、原始折线和 `PositionTrack` 放置后折线。外圈风格按半径轨迹、共享乐句窗口的主方向推进和转场对照；`rmax` 只做辅助。

## 优先验证的回归

1. 快段夹在两个不允许暂停的慢拍之间：报告上行、下行各自受限的位置，不为满足目标制造变速往返。
2. 慢但均匀的一段、末尾孤立静音、单个偏拍：保持慢段原节奏；孤立静音可用精确暂停；偏拍不拆定速，也不丢时值。
3. 两个节奏密度相似、但重复音型不同的乐句：允许有节奏证据的转场，同一组重复音型不被窗口、单点噪声或轻微计时差拆开。
4. 同速排列跨窗口、跨近直线或靠近收尾：符号相位和 Twirl 奇偶状态续接，导出与重读后的排列一致。
5. 分段或候选改变后重放旧模型决策：候选签名不一致时记录拒绝，用同预算规则回退，回退路线也经过几何检查。

### 任务一：把限制 BPM 的间隔记录下来

**文件：** `src/adofai_layout/speedplan.py`、`scripts/seat_routes_round.py`、`tests/test_rhythm_sections.py`。沿用 `plan_sections(...) -> tuple[list[Slot], dict]`，只在试验报告增加 `tempo_constraints`；`pieces` 内部仍是 0 起始的半开 gap 区间，报告砖号为 `gap_index + 1`。

- [ ] 写 `test_tempo_constraints_bracket_dense_run`：对「`[705.882] × 8 + [44.118] × 32 + [705.882] × 8`」验证第 9–40 砖的 `90°` 目标无法在两个普通慢段间单向实现；分别报告两个方向的限制点，且没有 Pause。
- [ ] 复用 `plan_sections` 原有旋转、Pause 判定和候选排除条件。报告每段实际 BPM、合法候选范围、最紧的间隔（砖号、ms、所需旋转、暂停资格及原因）、大弯数、选取或回退理由；同速段另报目标转角对应的 BPM 范围。在单向可达路径中检查可行性；候选采样查无解和连续范围已证明无解分别标记。Twirl 用重读的事件为准，按同速段内外拆账。
- [ ] 跑 `python -m pytest -p no:cacheprovider -q tests/test_rhythm_sections.py`；再跑两首旧参数的诊断，确认导出谱不变，First Town 第 367–398 砖能追到前后限制，与现有统计对齐。

### 任务二：先比较混合节奏段的分界和定速

**文件：** `src/adofai_layout/segment.py`、`src/adofai_layout/speedplan.py`、`tests/test_rhythm_sections.py`。沿用 `section_bounds(gaps, *, split=True)` 和 `section_windows(pieces, size=96)`；两者职责不合并。

- [ ] 增加固定回归：开头/结尾静音、等速段中的一个偏拍、两组 `AB` 节奏（例如 `[60, 120] × 12` 接 `[60, 90] × 12`）、持续慢拍。验证不切出孤立的定速段；切分实验只在持续密度或重复音型变更的位置提供边界；最后停顿不强迫前段减速。
- [ ] 做三组对照：A＝当前锁速版，B＝只变节奏边界，C＝沿用 B 的边界再改候选。候选保留当前方案与可行的恒速路径，另外从主间隔、重复音型和相邻段共享 BPM 生成有限备选；单向 DP 继续检查每个 gap 的精确时值与可用旋转。对候选用大弯占比、重复单元推进下界/估计和可实现的 Twirl 下界排序，再对排名前 **3** 条全谱速度方案做真实几何搜索。无法达到局部目标时把限制点写入报告，不提高暂停预算来掩盖。
- [ ] 从当前 Pause 判定起步；只对有独立静音证据的少数间隔做对照（比较前后两侧的节奏，排除周期性长短拍）。每加一个 Pause 都记录时长与其解除的限制。`300°` 上限在主对照保持一致；放宽旋转上限若有必要，只作为单独消融。
- [ ] 两首开发谱用同一个几何搜索预算，比较 A/B/C。优先看 First Town 混合段的 Twirl 和大弯是否一同下降，且 `far`、微交叉、Pause 没接收被转移的代价。若严格约束仍触到上界，留下可行性报告和最佳合法结果，作为是否另开节奏编码实验的依据。

### 任务三：在可行的 BPM 下选择可重复且有推进的排列

**文件：** `src/adofai_layout/skeleton.py`、`src/adofai_layout/rhythm.py`、`tests/test_rhythm_sections.py`。沿用 `Slot`、`SkeletonOptions`、`skeleton.layout` 和 `build_with_pause`；试验先保持既有交替样式作为对照。

- [ ] 固定任务二选出的 slots。枚举可实现的直行、交替斜线以及 4/8 砖短单元；符号只能决定朝向，不能更改定速下的播放旋转。先检查单元首尾衔接、连续重复后的投影推进、闭合和真实 Twirl，再考虑能否与前后乐句接上。测量主方向上的位移与回退，允许斜线及乐句转场的有意弯折。不能把接近折返的锯齿仅因规律整齐而评为高分。
- [ ] 为跨过第 96 砖的重复排列写回归：同一单元周期与相位持久，包含近直线的单元，Twirl 状态与重读后一致。扩展 `chart_from_ticks` 的重读验证为核对所选单元和相位，保留有效 BPM、单向和漂移校验；不能继续假定所有单元都必须逐砖反号。untangle 不能只镜像半个受保护单元。
- [ ] 使用同一速度方案、同一搜索预算比较固定交替和短单元；如果靠改变入口 Twirl 状态或用更长单元拿到更少 Twirl，必须同步报告局部微交叉、闭环和主方向推进。前缀比较保留真实线路，路线退化时回到对应的严格对照并记录原因。

### 任务四：全谱复验、几何门槛与模型对照

**文件：** `scripts/seat_routes_round.py`、`tests/test_seat_routes.py`；产物写入 `output/rhythm-sections-v2/`。保留当前 `output/rhythm-sections/` 和基线 `output/seat-routes/` 用于重放。

- [ ] 以同样的分段、合法 slots 和候选预算对比 beam、规则与（有新签名决定时）模型。先设 `width=12 / keep=5`，chain 作为单独实验固定 `chain=8`，不能把增加预算的收益算给排序策略。对规则/模型分歧保存同前缀、同候选、等预算续接的实际结果；记录拒绝、回退及备选检查。
- [ ] 两首全谱重新导出并重读，运行 `python -m pytest -p no:cacheprovider -q -rs`。每臂报告段界、逐段 BPM、SetSpeed/Twirl/Pause、Pause 总时长、计时、loader、far/总交叉/微交叉、主方向推进和半径轨迹。同机同配置至少测 5 次整谱耗时，记录中位数与样本数；模型晋级前另按原设计记录中位数及 P95。
- [ ] 保留双重比较：实验硬门是路径合法、逐砖时间、单向变速和同速排列；First Town 的既有工程目标是 `SetSpeed ≤64 / Twirl ≤312 / far ≤40`。替换开发基线还要求同口径 `far=0`，且总交叉、微交叉不增加（Side Story `15/10`；First Town `12/11`），同砖号窗口确认外圈路线与转场可接受。未达标的谱只标为实验结果。复核片段优先选 First Town 第 367–398 砖及含第 187、782 砖的上下文，提供整谱 `.adofai` 和起讫砖号。
- [ ] 确定性版通过后才评价模型是否值得用。新候选重新签名；模型需通过未见来源的盲测、同前缀对照、计时与 loader 校验，同候选预算的 CPU 中位耗时 ≤ 原流程的 `1.10×`（见既有模型设计）。未满足任一门槛时保留当前默认。

现有脚本的对照复现命令（从仓库根目录执行；输出目录独立于已验收基线）：

```powershell
python scripts/seat_routes_round.py --ticks data/ticks/side-story.txt --bpm 340 --tempo-plan sections --width 12 --keep 5 --policies beam,bucket,preview,chain8 --out-dir output/rhythm-sections-v2/control --json output/rhythm-sections-v2/control/side-story.json
python scripts/seat_routes_round.py --ticks data/ticks/first-town.txt --bpm 170 --tempo-plan sections --width 12 --keep 5 --policies beam,bucket,preview,chain8-bucket --out-dir output/rhythm-sections-v2/control --json output/rhythm-sections-v2/control/first-town.json
```

**遇到约束冲突时的决定：** 如果某个急密段被前后不可用 Pause 的间隔夹住，先查是否确实有静音或其余合法节奏表达能解除限制。若在当前支持的表达下仍不可行，交付具体砖号和冲突区间。是否允许仅在已确认的段落边界反向变速，是另一个产品决定；本轮按整谱单向执行。
