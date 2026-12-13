# ADOFAI Layout AI

**面向《冰与火之舞》（A Dance of Fire and Ice）的谱面布局研究与生成工具。**

它不仅把一串时间戳写成 `.adofai`：项目尝试在命中时间不变的前提下，探索转向、速度事件和空间路线的组合，并提供几何分析、候选比较与偏好学习工具。当前评分仍是结构性代理，**不等同于已校准的人类审美**；自动结果需要人工比较和游戏内验收。

> 项目仍在研究开发阶段，接口和实验脚本可能变化。当前工作树的详细历史实验记在 [开发研究记录](docs/DEVELOPMENT_NOTES.md)；它包含英文原始 README 的完整归档，实验数据不应被当作跨歌曲保证。

## 文档导航

- [架构与数据流](docs/ARCHITECTURE.zh-CN.md)：核心模块、职责边界、数据流和项目限制。
- [常用工作流与命令](docs/WORKFLOWS.zh-CN.md)：安装、演示、从拍点生成、数据训练、MCP 和验证。
- [插件化可行性评估](docs/PLUGIN_DESIGN.zh-CN.md)：适合的扩展点、建议接口、安全边界和实施阶段。
- [文档索引](docs/README.md)：全部文档、研究记录和仓库结构。
- [BDG 导出插件](https://github.com/beat-data-generator/bdg_plugin_adofai_layout_ai)：从 Beat Data Generator 导出 ADOFAI 谱面，含顺序伪多押说明。
- [数据目录说明](data/README.md)：本地谱面数据的导入与训练流程。
- [时间戳示例说明](examples/README.md)：示例输入格式。
- [排序器设计记录](docs/superpowers/specs/2026-12-06-small-layout-ranker-design.md)：一项实验模型的设计与晋级条件。

## 主要能力

| 能力 | 当前入口 | 输出/说明 |
|---|---|---|
| 分析已有谱面 | `adofai-layout analyze` | 结构指标 JSON 与 SVG 预览 |
| 从 JSON 时间戳生成演示候选 | `adofai-layout generate` | `.adofai`、SVG、指标文件 |
| 从毫秒拍点生成布局 | `adofai-layout from-ticks` | 节奏段/网格规划、时序诊断和谱面输出 |
| 生成或比较同节奏布局 | `adofai-layout compose` | 候选排序及人工可查看的对照页 |
| 改善现有布局 | `adofai-layout refine` | 在现有代理分数下做局部方向调整；不是审美保证 |
| 数据导入、清理和训练 | `import-archive`、`curate`、`ingest`、`train` | 仅处理你有权使用的本地谱面 |
| 个人偏好与 MCP | `ab`、`personalize`、可选 MCP server | 人工 A/B 选择、个人排序模型和 MCP 工具 |
| 实验级整谱搜索 | `scripts/section_search.py` 等 | 研发脚本；参数/依赖/效果不保证稳定 |
| BDG 配套导出 | [bdg_plugin_adofai_layout_ai](https://github.com/beat-data-generator/bdg_plugin_adofai_layout_ai) | 独立 BDG API v2 插件；本机 CLI；顺序伪押，不是同时按键 |

可执行命令以安装后的 `adofai-layout --help` 为准。当前公开 CLI 是核心包入口；脚本不是一个稳定的通用插件 API。

## 快速开始

要求 Python **3.10+**。基础包在 `pyproject.toml` 中没有强制运行依赖；测试、几何搜索、MCP 和研究模型按需安装额外依赖。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .

# 查看命令
.\.venv\Scripts\adofai-layout.exe --help

# 运行合成演示
.\.venv\Scripts\adofai-layout.exe demo --out output/demo

# 分析自己的关卡
.\.venv\Scripts\adofai-layout.exe analyze path\to\level.adofai --out output/analyze
```

如未在 Windows 上，使用 `pip install -e .` 安装，再运行 `adofai-layout --help`。也可按[工作流文档](docs/WORKFLOWS.zh-CN.md)设置源码路径。

### 从拍点文本生成

输入是每行一个以毫秒为单位的命中时间。请先确认时间戳严格递增，BPM 可显式给出或由程序推断：

```powershell
.\.venv\Scripts\adofai-layout.exe from-ticks `
  --ticks data\ticks\side-story.txt `
  --out output\side-story `
  --pipeline segmented `
  --orthogonal
```

这会依据节奏段构造候选；`--orthogonal` 是布局偏好，不意味着所有转角都强制为 90 度。更复杂的整谱实验见 `py -3.12 scripts/section_search.py --help`。

### 可选依赖

```powershell
# MCP 集成
.\.venv\Scripts\python.exe -m pip install -e ".[mcp]"

# NumPy 布局/几何搜索
.\.venv\Scripts\python.exe -m pip install -e ".[section-layout]"
```

并非所有训练、GPU 或 Transformer 实验都有统一的可选依赖组；运行前查看对应脚本。生成输出通常写入 `output/`，该目录默认被 Git 忽略。

## 项目如何工作

简化的数据路径如下：

```text
.adofai ──> parser ──> Chart ──> 时序 / 几何分析 ──> 指标、SVG、候选比较

命中时间 ──> 节奏网格与速度规划 ──> 段落/方向路线搜索
                                     ──> 候选硬性检查 ──> 导出 .adofai
```

关键区别是：**命中时刻、旋转、几何转向和 Twirl 状态相关，但不是同一个量。** 导出前后的文件都要重新计算时序；仅有一个较高模型分数不够证明文件可玩。

源码按功能分层：

- 格式/状态：`model.py`、`parser.py`、`settings.py`、`loader_check.py`。
- 节奏/计时：`rhythm.py`、`grid.py`、`speedplan.py`、`timing.py`、`segment.py`。
- 路线/布局：`skeleton.py`、`seat.py`、`seat_routes.py`、`lane_layout.py`、`section_plans.py`、`untangle.py`。
- 分析/评分：`geometry.py`、`geometry_fast.py`、`shape.py`、`metrics.py`、`dataset.py`、`train.py`、`preference.py`。
- 集成入口：`cli.py`、`mcp_server.py`。

更多职责、限制和数据/模型流程见[架构文档](docs/ARCHITECTURE.zh-CN.md)。

## 插件化可能性

仓库**目前没有第三方插件加载系统**。但布局策略、候选排序、节奏分段、评分和渲染已有一定模块边界，未来可以逐步抽象。建议先让布局策略实现一个小型 Python Protocol，由核心统一做时序、几何与加载检查；确认接口在至少两个独立实现中稳定后，再考虑通过 Python entry points 加载外部包。

不建议现在就构建大型 hook 框架，也不建议允许插件直接绕过校验写 `.adofai`。Python 插件能执行任意本机代码，entry points 不是安全沙箱。完整评估和建议契约见[插件化文档](docs/PLUGIN_DESIGN.zh-CN.md)。

## 验证

```powershell
python -m pytest -q
py -3.12 scripts/validate_chart.py path\to\candidate.adofai
```

测试可以验证项目定义的代码行为；离线检查不能替代在 ADOFAI 实际版本中打开谱面。还应检查音频、偏移、Pause/事件和真实砖面显示。

## 数据、版权与隐私

- `import-archive` 只处理用户提供的本地 `.zip` / `.adofai`，本项目不提供在线抓取流程。
- 只导入、训练、发布你有权使用或再分发的数据；不要将本机私人谱面、音频或训练语料无意间提交到仓库。
- 部分实验数据和谱面可能来自第三方。仓库存在不代表作者拥有其版权，也不自动授权再发布。
- 本仓库只发布代码与文档；`data/classic`、`data/policy*`、`data/ticks`、`output/`、`models/` 和示例谱面已从发布范围排除。
- 代码采用 [MIT 许可证](LICENSE)；第三方谱面、音频、图片和数据集不自动适用该许可证，需分别核查来源与再分发权限。
- MCP 或本地命令可能读取用户指定路径；只对可信客户端开放文件访问。

## 项目状态与限制

- 项目目标是布局研究与候选生成，不是从音频端到端自动制谱服务。
- `metrics.py` 的形状、流畅度和整体分数是工程代理，不是用户审美真值。
- 训练数据、负例生成和评测划分会影响分数；特定模型/AUC 不等于真实谱面偏好或跨歌曲泛化。
- 几何间距及矩形 tile-strip 是可见性代理，不是游戏实际砖面、物理碰撞或实机截图验证。
- 整段搜索和很多 `scripts/` 文件属于研究原型，对特定歌曲/节奏可能失败。
- 暂无足够的盲测偏好、跨来源评测和实机验证证据，不能把排序模型描述成已晋级的自动布局器。
- Python 包版本是 `0.1.0`；目录中的历史指标只应结合对应实验记录理解。

## 面向贡献者

欢迎报告 bug、提交测试、补充文档或提出扩展场景。提交算法改动时，请尽量附上可复现命令、输入摘要、随机种子、输出哈希、导出加载检查和命中偏差。涉及谱面风格时，提供相同命中时刻的盲比对比单一汇总分更有帮助。

在添加第三方训练数据、样例谱或二进制模型之前，请先确认许可与来源，并说明是否允许公开分发。

## 发布前清单

代码与文档已整理为可公开发布的快照，数据文件按版权与体积原因排除。后续维护者仍需：

1. 在修改 `LICENSE` 前确认版权归属；第三方谱面、音频、图片、数据和模型始终单独核查。
2. 检查 `git status --short` 和 `git ls-files`，确认只提交计划公开的文件；`.gitignore` 不会替代审查。
3. 不要公开 `data/` 中的谱面/tick/实验文件、训练集或 `models/`。
4. 核验 README 中所有命令、目录、依赖组和数据统计；不同运行环境的可选依赖并不齐全。
5. 执行测试、谱面离线检查，并对代表性输出做 ADOFAI 实机加载验收。
6. 保持 GitHub About、主题标签、贡献政策与远端配置同步。

---

其他说明：[贡献指南](CONTRIBUTING.md) · [架构与数据流](docs/ARCHITECTURE.zh-CN.md) · [命令工作流](docs/WORKFLOWS.zh-CN.md) · [插件化评估](docs/PLUGIN_DESIGN.zh-CN.md)。（技术文档以中文为主；历史研发记录保留英文原文。）
