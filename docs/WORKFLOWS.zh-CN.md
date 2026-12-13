# 常用工作流与命令参考

以下命令以仓库根目录为当前路径，适用于 PowerShell；Python 版本按项目声明为 **3.10 或更新**。请通过 `python -m adofai_layout.cli <命令> --help` 查看当前参数。

## 1. 安装

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

核心基础包在 `pyproject.toml` 中没有强制第三方运行依赖。不同功能按需安装：

```powershell
# MCP server
.\.venv\Scripts\python.exe -m pip install -e ".[mcp]"

# NumPy 几何/整段布局辅助
.\.venv\Scripts\python.exe -m pip install -e ".[section-layout]"
```

BDG 插件导出说明见 <https://github.com/beat-data-generator/bdg_plugin_adofai_layout_ai>。插件使用本机安装的 CLI，不会下载代码或复制音频；同刻踩点会生成顺序伪押，需另行在 ADOFAI 中检查砖面。

测试额外需要 pytest；某些训练、绘图、GPU 或 Transformer 实验还需要项目没有统一声明的开发依赖。请针对具体脚本核对，不建议把整个研究环境当作最小用户安装要求。

源码仓库内运行也可以设置：

```powershell
$env:PYTHONPATH = "src"
py -3.12 -m adofai_layout.cli --help
```

## 2. 合成演示和分析关卡

```powershell
adofai-layout demo --out output/demo
adofai-layout analyze path\to\level.adofai --out output/analyze
```

分析输出包括结构性指标 JSON 和 SVG 预览。分数是代理指标，不是已验证的玩家偏好分数。

## 3. 从 JSON 时间戳生成演示谱

输入可为毫秒数组，也可使用 `timestamps_ms`、`timestamps`、`points` 字段：

```json
[0, 400, 800, 1200, 1600]
```

```powershell
adofai-layout generate `
  --timestamps examples\timestamps_400ms.json `
  --bpm 100 --pattern rosette `
  --out output\rosette.adofai
```

时间戳必须严格递增。`generate` 是简单候选生成接口；对真实歌曲提取的 tick 文本，见下一节。

## 4. 从拍点文本生成谱面

文本文件每行写一个以毫秒为单位的时间戳。仓库包含 First Town、Side Story 等实验 tick 文件；使用或再分发相关音乐/谱面前必须确认权利。

```powershell
adofai-layout from-ticks `
  --ticks data\ticks\side-story.txt `
  --out output\side-story `
  --pipeline segmented `
  --orthogonal
```

参数细节：

- `--bpm` 缺省时根据时间间隔推断。
- `--pipeline segmented` 按节奏段规划；`grid` 是另一套逐格规划路径。
- `--side-pattern` 控制转向方向模式；它不等同于 Twirl 本身。
- `--pause-min-beats` 控制何时将时间间隙编码为 Pause。
- `--song`、`--song-file` 设置元数据和音频文件名。音频应在目标游戏认可的位置，并检查输出偏移。
- `--orthogonal` 偏好横/竖方向，并非强制所有转角都为直角。
- `--untangle-passes` 等参数控制可选的几何修正；修正后仍需复核。

整谱分段搜索是另一个研究 CLI：

```powershell
py -3.12 scripts/section_search.py --help
py -3.12 scripts/section_search.py `
  --ticks data/ticks/first-town.txt --bpm 170 `
  --policies greedy --budget 8 `
  --stroke-lookahead --diverse-handoffs --price-tiny-loops --keep-ring-windows
```

该脚本的参数较多，且实验结论/阈值未必适合另一首歌。先用小输入和独立输出目录试跑，不要覆盖原谱。

## 5. 导出后检查和对比

```powershell
py -3.12 scripts/validate_chart.py output\side-story\chart.adofai
```

如需画同拍比较，`compare_section_layout.py` 要求所有候选和 tick 数量/时间匹配：

```powershell
py -3.12 scripts/compare_section_layout.py `
  --ticks data/ticks/first-town.txt `
  --chart baseline output/first-town-section-layout-v6/first-town-section-layout-v6.adofai `
  --chart candidate output/candidate.adofai `
  --span 1315 1535 --span 1580 1657 `
  --shared-scale --out output/comparison/hits
```

绘图文件名由 `--out` 决定，脚本会输出 PNG 与 JSON。tile-strip 仅为可见性近似，不是 ADOFAI 实际渲染或物理碰撞结果。

## 6. 本地数据、训练和偏好反馈

只使用自己有权处理的数据。完整流程示例：

```powershell
# 可选：从本地 archive 导入；不会在线抓取
adofai-layout import-archive --root downloads --out data/good --manifest data/import_manifest.jsonl

# 预览筛除重复和过短谱面
adofai-layout curate --root data/good --rejected data/rejected `
  --manifest data/curated_manifest.jsonl --min-tiles 64 --dry-run

# 去掉 --dry-run 才真正移动筛除项
adofai-layout curate --root data/good --rejected data/rejected `
  --manifest data/curated_manifest.jsonl --min-tiles 64

# 建特征清单、训练模型
adofai-layout ingest --root data/good --out data/good_manifest.jsonl
adofai-layout train --positives-manifest data/good_manifest.jsonl `
  --dataset data/training.jsonl --out models/taste.json --feature-set shape

# 做盲 A/B 选择，并训练个人偏好层
adofai-layout ab --manifest data/good_manifest.jsonl --out output/ab --pairs 40
adofai-layout personalize --choices data/ab_choices.json `
  --manifest data/good_manifest.jsonl --base models/taste.json `
  --out models/taste_personal.json
```

`curate` 不带 `--dry-run` 会移动文件；运行前应先检查输出摘要、备份重要数据。模型及本地数据默认不会随 Git 发布。

## 7. MCP 客户端

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[mcp]"
.\.venv\Scripts\python.exe -m adofai_layout.mcp_server
```

MCP 服务默认经 stdio 启动。客户端配置中 `command` 应指向虚拟环境 Python，`args` 为 `-m adofai_layout.mcp_server`；工作目录、输出目录和文件授权由客户端配置决定。不要把任意本机文件路径开放给不受信任的 MCP 客户端。

## 8. 可复现运行记录

提交研究结果前保存命令、输入文件哈希、Python 版本、随机种子、依赖/模型哈希、输出哈希、时序误差和所有硬门槛结果。至少运行：

```powershell
python -m pytest -q
py -3.12 scripts/validate_chart.py path\to\candidate.adofai
```

并在 ADOFAI 游戏内打开谱面，确认版本兼容、音频与偏移、Pause/事件呈现和真实砖面观感。离线检查不能替代实机验收。

