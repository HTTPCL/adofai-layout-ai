# 文档索引

本目录收录项目设计、工作流、插件评估与研究记录。根目录 [README](../README.md) 是项目入口。

## 使用与架构

| 文档 | 内容 |
|---|---|
| [架构与数据流](ARCHITECTURE.zh-CN.md) | 核心模块、职责边界、数据流、测试和技术限制 |
| [常用工作流与命令](WORKFLOWS.zh-CN.md) | 安装、生成、分析、训练、MCP、BDG 导出和验证 |
| [插件化可行性评估](PLUGIN_DESIGN.zh-CN.md) | 可扩展点、接口建议、安全边界、分阶段路线 |
| [贡献指南](../CONTRIBUTING.md) | Issue、测试、数据许可和贡献要求 |

## BDG 配套导出

- 插件仓库：<https://github.com/HTTPCL/bdg_plugin_adofai_layout_ai>（暂存于个人账号，计划转移至 `beat-data-generator` 组织；GitHub 会重定向旧链接）
- 设计与实现计划：[设计说明](superpowers/specs/2026-12-11-bdg-pseudo-multipress-export-design.md) · [实现计划](superpowers/plans/2026-12-11-bdg-pseudo-multipress-export.md)
- 本仓库提供 `adofai-layout bdg-export` 后端命令；插件本身在组织仓库中独立维护。

## 研究记录

| 文档 | 内容 |
|---|---|
| [历史开发记录](DEVELOPMENT_NOTES.md) | 原英文 README 的完整归档；实验数值只对当时本地数据有效 |
| [小型布局排序器设计](superpowers/specs/2026-12-06-small-layout-ranker-design.md) | 候选排序模型的设计与晋级条件 |
| [意图驱动布局计划](superpowers/plans/2026-12-07-intent-driven-layout.md) | 后续整谱布局实验的任务记录 |
| [排序器预训练计划](superpowers/plans/2026-12-06-small-layout-ranker-pretraining.md) | 预训练阶段的实验记录 |

## 数据与示例

- [数据目录说明](../data/README.md)：本地谱面导入与训练流程。
- [时间戳示例说明](../examples/README.md)：示例输入格式。
- 本仓库不附带第三方谱面、音频、训练集或示例谱面；请自行确认数据再分发权利。

## 仓库地图

```text
src/adofai_layout/       Python 核心、CLI 和 BDG 导出后端
tests/                   pytest 测试
docs/                    中文文档、设计与研究计划
examples/                时间戳示例；谱面示例不随仓库分发
integrations/            外部集成入口说明（插件源码在组织仓库）
data/                    本地数据说明；谱面与训练数据不随仓库分发
scripts/                 研究脚本；接口不保证稳定
```
