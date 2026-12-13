# 外部集成

BDG（Beat Data Generator）配套导出插件不再放在本仓库内，源码、Issue 和发布由组织仓库维护：

- 插件仓库：<https://github.com/beat-data-generator/bdg_plugin_adofai_layout_ai>

本仓库负责插件依赖的 Python 后端命令：

```powershell
adofai-layout bdg-export --request request.json --out chart.adofai
```

该命令读取版本化的 BDG 导出请求，生成并复核 `.adofai`。插件通过本机进程调用它，不下载代码、不修改 BDG 工程，也不复制音频。

相关文档：

- [BDG 伪多押导出设计](../docs/superpowers/specs/2026-12-11-bdg-pseudo-multipress-export-design.md)
- [实现计划](../docs/superpowers/plans/2026-12-11-bdg-pseudo-multipress-export.md)
- [工作流与命令](../docs/WORKFLOWS.zh-CN.md)
