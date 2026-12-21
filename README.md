# AutoCOC

Windows 和 MuMu 上的《部落冲突》日常助手。你可以在桌面窗口安排任务、调整刷资源条件，运行后查看战果、三种资源的收支和停止原因。

**当前仍需有人照看。** 历史版本做过自动收集、请求援军、检查军队和实战回村。最近一次有记录的游戏更新后，只重新验证了主村与军队页往返、敌村预览采集等局部流程。完整日常和长时间无人值守尚未验收。

下一步优先让一套固定配兵完成一轮收集、请求、检查、对战和回村核账，遇到可核实的请求再捐兵。详见[实施计划](docs/planning/STAGED_IMPLEMENTATION_PLAN.md)和[技术选型与成本](docs/planning/technical-design.md)。

计划增加[异常弹窗恢复](docs/planning/exception-recovery.md)。正常流程只用本地脚本。用户单独启用后，脚本处理不了的新弹窗才允许向 DeepSeek 发送脱敏局部图。程序仍要在本机确认按钮和操作结果。此功能尚未开发。

## 先离线预演

使用 Windows、带 Tk 的 Python 3.12 或更新版本。在项目根目录打开 PowerShell。已有可用虚拟环境和本机配置时，直接运行最后一条。

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { py -3 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
if (!(Test-Path .\config.toml)) { Copy-Item -LiteralPath .\config.example.toml -Destination .\config.toml }
.\.venv\Scripts\python.exe -m autococ.cli run --config config.toml --routine routine.example.toml --once --dry-run
```

也可以双击 [启动AutoCOC.cmd](启动AutoCOC.cmd)。桌面窗口默认离线预演。命令行请显式保留 `--dry-run`，[示例基础配置](config.example.toml)里的 `dry_run` 为 `false`。预演只检查配置、任务编排和报告，既不连接游戏，也不会增加真实收益。

[日常示例](routine.example.toml)默认启用收集、请求和刷资源。`--once` 将每个对战任务限制到一场。示例未包含独立配兵检查，不能代表拟议中的首版流程。

## 连接游戏前

- 指定本机 MuMu 实例、ADB 路径与目标设备，先核对游戏版本、语言、画面、军队和识别素材。需要双指缩放的打法还依赖 MuMu 原生通道。
- 实机执行会操作游戏，搜敌会消耗游戏资源。旧版本模板、活动配置和试点参数有明确适用范围。不要把它们当成通用配置。
- 文字与数字由本地 RapidOCR 读取。战术模型和外部决策默认关闭。不要提交 `config.toml`、桌面设置、凭据、原始截图、运行报告或训练数据。

## 常用入口

[当前进度](docs/PROGRESS.md) · [桌面操作](docs/DESKTOP.md) · [任务与打法](docs/DAILY_ASSISTANT.md) · [验收标准](docs/ACCEPTANCE.md) · [开发指南](docs/developer-guide.md) · [文档目录](docs/README.md)
