# AutoCOC

**[活动赠兵一字划](docs/event-line.md)** 保留现有配兵，进战斗后只投额外赠送的一组兵。每次只搜一位对手，最多花 1,800 金币。不筛资源，不调用模型，不接部落竞赛。

**[离线回放和整轮演示](docs/offline-replay.md)** 用历史原图复核页面，或用模拟设备运行日常队列和战前固定计划。没有接入实机入口，旧版短测仍暂停。

**[工具体检与验收](docs/tool-reliability.md)** 可从桌面「运行前检查」或命令行 `run --preflight` 检查当前方案。新验收使用独立台账。离线变体可用率未达标，先做只读核对，暂停付费试打。

Windows 和 MuMu 上的《部落冲突》日常助手。你可以在桌面窗口安排任务、调整刷资源条件，运行后查看战果、三种资源的收支和停止原因。

**[单轮日常](docs/single-round.md)** 支持指定的 MuMu 实例 1 和中文国际服 19.32.21。双击 [单轮日常.cmd](单轮日常.cmd) 按本机配置运行一次，只搜一位对手，最多花 1,800 金币。先预演可在 PowerShell 运行 `& .\单轮日常.cmd --dry-run`。桌面「单轮日常」和命令行 `run --daily-once` 默认允许两次预览。

预设按收集、请求援军、检查配兵、打一场、回村核账、检查捐兵的顺序执行。需要现成的 10 雷龙、3 天使、2 法师和 2 弓箭手。完整结果见[当前进度](docs/PROGRESS.md)。仍需有人照看，未做长期无人值守验收。

**[雷龙清边与部落竞赛](docs/hybrid-ui.md)** 为可选功能。先离线预演[示例队列](docs/examples/hybrid-daily.toml)。新打法在战前最多请求一次[DeepSeek 选边](docs/deepseek-hybrid.md)，本地核实落点、两端清边和中段投放。竞赛可先只读，再按本期画面校准。能否在当前账号使用见[验证记录](docs/PROGRESS.md)。

默认日常不调用在线模型。战前判断、活动选卡和[异常弹窗建议](docs/planning/exception-recovery.md)分别启用。实机操作可能消耗游戏金币，首次接取挑战会绑定本期部落。[Supercell 公平游戏政策](https://supercell.com/en/safe-and-fair-play/)禁止游戏自动化，存在永久封号风险。

## 先离线预演

使用 Windows、带 Tk 的 Python 3.12 或更新版本。在项目根目录打开 PowerShell。已有可用虚拟环境和本机配置时，直接运行最后一条。

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { py -3 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
if (!(Test-Path .\config.toml)) { Copy-Item -LiteralPath .\config.example.toml -Destination .\config.toml }
.\.venv\Scripts\python.exe -m autococ.cli run --config config.toml --routine routine.example.toml --once --dry-run
```

也可以双击 [启动AutoCOC.cmd](启动AutoCOC.cmd)。桌面窗口默认离线预演。命令行请显式保留 `--dry-run`，[示例基础配置](config.example.toml)里的 `dry_run` 为 `false`。预演只检查配置、任务编排和报告，既不连接游戏，也不会增加真实收益。

[日常示例](routine.example.toml)默认启用收集、请求和刷资源。`--once` 将每个对战任务限制到一场。示例未包含独立配兵检查，与固定单轮预设相互独立。

## 连接游戏前

- 指定本机 MuMu 实例、ADB 路径与目标设备，先核对游戏版本、语言、画面、军队和识别素材。需要双指缩放的打法还依赖 MuMu 原生通道。
- 实机执行会操作游戏，搜敌会消耗游戏资源。旧版本模板、活动配置和试点参数有明确适用范围。不要把它们当成通用配置。
- 文字与数字由本地 RapidOCR 读取。战术模型和外部决策默认关闭。不要提交 `config.toml`、桌面设置、凭据、原始截图、运行报告或训练数据。

## 常用入口

[当前进度](docs/PROGRESS.md) · [桌面操作](docs/DESKTOP.md) · [任务与打法](docs/DAILY_ASSISTANT.md) · [验收标准](docs/ACCEPTANCE.md) · [开发指南](docs/developer-guide.md) · [文档目录](docs/README.md)
