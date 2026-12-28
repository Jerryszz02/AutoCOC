# AutoCOC 开发指南

本页说明代码现状。要确认以后要做什么，请看[规划索引](planning/README.md)。运行行为以对应提交的代码为准，游戏中的表现以[进度页](PROGRESS.md)所列同版本证据为准。

## 如何从入口找到实现

项目是本地 Python 桌面程序，桌面端与命令行共用任务、识别和报告。源码在 `src/autococ/`。没有独立服务端或数据库。

| 入口或操作 | 首先查看 | 容易混淆的地方 |
| --- | --- | --- |
| [离线回放与模拟](offline-replay.md) | `daily_replay.py`、`local_navigation.py`、`panel_recovery.py`、`battle_timeline.py`、`timeline_execution.py`、`offline_round.py` | 使用现有队列预演、局部识别、模型替身和模拟时钟。真实战斗仍用原协议，不能用模拟回执放行实机 |
| 启动与配置 | `gui.py`、`desktop.py`、`cli.py`、`config.py` | 桌面默认预演。命令行读取 `runtime.dry_run`，示例默认值为 false，预演要显式传 `--dry-run` |
| 任务定义和调度 | `routine_config.py`、`flow.py`、`daily.py` | `run_routine` 处理日常队列，`run_profile` 保留旧方案。`--once` 对每个对战任务分别生效 |
| 连接和输入 | `device.py`、`adb.py`、`mumu.py`、`session.py` | 绑定目标设备和显示器。物理截图显示器与逻辑输入显示器要对应。超时不能自动换通道重发 |
| 图像读取 | `vision.py`、`battle_vision.py`、`ocr.py`、`home_evidence.py` | 本机 OpenCV 和 RapidOCR。只使用当前画面实际读到的数值。过期、低置信、被遮挡时拒绝点击 |
| 主村进攻图标 | `home_evidence.CURRENT_ICON_FILES`、`vision.recognize_village_type` | 19.32.21 可显示普通图标或绿勾清单。模板文件名记录初次采集版本，适用版本按允许列表核对。识别和导航证据共用这份列表 |
| 收集和部落 | `village.py`、`social.py`、`donation.py` | 聊天页没有请求、请求界面未支持、执行后无法核实是三件不同的事 |
| 配兵与搜敌 | `combat.py`、`army_navigation.py`、`army_manifest.py`、`unit_catalog.py` | `train` 调用 `inspect_army`。军队页识别不代表战场兵卡已校准，战前还会检查打法和军队 |
| 投放与结算 | `strategies.py`、`strategy_config.py`、`strategy_execution.py`、`deployment.py`、`settlement.py`、`resource_capacity.py` | 区分内置策略与 TOML 动作，分开核实部署数量、胜负、回村和资源变化 |
| 报告与审计 | `reporting.py`、`daily_evidence.py` | 当前组合审计包含活动任务。达到场数限制可能出现 `limited`。战斗计数、任务状态、退出码均不能单独判定一整轮完成 |

## 执行边界

1. `cli.py` 在连接设备之前加载并校验任务及打法。预演走 `_DryRunADB`，不会对设备发命令。图形界面从 `desktop.py` 启动后台任务，停止经协作信号传递。
2. 实机日常先建立 `GameSession` 并确认主村，再按启用的任务顺序执行。普通维护任务失败会终止队列。当前代码针对捐兵窗口未适配，将特定错误转为 `not_supported`，不等同于聊天中无请求。
3. 战斗前检查剩余时间、筛选和目标。动作通过会话检查后执行。兵数、技能或结算验证可能单独失败。已有结算并回村的场次可以进入完成计数，同时任务仍失败。
4. 本地报告为 `reports/run-<run_id>.json` 和同名 Markdown，事件与原图在 `reports/<run_id>/events.jsonl` 和 `frames/`。未知金额保留 `null`。查失败先看任务原因，再按场次和截图核实输入前后差异。

## 文件和环境

- 安装步骤见[项目首页](../README.md)。运行时依赖和命令入口见 [pyproject.toml](../pyproject.toml)。本机核对使用 Python 3.13，测试使用 pytest。
- `assets/` 保存识别模板与版本目录，`strategies/` 保存打法，`scripts/` 是独立工具，`training/vision/` 是可选训练流程。`tests/` 中部分回放依赖本机历史原图。
- `config.toml`、`*.desktop.json`、虚拟环境、原始截图、训练数据、模型权重与运行目录保留在本地。对外只提交适合共享的样本和脱敏摘要。运行历史回执可能保留采集时的旧路径。
- `routine.current-18-647-2.toml` 仍被 `tests/test_daily_evidence.py` 使用。`configs/pilot-batch01-control.toml` 是历史试点参数。两者都有版本限制。
- `capabilities` 读取默认单位样本目录。此次输出 `18.600.7`，没有探测安装的游戏版本。具体版本映射见 `unit_catalog.template_manifest`。不要根据该命令推断现用客户端兼容。
- 新工作树复用其他目录的可编辑安装时，先核对 `autococ.__file__`，必要时让当前 PowerShell 的 `PYTHONPATH` 指向本工作树的 `src`。否则测试可能加载别处的代码。

## 常见修改

| 要改什么 | 同步检查 |
| --- | --- |
| 加一种任务或字段 | 配置校验和序列化、桌面标签与默认选项、CLI 覆盖、日常调度、回执和示例。检查旧配置及预演 |
| 适配新版本 | 分开维护主村、军队页、战场、结算和社交样本。验证版本不符、动画和负例。原始回执不要重写 |
| 调整战斗或收益 | 用同一场的战前、投放后、结算和回村帧核对。覆盖失败后结算、满仓、未知值、重复记录和用户中止 |

在 Windows 开发或测试前按 [AGENTS.md](../AGENTS.md) 持有临时电源请求，结束时释放。以下命令只用示例配置或离线测试。

```powershell
.\.venv\Scripts\python.exe -m autococ.cli capabilities --config config.example.toml
.\.venv\Scripts\python.exe -m autococ.cli run --config config.example.toml --routine routine.example.toml --once --dry-run
.\.venv\Scripts\python.exe -m pytest -q tests/test_daily.py tests/test_daily_cli.py tests/test_social.py tests/test_reporting.py
```

完整离线回归用 `python -m pytest -q`，需核对解释器、跳过项和可选数据。离线通过不能替代[现场验收](ACCEPTANCE.md)。修改上述机制时请在同一个 PR 更新本页、相关使用说明和受影响的验收项。
