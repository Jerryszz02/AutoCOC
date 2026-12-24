# AutoCOC 日常助手规划索引

**[基础战斗、部落竞赛与限时活动](clan-games.md)** · [自定义日常与定时运行](custom-daily.md)

2026-12-24 · 战斗与活动规划 · 项目根目录 `AutoCOC/`。AutoCOC 是 Windows 和 MuMu 上的部落冲突日常助手。基础战斗优先，活动识别同步开发。一个账号和一台模拟器轮流验证各项功能。

## 当前安排

| 优先级 | 范围 | 核对结果与下一步 |
| --- | --- | --- |
| 先做 | 基础战斗 | 70 场历史资源战有 5 场拿星。先回放侦察与投放画面，比较进攻方向和投兵分布，再实测拿星率和每小时资源净收益 |
| 并行开发 | 1.4 部落竞赛 | 主分支 `f6f89ba` 已有旧版已接任务入口。新版先采样和离线读板，基础打法验证后再测已接挑战、自动接取和连续得分。AI 仅为可选评估项 |
| 独立验收 | 1.1–1.3、1.5 和 2 | [PR #14](https://github.com/Jerryszz02/AutoCOC/pull/14) 的 `68e76ef` 有自定义队列、库存目标和桌面多方案，核对时未合并。[独立十场已通过，60 分钟组合及免费发送待验](https://github.com/Jerryszz02/AutoCOC/blob/68e76ef5ffdc7c03f703a80dfd975ca0499730f1/docs/PROGRESS.md)。组合验收单独占用实例 |
| 有活动时 | 1.4 代币与特殊兵种 | 待确认本期任务条件、积分门槛及活动兵栏。先核对进度或兵卡，按类型独立验收。保留旧版隔离 |
| 后续 | 3 定时与托盘、4 打包 | 沿用原计划。真实捐兵仍暂停 |

## 本次核对

- 对照 `git diff origin/main..origin/agent/custom-daily-desktop`、[进度读取](../../src/autococ/objectives.py)、[竞赛示例](../examples/clan-games.adapter.toml)和 12 月 23 日 23 份本地实机报告。用模拟输入复核 #14 的混跑限制和额外兵卡保护。本次未连接设备，当前挑战和账号参赛状态待确认。
- 在 `f6f89ba` 用 `python -m pytest -q -p no:cacheprovider tests/test_daily.py tests/test_objectives.py tests/test_objectives_navigation.py tests/test_event_troops.py tests/test_event_rewards.py` 核对现有行为。Windows 默认换行导致一项历史样本校验失败，按 Git 原始 LF 字节重跑后 116 项、66 个子测试通过。#14 已为这两份样本指定 LF。
- 补查本机模型清单、[文字识别](../../src/autococ/ocr.py)和[公告恢复](../../src/autococ/overlay.py)，回放 14 帧含竞赛字样的画面。用 `python -m pytest -q -p no:cacheprovider tests/test_ocr.py tests/test_overlay.py tests/test_objectives.py tests/test_objectives_navigation.py tests/test_event_troops.py tests/test_daily.py` 验证现有行为，118 项、34 个子测试通过，与上一组有重叠。#14 的 `tests/test_custom_plans.py::test_lock` 在临时目录通过。未调用在线模型，任务板识别和新打法尚未实测。
- 新增[战斗与活动计划](clan-games.md)，同步[日常计划](custom-daily.md)、[识图分工](technical-design.md)和本索引。设计、验收与失败处理集中在计划中，未退役文档。未改产品或操作入口，沿用[开发指南](../developer-guide.md)、[进度记录](../PROGRESS.md)及[长期验收](../ACCEPTANCE.md)。实现看对应分支代码，实测看同版报告，历史记录不代表本期状态。

## 过往规划

<details>
<summary>2026-12-22 自定义日常的计划与核对记录</summary>

**[下一阶段计划表 · 自定义日常与定时运行](custom-daily.md)**

2026-12-22 更新，工作模式为下一阶段规划。项目根目录为 `AutoCOC/`。AutoCOC 是 Windows 和 MuMu 上的部落冲突日常助手。

### 当时的优先级

| 顺序 | 计划交付 | 状态 |
| --- | --- | --- |
| 1 | 单轮和自定义共用一条队列，支持按库存、满仓、场次和活动进度停止，验证连续运行 | 计划中，先接入单轮保护和核账 |
| 2 | 桌面管理多套方案，编辑、预演、运行、停止和查看报告 | 已有基础编辑和报告，多方案管理计划中 |
| 3 | 按星期和时间选择方案，启动指定实例，托盘运行，跨天验证 | 计划中 |
| 4 | 独立 EXE、安装包、快捷方式、升级与回退 | 计划中 |

真实捐兵已暂停，保留自己请求援军和默认关闭的异常恢复。下方首版记录中的捐兵安排和「一轮只打一场」仅适用于旧方案。

### 当时的代码和验证依据

- 主分支 `62a2128` 已有[可配置队列](../DAILY_ASSISTANT.md)和[桌面编辑器](../DESKTOP.md)。[PR #12](https://github.com/Jerryszz02/AutoCOC/pull/12) 的 `13f77bb` 尚未合并。该分支的固定单轮与自定义队列分别执行。12 月 21 日的实机主流程跑通一次，捐兵检查末帧失败，修复后仅回放通过。详见[该提交的验证记录](https://github.com/Jerryszz02/AutoCOC/blob/13f77bb291ad2cc7e394d273de67e43aeabaee1f/docs/PROGRESS.md)。
- 本次核对两个提交的任务定义、桌面和命令行入口、目标读取、容量核账及本地实机报告。于 `13f77bb` 运行 `python -m pytest -q -p no:cacheprovider tests/test_daily.py tests/test_daily_cli.py tests/test_desktop.py tests/test_objectives.py tests/test_single_round.py`，116 项和 39 个子测试通过。仅验证既有离线行为，本次没有重跑实机或访问模型。
- [开发指南](../developer-guide.md)解释代码，[进度页](../PROGRESS.md)记录对应分支的实测范围，[整体验收](../ACCEPTANCE.md)保留完整项目的长期标准。实际运行需核对同版的本地报告和事件。待确认项包括当前版仓库容量入口、可用活动及计分条件、真实免费请求机会、连续运行和跨天表现。
- 新增[计划表](custom-daily.md)，更新本索引和[首版计划](STAGED_IMPLEMENTATION_PLAN.md)的适用范围。[技术方案](technical-design.md)、[异常恢复](exception-recovery.md)和[旧试点](PILOT_BATCH_0_1.md)继续作为参考。测试、调度、发布和回退要求合入计划表，待相应功能落地再补操作手册。本次无文档退役，未改使用说明或产品代码。

</details>

<details>
<summary>2026-12-21 单轮日常的设计和核对记录</summary>

2026-12-21 更新，工作模式为单轮日常开发。项目根目录为仓库根目录 `AutoCOC/`，开发基线为 `62a2128`。

已交付[单轮入口](../single-round.md)与默认关闭的公告恢复。19.32.21 实机已完成一轮必做流程，捐兵扫描后的末帧读数错误和后续修复见[验证记录](../PROGRESS.md)。

### 首版实施计划

| 文档 | 本次处理 | 读者需要核对的内容 |
| --- | --- | --- |
| [单轮日常实施计划](STAGED_IMPLEMENTATION_PLAN.md) | 改写 | 首版步骤、无机会时如何处理、每阶段完成条件及长期验证 |
| [技术方案与成本](technical-design.md) | 更新 | 三种本地识图工具的分工、预算、离线测量和修改位置 |
| [陌生弹窗恢复](exception-recovery.md) | 新增 | 何时求助、允许的动作、恢复条件、隐私、限次和异常测试 |
| [试点记录](PILOT_BATCH_0_1.md) | 标明历史范围 | 仅供查 2026-10-28 的客户端、配兵和[原始证据索引](../evidence/batch01-20261028/README.md) |

## 当前行为和验证

- [开发指南](../developer-guide.md)说明源码结构与现有行为。[日常配置](../DAILY_ASSISTANT.md)和[桌面说明](../DESKTOP.md)描述已存在的入口。[进度与历史](../PROGRESS.md)记录实测范围。[整体验收](../ACCEPTANCE.md)保留长期通过标准。
- 规划时核对 `flow.py`、`session.py`、`recovery.py`、`locator.py` 和 `ocr.py`，查看本机模型并回放一张脱敏旧图。`python -m pytest -q tests/test_recovery.py tests/test_flow.py tests/test_ocr.py tests/test_locator.py` 通过 79 项，另有 27 个子测试通过。这仅验证现有本地代码，未验证拟议的 DeepSeek 功能。
- 已检查[图像输入支持](https://api-docs.deepseek.com/zh-cn/guides/vision/)和[价格说明](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，没有调用模型或上传任何截图。

### 先前整理时的核对

- 上轮核对 `routine_config.py`、`daily.py`、`daily_evidence.py`、`combat.py`、`social.py`、`vision.py`、`ocr.py`、样本清单、历史报告及 GitHub 合并内容。现场状态以相同版本和配置的真实运行报告为准。
- `python -m autococ.cli run --config config.example.toml --routine routine.example.toml --once --dry-run` 模拟了 3 项任务，真实战斗数为 0。`python -m autococ.cli capabilities --config config.example.toml` 可读取本地默认样本目录。
- `python -m pytest -q` 定向运行日常及相关的 24 个测试模块，808 项通过、19 项跳过。跳过项需要可选的本机实机素材或指定回放目录。合并前还对 #8 涉及的 16 个模块做过回归，256 项通过、1 项跳过。两组有重叠，不能相加。旧图子集的计时结果和缺帧限制见[技术方案](technical-design.md)。
- 已通过规划文档审计、仓库内链接和历史快照核对、`git diff --check`。规划时未启动游戏、采集新画面、训练模型或连接外部决策服务。

</details>

## 保留和退役

原先视觉优先的顺序已暂停。仍有用的[战术设计](../reference/VISION_AGENT_PLAN.md)、[采集规则](../reference/VISION_DATA_COLLECTION_PLAN.md)与[训练门槛](../reference/VISION_MODEL_TRAINING_PLAN.md)移到研究资料目录，不作为首版依赖。旧项目参考、逐次验收、暂停交接与历史演示移出当前文档，原文统一从[历史索引](../PROGRESS.md#历史记录)访问。

外部图像请求、权限限制和测试条件见异常恢复方案。新计划采用本机调度，未引入数据库或服务端。功能落地时同步索引、进度和相应验收记录。
