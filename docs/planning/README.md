# AutoCOC 日常助手规划索引

**[日常界面与自动启动](task-ui.md)** · **[26 项日常验收表](task-ui-acceptance.md)** · [逐日排期](development-roadmap.md) · [状态机与战斗设计](technical-design.md) · [战斗验收与回退](tool-validation.md)

2026-12-29 · 日常任务界面、自动启动与量化验收，方案更新和状态同步 · 项目根目录 `AutoCOC/`。本项目是 Windows 和 MuMu 上的部落冲突日常助手。这里维护需求与计划。已实现行为以同版代码和[开发指南](../developer-guide.md)为准，实机结论以本机对应版本的事件、回执与画面为准。

## 当前安排

**[离线界面样稿](../prototypes/task-ui.html)已认可，正式改版待评审。** 计划在点击「开始本轮」后，按需启动指定 MuMu 和游戏，再完成勾选的日常。先核对[实施计划](task-ui.md)和[量化验收表](task-ui-acceptance.md)。新版桌面实机尚未执行，历史记录不能计为本次通过。

**2026-12-29 限时赠兵走[独立一字划](../event-line.md)。** 额外兵卡按战前配兵与战斗栏的差异识别。饼干皮卡已验证一场，未改普通雷龙预设。下期部落竞赛开放后再验证接取与计分。

常规战斗下一步先复测短暂镜头震动、数量缺读和结算星数的修复。对照时保留中断场次，分别统计投满、自动核账和胜率。昨晚新版十场中七胜、六场自动核账，优先减少需要人工复核的四场。陌生公告恢复仍缺实机样本。

**2026-12-29 已运行[固定计划实机验收](../live-timeline.md)，另有[离线回放](../offline-replay.md)。** 保留现有日常调度。本地识别已知页面、定点操作并核实结果，稳定的陌生非战斗画面才请求 DeepSeek。战前每位对手最多一次规划，覆盖资源、换人、四侧下兵、法术、英雄与技能。开战后按时间表执行，不依赖红线或动态战术判断。新版完成四场短测和各十场交替对照。对照两组各有四场中断，竞赛接取与计分尚待活动入口。

**测试随改动选取。** [验收表](tool-validation.md)区分一次小修、一批改动和新版首次实战。D1–D2 先做失败步骤回放与选测，D9 核对跨模块范围和历史复核。现可按差异选测，复用有完整依据的部分离线测试与回村识别。实机按授权范围执行，先核实设备、账号、未决和账本。

**旧版实机已暂停。** 代码基线 `4de3bdb`。截至 12 月 28 日的旧版短测 2/4，首两场已完成投放和回村核账。竞赛读板有记录，真实接取、计分及连续完成仍待验证。旧场不折算为新版成绩。[现有工具说明](../tool-reliability.md)用于核对旧入口，不用于启动新计划。

## 2026-12-29 桌面改版规划

- 对照 `main@0962588` 与 [PR #97](https://github.com/Jerryszz02/AutoCOC/pull/97)。复查桌面、方案、队列、设备与会话、固定计划、组合 1.5 和赠兵入口。历史依据包括[固定计划记录](../live-timeline.md)、[赠兵单场](../event-line.md)及本机 `reports/event-farm-20261229/挂机报告.md`。单场入口与外层多轮补库分开验收。
- 更新本索引和界面计划，新增量化验收表。沿用[自定义日常](custom-daily.md)、[竞赛](clan-games.md)及[按改动选测](tool-validation.md)。未退役文档。检查使用 `python -B <技能目录>/scripts/audit_planning_docs.py --root <项目根目录>`、验收编号与本地链接核对和 `git diff --check`。本轮不改样稿、产品、配置、根说明、开发指南或发布流程。
- 待确认实施计划和验收规模。实施时再核对本机启动命令、实例占用、当期活动适配、真实机会和可用额度。审批前不接入或开跑。本次不将旧规划中的开机自启和定时调度并入按需启动。

## 2026-12-28 战斗规划维护记录

- 核对 `git status --short --branch`、`git worktree list`、远端默认分支、`git diff --name-only 6005dd0..4de3bdb`。复查页面、公告恢复、混合战斗、模型协议、通用策略及验收代码。旧批证据在本机 `reports/tool-acceptance-20261226/验收报告/`，查最后一次归档及对应事件。历史索引见[进度记录](../PROGRESS.md)。
- 更新本索引、[实施排期](development-roadmap.md)、[技术设计](technical-design.md)、[验收表](tool-validation.md)。在[工具可靠性](tool-reliability.md)、[异常恢复](exception-recovery.md)、[战斗时序](battle-timing.md)、[雷龙打法](electro-dragon.md)、[日常](custom-daily.md)和[竞赛](clan-games.md)标明新旧范围。首版[单轮方案](STAGED_IMPLEMENTATION_PLAN.md)和[早期试点](PILOT_BATCH_0_1.md)仍为历史。无新增或退役文件。
- 12 月 28 日补充选测安排。核对本机上一轮 69 份含通过数和耗时的测试日志及第 40 次运行的复核记录。用主线 `4de3bdb` 的联赛介绍页两项离线测试演示选测，21 个用例通过，含启动约 1.94 秒。仅代表该组合的一次本机耗时。
- 文档检查使用 `python -B <技能目录>/scripts/audit_planning_docs.py --root <项目根目录>` 和 `git diff --check`。本次只写计划，跳过产品代码、配置、根说明、开发指南与发布文档。未恢复实机、外发截图或执行新战术。现有队列、付费保护和账本继续生效。
- 待确认项目为同版缺图、陌生面板与资源区可发送范围、实际法术和英雄、完整计划耗时、合法落点和可用竞赛窗口。分别在走查、协议校验与实测时更新。

## 2026-12-26 历史核对依据

- 核对 `git worktree list`、`git branch -vv`、两份 PR 和源码。主分支为 `f7f19b0`。[PR #15](https://github.com/Jerryszz02/AutoCOC/pull/15) 维护本规划，[PR #16](https://github.com/Jerryszz02/AutoCOC/pull/16) 的实现为 `19c9bc8`，核对时均未合并。纯规划分支不含混合战斗测试。
- 对照设备、会话、兵卡、战斗、模型、队列和验收代码，复查本机样本索引、延迟记录、两份失败报告及独立核账凭据。历史 13 场的 39 帧均在，12 张阵图的联网耗时中位数 1.66 秒。参见[实现分支进度](https://github.com/Jerryszz02/AutoCOC/blob/19c9bc85ff8d427af901f80ff8861c8901b84b93/docs/PROGRESS.md)。
- 按[基线命令](tool-validation.md)在实现分支运行离线测试，514 项和 89 个子测试通过。规划分支检查 `audit_planning_docs.py --root <项目根目录>`、文档链接和 `git diff --check`。本轮没有连接模拟器、调用 DeepSeek 或改产品配置。
- 新增工具改造计划和验收表。同步开发排期、战斗时序、雷龙、竞赛、日常及技术设计。原[公告恢复](exception-recovery.md)、[单轮方案](STAGED_IMPLEMENTATION_PLAN.md)、[试点](PILOT_BATCH_0_1.md)保留，未退役文档。测试和隐私规则随方案维护，不重复拆分。未涉及部署，根说明和使用指南留到实现时同步。
- 待确认的是新样本下的容错范围、实战投放与收益、剩余实机验证安排和当期可用挑战。原 1＋3 未通过，剩余次数不能直接解锁后续批次。历史记录见[进度页](../PROGRESS.md)，单批结论不代替[整体验收](../ACCEPTANCE.md)。

## 过往规划

<details>
<summary>2026-12-24 至 25 日 · 初版估算与离线依据</summary>

下列内容仅反映当时的主分支和旧样本。其后已有 PR #16 的开发、联网测速与实机只读记录。

- [战斗时序](battle-timing.md)记录 Skydive 和 DeepSeek 的官方资料、演示转写及 13 场时间线模拟。逐场比对侦察、最小缩放及下兵边界画面，另复核 52 次投兵消耗观察。战前判断最多用 25 秒，准备期至少留 5 秒。按每个对手的两张侦察图取更早的到期时间，资源达标后初始可用窗口中位数为 14.99 秒。模型延迟仍待测。
- 主分支 `f7f19b0` 用 `python -B -m pytest -q -rs -p no:cacheprovider tests/test_jev.py tests/test_prepared_battle.py tests/test_preparation_countdown.py tests/test_vision_timing.py tests/test_battle_vision.py tests/test_line_boundary_wait_real.py tests/test_post_deployment_skill.py` 检查现有截止时间、战前计划及画面识别，112 项和 43 个子测试通过。与下方测试有重叠。
- 对照主分支 `f7f19b0`、[日常入口](../../src/autococ/single_round.py)、[策略执行](../../src/autococ/strategy_execution.py)和[战前选择](../../src/autococ/prepared_battle.py)。核对 [Termynater 的两场示范](https://www.youtube.com/watch?v=d-WrmFzglIQ&t=156s)和 [The Barracks 的图腾教学](https://www.youtube.com/watch?v=QyifP9741tA&t=139s)，将教学步骤、当前配兵的改编、开发估算和单账号试验写入[雷龙计划](electro-dragon.md)。
- 在主分支用 `python -B scripts/daily_evidence.py --combo <本机单批报告>` 重审 12 月 25 日 `005032-555294-09134dde`，`custom_daily_1.5 / PASS`，连续 63 分 41 秒，13 场 3 胜，实际免费求援 3 次。实测版本 `e9c2a6e` 与主分支文件树相同。[进度页](../PROGRESS.md)的待验说明早于这批本地证据。`formal_acceptance=false`，不代表整体验收或新打法通过。
- 核对 13 场的 130 个雷龙落点和时间，离线回放 39 帧的边界检测，另做分批回执模拟和军队页图标对照。主分支运行 `python -B -m pytest -q -p no:cacheprovider tests/test_strategies.py tests/test_strategy_runtime.py tests/test_prepared_battle.py tests/test_single_round.py tests/test_custom_plans.py tests/test_combo.py tests/test_objectives.py tests/test_overlay.py`，197 项与 11 个子测试通过。1 项旧版 `smoke4` 回放因本机缺可选帧跳过。只覆盖既有行为。
- 同步[活动计划](clan-games.md)、[自定义日常](custom-daily.md)和[识图分工](technical-design.md)。本次没有调用 DeepSeek、训练模型、连接模拟器或改产品代码。真实竞赛任务板、自动选卡、在线延迟和新打法收益仍待验证。操作说明和历史记录保留原处。

### 12 月 24 日的离线依据

- 对照 `git diff origin/main..origin/agent/custom-daily-desktop`、[进度读取](../../src/autococ/objectives.py)、[竞赛示例](../examples/clan-games.adapter.toml)和 12 月 23 日 23 份本地实机报告。用模拟输入复核 #14 的混跑限制和额外兵卡保护。本次未连接设备，当前挑战和账号参赛状态待确认。
- 在 `f6f89ba` 用 `python -m pytest -q -p no:cacheprovider tests/test_daily.py tests/test_objectives.py tests/test_objectives_navigation.py tests/test_event_troops.py tests/test_event_rewards.py` 核对现有行为。Windows 默认换行导致一项历史样本校验失败，按 Git 原始 LF 字节重跑后 116 项、66 个子测试通过。#14 已为这两份样本指定 LF。
- 补查本机模型清单、[文字识别](../../src/autococ/ocr.py)和[公告恢复](../../src/autococ/overlay.py)，回放 14 帧含竞赛字样的画面。用 `python -m pytest -q -p no:cacheprovider tests/test_ocr.py tests/test_overlay.py tests/test_objectives.py tests/test_objectives_navigation.py tests/test_event_troops.py tests/test_daily.py` 验证现有行为，118 项、34 个子测试通过，与上一组有重叠。#14 的 `tests/test_custom_plans.py::test_lock` 在临时目录通过。未调用在线模型，任务板识别和新打法尚未实测。
- 新增[战斗与活动计划](clan-games.md)，同步[日常计划](custom-daily.md)、[识图分工](technical-design.md)和本索引。设计、验收与失败处理集中在计划中，未退役文档。未改产品或操作入口，沿用[开发指南](../developer-guide.md)、[进度记录](../PROGRESS.md)及[长期验收](../ACCEPTANCE.md)。实现看对应分支代码，实测看同版报告，历史记录不代表本期状态。

</details>

<details>
<summary>2026-12-22 自定义日常的计划与核对记录</summary>

**[下一阶段计划表 · 自定义日常与定时运行](custom-daily.md)**

2026-12-22 更新，工作模式为自定义日常实施，暂无活动，暂停 1.4。项目根目录为 `AutoCOC/`。AutoCOC 是 Windows 和 MuMu 上的部落冲突日常助手。

### 当时的优先级

| 顺序 | 计划交付 | 状态 |
| --- | --- | --- |
| 1 | 单轮和自定义共用一条队列，支持按库存、满仓、场次和活动进度停止，验证连续运行 | 已接入队列和满仓核账，60 分钟组合及免费发送待验，活动暂停 |
| 2 | 桌面管理多套方案，编辑、预演、运行、停止和查看报告 | 多方案编辑和预演已实现，已验证新版窗口 |
| 3 | 按星期和时间选择方案，启动指定实例，托盘运行，跨天验证 | 计划中 |
| 4 | 独立 EXE、安装包、快捷方式、升级与回退 | 计划中 |

真实捐兵已暂停，保留自己请求援军和默认关闭的异常恢复。下方首版记录中的捐兵安排和「一轮只打一场」仅适用于旧方案。

### 当时的代码和验证依据

- 历史记录（#12、#13 已合并到 f6f89ba）。当时主分支 `62a2128` 已有[可配置队列](../DAILY_ASSISTANT.md)和[桌面编辑器](../DESKTOP.md)。[PR #12](https://github.com/Jerryszz02/AutoCOC/pull/12) 的 `13f77bb` 尚未合并。该分支的固定单轮与自定义队列分别执行。12 月 21 日的实机主流程跑通一次，捐兵检查末帧失败，修复后仅回放通过。详见[该提交的验证记录](https://github.com/Jerryszz02/AutoCOC/blob/13f77bb291ad2cc7e394d273de67e43aeabaee1f/docs/PROGRESS.md)。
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

早期优先训练本地战术模型的路线仍暂停。本轮先改进现有的视觉识别和操作可靠性。仍有用的[战术设计](../reference/VISION_AGENT_PLAN.md)、[采集规则](../reference/VISION_DATA_COLLECTION_PLAN.md)与[训练门槛](../reference/VISION_MODEL_TRAINING_PLAN.md)移到研究资料目录，不作为首版依赖。旧项目参考、逐次验收、暂停交接与历史演示移出当前文档，原文统一从[历史索引](../PROGRESS.md#历史记录)访问。

战前图、活动与陌生弹窗的可发送范围按用途分开核对，见[新版技术设计](technical-design.md)。保留本机调度，不引入数据库或服务端。实现落地时同步索引、进度和相应验收记录。
