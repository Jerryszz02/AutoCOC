# 部落竞赛读板、接取与计分

## 当前验证范围

客户端 19.32.21 已通过主村、活动列表、竞赛任务板、已接挑战详情、回村核账的只读实测。任务板是图标网格，只有打开详情才能看到完整条件。当前实机正例是一条联机连胜挑战，已识别并保留，未接新任务、开战或领奖。积分变化与连续接取仍只有离线回放。仓库没有可直接用于接取的当期校准文件。

首次接取可能占用部落参赛名额并绑定本期部落。请将只读、已接、首条接取、连续两条的实机验收分别记录。禁止自动领奖、放弃、刷新、续时、花宝石或更换不支持的已接任务。

## 只读取样

1. 使用新版日常队列和同一把运行锁，方案只启用一个 `kind="clan_games"` 任务，选 `games_mode="read_only"`。单个已启用的竞赛任务也可用 `--games-mode read_only` 覆盖。首次取样关闭 `hybrid_ai.activity_enabled` 并且不放校准文件。预演不会进入游戏，实际读板会进行页面导航。请由统一实机调度安排。
2. 日历识别同时检查版本、位置、全图和去掉动态顶部后的内芯。首屏没有竞赛时，核实活动列表后，在插画栏内最多上滑四次。只容许本次已核对的两行哥布林活动文案含有「宝石」。支付、续时和确认提示仍会中断。只按竞赛同一行的正倒计时和卡内唯一「打开」定位，连续两帧位置稳定再进入。
3. 在本轮目录的 `frames/*-games-*.png` 和 `events.jsonl` 本机复核。图标板须同时核实顶部页签文字与选中颜色、左下两个独立的数值区、卡片角标及金色边框。已接卡连续两次显示相同进度才可查看，详情再比对条件、分值和时限。放弃按钮只用于识别详情页，离开时只用系统返回。局部复读只用于详情倒计时，须与原文字一致。
4. 未配置本地动作校准时，已验证的图标板可以返回 `board_read` 和 `read_scope=observed_counters`。`personal_score/personal_cap` 是个人分，`progress/progress_target` 是已接进度。`remaining_sec` 是竞赛剩余时间，`challenge_remaining_sec` 是挑战剩余时间。`observed_task` 只记录本机识别结果，连胜类标记 `requires_win_streak`，不会产生可执行卡片。不会自动把观察结果改写成校准文件。缺少足够证据的页面会跳过或停止，不猜测按钮。
5. 可从本地 observation 构造 `SceneSnapshot(scene, confidence, path, observations)`，离线调用 `clan_games_navigation.open_control(frame)`、`clan_games_scene.read_panel(frame, None)` 或 `clan_games_scene.observed_detail(frame)`。原图、身份、摘要、OCR 和运行报告均只留本机。

## 接取与战斗的本机校准

以下自动操作按带有完整任务正文的布局开发并用合成数据验证。当前图标板缺乏这类证据，不能直接套用。未取得目标卡片详情及可验证的安全接取样本前，保持只读。

读取 `session.config.source_path` 所在目录下的 `reports/clan-games.local.json`，使用 UTF-8。位置在仓库忽略的报告目录内。下表列出字段，合成布局可见 [专项测试](../tests/test_clan_games_hybrid.py) 的 `Replay.profile`，不可照搬到实机。

| 字段 | 采集及复核方式 |
| --- | --- |
| `client_version`、`starts_at`、`ends_at` | 只适配 19.32.21。后两项为本期开始和结束的 Unix 整秒。面板竞赛倒计时与本期结束时间相差超过 65 秒即停止。跨期须重新校准 |
| `scope`、`scope_sha256` | 选能同时唯一确定账号及部落的本地稳定标识区域。摘要为 `sha256(field(frame, scope).encode()).hexdigest()`。必须在模型裁剪区之外。无可用标识就不启用动作 |
| `state`、`score`、`remaining` | 单独圈定状态、带「个人积分」的分子和分母、带「竞赛剩余时间」的倒计时。不得混入部落分、进度或其他时钟 |
| `slots` | 卡片正文框的数组，按顺序编号 C1 至 C24。每框必须包含所有限制、目标、分值、静态时限，框中心只可打开这一张卡的详情。排除其他按钮 |
| `challenge`、`accept` | 详情、进行中、完成页的同一完整正文区域及详情页单独的绿色「接受挑战」按钮区域 |
| `progress`、`countdown` | 进行中页面的「挑战进度」分数和「挑战剩余时间」。进度分母必须与正文目标一致 |
| `model` | 只覆盖安全的活动区域，包含状态、全部卡片和正文，面积不超过全屏 80%。通过共用客户端做二次遮挡、编号和裁剪。不给模型发送身份、原始 OCR 或点击权限 |
| `estimates` | 以 `loot_gold`、`loot_elixir`、`destruction` 为键的对象。各值为两个正整数，分别为同打法已复核的每场保守进度和包含读板、搜敌、战斗、结算、回村的秒数。未核实的类别留空，不允许自动接取 |
| `actions_verified` | 默认关闭。只有人工核对当期正反例、点击位置、完整条件及无支付风险后才能填写布尔值 true。仍需选中执行模式、启用活动模型并通过队列预算 |

所有框采用 1280×720 基准的整数数组 `[左, 上, 右, 下]`，原始截图要求 2560×1440。同屏字段必须互不重叠。当前状态词及正文语法见 [本地解析器](../src/autococ/clan_games_scene.py) 的 `STATES` 和 `CONDITIONS`。只接受明确的主村多人对战累计掠夺金币、累计掠夺圣水、累计摧毁率。条件缺失、胜负或兵种限制、低置信文本、越界文本都不能成为候选。缺样本时只保留只读入口。

## 执行与恢复

[执行器](../src/autococ/clan_games.py) 入口为 `run_clan_games(session, task, *, battle, evidence)`。只接受日常队列的受保护会话。模型默认关闭，只有任务板可以给出首选编号。详情与已有任务只核对条件，`choice` 必须为空。设备检查、费用和全局预算、战斗收支由共用队列负责。入口不重置整轮预算。

- `current` 只续做已有一条。`accept_one` 优先已有任务，否则最多接一次。`continuous` 确认个人加分后再判目标、任务数、场次、时限与搜敌余量。已有任务也计入本轮完成上限。
- `personal_target=None` 时以当期个人上限为目标。`goal.target` 如指定，只约束挑战分母。候选所需场数按向上取整估算，每场预留至少 290 秒及队列战斗时限，另加 60 秒。模型按剩余有效分值和预计分钟数比较。无可信估计不接取。
- 重新读取同一板面和详情，写入 `games_accept_intent`，再调用 `pending.begin("clan_games_accept")`。只点一次。两张新帧必须核实同一挑战、零进度、完整新倒计时和个人分未变，才清除待确认记录。中断、换卡、弹窗或超时均禁止重试。重启遇到记录时先人工核对所属运行的证据和游戏实际状态，执行器不自动清除遗留记录。
- 每次无参 `battle()` 必须返回一场已核账、已回村的 metrics。失败直接终止。战后核对同一期、同一挑战及进度。个人加分只接受挑战分值或明确的封顶差额。任务消失但未加分、进度倒退、时钟冲突、身份变化、连续无进展到达上限时停止。战斗回执通过 `battle_id` 关联 `games_battle_verified`，不重复记账。
- 返回字典含 `status`、`reason`、`personal_score`、`personal_cap`、`challenges_completed`、`challenges_accepted`、`battles` 和 `history`。原始截图路径追加到共享 `evidence`。不安全状态抛出 `FlowError` 或透传用户停止。

## 离线核验

使用当前工作树的 `src` 作为 `PYTHONPATH`，运行 `python -B -m pytest -p no:cacheprovider -q tests/test_clan_games_hybrid.py tests/test_games_observed_board.py`。测试覆盖只读取样、活动期和身份、已有任务、接一条、连续两条、封顶、延迟、换卡、超时、重启、停滞、预算、失败战斗及回村不明。队列联接测试使用真实队列保护与共用协议，替代设备、图像渲染和网络传输。未测试在线模型准确率、真实接取、实际计分和长时间运行。
