# 混合日常的队列接口

[方案和预演](hybrid-ui.md)共用 `prepare_queue(config)`。实机先由 `queue_runner` 选择 `SingleRunner`，再在日常锁内调用 `daily.run_routine`。离线预演不连接设备。该入口拒绝旧版活动混排及组合验收 1.5。未设置 `games_mode` 的旧竞赛仍走原适配器。

- 新版竞赛和资源战共用整轮 `routine.max_duration_sec`、`stop.max_runs`、`routine.max_searches` 和 `routine.max_gold`。每次搜敌预占 1,800 金币，每场还受任务的 `max_searches` 限制。新挑战不会重置额度。只读模式可以在搜敌余额为零时运行。
- 混合策略仅从任务选择。日常队列将原始 `single_edge.toml` 交给兵组预检，保留 `battle.strategy = "edrag_hybrid"` 交给战斗模块。只有 `verified_hybrid_battle` 可以核验分批投兵。其他打法沿用 `verified_battle`。
- `run_clan_games(session, task, *, battle, evidence)` 共用当前会话及证据列表。接取前须调用 `session.pending.begin("clan_games_accept")`，同一挑战生效后才可确认。无参 `battle()` 只在战后回村、库存及费用核账、报告事件写入后返回本场指标。任何战斗异常均终止，不重试。
- 每场独立记录一行 `receipt_kind=battle`。竞赛汇总为 `receipt_kind=clan_games`，用 `battle_ids` 关联得分证据。资源账本只从战斗行汇总搜敌费与战利品。模型调用记录保存在 `provenance.hybrid_ai.records`。读板成功不计入战斗数或个人目标完成数。
- 未确认的操作会保留本机标记。重新运行前先人工核对游戏状态与对应报告。无法确认时不继续。

## 离线核对

`tests/test_hybrid_queue.py` 使用本地合成画面、模拟战斗结果与模拟模型答复，运行真实队列、竞赛控制器和战后验收器。该测试不验证真实页面定位、模型时延、军队投放或服务器计分。
