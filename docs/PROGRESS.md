# AutoCOC 当前进度

2026-12-21 核对。本次计划的代码基线为 `c31e2f3`，已包含 [#8 游戏版本适配与试标](https://github.com/Jerryszz02/AutoCOC/pull/8) 和 [#9 工作规则](https://github.com/Jerryszz02/AutoCOC/pull/9)。本次核对了源码、本地历史报告和离线测试，没有连接模拟器。当前安装的游戏版本和配兵待确认。

**可以离线预演，完整日常仍待实机验证。** 上轮用示例预演了 3 个任务，真实战斗为 0。定向离线回归 808 项通过、19 项跳过，范围见[验证说明](planning/README.md#当前行为和验证)。优先目标见[单轮日常计划](planning/STAGED_IMPLEMENTATION_PLAN.md)。

**新增需求已纳入计划。** 已有本地断线重试和特定欢迎页处理。[陌生弹窗求助 DeepSeek](planning/exception-recovery.md)还没有实现。本次只检查现有流程及本地读图，没有调用 DeepSeek、发送游戏截图或启动实机。

## 已有能力和缺口

| 环节 | 有证据的进展 | 仍需证明的部分 |
| --- | --- | --- |
| 主村与配兵 | 18.647.5 上自动从主村打开军队页，两次读到一致的编队并返回主村，四项资源不变 | 现场版本是否匹配，战场上的兵种和数量能否逐一对上 |
| 收集与请求 | 18.647.2 上三种资源均有入库记录。旧代码 `63103ba` 在两个独立时段各提交一次免费请求 | 现用版本的满仓、无气泡、冷却和重复提交保护 |
| 搜敌与战斗 | 18.647.2 有投兵、英雄、技能、结算和回村记录。18.647.5 做过敌村预览和费用核对 | 18.647.5 试点没有投兵。尚无当前环境下完整单轮通过的记录 |
| 捐兵 | 有扫描聊天、打开请求、按单位核验的代码 | 缺少可用的真实窗口识别与成功捐兵证据。没看到请求只能记为无机会 |
| 活动、竞赛、矿石 | 有独立任务和部分适配。历史上铁匠铺定位失败会阻断战斗 | 暂不加入首版必做清单，保留独立验证 |
| 战术模型 | 旧原型训练、导出和评估工具已入库。18.647.5 有 36 张部分试标图 | 该组正式合格数为 0。未产出可用于实战的合格模型 |
| 长时间运行 | 可记录动作、跳过、失败和资源变化 | 尚未通过连续 10 场及至少 60 分钟的组合验收，日均收益未证实 |

## 为什么要单独判断整轮结果

以下都是历史实机数据。一次运行中的不同结果可以同时成立。

| 本地报告编号 | 实际发生的事 | 整轮结果 |
| --- | --- | --- |
| `20261017-113248-916295-c8ee9009` | 两场都获胜并回村。第一场 2 星 97%，第二场 1 星 45% | 第二场英雄识别不全，跳过技能，任务失败 |
| `20261017-135135-222671-d3a0280b` | 三星 100% 并回村 | 金币满仓提示挡住资源栏，账目未核实 |
| `20261017-142858-125313-0c4d5ee5` | 收入 19,770 金币、19,357 圣水和 448 黑油，已检查配兵 | 未找到铁匠铺，零战斗 |

这些报告在本地 `reports/completion-20261015/live/run-<编号>.json`。请求验证见 `reports/completion-20261015/req-01-two-periods-63103ba-review.json`。10 月 28 日的新版[军队核对](evidence/batch01-20261028/pilot-baseline-v7.json)和[预览记录](evidence/batch01-20261028/new-version/README.md)属于另一版本，不能与上表拼接。

## 历史记录

保留发布前的 Git 快照，供追查原始结论。查看旧文档时请以当时的代码、配置和版本为准。

- [原项目参考](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/PROJECT_REFERENCE.md)、[逐轮进度](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/docs/PROGRESS.md)、[日常实机明细](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/docs/DAILY_ACCEPTANCE.md)、[暂停复盘](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/docs/PAUSE_REVIEW.md)。
- [旧整体验收审计](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/docs/ACCEPTANCE.md)、[两边投兵实测](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/docs/TWO_EDGE.md)、[战术代码测试](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/docs/VISION_AGENT_VALIDATION.md)、[历史策略调试](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/docs/STRATEGIES.md)。
- [原视觉优先的分批计划](https://github.com/Jerryszz02/AutoCOC/blob/f3fa04907d10d5cace5204ce996ac2c9844d4efb/docs/planning/STAGED_IMPLEMENTATION_PLAN.md)。新的日常优先级见[规划索引](planning/README.md)。

本地 `AutoCOC-batch01/reports/batch01-20261028/` 的 72 个文件已校验并归入主工作区 `reports/batch01-20261028/`。历史回执保留采集时的原路径和哈希，查找原件时替换该目录前缀即可。独立训练素材仍在本机训练目录。
