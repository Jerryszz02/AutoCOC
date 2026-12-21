# AutoCOC 规划索引

2026-12-21 更新，工作模式为已确认方案的补充规划。项目根目录为仓库根目录 `AutoCOC/`，代码核对基线为 `c31e2f3`。

AutoCOC 在 Windows 上控制指定 MuMu 实例，按任务清单完成游戏日常。已有任务执行器、桌面界面和旧版局部实测。现在优先跑通收集、请求、配兵检查、一场战斗和回村核账，遇到适合的请求再捐。**主流程和技术方向已确认。新增异常时请求 DeepSeek 识图、由本机核实后恢复的方案。本轮只写计划。**

## 实施计划

| 文档 | 本次处理 | 读者需要核对的内容 |
| --- | --- | --- |
| [单轮日常实施计划](STAGED_IMPLEMENTATION_PLAN.md) | 改写 | 首版步骤、无机会时如何处理、每阶段完成条件及长期验证 |
| [技术方案与成本](technical-design.md) | 更新 | 三种本地识图工具的分工、预算、离线测量和修改位置 |
| [陌生弹窗恢复](exception-recovery.md) | 新增 | 何时求助、允许的动作、恢复条件、隐私、限次和异常测试 |
| [试点记录](PILOT_BATCH_0_1.md) | 标明历史范围 | 仅供查 2026-10-28 的客户端、配兵和[原始证据索引](../evidence/batch01-20261028/README.md) |

计划先试普通兵单边打法，回村后处理机会捐兵。异常恢复开关、每日次数和等待上限等具体参数待验证。实际游戏版本、当前配兵、收费画面和真实可捐机会须在后续现场核对。提议的限额不等于已获准支出。

## 当前行为和验证

- [开发指南](../developer-guide.md)说明源码结构与现有行为。[日常配置](../DAILY_ASSISTANT.md)和[桌面说明](../DESKTOP.md)描述已存在的入口。[进度与历史](../PROGRESS.md)记录实测范围。[整体验收](../ACCEPTANCE.md)保留长期通过标准。
- 本次核对 `flow.py`、`session.py`、`recovery.py`、`locator.py` 和 `ocr.py`，查看本机模型并回放一张脱敏旧图。`python -m pytest -q tests/test_recovery.py tests/test_flow.py tests/test_ocr.py tests/test_locator.py` 通过 79 项，另有 27 个子测试通过。这仅验证现有本地代码，未验证拟议的 DeepSeek 功能。
- 已检查[图像输入支持](https://api-docs.deepseek.com/zh-cn/guides/vision/)和[价格说明](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，没有调用模型或上传任何截图。

### 先前整理时的核对

- 上轮核对 `routine_config.py`、`daily.py`、`daily_evidence.py`、`combat.py`、`social.py`、`vision.py`、`ocr.py`、样本清单、历史报告及 GitHub 合并内容。现场状态以相同版本和配置的真实运行报告为准。
- `python -m autococ.cli run --config config.example.toml --routine routine.example.toml --once --dry-run` 模拟了 3 项任务，真实战斗数为 0。`python -m autococ.cli capabilities --config config.example.toml` 可读取本地默认样本目录。
- `python -m pytest -q` 定向运行日常及相关的 24 个测试模块，808 项通过、19 项跳过。跳过项需要可选的本机实机素材或指定回放目录。合并前还对 #8 涉及的 16 个模块做过回归，256 项通过、1 项跳过。两组有重叠，不能相加。旧图子集的计时结果和缺帧限制见[技术方案](technical-design.md)。
- 已通过规划文档审计、仓库内链接和历史快照核对、`git diff --check`。本次未启动游戏、采集新画面、训练模型或连接外部决策服务。

## 保留和退役

原先视觉优先的顺序已暂停。仍有用的[战术设计](../reference/VISION_AGENT_PLAN.md)、[采集规则](../reference/VISION_DATA_COLLECTION_PLAN.md)与[训练门槛](../reference/VISION_MODEL_TRAINING_PLAN.md)移到研究资料目录，不作为首版依赖。旧项目参考、逐次验收、暂停交接与历史演示移出当前文档，原文统一从[历史索引](../PROGRESS.md#历史记录)访问。

新增的外部图像请求、权限限制和测试条件统一写在异常恢复方案中。没有引入新数据库、服务端、部署及调度，暂不另设计划。后续发生变更时一并更新索引、进度和对应验证结论。
