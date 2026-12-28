# 离线回放与整轮演示

在安装过项目依赖的工作树根目录运行。只使用本地材料，输出到终端。下列命令不会连接 MuMu、读取模型密钥、调用在线服务或改写实机账本。不要将原图、事件、账号资料和本机报告加入版本控制。

## 先看一次整轮

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath .\src).Path
python -B scripts/simulate_round.py
python -B scripts/simulate_round.py --timeline
python -B scripts/simulate_round.py --scenario popup
python -B scripts/simulate_round.py --scenario unknown_input
```

第一条演示从[日常示例](examples/hybrid-daily.toml)读取顺序，用原有的 `prepare_queue` 和 `SingleRunner` 预演。然后在模拟环境执行收集、免费求援、竞赛读板、一场资源战、免费宝箱、奖励详情和回村核账。收集和求援使用原任务处理器，页面及余额由本地替身提供。捐兵关闭。可用 `--routine` 指定相同范围的本地 TOML。这里的资源战演示一次只支持一场，不接取挑战。

模拟器在搜敌前和回村后核对库存，`goals` 记录当前值、目标值和达标结果。一场后未达标会报告 `task_limit_reached`。只有显式开启 `continue_on_limit` 且仍有搜敌额度才继续下一项。`stop_on_goal` 生效时，`goal_stop` 记录结束队列的任务，复用同一份模拟记录不会启动后续任务。

第二条展示 `timeline-1` 的请求字段、固定回复和回执。用 `--reply 文件.json` 替换输出中的 `reply` 对象，或用 `--latency-ms 25000` 测超时。四侧 A、B、C、D 各有九个候选点，法术使用内部 G 网格。投影基于示例镜头，落点合法性待实机核实。模型替身按对手限一次，换镜头和坏回复不重发。以首次实际模拟投放为零点，负数表示首张卡在开战前选中。

| 示例计划 | 动作 |
| --- | --- |
| 0、1 秒 | 分开投两条雷龙 |
| 8 至 10.1 秒 | 分两段投其余八条雷龙 |
| 11 至 15.35 秒 | 天使、英雄、法师、弓箭手 |
| 19、27、31.5 秒 | 第一次施法、英雄技能、第二次施法 |

选卡 250 毫秒、操作与确认 180 毫秒、容差 120 毫秒都只是模拟参数。无红线检测、清边等待或战中改点。技能明确不可用时留下跳过记录，其他独立动作按原时刻执行。输入未知、错卡、镜头变化或迟到则停止。模拟中的 `pending`、预算和余额只在本次演示的 `Journal` 中更新。测试用同一个对象模拟中断后的恢复。真实持久化和跨进程互斥仍归原有入口。

第三条在读板中途注入稳定陌生弹窗。只交给本地替身一个有编号的标准关闭图标和步骤，不发送面板正文。第四条在首兵后注入未确认输入，预期退出码为 2，保留未决战斗。其他场景见 `--help`。结果中的 `real_inputs`、`real_requests` 均为零，`formal_acceptance` 为假。

## 定位旧故障

```powershell
# $run 指向包含 events.jsonl 的单次运行目录。$archive 指向原项目的截图归档根目录。
python -B scripts/replay_daily.py $run --archive $archive --index
python -B scripts/replay_daily.py $run --archive $archive --route menu --at 10
python -B scripts/replay_daily.py $run --archive $archive --route menu --at 10 --pixels
```

默认用存档 OCR 搭配原图局部检查。`--pixels` 重新运行本机 OCR，适合检验识别改动。`--at` 指定问题帧，回放从之前的输入开始，必要时包含按钮稳定性复读。只解码该段图像。未指定时从对应路线的首个输入开始。记录与原图必须来自同一次运行，基准为 1280×720，原图为 2560×1440。只支持 19.32.21 布局。

| 路线 | 原图回放覆盖 | 保留的缺口 |
| --- | --- | --- |
| `games` | 进入日历、滚动、按钮稳定、竞赛读板、返回主村 | 已接详情路径另有模拟，未实测接取、计分与连续完成 |
| `menu` | 进攻、普通菜单、配兵复读。联赛页需独立红叉和两次稳定读数 | 普通路线停在付费前。新关闭动作后的画面未知 |
| `return` | 结算回营、旧帧、过渡、主村 | 不推断新战术的胜负或入库 |
| `checkpoint` | 单次闲置重连、遇袭摘要、宝箱各锤和奖励继续。目录为各次独立操作的记录 | 只比对输入及回执，不推断后继成功 |

`observed` 表示相同动作后在旧记录里看到了预期页面。`acknowledged` 只表示有匹配的输入返回。两者退出码为 0。动作、点位、滑动或时间变化时，首个差异返回 `diverged` 和退出码 2。可用 `--delay-ms 1` 注入一次变化。记录耗尽仍未到达终点返回 `incomplete` 和退出码 3。缺图、凭据冲突、页面不安全或参数错误会阻断回放。

```powershell
# 示例帧号取决于记录。--first 为首次看到对手的帧，--at 为稳定双帧的末帧。
python -B scripts/simulate_round.py --timeline --recording $run --archive $archive --first 14 --at 18 --check-visual
```

从历史侦察提取连续计时、镜头和已确认普通兵。模拟的资源估计、进攻计划和消耗回执与历史战果分开。可选的 `--check-visual` 在内存中检查严格的阵图脱敏与资源数字区域，只输出检查结果。即使被拒绝，仍可用固定回复单独演练执行器。此命令不向模型发图。

## 按改动选测

```powershell
python -B scripts/test_changes.py --base origin/main
python -B scripts/test_changes.py --base HEAD --run
python -B scripts/test_changes.py --base origin/main --batch --run
```

`--base` 可改成上次验证过的提交。比较该点到当前文件的差异，包含提交、暂存、未暂存和新增文件。默认只列出用例和理由。`--run` 使用临时用户目录运行 pytest。`--batch` 补调用方。单个联赛改动只选原问题、反例和相邻步骤，共享输入同时覆盖日常与战斗。未映射文件先找同名用例及引用，仍不能确定范围才选全部离线测试。纯 Markdown 不启动 pytest，需要另查链接和差异。

只复用明确列入白名单、无外部样本依赖的成功组合。源码、资产、配置、依赖版本、测试文件、选测集合或显式 `--sample` 文件变化会使缓存失效。本机标记保存在忽略的 `reports/selected-tests/`。

## 单独复查旧收支

```powershell
python -B scripts/recheck_daily.py --full $earlierRun $laterRun
python -B scripts/recheck_daily.py $earlierRun $laterRun
```

只支持已有完整回村双图、归档未决凭据和独立收支回执的记录，按时间递增。每次都核实报告、事件、凭据、原图摘要和收支等式。仅当账号参照、版本、配置、依赖、识别规则和整段前序凭据不变，才能跳过已核清的回村双图 OCR。追加只识别新记录，前序改变使后续失效。缺失和冲突直接停止。缓存不提供实机放行依据，原失败标记不变。

[回到开发指南](developer-guide.md) · [验收与回退](planning/tool-validation.md)
