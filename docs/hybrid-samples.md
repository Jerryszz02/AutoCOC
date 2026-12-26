# 本机战斗与部落竞赛样本

## 离线整理

从项目根目录运行。使用已安装项目依赖的 Python。脚本的 `index` 子命令只读本地报告、原事件中的 OCR 和关联 PNG，不连接设备，不调用模型。可重复传入 `--session`。只查活动时可以省略会话参数。

```powershell
$env:PYTHONPATH = (Resolve-Path ./src).Path
$reports = 'E:/projects/AutoCOC-custom-desktop/reports'
$run = '20261225-005032-555294-09134dde'
python -B scripts/hybrid_samples.py index --reports $reports --session $run --scan-activities
```

每次重建覆盖当前工作树 `reports/hybrid-samples/` 下的三份索引。原图和历次采集目录不变。不要提交或外发索引、原图和含身份信息的报告。用浏览器在本地打开 `index.html`，点缩略图查看源文件，展开每场详情可对照各批投放前后的兵数。移动源目录后重新建索引。

- `manifest.json` 的 `root` 是本机报告目录。将它与 `frames` 中的键拼接即可读取原图。`content_groups` 按文件 SHA-256 去重，保留每次出现的位置。缺失、PNG 首尾异常、与采集摘要不符分别记为 `missing`、`invalid_png`、`changed`。历史图片的 `present` 仅说明文件存在且首尾符合 PNG 格式。
- `battles` 按会话与 `battle_id` 去重。优先使用 `run-<会话>.json` 的回执，再从 `<会话>/events.jsonl` 补充。按通过筛选的最后一张侦察图定位事件，切断跨搜敌、跨战斗的关联。无对应战斗回执时不按文件顺序猜场次。`roles` 的 `previous/stable/zoom/boundary/before/after/settlement/home` 是主要帧。各次缩放、边界、探测、两翼观察、投放和结算复读分别保存在 `zoom_frames/boundaries/probes/flanks/actions/settlement_reads`。有同场积分回执时见 `games_receipts`。关联不完整时检查 `issues` 和文件状态。
- `timing.csv` 每场一行，单位秒。截图以 `capture_request_start` 对应的 UTC 时刻为准，筛选、缩放和指令用事件时间。首令仅表示写入投放日志。两张侦察图都有可信倒计时才估算 `initial_window`，取两次“请求时刻加剩余秒数”的较早值，扣掉筛选通过时刻及 5 秒预留，限制在 0–25 秒。缺证留空。历史估算未扣除整轮预算及后续收紧，不能证明实战可及时响应。
- `--scan-activities` 搜索报告目录第一层会话的事件日志。按 OCR 线索分别标注加载提示、赛季日历、普通列表、竞赛入口、图标板和已接详情候选。新导航的 `games-panel`、`games-reread` 等帧即使缺少文字也可列为待复核。`activities` 保留原始出现次数。`verified` 始终为假，`no_board_evidence` 表示扫描范围内未找到任务板证据，不能推断游戏里没有任务板。未记录 OCR 的旧散图可能漏检。

### 历史批次

上述会话有 13 场，均能关联两张侦察图、缩放、边界、投放前后及结算。第 2、11、12、13 场首批落在单点。可用窗口中位数 14.99 秒。旧打法无法验证新的两翼清边。活动扫描另覆盖同一报告根目录下 139 份事件日志，14 帧去重为 8 张。原始 8 帧是加载提示，4 帧是日历，2 帧是列表入口候选。供竞赛线复核时过滤 `activities[].category == "event_list_entry"`。这批历史资料没有可验证的任务板、挑战详情、已接或计分正例。后续集中验收另采集本期真实图标板和已接详情，详见[读板实测](clan-games-hybrid.md)。

## 后续实机只读采集

仅在获准集中采集、持有项目规定的临时电源请求时执行。操作人先确认指定账号并停在主村，准备同账号、同布局的可信原始主村参考图。本批次可在本机核对 `$reports/$run/frames/00002-initial-balance.png` 后作为参考。只使用已启动的实例、游戏和已就绪的 ADB 设备。下列命令会读取设备。

```powershell
python -B scripts/hybrid_samples.py capture --live --confirm-current-account --config ./config.toml --home-reference "$reports/$run/frames/00002-initial-balance.png" --label board --prepare-sec 20 --count 3 --interval-sec 1
```

1. 复用 `queue_lock.run_lock()` 和单轮固定配置，要求 MuMu 实例 1、手工指定的 16416 端口、游戏版本 19.32.21（190032022）、2560×1440 原图。锁冲突、遗留待确认操作、离线配置、设备或窗口不符即停。不会扫描端口、连接其他设备、启动应用、点击、滑动或输入。
2. 工具在内存中比对主村昵称区域的亮色笔画，不保存核验截图或姓名。此检查不能区分同名账号，也无法在任务板遮挡主村后持续识别账号。必须人工核对账号，全程禁止切号。看到匹配提示后，在准备时间内手动打开目标页面。每张截图前后检查前台显示器、游戏窗口、Android 用户和进程，一旦不一致就丢弃该帧并停止。无法确认时不要放宽检查。
3. 默认采 1 帧，可设 1–20 帧，间隔 0.5–10 秒，准备时间 0–90 秒。标签包括 `entry/event_list/board/detail/accepted/progress/score/completed/no_board/unknown` 及 `scout/boundary/before/after/settlement`。只记录已存在的画面，不要为取样接任务、消费或做其他未授权操作。标签是人工提示，画面状态保留为 `unknown`。
4. 每次留存于 `reports/hybrid-samples/captures/<会话>/`，含帧、事件和独立索引。若序列中断，先前已写入的帧与事件仍留在本机。可通过 `index --reports reports/hybrid-samples/captures --scan-activities` 汇总这些采集，注意会覆盖顶层索引。重新执行历史批次命令即可还原历史索引。
