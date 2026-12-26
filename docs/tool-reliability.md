# 工具体检、回放与分阶段验收

2026-12-27 · [验收指标](planning/tool-validation.md) · [当前进度](PROGRESS.md) · [原批记录](hybrid-acceptance.md)

**可先做实机只读核对，复核通过后再执行首场。** 同一批有明确预期的兵栏变体已达到本轮建议目标。对手样本有限，真实选卡、投放、模型往返和竞赛计分仍需逐项验证。不要用普通日常、旧验收、直接客户端或重建目录来绕过门槛。

## 先确认加载了哪份代码

在待验提交的工作树根目录打开 PowerShell。按项目规则持有并核实自己的临时防息屏、防睡眠请求，退出时核实释放。只在专用本地目录保存材料，不发布报告、原图、裁片、任务记录、配置或凭据。建议先停掉重负载回放。

```powershell
$python = 'E:\projects\AutoCOC\.venv\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path .\src).Path
$config = (Resolve-Path .\config.toml).Path
$entry = '.\scripts\tool_campaign.py'
& $python -B -m autococ.cli run --config $config --preflight
& $python -B $entry readonly --config $config --check-ledger
& $python -B $entry short-1 --config $config
```

配置在别处时，`$config` 指向已授权的本机文件。不要复制到仓库或打印内容。预演不访问设备、模型或付费动作，不读取密钥值。`--check-ledger` 额外读取本机历史台账，不能和 `--live` 一起用。没有此参数的阶段预演只解释方案，`history=not_checked` 不能证明可执行。`--preflight` 有阻断时返回 2。桌面「运行前检查」读取尚未保存的编辑内容，保存的方案重开仍默认离线。与命令行同一配置、同一队列、同样的运行上限才能比较。命令行可附加 `--routine` 或 `--daily-once`。只读竞赛后面若有刷资源任务，仍要看首个可能付费任务。

检查结果包含导入目录、Git 提交、源码与有效配置摘要、依赖、OCR 权重可读性、设备目标、启用任务、首笔搜敌、模型开关与上限、报告目录和剩余空间。桌面与普通命令行在报告目录写 `preflight-*.json`。会创建目录和临时写入探针，少于 512 MiB 或无法写入时阻断。空闲的 `daily.lock` 文件可保留，实际进程锁、未决操作、验收中断分开检查。环境变量存在仍可能无效，实机另检。预检无法推断真实前台、当前账号、可用触控和外部服务状态。

## 离线复现与比较

原图、原事件、旧回执只读。输出目录必须是新的本地目录。可用独立解释器进程和隔离 HOME，禁止真实网络。旧版本从固定提交导出到单独目录，包含 `src`、`assets` 和 `strategies`，将该次 Python 进程的 `PYTHONPATH` 指向旧版 `src`，始终运行同一份回放脚本。旧版不传 `--wire` 或 `--policy public`，运行后恢复本工作树的 `src`。旧版输入必须相同。多轮顺序运行，避免多个 OCR 进程池同时占满内存。

```powershell
$m = '..\AutoCOC-hybrid\reports\hybrid-samples\manifest.json'
$h = Join-Path $HOME '.autococ\hybrid-acceptance-20261225'
& $python -B scripts/tool_replay.py --manifest $m --history $h --wire --policy strict public --out reports/orig-a
& $python -B scripts/tool_variants.py --manifest $m --workers 2 --out reports/var-a
& $python -B scripts/tool_labels.py --manifest $m --out reports/labels-a
# 分别生成旧版和三轮复跑的目录后再比较
& $python -B scripts/tool_compare.py reports/orig-old reports/orig-a reports/orig-b reports/orig-c --out reports/compare-orig
& $python -B scripts/tool_compare.py reports/var-old reports/var-a reports/var-b reports/var-c --manifest $m --out reports/compare-var
& $python -B scripts/tool_spot.py reports/var-old reports/var-a --manifest $m --out reports/spot-a
```

- `tool_replay.py` 校验清单摘要，逐帧跑 OCR、兵卡和地图候选。两个历史故障额外输出前帧、检测框、拟点击位置和像素差异。`strict` 为旧的单独裁片检查，`wire_*` 才经过会话校验并在本地截获和解码最终请求。历史点击日志只证明意图。
- `tool_variants.py` 在基准分辨率按每帧 100 个确定性组合重新识别。原图摘要、序号、参数、预期、兵种数量、点击中心判断和耗时留在 `rows.jsonl`。局部变换只作用于 y≥565，缩放围绕兵栏内 y=147。中心横向与变换后的预期差须小于 25 像素，同时通过完整卡框几何和身份检查。独立白字定位、行 OCR 和兵卡检测使用真实像素，相同文本块按字节缓存，跳过无关的英雄、宠物等匹配。它测兵栏部件，不授权搜敌或投放。
- `tool_labels.py` 在同一批背景上单独构造有已知位置的合成公开名和徽章，种子为帧序号，比例 40.5% 至 59.4%。只验证名称遮挡与拒绝策略，未运行敏感内容 OCR，不能作为外发放行凭据。
- `tool_compare.py` 检查缺例、重复、源摘要和变换参数，输出 `index.html` 和 `summary.json`。网页链接只在本机有效。首目录为基线，其余为同版本重复运行。`repeat_differences` 不含耗时差异。
- `tool_review.py` 对一份本机日常报告生成动作时间线和核账摘要。检查 `input_prepared`、`input_returned`、`input_unknown` 与观察帧、选卡、缩放、每批消耗和回村结果。传输返回只表示设备调用已返回。`returned_inputs` 列出正常返回的编号，`unknown_inputs` 列出设备调用异常的编号，`unpaired` 列出准备后缺少结果事件的编号。只要有异常、缺少结果或没有返回记录，`transport` 就是 `unknown`。旧报告缺失的发出状态不可据后续画面补写。`first_failure` 是首个失败任务下标，具体原因需回看原任务、事件和对应帧。

## 本机回归结果

| 输入 | 原失败版本或主线 | 本次 |
| --- | --- | --- |
| 原始首场 | `576a5c1` 检出 ×3 但天使卡丢失 | `6d317e4` 及本次均读出 10 雷龙、3 天使、2 法师、2 弓箭手 |
| 补测 | 故障版仅凭公开名定位不确定就拒绝，`6d317e4` 单独遮挡能裁图 | 单独严格定位可裁图。真实帧另有疑似账号标签，完整检查两种策略均拦截，不能当作公开名误拒 |
| 同一批 13 场共 39 帧，另加两次失败 | 主线全部兵栏可读，13 张边界图有 7 张存在候选 | 41 张兵栏均可读，40 张为侦察，07-boundary 为已开战页面。仍为 7 张有候选、6 张无候选 |
| 公开名称对照 | 合成 390 个位置与比例 | 允许公开名时 389 个完全遮挡、1 个仍有公开像素、0 个拒绝。严格模式遮掉 274 个，拒绝 116 个，无已知公开像素遗漏 |

下表每行均包含该类全部有效正例，漏读和拒绝均算未完成。正例按构造意图预先分组，未逐张独立人工判定。每列均包含同一对手的相关变体。

| 变换 | 正例 | 主线读对 | 本次读对 | 本次误拒 | 本次反例拒绝 | 待判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上下左右 1–5 像素 | 780 | 684 | 780 | 0 | 0 | 0 |
| 尺寸 | 390 | 127 | 390 | 0 | 0 | 390 |
| 画质 | 780 | 656 | 780 | 0 | 0 | 0 |
| 局部变化 | 156 | 152 | 156 | 0 | 312 | 312 |
| 组合与反例 | 390 | 159 | 390 | 0 | 390 | 0 |
| 合计 | 2,496 | 1,778 | 2,496 | 0 | 702 | 702 |

主线 `6d317e4` 误拒 718 个，误放 8 个额外兵卡。初版 `f374c7c` 的正例可用率从 71.23% 提升至 90.22%，仍误拒 244 个。复核版 `7afbfa9` 在同一份样本和预期上恢复了这 244 个，全部 702 个反例均拒绝。三轮逐条比较，判定与兵卡结果一致。此处的 100% 只描述 13 场历史画面衍生的固定测试集，不能推算新对手、其他版本或实战的成功率。

缺少独立真值的 702 个包括地图小字 390 个、合成白边和相邻重叠 312 个。每次识别可以在同一帧内复核局部数字与头像。没有独立复读帧，不把重复读取同一文件算成跨帧恢复。模拟时序验证了最多两次补读以及在冲突、动作介入、换对手和乱序时停止。

## 故障定位与复核

19.32.21 闲置重连后，主村进攻按钮可能显示带绿勾的清单图标。只匹配普通图标会导致只读检查在首组采集时停止。现复用已收录的清单模板，保留版本、位置、分数、与建筑大师基地的分差及其他主村证据要求。活动标题与对应位置的关闭标识或「今日活动」同时出现时，背景主村控件和库存读数均不可用。竞赛导航仍须独立核实页面。离线回放通过后，仍需重新进行双通道只读验收。

| 触发条件与影响 | 修复位置 | 验证与剩余问题 |
| --- | --- | --- |
| 数字仍在，轮廓差一列就丢卡，付费后停场 | 按数量行取色，局部分行复读。按间距匹配左右边缘和底边，核对相邻尺寸下的头像 | 首场与 390 个尺寸正例通过。头像、兵种、计数有强冲突时拒绝 |
| 加卡与邻卡相连，可能只读到原四种兵 | 发现未归属卡头时核对整段空隙的亮度、边缘和数字。无法确认为暗色空背景时仍拒绝 | 对 8 个加卡反例和 10 个亮度正例复跑整帧 OCR，均符合预期 |
| 公开名未定位或疑似出现账号信息 | `hybrid_redaction.py` 区分公开标签，`deepseek_images.py` 和发送端复核画面和用途 | 合成公开名与历史补测帧分别评估。漏检风险仍受 OCR、界面版本和素材范围限制 |
| 点击调用异常、预占后断电或返回顺序异常 | `session.py` 分开记录准备和返回，`tool_campaign.py` 逐点比对新旧打法、核对时序 | 断点及篡改模拟均阻断。画面效果还需实机核对 |
| 主村库存、战利品、溢出或付费差额不相符 | `combat.py` 和 `tool_campaign.py` 核算结算差额与宝石 | 模拟核账与旧失败记录均可复查。未取得新战斗结算 |

`tool_spot.py` 把变换后的兵栏用最近邻放回原分辨率，再在整张图上运行 OCR。固定用主线与初版的变体清单选择待复核案例，分别为主线误放的 8 例和初版新增误拒的 10 例，不叠加进 3,900 例。初次复核发现 `07-boundary` 已开战，侦察页面检查会阻断，但兵栏单独漏掉了多出的卡。把额外卡头检查扩展到开战页后，8 例均拒绝。结合暗色空背景复核后，10 例亮度误拒全部恢复。其余变体未逐例运行完整画面 OCR。

## 新验收台账与手动步骤

新批只使用 `scripts/tool_campaign.py` 和 `%USERPROFILE%\.autococ\tool-acceptance-20261226`。保留原批两次失败、两次实际搜敌和 3,600 金币。旧批 12＋2＋2 次预占共 0.80 元照计。新批共 24 个独立阶段，每次最多 1 场、2 次搜敌、3,600 金币。先 1＋3，仅短测最多 8 次搜敌，后按 `old-01`、`new-01` 到 `old-10`、`new-10` 交替。全程合计不超过 48 次搜敌、86,400 金币。每个阶段预占完整上限，未用额度不自动转成额外场次。

混合战斗每场最多预占 2 次选边，旧打法 0 次，附带竞赛时最多另预占 2 次。单次预占 0.05 元。含历史无竞赛共 2.20 元，所有对照都带竞赛也只预占 4.20 元。上限取主配置与 20 元中更低者，按预占累计，不能当作实际服务账单。`max_requests` 同时约束单轮。新入口不会临时打开主配置已关闭的模型。使用现有获准的配置和环境，不要在命令行写密钥。旧默认 1 元无法覆盖全程。战斗和活动用途独立开启，异常恢复在此入口关闭。

1. 确认源码、任务、设备无人占用和可用空间。只读要求指定 MuMu 1、16416、19.32.21、同账号已登录并在主村。已连接设备才可用，不自动启动或切换。对照原首场主村参考和两组 ADB、原生采集，核对显示绑定、库存、独立时间和画面变化。核对本机 `sample-*.json`、图片和记录。全程禁止输入或模型请求。

```powershell
& $python -B $entry readonly --config $config --live
```

2. **仅在离线问题复核通过后**，人工检查只读结果，将其编号作为 `--reviewed`。对应单场模型用途必须已获准，并显式传 `--allow-scout`。先查台账，确认无阻断后再单次启动。下列示例不应整段批量运行。

```powershell
& $python -B $entry short-1 --config $config --reviewed $readonlyId --check-ledger
& $python -B $entry short-1 --config $config --reviewed $readonlyId --live --allow-scout
```

3. 每场结束回看本机报告、画面与动作。核对候选身份、选边、真实落点、17 次投放、六批余量、自然结算、回村库存、搜敌费用和宝石零变化。胜负不决定工具通过。首场通过后逐次复核 `short-2`、`short-3`、`short-4`，每次只传上一场通过的运行编号。入口重新审核此前所有报告、事件摘要和版本。其后同条件交替对照，旧单边按四个兵种核对，禁止模型选边。不得把以下命令串成循环。

```powershell
$root = Join-Path $HOME '.autococ\tool-acceptance-20261226'
& $python -B scripts/tool_review.py "$root\run-$previous.json" --out "reports\review-$previous"
& $python -B $entry old-01 --config $config --reviewed $previous --live
# 复核 old-01 后，更新 $previous 再进入下一场
& $python -B $entry new-01 --config $config --reviewed $previous --live --allow-scout
```

4. 竞赛先用 `board --config $config --live`。这一步有进入、查看与返回输入，零战斗、零外发，和上面的纯只读分开。按[当期校准规则](clan-games-hybrid.md)确认范围、版本、有效期、界面和操作能力。只有图标板或过期校准均不能接取。只在对照阶段附加 `--games current --allow-games`，先完成适合一场的已接挑战，核对积分。确认后才允许 `--games accept_one --allow-games`。每次最多接一条，连续两条分两个独立对照阶段，均引用本场战斗编号，不增加战斗。无合适挑战、已有目标达成、积分不确定或剩余场次不足即停止。不能花宝石、放弃、刷新、领奖、另加场次。

**停止与恢复。** 账号、前台或显示变化，截图异常，价格、兵种、数量冲突，授权与预算不足，错页、敏感内容、模型失败或超时，未确认输入、弹窗、奖励、库存不符以及人工停止都不得再付费。工具拒绝或未找到目标时，一旦已付费且界面和控制仍可信，允许自然结算并回村核账，保留失败。用户停止后不再输入。只允许按原规则筛选下一个已核实的候选，不补点、不自动重发。断电或写账失败保留未决标记和预占，禁止删除标记、换目录、拼批、沿用旧凭据或自动重试。先人工核账，再离线修复和复跑。版本不符、缺少任一前序通过凭据或需额外场次时暂停，交协调对话核定余量与后续范围。

### 首场只打开了免费菜单时的人工复核

19.32.21 的普通战斗菜单可能在胜利之星旁显示宝箱刷新倒计时。只有位置、字样、置信度、按钮和页面都符合时才把倒计时视为静态说明。领取按钮、弹窗和价格异常仍然阻断。竞赛图标板可在转场结束后复读原图中的时钟与积分，两种读法都达到 0.98 且一致、没有可靠反证时才采纳。该复读不授予接取权限。

若首场唯一输入是从主村打开普通菜单，随后因上述倒计时停机，先人工查看原图、事件、回村库存和模型记录。已有搜敌、发出模型请求、存在未决动作、缺少回执或无法核清库存时不能使用以下流程。离线修复和回归后用新版本重新完成步骤 1，逐张核对两组主村截图。必须同时指定原失败编号和新只读编号，先查账，复核通过后再独立执行一次。

```powershell
& $python -B $entry short-1 --config $config --reviewed $fresh --continue-unpaid $failed --check-ledger
# 逐项确认计划、来源、原始记录及余量后才可执行下一条
& $python -B $entry short-1 --config $config --reviewed $fresh --continue-unpaid $failed --live --allow-scout
```

原失败、搜敌上限和模型预占均保留。继续时沿用首场未动用的两次搜敌上限，另计模型预占。程序独占创建 `short-1.continuation.json`，将新结果写到 `short-1.continued.json`。中断或再次失败均不得重试。后续每场重新校验原图、日志、收支、来源和新结果。该流程不适用于其他阶段。

## 离线故障演练与计时

在已隔离 HOME、USERPROFILE、移除模型凭据且禁用网络的测试子进程中运行。本次用 Python 审计钩子阻断 socket.connect、socket.getaddrinfo 和 socket.sendto。Windows 若缺 Tcl/Tk，给测试进程指定当前 Python 安装的 TCL_LIBRARY 和 TK_LIBRARY。不要为消除跳过而连接设备。

```powershell
$modules = @"
device mumu session hybrid_acceptance hybrid_integration hybrid_queue
deepseek_client hybrid_redaction hybrid_battle hybrid_samples games_observed_board clan_games_hybrid
hybrid_ui battle_cards desktop cli gui custom_plans
daily_cli daily single_round flow hybrid_samples_capture capture
adb actions config reporting social settlement
objectives combat deployment combo tool_campaign picker_collection
strategy_runtime army_control army_navigation event_rewards resource_capacity battle_rewards
stop_rules daily_evidence evidence enemy_resources battle_toolbar_mixed_shift battle_selected_fast_count
battle_vision tool_reports toolbar_alignment
"@
$cases = ($modules.Trim() -split '\s+') | ForEach-Object { "tests/test_$($_).py" }
& $python -B -m pytest -p no:cacheprovider --tb=short -q -rs $cases
```

本次 51 个模块合跑，1,629 项和 746 个子测试通过，40 项缺少可选历史素材而跳过。补充设备调用异常与正常返回混合的反例后，单独复跑 `test_tool_reports` 和 `test_toolbar_alignment`，13 项通过。两组有重叠，不相加。本机另做只读台账与各战斗阶段的离线预演。竞赛分析开关单独检查。

| 情形 | 重点检查 |
| --- | --- |
| 多进程、写账时中断 | 进程争锁、写入失败、未决和预占、阶段跳号、复用失败场次 |
| 换显示、冻结截图 | 双路采集、设备绑定、边角坐标往返、黑帧、重复帧、换句柄后零调用 |
| 相似头像、白边相碰 | 计数框、轮廓、梯度、间距与版本。验证边缘错位 1–3 像素及越界、弱头像和歧义反例 |
| 外发与时钟 | 拦截请求，检查裁片、敏感信息、摘要及对手切换。对 15 秒窗口模拟 12、14.999、15、18 秒回包和网络错误 |
| 回村和竞赛 | 复算各资源、搜敌、溢出与宝石，按战斗编号核对得分。模拟结果不能当作当期验收 |

同一批原图三次重放，场景、兵卡、边界候选与裁片判定差异为 0。下表按每次 41 帧计算，识别时长不含采集、候选生成、裁图和联网。总回放包含额外的本地裁图检查。主线与复跑期间负载不同，不能从耗时差值推断实机性能。

| 原图回放 | 首帧 ms | 中位 ms | P95 ms | 最慢 ms | 总计 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 主线 | 2028 | 1895 | 2443 | 2595 | 85.97 |
| 复跑 1 | 5163 | 3267 | 4424 | 5163 | 163.7 |
| 复跑 2 | 2404 | 3032 | 3808 | 4213 | 137.66 |
| 复跑 3 | 2347 | 2005 | 2347 | 2486 | 94.31 |

过多 OCR 进程并发曾造成内存不足，中断批次保留，另开完整批次重跑。仍缺真实新战斗从采集到首次输入的时间线、余兵与清边、当期竞赛接取与计分、独立对手样本。

变体三轮各 3,900 例，逐条对比除耗时外差异为 0。每轮所有样例均纳入计时，首例包括初始化。各进程会缓存完全相同的行 OCR 输入。

| 兵栏部件 | 首例 ms | 中位 ms | P95 ms | 最慢 ms |
| --- | ---: | ---: | ---: | ---: |
| 主线 | 3190 | 414 | 866 | 3226 |
| 复跑 1 | 2691 | 447 | 770 | 2691 |
| 复跑 2 | 2629 | 446 | 716 | 2629 |
| 复跑 3 | 1769 | 333 | 520 | 1769 |

比较报告按变换类别留首例、最慢失败样例和退化清单。若需回退，停止运行，保留本机所有证据，在独立工作树检出原提交离线复核。旧批、未决文件和模型预占不会随代码回退重置。
