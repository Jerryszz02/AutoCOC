# 雷龙清边与部落竞赛

## 先离线预演

在已安装项目的 Python 环境、项目根目录运行。预演不会连接模拟器或调用模型，会在本地生成报告。

```powershell
python -m autococ.cli run --config config.example.toml --routine docs/examples/hybrid-daily.toml --dry-run
```

[示例方案](examples/hybrid-daily.toml)依次收集、免费求援、只读竞赛任务板，再用「雷龙清边（战前 DeepSeek）」刷一场资源。**只读仅限竞赛这一项**。示例中刷资源最多搜敌 2 次，共 3,600 金币。整轮 4 次、7,200 金币的上限也约束改成战斗模式后的竞赛。只想读板时，直接导入[单独读板方案](examples/clan-games-read-only.toml)，或仅勾选竞赛并选择「只读任务板」。单独方案的整轮金币上限是 1，低于一次搜敌费用，预演显示最多搜敌 0 次。

离线预演只核对方案、预检文件、上限和授权状态。当前任务板、个人分、候选卡和实际战果必须以本机实测为准。实机自动操作有封号风险。首次接取挑战会占用参赛名额并绑定本期部落。

## 桌面操作

1. 运行 `python -m autococ.cli gui --config config.toml`，在「日常方案」中导入示例，或用「＋ 添加」新增部落竞赛。新建竞赛项默认只读，旧适配器方案保留原模式。
2. 双击任务进入设置。刷资源和允许战斗的新版竞赛可以分别选择「雷龙清边（战前 DeepSeek）」。清边需要启用资源筛选。选择时会保留已填阈值，没有阈值时填入金币加圣水 300,000。固定兵组由日常队列预检，无需自选打法文件。
3. 选择竞赛模式，填写个人目标、挑战和战斗上限，检查搜敌次数、金币、时长和达标后的动作。点击「保存」和「查看本轮计划」。下次打开仍是离线预演。
4. 用「运行一轮 · 预演」生成报告。只有明确要操作游戏并完成本机配置后，才切换至「实机执行」并点击「运行一轮 · 实机」。点「停止」后等待报告保存。若有未确认操作，先核对报告与游戏状态，避免重复接取或开战。

| 模式 | 行为 |
| --- | --- |
| `read_only` | 只读任务板，不接取、不开战。开启竞赛识别后实机读板也可能产生调用 |
| `current` | 仅续做本人已接挑战，没有已接挑战就跳过 |
| `accept_one` | 优先续做，允许自动接取一次，完成一条后结束竞赛项 |
| `continuous` | 允许连续接取，达到个人目标或挑战上限后停止竞赛项 |
| 省略 `games_mode` | 使用旧版进度适配器，不自动接取。请与新版队列分开运行 |

`personal_target` 是本期个人积分目标，留空或省略时采用本期个人上限。`goal.target` 保留单条挑战的条件数值，不能填写个人分。例如挑战要求累计掠夺 100,000 金币、个人目标为 1,200 分，可分别填写 `goal.target = 100000` 和 `personal_target = 1200`。留空单条目标时以实际卡片要求为准。只考虑主村普通对战可累计、无需获胜的受支持挑战。连续模式的 `max_challenges` 默认 1，连续无进展场数上限 `max_stalled_battles` 默认 2。勾选「达标结束整轮」后成功达标就结束整个队列。整轮仍受主配置 `stop.max_runs`、时间、搜敌和金币上限约束。

## 命令行选择与保存

下例只预演，另存一份允许连续接取的方案。重用该文件时会保留接取模式。

```powershell
python -m autococ.cli run --config config.example.toml --routine docs/examples/hybrid-daily.toml --games-mode continuous --personal-target 1200 --max-challenges 2 --max-stalled-battles 2 --strategy edrag_hybrid --dry-run --save-routine my-games.json
python -m autococ.cli run --config config.example.toml --routine my-games.json --dry-run
```

竞赛参数要求队列中恰有一项已启用的部落竞赛。`--strategy edrag_hybrid` 覆盖已启用的刷资源和可战斗的新版竞赛。仅想修改一项时在对应的 `[[routine.tasks]]` 中写 `strategy = "edrag_hybrid"`。`--save-routine` 只配合 `--dry-run` 新建 JSON，不覆盖旧文件，不保存授权或密钥。方案可能含本机文件路径，请留在本机。

实机使用本机主配置 `--config config.toml`，确认 `runtime.dry_run = false` 后去掉 `--dry-run` 和 `--save-routine`。按 Ctrl+C 停止。固定单轮和组合验收入口不接受这些覆盖参数。

## 外发授权与实机条件

主配置中可添加下表。以下默认值关闭两类外发。导入方案、修改打法或启用旧版异常恢复都不会授予新功能外发权限。

```toml
[hybrid_ai]
battle_enabled = false
activity_enabled = false
strict_scout_names = false
max_requests = 20
max_cost_cny = 1.0
api_key_env = "DEEPSEEK_API_KEY"
```

仅在同意对应外发与费用后，将相应用途设为 `true`。战前只发送通过侦察核验的裁片，可能保留公开游戏名、部落名或徽章。设置 `strict_scout_names = true` 时名称定位不确定即拒发。竞赛识别使用脱敏编号卡片、任务文字和必要数值。两类请求共用每轮调用次数和费用预算。密钥由指定的环境变量提供，文件只写变量名。独立的异常恢复有自己的开关和限额。

实机沿用日常队列的设备、版本、兵组、回村和核账保护。雷龙清边需要战前授权，不能靠旧打法替代。[本期图标任务板](clan-games-hybrid.md)可在未授权外发时本地只读，显示个人分和已接挑战进度。续做或接取需要当期操作校准、竞赛授权与已验证的操作能力。缺少校准或证据时可能跳过或停止。报告中请分别核对个人积分、挑战进度和战斗结果，跳过或预演不计作真实完成。
