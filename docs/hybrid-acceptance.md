# 混合战斗集中验收

仅供总调度在各开发线交付后，对指定 MuMu 实例执行一次验收。普通日常入口和自行实例化的模型客户端不经过这里的预算台账，验收期间不要使用。全程保持项目要求的临时电源请求。

## 离线预演

在当前工作树根目录打开 PowerShell。示例假设虚拟环境和主配置都在此目录。如需复用其他目录的虚拟环境或主配置，将 `$python` 和 `$config` 改为对应的绝对路径。脚本优先从自身工作树导入源码，读取指定配置，不写回。默认只校验方案和策略文件，不读取密钥、不连接设备、不占用额度。

```powershell
$python = '.venv/Scripts/python.exe'
$entry = 'scripts/hybrid_acceptance.py'
$config = 'config.toml'
& $python -B $entry board --config $config
& $python -B $entry first --config $config
& $python -B $entry follow --config $config
```

## 一次性预算

| 阶段 | 模型次数 | 预占元 | 战斗 | 搜敌 | 金币 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 可选的事前延迟验证 | 12 | 0.60 | 0 | 0 | 0 |
| board | 0 | 0 | 0 | 0 | 0 |
| first | 2 | 0.10 | 1 | 2 | 3,600 |
| follow | 6 | 0.30 | 3 | 6 | 10,800 |
| 合计上限 | 20 | 1.00 | 4 | 8 | 14,400 |

同一 Windows 用户的所有工作树共用本次验收台账，联网、首场、后续试打各限一次。切换工作树或主配置不会重置预算。进入阶段前独占本机运行锁，先持久化全额预占，再连接设备或提供客户端。失败、取消、超时和未使用的额度都不退回。按产品客户端每次 0.05 元的预算估算预占，不查询服务商账单。主配置更低的调用数或费用上限也生效。

事前延迟验证由总调度在首场前通过 Python 上下文 `with latency_client(config_path, allow_redacted_battle=True) as client:` 接入，函数位于 `autococ.hybrid_acceptance`。所有样本共用该客户端的 `start_battle`，只允许已核对的阵图样本，经产品脱敏流程发送。上下文本身不发起请求。退出即停止，禁止另建客户端补跑。任务板全程本地识别。

## 实机分阶段执行

先确认唯一实例、当前账号和主村已在前台。战斗验收另要求军队满编 352。入口不会启动或重启游戏。沿用产品日常互斥锁、未决操作标记、版本、前台、价格、军队、资源筛选、逐批投放和库存核账检查。每次付费搜敌前检查密钥格式和模型余额，不额外联网试探密钥有效性。

1. 如需读板，单独运行 `& $python -B $entry board --config $config --live`。核对活动列表、任务板和已确认的金色已接卡详情。不点未接卡、放弃或奖励。按产品路径读取配置同目录下的 `reports/clan-games.local.json`。实测图标板仅核对计数、进度和已接条件，不授予接取权限。其他未校准布局可能只留证并返回 `calibration_required`，不计通过。读板失败后先人工检查现场。若原报告确认零战斗、零请求，已修复识别且确认回到主村，可显式追加 `--reviewed-board <失败的读板运行编号>` 做一次零预算补采。每个失败编号仅可复核一次，记录另存为 `board-<原编号>.*.json`，不覆盖原记录。其他阶段不可补跑。
2. 战斗要求环境中已有 `DEEPSEEK_API_KEY`。不要把值放入命令或报告。旧配置缺少 `[hybrid_ai]` 时，显式参数仅为本进程启用脱敏阵图分析。已有该段时须已启用 `battle_enabled`。首场单独运行 `& $python -B $entry first --config $config --live --allow-redacted-battle`。
3. 首场成功后暂停。人工复核首场报告、事件、画面、六批投兵、搜敌、回村库存、宝石和未决操作。在确认无误后，将首场真实运行编号填入 `$reviewed`，再单独运行 `& $python -B $entry follow --config $config --live --allow-redacted-battle --reviewed-first $reviewed`。程序重验首场报告、事件摘要和运行编号。传参代表操作人已复核，程序不能代替人工判断。

战斗只执行混合雷龙资源战，可能同时推进已接挑战。禁止接新挑战、放弃、收集、求援、捐兵、购买、领奖、开箱及弹窗确认。遇到奖励画面或搜敌耗尽需结束战斗时停止输入，可能停留在原界面。不要为了回村或核账继续点击。按 Ctrl+C 中断，禁止自动重试。

## 本机证据

验收台账和报告固定保存在 `$HOME/.autococ/hybrid-acceptance-20261225/`，不改变普通日常报告目录。查看 `<阶段>.reserved.json`、`<阶段>.result.json`、`run-<运行编号>.json`、同名 Markdown 及 `<运行编号>/events.jsonl` 和帧目录。实机仅以 `passed=true` 计通过。

目录被重定向、当前工作树旧目录 `reports/hybrid-acceptance/` 中仍有记录，或进程异常退出遗留 `active.lock` 时，入口会拒绝执行。先人工核对预算和未决操作，不得切换工作树绕过检查。原有保护仍使用用户目录下的 `.autococ/daily.lock` 和 `.autococ/single-pending.json`。不得删除、改写台账或未决标记来重跑。原图、事件和私有配置仅留本机，不上传。
