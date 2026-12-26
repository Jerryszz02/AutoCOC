# 混合战斗集中验收

> 本页记录原批，不要用它重试首场。两次首场均失败，历史预占保留。新批使用[工具验收入口](tool-reliability.md)。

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

事前延迟验证只在首场前执行。先在本机查看准备外发的脱敏 PNG，确认身份、部落和 HUD 文字已遮挡，按顺序保留已复核文件与对应侦察原帧、时间窗的映射。下例的 `samples` 每项是原始侦察图路径、已复核的 PNG 路径和该场可用秒数。仅在外发和费用已获授权时执行。

```python
from hashlib import sha256
from time import monotonic
from uuid import uuid4

from autococ.hybrid_acceptance import latency_client
from autococ.hybrid_battle import DIRECTIONS, ZONES
from autococ.queue_lock import run_lock

samples = list(samples)
digests = tuple(sha256(png.read_bytes()).hexdigest() for _, png, _ in samples)
with run_lock(), latency_client(config_path, allow_redacted_battle=True,
                                reviewed_digests=digests) as client:
    for scout, _, window in samples:
        ticket = client.start_battle(image_path=scout, directions=DIRECTIONS, zones=ZONES,
                                     request_id=uuid4().hex, deadline=monotonic() + window)
        try:
            advice = ticket.result()
        finally:
            ticket.cancel()
```

所有样本共用一个客户端。预占前要求 1 至 12 个不同摘要。传输前从最终请求中提取唯一一张 PNG，再次核对摘要，每张只允许发送一次。内容变化或未复核时停止，不回退到原图。退出即停止，禁止另建客户端补跑。任务板全程本地识别。配置中的模型费用上限可以高于本批预占额，不能据此增加调用、搜敌或试打次数。

## 实机分阶段执行

先确认唯一实例、当前账号和主村已在前台。战斗验收另要求军队满编 352。入口不会启动或重启游戏。沿用产品日常互斥锁、未决操作标记、版本、前台、价格、军队、资源筛选、逐批投放和库存核账检查。每次付费搜敌前检查密钥格式和模型余额，不额外联网试探密钥有效性。

1. 如需读板，单独运行 `& $python -B $entry board --config $config --live`。核对活动列表、任务板和已确认的金色已接卡详情。不点未接卡、放弃或奖励。按产品路径读取配置同目录下的 `reports/clan-games.local.json`。实测图标板仅核对计数、进度和已接条件，不授予接取权限。其他未校准布局可能只留证并返回 `calibration_required`，不计通过。读板失败后先人工检查现场。若原报告确认零战斗、零请求，已修复识别且确认回到主村，可显式追加 `--reviewed-board <失败的读板运行编号>` 做一次零预算补采。每个失败编号仅可复核一次，记录另存为 `board-<原编号>.*.json`，不覆盖原记录。
2. 战斗要求环境中已有 `DEEPSEEK_API_KEY`。不要把值放入命令或报告。旧配置缺少 `[hybrid_ai]` 时，显式参数仅为本进程启用脱敏阵图分析。已有该段时须已启用 `battle_enabled`。首场单独运行 `& $python -B $entry first --config $config --live --allow-redacted-battle`。
3. 首场成功后暂停。人工复核首场报告、事件、画面、六批投兵、搜敌、回村库存、宝石和未决操作。在确认无误后，将首场真实运行编号填入 `$reviewed`，再单独运行 `& $python -B $entry follow --config $config --live --allow-redacted-battle --reviewed-first $reviewed`。程序重验首场报告、事件摘要和运行编号。传参代表操作人已复核，程序不能代替人工判断。

战斗只执行混合雷龙资源战，可能同时推进已接挑战。禁止接新挑战、放弃、收集、求援、捐兵、购买、领奖、开箱及弹窗确认。验收期间投兵前检查失败时，禁止点击投降。观察到自然进入战斗或结算后，沿用普通结算和回村核验，仍记录为投兵失败。遇到奖励画面或未经核实的控件立即停止输入，可能停留在原界面。不要为了回村或核账继续点击。按 Ctrl+C 中断，禁止自动重试。

### 单独授权的首场补测

仅适用于本批原首场搜敌 1 次、模型尝试 0 次、投兵 0 次，随后经人工复核自然结算和回村的情形。原始报告、失败结果和预占均保留。入口核对原场次的事件、独立核账凭据 `review-<原编号>/receipt.json`、报告摘要、已归档的未决标记和库存变化。存在未决操作时不得开始。不能通过补测把原记录改为成功。

单独获准后，在 `first` 命令追加 `--replacement-for <原失败编号>`，结果独立写入 `replacement-first.*.json`，仅限一次。只有补测首场成功且人工复核通过，才能在 `follow` 命令同时传入 `--replacement-for <原失败编号>` 和 `--reviewed-first <成功补测编号>`。失败时保持后续三场锁定。

包括原失败在内，最多 5 场、9 次实际搜敌、16,200 游戏金币。模型仍最多尝试 20 次。原首场的 0.10 元预占继续保留，连同其余阶段最多预占 1.10 元。本机本批配置的 20 元仅作总上限，不更改产品默认设置或服务商账户限额。

## 本机证据

验收台账和报告固定保存在 `$HOME/.autococ/hybrid-acceptance-20261225/`，不改变普通日常报告目录。查看 `<阶段>.reserved.json`、`<阶段>.result.json`、`run-<运行编号>.json`、同名 Markdown 及 `<运行编号>/events.jsonl` 和帧目录。实机仅以 `passed=true` 计通过。

目录被重定向、当前工作树旧目录 `reports/hybrid-acceptance/` 中仍有记录，或进程异常退出遗留 `active.lock` 时，入口会拒绝执行。先人工核对预算和未决操作，不得切换工作树绕过检查。原有保护仍使用用户目录下的 `.autococ/daily.lock` 和 `.autococ/single-pending.json`。不得删除、改写台账或未决标记来重跑。原图、事件和私有配置仅留本机，不上传。
