# AutoCOC

Windows 上的部落冲突日常任务助手。双击 [启动AutoCOC.cmd](启动AutoCOC.cmd) 打开任务窗口。每次打开都从**离线预演**开始。

## 初次安装

在项目根目录用 PowerShell 运行下列命令。需要带 Tk 的 Python 3.12 或更高版本。已有本机配置时保留原文件。

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
if (-not (Test-Path -LiteralPath .\config.toml)) {
    Copy-Item -LiteralPath .\config.example.toml -Destination .\config.toml
}
.\.venv\Scripts\python.exe -m autococ.cli check --config .\config.toml
.\启动AutoCOC.cmd
~~~

配置检查只验证文件格式。窗口中的「设置与工具 → 运行前检查」还会检查任务、预算、本地识别组件、报告目录和未决操作。实机执行时再核对设备、游戏和账号。

## 选择任务

在方案菜单新建、复制或导入方案，勾选任务后可以用 Alt 加上下方向键调整顺序。核对场数、搜敌次数、金币上限和运行时长，再点「开始预演」。预演没有真实战果，也不会启动游戏或请求模型。

| 任务 | 行为 |
| --- | --- |
| 主村日常 | 收集资源、免费请求援军、只读检查军队。矿石库存需单独运行。 |
| 自动战斗 | 可按场数、己方库存目标或满仓条件停止。每个对手只请求一次 DeepSeek 战前决策。 |
| 部落竞赛 | 可以只读任务板。选择参赛或接取时还要核对本期资格、授权和预算。 |
| 战场寻宝 | 限时活动，按需添加。活动关闭时无需用它验证普通日常或界面。 |
| 活动赠兵一字划 | 仅使用战斗栏的额外赠兵，独立运行。每轮只搜一次，不调用模型，不更改常规配兵。 |

可导入 [日常与战斗](docs/examples/deepseek-daily.toml)、[竞赛只读](docs/examples/clan-games-read-only.toml) 或 [独立赠兵](routine.event-line.toml)。新版在基础配置旁单独保存方案库和校验标记。使用「方案 → 导入」从已有的 `*.tasks.desktop.json` 选择兼容方案，导入后保存为副本。旧的本地打法不会自动转成付费任务。

## 实机与费用

实机仅支持 MuMu 实例 1、ADB 端口 16416、2560 × 1440 画面和国际服中文界面 19.32.21（190032022）。本机需已有核验过的主村参考图和校验记录。程序可从本机已核验记录中导入，缺少参考时会停止，避免误操作其他账号。常规战斗会先核对当前配兵，包括 10 条雷电飞龙、3 个天使、2 个法师和 2 个弓箭手。

[示例配置](config.example.toml) 默认关闭模型。使用 DeepSeek 实机战斗时，在 config.toml 的 [hybrid_ai] 中显式设置 `battle_enabled = true` 和 `strict_scout_names = true`，并通过环境变量 `DEEPSEEK_API_KEY` 提供密钥。竞赛战斗还需要 `activity_enabled = true`。确认实机执行前检查窗口中的费用提示。每次模型请求预占 0.05 元，受本次次数和金额、可用余额及本机累计 20 元额度限制。每次搜敌另计 1,800 游戏金币。

常规战斗只发送遮挡文字后生成的阵图和可用兵种等战前信息。DeepSeek 决定跳过或进攻，选择投兵方向、英雄和法术落点及整套执行时序。本地校验后按计划执行，不以对方资源数字或昵称相似度筛选对手。主村账号核对、己方库存、搜敌扣费和结算核账仍在本地进行。

运行中点「停止」或按 Esc。遇到无法确认的操作时，先查看报告目录及用户目录下的 `.autococ/single-pending.json`，核实上次结果后再处理。不要直接删除未决标记或重复执行。

## 离线验证

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\simulate_round.py
.\.venv\Scripts\python.exe scripts\simulate_round.py --timeline
~~~

两种模拟分别检查日常队列和固定战斗计划。需要复查已有本地记录时可查看 `scripts/replay_daily.py --help`。离线结果不代表当前游戏服务器或实际模型已联通。
