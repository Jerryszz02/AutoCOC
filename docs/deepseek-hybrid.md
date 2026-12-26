# DeepSeek 战前选边与竞赛识别

战斗和竞赛各自授权，共享一个 GameSession 的次数、费用和在途请求。两项默认关闭。旧公告恢复有独立开关。配置只存环境变量名，离线预检只看环境变量是否存在，实机在模型授权检查和发送时读取进程环境。主配置示例如下。

```toml
[hybrid_ai]
battle_enabled = false
activity_enabled = false
strict_scout_names = false
max_requests = 20
max_cost_cny = 1.0
api_key_env = "DEEPSEEK_API_KEY"
```

真实入口调用 `get_client(session)`，同一轮复用同一对象，`runtime.dry_run` 强制禁用。配置表拒绝未知字段和类型转换，次数为 1 到 10000 的整数，费用为大于 0 且不超过 10000 元的有限数值。任一上限不足即拒绝。密钥不要出现在配置、命令行、截图或报告里。

## 发送内容与限额

按 [图像输入](https://api-docs.deepseek.com/zh-cn/guides/vision/)、[非思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)、[JSON 输出](https://api-docs.deepseek.com/zh-cn/guides/json_mode/) 和 [对话接口](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/) 实现。固定 HTTPS POST 到 `api.deepseek.com/chat/completions`，使用 `deepseek-flash`、`thinking.type=disabled`、`json_object` 和一张内联 PNG。不跟随重定向、不重试、不提供工具。2026-12-26 已用 12 张复核过的脱敏历史阵图完成[联网计时](PROGRESS.md)。外发前仍需确认[当前定价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)符合本机预算。

- 仅战前用途允许裁片残留公开游戏名、部落名或徽章。默认继续遮挡定位到的文字和徽章。只有公开名定位不确定可继续，`strict_scout_names = true` 时也会阻断。两种模式都检查账号标识、聊天、登录、支付、通知等敏感线索。定位失败的例外不适用于未知错误、竞赛和异常恢复。自动检测可能漏识或误拒，不能据此把任意历史图片作为侦察画面发送。
- 战前只接收已核实的侦察帧。按 1280×720 基准保留中央 1080×418，遮掉边缘面板并用独立本地 RapidOCR 检测器遮盖文字框。黄色标方向，红色标防区。单独裁图支持 2560×1440 和 1280×720 源图。实机战前只接收当前会话 2560×1440 侦察帧，并复核阶段、控件、资源来源、对手序号、遮挡与摘要。OCR 无证据、区域异常、编号重叠均不发。遮挡可能漏掉小字，也可能遮住关键建筑，首次授权前应在本机检查裁剪结果。
- 竞赛使用本地校准区域，最大占整图 80%。先全黑，只保留识别出的页面标签和卡片框内符合任务词表的文字区域。没有候选时只保留页面标签并标 P1。只传卡号、可选预计秒数及白名单预算，不传原 OCR、卡片坐标、账号、请求编号、本机路径或任意附加字段。卡片条件由模型独立读图，再与本地逐项比对。未识别出可用文字时拒绝，不回退到发送原图。
- 以计划引用的 [高峰未命中价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) 每百万输入 2 元、输出 8 元估算。每个尝试固定预留 **0.05 元**。以 16384 输入和最多 2048 输出估算为 0.049152 元，战斗输出另限 160。失败、取消、超时、缺用量均不退预留。默认最多 20 次合计预留 1 元。返回用量超出假设时拒绝结果并封停本轮。输入 token 只能事后由服务端确认，本地上限约束预留金额，无法保证服务端账单。价格变化、分词和图片计费都可能造成偏差。
- `client.records` 每次只保留用途、规则版本、时间窗、结果状态、毫秒耗时、预留金额及可用的 HTTP 数字状态码、token 统计与估算。首段响应体耗时可能包含保活空白。未结束时状态为 `pending`。阵图隐私校验拒绝时记录 `local redaction refused`，本次不发送图片，仍保留预算预占。响应头、错误正文和模型原文不写日志。

## 调用约定

所有期限都是绝对 `time.monotonic()` 秒。客户端另限 25 秒，包含图像处理、传输和校验。请求 ID 在本轮内唯一，战斗侦察文件也不能复用。新请求废弃旧结果，旧线程未退出则直接拒绝，不排队。取消使票据立即失效并尝试中断已连接套接字，已经发出的请求仍可能计费。本地 OCR 或系统解析域名可能稍后才退出。

### 战前

`start_battle(*, image_path, directions, zones, request_id, deadline)` 返回异步票据，`done()` 轮询，`result()` 返回已校验字典或抛 `FlowError`，`cancel()` 废弃结果。两个映射的值均为原图 0..1 坐标。上游按同一对手的倒计时至少留 5 秒，继续收紧截止时间，离开侦察或开始执行前取消。当前调用方 `hybrid_battle.py` 只支持西侧 A、B 与 Z1 至 Z3。方向编号按优先级排列，防区仅供参考。

```json
{"entry":["B","A"],"threat":["Z2"],"reason":"avoid_sweeper"}
```

规则版本 `edrag-1.0` 位于 `deepseek_protocol.py` 的 `BATTLE_RULES`，每次战前请求实际附带。按已核对的 [Termynater 选边](https://www.youtube.com/watch?v=d-WrmFzglIQ&t=156s)、[清边和中路推进](https://www.youtube.com/watch?v=d-WrmFzglIQ&t=173s) 与 [第二场清边](https://www.youtube.com/watch?v=d-WrmFzglIQ&t=345s)，优先避开空气炮逆风，比较直达核心的建筑连续性和外圈分流。现有 10 雷龙在同侧两端各 1 条，等本地证实缺口后在中段铺 8 条，另有 3 天使、2 法师和 2 弓箭手，无普通气球。[The Barracks 的图腾时机](https://www.youtube.com/watch?v=QyifP9741tA&t=139s) 与 [投石炮示例](https://www.youtube.com/watch?v=QyifP9741tA&t=166s) 仅用于提示重点防区。实际接敌、技能、投兵及收尾均由本地核实，战中零调用。可行理由限定为 `avoid_sweeper/chain/core/funnel`，拒绝为 `{"entry":[],"threat":[],"reason":"skip"}`。未知编号、重复编号、额外指令、未完成或过期响应一律无效。

### 竞赛

`choose_activity(*, image_path, roi, candidates, context, request_id, deadline)` 同步返回 `page, choice, cards, reason`。页面取 `board/detail/active/completed/other`。候选为 C1 等编号到卡片字典，字典必须含整图归一化 `bbox`，与 `roi` 均按左、上、右、下排列。可附正整数 `estimated_sec`。上下文仅取 `read_only` 布尔值和 `remaining_points/remaining_sec/remaining_battles` 非负整数。

卡片返回 `id, village, mode, objective, cumulative, target, points, duration_sec, requires_win`。当前只接受主村 `home`、多人对战 `multiplayer`，目标为 `loot_gold/loot_elixir/destruction`。仅任务板允许选择累计且无需胜利的候选。只读、详情、已接及无候选时 `choice` 必须为 null。只识别页面时传空候选，返回空卡片列表。理由限定为 `efficiency/verified/read_only/no_match/unknown`。本地还要核实页面、候选完整性、时限和详情，模型结果不具备输入权限。

## 离线预演与授权后计时

在工作树中运行专用测试。测试强制阻断真实 HTTPS，使用模拟响应和合成图片，覆盖 15 秒窗口内的 12 秒、14.999 秒、恰好到期及 18 秒返回。

```powershell
$env:PYTHONPATH = 'E:/projects/AutoCOC-hybrid/src'
& E:/projects/AutoCOC/.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider -q tests/test_deepseek_client.py
```

下列 Python 函数只读本机侦察样本，不初始化游戏、ADB 或输入设备。默认使用模拟跳过，`review` 可接收裁剪后的 PNG 字节供本机人工检查。仅在已明确允许外发该样本并承担费用后，传入已启用战斗的配置和经人工复核的裁剪图 SHA-256。实际发送前会再次核对摘要。一次调用只测一张，批量测量应复用同一客户端并统一管理总预算。

```python
import base64
from hashlib import sha256
import json
import time
from uuid import uuid4

from autococ.deepseek_client import DeepSeekClient, HybridAIConfig, _post
from autococ.errors import FlowError
from autococ.hybrid_battle import DIRECTIONS, ZONES


def measure(path, *, review=None, approved_digest=None, config=None, window=15):
    def transport(payload, ticket, key_env):
        url = payload["messages"][0]["content"][1]["image_url"]["url"]
        png = base64.b64decode(url.split(",", 1)[1])
        digest = sha256(png).hexdigest()
        if approved_digest is not None:
            if digest != approved_digest:
                raise FlowError("Unreviewed sample")
            return _post(payload, ticket, key_env)
        if review:
            review(png, digest)
        skip = dict(entry=[], threat=[], reason="skip")
        return json.dumps({"choices": [{"finish_reason": "stop",
                           "message": {"content": json.dumps(skip)}}]}).encode()

    if approved_digest is None:
        config = HybridAIConfig(battle_enabled=True, max_requests=1, max_cost_cny=.05)
    elif not config or not config.battle_enabled:
        raise FlowError("Explicit authorization required")
    client = DeepSeekClient(config, transport=transport)
    ticket = client.start_battle(image_path=path, directions=DIRECTIONS, zones=ZONES,
                                 request_id=uuid4().hex, deadline=time.monotonic()+window)
    try:
        answer = ticket.result()
    except FlowError:
        answer = None
    finally:
        ticket.cancel()
    return dict(simulated=approved_digest is None, answer=answer, metrics=client.records[0])
```

只留结果和耗时。按每张图资源通过时的实际剩余窗口计时，分别统计冷启动与后续请求的中位数、P95、按时有效率和人工接受率，超时和跳过均纳入分母。预演不证明实机决策质量。仍需用本期任务板与详情验证遮挡、编号和识别准确率。
