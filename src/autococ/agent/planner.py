"""Text-only DeepSeek planning. Replies are proposals and never run tools directly."""
from dataclasses import asdict
from hashlib import sha256
import json
import re
import time

from ..deepseek_client import BattleTicket, _post
from ..deepseek_protocol import decode, parse
from ..errors import FlowError
from .goals import revised
from .store import OUTPUT, money


SYSTEM = """你是部落冲突日常助手。只返回一个JSON对象，不执行任何操作。
action必填。只查状态用progress，暂停pause，继续resume，停止stop，不明确或不支持用clarify。
创建任务set，明确替换主目标replace，修改或增删部分字段edit，额外再打N场append。
只有这四种计划动作带plan对象，只输出必要字段，未提及的不要输出。append只能有battles。
battles是累计最低场数，append例外为增量。cap是最多场数。full是要刷满的资源数组，
三仓为["gold","elixir","dark_elixir"]，黑油和暗黑重油都指dark_elixir，任一满仓另加any_full:true。
targets为资源到目标数字的映射。刷满后再打N场使用after:N。seconds为明确持续秒数。
before是按顺序执行的工具数组，collect收资源、request免费求援、train只读查军队，日常维护指这三项。
interval是周期维护秒数，有周期要包含before。strategy可选regular常规、event只用活动赠兵、prefer_event赠兵优先无则常规。
查矿石为ore:true，完成关闭指定模拟器为close:true。不能购买、充值、换号、花宝石、控制其他实例或任意坐标。
预算金额用顶层budget数字，不限用null，只改总预算用action:budget，没提预算绝不输出budget。
已有任务时“改成打五场”是replace，“再来五把”是append，“只刷黑油”是replace。
不要把否定当要求。不能只因提到一个动作就添加该动作。停止、进度等单一指令只输出action。
禁止其他字段。current为null时，任何支持的具体操作都是新建set。非战斗工具都可独立运行，
无需指定战斗、策略或其他目标。“查”和“看”军队、矿石必须启动对应工具，progress仅查询当前运行中的任务。
收菜、点气泡、收采集器指collect。叫援兵、要兵指request，不是活动赠兵。三矿指矿石。
只在明确说“最多”时加cap。默认全部达标，只有明确说“任一”才用any_full。不要提供默认值。
示例：
只收菜 → {"action":"set","plan":{"before":["collect"]}}
请发援兵 → {"action":"set","plan":{"before":["request"]}}
核实军队 → {"action":"set","plan":{"before":["train"]}}
库存里有多少矿石 → {"action":"set","plan":{"ore":true}}
打三局再看矿 → {"action":"set","plan":{"battles":3,"ore":true}}
三仓都补满 → {"action":"set","plan":{"full":["gold","elixir","dark_elixir"]}}"""


def redact(text):
    if not isinstance(text, str) or not 0 < len(text.strip()) <= 500:
        raise ValueError("请输入 1 至 500 字的任务")
    if re.search(r"https?://|@|#|[a-zA-Z0-9_-]{14,}|密钥|密码|验证码|手机号|账号|帐号|用户名|昵称|邮箱|[A-Za-z]:\\", text):
        raise ValueError("请移除账号、联系方式、链接、凭据和个人信息")
    return re.sub(r"\s+", " ", text).strip()


def ask(wallet, kind, prompt, data, message, *, transport=_post, stop=None):
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(prompt.encode()) + len(text.encode()) > 12000:
        raise ValueError("请缩短任务指令")
    payload = dict(model="deepseek-flash", thinking=dict(type="disabled"), temperature=0,
                   response_format=dict(type="json_object"), max_tokens=OUTPUT[kind],
                   messages=[dict(role="system", content=prompt), dict(role="user", content=text)])
    key = sha256(f"{wallet.task}/{kind}/{message}".encode()).hexdigest()
    wallet.reserve(kind, request_id=key)
    now = time.monotonic()
    ticket = BattleTicket(kind, now, now + 22, stop)
    try:
        raw = transport(payload, ticket, "DEEPSEEK_API_KEY")
        envelope = decode(raw)
        wallet.settle(key, envelope.get("usage"))
        ticket.remaining()
        return parse(envelope)
    except Exception:
        raise FlowError("模型超时或回复无法验证，未执行建议") from None
    finally:
        ticket._finished.set()


def validate(s, reply):
    if type(reply) is not dict or set(reply) - {"action", "plan", "budget"}:
        raise ValueError("拒绝未登记的参数")
    action = reply["action"]
    if action in ("progress", "pause", "resume", "stop", "clarify"):
        if set(reply) != {"action"}:
            raise ValueError("控制请求不能夹带其他动作")
    elif action == "budget":
        if set(reply) != {"action", "budget"}:
            raise ValueError("请明确任务预算")
    elif action in ("append", "replace", "edit", "set"):
        if type(reply.get("plan")) is not dict or not reply["plan"]:
            raise ValueError("缺少计划")
        reply = dict(reply, preview=asdict(revised(s, reply["plan"], action)))
    else:
        raise ValueError("回应包含未知操作")
    if "budget" in reply:
        money(reply["budget"])
    return dict(reply, version=s["version"])


def propose(wallet, text, message, **options):
    s = wallet.store.load(wallet.task)
    text = redact(text)
    controls = {"暂停": "pause", "继续": "resume", "停止": "stop", "进度": "progress",
                "还差多少": "progress", "查询进度": "progress"}
    if text in controls:
        return validate(s, dict(action=controls[text]))
    data = dict(instruction=text, current=s["plan"], completed=s["count"])
    reply = ask(wallet, "plan", SYSTEM, data, message, **options)
    if wallet.store.load(wallet.task)["version"] != s["version"]:
        raise FlowError("回复已过期，未修改计划")
    return validate(s, reply)


def diagnose(wallet, scene, stage, message, **options):
    # Send enums only. A fresh local classifier must authorize any subsequent device input.
    if scene not in ("unknown", "popup", "loading", "disconnected", "battle", "settlement"):
        raise ValueError("未登记的场景")
    allowed = ["wait", "inspect", "pause"]
    answer = ask(wallet, "diagnose", "只返回JSON对象，唯一字段action只能从allowed选择。未知弹窗禁止点击，"
                 "可等待加载、重新识别或挂起。", dict(scene=scene, battle=bool(stage), allowed=allowed),
                 message, **options)
    if set(answer) != {"action"} or answer["action"] not in allowed:
        raise FlowError("拒绝模型建议的未知恢复动作")
    return answer["action"]
