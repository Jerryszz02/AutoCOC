"""Closed plan schema. All device choices are derived from confirmed goals locally."""
from dataclasses import asdict, dataclass, field, replace
from uuid import uuid4

from ..errors import FlowError
from ..routine_config import RESOURCES, GoalConfig

HOME = ("collect", "request", "train")
TERMINAL = ("done", "stopped")


@dataclass(frozen=True)
class Plan:
    battles: int = 0
    full: list = field(default_factory=list)
    targets: dict = field(default_factory=dict)
    any_full: bool = False
    before: list = field(default_factory=list)
    interval: int = 0
    strategy: str = "regular"
    ore: bool = False
    close: bool = False
    cap: int = 0
    after: int = 0
    seconds: int = 0

    def __post_init__(self):
        for value in (self.battles, self.interval, self.cap, self.after, self.seconds):
            if type(value) is not int or not 0 <= value <= 10**9:
                raise ValueError("场数、上限和间隔须为非负整数")
        if any(type(v) is not bool for v in (self.any_full, self.ore, self.close)):
            raise ValueError("无效的计划开关")
        if self.strategy not in ("regular", "event", "prefer_event"):
            raise ValueError("未知打法")
        for values, allowed in ((self.before, HOME), (self.full, RESOURCES)):
            if (type(values) is not list or any(x not in allowed for x in values)
                    or len(set(values)) != len(values)):
                raise ValueError("未知或重复的任务或资源")
        self.goal.validate()
        if self.interval and not self.before:
            raise ValueError("周期维护需选择维护内容")
        if self.after and not self.stock:
            raise ValueError("先补满再打需要资源目标")
        if self.cap and self.cap < self.battles:
            raise ValueError("场次上限低于最低场数")
        if not (self.battles or self.stock or self.before or self.ore or self.seconds):
            raise ValueError("请指定任务目标")

    @property
    def goal(self):
        return GoalConfig(resource_targets=self.targets, full_resources=tuple(self.full), match_any=self.any_full)

    @property
    def stock(self):
        return bool(self.full or self.targets)


def initial():
    return dict(status="draft", version=0, plan=None, count=0, wins=0, searches=0, started=None,
                inventory=None, capacities={}, due=None, maintenance=0, queue=[], action=None,
                after_base=None, finished=[], phase="等待确认", retries=0, earned={}, fallback=False)


def revised(s, patch, mode):
    old = Plan(**s["plan"]) if s["plan"] else None
    if mode == "append":
        if set(patch) != {"battles"} or type(patch["battles"]) is not int or patch["battles"] <= 0:
            raise ValueError("追加需要明确的正整数场数")
        if not old:
            return Plan(**patch)
        active = int(bool((s["action"] or {}).get("deployed")))
        minimum = max(old.battles, s["count"] + active) + patch["battles"]
        return replace(old, battles=minimum)
    if mode == "replace" and old:
        return Plan(**{**asdict(old), "full": [], "targets": {}, "battles": 0,
                       "cap": 0, "after": 0, "seconds": 0, "any_full": False, **patch})
    if mode == "edit" and old:
        return replace(old, **patch)
    if mode not in ("set", "replace", "edit"):
        raise ValueError("未知的计划变更")
    return Plan(**patch)


def confirm(store, task, version, message, patch, mode="set", *, budget=..., preview=None):
    if not message:
        raise ValueError("缺少消息编号")
    with store.change(task, version=version, message=message, budget=budget) as s:
        if s["status"] in TERMINAL or s.get("sealed"):
            raise FlowError("任务已结束或正在执行收尾动作")
        new = revised(s, patch, mode)
        if preview is not None and asdict(new) != preview:
            raise FlowError("本场进度已变化，请重新确认目标")
        previous = s["plan"] or {}
        if not previous or s["status"] == "draft":
            s["queue"] = new.before.copy()
        elif previous["before"] != new.before:
            s["queue"] = [k for k in new.before if k in s["queue"] or k not in previous["before"]]
        if previous.get("strategy") != new.strategy:
            s["fallback"] = False
        if previous.get("interval") != new.interval:
            s["due"] = None
        if any(previous.get(k) != asdict(new)[k] for k in ("full", "targets", "any_full", "after")):
            s["after_base"] = None
        s.update(plan=asdict(new), version=version + 1)
    store.log(task, event="计划已确认", version=version + 1, plan=asdict(new))


def pick(s, now):
    """Only run after a fresh, stable home observation taken for this plan version."""
    plan = Plan(**s["plan"])
    if s["action"]:
        return "recover"
    if s.get("sealed"):
        if plan.ore and "ore_inventory" not in s["finished"]:
            return "ore_inventory"
        return "close" if plan.close and "close" not in s["finished"] else "done"
    if s["queue"]:
        return s["queue"][0]
    if plan.interval and s["due"] is None:
        s["due"] = now + plan.interval
    if s["inventory"] is None:
        return "observe"
    goals = dict(plan.targets)
    for name in plan.full:
        capacity = s["capacities"].get(name)
        if type(capacity) is not int or capacity <= 0:
            return "observe"
        goals[name] = capacity
    if any(type(s["inventory"].get(k)) is not int for k in goals):
        return "observe"
    reached = not goals or (any if plan.any_full else all)(s["inventory"][k] >= v for k, v in goals.items())
    if reached and plan.after and s["after_base"] is None:
        s["after_base"] = s["count"]
    if plan.after and s["after_base"] is not None:
        reached = s["count"] >= s["after_base"] + plan.after
    complete = (reached and s["count"] >= plan.battles and now >= s["started"] + plan.seconds)
    if complete or plan.cap and s["count"] >= plan.cap:
        s["outcome"] = "目标完成" if complete else "达到场数上限，目标未全部达成"
        if plan.ore and "ore_inventory" not in s["finished"]:
            return "ore_inventory"
        if plan.close and "close" not in s["finished"]:
            return "close"
        return "done"
    if plan.interval and now >= s["due"]:
        s.update(queue=plan.before.copy(), due=now + plan.interval, maintenance=s["maintenance"] + 1)
        return s["queue"][0]
    if s["inventory"].get("gold", 0) < 1800:
        return "wait_gold"
    return "event" if plan.strategy != "regular" and not s["fallback"] else "regular"


def begin(s, kind):
    if s["action"] or s["status"] != "running":
        raise FlowError("已有未决动作或当前不能执行")
    s["action"] = dict(id=uuid4().hex, kind=kind, deployed=False, version=s["version"])
    if kind in ("close", "ore_inventory"):
        s["sealed"] = True
    return s["action"]["id"]


def finish(s, token, result):
    action = s["action"]
    if not action or action["id"] != token:
        raise FlowError("重复或过期的动作回执")
    kind = action["kind"]
    if kind in ("regular", "event"):
        if result.get("ended") and (result.get("deployed") or action["deployed"]):
            s["count"] += 1
            s["wins"] += int(result.get("victory") is True)
            if type(result.get("victory")) is not bool:
                s["unknown_results"] = s.get("unknown_results", 0) + 1
        if kind == "event" and result.get("unavailable") and s["plan"]["strategy"] == "prefer_event":
            s["fallback"] = True
    elif kind in HOME:
        if kind in s["queue"]:
            s["queue"].remove(kind)
    else:
        s["finished"].append(kind)
        if kind == "ore_inventory":
            s["ores"] = result.get("ores")
    s.update(action=None, inventory=None, retries=0)
    if kind in ("regular", "event"):
        s["empty_rounds"] = 0 if result.get("deployed") else s.get("empty_rounds", 0) + 1
