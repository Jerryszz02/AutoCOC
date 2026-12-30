"""Desktop plans. Store a validated routine with its desktop settings and checksum."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4

from .desktop import RunOptions
from .errors import ConfigError
from .plans import NAMES, target_text
from .routine_config import (BATTLE_KINDS, GoalConfig, RoutineConfig, TaskSpec,
                             routine_from_dict, routine_to_dict)
from .single_round import PRICE, template


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def save_json(path, payload, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temp.open("x", encoding="utf8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        if json.loads(temp.read_bytes()) != payload:
            raise ConfigError("文件回读校验失败")
        if exclusive:
            os.link(temp, path)
        else:
            temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Preferences:
    emulator: bool = True
    game: bool = True
    # The inner event_line plan always remains one search / one battle.
    farm: tuple[str, ...] = ()
    any_full: bool = False
    rounds: int = 1
    seconds: int = 900
    free_only: bool = False
    pause_after: str = ""

    def validate(self, plan):
        if not all(type(v) is bool for v in (self.emulator, self.game, self.any_full, self.free_only)):
            raise ConfigError("无效的启动或执行开关")
        if (not isinstance(self.farm, tuple) or len(set(self.farm)) != len(self.farm)
                or set(self.farm) - NAMES.keys()):
            raise ConfigError("重复或无效的赠兵补库设置")
        if self.pause_after and not any(t.id == self.pause_after and t.kind in ("collect", "request", "train")
                                        for t in plan.tasks):
            raise ConfigError("续办位置不匹配")
        if self.farm and not any(t.strategy == "event_line" for t in plan.tasks):
            raise ConfigError("补库缺少赠兵任务")
        if type(self.rounds) is not int or not 1 <= self.rounds <= 100 or (
                type(self.seconds) is not int or not 1 <= self.seconds <= 86400):
            raise ConfigError("请检查补库场数和时长上限")

    def startup(self):
        return { (True, True): "按需启动模拟器和游戏", (True, False): "仅按需启动模拟器",
                 (False, True): "仅按需启动游戏", (False, False): "只复用前台游戏"}[self.emulator, self.game]


def enabled(plan):
    return tuple(t for t in plan.tasks if t.enabled)


def goal_key(t):
    if t.kind == "resources":
        return "full" if t.goal.full_resources or t.goal.resource_targets else "count"
    return "clan" if t.kind == "clan_games" else "event"


def short_goal(t):
    if t.strategy == "event_line":
        return "活动赠兵"
    if t.kind == "resources":
        g = t.goal
        if g.resource_targets or g.full_resources:
            if g.resource_targets:
                return target_text(t)
            return (" 或 " if g.match_any else "、").join(NAMES[k] for k in g.full_resources) + "满仓"
        return f"打 {g.battles or t.max_battles} 场"
    if t.kind == "clan_games":
        return target_text(t).split(" · ")[0] if t.games_mode != "continuous" else (
            f"竞赛 {t.personal_target} 分" if t.personal_target else "竞赛个人满分")
    if t.kind == "event":
        return f"战场寻宝{t.goal.target}个"
    return {"collect": "收集资源", "request": "免费求援", "train": "检查军队",
            "ore_inventory": "读取矿石"}[t.kind]


def new_task(kind, *, task_id=None):
    uid = task_id or "task_" + uuid4().hex[:12]
    if kind == "gift":
        return TaskSpec(uid, "resources", strategy="event_line", goal=GoalConfig(battles=1),
                        max_battles=1, max_searches=1,
                        max_duration_sec=800)
    if kind == "resources":
        return TaskSpec(uid, kind, strategy="edrag_hybrid", max_searches=2, goal=GoalConfig(battles=3))
    if kind == "clan_games":
        return TaskSpec(uid, kind, games_mode="read_only", max_searches=2, max_challenges=10)
    if kind == "event":
        return TaskSpec(uid, kind, strategy="edrag_hybrid", event_track="battle_treasure",
                        max_searches=2, goal=GoalConfig(target=10))
    return TaskSpec(uid, kind)


def defaults():
    collect, request, train, battle = (new_task(k, task_id=k) for k in
                                       ("collect", "request", "train", "resources"))
    sample = RoutineConfig((collect, request, replace(train, enabled=False), battle),
                           name="日常方案", max_searches=6, max_gold=10800, max_duration_sec=1800)
    farm = replace(battle, max_battles=3, goal=GoalConfig(full_resources=("gold", "elixir")))
    morning = RoutineConfig((collect, request), name="早间收集")
    noon = replace(sample, tasks=(collect, farm), name="午间补库")
    evening = replace(sample, tasks=(train, replace(battle, max_battles=3)), name="晚间刷资源")
    gift = RoutineConfig((new_task("gift"),), name="活动赠兵一字划", max_searches=1, max_gold=PRICE)
    single = template()
    single = replace(single, tasks=tuple(replace(t, enabled=t.kind == "resources") for t in single.tasks))
    return (single, sample, morning, noon, evening, gift)


def searches(plan, pref, max_runs=None):
    if pref.free_only:
        return 0
    tasks = enabled(plan)
    if pref.farm and any(t.strategy == "event_line" for t in tasks):
        return min(pref.rounds, max_runs) if max_runs is not None else pref.rounds
    maximum = 0
    remaining = max_runs
    for t in sorted(tasks, key=lambda t: t.max_searches, reverse=True):
        if t.kind not in BATTLE_KINDS or t.games_mode == "read_only":
            continue
        count = min(t.max_battles, t.goal.battles or t.max_battles)
        if remaining is not None:
            count = min(count, remaining)
            remaining -= count
        maximum += t.max_searches * count
    return min(plan.max_searches, plan.max_gold // PRICE, maximum)


def model_summary(plan, pref, ai, recovery):
    from decimal import Decimal
    from .deepseek_client import RESERVE_CNY
    active = enabled(plan)
    battle = any(t.strategy == "edrag_hybrid" for t in active)
    if pref.free_only or not (battle or recovery):
        return "关闭"
    if battle and not ai.battle_enabled:
        return "战斗未启用"
    if not ai.activity_enabled and any(t.games_mode in ("current", "accept_one", "continuous") for t in active):
        return "竞赛识别未启用"
    if not os.environ.get(ai.api_key_env):
        return f"未配置环境变量 {ai.api_key_env}"
    count = min(ai.max_requests, int(Decimal(str(ai.max_cost_cny)) / RESERVE_CNY))
    return f"最多 {count} 次 / {count * RESERVE_CNY:.2f} 元"


def issues(plan, pref, max_runs=None):
    active = enabled(plan)
    if not active:
        return ["请勾选至少一项任务"]
    if any(t.strategy == "event_line" for t in active) and len(active) > 1:
        return ["赠兵必须单独运行，请另存为独立方案"]
    plan.validate()
    pref.validate(plan)
    required = 0
    problems = []
    for t in active:
        if t.kind == "resources" and t.goal.battles:
            required += t.goal.battles
            if t.goal.battles > t.max_battles:
                problems.append(f"{t.id} 目标超过单项场数上限")
        if pref.free_only and (t.goal.battles or t.games_mode not in ("", "read_only")):
            problems.append("免费检查禁止指定场数、接取和活动战斗")
        if t.strategy == "event_line" and (pref.pause_after or pref.free_only):
            problems.append("赠兵仅支持独立单场或限额补库")
    if pref.farm and not any(t.strategy == "event_line" for t in active):
        problems.append("补库方案需要启用赠兵任务")
    if max_runs is not None and (pref.rounds if pref.farm else required) > max_runs:
        problems.append(f"目标超过整轮场数上限 {max_runs} 场，请修改目标或在设置中调整")
    if required > min(plan.max_searches, plan.max_gold // PRICE):
        problems.append(f"至少需搜敌 {required} 次，请检查整轮次数和金币上限")
    return list(dict.fromkeys(problems))


def packed(plan, pref):
    pref.validate(plan)
    values = dict(plan=routine_to_dict(plan), settings=json.loads(json.dumps(asdict(pref))))
    return dict(**values, sha256=digest(values))


def unpacked(item):
    values = {key: item[key] for key in ("plan", "settings")}
    if item["sha256"] != digest(values):
        raise ConfigError("方案与启动设置摘要冲突")
    settings = dict(values["settings"])
    if not isinstance(settings.get("farm"), list):
        raise ConfigError("无效的附加设置")
    settings["farm"] = tuple(settings["farm"])
    plan, pref = routine_from_dict(values["plan"]), Preferences(**settings)
    if packed(plan, pref) != item:
        raise ConfigError("方案含未知字段")
    return plan, pref


def read_desktop_plans(path):
    """Validate a saved library before showing names. No settings or files are changed."""
    doc = json.loads(path.read_bytes())
    if (not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("plans"), dict)
            or doc.get("current") not in doc["plans"]
            or doc.get("digest") != digest({k: v for k, v in doc.items() if k != "digest"})):
        raise ConfigError("方案版本未知或文件损坏")
    return doc


def import_desktop_plan(document, name):
    """Accept only plans that already selected fixed planning, maintenance, or a dedicated gift."""
    item = document["plans"][name]
    if "fixed" not in item["settings"]:
        plan, pref = unpacked(item)
    else:
        source = {k: item[k] for k in ("plan", "settings")}
        if item.get("sha256") != digest(source):
            raise ConfigError("方案与启动设置摘要冲突")
        settings = dict(item["settings"])
        fixed = settings.pop("fixed")
        raw = dict(item["plan"])
        # Previous defaults included unavailable tasks. Disabled placeholders
        # have no execution effect and must never become newly enabled actions.
        raw["tasks"] = [row for row in raw["tasks"]
                        if row.get("enabled") is not False or row["kind"] not in ("event_reward", "donate")]
        if not isinstance(fixed, list) or sorted(fixed) != sorted(
                row["id"] for row in raw["tasks"] if row.get("strategy") == "edrag_hybrid"):
            raise ConfigError("原方案未明确选择 DeepSeek 战前固定计划，请重新设置")
        plan = routine_from_dict(raw)
        if not isinstance(settings.get("farm"), list):
            raise ConfigError("无效的附加设置")
        settings["farm"] = tuple(settings["farm"])
        pref = Preferences(**settings)
        pref.validate(plan)
    if plan.name != name:
        raise ConfigError("方案名称不匹配")
    return plan, pref


class Library:
    """Keep paid plans separate. Existing local-only plans never gain model access on upgrade."""
    def __init__(self, base):
        self.base = base
        self.path = base.source_path.with_suffix(".deepseek.tasks.desktop.json")
        self.marker = base.source_path.with_suffix(".deepseek.migrated.desktop.json")
        self.options = replace(RunOptions.from_config(base), dry_run=base.runtime.dry_run)
        self.revision = None
        self.plans = {}
        self.previous_library = base.source_path.with_suffix(".tasks.desktop.json").is_file()
        if self.path.exists() or self.marker.exists():
            self.read()
            return
        for plan in defaults():
            self.plans[plan.name] = (plan, Preferences())
        self.current = next(iter(self.plans))
        if base.routine:
            self.current = base.routine.name
            self.plans[self.current] = (base.routine, Preferences())

    def read(self):
        if not self.path.is_file() or not self.marker.is_file():
            raise ConfigError("方案迁移未完成或附加文件丢失，请恢复一致备份")
        doc = read_desktop_plans(self.path)
        if json.loads(self.marker.read_bytes()) != {"version": 1}:
            raise ConfigError("方案版本未知或文件损坏，禁止实机")
        self.plans = {k: unpacked(v) for k, v in doc["plans"].items()}
        self.current = doc["current"]
        if self.current not in self.plans or any(k != p.name for k, (p, _) in self.plans.items()):
            raise ConfigError("方案名称不匹配")
        self.options = replace(self.options, serial=doc["serial"], max_runs=doc["max_runs"])
        self.options.validate()
        self.revision = doc["digest"]

    def check(self):
        if self.revision is None:
            if self.marker.exists() or self.path.exists():
                raise ConfigError("其他窗口已修改方案，请重新打开")
        else:
            other = Library(self.base)
            if other.revision != self.revision:
                raise ConfigError("其他窗口已修改方案，请重新打开")

    def save(self, plan, pref, *, rename=None):
        from .queue_lock import plan_lock
        plans = self.plans.copy()
        if rename:
            plans.pop(rename)
        plans[plan.name] = (plan, pref)
        doc = dict(version=1, current=plan.name, serial=self.options.serial, max_runs=self.options.max_runs,
                   plans={k: packed(*v) for k, v in plans.items()})
        for entry in doc["plans"].values():
            unpacked(entry)
        doc["digest"] = digest(doc)
        with plan_lock():
            self.check()
            if self.revision is None:
                save_json(self.marker, {"version": 1}, exclusive=True)
            else:
                save_json(self.path.with_suffix(".previous.desktop.json"), json.loads(self.path.read_bytes()))
            save_json(self.path, doc)
            self.read()
