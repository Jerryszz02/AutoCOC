"""Desktop plans. Preserve CLI routines verbatim and bind UI-only choices to each copy."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

from .desktop import load_options, settings_path
from .errors import ConfigError
from .plans import load_library, NAMES, target_text
from .routine_config import (BATTLE_KINDS, GoalConfig, ResourceFilter, RoutineConfig, TaskSpec,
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
    fixed: tuple[str, ...] = ()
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
        if not all(isinstance(v, tuple) and len(v) == len(set(v)) for v in (self.fixed, self.farm)):
            raise ConfigError("重复或无效的任务设置")
        permitted = {t.id for t in plan.tasks if t.kind == "resources" and t.strategy == "edrag_hybrid"}
        if set(self.fixed) - permitted or set(self.farm) - NAMES.keys():
            raise ConfigError("固定计划或赠兵目标与任务不匹配")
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
    return tuple(t for t in plan.tasks if t.enabled and t.kind != "donate")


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
        if t.event_track:
            return f"战场寻宝{t.goal.target}个"
        return f"活动 {t.goal.target or '指定档位'}"
    return {"collect": "收集资源", "request": "免费求援", "train": "检查军队",
            "donate": "捐兵已暂停", "ore_inventory": "读取矿石", "event_reward": "领取免费奖励"}[t.kind]


def new_task(kind, *, task_id=None):
    uid = task_id or "task_" + uuid4().hex[:12]
    if kind == "gift":
        return TaskSpec(uid, "resources", strategy="event_line", goal=GoalConfig(battles=1),
                        resource_filter=ResourceFilter(enabled=False), max_battles=1, max_searches=1,
                        max_duration_sec=800)
    if kind == "resources":
        return TaskSpec(uid, kind, max_searches=2, goal=GoalConfig(battles=3))
    if kind == "clan_games":
        return TaskSpec(uid, kind, games_mode="read_only", max_searches=2, max_challenges=10)
    if kind == "event":
        return TaskSpec(uid, kind, max_searches=2, goal=GoalConfig(target=1000))
    return TaskSpec(uid, kind, free_reward_target="shiny" if kind == "event_reward" else "")


def defaults():
    collect, request, train, battle, reward = (new_task(k, task_id=k) for k in
                                             ("collect", "request", "train", "resources", "event_reward"))
    sample = RoutineConfig((collect, request, replace(train, enabled=False), battle, replace(reward, enabled=False)),
                           name="日常方案", max_searches=6, max_gold=10800, max_duration_sec=1800)
    farm = replace(battle, max_battles=3, goal=GoalConfig(full_resources=("gold", "elixir")))
    morning = RoutineConfig((collect, request), name="早间收集")
    noon = replace(sample, tasks=(collect, farm), name="午间补库")
    evening = replace(sample, tasks=(train, replace(battle, max_battles=3)), name="晚间刷资源")
    gift = RoutineConfig((new_task("gift"),), name="活动赠兵一字划", max_searches=1, max_gold=PRICE)
    return (sample, morning, noon, evening, template(), gift)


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
    needs = recovery or any(t.games_mode != "read_only" and (t.strategy == "edrag_hybrid" or t.games_mode)
                            for t in enabled(plan))
    if not needs or pref.free_only:
        return "关闭"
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
        if pref.free_only and (t.goal.battles or (t.kind == "event" and not t.event_track)
                               or t.games_mode not in ("", "read_only")):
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
    for key in ("fixed", "farm"):
        if not isinstance(settings[key], list):
            raise ConfigError("无效的附加设置")
        settings[key] = tuple(settings[key])
    plan, pref = routine_from_dict(values["plan"]), Preferences(**settings)
    if packed(plan, pref) != item:
        raise ConfigError("方案含未知字段")
    return plan, pref


class Library:
    """One atomic document for all plans. The migration marker prevents silent downgrade."""
    def __init__(self, base):
        self.base = base
        self.path = base.source_path.with_suffix(".tasks.desktop.json")
        self.marker = base.source_path.with_suffix(".migrated.desktop.json")
        self.old = (settings_path(base.source_path), base.source_path.with_suffix(".plans.desktop.json"))
        self.options = load_options(self.old[0], base)
        self.revision = None
        self.plans = {}
        if self.path.exists() or self.marker.exists():
            self.read()
            return
        old = load_library(self.old[1])
        for p in defaults():
            self.plans[p.name] = (p, Preferences(emulator=p.name in ("日常方案", "活动赠兵一字划")))
        self.current = next(iter(self.plans))
        if self.options.routine:
            self.current = self.options.routine.name
            old[self.current] = self.options.routine
        for name, plan in old.items():
            self.plans[name] = (plan, Preferences(emulator=False, game=not any(
                t.strategy == "event_line" for t in enabled(plan))))

    def read(self):
        if not self.path.is_file() or not self.marker.is_file():
            raise ConfigError("方案迁移未完成或附加文件丢失，请恢复一致备份")
        doc = json.loads(self.path.read_bytes())
        if (json.loads(self.marker.read_bytes()) != {"version": 1} or doc.get("version") != 1
                or doc.get("digest") != digest({k: v for k, v in doc.items() if k != "digest"})):
            raise ConfigError("方案版本未知或文件损坏，禁止实机")
        self.plans = {k: unpacked(v) for k, v in doc["plans"].items()}
        self.current = doc["current"]
        if self.current not in self.plans or any(k != p.name for k, (p, _) in self.plans.items()):
            raise ConfigError("方案名称不匹配")
        self.options = replace(self.options, serial=doc["serial"], max_runs=doc["max_runs"], dry_run=True)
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
                for path in self.old:
                    backup = path.with_suffix(".before-task-ui.desktop.json")
                    if path.is_file() and not backup.exists():
                        shutil.copy2(path, backup)
                save_json(self.marker, {"version": 1}, exclusive=True)
            else:
                save_json(self.path.with_suffix(".previous.desktop.json"), json.loads(self.path.read_bytes()))
            save_json(self.path, doc)
            self.read()
