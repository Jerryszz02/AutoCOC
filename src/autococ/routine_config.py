"""Versioned daily-task configuration for desktop plans and offline simulations."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re

from .errors import ConfigError

RESOURCES = ("gold", "elixir", "dark_elixir")
TASK_KINDS = ("collect", "request", "train", "ore_inventory",
              "resources", "event", "clan_games")
BATTLE_KINDS = frozenset(("resources", "event", "clan_games"))
GAMES_MODES = ("read_only", "current", "accept_one", "continuous")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}")


def reject_opponent_filter(data):
    """Only accept an explicitly disabled placeholder from a saved plan."""
    if "resource_filter" not in data:
        return
    old = data["resource_filter"]
    if (not isinstance(old, dict) or old.get("enabled") is not False
            or set(old) - {"enabled", "min_gold", "min_elixir", "min_dark_elixir", "min_total"}
            or any(v is not None for k, v in old.items() if k != "enabled")):
        raise ConfigError("本地侦察资源筛选已移除，请清除旧筛选条件")


@dataclass(frozen=True)
class GoalConfig:
    resource_targets: dict[str, int] = field(default_factory=dict)
    full_resources: tuple[str, ...] = ()
    target: int | None = None
    match_any: bool = False
    battles: int | None = None

    def validate(self):
        if type(self.match_any) is not bool:
            raise ConfigError("Choose one target per resource and a boolean match_any")
        if self.battles is not None:
            _integer(self.battles, "goal.battles", 1)
            if self.resource_targets or self.full_resources:
                raise ConfigError("Choose battle count or inventory targets")
        if not isinstance(self.resource_targets, dict) or set(self.resource_targets) - set(RESOURCES):
            raise ConfigError("goal.resource_targets supports gold, elixir and dark_elixir")
        for key, value in self.resource_targets.items():
            _integer(value, f"goal.resource_targets.{key}", 1)
        if not isinstance(self.full_resources, (tuple, list)) or any(x not in RESOURCES for x in self.full_resources):
            raise ConfigError("goal.full_resources contains an unknown resource")
        if set(self.resource_targets) & set(self.full_resources):
            raise ConfigError("同一资源只能选库存数值或满仓")
        if len(set(self.full_resources)) != len(self.full_resources):
            raise ConfigError("goal.full_resources contains duplicates")
        if self.target is not None:
            _integer(self.target, "goal.target", 1)


@dataclass(frozen=True)
class TaskSpec:
    id: str
    kind: str
    enabled: bool = True
    strategy: str = ""
    max_battles: int = 10
    max_duration_sec: int = 1800
    max_searches: int = 30
    goal: GoalConfig = field(default_factory=GoalConfig)
    stop_on_goal: bool = False
    continue_on_limit: bool = False
    games_mode: str = ""
    personal_target: int | None = None
    max_challenges: int = 1
    max_stalled_battles: int = 2
    event_track: str = ""

    def validate(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", self.id):
            raise ConfigError("task.id must be a short lowercase identifier")
        if self.kind not in TASK_KINDS or type(self.enabled) is not bool:
            raise ConfigError("Invalid daily task kind/enabled")
        if self.games_mode not in ("", *GAMES_MODES) or bool(self.games_mode) != (self.kind == "clan_games"):
            raise ConfigError("部落竞赛必须明确选择竞赛模式")
        if self.kind in BATTLE_KINDS and self.games_mode != "read_only":
            if self.strategy not in ("edrag_hybrid", "event_line"):
                raise ConfigError("战斗任务须明确选择 DeepSeek 战前固定计划或独立赠兵")
        elif self.strategy != "":
            raise ConfigError("非战斗任务不能配置进攻方式")
        if self.personal_target is not None:
            _integer(self.personal_target, "task.personal_target", 1)
        if not self.games_mode and (self.personal_target is not None or self.max_challenges != 1
                                    or self.max_stalled_battles != 2):
            raise ConfigError("Clan Games options require an explicit games_mode")
        for key in ("max_battles", "max_duration_sec", "max_searches", "max_challenges", "max_stalled_battles"):
            _integer(getattr(self, key), f"task.{key}", 1)
        if not isinstance(self.goal, GoalConfig):
            raise ConfigError("task.goal must use the shared definition")
        self.goal.validate()
        if self.event_track not in ("", "battle_treasure") or bool(self.event_track) != (self.kind == "event"):
            raise ConfigError("无法识别活动类型")
        if self.event_track and (self.strategy != "edrag_hybrid" or self.goal != GoalConfig(target=self.goal.target)
                                 or self.goal.target is None or self.goal.target > 10):
            raise ConfigError("战场寻宝需要 DeepSeek 战前固定计划和 1 至 10 个累计宝箱目标")
        if self.strategy == "event_line" and (
                self.kind != "resources"
                or self.max_battles != 1 or self.max_searches != 1 or self.goal != GoalConfig(battles=1)):
            raise ConfigError("活动赠兵只支持单次搜敌、单场战斗，不筛选资源或混用其他打法")
        if type(self.stop_on_goal) is not bool or type(self.continue_on_limit) is not bool:
            raise ConfigError("Invalid goal/limit policy")


@dataclass(frozen=True)
class RoutineConfig:
    tasks: tuple[TaskSpec, ...]
    maintenance_interval_sec: int = 0
    version: int = 1
    max_searches: int = 2
    max_gold: int = 3600
    max_duration_sec: int = 900
    name: str = "日常"

    def validate(self):
        if type(self.version) is not int or self.version != 1:
            raise ConfigError("Unsupported routine version")
        for key in ("max_searches", "max_gold", "max_duration_sec"):
            _integer(getattr(self, key), key, 1)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("Routine name required")
        _integer(self.maintenance_interval_sec, "maintenance_interval_sec")
        if not isinstance(self.tasks, (tuple, list)) or not self.tasks:
            raise ConfigError("A routine requires tasks")
        seen = set()
        for task in self.tasks:
            if not isinstance(task, TaskSpec):
                raise ConfigError("Invalid task specification")
            task.validate()
            if task.id in seen:
                raise ConfigError(f"Duplicate task id: {task.id}")
            seen.add(task.id)
        active = [task for task in self.tasks if task.enabled]
        if any(task.strategy == "event_line" for task in active) and (
                len(active) != 1 or self.max_searches != 1 or self.max_gold != 1800 or self.maintenance_interval_sec):
            raise ConfigError("活动赠兵须独立运行，限搜 1 次、1,800 金币")


def _construct(cls, values):
    if not isinstance(values, dict):
        raise ConfigError(f"{cls.__name__} must be a table")
    try:
        return cls(**values)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid {cls.__name__}: {exc}") from exc


def routine_from_dict(payload: dict) -> RoutineConfig:
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
        raise ConfigError("routine.tasks must be an array of task tables")
    values = dict(payload)
    tasks = []
    for item in values.pop("tasks"):
        if not isinstance(item, dict):
            raise ConfigError("Each routine task must be a table")
        data = dict(item)
        if data.pop("strategy_file", "") != "" or data.pop("free_reward_target", "") != "":
            raise ConfigError("该任务引用了已移除的领奖或策略文件，请重新选择任务")
        # Old plans populated the same strategy on maintenance rows. Never
        # auto-upgrade a battle row to a paid model request.
        if data.get("strategy") == "two_edge" and (data.get("kind") not in BATTLE_KINDS
                                                    or data.get("games_mode") == "read_only"):
            data["strategy"] = ""
        reject_opponent_filter(data)
        data.pop("resource_filter", None)
        if not isinstance(data.get("goal", {}), dict):
            raise ConfigError("task.goal must be a table")
        goal = dict(data.get("goal", {}))
        if goal.pop("adapter_path", "") != "" or goal.pop("building_type", "") != "":
            raise ConfigError("不再支持旧活动适配器或定点建筑策略")
        if isinstance(goal.get("full_resources"), list):
            goal["full_resources"] = tuple(goal["full_resources"])
        data["goal"] = _construct(GoalConfig, goal)
        tasks.append(_construct(TaskSpec, data))
    result = _construct(RoutineConfig, {**values, "tasks": tuple(tasks)})
    result.validate()
    return result


def routine_to_dict(routine: RoutineConfig) -> dict:
    routine.validate()
    # JSON-compatible containers also make settings independent of dataclass internals.
    import json
    payload = json.loads(json.dumps(asdict(routine)))
    # Preserve the exact serialization and checksum of existing desktop plans.
    for task in payload["tasks"]:
        if not task["event_track"]:
            del task["event_track"]
    return payload
