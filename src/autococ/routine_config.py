"""Shared, versioned daily-task configuration used by the CLI and desktop."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re

from .errors import ConfigError

RESOURCES = ("gold", "elixir", "dark_elixir")
TASK_KINDS = ("collect", "request", "donate", "train", "event_reward", "ore_inventory",
              "resources", "event", "clan_games")
BATTLE_KINDS = frozenset(("resources", "event", "clan_games"))
GAMES_MODES = ("read_only", "current", "accept_one", "continuous")
FREE_REWARD_TARGETS = ("shiny", "glowy")
_DEFAULT_RESOURCE_FILTER = object()


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class ResourceFilter:
    enabled: bool = True
    min_gold: int | None = None
    min_elixir: int | None = None
    min_dark_elixir: int | None = None
    min_total: int | None = None

    def validate(self):
        if type(self.enabled) is not bool:
            raise ConfigError("resource_filter.enabled must be boolean")
        for key in ("min_gold", "min_elixir", "min_dark_elixir", "min_total"):
            if getattr(self, key) is not None:
                _integer(getattr(self, key), f"resource_filter.{key}")


@dataclass(frozen=True)
class GoalConfig:
    resource_targets: dict[str, int] = field(default_factory=dict)
    full_resources: tuple[str, ...] = ()
    adapter_path: str = ""
    target: int | None = None
    building_type: str = ""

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
        if not isinstance(self.adapter_path, str) or not isinstance(self.building_type, str):
            raise ConfigError("goal adapter_path and building_type must be strings")
        if self.building_type not in ("", "air_defense", "spell_factory"):
            raise ConfigError("Supported clan targets: air_defense, spell_factory")


@dataclass(frozen=True)
class TaskSpec:
    id: str
    kind: str
    enabled: bool = True
    strategy: str = "two_edge"
    strategy_file: str = ""
    max_battles: int = 10
    max_duration_sec: int = 1800
    max_searches: int = 30
    resource_filter: ResourceFilter = field(default=_DEFAULT_RESOURCE_FILTER)
    goal: GoalConfig = field(default_factory=GoalConfig)
    free_reward_target: str = ""
    stop_on_goal: bool = False
    continue_on_limit: bool = False
    games_mode: str = ""
    personal_target: int | None = None
    max_challenges: int = 1
    max_stalled_battles: int = 2
    event_track: str = ""

    def __post_init__(self):
        if self.resource_filter is _DEFAULT_RESOURCE_FILTER:
            default = (ResourceFilter(min_total=300000) if self.kind == "resources" or self.games_mode
                       else ResourceFilter(enabled=False))
            object.__setattr__(self, "resource_filter", default)

    def validate(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", self.id):
            raise ConfigError("task.id must be a short lowercase identifier")
        if self.kind not in TASK_KINDS or type(self.enabled) is not bool:
            raise ConfigError("Invalid daily task kind/enabled")
        if not isinstance(self.free_reward_target, str):
            raise ConfigError("task.free_reward_target must be a string")
        if self.kind == "event_reward":
            targets = FREE_REWARD_TARGETS if self.enabled else ("",) + FREE_REWARD_TARGETS
            if self.free_reward_target not in targets:
                raise ConfigError("event_reward requires free_reward_target shiny or glowy when enabled")
        elif self.free_reward_target:
            raise ConfigError("free_reward_target is only valid for event_reward tasks")
        if not isinstance(self.strategy, str) or not isinstance(self.strategy_file, str):
            raise ConfigError("task strategy and strategy_file must be strings")
        if self.strategy not in ("two_edge", "edrag_line", "verified", "edrag_hybrid", "event_line"):
            raise ConfigError("Unknown legacy strategy; use strategy_file for a TOML strategy")
        if self.games_mode not in ("", *GAMES_MODES) or self.games_mode and self.kind != "clan_games":
            raise ConfigError("Invalid clan_games mode")
        if self.strategy == "edrag_hybrid" and self.kind != "resources" and not self.games_mode:
            raise ConfigError("edrag_hybrid requires resources or a new clan_games mode")
        if self.personal_target is not None:
            _integer(self.personal_target, "task.personal_target", 1)
        if not self.games_mode and (self.personal_target is not None or self.max_challenges != 1
                                    or self.max_stalled_battles != 2):
            raise ConfigError("Clan Games options require an explicit games_mode")
        for key in ("max_battles", "max_duration_sec", "max_searches", "max_challenges", "max_stalled_battles"):
            _integer(getattr(self, key), f"task.{key}", 1)
        if not isinstance(self.resource_filter, ResourceFilter) or not isinstance(self.goal, GoalConfig):
            raise ConfigError("task resource_filter and goal must use their shared definitions")
        self.resource_filter.validate()
        self.goal.validate()
        if self.event_track not in ("", "battle_treasure"):
            raise ConfigError("无法识别活动类型")
        if self.event_track and (self.kind != "event" or self.strategy != "two_edge"
                                 or self.goal != GoalConfig(target=self.goal.target)
                                 or self.goal.target is None or self.goal.target > 10):
            raise ConfigError("战场寻宝仅支持单边投放和 1 至 10 个累计宝箱目标")
        if self.strategy == "event_line" and (
                self.kind != "resources" or self.strategy_file or self.resource_filter.enabled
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
        if "resource_filter" in data:
            data["resource_filter"] = _construct(ResourceFilter, data["resource_filter"])
        if not isinstance(data.get("goal", {}), dict):
            raise ConfigError("task.goal must be a table")
        goal = dict(data.get("goal", {}))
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


def default_routine(config) -> RoutineConfig:
    if getattr(config, "routine", None) is not None:
        return config.routine
    from .strategies import is_line_strategy
    profile = config.profiles.get("core-loop", next(iter(config.profiles.values())))
    tasks = []
    for kind in TASK_KINDS:
        enabled = kind != "ore_inventory" and ("battle" if kind == "resources" else kind) in profile.enabled_tasks
        tasks.append(TaskSpec(kind, kind, enabled=enabled, strategy=config.battle.strategy,
            strategy_file=config.battle.strategy_file if kind == "resources" else "",
            max_battles=config.stop.max_runs, max_duration_sec=config.stop.max_duration_sec,
            max_searches=config.battle.max_searches,
            resource_filter=(config.battle.resource_filter if kind == "resources" and config.battle.resource_filter is not None
                else ResourceFilter(enabled=kind == "resources" and not is_line_strategy(config.battle.strategy),
                                    min_total=config.battle.min_expected_resources))))
    result = RoutineConfig(tuple(tasks))
    result.validate()
    return result
