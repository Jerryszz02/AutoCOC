"""Opt-in stage 1.5 run. Only confirmed game actions advance this clock."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
import math
from pathlib import Path

from .daily_evidence import NO_OPPORTUNITY_REASONS, VERIFIED_CHECK_REASONS
from .errors import ConfigError, FlowError
from .routine_config import GoalConfig, RoutineConfig, TaskSpec
from .single_round import PRICE, ROOT, SingleRunner, verified_battle


MIN_SECONDS = 3600
MIN_BATTLES = 10
MIN_COLLECT = 3
MIN_REQUEST = 2
MAX_BATTLES = 14
MAX_SEARCHES = 24
MAX_SECONDS = 6600
INTERVAL = 1200
SUCCESS = "combo_targets_met"
DESCRIPTION = ("组合验收 1.5｜连续 ≥ 60 分钟，完整战斗 ≥ 10 场，收集检查 ≥ 3 次，免费求援检查 ≥ 2 次。"
               "回村核账达标即停。每 20 分钟回村维护，上限 14 场、110 分钟、24 次搜敌、43,200 金币。")


def combo_plan() -> RoutineConfig:
    return RoutineConfig((
        TaskSpec("collect", "collect"), TaskSpec("request", "request"),
        TaskSpec("farm", "resources", max_battles=MAX_BATTLES, max_searches=4,
                 max_duration_sec=6000, goal=GoalConfig(battles=MAX_BATTLES)),
    ), name="组合验收 1.5", max_duration_sec=MAX_SECONDS, maintenance_interval_sec=INTERVAL,
       max_searches=MAX_SEARCHES, max_gold=MAX_SEARCHES * PRICE)


class ComboRunner(SingleRunner):
    """Only explicit acceptance mode opts in. A normal 14-battle plan stays unchanged."""

    combo_acceptance = True

    def validate_plan(self, routine):
        plan = combo_plan()
        farm = replace(plan.tasks[-1], strategy_file=str(ROOT / "strategies/single_edge.toml"))
        if routine != replace(plan, tasks=(*plan.tasks[:-1], farm)) or self.config.routine != routine:
            raise ConfigError("组合验收只允许预设的单边打法、队列和预算")

    def run_routine(self, routine):
        self.validate_plan(routine)
        return super().run_routine(routine)


def check_window(now: datetime) -> None:
    """Local MuMu 1 is shared with MAA. Reserve the entire run plus cleanup."""
    end = now + timedelta(seconds=MAX_SECONDS, minutes=5)
    for day in (now, now + timedelta(days=1)):
        for hour in (5, 17):
            start = day.replace(hour=hour, minute=50, second=0, microsecond=0)
            until = start + timedelta(minutes=40)
            if now < until and end > start:
                raise ConfigError(f"组合验收与 MuMu 1 预留时段 {start:%H:%M}–{until:%H:%M} 冲突，"
                                  "请在 MAA 结束后另选完整时段")


def _require(ok, reason):
    if not ok:
        raise FlowError(f"组合验收证据异常，{reason}")


class ComboProgress:
    """Shared by the live stop decision and the offline evidence reader."""

    def __init__(self, directory: Path):
        self.frames = (directory / "frames").resolve()
        self.elapsed = 0.0
        self.battles = set()
        self.wins = self.searches = 0
        self.checks = {"collect": 0, "request": 0}
        self.successes = self.checks.copy()
        self._check_images = set()
        self._battle_images = set()

    @property
    def ready(self):
        return (self.elapsed >= MIN_SECONDS and len(self.battles) >= MIN_BATTLES
                and self.checks["collect"] >= MIN_COLLECT and self.checks["request"] >= MIN_REQUEST)

    def summary(self):
        return dict(elapsed_sec=self.elapsed, battles=len(self.battles), wins=self.wins,
                    checks=self.checks.copy(), successes=self.successes.copy(),
                    searches=self.searches, gold=self.searches * PRICE, targets_met=self.ready)

    def frame(self, value):
        path = Path(value)
        # Reports can contain "reports/<id>/frames/..." relative to the original cwd.
        if not path.is_absolute():
            _require(path.parent.parts[-2:] == self.frames.parts[-2:] and ".." not in path.parts,
                     "截图不属于本次运行")
            path = self.frames / path.name
        _require(path.resolve().parent == self.frames and path.is_file() and path.stat().st_size > 0,
                 f"缺少本次截图 {path.name}")
        return path

    def add(self, status, reason, metrics, evidence, elapsed):
        kind = metrics["receipt_kind"]
        _require(type(elapsed) in (float, int) and math.isfinite(elapsed)
                 and self.elapsed < elapsed <= MAX_SECONDS, "任务计时无效")
        paths = {self.frame(value) for value in evidence}
        _require(paths, "缺少截图")
        if kind == "battle":
            battle_id = metrics.get("battle_id")
            _require(isinstance(battle_id, str) and battle_id and battle_id not in self.battles,
                     "战斗编号缺失或重复")
            _require(status == "succeeded" and metrics.get("objective") == "resources"
                     and verified_battle(metrics, 4) and isinstance(metrics.get("settlement_observed"), dict)
                     and metrics["settlement_observed"].get("stars") == metrics["stars"]
                     and metrics["victory"] == (metrics["stars"] > 0)
                     and not metrics.get("settlement_validation_error"), "战斗闭环不完整")
            before, after = metrics["resources_before"], metrics["resources_after"]
            _require(type(before.get("gems")) is int and before["gems"] == after.get("gems"),
                     "战斗前后宝石不一致")
            actions = metrics["deployment"]["actions"]
            frames = {self.frame(a[key]) for a in actions for key in ("before_frame", "after_frame")}
            _require(frames <= paths and not self._battle_images.intersection(frames),
                     "投放证据未归档或重复使用")
            count = metrics.get("search_count")
            _require(type(count) is int and count * PRICE == metrics["search_cost_gold"]
                     and self.searches + count <= MAX_SEARCHES and len(self.battles) < MAX_BATTLES,
                     "搜敌或战斗计数冲突")
            self.searches += count
            self._battle_images.update(frames)
            self.battles.add(battle_id)
            self.wins += int(metrics["victory"])
        else:
            success = status == "succeeded" and reason in VERIFIED_CHECK_REASONS[kind]
            skipped = status == "skipped" and (reason in NO_OPPORTUNITY_REASONS[kind]
                                               or kind == "request" and reason == "clan_castle_full"
                                               and metrics.get("full_notice") is True)
            _require(success or skipped, "维护结果无法确认")
            if kind == "request":
                _require(metrics.get("request_cost_gems") == 0
                         and metrics.get("send_actions") == metrics.get("request_submitted") == int(success),
                         "求援提交或支出异常")
                if success or reason == "request_cooldown":
                    _require(metrics.get("cooldown_seconds", 0) > 0, "缺少求援冷却证据")
                if success:
                    _require(metrics.get("request_record") is not None
                             and type(metrics.get("gems_before")) is int
                             and metrics["gems_before"] == metrics.get("gems_after"), "求援发送未核实")
            elif success:
                _require(metrics.get("verified_collections"), "缺少收集凭据")
            hashes = {sha256(path.read_bytes()).digest() for path in paths}
            _require(hashes - self._check_images, "重复的维护截图")
            self._check_images.update(hashes)
            self.checks[kind] += 1
            self.successes[kind] += int(success)
        self.elapsed = elapsed


def progress_text(progress):
    seconds = int(progress["elapsed_sec"])
    return (f"组合验收 {seconds // 60:02}:{seconds % 60:02} / 60:00，战斗 {progress['battles']}/10，"
            f"收集检查 {progress['checks']['collect']}/3，求援检查 {progress['checks']['request']}/2，"
            f"已核账搜敌 {progress['searches']} 次，{progress['gold']:,} 金币")
