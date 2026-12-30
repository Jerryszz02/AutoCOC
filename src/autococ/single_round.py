"""Guarded daily queues and a fixed model-free single battle for the Chinese MuMu client."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import os
import re
import time

from .config import BattleConfig, ProfileConfig, VisionAgentConfig
from .device import foreground_package
from .errors import AutoCOCError, ConfigError, FlowError
from .flow import FlowRunner, return_to_village
from .home_evidence import home_navigation_verified
from .routine_config import ResourceFilter, GoalConfig, TaskSpec, RoutineConfig
from .session import GameSession

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("launch", "collect", "request", "train", "battle", "donate")
ROSTER = (("electro_dragon", 10), ("healer", 3), ("wizard", 2), ("archer", 2))
PRICE = 1800
GOLD_LIMIT = 3600
PACKAGE = "com.supercell.clashofclans"


def preset(config, *, searches=2):
    if type(searches) is not int or not 1 <= searches <= GOLD_LIMIT // PRICE:
        raise ConfigError("单轮预览次数只可为 1 或 2")
    if not config.runtime.dry_run and (
            config.mumu is None or config.mumu.instance_index != 1
            or config.adb.manual_serial.strip() != "127.0.0.1:16416"
            or config.game.package_name != PACKAGE or config.game.launch_activity
            or tuple(config.game.baseline_resolution) != (1280, 720)):
        raise ConfigError("单轮日常只支持指定的 MuMu 实例 1、16416 端口及标准游戏入口")
    return replace(config, profiles={"single": ProfileConfig(TASKS)}, routine=None,
                   adb=replace(config.adb, auto_scan_ports=False),
                   stop=replace(config.stop, max_runs=1, max_failures=1, max_duration_sec=900),
                   runtime=replace(config.runtime, task_timeout_sec=420, step_timeout_sec=10),
                   vision=replace(config.vision, template_dir=ROOT / "assets/templates"),
                   ocr=replace(config.ocr, max_side_len=1280),
                   reporting=replace(config.reporting, write_markdown=True),
                   vision_agent=VisionAgentConfig(),
                   battle=BattleConfig(strategy_file=str(ROOT / "strategies/single_edge.toml"),
                                       max_searches=searches,
                                       resource_filter=ResourceFilter(enabled=True, min_total=300000)))


def verify_army(session, frame, evidence):
    from .combat import _read_army, _verified_army_identities

    previous = None
    for attempt in range(3):
        if attempt:
            frame = session.observe("single-army-confirm")
            evidence.append(frame.screenshot_path)
        if frame.scene != "training":
            raise FlowError("Army screen changed before verification")
        try:
            army = _read_army(frame)
        except FlowError:
            previous = None
            continue
        rows = army["recipe"]["manifest"]["troops"]
        if not _verified_army_identities(rows, "troop", session.client_version):
            previous = None
            continue
        roster = tuple((row["unit_id"], row["count"]) for row in rows)
        if roster != ROSTER or not army["troops_full"] or army["recipe"]["troops"]["capacity"] != 352:
            raise FlowError(f"Expected full 352 troop recipe {ROSTER}, got {roster}")
        if previous is not None and previous != frame.screenshot_path:
            army["verified_frames"] = [str(previous), str(frame.screenshot_path)]
            return frame, army
        previous = frame.screenshot_path
    raise FlowError("Two independent army reads required before search")


def verify_toolbar(frame):
    rows = [row for row in frame.observations["battle"]["slots"] if row["kind"] == "troop"]
    if (frame.observations["battle"].get("unmatched_troop_header")
            or tuple((row.get("unit_id"), row.get("count")) for row in rows) != ROSTER
            or any(row.get("source") != "army" or not .94 <= (row.get("confidence") or 0) <= 1
                   or not row["evidence"]["identity"].get("version_verified") for row in rows)):
        raise FlowError("Live troop portraits or quantities disagree with the verified army")


def verified_battle(metrics, max_searches=2):
    deploy = metrics.get("deployment") or {}
    actions = deploy.get("actions")
    if not isinstance(actions, list) or not all(isinstance(row, dict) for row in actions):
        return False
    return (type(metrics.get("rounds_completed")) is int and metrics["rounds_completed"] == 1 and metrics.get("returned_home") is True
            and metrics.get("inventory_reconciled") is True and type(metrics.get("victory")) is bool
            and type(metrics.get("stars")) is int and 0 <= metrics["stars"] <= 3
            and type(metrics.get("search_cost_gold")) is int
            and metrics["search_cost_gold"] in range(PRICE, PRICE * max_searches + 1, PRICE)
            and deploy.get("verified") is True and deploy.get("completed") is True
            and deploy.get("deployed_units") == deploy.get("issued_placements") == 17
            and tuple((a.get("unit_id"), a.get("before_count")) for a in actions) == ROSTER
            and all(a.get("after_count") == 0 and a.get("consumed") == a.get("issued_placements") == a["before_count"]
                    and a.get("before_frame") and a.get("after_frame") and a["before_frame"] != a["after_frame"]
                    for a in actions))


class PendingAction:
    """One exclusive marker across CLI/desktop restarts, before irreversible input."""
    def __init__(self, path, run_id):
        self.path = path
        self.run_id = run_id
        self.action = None
        self.before_begin = None

    def check(self):
        if self.action is not None or self.path.exists():
            raise FlowError(f"Previous action unconfirmed. Review the corresponding report and {self.path}")

    def _check_owner(self, action):
        try:
            owner = json.loads(self.path.read_text("utf8"))
        except (OSError, ValueError) as exc:
            raise FlowError("Pending action marker unreadable") from exc
        if owner != {"run": self.run_id, "action": action}:
            raise FlowError("Pending action owner changed")

    def begin(self, action):
        if self.action == action == "battle":
            self._check_owner(action)
            return  # Includes bounded previews and deployment until reconciliation.
        self.check()
        if self.before_begin is not None:
            self.before_begin(action)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf8") as stream:
            json.dump({"run": self.run_id, "action": action}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        self.action = action

    def confirm(self, action):
        if self.action != action:
            return
        self._check_owner(action)
        self.path.unlink()
        self.action = None


class RoundSession(GameSession):
    single_round = True

    @classmethod
    def connect(cls, config, adb, serial, directory, **options):
        from .mumu import verify_instance
        pending = PendingAction(Path.home() / ".autococ" / "single-pending.json", directory.name)
        pending.check()
        if config.routine and uses_hybrid_queue(config.routine):
            needs_ai = any(t.enabled and (
                t.strategy == "edrag_hybrid" and t.games_mode != "read_only"
                or t.games_mode and config.hybrid_ai.activity_enabled) for t in config.routine.tasks)
            if needs_ai and not os.environ.get(config.hybrid_ai.api_key_env, "").strip():
                raise FlowError("混合日常的模型密钥未配置，未启动游戏")
        verify_instance(config.mumu.install_dir, config.mumu.instance_index, serial, timeout_sec=5)
        if serial != config.adb.manual_serial.strip():
            raise FlowError("Unexpected MuMu serial")
        metadata = adb.run(["shell", "dumpsys", "package", PACKAGE], serial=serial, timeout_sec=5)
        if (re.findall(r"(?m)^\s*versionName=(\S+)", metadata.stdout) != ["19.32.21"]
                or re.findall(r"(?m)^\s*versionCode=(\d+)", metadata.stdout) != ["190032022"]):
            raise FlowError("Unsupported game version before launch")
        session = super().connect(config, adb, serial, directory, **options)
        session.recognizer.recognize_announcements = True
        session.pending = pending
        return session

    def check_device(self):
        self.check_deadline()
        if (self.native is None or (self.client_version, self.client_version_code) != ("19.32.21", 190032022)
                or self.capture.serial != self.config.adb.manual_serial.strip()
                or foreground_package(self.capture.adb, self.capture.serial, timeout_sec=4) != PACKAGE):
            raise FlowError("Unsupported version, device or foreground game")
        if self._binding is not None:
            from .device import resolve_game_display
            current = resolve_game_display(self.capture.adb, self.capture.serial, PACKAGE,
                                           display_id=self.capture.input_display_id, timeout_sec=4)
            if (current.logical_id, current.physical_id) != self._binding[1:3] or self.native.closed:
                raise FlowError("MuMu display changed or handle closed")
        self.check_deadline()

    def _validate_snapshot(self, snapshot):
        self.check_device()
        if any("选择一项奖励" in row.get("text", "") for row in snapshot.observations.get("ocr", ())):
            raise FlowError("Battle reward choice is outside the fixed daily actions")
        if tuple(snapshot.observations.get("source_resolution", ())) != (2560, 1440):
            raise FlowError("Unexpected screenshot resolution")
        super()._validate_snapshot(snapshot)

    def back(self, snapshot, *, reason):
        if snapshot.scene == "popup":
            raise FlowError("Unidentified popup cannot authorize Back")
        super().back(snapshot, reason=reason)

    def validate_price(self, frame, total, gold):
        proof = frame.observations.get("search_cost_evidence") or {}
        if (proof.get("frame") != str(frame.screenshot_path) or proof.get("candidate_count") != 1
                or not .95 <= proof.get("confidence", 0) <= 1 or gold < total + PRICE
                or proof.get("text", "").replace(" ", "") != str(PRICE)):
            raise FlowError("Ambiguous price or insufficient gold for regular search")

    def reserve_search(self, cost, total):
        battle = getattr(getattr(self, "config", None), "battle", None)
        if getattr(battle, "strategy", None) == "edrag_hybrid":
            from .hybrid_queue import check_advice_budget
            check_advice_budget(self)
        if (type(cost) is not int or cost != PRICE or type(total) is not int or total < 0 or total % PRICE
                or total + cost > PRICE * getattr(self, "battle_search_limit", 2)):
            raise FlowError("Unexpected price or daily search budget exceeded")
        if min(self.deadline, self.task_deadline) - time.monotonic() < 290:
            raise FlowError("Insufficient time for one battle and settlement")
        if getattr(self, "searches_left", 1) <= 0:
            raise FlowError("Round search budget exhausted")
        self.searches_left = getattr(self, "searches_left", 1) - 1
        self.event("search_reserved", cost=cost, total=total + cost, remaining=self.searches_left)
        self.pending.begin("battle")


def inventory(frame):
    values = frame.observations.get("resources") or {}
    if (not home_navigation_verified(frame) or frame.observations.get("village_type") != "home"
            or any(type(values.get(k)) is not int or values[k] < 0
                   for k in ("gold", "elixir", "dark_elixir", "gems"))):
        raise FlowError("Main village inventory unverified")
    return values


def read_inventory(session, frame, evidence):
    for attempt in range(3):
        try:
            return inventory(frame)
        except FlowError:
            if attempt == 2 or not home_navigation_verified(frame):
                raise
            frame = session.observe("single-balance-reread")
            evidence.append(frame.screenshot_path)


def template(searches=2):
    return RoutineConfig((
        TaskSpec("collect", "collect"), TaskSpec("request", "request"), TaskSpec("train", "train"),
        TaskSpec("battle", "resources", max_battles=1, max_searches=searches,
                 strategy_file=str(ROOT / "strategies/single_edge.toml"), goal=GoalConfig(battles=1)),
        TaskSpec("donate", "donate", enabled=False),
    ), max_searches=searches, max_gold=searches * PRICE, name="打一场")


def uses_hybrid_queue(routine):
    return any(t.enabled and (t.games_mode or t.strategy == "edrag_hybrid") for t in routine.tasks)


def prepare_queue(config):
    routine = config.routine
    if not routine:
        return config
    routine.validate()
    active = [t for t in routine.tasks if t.enabled]
    hybrid = uses_hybrid_queue(routine)
    if any(t.kind in {"event", "clan_games", "ore_inventory", "event_reward"} and not t.games_mode
           and not t.event_track for t in active):
        if hybrid or any(t.kind in {"resources", "donate", "request"} for t in active):
            raise ConfigError("请将旧版活动与新版日常分开运行")
        return config
    if hybrid:
        config.hybrid_ai.validate()
        if not config.runtime.dry_run:
            if not config.hybrid_ai.battle_enabled and any(
                    t.strategy == "edrag_hybrid" and t.games_mode != "read_only" for t in active):
                raise ConfigError("混合雷龙需要在主配置显式启用 hybrid_ai.battle_enabled")
            if not config.hybrid_ai.activity_enabled and any(
                    t.games_mode in {"accept_one", "continuous"} for t in active):
                raise ConfigError("自动接取需要在主配置显式启用 hybrid_ai.activity_enabled")
    safe = preset(config)
    if any(t.strategy == "event_line" for t in active):
        return replace(safe, routine=routine, battle=replace(safe.battle, strategy_file="", max_searches=1),
                       hybrid_ai=replace(safe.hybrid_ai, battle_enabled=False, activity_enabled=False),
                       stop=replace(safe.stop, max_duration_sec=routine.max_duration_sec))
    tasks = []
    for t in routine.tasks:
        if t.enabled and (t.kind == "resources" or t.games_mode or t.event_track):
            if t.strategy == "edrag_hybrid" and t.games_mode != "read_only" and not t.resource_filter.enabled:
                raise ConfigError("混合雷龙需要启用资源筛选")
            if t.games_mode and (t.goal.adapter_path or t.goal.building_type or t.goal.battles
                                 or t.goal.resource_targets or t.goal.full_resources):
                raise ConfigError("新版竞赛不能混用旧适配器、定点建筑或资源目标")
            if t.kind == "resources" and not (t.goal.resource_targets or t.goal.full_resources or t.goal.battles):
                t = replace(t, goal=replace(t.goal, battles=t.max_battles))
            if t.strategy_file:
                path = (config.source_path.resolve().parent / t.strategy_file).resolve()
                if path.read_bytes() != Path(safe.battle.strategy_file).read_bytes():
                    raise ConfigError("当前实机只支持 single_edge.toml")
            if t.strategy not in ("two_edge", "edrag_hybrid") and (not t.strategy_file or t.games_mode):
                raise ConfigError("此打法尚未通过实机核验")
            t = replace(t, strategy_file=safe.battle.strategy_file)
        tasks.append(t)
    return replace(safe, routine=replace(routine, tasks=tuple(tasks)),
                   stop=replace(safe.stop, max_duration_sec=routine.max_duration_sec,
                                max_runs=config.stop.max_runs if hybrid else safe.stop.max_runs))


def queue_runner(config, *args, **kwargs):
    cls = SingleRunner if config.routine and "single" in config.profiles else FlowRunner
    return cls(config, *args, **kwargs)


class SingleRunner(FlowRunner):
    guarded = True

    def run_profile(self, profile_name):
        if profile_name != "single":
            raise ConfigError("Unknown single round profile")
        return self.run_routine(template(self.config.battle.max_searches))

    def run_routine(self, routine):
        from copy import deepcopy
        return super().run_routine(deepcopy(routine))

    def __init__(self, config, adb, serial, *, recovery=False, **kwargs):
        super().__init__(config, adb, serial, session_factory=RoundSession.connect, **kwargs)
        if config.routine and any(t.enabled and t.strategy == "event_line" for t in config.routine.tasks):
            from .live_acceptance import connect
            self.session_factory = connect
        from .overlay import Recovery
        self.recovery = Recovery(enabled=recovery and not config.runtime.dry_run)
        self.balance = None
        self.initial = None
        self.completed = []
        self.summary = {"core_complete": False, "donation": "not_run", "recovery": self.recovery.records}

    def _handler(self, task):
        if task == "ore_inventory" and getattr(self, "desktop_run", None) is not None:
            from .daily import _ore_inventory_task
            spec, = (t for t in self.config.routine.tasks if t.enabled)

            def handler(session):
                return _ore_inventory_task(session, spec, desktop=True)
        else:
            handler = super()._handler(task)

        def run(session):
            session.check_device()
            if task != "battle":
                session.task_deadline = min(session.deadline, time.monotonic() + 135)
            session.recovery = self.recovery
            session.boundary = task
            if task == "launch":
                result = handler(session)
                if result.status != "succeeded":
                    return result
                home = session.last_snapshot
                self.initial = self.balance = read_inventory(session, home, result.evidence)
                second = session.observe("initial-balance")
                if (second.observations.get("repeated_pixels")
                        or read_inventory(session, second, result.evidence) != self.initial):
                    raise FlowError("Initial balances not stable or capture frozen")
            else:
                home = return_to_village(session)
                if read_inventory(session, home, []) != self.balance:
                    raise FlowError("Inventory changed between verified tasks")
                session.expected_balance = self.balance
                session.boundary = None
                session.event("single_checkpoint", task=task, state="started", completed=self.completed)
                if task == "battle":
                    session.pending.check()
                    before_searches = session.searches_left
                    verifier = verified_battle
                    if session.config.battle.strategy == "event_line":
                        from .event_line import verified as verifier
                    if session.config.battle.strategy == "edrag_hybrid":
                        from .hybrid_battle import verified_hybrid_battle
                        verifier = verified_hybrid_battle
                        if getattr(session, "live_timeline", False) is True:
                            from .live_battle import verified as verifier
                result = handler(session)
                if task == "donate":
                    self.summary["donation"] = result.reason
                    if result.reason == "donation_interaction_not_supported":
                        result = replace(result, status="not_supported")
                if result.status == "failed":
                    self.summary.update(final=None, net=None)
                    if task == "battle" and result.metrics.get("returned_home") is True:
                        try:
                            current = read_inventory(session, session.last_snapshot, result.evidence)
                            if getattr(session, "live_timeline", False) is True:
                                fresh = session.observe("failed-return-check")
                                if (fresh.scene != "village" or fresh.observations.get("repeated_pixels")
                                        or read_inventory(session, fresh, result.evidence) != current):
                                    raise FlowError("Failed battle return not stable")
                        except FlowError as exc:
                            return replace(result, reason=f"{result.reason} / {exc}")
                        self.summary.update(final=current, net={k: v - self.initial[k] for k, v in current.items()})
                    return result
                if task == "battle" and (result.status == "succeeded" or
                                         result.reason == "search_limit_reached_without_target"):
                    reserved = before_searches - session.searches_left
                    count = result.metrics.get("search_count", reserved)
                    if (session.pending.action != "battle" or not 1 <= reserved <= session.config.battle.max_searches
                            or type(count) is not int or count != reserved
                            or result.metrics.get("search_cost_gold") != reserved * PRICE):
                        self.summary.update(final=None, net=None)
                        return replace(result, status="failed", reason="Unreconciled search reservations")
                if task == "battle" and (result.status != "succeeded" or
                                         not verifier(result.metrics, session.config.battle.max_searches)):
                    self.summary.update(final=None, net=None)
                    if result.reason == "search_limit_reached_without_target" and result.metrics.get("returned_home"):
                        balance = inventory(session.last_snapshot)
                        if balance == {**self.balance, "gold": self.balance["gold"] - result.metrics["search_cost_gold"]}:
                            session.pending.confirm(task)
                            self.balance = balance
                            self.summary.update(final=balance, net={k: v - self.initial[k] for k, v in balance.items()})
                            return replace(result, status="limited")
                    return replace(result, status="failed", reason="Battle incomplete: " + result.reason)
                if result.status not in {"succeeded", "skipped"} and task != "donate":
                    return replace(result, status="failed")
                session.boundary = "after_" + task if task != "battle" and not session.pending.action else None
                settled = getattr(session, "last_snapshot", None)
                previous_hud = getattr(session, "_last_verified_hud", None)
                after = return_to_village(session)
                result.evidence.append(after.screenshot_path)
                try:
                    current = read_inventory(session, after, result.evidence)
                except FlowError as exc:
                    self.summary.update(final=None, net=None)
                    return replace(result, status="failed", reason=str(exc))
                recheck = None
                if task == "collect":
                    expected = {k: v + result.metrics.get("collected_" + k, 0) for k, v in self.balance.items()}
                    # Full-storage inspection must not have attempted a collection.
                    if (result.status == "skipped" and result.reason == "storage_full"
                            and result.metrics.get("attempted_targets") == 0
                            and result.metrics.get("verified_collections") == []
                            and result.metrics.get("storage_evidence") and expected == self.balance
                            and result.metrics.get("resources_before") == result.metrics.get("resources_after") == expected):
                        recheck = getattr(session, "recheck_storage_gems", None)
                elif task == "battle":
                    expected = result.metrics["resources_after"]
                    if result.metrics["resources_before"] != self.balance:
                        raise FlowError("Pre-search inventory changed")
                    recheck = getattr(session, "recheck_battle_gems", None)
                elif task == "donate":
                    expected = {k: v - result.metrics.get("donation_cost_" + k, 0) for k, v in self.balance.items()}
                else:
                    expected = self.balance
                if (current != expected and expected["gems"] == self.initial["gems"]
                        and hasattr(session, "desktop_allowance") and callable(recheck)):
                    try:
                        current = recheck(settled, previous_hud, after, expected, result.evidence)
                    except AutoCOCError as exc:
                        self.summary.update(final=None, net=None)
                        return replace(result, status="failed", reason=str(exc))
                if current != expected or current["gems"] != self.initial["gems"]:
                    self.summary.update(final=None, net=None)
                    return replace(result, status="failed", reason="Unexplained inventory change after " + task)
                self.balance = current
                if task == "battle":
                    self.summary.update(core_complete=True, victory=result.metrics["victory"],
                                        stars=result.metrics["stars"], core_final=current,
                                        core_net={k: v - self.initial[k] for k, v in current.items()})
            self.completed.append(task)
            session.event("single_checkpoint", task=task, state="confirmed", balances=self.balance)
            session.pending.confirm(task)
            self.summary.update(completed=list(self.completed), initial=self.initial, final=self.balance,
                                net={k: v - self.initial[k] for k, v in self.balance.items()})
            return result
        return run

    def _finish_report(self, stats):
        requests = [row for row in self.recovery.records if row["requested"]]
        self.summary["recovery_stats"] = dict(
            requests=len(requests), recovered=sum(row["status"] == "recovered" for row in requests),
            elapsed_sec=round(sum(row.get("elapsed_sec", 0) for row in requests), 3),
            known_tokens=sum(sum(row["usage"]) for row in requests if row["usage"]),
            missing_usage=sum(row["usage"] is None for row in requests))
        stats.provenance["single_round"] = self.summary
        if stats.profile == "single" and self.summary["core_complete"]:
            stats.stop_reason = ("单轮主流程已完成，捐兵 " + self.summary["donation"]
                                 + "，主流程净变化 " + str(self.summary["core_net"])
                                 + (" / " + stats.stop_reason if stats.failures else ""))
        super()._finish_report(stats)
