"""Guarded daily queues, DeepSeek battle plans and the isolated event troop action."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import os
import re
import time

from .config import BattleConfig, ProfileConfig
from .device import foreground_package
from .errors import AutoCOCError, ConfigError, FlowError
from .flow import FlowRunner, return_to_village
from .home_evidence import home_navigation_verified
from .routine_config import GoalConfig, TaskSpec, RoutineConfig
from .session import GameSession

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("launch", "collect", "request", "train", "battle")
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
                   battle=BattleConfig(strategy="edrag_hybrid",
                                       max_searches=searches))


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


class PendingAction:
    """One exclusive marker across desktop restarts, before irreversible input."""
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
        recovering = options.pop("recover_action", None)
        if recovering is None:
            pending.check()
        else:
            pending._check_owner(recovering)
            pending.action = recovering
        if config.routine and uses_model_queue(config.routine):
            needs_ai = any(t.enabled and (
                t.strategy == "edrag_hybrid" and config.hybrid_ai.battle_enabled
                or t.games_mode and config.hybrid_ai.activity_enabled) for t in config.routine.tasks)
            if needs_ai and not os.environ.get(config.hybrid_ai.api_key_env, "").strip():
                raise FlowError("DeepSeek 密钥未配置，未启动游戏")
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
                 strategy="edrag_hybrid", goal=GoalConfig(battles=1)),
    ), max_searches=searches, max_gold=searches * PRICE, name="打一场")


def uses_model_queue(routine):
    return any(t.enabled and (t.games_mode or t.strategy == "edrag_hybrid") for t in routine.tasks)


def prepare_queue(config, *, free_only=False):
    """Admit only explicit desktop tasks. A free check can never pay for a search."""
    routine = config.routine
    if not routine:
        return config
    routine.validate()
    active = [t for t in routine.tasks if t.enabled]
    if not active:
        raise ConfigError("请启用至少一项日常任务")
    if any(t.kind == "ore_inventory" for t in active) and len(active) != 1:
        raise ConfigError("读取矿石请单独运行")
    if free_only and any(t.goal.battles or t.strategy == "event_line" or t.games_mode not in ("", "read_only")
                         or t.kind == "resources" and not (t.goal.resource_targets or t.goal.full_resources)
                         for t in active):
        raise ConfigError("免费检查不能包含指定战斗、接取或投放")
    ai = config.hybrid_ai
    ai.validate()
    planned = not free_only and any(t.strategy == "edrag_hybrid" for t in active)
    games = any(t.games_mode in ("current", "accept_one", "continuous") for t in active)
    if not config.runtime.dry_run:
        if planned and not ai.battle_enabled:
            raise ConfigError("配置中已关闭 DeepSeek 战斗（hybrid_ai.battle_enabled）")
        if games and not ai.activity_enabled:
            raise ConfigError("配置中已关闭 DeepSeek 竞赛识别（hybrid_ai.activity_enabled）")
        if planned and not ai.strict_scout_names:
            raise ConfigError("DeepSeek 战前固定计划要求严格遮挡")
    safe = preset(config)
    if active[0].strategy == "event_line":
        return replace(safe, routine=routine,
                       battle=replace(safe.battle, strategy="event_line", max_searches=1),
                       hybrid_ai=replace(ai, battle_enabled=False, activity_enabled=False),
                       stop=replace(safe.stop, max_duration_sec=routine.max_duration_sec, max_runs=config.stop.max_runs))
    tasks = []
    for t in routine.tasks:
        if t.enabled and t.games_mode and (t.goal.battles or t.goal.resource_targets or t.goal.full_resources):
            raise ConfigError("竞赛不能混用场数或库存目标")
        if t.enabled and t.kind == "resources" and not (
                t.goal.resource_targets or t.goal.full_resources or t.goal.battles):
            t = replace(t, goal=replace(t.goal, battles=t.max_battles))
        tasks.append(t)
    return replace(safe, routine=replace(routine, tasks=tuple(tasks)),
                   hybrid_ai=replace(ai, battle_enabled=planned and ai.battle_enabled,
                                     activity_enabled=games and ai.activity_enabled),
                   stop=replace(safe.stop, max_duration_sec=routine.max_duration_sec,
                                max_runs=config.stop.max_runs))


def _settled_interruption(session, result, before, after, reserved):
    """An incomplete attack still fails, even when the return and charges are certain."""
    m = result.metrics
    deployment = m.get("deployment") or {}
    return (result.status == "failed" and session.pending.action == "battle"
            and getattr(session, "live_timeline", False) is True and not session._uncertain_input
            and deployment.get("strategy") == "timeline-1" and deployment.get("completed") is False
            and m.get("deployment_error") and m.get("rounds_completed") == 1
            and m.get("returned_home") is True and m.get("inventory_reconciled") is True
            and m.get("resources_before") == before and m.get("resources_after") == after
            and after["gems"] == before["gems"] and 1 <= reserved <= session.config.battle.max_searches
            and m.get("search_count") == reserved
            and m.get("confirmed_search_cost_gold") == m.get("search_cost_gold") == reserved * PRICE)


class SingleRunner(FlowRunner):
    def run_routine(self, routine):
        from copy import deepcopy
        return super().run_routine(deepcopy(routine))

    def __init__(self, config, adb, serial, *, recovery=False, **kwargs):
        from .live_session import connect
        super().__init__(config, adb, serial, session_factory=connect, **kwargs)
        from .overlay import Recovery
        self.recovery = Recovery(enabled=recovery and not config.runtime.dry_run)
        self.balance = None
        self.initial = None
        self.completed = []
        self.summary = {"core_complete": False, "recovery": self.recovery.records}

    def _handler(self, task):
        if task == "ore_inventory":
            from .daily import _ore_inventory_task
            spec, = (t for t in self.config.routine.tasks if t.enabled)

            def handler(session):
                return _ore_inventory_task(session, spec)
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
                    if getattr(session, "live_timeline", False) is not True:
                        raise FlowError("未绑定新版战斗执行器")
                    if session.config.battle.strategy == "event_line":
                        from .event_line import verified as verifier
                    elif session.config.battle.strategy == "edrag_hybrid" and session.config.hybrid_ai.battle_enabled:
                        from .live_battle import verified as verifier
                    else:
                        raise FlowError("未启用 DeepSeek 战前固定计划")
                result = handler(session)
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
                        if _settled_interruption(session, result, self.balance, current,
                                                 before_searches - session.searches_left):
                            session.pending.confirm(task)
                            result.metrics["interruption_reconciled"] = True
                            self.balance = current
                    return result
                if task == "battle" and (result.status == "succeeded" or
                                         result.reason in ("search_limit_reached_without_target", "model_undecided")):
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
                    if result.reason in ("search_limit_reached_without_target", "model_undecided") and result.metrics.get("returned_home"):
                        balance = inventory(session.last_snapshot)
                        if balance == {**self.balance, "gold": self.balance["gold"] - result.metrics["search_cost_gold"]}:
                            session.pending.confirm(task)
                            result.metrics["inventory_reconciled"] = True
                            self.balance = balance
                            self.summary.update(final=balance, net={k: v - self.initial[k] for k, v in balance.items()})
                            return replace(result, status="limited")
                    return replace(result, status="failed", reason="Battle incomplete: " + result.reason)
                if result.status not in {"succeeded", "skipped"}:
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
        super()._finish_report(stats)
