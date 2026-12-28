"""One simulated round driven by the existing daily dry-run queue.

Only synthetic balances, images, event IDs and model replies are used. There
is no ADB client, account configuration, transport, or production ledger.
"""
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import tomllib
from types import SimpleNamespace

import cv2
import numpy as np

from .battle_timeline import Planner, VERSION, example_reply, example_scout, require
from .config import load_config
from .deepseek_client import RESERVE_CNY
from .errors import FlowError
from .images import read_template
from .local_navigation import Intent, Navigation, Page, WAIT
from .objectives import resource_progress
from .panel_recovery import Context, Panel, Recovery
from .routine_config import routine_from_dict
from .scene import SceneSnapshot
from .single_round import PRICE, ROOT, SingleRunner, prepare_queue
from .social import request_reinforcements
from .timeline_execution import SimClock, SimDevice, execute
from .tool_campaign import verify_ledger
from .village import collect_resources


class _Preview(SingleRunner):
    def _write_report(self, stats):
        # The local demo has its own output and must not create a real run.
        pass


def preview(routine):
    config = load_config(ROOT / "config.example.toml")
    runtime = replace(config.runtime, dry_run=True, poll_interval_sec=0)
    config = prepare_queue(replace(config, runtime=runtime, routine=routine))
    stats = _Preview(config, None, "simulator").run_routine(config.routine)
    require(stats.mode == "dry-run" and not stats.failures
            and all(t.status == "simulated" for t in stats.task_results), "Queue preview failed")
    tasks = {task.id: task for task in config.routine.tasks}
    return tuple(tasks[row.task] for row in stats.task_results)


def default_routine():
    path = ROOT / "docs/examples/hybrid-daily.toml"
    return routine_from_dict(tomllib.loads(path.read_text("utf8"))["routine"])


@dataclass
class Journal:
    """Retain this simulation state across restarts. Never open the live ledger."""
    balances: dict = field(default_factory=lambda: dict(gold=100000, elixir=50000, dark_elixir=2000, gems=50))
    completed: set = field(default_factory=set)
    pending: str | None = None
    attempts: set = field(default_factory=set)
    started: set = field(default_factory=set)
    panels: set = field(default_factory=set)
    searches: int = 0
    remaining_cny: Decimal = Decimal("0.10")
    failed: str | None = None
    routine: object = None
    settled: set = field(default_factory=set)
    goal_stop: str | None = None
    goals: dict = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)

    def check(self):
        require(self.pending is None, "Unresolved simulated action")

    def begin(self, action):
        self.check()
        self.pending = action

    def confirm(self, action):
        require(self.pending == action, "Mismatched simulated receipt")
        self.pending = None


def _home(values, path, **extra):
    return SceneSnapshot("village", 1, path, dict(
        resources=dict(values), village_type="home", resource_source="village_inventory",
        buttons=[dict(name="attack"), dict(name="shop")], resource_capacities={"gold": 1000000},
        **extra))


class _LocalSession:
    """Exercise the real collection and free-request handlers against synthetic observations."""
    client_version = "19.32.21"
    single_round = True
    last_snapshot = None
    config = SimpleNamespace(runtime=SimpleNamespace(poll_interval_sec=0),
                             vision=SimpleNamespace(template_dir=ROOT / "assets/templates"))

    def __init__(self, journal, folder, trace, scenario):
        self.pending, self.folder, self.trace, self.scenario = journal, folder, trace, scenario
        self.index = 0

    def check_deadline(self):
        require(self.index < 15, "Observation budget exhausted")

    def event(self, name, **fields):
        self.trace.append(name)

    def buttons(self, frame, name):
        return [b for b in frame.observations.get("buttons", []) if b["name"] == name]

    def tap(self, frame, point, *, reason):
        require(frame is self.last_snapshot and point == (520, 315), "Stale collection bubble")
        self.pending.begin("collect")
        self.trace.append("collect_once")

    def click_template(self, frame, name, **kwargs):
        require(frame is self.last_snapshot and name == "hud_chat_18_647_2", "Unexpected chat control")
        self.trace.append("open_chat")

    def click(self, frame, name, **kwargs):
        require(frame is self.last_snapshot and name in {"request_open", "send"}
                and len(self.buttons(frame, name)) == 1, "Unexpected request action")
        if name == "send":
            require(self.pending.pending == "request", "Missing send reservation")
        self.trace.append(name)

    def wait_for(self, scenes, *, label, **kwargs):
        frame = self.observe(label)
        require(frame.scene in scenes, "Unexpected simulated scene")
        return frame

    def observe(self, label):
        self.check_deadline()
        self.index += 1
        path = self.folder / f"{self.index}.png"
        values = self.pending.balances.copy()
        if label.startswith("collect"):
            target = dict(resource="gold", point=(520, 315), bbox=(510, 305, 530, 325),
                          template="gold", confidence=.99)
            before = label == "collect-before"
            if not before and self.scenario != "unknown_collect":
                values["gold"] += 200
            self.last_snapshot = _home(values, path, collectibles=[target] if before else [])
        elif label == "request-start":
            self.last_snapshot = _home(values, path)
        else:
            self.last_snapshot = self._chat(label, path, values)
        return self.last_snapshot

    def _chat(self, label, path, values):
        def row(text, x, y):
            return dict(text=text, bbox=[x, y, x+43, y+18], confidence=.99)

        # The handler matches the plus icon independently of the gem number.
        canvas = np.zeros((720, 1280, 3), np.uint8)
        icon = read_template(self.config.vision.template_dir / "hud_gems_plus_18_647_2.png")
        h, w = icon.shape[:2]
        canvas[162:162+h, 1045:1045+w] = icon
        cv2.imencode(".png", canvas)[1].tofile(path)
        rows = [row(str(values["gems"]), 1150, 172)]
        if label == "request-dialog":
            rows.append(row("援军", 470, 310))
            if self.scenario == "price":
                rows.append(row("宝石", 700, 495))
            buttons = [dict(name="send", text="发送", confidence=1), dict(name="cancel", text="取消", confidence=1)]
            return SceneSnapshot("request", 1, path, dict(ocr=rows, request_dialog=dict(ready=True), buttons=buttons))
        if label != "social-chat" or self.scenario == "cooldown":
            rows.append(row("9分58秒", 390, 660))
        if label != "social-chat" and self.scenario != "unknown_send":
            rows.extend([row("援军", 135, 180), row("请求", 120, 220), row("0/45", 120, 270),
                         row("刚刚", 405, 305)])
        return SceneSnapshot("clan_chat", 1, path, dict(ocr=rows, buttons=[dict(name="request_open")]))


def _navigate(route, trace, journal, scenario):
    nav = Navigation(route)
    if route == "games":
        open_games = Page("open", Intent("tap", (946, 324)))
        board = Page("board", Intent("back"), ("board", 0))
        pages = [Page("home", Intent("tap", (314, 674))), open_games, open_games, board, board, board, Page("home")]
    elif route == "menu":
        army = Page("army", signature=((352, 352),))
        pages = [Page("home", Intent("tap", (82, 628))), WAIT, Page("menu", Intent("tap", (195, 518))), army, army]
    elif route == "chest":
        pages = []
        for n in range(4, 0, -1):
            chest = Page("chest", Intent("tap", (640, 390)), ("ordinary" if n == 4 else "rare", n))
            pages.extend((WAIT, chest, chest))
        reward = Page("reward", Intent("tap", (650, 634)), ("glowy", 2))
        pages.extend((reward, reward, WAIT, Page("home")))
    else:
        pages = [Page("settlement", Intent("tap", (641, 620))), WAIT, Page("home")]
    for n, page in enumerate(pages):
        if scenario == "popup" and nav.phase == "board" and n == 3:
            context = Context(nav.phase, "board", "simulator", pending=journal.pending is not None)
            frames = [Panel(str(i), i/4, "simulated_notice", (1040, 87)) for i in range(1, 5)]
            action = Recovery(journal.panels).suggest(
                context, frames[:3], budget=True, now=lambda: 1, deadline=9,
                reply=lambda *_: '{"page":"notice","action":"close","control":"A"}',
                refresh=lambda: (context, frames[-1]))
            require(action == Intent("tap", (1040, 87)), "Panel did not recover")
            trace.append("close_notice")
        action = nav.step(page, n)
        if action:
            trace.append(f"{page.name}.{action.operation}")
    require(nav.phase == "done", "Navigation incomplete")
    trace.append(pages[-1].name)


SCENARIOS = ("normal", "popup", "cooldown", "price", "unknown_send", "unknown_collect", "skip", "unknown",
             "no_budget", "late", "changed_view", "disconnect", "unavailable", "stop", "early_end",
             "unknown_input", "reward_price", "bad_balance", "wrong_account", "defense")


def _battle(task, routine, journal, report, scenario):
    trace = report["trace"]
    journal.check()
    _navigate("menu", trace, journal, scenario)
    allowed = min(task.max_searches, routine.max_searches-journal.searches,
                  routine.max_gold//PRICE-journal.searches)
    require(allowed > 0 and scenario != "no_budget" and journal.remaining_cny >= RESERVE_CNY,
            "Search or model budget exhausted")
    limit = min(task.max_duration_sec, routine.max_duration_sec)
    require(limit >= 280, "Return time not reserved")
    before = dict(journal.balances)
    planner = Planner(journal.attempts)
    clock = SimClock()
    journal.begin("battle")
    for index in range(allowed):
        require(journal.balances["gold"] >= PRICE and clock.now()+280 <= limit
                and journal.remaining_cny >= RESERVE_CNY, "Search or model budget exhausted")
        journal.searches += 1
        journal.balances["gold"] -= PRICE
        trace.append("search" if index == 0 else "next")
        base = example_scout()
        scout = replace(base, opponent=f"opponent-{journal.searches}", view=f"view-{journal.searches}",
                        seen_at=clock.now(), expires=clock.now()+30, round_end=limit,
                        goal=task.resource_filter, searches_left=allowed-index-1)
        clock.ms += 1100  # Two simulated stable observations after the cloud transition.

        def reply(request, deadline):
            journal.remaining_cny -= RESERVE_CNY  # Simulated reservation, even on timeout.
            clock.ms += 1900 if scenario != "late" else 25000
            raw = example_reply(request, deadline)
            if scenario == "unknown" or scenario == "skip" and index == 0:
                data = dict(json.loads(raw), decision=scenario, actions=[])
                if scenario == "unknown":
                    data["resources"] = None
                return json.dumps(data)
            return raw

        fresh = replace(scout, view="changed") if scenario == "changed_view" else scout
        decision = planner.decide(scout, reply=reply, current=lambda: fresh, now=clock.now, allowed=True)
        trace.append(decision.kind)
        if decision.kind == "attack":
            break
        require(decision.kind == "skip" and decision.scout.searches_left > 0 and fresh.phase == "scout",
                "No authorized replacement")
    faults = {"disconnect": {"1": "disconnect"}, "unavailable": {"19": "unavailable"},
              "stop": {"1": "stop"}, "early_end": {"2": "settlement"}, "unknown_input": {"1": "unknown"}}
    device = SimDevice.for_scout(clock, scout, faults=faults.get(scenario, {}))
    result = execute(decision, device, started=journal.started)
    report["execution"] = dict(status=result.status, counts=result.counts(), zero_ms=result.zero_ms,
                               events=[asdict(event) for event in result.events])
    require(result.status in {"complete", "skill_skipped", "settlement"}, "Execution stopped: " + result.status)
    require(scout.opponent not in journal.settled, "Duplicate settlement")
    # Completion and loot are explicit simulator responses, never inferred from old pictures.
    trace.append("settlement")
    if scenario == "reward_price":
        raise FlowError("Reward not independently free")
    if scenario != "early_end":
        trace.append("free_chest")
        _navigate("chest", trace, journal, scenario)
    else:
        _navigate("return", trace, journal, scenario)
    loot = dict(gold=23000, elixir=10500, dark_elixir=90) if scenario != "early_end" else {}
    expected = {k: n + loot.get(k, 0) for k, n in journal.balances.items()}
    after = dict(expected)
    if scenario == "bad_balance":
        after["gems"] -= 1
    delta = {k: after[k]-before[k] for k in after}
    resources = ("gold", "elixir", "dark_elixir")
    metrics = dict(inventory_delta=delta, search_cost_gold=PRICE*(index+1),
                   settlement_observed=dict(loot={k: loot.get(k, 0) for k in resources},
                                            bonus=dict.fromkeys(resources, 0)))
    for key in resources:
        metrics.update({f"battle_credited_{key}": loot.get(key, 0), f"overflow_{key}": 0, f"chest_credited_{key}": 0})
    verify_ledger(metrics, dict(initial=before, final=after, net=delta))
    journal.balances = after
    journal.settled.add(scout.opponent)
    journal.confirm("battle")
    report["settlement"] = dict(search_gold=PRICE*(index+1), loot=loot,
                                net={k: after[k]-before[k] for k in after}, home=True)
    if scenario == "defense":
        journal.balances["gold"] -= 70
        report["later_defense"] = dict(gold=-70)
    if result.status != "complete":
        journal.failed = "Incomplete plan: " + result.status
        raise FlowError(journal.failed)


def _resources(task, routine, journal, report, scenario):
    def progress():
        return resource_progress(_home(journal.balances, Path("simulated-home")), task)

    settled_before = len(journal.settled)
    before = progress()
    if before.completed:
        report["trace"].append("goal_reached")
        after = before
    else:
        require(not journal.settled and task.goal.battles in (None, 1)
                and task.max_battles == 1, "One-battle demo only")
        _battle(task, routine, journal, report, scenario)
        after = progress()
    if task.goal.battles:
        count = len(journal.settled) - settled_before
        goal = dict(current=count, target=task.goal.battles, completed=count >= task.goal.battles)
    else:
        goal = dict(current=after.current, target=after.target, completed=after.completed)
    journal.goals[task.id] = goal
    if not goal["completed"]:
        goal["reason"] = "task_limit_reached"
        if not task.continue_on_limit or journal.searches >= min(routine.max_searches, routine.max_gold // PRICE):
            journal.failed = goal["reason"]
            raise FlowError(journal.failed)
    return goal["completed"]


def simulate(routine=None, *, scenario="normal", journal=None):
    routine = routine or default_routine()
    journal = journal or Journal()
    require(scenario in SCENARIOS, "Unknown simulation scenario")
    require(journal.lock.acquire(blocking=False), "Simulation already running")
    trace = []
    report = dict(mode="simulated", protocol=VERSION, scenario=scenario, trace=trace,
                  real_requests=0, real_inputs=0, formal_acceptance=False)
    try:
        require(journal.routine is None or journal.routine == routine, "Different queue on resume")
        if journal.failed:
            raise FlowError(journal.failed)
        journal.routine = routine
        tasks = preview(routine)
        report["queue"] = [t.id for t in tasks]
        journal.check()
        require(scenario != "wrong_account", "Account mismatch")
        trace.append("home")
        with TemporaryDirectory(prefix="autococ-offline-") as folder:
            session = _LocalSession(journal, Path(folder), trace, scenario)
            for task in tasks:
                journal.check()
                if journal.goal_stop:
                    break
                if task.id in journal.completed:
                    continue
                reached = False
                trace.append(task.id)
                if task.kind in ("collect", "request"):
                    handler = collect_resources if task.kind == "collect" else request_reinforcements
                    receipt = handler(session)
                    require(receipt.status in ("succeeded", "skipped"), "Unconfirmed " + task.kind)
                    if receipt.status == "succeeded":
                        if task.kind == "collect":
                            journal.balances = receipt.metrics["resources_after"]
                        else:
                            require(receipt.metrics["request_submitted"] == 1
                                    and receipt.metrics["request_cost_gems"] == 0, "Unverified free send")
                        journal.confirm(task.kind)
                    trace.extend([receipt.reason, "home"])
                elif task.games_mode == "read_only":
                    _navigate("games", trace, journal, scenario)
                    reached = True
                elif task.kind == "train":
                    _navigate("menu", trace, journal, scenario)
                    trace.extend(["back", "home"])
                elif task.kind == "resources":
                    reached = _resources(task, routine, journal, report, scenario)
                else:
                    raise FlowError("No simulated fixture for task " + task.kind)
                journal.completed.add(task.id)
                if task.stop_on_goal and reached:
                    journal.goal_stop = task.id
                    break
        report["status"] = "complete"
    except FlowError as exc:
        report.update(status="stopped", reason=str(exc))
    finally:
        report.update(pending=journal.pending, goals=dict(journal.goals), goal_stop=journal.goal_stop,
                      searches=journal.searches, calls=len(journal.attempts),
                      panel_calls=len(journal.panels), settled=len(journal.settled), balances=dict(journal.balances),
                      simulated_budget_left=str(journal.remaining_cny))
        journal.lock.release()
    return report
