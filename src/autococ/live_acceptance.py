"""Opt-in live acceptance for the pinned MuMu client. No launch or account changes."""
from dataclasses import replace
import json
import time
from uuid import uuid4

from .battle_timeline import require
from .config import load_config
from .errors import FlowError
from .clan_games_navigation import Navigator
from .hybrid_samples_capture import _Reader
from .local_navigation import Layout, Navigation, recognize
from .queue_lock import live_guard
from .session import BlackFrame
from .single_round import RoundSession, preset, inventory, verify_army
from .tool_campaign import TrialSession, account, reference_home


class LiveSession(RoundSession):
    check_device = TrialSession.check_device

    def check_deadline(self):
        super().check_deadline()
        require(not (self.config.runtime.report_dir/"STOP").exists(), "Manual stop")

    def _deny(self, reason):
        require(False, reason)

    def _reread_glint(self, previous, rejected, *, returning):
        """An additive particle can trigger a reread, never authorize an action."""
        import cv2
        import numpy as np
        from .hybrid_samples_capture import _home_mask

        initial = inventory(rejected if returning else previous)
        paths, identities = set(), set()
        last_at = 0

        def check(frame):
            nonlocal last_at
            obs = frame.observations
            stamp, uid = obs.get("observed_at_monotonic"), obs.get("frame_id")
            if (frame.scene != "village" or not uid or uid in identities or obs.get("repeated_pixels")
                    or tuple(obs.get("source_resolution", ())) != (2560, 1440)
                    or frame.screenshot_path in paths or inventory(frame) != initial
                    or type(stamp) not in (int, float) or not last_at < stamp
                    or not 0 <= time.monotonic() - stamp <= 20):
                raise FlowError("账号复核缺少连续、同库存的主村画面")
            paths.add(frame.screenshot_path)
            identities.add(uid)
            last_at = stamp

        after = _home_mask(rejected.screenshot_path.read_bytes())
        if returning:
            # The first home HUD can have a one-pixel bloom during the transition.
            # It cannot serve as either of the two required account matches.
            self.pending._check_owner("battle")
            check(rejected)
            before = _home_mask(self.reference.read_bytes())
            edge = cv2.dilate(before.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            if (np.any(before & ~after) or np.any(after & ~edge)
                    or not 0 < np.count_nonzero(after & ~before) <= before.sum() * .06):
                raise FlowError("回营账号区域与参考图不符，已停止")
            self.event("desktop_home_edge", discarded=str(rejected.screenshot_path))
        else:
            check(previous)
            check(rejected)
            account(previous, self.reference)
            before = _home_mask(previous.screenshot_path.read_bytes())
            count, _, stats, _ = cv2.connectedComponentsWithStats((after & ~before).astype(np.uint8))
            if (np.any(before & ~after) or count != 2 or not 8 <= stats[1, 4] <= 144
                    or not all(3 <= length <= 14 for length in stats[1, 2:4])):
                raise FlowError("账号区域差异超出单个亮点，已停止")
            self.event("desktop_home_glint", discarded=str(rejected.screenshot_path))
        for _ in range(2):
            self.check_device()
            fresh = super().observe("desktop-account-recheck")
            check(fresh)
            account(fresh, self.reference)
        self.check_device()
        if returning:
            self.pending._check_owner("battle")
        return fresh

    def recheck_battle_gems(self, settled, previous_hud, disputed, expected, evidence):
        return self._recheck_gems(settled, previous_hud, disputed, expected, evidence, battle=True)

    def recheck_storage_gems(self, settled, previous_hud, disputed, expected, evidence):
        return self._recheck_gems(settled, previous_hud, disputed, expected, evidence, battle=False)

    def _recheck_gems(self, settled, previous_hud, disputed, expected, evidence, *, battle):
        """A clipped leading digit may justify new observations, never a balance correction."""
        from .images import read_frame
        import cv2
        import numpy as np

        generation = self._input_attempt_generation
        read_line = getattr(self.recognizer.provider, "recognize_line_image", None)
        digits = str(expected["gems"])
        if (not callable(read_line) or settled is None or previous_hud != (settled.screenshot_path, generation)
                or self.last_snapshot is not disputed or self._uncertain_input
                or (self.client_version, self.client_version_code) != ("19.32.21", 190032022)
                or len(digits) != 4 or digits[0] != "1" or digits[1] == "0"
                or inventory(disputed) != {**expected, "gems": int(digits[1:])}):
            raise FlowError("Unexplained inventory change after " + ("battle" if battle else "collect"))

        def check_pending():
            if battle:
                self.pending._check_owner("battle")
            else:
                self.pending.check()

        check_pending()
        frames = []

        def verify(frame, clipped=False):
            obs = frame.observations
            at, uid = obs.get("observed_at_monotonic"), obs.get("frame_id")
            if (not uid or obs.get("repeated_pixels") or self._input_attempt_generation != generation
                    or self._uncertain_input or tuple(obs.get("source_resolution", ())) != (2560, 1440)
                    or tuple(obs.get("baseline_resolution", ())) != (1280, 720)
                    or type(at) not in (float, int) or not 0 <= time.monotonic() - at <= 20
                    or any(uid == f.observations["frame_id"] or frame.screenshot_path == f.screenshot_path
                           or at <= f.observations["observed_at_monotonic"] for f in frames)
                    or (not clipped and inventory(frame) != expected)):
                raise FlowError("宝石余额复核缺少连续且库存一致的主村画面")
            account(frame, self.reference)
            frames.append(frame)
            image = read_frame(frame.screenshot_path, cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (1440, 2560):
                raise FlowError("宝石余额原图无法核实")
            crop = image[344:400, 2292:2446]
            rows = read_line(crop)
            if len(rows) != 1 or not .999 <= rows[0].confidence <= 1 or rows[0].text.replace(" ", "") != digits:
                raise FlowError("宝石余额局部复读不符")
            return np.min(crop, axis=2) >= 220

        # Require the narrow leading 1 itself, plus every existing white stroke of
        # the previous reading. A real drop to three digits cannot satisfy this.
        original = verify(settled)
        current = verify(disputed, clipped=True)
        if (np.count_nonzero(original[:, 24:39]) < 180 or np.any(original & ~current)
                or np.count_nonzero(current & ~original) > 8):
            raise FlowError("宝石余额字形有变化，已停止")
        self.event("desktop_gem_recheck", settled=str(settled.screenshot_path),
                   disputed=str(disputed.screenshot_path))
        for _ in range(2):
            self.check_device()
            check_pending()
            fresh = super().observe("desktop-gem-confirm")
            evidence.append(fresh.screenshot_path)
            verify(fresh)
        self.check_device()
        check_pending()
        self._last_verified_hud = (fresh.screenshot_path, generation)
        return inventory(fresh)

    def observe(self, *args, **kwargs):
        previous = self.last_snapshot
        label = args[0] if args else kwargs.get("label")
        wait = getattr(self, "startup_wait", None)
        retries = 0
        while True:
            try:
                frame = super().observe(*args, **kwargs)
                break
            except BlackFrame:
                if (not wait or retries >= 3 or getattr(self, "verified_home", False)
                        or label not in ("desktop-ready", "recovery-after") or kwargs.get("purpose", "full") != "full"):
                    raise
                retries += 1
                self.event("startup_black_frame", label=label, attempt=retries)
                wait()
        if frame.scene == "village":
            try:
                account(frame, self.reference)
            except FlowError:
                self.last_snapshot = None
                if (not hasattr(self, "desktop_allowance") or previous is None
                        or self._uncertain_input or kwargs.get("purpose", "full") != "full"):
                    raise
                last = getattr(self, "_last_verified_hud", None)
                returning = (label == "battle-return-home" and previous.scene == "settlement"
                             and last is not None and last[1] < self._input_attempt_generation
                             and getattr(getattr(self, "pending", None), "action", None) == "battle")
                if not returning and last != (previous.screenshot_path, self._input_attempt_generation):
                    raise
                try:
                    frame = self._reread_glint(previous, frame, returning=returning)
                except Exception:
                    self.last_snapshot = None
                    raise
            self._last_verified_hud = (frame.screenshot_path, self._input_attempt_generation)
            self.verified_home = True
        return frame


def connect(config, adb, serial, directory, *, reference=None, **options):
    reader = _Reader(config)
    options["launch"] = False
    session = LiveSession.connect(config, reader.adb, reader.serial, directory, **options)
    try:
        # Use the same client UI, reward and balance checks for both arms.
        # Only edrag_hybrid is allowed to dispatch the live planner.
        session.live_timeline = True
        session.recognizer.live_timeline = session.live_timeline
        session.reader = reader
        session.reference = reference if reference is not None else reference_home()
        session.check_device()
        return session
    except BaseException:
        session.close()
        raise


def same_list(first, current):
    """Allow a pixel of header jitter only for leaving a stationary calendar."""
    return (first is not None and first.name == current.name == "list"
            and bool(first.signature) and len(first.signature) == len(current.signature)
            and all(a == b and abs(y - z) <= 1
                    for (a, y), (b, z) in zip(first.signature, current.signature)))


def walk(session, route, *, continuation=None):
    stationary = None
    count = 0
    nav = Navigation(route)
    initial = continuation
    calendar = Navigator(session, None, [])
    if continuation:
        require(route == "games", "Only read-only calendar continuation supported")
        nav.phase = "events"
    while nav.phase != "done":
        frame = (calendar.observe(nav.phase) if route == "games" else session.observe(route+"-"+nav.phase))
        page = recognize(frame, Layout(session.client_version, session.client_version_code), route)
        session.event("navigation", page=page.name, phase=nav.phase)
        if initial is None:
            require(page.name == "home", "Walk requires confirmed Home")
            initial = inventory(frame)
        if same_list(stationary, page):
            count += 1
        else:
            stationary, count = page, 1
        intent = nav.step(page, frame.observations["observed_at_monotonic"])
        if (route == "games" and nav.phase == "events" and page.name == "list"
                and count >= 3 and intent is None):
            session.event("games_not_found", distinct_screens=len(nav.rows))
            session.back(calendar.anchored(frame), reason="Leave stable end of event list")
            frame = session.wait_for({"village"}, timeout_sec=25, label="calendar-return")
            break
        if intent and route == "games" and page.name != "home":
            frame = calendar.anchored(frame)
        if intent:
            if intent.operation == "tap":
                session.tap(frame, intent.point, reason="Local "+route+" "+page.name)
            elif intent.operation == "back":
                session.back(frame, reason="Close "+page.name)
            else:
                require(route == "games" and intent.operation == "swipe", "Unexpected gesture")
                session.swipe_event_list(frame)
        time.sleep(1.2 if intent and intent.operation == 'swipe' else .35)
    if page.name == "army":
        frame, army = verify_army(session, frame, [])
        session.event("army_confirmed", capacity=army["recipe"]["troops"]["capacity"])
        session.back(frame, reason="Exit unpaid army confirmation")
        frame = session.wait_for({"search", "village"}, timeout_sec=25, label="free-exit")
        if frame.scene == "search":
            session.back(frame, reason="Exit regular menu")
            frame = session.wait_for({"village"}, timeout_sec=25, label="free-home")
    require(frame.scene == "village" and inventory(frame) == initial, "Unverified return")
    session.pending.check()
    session.event("walk_complete", balances=initial)
    return dict(route=route, inputs=session.action_count, inventory=initial, last_page=page.name)


def free(path, output, route):
    base = preset(load_config(path))
    config = replace(base, runtime=replace(base.runtime, report_dir=output))
    require(not config.runtime.dry_run and route in ("games", "menu"), "Invalid free walk")
    with live_guard(config):
        session = connect(config, None, None, output/("free-"+uuid4().hex))
        try:
            return walk(session, route)
        finally:
            session.close()


def build_config(path, output, stage):
    from .routine_config import TaskSpec, GoalConfig, RoutineConfig
    from .single_round import prepare_queue, ROOT
    from .deepseek_client import RESERVE_CNY
    from .tool_campaign import STEPS
    require(stage in STEPS, "Unknown stage")
    base = load_config(path)
    hybrid = not stage.startswith("old-")
    task = TaskSpec("trial", "resources", strategy="edrag_hybrid" if hybrid else "two_edge",
                    strategy_file="" if hybrid else str(ROOT/"strategies/single_edge.toml"),
                    goal=GoalConfig(battles=1), max_duration_sec=800,max_searches=2,max_battles=1)
    routine = RoutineConfig((task,),max_searches=2,max_gold=3600,max_duration_sec=900)
    return prepare_queue(replace(base,routine=routine,
        stop=replace(base.stop,max_runs=1),runtime=replace(base.runtime,report_dir=output,
            screenshot_dir=output/"frames",png_compression_level=0),
        hybrid_ai=replace(base.hybrid_ai,battle_enabled=hybrid,activity_enabled=False,
                          strict_scout_names=True,max_requests=2,max_cost_cny=float(2*RESERVE_CNY))))


def comparison_outcome(result, proof):
    """A reconciled fight counts in the comparison even after an interrupted plan.

    Do not replace a played loss with another try. A search or a rejected
    plan without a battle does not consume one of the ten matches.
    """
    if not result["stage"].startswith(("old-", "new-")) or not proof:
        return False
    observed = proof.get("settlement") or {}
    damage = observed.get("percentage", result["damage"])
    stars = observed.get("stars", result["stars"])
    return (result["paid_inputs"] == proof["searches"] and 1 <= proof["searches"] <= 2
            and type(damage) is int and 0 <= damage <= 100
            and type(stars) is int and 0 <= stars <= 3
            and (damage > 0 or result.get("engaged") is True))


def run(path, output, stage, *, live=False):
    from threading import Event
    from decimal import Decimal
    from .daily import run_routine, validate_routine_files
    from .tool_campaign import directory, historical, prior, STEPS, read
    from .single_round import SingleRunner
    from .preflight import offline
    from .deepseek_client import RESERVE_CNY

    config = build_config(path, output, stage)
    validate_routine_files(config, config.routine)
    checks = offline(config)
    require(not checks["blockers"] and checks["fingerprint"], "Preflight failed")
    if not live:
        return dict(stage=stage,source=checks["fingerprint"],live=False)
    require(not config.runtime.dry_run and output.is_absolute() and output.resolve()==output, "Invalid live path")
    if config.hybrid_ai.battle_enabled:
        prior._key(config.hybrid_ai)
    stop = Event()
    runner = SingleRunner(config,None,config.adb.manual_serial,stop_event=stop)
    runner.session_factory = connect
    with live_guard(config):
        root = directory()
        cost = historical(prior._campaign_directory())
        marks = list(root.glob("*.reserved.json"))
        replacements = list(root.glob("replacement-*.json"))
        require(len(marks)==3 and len(replacements)==39
                and all((root/p.name.replace("replacement-","retested-")).is_file() for p in replacements),
                "Prior campaign changed")
        cost += sum(Decimal(read(p)["cny"]) for p in marks)
        cost += Decimal(read(root/"short-1.continuation.json")["retained_cny"])+2*RESERVE_CNY*len(replacements)
        require(cost==Decimal("5.10") and not (root/"active.lock").exists(), "Legacy ledger changed")
        journal = root.parent/"timeline-1"
        journal.mkdir(exist_ok=True)
        require(journal.resolve()==journal and not (output/"STOP").exists(),"Acceptance stopped")
        for hold in journal.glob("panel-*.hold.json"):
            require(read(hold)["reserved"] == str(RESERVE_CNY), "Invalid panel reservation")
            cost += RESERVE_CNY
        if config.hybrid_ai.battle_enabled:
            from .timeline_panel import HomePanel
            runner.recovery = HomePanel(journal, runner.recovery.records)
        completed = []
        reservations = sorted(journal.glob("*.reserved.json"))
        for mark in reservations:
            entry = read(mark)
            cost += Decimal(entry["reserved"])
            result = read(mark.with_name(mark.name.replace("reserved","result")))
            require(result["stage"]==entry["stage"], "Stage mismatch")
            proof = None
            if not result["settled"]:
                from .tool_campaign import digest
                proof = read(mark.with_name(mark.name.replace("reserved","reconciled")))
                require(not result["passed"] and proof["run"]==result["run"]
                        and proof["events"]==digest(output/proof["run"]/"events.jsonl")
                        and proof==read(output/proof["run"]/"reconciled.json")
                        and len(set(proof["home"]))==2
                        and proof["initial"]["gems"]==proof["final"]["gems"]
                        and proof["fee"]==1800*proof["searches"], "Unreconciled history")
            if result["passed"] or comparison_outcome(result, proof):
                completed.append(entry["stage"])
        # Separate bounded allowances for diagnosis and comparison. Each
        # invocation still permits at most two searches, with no auto-retry.
        comparisons = sum(read(p)["stage"].startswith(("old-", "new-")) for p in reservations)
        room = len(reservations) < 60 if stage.startswith("short-") else comparisons < 40
        require(room and completed == list(STEPS[:STEPS.index(stage)]), "Unexpected stage or attempt limit")
        mark = f"{len(reservations)+1:03}"
        reserve = 2*RESERVE_CNY if config.hybrid_ai.battle_enabled else Decimal("0")
        prior._save(journal/f"{mark}.reserved.json",dict(stage=stage,source=checks["fingerprint"],
                    reserved=str(reserve),total=str(cost+reserve),search_limit=2))
        stats = run_routine(runner,config.routine)
        metrics = next((r.metrics for r in stats.task_results if r.metrics.get("receipt_kind")=="battle"),{})
        calls = stats.provenance.get("hybrid_ai",{}).get("records",[])
        passed = bool(stats.battles_completed==1 and not stats.failures and runner.summary["core_complete"])
        events_path = output / stats.run_id / "events.jsonl"
        confirmed = None
        reservations = []
        if events_path.is_file():
            rows = list(map(json.loads, events_path.read_bytes().splitlines()))
            reservations = [r["cost"] for r in rows if r["kind"] == "search_reserved"]
            if reservations and not any(r["kind"] == "input_unknown" for r in rows):
                from .timeline_ledger import inputs
                from .errors import FlowError
                try:
                    _, confirmed = inputs(rows)
                except FlowError:
                    passed = False
        passed = bool(passed and confirmed == metrics.get("search_count") and confirmed
                      and not (root.parent / "single-pending.json").exists())
        result = dict(stage=stage,run=stats.run_id,passed=passed,settled=not (root.parent/"single-pending.json").exists(),
                      elapsed=round(time.monotonic()-stats.started_monotonic,2),reserved=str(reserve),
                      total_reserved=str(cost+reserve+len(runner.recovery.records)*RESERVE_CNY),
                      panel_calls=runner.recovery.records, calls=calls, searches=metrics.get("search_count"),
                      paid_inputs=confirmed,searches_reserved=len(reservations),gold_reserved=sum(reservations),
                      engaged=bool((metrics.get("deployment") or {}).get("deployed_units")),
                      net=runner.summary.get("net"),stars=metrics.get("stars"),damage=metrics.get("percentage"),
                      tasks=[(r.task,r.status,r.reason) for r in stats.task_results])
        prior._save(journal/f"{mark}.result.json",result)
        prior._save(output/f"{mark}-summary.json",result)
        return result
