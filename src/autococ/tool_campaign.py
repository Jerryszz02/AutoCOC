"""One explicitly invoked step of the 1+3 and alternating comparison campaign."""
from __future__ import annotations

import argparse
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import time
from uuid import uuid4

from . import hybrid_acceptance as prior
from .campaign_frames import RUN, frame_directory, preflight_frames, reserve_frames, verify_frames
from .config import load_config
from .deepseek_client import RESERVE_CNY
from .ground_review import GROUND_VETO, check_support, ground_sequence, support_sequence
from .hybrid_battle import verified_hybrid_battle
from .history_resources import history_resources
from .hybrid_samples_capture import reuse_home_reference
from .preflight import offline
from .queue_lock import live_guard
from .scout_review import (AMOUNT_DISPUTE, BAD_REPLY, HEADER_CHANGED, MISSING_CLOCK, MODEL_SKIP, NO_LINE,
                           check_filtered_events, filtered_first, scout_sequence)
from .routine_config import TaskSpec, GoalConfig, RoutineConfig
from .single_round import (PRICE, ROOT, ROSTER, SingleRunner, RoundSession, inventory,
                           prepare_queue, verified_battle)

STEPS = tuple(f"short-{i}" for i in range(1, 5)) + tuple(
    f"{name}-{i:02}" for i in range(1, 11) for name in ("old", "new"))
REFUSED = prior.Refused


def directory():
    root = Path.home()/".autococ/tool-acceptance-20261226"
    if root.resolve() != root or PRICE != 1800:
        raise REFUSED("目录重定向或单价变化")
    return root


def read(path):
    if not path.is_file() or path.resolve() != path:
        raise REFUSED("缺少本机验收凭据或路径重定向")
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical(old):
    """Both paid failures remain failures. Never refund the latency/first/replacement slots."""
    if (old/"active.lock").exists() or (old/"follow.reserved.json").exists():
        raise REFUSED("原批中断或出现未知后续记录")
    total = Decimal(0)
    first = None
    for key, count in (("latency", 12), ("first", 2), ("replacement-first", 2)):
        mark = read(old/f"{key}.reserved.json")
        if (mark["requests"] != count or mark["cny"] != str(RESERVE_CNY*count)
                or mark["stage"] != ("latency" if key == "latency" else "first")
                or mark["searches"] != (0 if key == "latency" else 2)
                or mark["gold"] != PRICE*mark["searches"]):
            raise REFUSED("原批预占不符")
        total += Decimal(mark["cny"])
        if key == "latency":
            continue
        result = read(old/f"{key}.result.json")
        run = result["run_id"]
        if not re.fullmatch(RUN, run) or result["passed"] is not False or result["stage"] != "first":
            raise REFUSED("原批结果不符")
        if first is None:
            first = run
        elif run == first or mark.get("replacement_for") != first:
            raise REFUSED("补测归属不符")
        review = read(old/f"review-{run}/receipt.json")
        path = old/f"run-{run}.json"
        report = read(path)
        initial = report["provenance"]["single_round"]["initial"]
        if (review["run"] != run or report["run_id"] != run or report["mode"] != "live"
                or report["battles_completed"] != 0 or review["report_sha256"] != digest(path)
                or review["complete"] is not False or review["deployment_attempts"] != 0
                or review["paid_searches"] != 1 or review["game_gold"] != PRICE
                or review["initial"] != initial or review["final"] != {**initial, "gold": initial["gold"]-PRICE}):
            raise REFUSED("旧批失败核账不完整")
    return total


def slice_for(stage, games=""):
    if stage not in STEPS or games not in ("", "current", "accept_one") or games and stage.startswith("short"):
        raise REFUSED("阶段或竞赛范围无效")
    legacy = stage.startswith("old")
    calls = (0 if legacy else 2) + (2 if games else 0)
    return dict(stage=stage, games=games, strategy="single_edge" if legacy else "edrag_hybrid",
                battles=1, searches=2, gold=2*PRICE, requests=calls, cny=str(calls*RESERVE_CNY))


def prepare(path, stage, games, live):
    from .daily import validate_routine_files
    base = load_config(path)
    plan = slice_for(stage, games)
    ai = base.hybrid_ai
    hybrid = plan["strategy"] == "edrag_hybrid"
    if live and (base.runtime.dry_run or base.stop.max_runs < 1 or hybrid and not ai.battle_enabled
                 or games and not ai.activity_enabled):
        raise REFUSED("原配置未授权此阶段")
    if plan["requests"] > ai.max_requests or Decimal(plan["cny"]) > Decimal(str(ai.max_cost_cny)):
        raise REFUSED("单次配置预算不足")
    duration = min(base.stop.max_duration_sec, 900)
    task = TaskSpec("trial", "clan_games" if games else "resources", games_mode=games,
                    strategy="edrag_hybrid" if hybrid else "two_edge",
                    strategy_file="" if hybrid else str(ROOT/"strategies/single_edge.toml"),
                    goal=GoalConfig() if games else GoalConfig(battles=1),
                    max_duration_sec=duration, max_searches=2, max_battles=1)
    routine = RoutineConfig((task,), max_searches=2, max_gold=PRICE*2, max_duration_sec=duration)
    prepared = prepare_queue(replace(base, routine=routine,
        runtime=replace(base.runtime, dry_run=not live, report_dir=directory(), screenshot_dir=directory()/"frames"),
        stop=replace(base.stop, max_runs=1), hybrid_ai=replace(ai, battle_enabled=hybrid,
            activity_enabled=bool(games), max_requests=plan["requests"] or 1,
            max_cost_cny=float(Decimal(plan["cny"]) or RESERVE_CNY))))
    validate_routine_files(prepared, prepared.routine)
    return prepared, ai


def account(frame, reference):
    """Compare the local player HUD to the reviewed account. Never return or log its text."""
    from .hybrid_samples_capture import _check_home
    _check_home(reference.read_bytes(), frame.screenshot_path.read_bytes())


def reference_home():
    old = prior._campaign_directory()
    run = read(old/"first.result.json")["run_id"]
    if not re.fullmatch(RUN, run):
        raise REFUSED("原批编号无效")
    with (old/run/"events.jsonl").open("rb") as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "observation" and event["scene"] == "village":
                return old/run/"frames"/Path(event["frame"]).name
    raise REFUSED("原批主村参考缺失")


class TrialSession(prior.AcceptanceSession):
    campaign_trial = True

    def _guard(self, frame):
        if frame.scene == "popup" and getattr(self, "_exit_prompt_generation", None) is not None:
            from .campaign_exit import confirmation
            self.check_deadline()
            if (self.board or self.pending.action != "battle" or self._uncertain_input
                    or self._exit_prompt_generation != self._input_attempt_generation):
                self._deny("结束战斗确认与本次输入不符")
            confirmation(frame)
            return
        super()._guard(frame)

    def end_failed_battle(self, metrics, evidence):
        from .campaign_exit import finish
        return finish(self, metrics, evidence)

    def check_device(self):
        self.check_deadline()
        target = self.reader.binding[0]
        if (self.native is None or self.native.closed or self.capture.adb is not self.reader.adb
                or self.capture.serial != self.reader.serial
                or (self.client_version, self.client_version_code) != ("19.32.21", 190032022)
                or (self.capture.input_display_id, self.capture.screenshot_display_id)
                   != (target.logical_id, target.physical_id)
                or self.reader._binding() != self.reader.binding):
            self._deny("游戏进程或前台显示绑定变化")
        self.check_deadline()

    def observe(self, *args, **kwargs):
        frame = super().observe(*args, **kwargs)
        if frame.scene == "village":
            account(frame, reference_home())
        return frame

    @property
    def games(self):
        return self.config.routine.tasks[0].games_mode

    def _search_ready(self):
        if self.config.battle.strategy == "edrag_hybrid":
            return super()._search_ready()
        self.check_deadline()
        if (self.board or self.config.hybrid_ai.battle_enabled
                or Path(self.config.battle.strategy_file) != ROOT/"strategies/single_edge.toml"):
            self._deny("旧单边策略不匹配")

    def tap(self, snapshot, point, *, reason):
        self._guard(snapshot)
        if not self.board and self.pending.action == "battle" and snapshot.scene == "village":
            from .resource_capacity import _LAYOUT
            for name, (target, *_) in _LAYOUT.items():
                if tuple(point) == tuple(target) and reason == f"Open {name} balance detail":
                    return RoundSession.tap(self, snapshot, point, reason=reason)
                if (tuple(point) == (980, 12) and reason == f"Close verified {name} balance detail"
                        and self._active_resource_capacity == {
                            "resource": name, "input_generation": self._input_attempt_generation}):
                    self._active_resource_capacity = None
                    return RoundSession.tap(self, snapshot, point, reason=reason)
        if not self.board and self.games and self.pending.action != "battle":
            if (not self.pending.action and (snapshot.scene, reason) in {("village", "Open event list"), ("goal_panel", "View Clan Games")}
                    or snapshot.scene == "goal_panel" and self.games == "accept_one" and (
                        not self.pending.action and re.fullmatch(r"Inspect Clan Games C[1-9]\d?", reason)
                        or reason == "Accept verified Clan Games challenge"
                        and self.pending.action == "clan_games_accept")):
                return RoundSession.tap(self, snapshot, point, reason=reason)
        if (not self.board and not self.config.hybrid_ai.battle_enabled and self.pending.action == "battle"
                and snapshot.scene in {"enemy_village", "battle"}
                and (reason in {"Reveal current deployment boundaries", "Place selected troop along planned line"}
                     or reason in {f"Select identified troop {u}" for u, _ in ROSTER})):
            return RoundSession.tap(self, snapshot, point, reason=reason)
        super().tap(snapshot, point, reason=reason)

    def close_verified_resource_tooltip(self, snapshot, resource, point, proof):
        self._guard(snapshot)
        self.check_device()
        if self.board or self.pending.action != "battle" or snapshot.observations.get("repeated_pixels"):
            self._deny("禁止关闭非本场已验证的库存提示")
        return super().close_verified_resource_tooltip(snapshot, resource, point, proof)

    def back(self, snapshot, *, reason):
        if (not self.board and self.games and not self.pending.action and snapshot.scene == "goal_panel"
                and reason in {"Close Clan Games", "Close event list"}):
            return RoundSession.back(self, snapshot, reason=reason)
        super().back(snapshot, reason=reason)

    def swipe_event_list(self, snapshot):
        if self.games and not self.pending.action:
            return RoundSession.swipe_event_list(self, snapshot)
        super().swipe_event_list(snapshot)


class ProjectTrialSession(TrialSession):
    def _frame_directory(self):
        return frame_directory(self.directory, project=True)


class TrialRunner(prior.AcceptanceRunner):
    project_frames = False

    def _connect(self, config, adb, serial, directory, **options):
        from .hybrid_samples_capture import _Reader
        if self.project_frames:
            reserve_frames(directory)
        reader = _Reader(config)
        options["launch"] = False
        session_class = ProjectTrialSession if self.project_frames else TrialSession
        session = session_class.connect(config, reader.adb, reader.serial, directory, **options)
        session.reader = reader
        target = reader.binding[0]
        if (session.capture.input_display_id, session.capture.screenshot_display_id) != (
                target.logical_id, target.physical_id):
            session.close()
            raise REFUSED("输入与截图显示器不一致")
        return session

    def _handler(self, task):
        if task not in ("launch", "battle"):
            raise REFUSED("验收任务越界")
        return SingleRunner._handler(self, task)


def verify_ledger(metrics, summary):
    before, after = summary["initial"], summary["final"]
    for name in ("gold", "elixir", "dark_elixir", "gems"):
        change = after[name]-before[name]
        if (any(type(v) is not int or v < 0 for v in (before[name], after[name]))
                or change != summary["net"][name] or change != metrics["inventory_delta"][name]):
            raise REFUSED("库存变化无法复算")
        if name == "gems":
            if change:
                raise REFUSED("宝石变化")
            continue
        fee = metrics["search_cost_gold"] if name == "gold" else 0
        received = metrics[f"battle_credited_{name}"]
        overflow = metrics[f"overflow_{name}"]
        settlement = metrics["settlement_observed"]
        loot = settlement["loot"][name]
        bonus = settlement["bonus"][name]
        if (any(type(v) is not int or v < 0 for v in (received, overflow, loot, bonus))
                or change != received-fee or received+overflow != loot+bonus
                or metrics[f"chest_credited_{name}"] != 0
                or overflow and metrics["resource_capacity_evidence"][name]["capacity"] != after[name]):
            raise REFUSED("战利品、溢出或搜敌费用不符")


def audit(root, plan, run):
    if not re.fullmatch(RUN, run):
        raise REFUSED("运行编号无效")
    path = root/f"run-{run}.json"
    report = read(path)
    proof = report["provenance"]
    summary = proof["single_round"]
    rows = report["task_results"]
    metrics, = [r["metrics"] for r in rows if r["metrics"].get("receipt_kind") == "battle"]
    records = proof.get("hybrid_ai", {}).get("records", [])
    hybrid = plan["strategy"] == "edrag_hybrid"
    verifier = verified_hybrid_battle if hybrid else verified_battle
    log = root/run/"events.jsonl"
    verify_ledger(metrics, summary)
    advice = [r for r in records if r["kind"] == "battle"]
    if (metrics["deployment"]["strategy"] != plan["strategy"]
            or metrics["victory"] != (metrics["stars"] > 0)
            or len(advice) > metrics["search_count"]
            or any(r["battle_id"] != metrics["battle_id"] for r in advice)
            or len(set(r["opponent"] for r in advice)) != len(advice)
            or any(r["transport_started"] is not True or Decimal(str(r["reserved_cny"])) != RESERVE_CNY
                   for r in records)):
        raise REFUSED("策略或模型调用核对失败")
    if (report["mode"] != "live" or report["run_id"] != run or report["profile"] != "daily"
            or report["failures"] or report["battles_completed"] != 1 or report["goals_completed"] != 1
            or report["events_path"] != str(log) or proof["errors"] or not proof["source_fingerprint_sha256"]
            or summary["completed"] != ["launch", "battle"] or summary["core_complete"] is not True
            or any(r["status"] != "succeeded" for r in rows) or not verifier(metrics, 2)
            or metrics["resources_before"] != summary["initial"] or metrics["resources_after"] != summary["final"]
            or summary["initial"]["gems"] != summary["final"]["gems"] or summary["net"]["gems"] != 0
            or metrics.get("battle_reward") or metrics.get("star_bonus")
            or metrics["search_count"] not in (1, 2) or metrics["search_cost_gold"] != PRICE*metrics["search_count"]
            or len(records) > plan["requests"] or any(r["outcome"] != "ok" for r in records)
            or any(r["kind"] not in (["battle", "activity"] if plan["games"] else ["battle"]) for r in records)
            or bool(advice) != hybrid):
        raise REFUSED("战斗、调用或库存核验失败")
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    verify_frames(root/run, events)
    def of(kind):
        return [e for e in events if e["kind"] == kind]
    taps = of("tap")
    commands = [e for e in of("input_returned") if e["operation"] == "tap"]
    placements = [e for e in taps if e["reason"].startswith(("Place hybrid ", "Place selected troop along planned line"))]
    paid = [e for e in taps if (e["scene"] == "training" and e["reason"].startswith("Recognized attack: "))
            or (e["scene"] == "enemy_village" and e["reason"].startswith("Recognized next: "))]
    if (len(placements) != 17 or len(paid) != metrics["search_count"]
            or any(e["battle_id"] != metrics["battle_id"] for e in placements+paid)
            or [[2*x, 2*y] for x,y in (e["point"] for e in taps)] != [e["point"] for e in commands]
            or [e["point"] for e in placements] != [
                p for action in metrics["deployment"]["actions"]
                for p in action["issued_points" if hybrid else "points"]]):
        raise REFUSED("搜敌或投兵输入与回执不符")
    returned = of("input_returned")
    if (not returned or of("input_unknown") or of("acceptance_stop") or of("battle_verified")
            or any(e["run"] != run for e in events)
            or any(e["battle_id"] != metrics["battle_id"] for e in of("search_reserved")+of("hybrid_batch"))
            or any(e["simulated"] for e in returned)
            or [(e["kind"], e["input_id"]) for e in events if e["kind"] in {"input_prepared", "input_returned"}]
            != [(kind, i) for i in range(1, len(returned)+1) for kind in ("input_prepared", "input_returned")]
            or [(e["operation"], e["point"]) for e in of("input_prepared")] != [
                (e["operation"], e["point"]) for e in returned]
            or [e["cost"] for e in of("search_reserved")] != [PRICE]*metrics["search_count"]
            or [e["battle_id"] for e in of("battle_round_verified")] != [metrics["battle_id"]]
            or [e["batch"] for e in of("hybrid_batch")] != (list(range(1, 7)) if hybrid else [])):
        raise REFUSED("动作事件不完整")
    if hybrid:
        check_support(root, run, metrics["deployment"], events)
    if plan["games"]:
        games, = [r["metrics"] for r in rows if r["metrics"].get("receipt_kind") == "clan_games"]
        if (games["battle_ids"] != [metrics["battle_id"]] or games["games_mode"] != plan["games"]
                or games["challenges_accepted"] != int(plan["games"] == "accept_one")
                or games["challenges_completed"] != 1 or games["personal_score"] <= games["initial_score"]
                or games["returned_home"] is not True):
            raise REFUSED("竞赛计分未核实")
    return dict(run=run, stage=plan["stage"], passed=True, searches=metrics["search_count"],
                gold=metrics["search_cost_gold"], requests=len(records), source=proof["source_fingerprint_sha256"],
                report=digest(path), events=digest(log))


def _check_sample(root, reviewed, fingerprint):
    if not reviewed or not re.fullmatch("[a-f0-9]{32}", reviewed):
        raise REFUSED("首场需要人工复核只读编号")
    if any((root/f"home-idle-{reviewed}-{suffix}.json").exists() for suffix in ("intent", "returned")):
        raise REFUSED("主村重连后需要新的只读编号")
    sample_path = root/f"sample-{reviewed}.json"
    sample = read(sample_path)
    if (read(root/f"readonly-{reviewed}.json") != dict(run=reviewed, passed=True, source=fingerprint,
                                                     evidence=digest(sample_path))
            or sample["version"] != "19.32.21" or len(sample["samples"]) != 2
            or any(row["adb"] != digest(root/f"readonly-{reviewed}-{i}.png")
                   or row["native"] != digest(root/f"readonly-{reviewed}/frames/{i+1:05}-readonly.png")
                   for i, row in enumerate(sample["samples"]))):
        raise REFUSED("只读凭据不匹配")


def _unpaid_menu_log(root, run):
    """Shared report invariants before any paid search was reserved."""
    path, log = root/f"run-{run}.json", root/run/"events.jsonl"
    report = read(path)
    provenance = report["provenance"]
    summary = provenance["single_round"]
    launch, trial = report["task_results"]
    metrics = trial["metrics"]
    reason = "奖励、弹窗或异常画面，停止验收"
    if (report["run_id"] != run or report["events_path"] != str(log)
            or report["mode"] != "live" or report["profile"] != "daily"
            or report["failures"] != 1 or report["battles_completed"] != 0 or report["goals_completed"] != 0
            or provenance["errors"] or provenance["hybrid_ai"]["records"] != []
            or not re.fullmatch("[a-f0-9]{64}", provenance["source_fingerprint_sha256"])
            or set(summary["initial"]) != {"gold", "elixir", "dark_elixir", "gems"}
            or any(type(n) is not int or n < 0 for n in summary["initial"].values())
            or summary["final"] is not None or metrics["resources_before"] != summary["initial"]
            or summary["core_complete"] is not False or summary["completed"] != ["launch"]
            or launch["task"] != "launch" or launch["status"] != "succeeded"
            or (trial["task"], trial["status"], trial["reason"]) != ("trial", "failed", reason)
            or metrics["receipt_kind"] != "battle" or metrics["strategy"] != "edrag_hybrid"
            or metrics["searches"] != [] or metrics["settlement_observed"] is not None
            or metrics["deployment"] is not None or any(metrics[k] != 0 for k in (
                "search_count", "search_cost_gold", "confirmed_search_cost_gold",
                "search_cost_elixir", "search_cost_dark_elixir"))):
        raise REFUSED("首场已发生搜敌、模型调用或并非菜单误停")
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    control = [e for e in events if e["kind"] != "observation"]
    views = [e for e in events if e["kind"] == "observation"]
    if (not views or len(control) < 3 or control[0]["kind"] != "session_connected"
            or control[-2]["kind"] != "acceptance_stop" or control[0]["client_version"] != "19.32.21"
            or control[0]["transport"] != "mumu_native" or any(e["run"] != run for e in events)
            or any(a["time"] > b["time"] for a, b in zip(events, events[1:]))
            or events[-3:] != [views[-1], control[-2], control[-1]] or control[-2]["reason"] != reason):
        raise REFUSED("免费菜单停止记录或设备不符")
    return report, events, views, control


def _menu_evidence(root, run, *, log=None):
    """Prove a single acknowledged tap only opened the free regular menu."""
    report, events, views, control = _unpaid_menu_log(root, run) if log is None else log
    summary = report["provenance"]["single_round"]
    if ([e["kind"] for e in control] != ["session_connected", "single_checkpoint", "task_result",
            "single_checkpoint", "tap", "input_prepared", "input_returned", "acceptance_stop", "task_result"]
            or len(views) < 2 or views[-1]["scene"] != "search"
            or any(v["scene"] != "village" for v in views[:-1])):
        raise REFUSED("首场事件不完整或存在其他动作")
    tap, prepared, returned = control[4:7]
    source, = [v for v in views if v["frame"] == tap["frame"]]
    attack, = [b for b in source["observations"]["buttons"] if b["name"] == "attack"]
    point = tap["point"]
    menu = views[-1]["observations"]
    if (source["observations"]["village_type"] != "home" or source["scene"] != "village"
            or tap["scene"] != "village" or not tap["reason"].startswith("Recognized attack: ")
            or point != attack["point"] or len(point) != 2 or not 42 <= point[0] <= 122
            or not 585 <= point[1] <= 676 or source["observations"]["resources"] != summary["initial"]
            or not source["time"] <= tap["time"] <= prepared["time"] <= returned["time"] <= views[-1]["time"]
            or any((e["operation"], e["input_id"], e["point"]) != ("tap", 1, [2*n for n in point])
                   for e in (prepared, returned)) or returned["simulated"] is not False
            or menu["mode"] != "regular" or menu["search_cost_gold"] != PRICE
            or not .8 <= views[-1]["confidence"] <= 1
            or any(menu.get(k) is not None for k in ("battle_reward", "battle_reward_claim", "event_panel",
                                                     "account_in_use", "surrender_dialog", "event_reward_track"))
            or sorted(b["name"] for b in menu["buttons"]) != ["edit_army", "find_match_regular"]
            or sum("".join(r["text"].split()) == "胜利之星奖励" for r in menu["ocr"]) != 1
            or any(re.search("领取|打开宝箱|选择|购买|支付|确认放弃", "".join(r["text"].split()))
                   for r in menu["ocr"] + menu["buttons"] if "text" in r)
            or sum(prior._passive_chest_clock(r, "".join(r["text"].split())) for r in menu["ocr"]) != 1):
        raise REFUSED("无法证明只打开过免费菜单")
    originals = []
    directory = frame_directory(root/run)
    for view in (source, views[-1]):
        image = Path(view["frame"])
        if not image.is_file() or image.resolve() != image or image.parent != directory:
            raise REFUSED("首场原始画面缺失或重定向")
        originals.append(digest(image))
    return report, events, originals


def _unpaid_proof(root, run, reviewed, fingerprint):
    """The original unpaid first slot permits one explicit continuation only."""
    if (not run or not re.fullmatch(RUN, run)
            or read(root/"short-1.result.json") != dict(stage="short-1", passed=False, run=run)
            or read(root/"short-1.reserved.json") != slice_for("short-1")):
        raise REFUSED("未付费首场编号或原预占不符")
    _check_sample(root, reviewed, fingerprint)
    path, log = root/f"run-{run}.json", root/run/"events.jsonl"
    report, events, originals = _menu_evidence(root, run)
    summary = report["provenance"]["single_round"]
    if report["provenance"]["source_fingerprint_sha256"] == fingerprint:
        raise REFUSED("需先修复菜单识别")
    readonly = root/f"readonly-{reviewed}"
    frames = [json.loads(line) for line in (readonly/"events.jsonl").read_bytes().splitlines()]
    if ([e["kind"] for e in frames] != ["session_connected", "observation", "observation"]
            or frames[0]["client_version"] != events[0]["client_version"]
            or frames[0]["time"] <= events[-1]["time"] or any(e["run"] != readonly.name for e in frames)
            or any(e["scene"] != "village" or e["observations"]["village_type"] != "home"
                   or e["frame"] != str(readonly/f"frames/{i:05}-readonly.png")
                   or e["observations"]["resources"] != summary["initial"]
                   for i, e in enumerate(frames[1:], 1))):
        raise REFUSED("需用修复版重新只读核对主村和全部库存，差额必须为零")
    return dict(unpaid=run, reviewed=reviewed, source=fingerprint, report=digest(path), events=digest(log),
                originals=originals, home=digest(readonly/"events.jsonl"), retained_cny=slice_for("short-1")["cny"])


def _validated_call(records, metrics):
    """Check the transport ticket independently of the last deployment receipt."""
    if len(records) != 1:
        raise REFUSED("侦察调用次数不符")
    call = records[0]
    if (call["kind"] != "battle" or call["outcome"] != "ok" or call["phase"] != "validated"
            or call["http_status"] != 200 or call["transport_started"] is not True
            or call["battle_id"] != metrics["battle_id"] or Decimal(str(call["reserved_cny"])) != RESERVE_CNY
            or not 0 <= call["prepared_ms"] <= call["elapsed_ms"] < call["window_ms"]):
        raise REFUSED("选边调用凭据核验失败")
    return call


def _scout_call(records, deploy, metrics, *, offensive_actions=0):
    """Check the response even if a local veto prevented consuming the advice."""
    _validated_call(records, metrics)
    if (not 0 < deploy["decision_window_sec"] <= 25
            or deploy["strategy"] != "edrag_hybrid" or deploy["offensive_actions"] != offensive_actions
            or deploy["spells_used"] or deploy["hero_abilities"] or deploy["siege_deployed"]):
        raise REFUSED("选边调用或投放次数核验失败")


def _unused_amount_response(call, deploy, metrics):
    """Account for a discarded final reply. It cannot supply a decision or a pass."""
    if metrics["deployment_error"] != AMOUNT_DISPUTE or metrics["search_count"] != 2:
        raise REFUSED("侦察资源争议与未采纳回包不符")
    _discarded_reply(call, deploy, metrics)


def _discarded_reply(call, deploy, metrics):
    """Check a fully received but unusable reply. Never interpret it as a skip."""
    _unconsumed_reply(call, deploy, metrics, validated=False)


def _unconsumed_reply(call, deploy, metrics, *, validated):
    """A local veto during zoom can precede polling an already validated ticket."""
    from .deepseek_protocol import RULE_VERSION, SCOUT_REJECTIONS

    count = metrics["search_count"]
    direct = metrics["deployment_error"] == BAD_REPLY
    if validated:
        if (metrics["deployment_error"] != AMOUNT_DISPUTE or count != 1
                or len(deploy["evidence"]) != 3 or "zoom_probes" in deploy
                or "rejected_part" in call or "schema_rejection" in call):
            raise REFUSED("首搜缩放时中断的未采纳回包不符")
        _scout_call([call], deploy, metrics)
    if (type(count) is not int or count not in (1, 2)
            or "searches" in metrics and len(metrics["searches"]) != count
            or not direct and not validated and (metrics["deployment_error"] != AMOUNT_DISPUTE or count != 2)
            or direct and call.get("rejected_part") not in ("message", "schema")
            or "schema_rejection" in call and (call.get("rejected_part") != "schema"
                                               or call["schema_rejection"] not in SCOUT_REJECTIONS)
            or type(call["sequence"]) is not int or type(call["opponent"]) is not int
            or call["sequence"] != count-int(filtered_first(metrics))
            or call["opponent"] != 2-count or call["kind"] != "battle"
            or call["battle_id"] != metrics["battle_id"] or call["rules"] != RULE_VERSION
            or not validated and (call["outcome"] != "invalid response" or call["phase"] != "parse")
            or "rejected_part" in call and call["rejected_part"] not in {"message", "schema"}
            or call["http_status"] != 200 or call["transport_started"] is not True
            or Decimal(str(call["reserved_cny"])) != RESERVE_CNY
            or not all(type(call[k]) is int for k in ("prompt_tokens", "completion_tokens", "prepared_ms",
                                                       "first_body_ms", "elapsed_ms", "window_ms"))
            or not 0 < call["prompt_tokens"] <= 16384 or not 0 < call["completion_tokens"] <= 160
            or not 0 <= call["prepared_ms"] <= call["first_body_ms"] <= call["elapsed_ms"] < call["window_ms"]
            or not 0 <= deploy["request_sec"] < deploy["decision_window_sec"] <= 25
            or call["elapsed_ms"]/1000 + deploy["request_sec"] >= deploy["decision_window_sec"]
            or deploy["strategy"] != "edrag_hybrid" or deploy.get("retryable")
            or any(k in deploy for k in ("advice", "decision_sec", "minimum_zoom", "line", "direction",
                                         "opening_ready_sec", "boundary_candidates", "zoom_candidates"))
            or deploy["actions"] or deploy["completed"] is not False or deploy["verified"] is not False
            or any(deploy[k] != 0 for k in ("offensive_actions", "attempted_placements", "issued_placements",
                                            "deployed_units", "spells_used", "hero_abilities", "siege_deployed"))):
        raise REFUSED("未采纳的侦察回包、时限或投放情况不符")
    estimate = Decimal(2*call["prompt_tokens"] + 8*call["completion_tokens"]) / 1_000_000
    if not 0 < estimate == Decimal(str(call["estimated_cny"])) <= RESERVE_CNY:
        raise REFUSED("未采纳的侦察回包费用不符")


def _scout_selection(records, deploy, metrics, events):
    """Verify the one known pre-deployment sequence after a valid model response."""
    _scout_call(records, deploy, metrics)
    if (not 0 <= deploy["decision_sec"] < deploy["decision_window_sec"]
            or not deploy["advice"]["entry"] or not set(deploy["advice"]["entry"]) <= {"A", "B"}):
        raise REFUSED("选边建议未经核验")
    zoom = deploy["minimum_zoom"]
    frame = zoom["frame"]
    if (zoom != dict(verified=True, gesture_count=1, frame=frame)
            or deploy["zoom_probes"] != [dict(frame=frame, converged=True)]
            or not any(e["kind"] == "observation" and e["scene"] == "enemy_village"
                       and e["frame"] == frame for e in events)):
        raise REFUSED("缩放记录不符")
    return frame


def _first_card_receipt(root, run, deploy, controls, views, zoom):
    """Recheck one lost clock after the first tap, never credit the incomplete attack."""
    from types import SimpleNamespace
    from . import hybrid_battle as battle
    from .config import OCRConfig
    from .scene import SceneSnapshot
    from .vision import ScreenshotRecognizer

    selected, placement = controls[17:19]
    action, = deploy["actions"]
    if (len(deploy["evidence"]) != 5 or deploy["evidence"][2] != zoom
            or not battle._valid_line(deploy["direction"], deploy["line"])
            or deploy["direction"] not in deploy["advice"]["entry"]
            or deploy["direction"] not in deploy["boundary_candidates"]
            or deploy["first_input_remaining_sec"] <= 1.5
            or selected["unit"] != "electro_dragon" or selected["frame"] != placement["frame"]
            or placement["frame"] != deploy["evidence"][3] or placement["point"] != deploy["line"][0]
            or action["unit_id"] != "electro_dragon" or action["action"] != "deploy_troop" or action["source"] != "army"
            or action["before_count"] != 10 or action["before_frame"] != placement["frame"]
            or action["issued_points"] != [placement["point"]] or action["points"] != action["issued_points"]
            or action["attempted_placements"] != 1 or action["issued_placements"] != 1 or action["consumed"] != 0):
        raise REFUSED("首次投放位置或选卡记录不符")
    frames = []
    for name in deploy["evidence"][2:]:
        view, = [v for v in views if v["frame"] == name]
        image = Path(name)
        if image.parent != frame_directory(root/run) or image.resolve() != image or not image.is_file():
            raise REFUSED("首次投放原图缺失")
        frames.append(SceneSnapshot(view["scene"], view["confidence"], image, view["observations"]))
    base, before, after = frames
    hud = after.observations["battle"]
    end, = [v for v in views if v["frame"] == str(after.screenshot_path)]
    if ([f.scene for f in frames] != ["enemy_village", "enemy_village", "battle"]
            or not controls[20]["time"] <= end["time"] < controls[21]["time"]
            or hud["phase"] != "active" or hud["countdown_seconds"] <= 180
            or not 0 <= hud["countdown_evidence"]["confidence"] < .90):
        raise REFUSED("无法确认首批后的计时异常")
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    reader.battle_observer.remember(base)
    check = SimpleNamespace(recognizer=reader, client_version=reader.client_version)
    card = battle._roster(base)[0]
    for frame in (before, after):
        battle._same_opponent(base, frame, active=frame is after)
        battle._motion(base, frame)
        battle._clear_view(frame)
    options = battle.boundary_options(battle.image_at(before.screenshot_path), before.screenshot_path,
                                      deploy["advice"]["entry"], deploy.get("boundary_scan"))
    if (card["bbox"] != action["card_bbox"]
            or options.get(deploy["direction"]) != deploy["line"]):
        raise REFUSED("投放前地图或兵卡无法复核")
    battle._confirm_card(check, before, card, 10, selected=True)
    battle._confirm_card(check, after, card, 9, selected=True)
    return dict(before=digest(before.screenshot_path), after=digest(after.screenshot_path),
                before_count=10, after_count=9)


def _heading_receipt(root, run, deploy, controls, views):
    """Recompute a name OCR mismatch before advice or troop selection."""
    from . import hybrid_battle as battle
    from .combat import _candidate_identity
    from .scene import SceneSnapshot

    names = deploy["evidence"]
    if (len(names) != 3 or len(set(names)) != 3
            or any(k in deploy for k in ("advice", "decision_sec", "minimum_zoom", "zoom_probes"))):
        raise REFUSED("缩放阶段不符")
    frames, times = [], []
    for name in names:
        image = Path(name)
        matches = [v for v in views if v["frame"] == name]
        if (len(matches) != 1 or matches[0]["scene"] != "enemy_village"
                or image.parent != frame_directory(root/run) or image.resolve() != image or not image.is_file()):
            raise REFUSED("缺少原始侦察画面")
        row = matches[0]
        view = SceneSnapshot(row["scene"], row["confidence"], image, row["observations"])
        battle._clear_view(view)
        battle._roster(view)
        frames.append(view)
        times.append(row["time"])
    previous, scout, zoom = frames
    if (not times[0] < times[1] <= controls[10]["time"] <= controls[11]["time"] <= times[2] < controls[12]["time"]
            or _candidate_identity(previous) != _candidate_identity(scout)
            or not battle._motion(previous, scout, zoom=True)
            or not all(_candidate_identity(f)[1] for f in (scout, zoom))
            or _candidate_identity(scout)[1] == _candidate_identity(zoom)[1]):
        raise REFUSED("缩放前后身份争议不符")
    battle._same_opponent(scout, zoom)
    return dict(before=digest(scout.screenshot_path), after=digest(zoom.screenshot_path))


def _home_only(root, step, run, report):
    """Prove the device guard stopped at home before *any* input, search or request."""
    from .scene import SceneSnapshot
    path = root/f"run-{run}.json"
    log = root/run/"events.jsonl"
    folder = root/f"review-{run}"
    summary_path = folder/"summary.json"
    audit = read(summary_path)
    proof = report["provenance"]
    summary = proof["single_round"]
    launch, trial = report["task_results"]
    metrics = trial["metrics"]
    initial = summary["initial"]
    if (report["run_id"] != run or report["events_path"] != str(log)
            or report["mode"] != "live" or report["profile"] != "daily"
            or report["failures"] != 1 or report["battles_completed"] != 0 or report["goals_completed"] != 0
            or proof["errors"] or proof["hybrid_ai"]["records"] != []
            or not re.fullmatch("[a-f0-9]{64}", proof["source_fingerprint_sha256"])
            or summary["core_complete"] is not False or summary["completed"] != ["launch"]
            or summary["recovery_stats"]["requests"] != 0 or summary["final"] is not None or summary["net"] is not None
            or (launch["task"], launch["status"]) != ("launch", "succeeded")
            or (trial["task"], trial["status"], trial["reason"]) != ("trial", "failed", "游戏进程或前台显示绑定变化")
            or metrics["strategy"] != step["strategy"] or metrics["receipt_kind"] != "battle"
            or metrics["resources_before"] != initial or metrics["searches"] != []
            or metrics["deployment"] is not None or metrics["settlement_observed"] is not None
            or metrics["inventory_reconciled"] is not False or metrics["preflight_rejections"]
            or any(metrics[k] != 0 for k in ("search_count", "search_cost_gold", "confirmed_search_cost_gold",
                                              "search_cost_elixir", "search_cost_dark_elixir"))
            or audit["run"] != run or audit["report_sha256"] != digest(path) or audit["events_sha256"] != digest(log)
            or audit["returned_inputs"] or audit["unknown_inputs"] or audit["unpaired"] or audit["calls"]
            or (folder/"single-pending.json").exists() or (folder/"receipt.json").exists()):
        raise REFUSED("未核清主村停止前的零操作和零费用")
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    kinds = ["session_connected", "observation", "observation", "single_checkpoint", "task_result"]
    kinds += ["observation"]*4 + ["single_checkpoint", "observation", "acceptance_stop", "task_result"]
    connected = events[0]
    if ([e["kind"] for e in events] != kinds or any(e["run"] != run for e in events)
            or any(a["time"] > b["time"] for a, b in zip(events, events[1:]))
            or connected["transport"] != "mumu_native" or connected["client_version"] != "19.32.21"
            or connected["launch_issued"] or connected["launch_requested"] or connected["reused_foreground"]
            or (events[3]["task"], events[3]["state"], events[3]["balances"]) != ("launch", "confirmed", initial)
            or (events[9]["task"], events[9]["state"], events[9]["completed"]) != ("battle", "started", ["launch"])
            or events[-2]["reason"] != trial["reason"]):
        raise REFUSED("主村停止事件不完整")
    ref = reference_home()
    images = []
    for i, e in enumerate((v for v in events if v["kind"] == "observation"), 1):
        p = Path(e["frame"])
        info = e["observations"]
        snap = SceneSnapshot(e["scene"], e["confidence"], p, info)
        if (p.parent != frame_directory(root/run) or p.resolve() != p or not p.name.startswith(f"{i:05}-")
                or snap.scene != "village" or info.get("village_type") != "home" or inventory(snap) != initial
                or any(info.get(k) for k in ("repeated_pixels", "account_in_use", "battle_reward",
                                             "battle_reward_claim", "event_panel", "surrender_dialog"))):
            raise REFUSED("主村停止画面或库存不符")
        account(snap, ref)
        images.append(digest(p))
    if len(set(images)) != 7:
        raise REFUSED("主村停止画面重复")
    return dict(failed=run, source=proof["source_fingerprint_sha256"], receipt=digest(summary_path),
                ended=events[-1]["time"], searches=0, gold=0, retained_cny=step["cny"], home_only=images,
                display=[connected["logical_display_id"], connected["physical_display_id"]])


def _network_dialog(frame):
    """Identify a server/network interruption only. This check never reconnects."""
    from .errors import FlowError
    from .recovery import _require_retry
    info = frame.observations
    rows = info["ocr"]
    def unique(pattern, bounds):
        left, top, right, bottom = bounds
        return sum(1 for r in rows if .95 <= r["confidence"] <= 1 and re.fullmatch(
            pattern, "".join(r["text"].split())) and left <= r["bbox"][0] < r["bbox"][2] <= right
            and top <= r["bbox"][1] < r["bbox"][3] <= bottom) == 1
    if (frame.scene != "disconnected" or not .9 <= frame.confidence <= 1 or len(info["buttons"]) != 1
            or not unique("连接中断|连接断开", (300, 270, 475, 330))
            or not unique(r"(?=.{12,36}$)(?=.*服务器)(?=.*网络)(?=.*连接).+", (300, 330, 980, 390))
            or not unique("重试", (300, 390, 495, 460))
            or any(info.get(k) is not None for k in ("account_in_use", "battle_reward", "battle_reward_claim",
                                                       "event_panel", "event_reward_track", "surrender_dialog"))
            or re.search("设备|登[录陆]|[账帐]号|账户|验证|安全|维护|更新|异地|其他|另一|有人|正在|支付|购买|领取|放弃|封禁",
                         "".join("".join(r["text"].split()) for r in rows))):
        raise REFUSED("不能确认普通网络中断")
    try:
        _require_retry(frame)
    except FlowError as exc:
        raise REFUSED("未核实唯一的网络重试按钮") from exc


def _network_evidence(root, run, report, events, views, control):
    """Prove two free menu transitions and a disconnect before the training attack."""
    from .scene import SceneSnapshot
    from .scout_review import Evidence
    tap = ["tap", "input_prepared", "input_returned"]
    homes, menus, army = (sum(v["scene"] == name for v in views) for name in ("village", "search", "training"))
    expected = ["session_connected", "village", "village", "single_checkpoint", "task_result",
                *(["village"]*4), "single_checkpoint", "village", *tap, *(["village"]*(homes-7)),
                "search", *tap, *(["search"]*(menus-1)), *(["training"]*army),
                "disconnected", "acceptance_stop", "task_result"]
    if (homes not in (7, 8) or menus not in (1, 2) or army not in (1, 2)
            or [e["kind"] for e in control] != ["session_connected", "single_checkpoint", "task_result",
                                               "single_checkpoint", *tap, *tap, "acceptance_stop", "task_result"]
            or [e["scene"] if e["kind"] == "observation" else e["kind"] for e in events] != expected
            or any(not .8 <= v["confidence"] <= 1 or v["observations"].get("repeated_pixels") for v in views)
            or [control[i]["frame"] for i in (4, 7)] != [views[i]["frame"] for i in (6, homes)]
            or (control[1]["task"], control[1]["state"]) != ("launch", "confirmed")
            or (control[3]["task"], control[3]["state"], control[3]["completed"]) != ("battle", "started", ["launch"])
            or control[1]["balances"] != report["provenance"]["single_round"]["initial"]):
        raise REFUSED("无法核清免费确认页的操作顺序")
    directory = frame_directory(root/run)
    audit = Evidence(directory, views, control[4:-2])
    audit.tap("village", "attack")
    audit.tap("search", "find_match_regular")
    x, y = control[4]["point"]
    u, v = control[7]["point"]
    if audit.controls or not (42 <= x <= 122 and 585 <= y <= 676 and 120 <= u <= 270 and 460 <= v <= 575):
        raise REFUSED("免费菜单点击位置不符")
    for row in views[homes:-1]:
        info = row["observations"]
        names = sorted(b["name"] for b in info["buttons"])
        if row["scene"] == "search":
            if (info["mode"] != "regular" or info["search_cost_gold"] != PRICE
                    or names != ["edit_army", "find_match_regular"]):
                raise REFUSED("普通搜索菜单或单价不符")
        elif names != ["attack"] or info["army"]["troops"]["capacity"] != 352:
            raise REFUSED("未核实配兵确认页")
        if any(info.get(k) is not None for k in ("battle_reward", "battle_reward_claim", "event_panel",
                                                  "account_in_use", "surrender_dialog", "star_bonus")):
            raise REFUSED("免费页面存在其他弹窗")
    end = views[-1]
    _network_dialog(SceneSnapshot(end["scene"], end["confidence"], Path(end["frame"]), end["observations"]))
    verify_frames(root/run, events)
    hashes = [digest(Path(row["frame"])) for row in views]
    if len(set(hashes)) != len(views):
        raise REFUSED("免费页面缺少独立原图")
    return hashes


def _menu_only(root, step, run):
    """Reconcile a later menu stop without reusing the initial continuation."""
    from .scene import SceneSnapshot

    report, events, views, control = _unpaid_menu_log(root, run)
    network = views[-1]["scene"] == "disconnected"
    if network:
        originals = _network_evidence(root, run, report, events, views, control)
    else:
        _, _, originals = _menu_evidence(root, run, log=(report, events, views, control))
    proof = report["provenance"]
    initial = proof["single_round"]["initial"]
    folder = root/f"review-{run}"
    path = folder/"summary.json"
    review = read(path)
    connection = events[0]
    if (review["run"] != run or review["report_sha256"] != digest(root/f"run-{run}.json")
            or review["events_sha256"] != digest(root/run/"events.jsonl")
            or review["returned_inputs"] != ([1, 2] if network else [1])
            or review["unknown_inputs"] or review["unpaired"] or review["calls"]
            or (folder/"single-pending.json").exists() or (folder/"receipt.json").exists()
            or proof["single_round"]["recovery_stats"]["requests"] != 0
            or connection["launch_requested"] or connection["launch_issued"] or connection["reused_foreground"]
            or len(views) < 3 or len(set(originals)) != (len(views) if network else 2)):
        raise REFUSED("免费菜单中断的复核凭据不符")
    verify_frames(root/run, events)
    ref = reference_home()
    for v in (view for view in views if view["scene"] == "village"):
        snap = SceneSnapshot(v["scene"], v["confidence"], Path(v["frame"]), v["observations"])
        if (snap.observations.get("village_type") != "home" or inventory(snap) != initial
                or any(snap.observations.get(k) for k in ("account_in_use", "battle_reward", "event_panel",
                                                           "surrender_dialog", "battle_reward_claim"))):
            raise REFUSED("菜单前主村库存或画面不符")
        account(snap, ref)
    if network:
        return dict(failed=run, source=proof["source_fingerprint_sha256"], receipt=digest(path),
                    ended=events[-1]["time"], searches=0, gold=0, retained_cny=step["cny"], network_only=originals,
                    display=[connection["logical_display_id"], connection["physical_display_id"]])
    menu = views[-1]["observations"]
    row, = [r for r in menu["ocr"] if prior._passive_chest_clock(r, "".join(r["text"].split()))]
    stars, = [r for r in menu["ocr"] if "".join(r["text"].split()) == "胜利之星奖励"]
    box = stars.get("bbox")
    if ("分钟" not in row["text"] or "秒" not in row["text"] or menu.get("star_bonus") is not None
            or not isinstance(box, list) or len(box) != 4 or not all(type(v) in (int, float) for v in box)
            or not (210 <= box[0] < box[2] <= 370 and 635 <= box[1] < box[3] <= 700)
            or any("奖励" in r["text"] and r is not stars and not r["text"].startswith("下次奖励倒计时")
                   for r in menu["ocr"])
            or any(re.search("领|宝箱|点击|选择|购买|支付|确认放弃|已收到|已获得", "".join(r.get("text", "").split()))
                   for r in menu["ocr"] + menu["buttons"] if r is not row)):
        raise REFUSED("免费菜单不能排除可操作的奖励")
    return dict(failed=run, source=proof["source_fingerprint_sha256"], receipt=digest(path),
                ended=events[-1]["time"], searches=0, gold=0, retained_cny=step["cny"], menu_only=originals,
                display=[connection["logical_display_id"], connection["physical_display_id"]])


def verify_scout_return(metrics, summary):
    """An exit straight to HOME has no settlement. Only accept the exact search debit."""
    if (metrics.get("early_exit") or {}).get("scene") != "village":
        verify_ledger(metrics, summary)
        return False
    start, end = summary["initial"], summary["final"]
    count = metrics["search_count"]
    deploy = metrics["deployment"]
    if (not metrics.get("deployment_error") or metrics.get("deployment_recovery_error")
            or type(count) is not int or count not in (1, 2)
            or metrics["search_cost_gold"] != count*PRICE or metrics["confirmed_search_cost_gold"] != count*PRICE
            or metrics.get("rounds_completed", 0) != 0 or metrics["inventory_reconciled"] is not True
            or metrics["returned_home"] is not True or metrics.get("battle_reward") or metrics.get("star_bonus")
            or metrics.get("settlement_reads") or any(metrics.get(k) is not None for k in (
                "settlement_observed", "stars", "percentage", "victory"))
            or deploy["actions"] or deploy["completed"] is not False or any(
                type(deploy[k]) is not int or deploy[k] != 0 for k in (
                    "attempted_placements", "issued_placements", "deployed_units", "offensive_actions"))
            or set(start) != {"gold", "elixir", "dark_elixir", "gems"}
            or any(type(v) is not int or v < 0 for row in (start, end) for v in row.values())
            or end != dict(start, gold=start["gold"]-count*PRICE)
            or metrics["resources_before"] != start or metrics["resources_after"] != end
            or metrics["inventory_delta"] != summary["net"]
            or summary["net"] != {k: end[k]-v for k, v in start.items()}):
        raise REFUSED("提前结束后的搜敌扣费或主村读数不符")
    return True


def _failed_scout(root, step, run):
    """Reconcile a known early interruption without granting a pass."""
    if not re.fullmatch(RUN, run) or step["games"] or step["strategy"] != "edrag_hybrid":
        raise REFUSED("不支持该失败类型或阶段")
    path = root/f"run-{run}.json"
    log = root/run/"events.jsonl"
    folder = root/f"review-{run}"
    receipt, pending = folder/"receipt.json", folder/"single-pending.json"
    report = read(path)
    from . import league_menu
    if str(report["task_results"][-1]["reason"]).startswith(league_menu.TIMEOUT):
        return league_menu.archived(root, step, run)
    if report["task_results"][-1]["reason"] == "游戏进程或前台显示绑定变化":
        return _home_only(root, step, run, report)
    if report["task_results"][-1]["reason"] == "奖励、弹窗或异常画面，停止验收":
        if report["task_results"][-1]["task"] == "initialization":
            from .campaign_launch_stop import review as launch_review
            stage, failed, _ = launch_review(root, run)
            if step != slice_for(stage):
                raise REFUSED("启动时断线的复核阶段不符")
            return failed
        from .returned_ground import CHEST_KIND, archived
        if receipt.exists() and read(receipt).get("kind") == CHEST_KIND:
            from .home_welcome import after_defense
            return after_defense(root, archived(root, step, run))
        return _menu_only(root, step, run)
    review = read(receipt)
    if review.get("kind") == "interrupted_defense":
        from .defense_review import archived
        return archived(root, step, run)
    from .returned_ground import KINDS
    if review.get("kind") in KINDS:
        from .home_welcome import after_defense
        from .returned_ground import archived
        return after_defense(root, archived(root, step, run))
    proof = report["provenance"]
    summary = proof["single_round"]
    launch, trial = report["task_results"]
    metrics = trial["metrics"]
    deploy = metrics["deployment"]
    initial, final = summary["initial"], summary["final"]
    records = proof["hybrid_ai"]["records"]
    first_tap = trial["reason"] == "Active hybrid timer not verified"
    ground = trial["reason"] == GROUND_VETO
    support = ground and len(deploy["actions"]) == 5
    disputed = trial["reason"] == AMOUNT_DISPUTE
    zoom_dispute = disputed and "minimum_zoom" not in deploy
    heading = trial["reason"] == HEADER_CHANGED and "minimum_zoom" not in deploy
    sequence = zoom_dispute or trial["reason"] in (MISSING_CLOCK, NO_LINE, MODEL_SKIP, BAD_REPLY) or (
        trial["reason"] == HEADER_CHANGED and not heading)
    count = metrics["search_count"] if sequence or support else 1
    if type(count) is not int or count not in (1, 2):
        raise REFUSED("搜敌次数不符")
    charge = count * PRICE
    # Searches are charged even when the local resource screen bypassed inference.
    filtered = int(filtered_first(metrics))
    if filtered and count != 2:
        raise REFUSED("资源筛选与搜敌次数不符")
    calls = count-filtered
    attempts = 15 if support else 2 if ground else int(first_tap)
    direct = verify_scout_return(metrics, summary)
    if direct and (attempts or not sequence):
        raise REFUSED("直接回村缺少可复核的零投放侦察记录")
    if (report["run_id"] != run or report["events_path"] != str(log)
            or report["mode"] != "live" or report["profile"] != "daily"
            or report["failures"] != 1 or report["battles_completed"] != 0 or report["goals_completed"] != 0
            or proof["errors"] or not isinstance(records, list) or len(records) > count
            or not re.fullmatch("[a-f0-9]{64}", proof["source_fingerprint_sha256"])
            or summary["core_complete"] is not False or summary["completed"] != ["launch"]
            or launch["task"] != "launch" or launch["status"] != "succeeded"
            or (trial["task"], trial["status"]) != ("trial", "failed")
            or (not (attempts or disputed or heading or sequence) and trial["reason"] != "Scout identity changed")
            or ((attempts or disputed or heading or sequence) and len(records) != calls)
            or metrics["deployment_error"] != trial["reason"] or metrics["strategy"] != step["strategy"]
            or metrics["receipt_kind"] != "battle" or not direct and metrics["rounds_completed"] != 1
            or metrics["returned_home"] is not True or metrics["inventory_reconciled"] is not True
            or metrics["resources_before"] != initial or metrics["resources_after"] != final
            or not attempts and final != dict(initial, gold=initial["gold"]-charge)
            or metrics["search_count"] != count or [s["search_cost_gold"] for s in metrics["searches"]] != [PRICE]*count
            or metrics["search_cost_gold"] != charge or metrics["confirmed_search_cost_gold"] != charge
            or metrics.get("battle_reward") or metrics.get("star_bonus")
            or any(metrics[k] != 0 for k in ("search_cost_elixir", "search_cost_dark_elixir"))
            or not direct and (metrics["stars"] != 0 or not 0 <= metrics["percentage"] < 50
                               or not attempts and metrics["percentage"] != 0)
            or deploy["completed"] is not False or len(deploy["actions"]) != (5 if support else attempts)
            or deploy["deployed_units"] != (attempts if ground else 0)
            or any(deploy[k] != attempts for k in ("attempted_placements", "issued_placements"))):
        raise REFUSED("无法核实搜敌、投放次数及回村")
    home = review["home"]
    extra = {"first_card": review["first_card"]} if first_tap else {}
    if heading:
        extra["heading"] = review["heading"]
    if sequence:
        extra["scout_frames"] = review["scout_frames"]
    if ground:
        extra["ground_frames"] = review["ground_frames"]
    if (read(pending) != dict(run=run, action="battle")
            or review != dict(run=run, stage=step["stage"], passed=False, paid_searches=count,
                              game_gold=charge, gems_spent=0, deployments=attempts, calls=len(records), completed=False,
                              initial=initial, final=final, home=home, pending_sha256=digest(pending),
                              events_sha256=digest(log), report_sha256=digest(path), **extra)
            or len(home) != 2 or home[0]["sha256"] == home[1]["sha256"]):
        raise REFUSED("独立收支凭据或归档记录不符")
    for i, item in enumerate(home, 1):
        image = folder/item["file"]
        if (not re.fullmatch(rf"return-{i}-[0-9]+\.png", item["file"]) or image.resolve() != image
                or digest(image) != item["sha256"]):
            raise REFUSED("回村复核图不符")
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    verify_frames(root/run, events)
    taps = [e for e in events if e["kind"] == "tap"]
    views = [e for e in events if e["kind"] == "observation"]
    controls = [e for e in events if e["kind"] not in {
        "observation", "single_checkpoint", "task_result", "session_connected",
        "battle_candidate", "scout_camera_readiness"}]
    if (events[0]["kind"] != "session_connected" or events[0]["client_version"] != "19.32.21"
            or events[0]["transport"] != "mumu_native" or events[-1]["kind"] != "task_result"
            or any(e["run"] != run for e in events) or any(a["time"] > b["time"] for a, b in zip(events, events[1:]))
            or any(e["battle_id"] != metrics["battle_id"] for e in controls)
            or views[-1]["scene"] != "village" or views[-1]["observations"]["village_type"] != "home"
            or not any(v["scene"] == "enemy_village" for v in views)):
        raise REFUSED("侦察失败会话证据不符")
    result = dict(failed=run, source=proof["source_fingerprint_sha256"], receipt=digest(receipt),
                  ended=events[-1]["time"], searches=count, gold=charge, retained_cny=step["cny"])
    if ground:
        replay = support_sequence if support else ground_sequence
        for record in records:
            _scout_call([record], deploy, metrics, offensive_actions=attempts)
        if (any(r["sequence"] != i or type(r["opponent"]) is not int or r["opponent"] != 2-i
                for i, r in enumerate(records, 1))
                or review["ground_frames"] != replay(root, run, metrics, views, controls)):
            raise REFUSED("未核清已投放的批次与后续落点遮挡")
        return result
    if sequence:
        if filtered:
            check_filtered_events(metrics, events)
        invalid = trial["reason"] == BAD_REPLY
        discarded = invalid or zoom_dispute and records[-1]["outcome"] == "invalid response"
        unused = zoom_dispute and not discarded and "advice" not in deploy
        if discarded:
            _discarded_reply(records[-1], deploy, metrics)
        if unused:
            _unconsumed_reply(records[-1], deploy, metrics, validated=True)
        for record in records[:-1] if discarded or unused else records:
            _scout_call([record], deploy, metrics)
        if ([r["sequence"] for r in records] != list(range(1, calls+1))
                # The client records searches_left, including zero on the last scout.
                or any(type(r["sequence"]) is not int or type(r["opponent"]) is not int or r["opponent"] != 2-i-filtered
                       for i, r in enumerate(records, 1))
                or trial["reason"] != MODEL_SKIP and not (discarded or unused) and (
                    not 0 <= deploy["decision_sec"] < deploy["decision_window_sec"]
                    or not deploy["advice"]["entry"] or not set(deploy["advice"]["entry"]) <= {"A", "B"})
                or review["scout_frames"] != scout_sequence(root, run, metrics, views, controls)):
            raise REFUSED("选边、侦察或换对手凭据不符")
        if trial["reason"] == MODEL_SKIP and metrics.get("preflight_retry_error") != MISSING_CLOCK:
            return dict(result, skipped=True)
        if invalid:
            return dict(result, rejected_reply=True)
        if discarded:
            return dict(result, discarded_response=True)
        if unused:
            return dict(result, unused_response=True)
        return dict(result, no_lines=trial["reason"] == NO_LINE)
    kinds = ["tap", "input_prepared", "input_returned"]
    expected = kinds*2 + ["search_reserved"] + kinds
    buttons = [("village", "Recognized attack"), ("search", "Recognized find_match_regular"),
               ("training", "Recognized attack")]
    if heading:
        _scout_call(records, deploy, metrics)
        expected += ["input_prepared", "input_returned"]
    elif records:
        zoom_frame = _scout_selection(records, deploy, metrics, events)
        expected += ["input_prepared", "input_returned", "zoom_observed", "line_minimum_zoom"] + kinds
        buttons.append(("enemy_village", "Reveal hybrid troop boundary"))
    if first_tap:
        expected += ["selection_verified"] + kinds
        buttons.append(("enemy_village", "Place hybrid electro_dragon"))
    expected += kinds
    buttons.append(("settlement", "Recognized return_home"))
    if ([e["kind"] for e in controls] != expected or controls[6]["cost"] != PRICE
            or [(e["scene"], e["reason"].split(":")[0]) for e in taps] != buttons):
        raise REFUSED("侦察失败动作序列不符")
    if records:
        prepared, returned = controls[10:12]
        if (any((e["input_id"], e["operation"], e["point"]) != (4, "zoom_out", None)
                for e in (prepared, returned)) or returned["simulated"] is not False):
            raise REFUSED("缩放输入回执不符")
    if heading:
        if review["heading"] != _heading_receipt(root, run, deploy, controls, views):
            raise REFUSED("缩放前后的名称画面无法核清")
    elif records:
        observed, minimum = controls[12:14]
        if (observed["converged"] is not True or minimum["verified"] is not True
                or minimum["gesture_count"] != 1 or taps[3]["frame"] != zoom_frame
                or observed["frame"] != zoom_frame or minimum["frame"] != zoom_frame):
            raise REFUSED("缩放回执或选卡画面不符")
        source, = [v for v in views if v["frame"] == zoom_frame]
        troops = [s for s in source["observations"]["battle"]["slots"] if s["kind"] == "troop"]
        if ([(s["unit_id"], s["count"]) for s in troops] != list(ROSTER)
                or taps[3]["point"] != troops[0]["point"]):
            raise REFUSED("无法核实仅选中了第一张兵卡")
        if disputed:
            # Bind the failed comparison to the actual post-selection view.
            # This still requires a zero-placement ledger and a new build.
            from .combat import _unverified_scout_amount
            from .scene import SceneSnapshot
            frames = deploy.get("evidence")
            if not isinstance(frames, list) or len(frames) != 4 or frames[-2] != zoom_frame:
                raise REFUSED("选卡后的侦察画面序列不符")
            boundary = [v for v in views if v["frame"] == frames[-1]]
            if (len(boundary) != 1 or boundary[0]["scene"] != "enemy_village"
                    or not controls[16]["time"] <= boundary[0]["time"] < controls[17]["time"]
                    or not _unverified_scout_amount(SceneSnapshot(
                        boundary[0]["scene"], boundary[0]["confidence"], Path(frames[-1]), boundary[0]["observations"]))):
                raise REFUSED("选卡后的侦察资源争议缺少画面证据")
    pairs = [(e, controls[i+1], controls[i+2]) for i, e in enumerate(controls) if e["kind"] == "tap"]
    for index, (tap, prepared, returned) in enumerate(pairs, 1):
        i = index + int(bool(records) and index > 3)
        view, = [v for v in views if v["frame"] == tap["frame"]]
        if (view["scene"] != tap["scene"] or view["time"] > tap["time"] or returned["simulated"] is not False
                or len(tap["point"]) != 2 or any((e["operation"], e["input_id"], e["point"])
                    != ("tap", i, [2*n for n in tap["point"]]) for e in (prepared, returned))):
            raise REFUSED("点击和回执不符")
    if first_tap and review["first_card"] != _first_card_receipt(root, run, deploy, controls, views, zoom_frame):
        raise REFUSED("首次投放后兵数未核清")
    return result


def _replacement(root, step, run, reviewed, fingerprint):
    from .home_welcome import after_scout_reload
    failed = after_scout_reload(root, run, _failed_scout(root, step, run))
    _check_sample(root, reviewed, fingerprint)
    folder = root/f"readonly-{reviewed}"
    log = folder/"events.jsonl"
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    if (not re.fullmatch("[a-f0-9]{64}", fingerprint)
            or (failed["source"] == fingerprint and not (
                failed.get("no_lines") or failed.get("home_only") or failed.get("skipped")
                or failed.get("network_only") or failed.get("rejected_reply") or failed.get("launch_stop")
                or failed.get("league_stop")))
            or [e["kind"] for e in events] != ["session_connected", "observation", "observation"]
            or events[0]["time"] <= failed["ended"] or events[0]["client_version"] != "19.32.21"
            or events[0]["transport"] != "mumu_native" or any(e["run"] != folder.name for e in events)
            or any(v["scene"] != "village" or v["observations"]["village_type"] != "home"
                   or v["frame"] != str(folder/f"frames/{i:05}-readonly.png")
                   for i, v in enumerate(events[1:], 1))):
        raise REFUSED("需用修复版重新只读核对主村")
    if "defense_home" in failed or "closing_home" in failed:
        from .scene import SceneSnapshot
        if failed["display"] != [events[0]["logical_display_id"], str(events[0]["physical_display_id"])]:
            raise REFUSED("核账后主村显示不符")
        for view in events[1:]:
            frame = SceneSnapshot(view["scene"], view["confidence"], Path(view["frame"]), view["observations"])
            account(frame, reference_home())
            if inventory(frame) != failed.get("defense_home", failed.get("closing_home")):
                raise REFUSED("核账后主村库存不符")
    if failed.get("home_only") or failed.get("menu_only") or failed.get("network_only"):
        from .scene import SceneSnapshot
        before = read(root/f"run-{run}.json")["provenance"]["single_round"]["initial"]
        current = [SceneSnapshot(v["scene"], v["confidence"], Path(v["frame"]), v["observations"]) for v in events[1:]]
        if (failed["display"] != [events[0]["logical_display_id"], events[0]["physical_display_id"]]
                or any(not .8 <= frame.confidence <= 1 or inventory(frame) != before for frame in current)):
            raise REFUSED("停止后的新主村显示或库存不符")
    return dict(prior=failed, plan=step, reviewed=reviewed, source=fingerprint, home=digest(log),
                sample=digest(root/f"readonly-{reviewed}.json"))


@reuse_home_reference()
@history_resources()
def check_history(root, plan, reviewed, ai, fingerprint, old_cost, unpaid=None, replace_failed=None):
    """Replay every previous receipt. No stage may be recreated, skipped or refunded."""
    stage = plan["stage"]
    index = STEPS.index(stage)
    if (root/"active.lock").exists() or (root.parent/"single-pending.json").exists():
        raise REFUSED("验收中断或仍有未决操作")
    if replace_failed is not None and (unpaid is not None or not re.fullmatch(RUN, replace_failed)):
        raise REFUSED("补测编号或模式无效")
    stages = STEPS[:index + int(replace_failed is not None)]
    expected = set(stages)
    intent = root/"short-1.continuation.json"
    resumed = root/"short-1.continued.json"
    retained = Decimal(0)
    if unpaid is not None:
        if index != 0 or intent.exists() or resumed.exists():
            raise REFUSED("只允许人工复核后继续一次尚未搜敌的首场")
        evidence = _unpaid_proof(root, unpaid, reviewed, fingerprint)
        retained = Decimal(evidence["retained_cny"])
        expected = {"short-1"}
    elif intent.exists() or resumed.exists():
        if index == 0 and replace_failed is None:
            raise REFUSED("首场继续记录已存在，禁止重试")
        evidence = read(intent)
        if evidence != _unpaid_proof(root, evidence["unpaid"], evidence["reviewed"], evidence["source"]):
            raise REFUSED("未付费首场证据已变化")
        retained = Decimal(evidence["retained_cny"])
    for kind in ("reserved", "result"):
        if {p.name.split(".")[0] for p in root.glob(f"*.{kind}.json")} != expected:
            raise REFUSED("已预占、存在失败中断或阶段顺序不符")
    cost = old_cost + retained + Decimal(plan["cny"])
    previous = None
    current_done = False
    source = read(intent)["source"] if intent.exists() else None
    used = set()
    for key in stages:
        mark = read(root/f"{key}.reserved.json")
        step = slice_for(key, mark["games"])
        result = read(resumed if key == "short-1" and intent.exists() else root/f"{key}.result.json")
        if mark != step or key == stage and step != plan:
            raise REFUSED("阶段预占或补测计划不符")
        while result.get("passed") is False:
            failed = result.get("run")
            if (not failed or not re.fullmatch(RUN, failed) or failed in used
                    or result != dict(stage=key, passed=False, run=failed)):
                raise REFUSED("失败记录缺失或重复")
            claim = root/f"replacement-{failed}.json"
            if key == stage and failed == replace_failed:
                record = _replacement(root, step, failed, reviewed, fingerprint)
            else:
                record = read(claim)
                if record != _replacement(root, step, failed, record["reviewed"], record["source"]):
                    raise REFUSED("补测证据发生变化")
            if source is not None and record["prior"]["source"] != source:
                raise REFUSED("补测前源码不符")
            source = record["source"]
            cost += Decimal(step["cny"])
            if key == stage and failed == replace_failed:
                break
            used.add(failed)
            result = read(root/f"retested-{failed}.json")
        if key == stage:
            if result.get("passed") is not False or result.get("run") != replace_failed:
                raise REFUSED("仅可补测指定阶段最后一次已核清的失败")
            continue
        if (result.get("passed") is not True or source is not None and result["source"] != source
                or result != audit(root, step, result["run"])):
            raise REFUSED("前序凭据或版本不符")
        source = result["source"]
        previous = result["run"]
        cost += Decimal(step["cny"])
        current_done |= step["games"] == "current"
    if (source is not None and source != fingerprint
            or any({p.name for p in root.glob(f"{prefix}-*.json")} != {f"{prefix}-{run}.json" for run in used}
                   for prefix in ("replacement", "retested"))):
        raise REFUSED("前序版本不符，补测未完成或意外记录")
    if index == 0 and unpaid is None and replace_failed is None:
        _check_sample(root, reviewed, fingerprint)
    elif index and replace_failed is None and (not reviewed or previous != reviewed):
        raise REFUSED("需人工复核前一场并提交对应编号")
    if plan["games"] == "accept_one" and not current_done:
        raise REFUSED("需先完成并核清适合的已接挑战")
    if (not cost.is_finite() or old_cost != Decimal("0.80") or cost > min(Decimal("30"), Decimal(str(ai.max_cost_cny)))
            or plan["requests"] > ai.max_requests):
        raise REFUSED("累计预算不足")
    return cost


def _list_exit_target(frame, initial, *, provider=None):
    """Check the visible games row and all four balances without using the Open button."""
    from .clan_games_navigation import open_control, safe_event_list, _event_rows
    from .clan_games_scene import rows, exact, center, norm
    obs = frame.observations
    if (frame.scene != "unknown" or not obs.get("event_panel") or obs.get("repeated_pixels")
            or (obs.get("cloud_cover") or {}).get("obscured") or not safe_event_list(frame)
            or any(obs.get(k) for k in ("account_in_use", "battle_reward", "surrender_dialog", "star_bonus"))):
        raise REFUSED("活动列表未通过复核")
    for name, top in (("gold", 14), ("elixir", 64), ("dark_elixir", 114), ("gems", 164)):
        line = rows(frame, (1085, top, 1235, top+45))
        if type(initial[name]) is not int or initial[name] < 0:
            raise REFUSED("主村库存记录无效")
        # Compare only to the known balance. Do not parse or infer an amount from a dash.
        expected = {str(initial[name]), f"{initial[name]:,}"}
        if name == "elixir" and 1_000_000 <= initial[name] < 10_000_000:
            expected.add(f"{initial[name]:,}".replace(",", "-"))
        if name == "elixir" and provider is not None:
            # A grouped, dimmed line only nominates a native crop. Require its
            # independent confirmation on both fresh observations.
            area = [v for v in obs["ocr"] if v["bbox"][0] >= 1085 and 64 <= v["bbox"][1] < 109]
            if len(area) != 1:
                raise REFUSED("活动列表圣水读数不唯一")
            if "-" in area[0]["text"]:
                from .images import read_frame
                if (not 1_000_000 <= initial[name] < 10_000_000
                        or area[0]["text"] != f"{initial[name]:,}".replace(",", "-")
                        or not .90 <= area[0]["confidence"] <= 1
                        or not 1114 <= area[0]["bbox"][0] < area[0]["bbox"][2] <= 1223
                        or not 67 <= area[0]["bbox"][1] < area[0]["bbox"][3] <= 104):
                    raise REFUSED("活动列表圣水分组不符")
                image = read_frame(frame.screenshot_path)
                if image is None or image.shape != (1440, 2560, 3):
                    raise REFUSED("活动列表非原始分辨率")
                crop = provider.recognize_line_image(image[134:208, 2220:2446])
                if len(crop) != 1 or not .98 <= crop[0].confidence <= 1 or crop[0].text != str(initial[name]):
                    raise REFUSED("活动列表圣水独立复读不符")
                continue
        if len(line) != 1 or line[0][0] not in expected:
            raise REFUSED("活动列表库存未通过复核")
    # After just one swipe the heading can be at the bottom of the list.
    # This signature is only for Back. It is never a tap coordinate.
    low = exact(frame, "部落竞赛", (205, 598, 307, 640))
    if low:
        signature = _event_rows(frame)
        raid = [y for title, y in signature if title == "突袭周末"]
        top = [y for title, y in signature if title not in ("突袭周末", "部落竞赛") and 180 <= y <= 206]
        if (len(raid) != 1 or len(top) != 1 or not 205 <= raid[0]-top[0] <= 221
                or not 205 <= center(low)[1]-raid[0] <= 221
                or sum(norm(r["text"]) == "部落竞赛" for r in obs["ocr"]) != 1
                or any(r["bbox"][1] >= 598 and norm(r["text"]) == "打开" for r in obs["ocr"])):
            raise REFUSED("未核准底部竞赛标题")
        return "partial", top[0], raid[0], center(low)[1]
    return open_control(frame)


def _red_panel(frame):
    from .clan_games_scene import observed_board, red_counter
    from .clan_games_navigation import panel
    reading = observed_board(frame)
    counter = red_counter(frame)
    if (not reading or reading.page != "red_card" or not counter or not panel(frame)
            or reading.challenge or reading.cards or frame.observations.get("repeated_pixels")
            or (frame.observations.get("cloud_cover") or {}).get("obscured")):
        raise REFUSED("不能确认红框竞赛面板")
    return reading.signature(), counter, reading.remaining


def _board_detail_proof(root, run, listing=False, *, red=False):
    """Only the last, fully acknowledged read-only inspection can be closed."""
    from .clan_games_scene import observed_detail
    from .scene import SceneSnapshot
    if not re.fullmatch(RUN, run) or (root/"active.lock").exists() or (root.parent/"single-pending.json").exists():
        raise REFUSED("竞赛复核编号无效或存在未决操作")
    if any(p.name > f"run-{run}.json" for p in root.glob("run-*.json")):
        raise REFUSED("需要最后一轮竞赛读板的记录")
    report = read(root/f"run-{run}.json")
    path = root/run/"events.jsonl"
    launch, board = report["task_results"]
    proof = report["provenance"]
    if (report["run_id"] != run or report["events_path"] != str(path)
            or report["mode"] != "live" or report["failures"] != 1 or report["battles_completed"] != 0
            or proof["errors"] or proof["hybrid_ai"]["records"] != []
            or launch["task"] != "launch" or launch["status"] != "succeeded"
            or (board["task"], board["status"], board["metrics"]["games_mode"]) != ("board", "failed", "read_only")
            or (red and listing)
            or board["reason"] != ("Unconfirmed games transition: panel" if red else
                                   "Unconfirmed games transition: scroll" if listing else
                                   "Cannot act on a stale or unrecognized screenshot")):
        raise REFUSED("不能核实只读竞赛中断")
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    views = [e for e in events if e["kind"] == "observation"]
    actions = [e for e in events if e["kind"] not in {
        "session_connected", "task_result", "single_checkpoint", "observation",
        "games_timer_verified", "games_counters_verified"}]
    taps = ["Open event list"] if listing else [
        "Open event list", "View Clan Games", "Inspect active Clan Games progress"]
    expected = (["tap", "swipe_event_list", "swipe_event_list"] if listing else
                ["tap"]+["swipe_event_list"]*(len(actions)//3-3)+["tap"]*2)
    partial = listing and len(actions) == 6
    if partial:
        expected = ["tap", "swipe_event_list"]
    if red:
        taps = ["Open event list", "View Clan Games"]
        expected = ["tap", "swipe_event_list", "swipe_event_list", "tap"]
    if (events[0]["kind"] != "session_connected" or events[0]["client_version"] != "19.32.21"
            or events[0]["transport"] != "mumu_native" or any(e["run"] != run for e in events)
            or any(a["time"] > b["time"] for a, b in zip(events, events[1:]))
            or [e["reason"] for e in actions if e["kind"] == "tap"] != taps
            or [e["kind"] for e in actions[::3]] != expected
            or len(actions) % 3 or not (partial or 9 <= len(actions) <= 21) or views[0]["scene"] != "village"
            or views[-2]["time"] < actions[-1]["time"]):
        raise REFUSED("竞赛读板动作不符")
    for i in range(0, len(actions), 3):
        intent, prepared, returned = actions[i:i+3]
        op = "tap" if intent["kind"] == "tap" else "swipe"
        if (prepared["kind"] != "input_prepared" or returned["kind"] != "input_returned"
                or any((e["input_id"], e["operation"]) != (1+i//3, op) for e in (prepared, returned))
                or prepared["point"] != returned["point"] or returned["simulated"] is not False
                or op == "tap" and returned["point"] != [2*v for v in intent["point"]]):
            raise REFUSED("竞赛输入回执缺失")
    def frame(view):
        image = Path(view["frame"])
        if image.parent != root/run/"frames" or image.resolve() != image or not image.is_file():
            raise REFUSED("竞赛复核画面缺失")
        return SceneSnapshot(view["scene"], view["confidence"], image, view["observations"])

    account(frame(views[0]), reference_home())
    if listing or red:
        from .clan_games_navigation import safe_event_list, open_control
        initial = proof["single_round"]["initial"]
        expected_views = 12 if red else 8 if partial else 9
        swipe_end = 5 if partial else 6
        if (report["profile"] != "daily" or board["metrics"].get("pending") or len(views) != expected_views
                or actions[0]["point"] != [314, 674] or actions[0]["scene"] != "village"
                or inventory(frame(views[3])) != initial or events[-1]["kind"] != "task_result"
                or any(action["frame"] != v["frame"] or v["time"] > action["time"]
                       for action, v in zip(actions[::3], views[3:swipe_end]))
                or any(a["start"] != [390, 526] or a["end"] != [390, 246] or a["duration_ms"] != 800
                       for a in actions[3:9:3])
                or not all(safe_event_list(frame(v)) for v in views[4:swipe_end])):
            raise REFUSED("活动列表的只读操作记录不符")
        account(frame(views[3]), reference_home())
        if red:
            tap = actions[9]
            if (tap["scene"] != "goal_panel" or tap["frame"] != views[8]["frame"]
                    or not views[8]["time"] <= tap["time"] <= actions[-1]["time"] <= views[9]["time"]
                    or not all(safe_event_list(frame(v)) for v in views[6:9])
                    or not all(list(open_control(frame(v))) == tap["point"] for v in views[7:9])
                    or len({v["frame"] for v in views}) != len(views)):
                raise REFUSED("竞赛面板缺少原始只读导航")
            panels = [_red_panel(frame(v)) for v in views[-3:]]
            if any(a[:2] != b[:2] or not 0 <= a[2]-b[2] <= 60 for a, b in zip(panels, panels[1:])):
                raise REFUSED("竞赛红框读数不一致")
            return panels[-1], events[0], initial
        before, latest = [_list_exit_target(frame(v), initial) for v in views[-2:]]
        if before != latest or partial != (latest[0] == "partial"):
            raise REFUSED("活动列表尚未停稳")
        return latest, events[0], initial
    before, latest = [observed_detail(frame(v)) for v in views[-2:]]
    if (not before or not latest or before != dict(latest, countdown=before["countdown"])
            or not 0 <= before["countdown"]-latest["countdown"] <= 60
            or not all((e["observations"].get("cloud_cover") or {}).get("obscured") for e in views[-2:])):
        raise REFUSED("上次未能确认挑战详情")
    return latest, events[0], proof["single_round"]["initial"]


def close_board_detail(config, run, listing=False, *, red=False):
    """Reobserve an interrupted board. Only verified Back actions are available."""
    from .clan_games_navigation import Navigator, home
    from .clan_games_scene import observed_detail
    root = directory()
    with live_guard(config):
        last, connection, initial = (_board_detail_proof(root, run, listing, red=True) if red
                                     else _board_detail_proof(root, run, listing))
        directory_name = f"exit-{run}"
        folder = root/directory_name
        folder.mkdir(exist_ok=False)
        session = TrialRunner(config)._connect(config, None, None, folder)
        try:
            target = session.reader.binding[0]
            if ((target.logical_id, str(target.physical_id))
                    != (connection["logical_display_id"], str(connection["physical_display_id"]))):
                raise REFUSED("竞赛显示已变化")
            nav = Navigator(session, None, [])
            if red:
                first = _red_panel(nav.observe("panel-resume"))
                fresh = nav.observe("panel-resume-confirm")
                current = _red_panel(fresh)
                if (not last[:2] == first[:2] == current[:2] or not last[2] >= first[2] >= current[2] > 0
                        or first[2]-current[2] > 60 or session.action_count or session._uncertain_input):
                    raise REFUSED("红框竞赛面板已变化")
                session.pending.check()
                nav.close(fresh)
                after = session.last_snapshot
                if not home(after) or inventory(after) != initial:
                    raise REFUSED("退出面板后主村库存不符")
                account(after, reference_home())
                return dict(passed=True, run=directory_name, stage="close-panel", returned_home=True)
            if listing:
                first = nav.observe("list-resume")
                fresh = nav.observe("list-resume-confirm")
                provider = getattr(getattr(session, "recognizer", None), "provider", None)
                if (any(_list_exit_target(v, initial, provider=provider) != last for v in (first, fresh))
                        or session.action_count or getattr(session, "_uncertain_input", False)):
                    raise REFUSED("当前活动列表与上次不符")
                session.pending.check()
                session.back(nav.anchored(fresh), reason="Close event list")
                time.sleep(.65)
                after = nav.wait("after-list", home)
                if not home(after) or inventory(after) != initial:
                    raise REFUSED("退出列表后主村库存不符")
                return dict(passed=True, run=directory_name, stage="close-list", returned_home=True)
            first = observed_detail(nav.observe("resume"))
            fresh = nav.observe("resume-confirm")
            detail = observed_detail(fresh)
            if (not detail or not first or first != dict(detail, countdown=first["countdown"])
                    or last != dict(first, countdown=last["countdown"])
                    or not last["countdown"] >= first["countdown"] >= detail["countdown"] > 0
                    or first["countdown"]-detail["countdown"] > 60 or session.action_count
                    or fresh.observations.get("repeated_pixels") or getattr(session, "_uncertain_input", False)):
                raise REFUSED("当前竞赛详情不符")
            session.pending.check()
            after = nav.return_from_detail(fresh)
            if not home(after) or inventory(after) != initial:
                raise REFUSED("竞赛退出后主村库存不符")
            return dict(passed=True, run=directory_name, stage="close-detail", returned_home=True)
        finally:
            session.close()


def readonly(config, fingerprint):
    from .hybrid_samples_capture import _check_home
    root = directory()
    run = uuid4().hex
    with live_guard(config):
        if (root/"active.lock").exists():
            raise REFUSED("验收中断，需先复核")
        started = time.monotonic()
        session = TrialRunner(config)._connect(config, None, None, root/f"readonly-{run}")
        try:
            details = read_samples(session, root, run, _check_home)
        finally:
            session.close()
        prior._save(root/f"sample-{run}.json", dict(version="19.32.21", samples=details,
                                                   elapsed_ms=round((time.monotonic()-started)*1000)))
        result = dict(run=run, passed=True, source=fingerprint, evidence=digest(root/f"sample-{run}.json"))
        prior._save(root/f"readonly-{run}.json", result)
        return result


def read_samples(session, root, run, check_home):
    reader = session.reader
    reference = reference_home().read_bytes()
    details = []
    samples = []
    for i in range(2):
        start = time.monotonic()
        stamp, data = reader.read()
        check_home(reference, data)
        path = root/f"readonly-{run}-{i}.png"
        with path.open("xb") as stream:
            stream.write(data)
        adb_frame = session.recognizer.recognize(path)
        session.check_device()
        native = session.observe("readonly")
        session.check_device()
        if (native.scene != "village" or adb_frame.scene != "village"
                or native.observations.get("repeated_pixels") or native.observations.get("village_type") != "home"
                or inventory(native) != inventory(adb_frame) or session.action_count != 0):
            raise REFUSED("原生采集与指定显示画面不符")
        samples.append((stamp, hashlib.sha256(data).digest(), inventory(native)))
        details.append(dict(at=stamp, adb=digest(path), native=digest(native.screenshot_path),
                            elapsed_ms=round((time.monotonic()-start)*1000)))
    if samples[0][0] >= samples[1][0] or samples[0][1] == samples[1][1] or samples[0][2] != samples[1][2]:
        raise REFUSED("两帧采集时间、画面变化或库存不符")
    return details


def _project_capture(config, free):
    # A native uncompressed 2560x1440 PNG takes about 10.6 MiB. Keep the
    # configured encoding on small volumes and in byte-limited sessions.
    if free < 2*1024**3 or config.vision_agent.enabled:
        return config
    return replace(config, runtime=replace(config.runtime, png_compression_level=0))


def run(stage, path, *, live=False, reviewed=None, games="", allow_scout=False, allow_games=False,
        check_ledger=False, unpaid=None, replace_failed=None, close_detail=None, close_list=None,
        close_panel=None, project_frames=False):
    from .daily import validate_routine_files
    from .clan_games_scene import Profile
    root = directory()
    if close_panel is not None:
        if close_list is not None or close_detail is not None:
            raise REFUSED("只允许一种退出操作")
        close_detail = close_panel
    if close_list is not None:
        if close_detail is not None:
            raise REFUSED("退出列表和详情不能同时执行")
        close_detail = close_list
    if project_frames and stage not in STEPS:
        raise REFUSED("外置本机截图目录仅用于独立战斗")
    if close_detail is not None and (stage != "board" or not (live or check_ledger)):
        raise REFUSED("仅允许核账或从上次只读详情退回")
    if replace_failed is not None and (unpaid is not None or stage not in STEPS or not (live or check_ledger)):
        raise REFUSED("补测只允许对指定失败阶段单独核账或实机")
    if unpaid is not None and (stage != "short-1" or not (live or check_ledger)):
        raise REFUSED("未付费首场继续只用于该阶段的核账或实机")
    if check_ledger and live:
        raise REFUSED("台账预检不可与实机同时使用")
    if stage == "league-return":
        from . import league_menu
        if games or allow_scout or allow_games:
            raise REFUSED("联赛说明页退出不可附带其他操作")
        return league_menu.run(path, reviewed, live=live, check_ledger=check_ledger)
    if stage == "scout-return":
        from . import scout_return
        if games or allow_scout or allow_games:
            raise REFUSED("侦察中断回村不可附带其他操作")
        return scout_return.run(path, reviewed, live=live, check_ledger=check_ledger)
    if stage in ("ground-reconcile", "scout-reconcile", "chest-reconcile"):
        from . import returned_ground
        if games or allow_scout or allow_games:
            raise REFUSED("中断复核不可附带其他操作")
        return returned_ground.run(path, reviewed, live=live, check_ledger=check_ledger, stage=stage)
    if stage == "home-welcome":
        from . import home_welcome
        if games or allow_scout or allow_games:
            raise REFUSED("离线摘要复核不可附带其他操作")
        return home_welcome.run(path, reviewed, live=live, check_ledger=check_ledger)
    if stage in ("home-idle", "list-idle"):
        from . import campaign_home_idle
        if games or allow_scout or allow_games:
            raise REFUSED("闲置重连不可附带其他操作")
        return campaign_home_idle.run(path, reviewed, live=live, check_ledger=check_ledger, stage=stage)
    if stage == "recover-idle" or stage.startswith(("chest-", "defense-")):
        from . import campaign_recovery
        if games or allow_scout or allow_games:
            raise REFUSED("未决战斗恢复禁止附带其他任务")
        return campaign_recovery.run(path, reviewed, live=live, check_ledger=check_ledger, stage=stage)
    if stage in ("readonly", "board"):
        if games or reviewed or allow_scout or allow_games:
            raise REFUSED("只读阶段不接受战斗或外发参数")
        config, _ = prior._config(path, "board", live=live, allow_redacted=False)
        config = replace(config, runtime=replace(config.runtime, report_dir=root, screenshot_dir=root/"frames"))
        plan = dict(stage=stage, battles=0, searches=0, gold=0, requests=0, cny="0.00")
    else:
        config, ai = prepare(path, stage, games, live)
        plan = slice_for(stage, games)
    validate_routine_files(config, config.routine)
    check = offline(config)
    if project_frames:
        check["project_frames_free_bytes"] = preflight_frames()
        config = _project_capture(config, check["project_frames_free_bytes"])
        check["project_png_compression"] = config.runtime.png_compression_level
    fingerprint = check["fingerprint"]
    if not live:
        if stage in STEPS:
            if plan["strategy"] == "edrag_hybrid" and not ai.battle_enabled:
                check["blockers"].append("主配置未启用混合战斗")
            if games and not ai.activity_enabled:
                check["blockers"].append("主配置未启用竞赛分析")
            if load_config(path).runtime.dry_run:
                check["blockers"].append("主配置仅允许预演")
        history = "not_checked"
        if check_ledger:
            previous = historical(prior._campaign_directory())
            history = dict(old_cny=str(previous), old_searches=2, old_gold=3600)
            if close_detail is not None:
                _board_detail_proof(root, close_detail, close_list is not None, red=close_panel is not None)
                if (root/f"exit-{close_detail}").exists():
                    raise REFUSED("已尝试退出，请复核当前画面")
            if stage in STEPS:
                cost = check_history(root, plan, reviewed, ai, fingerprint, previous, unpaid, replace_failed)
                history["including_next_cny"] = str(cost)
        return dict(mode="dry-run", plan=plan, checks=check, history=history, device=False)
    if check["blockers"] or not fingerprint:
        raise REFUSED("预检未通过，请先查看离线报告")
    old_cost = historical(prior._campaign_directory())
    if stage == "readonly":
        return readonly(config, fingerprint)
    if stage == "board":
        if close_detail is not None:
            return close_board_detail(config, close_detail, close_list is not None, red=close_panel is not None)
        if (root/"active.lock").exists():
            raise REFUSED("验收中断，需先复核")
        stats = TrialRunner(config).run_routine(config.routine)
        result = prior._audit(root, "board", stats.run_id)
        profile = Profile.load(stats_session(config))
        result["actions_calibrated"] = bool(profile and profile.actions)
        if result["actions_calibrated"]:
            result["calibration"] = digest(config.source_path.resolve().parent/"reports/clan-games.local.json")
        prior._save(root/f"board-{stats.run_id}.json", result)
        return result
    if (plan["strategy"] == "edrag_hybrid") != allow_scout or bool(games) != bool(allow_games):
        raise REFUSED("需要与本场匹配的外发许可")
    if games:
        profile = Profile.load(stats_session(config))
        if not profile or not profile.actions:
            raise REFUSED("当期竞赛未校准")
        calibration = digest(config.source_path.resolve().parent/"reports/clan-games.local.json")
        def verified_board(path):
            receipt = read(path)
            if receipt.get("calibration") != calibration:
                return False
            run_id = receipt["run_id"]
            expected = prior._audit(root, "board", run_id)
            return (receipt == dict(expected, calibration=calibration, actions_calibrated=True)
                    and read(root/f"run-{run_id}.json")["provenance"]["source_fingerprint_sha256"] == fingerprint)
        if not any(verified_board(p) for p in root.glob("board-*.json")):
            raise REFUSED("缺少与当期校准一致的读板记录")
    if plan["requests"]:
        prior._key(config.hybrid_ai, activity_only=not allow_scout)
    cost = check_history(root, plan, reviewed, ai, fingerprint, old_cost, unpaid, replace_failed)
    # Exclusive across processes even before runner creation. A crash leaves
    # this marker, a handled failure keeps the full reservation and result.
    lock = root/"active.lock"
    prior._save(lock, {"stage": stage})
    result = dict(stage=stage, passed=False)
    try:
        result_path = root/f"{stage}.result.json"
        if replace_failed is not None:
            prior._save(root/f"replacement-{replace_failed}.json",
                        _replacement(root, plan, replace_failed, reviewed, fingerprint))
            result_path = root/f"retested-{replace_failed}.json"
        elif unpaid is None:
            prior._save(root/f"{stage}.reserved.json", plan)
        else:
            # Keep both original files unchanged. One exclusive intent consumes
            # the chance to continue, even if the process crashes immediately.
            prior._save(root/"short-1.continuation.json", _unpaid_proof(root, unpaid, reviewed, fingerprint))
            result_path = root/"short-1.continued.json"
        try:
            runner = TrialRunner(config)
            runner.campaign_reserved = True
            runner.project_frames = project_frames
            stats = runner.run_routine(config.routine)
            result["run"] = stats.run_id
            if (stats.failures or (root.parent/"single-pending.json").exists()
                    or stats.battles_completed != 1):
                return result
            receipt = audit(root, plan, stats.run_id)
            if receipt["source"] != fingerprint:
                raise REFUSED("运行源码与预检不符")
            result = receipt
            return {**result, "reserved_cny": str(cost)}
        finally:
            prior._save(result_path, result)
    finally:
        lock.unlink()


def stats_session(config):
    from types import SimpleNamespace
    return SimpleNamespace(config=config, client_version="19.32.21")


def main(argv=None):
    from contextlib import nullcontext
    from .campaign_cpu import THREADS, performance_cores
    from .campaign_chest import STAGES as chest_stages
    from .campaign_defense import STAGES as defense_stages
    from .defense_review import ARCHIVE
    parser = argparse.ArgumentParser(description="工具验收，每次最多一场，默认离线", allow_abbrev=False)
    parser.add_argument("stage", choices=("readonly", "board", "home-idle", "home-welcome", "list-idle",
                                          "ground-reconcile", "scout-return", "league-return",
                                          "scout-reconcile", "chest-reconcile", "recover-idle", "chest-idle",
                                          "chest-continue", *chest_stages, *defense_stages, ARCHIVE, *STEPS))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--reviewed")
    parser.add_argument("--close-detail", metavar="FAILED_BOARD", help="仅在复核只读竞赛中断后返回主村")
    parser.add_argument("--close-list", metavar="FAILED_BOARD", help="仅在核清只读活动列表中断后返回主村")
    parser.add_argument("--close-panel", metavar="FAILED_BOARD", help="仅从已核实的只读红框面板返回主村")
    parser.add_argument("--replace-failed", metavar="FAILED_RUN",
                        help="核清侦察失败后，凭修复版只读编号单独补测同一阶段")
    parser.add_argument("--continue-unpaid", dest="unpaid", metavar="FAILED_RUN",
                        help="仅限已核清零搜敌、零模型调用的首场菜单误停，保留原记录")
    parser.add_argument("--check-ledger", action="store_true")
    parser.add_argument("--allow-scout", action="store_true")
    parser.add_argument("--allow-games", action="store_true")
    parser.add_argument("--project-frames", action="store_true", help="仅将本场截图写入预建的项目本机报告目录")
    parser.add_argument("--performance-cores", action="store_true",
                        help="本次战斗命令仅用 Windows 高性能核心，OCR 使用 6 个线程")
    parser.add_argument("--games", choices=("current", "accept_one"), default="")
    args = parser.parse_args(argv)
    try:
        if args.performance_cores and args.stage not in STEPS:
            raise REFUSED("高性能核心选项仅用于独立战斗")
        with performance_cores() if args.performance_cores else nullcontext():
            result = run(args.stage, args.config, live=args.live, reviewed=args.reviewed,
                         games=args.games, allow_scout=args.allow_scout, allow_games=args.allow_games,
                         check_ledger=args.check_ledger, unpaid=args.unpaid, replace_failed=args.replace_failed,
                         close_detail=args.close_detail, close_list=args.close_list, close_panel=args.close_panel,
                         project_frames=args.project_frames)
            if args.performance_cores:
                result = dict(result, performance_cores=True, ocr_threads=THREADS)
        print(json.dumps(result, ensure_ascii=False, default=str, indent=2))
        if args.check_ledger and result["checks"]["blockers"]:
            return 2
        return 0 if result.get("passed", True) else 1
    except REFUSED as exc:
        print(str(exc))
    except KeyboardInterrupt:
        print("用户停止，不得自动重试")
    except Exception as exc:
        print(f"验收停止（{type(exc).__name__}），请核对本机记录")
    return 2
