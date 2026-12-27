"""One local campaign. Never use the normal CLI for an acceptance run."""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
from threading import Event
import tomllib

from .config import load_config
from .deepseek_client import DeepSeekClient, RESERVE_CNY, _post
from .errors import FlowError
from .hybrid_queue import check_advice_budget
from .routine_config import GoalConfig, RoutineConfig, TaskSpec
from .single_round import PRICE, ROOT, ROSTER, RoundSession, SingleRunner, prepare_queue

# All checkouts share one authorization, including aborted attempts.
CAMPAIGN_PATH = Path(".autococ") / "hybrid-acceptance-20261225"
REPORTS = Path.home() / CAMPAIGN_PATH
BATTLES = {"board": 0, "first": 1, "follow": 3}
SEARCHES = {stage: count * 2 for stage, count in BATTLES.items()}
REQUESTS = {**SEARCHES, "latency": 12}


class Refused(FlowError):
    """Only constant, non-sensitive messages may be printed by the CLI."""


def _key(ai, *, activity_only=False):
    if (not (ai.activity_enabled if activity_only else ai.battle_enabled) or ai.api_key_env != "DEEPSEEK_API_KEY"
            or not re.fullmatch(r"[!-~]{1,512}", os.environ.get(ai.api_key_env, ""))):
        raise Refused("需要启用对应分析并设置有效的 DEEPSEEK_API_KEY")


def _budget(ai, stage):
    requests = REQUESTS[stage]
    cost = RESERVE_CNY * requests
    if (sum(REQUESTS.values()) > 20 or sum(REQUESTS.values()) * RESERVE_CNY > 1
            or sum(SEARCHES.values()) > 8 or sum(SEARCHES.values()) * PRICE > 14400
            or requests > ai.max_requests or cost > Decimal(str(ai.max_cost_cny))):
        raise Refused("预占超出预算")
    return replace(ai, battle_enabled=bool(requests), activity_enabled=False,
                   max_requests=requests or 1, max_cost_cny=float(cost or RESERVE_CNY))


def _config(path, stage, *, live, allow_redacted):
    base = load_config(path)
    count = BATTLES[stage]
    if live and base.runtime.dry_run:
        raise Refused("原配置禁止实机")
    if live and count:
        if not allow_redacted or base.stop.max_runs < count:
            raise Refused("缺少实机战斗授权或超出原配置限制")
        # Older local configurations have no hybrid section. An explicit local
        # opt-out still wins over the temporary per-process CLI switch.
        with path.open("rb") as stream:
            if "hybrid_ai" in tomllib.load(stream) and not base.hybrid_ai.battle_enabled:
                raise Refused("主配置未启用混合战斗")
    if not count and allow_redacted:
        raise Refused("读板禁止联网")
    ai = _budget(base.hybrid_ai, stage)
    if live and count:
        _key(ai)
    duration = min(base.stop.max_duration_sec, 1800 if count == 3 else 900)
    task = (TaskSpec("farm", "resources", strategy="edrag_hybrid", max_battles=count,
                     max_searches=2, max_duration_sec=duration, goal=GoalConfig(battles=count))
            if count else TaskSpec("board", "clan_games", games_mode="read_only",
                                   max_duration_sec=duration, max_battles=1, max_searches=1))
    # RoutineConfig requires positive integers. Board has no battle callback
    # permission, network capability or affordable search.
    routine = RoutineConfig((task,), max_searches=SEARCHES[stage] or 1,
                            max_gold=SEARCHES[stage] * PRICE or 1, max_duration_sec=duration)
    prepared = prepare_queue(replace(base, routine=routine, hybrid_ai=ai,
        runtime=replace(base.runtime, dry_run=not live, report_dir=REPORTS,
                        screenshot_dir=REPORTS / "frames"),
        stop=replace(base.stop, max_runs=count or 1)))
    return prepared, base.hybrid_ai


def _campaign_directory():
    if REPORTS != Path.home() / CAMPAIGN_PATH or REPORTS.resolve() != REPORTS:
        raise Refused("验收目录已变更或重定向")
    legacy = ROOT / "reports" / "hybrid-acceptance"
    if legacy.exists() and any(legacy.iterdir()):
        raise Refused("发现旧验收记录，请先核对预算和未决锁")
    return REPORTS


def _save(path, item):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(item, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _board_sample_id(directory, reviewed):
    """One explicit, zero-budget resample per reviewed failure. Never overwrite the source."""
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9]{6}-[0-9a-f]{8}", reviewed):
        raise Refused("无效的只读复核编号")
    matches = [path for path in directory.glob("board*.result.json")
               if json.loads(path.read_bytes()) == dict(stage="board", passed=False, run_id=reviewed)]
    if len(matches) != 1:
        raise Refused("缺少已复核的读板失败记录")
    mark = json.loads(matches[0].with_suffix("").with_suffix(".reserved.json").read_bytes())
    report = json.loads((directory / f"run-{reviewed}.json").read_bytes())
    if (mark.get("stage") != "board" or mark.get("cny") != "0.00"
            or any(mark.get(k) != 0 for k in ("requests", "searches", "gold"))
            or report.get("mode") != "live" or report.get("run_id") != reviewed
            or report.get("battles_completed") != 0 or report["provenance"]["hybrid_ai"]["records"] != []
            or [row["task"] for row in report["task_results"]] != ["launch", "board"]):
        raise Refused("只读记录不符，禁止补采")
    return "board-" + reviewed


def _review_failed_first(directory, failed):
    """One extra, separately authorized trial after a settled no-input failure."""
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9]{6}-[0-9a-f]{8}", failed):
        raise Refused("无效的失败首场编号")
    if (directory.parent / "single-pending.json").exists():
        raise Refused("仍有未核清的操作")
    result = json.loads((directory / "first.result.json").read_bytes())
    mark = json.loads((directory / "first.reserved.json").read_bytes())
    if (result != dict(stage="first", passed=False, run_id=failed)
            or mark != dict(stage="first", requests=2, reviewed=None, cny="0.10", searches=2, gold=3600)):
        raise Refused("原首场记录不符")
    raw = (directory / f"run-{failed}.json").read_bytes()
    report = json.loads(raw)
    review = json.loads((directory / f"review-{failed}" / "receipt.json").read_bytes())
    archived = json.loads((directory.parent / f"reviewed-{failed}.json").read_bytes())
    initial = report["provenance"]["single_round"]["initial"]
    if (report["mode"] != "live" or report["run_id"] != failed or report["battles_completed"] != 0
            or report["failures"] != 1 or report["provenance"]["hybrid_ai"]["records"] != []
            or [(r["task"], r["status"]) for r in report["task_results"]]
            != [("launch", "succeeded"), ("farm", "failed")]
            or archived != {"run": failed, "action": "battle"}
            or review["report_sha256"] != hashlib.sha256(raw).hexdigest() or review["run"] != failed
            or review["complete"] is not False or review["deployment_attempts"] != 0
            or review["paid_searches"] != 1 or review["game_gold"] != PRICE or review["stars"] != 0
            or review["initial"] != initial or review["final"] != {**initial, "gold": initial["gold"] - PRICE}):
        raise Refused("首场独立核账或模型调用记录不符")
    metrics = report["task_results"][-1]["metrics"]
    deploy = metrics["deployment"]
    if (metrics["search_count"] != 1 or metrics["search_cost_gold"] != PRICE
            or deploy["attempted_placements"] != 0 or deploy["issued_placements"] != 0
            or deploy["actions"] != [] or deploy["completed"] is not False):
        raise Refused("原首场已投兵或搜敌数量不符")
    with (directory / failed / "events.jsonl").open("rb") as stream:
        events = [json.loads(line) for line in stream]
    if ([e["cost"] for e in events if e["kind"] == "search_reserved"] != [PRICE]
            or [e["scene"] for e in events if e["kind"] == "tap"] != ["village", "search", "training"]
            or any(e["kind"] in {"hybrid_batch", "battle_verified", "battle_round_verified"} for e in events)):
        raise Refused("原首场事件不符")


@contextmanager
def _reservation(directory, stage, ai, reviewed=None, reviewed_board=None, replacement_for=None):
    """Hold across connection, all inputs, audit and closure. Crash leaves a lock."""
    directory.mkdir(exist_ok=True, parents=True)
    lock = directory / "active.lock"
    try:
        _save(lock, {"pid": os.getpid(), "stage": stage})
    except FileExistsError:
        raise Refused("已有验收进程或异常中断锁，禁止重试") from None
    try:
        replacement = replacement_for is not None
        if replacement:
            if stage not in ("first", "follow") or (directory / "follow.reserved.json").exists():
                raise Refused("补充试打仅限一次首场及复核后续场")
            _review_failed_first(directory, replacement_for)
        if stage == "follow":
            _review(directory, reviewed, replacement_for)
        elif reviewed is not None:
            raise Refused("仅 follow 可指定首场复核记录")
        if stage == "latency" and (directory / "first.reserved.json").exists():
            raise Refused("延迟验证仅允许在首场之前进行")
        if reviewed_board is not None and stage != "board":
            raise Refused("仅零预算只读可补采")
        key = _board_sample_id(directory, reviewed_board) if reviewed_board is not None else stage
        if replacement and stage == "first":
            key = "replacement-first"
        # Fixed disjoint slices. A failed or partial write consumes its slice.
        mark = directory / f"{key}.reserved.json"
        if mark.exists() or (directory / f"{key}.result.json").exists():
            raise Refused("该阶段已预占，禁止重跑")
        # The original first trial is closed at one search, zero model calls.
        # Retain its full fee reservation. The replacement plus follow-up can
        # use at most eight searches in addition to that one historical search.
        slots = dict(REQUESTS)
        if replacement:
            slots["replacement-first"] = slots.pop("first")
        reserved = sum(n for name, n in slots.items()
                       if (directory / f"{name}.reserved.json").exists()) + REQUESTS[stage]
        fee_slots = reserved + (REQUESTS["first"] if replacement else 0)
        if (reserved > min(20, ai.max_requests)
                or fee_slots * RESERVE_CNY > Decimal(str(ai.max_cost_cny))):
            raise Refused("累计预占超出配置预算")
        searches = SEARCHES.get(stage, 0)
        item = dict(stage=stage, requests=REQUESTS[stage], reviewed=reviewed_board or reviewed,
                    cny=str(REQUESTS[stage] * RESERVE_CNY), searches=searches, gold=PRICE * searches)
        if replacement:
            item["replacement_for"] = replacement_for
        _save(mark, item)
        yield key
    finally:
        lock.unlink()


def _reviewed_transport(digests):
    """Bind the final wire image to a previously inspected crop, once per image."""
    approved = set(digests)
    if (not 0 < len(approved) <= REQUESTS["latency"] or len(approved) != len(digests)
            or any(not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d) for d in approved)):
        raise Refused("需要已复核且互不重复的脱敏阵图摘要")

    def send(payload, ticket, key_env):
        message, = payload["messages"]
        prompt, picture = message["content"]
        url = picture["image_url"]["url"]
        header, _, data = url.partition(",")
        if (ticket.kind != "battle" or prompt.get("type") != "text"
                or picture.get("type") != "image_url" or header != "data:image/png;base64"):
            raise Refused("仅限已复核的单张脱敏阵图")
        digest = hashlib.sha256(base64.b64decode(data, validate=True)).hexdigest()
        if digest not in approved:
            raise Refused("阵图不在本次复核范围或已发送")
        approved.remove(digest)
        return _post(payload, ticket, key_env)

    return send


@contextmanager
def latency_client(config_path, *, allow_redacted_battle=False, reviewed_digests=()):
    """Optional preflight integration. Does not submit a request on its own."""
    path = Path(config_path)
    _, ai = _config(path, "first", live=True, allow_redacted=allow_redacted_battle)
    limited = _budget(ai, "latency")
    _key(limited)
    transport = _reviewed_transport(reviewed_digests)
    stop = Event()
    with _reservation(_campaign_directory(), "latency", ai):
        client = DeepSeekClient(limited, stop_event=stop, transport=transport)
        try:
            yield client
        finally:
            stop.set()
            _save(REPORTS / "latency.result.json", {"records": list(client.records)})


def _passive_chest_clock(row, text):
    """Recognize only the gold, non-interactive timer on the regular menu."""
    box = row.get("bbox")
    score = row.get("confidence")
    return (type(score) in (float, int) and .97 <= score <= 1
            and isinstance(box, (tuple, list)) and len(box) == 4
            and all(type(v) in (float, int) for v in box)
            and 755 <= box[0] < box[2] <= 1125 and 562 <= box[1] < box[3] <= 620
            and re.fullmatch(r"(?:(?:[1-9]|1[0-9]|2[0-3])小时[0-5]?[0-9]分钟"
                             r"|(?:[1-9]|[1-5][0-9])分钟[0-5]?[0-9]秒)后刷新[1-9]个新宝箱", text)
            is not None)


class AcceptanceSession(RoundSession):
    """Reject unsafe observations before combat can enter a claim handler."""

    paid_frame = None
    # A failed preview cannot authorize a surrender or its confirmation.
    # Observe the natural transition and keep the deployment failure.
    allow_scout_exit = False

    @property
    def board(self):
        return self.config.routine.tasks[0].games_mode == "read_only"

    def _deny(self, reason):
        self.stop_event.set()
        self.event("acceptance_stop", reason=reason)
        raise Refused(reason)

    def _guard(self, frame):
        self.check_deadline()
        obs = frame.observations
        buttons = obs.get("buttons", ())
        rows = obs.get("ocr", ())
        texts = ["".join(row["text"].split()) for row in rows]
        # The regular search menu has a passive star-bonus footer at 1280x720.
        # Never exempt a dialog title, an actionable label or an extra control.
        stars = [row for row, text in zip(rows, texts) if "胜利之星奖励" in text]
        if stars:
            names = sorted(b["name"] for b in buttons)
            box = stars[0].get("bbox")
            # Do not suppress button text, multiple notices, popups, claims or
            # a timer at another location. This is not authority to act on it.
            timers = [i for i, (row, text) in enumerate(zip(rows, texts))
                      if _passive_chest_clock(row, text)]
            visible = "".join(text for i, text in enumerate(texts)
                              if not (len(timers) == 1 and i == timers[0]
                                      and getattr(self, "client_version", None) == "19.32.21"))
            visible += "".join(b.get("text", "") for b in buttons)
            if (self.board or frame.scene != "search" or not .8 <= frame.confidence <= 1
                    or obs.get("mode") != "regular" or obs.get("event_panel") is not None
                    or obs.get("surrender_dialog") is not None
                    or names not in (["find_match_regular"], ["edit_army", "find_match_regular"])
                    or len(stars) != 1 or "胜利之星奖励" not in texts
                    or any("奖励" in text and text != "胜利之星奖励" and not text.startswith("下次奖励倒计时")
                           for text in texts)
                    or not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(type(edge) not in (int, float) for edge in box)
                    or not (210 <= box[0] < box[2] <= 370 and 635 <= box[1] < box[3] <= 700)
                    or re.search("领|宝箱|点击|选择|购买|支付|确认放弃|已收到|已获得", "".join(visible.split()))):
                self._deny("奖励、弹窗或异常画面，停止验收")
        if (frame.scene in {"battle_reward", "disconnected", "account_in_use", "maintenance"}
                or frame.scene == "popup" and not self.board
                or any(obs.get(k) is not None for k in (
                    "battle_reward_claim", "battle_reward", "star_bonus", "event_reward_track", "account_in_use"))
                or any(re.search("claim|reward|chest|star_bonus", b["name"]) for b in buttons)
                or any(re.search("领取奖励|选择一项奖励|打开宝箱|购买|支付|确认放弃", text) for text in texts)):
            self._deny("奖励、弹窗或异常画面，停止验收")

    def observe(self, *args, **kwargs):
        frame = super().observe(*args, **kwargs)
        self._guard(frame)
        return frame

    def _validate_snapshot(self, snapshot):
        self._guard(snapshot)
        super()._validate_snapshot(snapshot)

    def _search_ready(self):
        self.check_deadline()
        if self.board or self.config.battle.strategy != "edrag_hybrid":
            self._deny("不允许搜敌")
        try:
            _key(self.config.hybrid_ai)
            check_advice_budget(self)
        except FlowError:
            self._deny("模型密钥或额度不可用，禁止付费搜敌")

    def reserve_search(self, cost, total):
        self._search_ready()
        if (self.paid_frame is not None or self.last_snapshot is None
                or self.last_snapshot.scene != ("enemy_village" if total else "training")):
            self._deny("搜敌预占缺少唯一画面")
        super().reserve_search(cost, total)
        self.paid_frame = self.last_snapshot

    def tap(self, snapshot, point, *, reason):
        self._guard(snapshot)
        scene = snapshot.scene
        if self.board:
            if (scene, reason) == ("goal_panel", "Inspect active Clan Games progress"):
                from .clan_games_scene import observed_board, observed_progress
                reading = observed_board(snapshot)
                ratio = observed_progress(snapshot)
                if (tuple(point) != (548, 199) or not reading or reading.page != "active"
                        or not ratio or ratio[0] >= ratio[1] or getattr(self, "_inspected", False)):
                    self._deny("已接挑战证据不足或已核对")
                self._inspected = True
            elif (scene, reason) not in {("village", "Open event list"), ("goal_panel", "View Clan Games")}:
                self._deny("只读任务板禁止此输入")
        else:
            button = {"village": "attack", "search": "find_match_regular", "training": "attack",
                      "enemy_village": "next", "settlement": "return_home"}.get(scene)
            if button and reason.startswith(f"Recognized {button}: "):
                matches = self.buttons(snapshot, button)
                if (len(matches) != 1 or tuple(matches[0]["point"]) != tuple(point)
                        or reason != f"Recognized {button}: {matches[0]['text']}"):
                    self._deny("导航控件与当前画面不匹配")
                if scene in {"training", "enemy_village"}:
                    self._search_ready()
                    if self.paid_frame is not snapshot or self.pending.action != "battle":
                        self._deny("未预占本帧搜敌")
                    self.paid_frame = None
                elif scene == "settlement" and self.pending.action != "battle":
                    self._deny("非本次战斗结算")
            elif not (self.pending.action == "battle" and scene in {"enemy_village", "battle"} and
                      (reason == "Reveal hybrid troop boundary" or
                       reason in {f"{verb} hybrid {unit}" for unit, _ in ROSTER for verb in ("Select", "Place")})):
                self._deny("禁止此战斗输入")
        super().tap(snapshot, point, reason=reason)

    def swipe_event_list(self, snapshot):
        if not self.board:
            self._deny("战斗验收禁止翻阅活动")
        super().swipe_event_list(snapshot)

    def back(self, snapshot, *, reason):
        if reason == "Close active challenge details":
            from .clan_games_scene import observed_detail
            if not self.board or snapshot.scene != "goal_panel" or not observed_detail(snapshot):
                self._deny("未核实的挑战详情")
        elif not self.board or snapshot.scene != "goal_panel" or reason not in {"Close Clan Games", "Close event list"}:
            self._deny("禁止此返回输入")
        super().back(snapshot, reason=reason)


class AcceptanceRunner(SingleRunner):
    def __init__(self, config):
        super().__init__(config, None, config.adb.manual_serial.strip(), stop_event=Event())
        self.session_factory = self._connect

    def run_routine(self, routine):
        if routine != self.config.routine:
            raise Refused("禁止替换验收队列")
        return super().run_routine(routine)

    def _connect(self, config, adb, serial, directory, **options):
        # Called inside SingleRunner.run_lock. Never launch/restart the game.
        from .device import DeviceManager
        manager = DeviceManager(config)
        device = manager.connect()
        options["launch"] = False
        return AcceptanceSession.connect(config, manager.adb, device.serial, directory, **options)

    def _handler(self, task):
        if task != "launch" and not (task == "battle" and self.config.hybrid_ai.battle_enabled):
            raise Refused("验收禁止此任务")
        return super()._handler(task)

    def _finish_report(self, stats):
        self.stop_event.set()
        super()._finish_report(stats)


def _audit(directory, stage, run_id):
    """Verify persisted receipts, not a process exit status or a success flag."""
    from .hybrid_battle import verified_hybrid_battle
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9]{6}-[0-9a-f]{8}", run_id):
        raise Refused("运行编号不正确")
    raw = (directory / f"run-{run_id}.json").read_bytes()
    report = json.loads(raw)
    if report.get("mode") != "live" or report.get("run_id") != run_id or report.get("profile") != "daily":
        raise Refused("仅接受本次实机队列凭据")
    events = directory / run_id / "events.jsonl"
    count = BATTLES[stage]
    provenance = report["provenance"]
    summary = provenance["single_round"]
    results = report["task_results"]
    records = provenance["hybrid_ai"]["records"]
    if (report["failures"] or not results or results[0]["task"] != "launch"
            or any(row["status"] != "succeeded" for row in results)
            or provenance["errors"] or not provenance["source_fingerprint_sha256"]
            or report["battles_completed"] != count or report["events_path"] != str(events)
            or summary["completed"] != ["launch"] + ["battle"] * count
            or summary["net"]["gems"] != 0 or len(records) > REQUESTS[stage]
            or any(r["kind"] != "battle" for r in records)):
        raise Refused("实机报告不完整或未成功核账")
    if count:
        battles = [row["metrics"] for row in results if row["metrics"].get("receipt_kind") == "battle"]
        if (len(battles) != count or len({b["battle_id"] for b in battles}) != count
                or summary["core_complete"] is not True or report["goals_completed"] != 1
                or sum(r["outcome"] == "ok" for r in records) < count):
            raise Refused("缺少混合战斗回执")
        previous = summary["initial"]
        for battle in battles:
            if (not verified_hybrid_battle(battle, 2) or battle["resources_before"] != previous
                    or battle["resources_after"]["gems"] != previous["gems"]
                    or battle["search_cost_gold"] != PRICE * battle["search_count"]
                    or battle.get("battle_reward") is not None or battle.get("star_bonus") is not None):
                raise Refused("战斗或库存凭据冲突")
            previous = battle["resources_after"]
        searches = sum(b["search_count"] for b in battles)
        if previous != summary["final"] or len(records) > searches:
            raise Refused("战斗最终余额或调用次数冲突")
    else:
        searches = 0
        board = results[-1]["metrics"]
        if (results[-1]["reason"] != "board_read" or board["games_mode"] != "read_only"
                or board["challenges_accepted"] or board["battles"] or board["returned_home"] is not True):
            raise Refused("只读任务板未核验")
    digest = hashlib.sha256()
    verified = reserved = 0
    with events.open("rb") as stream:
        for line in stream:
            digest.update(line)
            event = json.loads(line)
            if event["kind"] == "search_reserved":
                if event["cost"] != PRICE:
                    raise Refused("搜敌单价异常")
                reserved += 1
            if event["kind"] == "battle_verified":
                raise Refused("事件日志包含非混合战斗回执")
            if event["kind"] == "battle_round_verified":
                verified += 1
            if event["kind"] == "acceptance_stop":
                raise Refused("触发验收保护")
    if not events.stat().st_size or reserved != searches or verified != count:
        raise Refused("事件日志与报告不符")
    return dict(stage=stage, passed=True, run_id=run_id, battles=count, searches=searches,
                gold=PRICE * searches, requests=len(records), report_sha256=hashlib.sha256(raw).hexdigest(),
                events_sha256=digest.hexdigest())


def _review(directory, reviewed, replacement_for=None):
    key = "replacement-first" if replacement_for is not None else "first"
    first = directory / f"{key}.result.json"
    reservation = directory / f"{key}.reserved.json"
    if not reviewed or not first.is_file() or not reservation.is_file():
        raise Refused("缺少首场成功核账记录和人工复核运行编号")
    mark = json.loads(reservation.read_bytes())
    if (mark.get("replacement_for") != replacement_for or mark.get("stage") != "first"
            or mark.get("requests") != REQUESTS["first"]
            or mark.get("searches") != SEARCHES["first"] or mark.get("gold") != PRICE * SEARCHES["first"]
            or mark.get("cny") != str(REQUESTS["first"] * RESERVE_CNY)):
        raise Refused("首场预算凭据不匹配")
    record = json.loads(first.read_bytes())
    if (record.get("passed") is not True or record.get("run_id") != reviewed
            or record != _audit(directory, "first", reviewed)):
        raise Refused("首场复核编号或凭据不匹配")


def run(stage, path, *, live=False, reviewed=None, allow_redacted=False, reviewed_board=None,
        replacement_for=None):
    from .daily import validate_routine_files
    if (stage not in BATTLES or stage != "follow" and reviewed is not None
            or reviewed_board is not None and stage != "board"
            or replacement_for is not None and stage not in ("first", "follow")):
        raise Refused("验收阶段或复核选项无效")
    path = Path(path)
    config, ai = _config(path, stage, live=live, allow_redacted=allow_redacted)
    validate_routine_files(config, config.routine)
    if not live:
        if replacement_for is not None:
            _review_failed_first(_campaign_directory(), replacement_for)
        preview = dict(mode="dry-run", stage=stage, battles=BATTLES[stage], searches=SEARCHES[stage],
                       gold=PRICE * SEARCHES[stage], requests=REQUESTS[stage],
                       cny=str(REQUESTS[stage] * RESERVE_CNY))
        if stage == "board":
            preview["calibration_file_present"] = (path.resolve().parent / "reports/clan-games.local.json").is_file()
        return preview
    with _reservation(_campaign_directory(), stage, ai, reviewed, reviewed_board, replacement_for) as key:
        result = dict(stage=stage, passed=False)
        try:
            runner = AcceptanceRunner(config)
            stats = runner.run_routine(config.routine)
            result["run_id"] = stats.run_id
            if stats.failures or any(row.status != "succeeded" for row in stats.task_results):
                return result
            result = _audit(REPORTS, stage, stats.run_id)
            return result
        finally:
            _save(REPORTS / f"{key}.result.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description="混合战斗集中验收，默认仅离线检查", allow_abbrev=False)
    parser.add_argument("stage", choices=tuple(BATTLES))
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-redacted-battle", action="store_true", help="仅允许战斗脱敏阵图")
    parser.add_argument("--reviewed-first", metavar="RUN_ID", help="已人工核对的首场实机运行编号")
    parser.add_argument("--reviewed-board", metavar="RUN_ID", help="复核失败记录并确认回到主村后，仅只读补采一次")
    parser.add_argument("--replacement-for", metavar="RUN_ID", help="单独获准补测的原失败首场编号")
    args = parser.parse_args(argv)
    try:
        result = run(args.stage, args.config, live=args.live, reviewed=args.reviewed_first,
                     reviewed_board=args.reviewed_board,
                     replacement_for=args.replacement_for,
                     allow_redacted=args.allow_redacted_battle)
    except Refused as exc:
        print(str(exc))
        return 2
    except KeyboardInterrupt:
        print("验收已中断，不得自动重试")
        return 130
    except Exception as exc:
        print(f"验收停止（{type(exc).__name__}），请检查本机配置和验收记录")
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("passed", True) else 1
