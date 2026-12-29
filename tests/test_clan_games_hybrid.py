"""Offline-only synthetic OCR, model replies and device transitions, real pending files."""
from __future__ import annotations

from hashlib import sha256
import json
from types import SimpleNamespace as NS
import time

import cv2
import numpy as np
import pytest

from autococ import clan_games as games, clan_games_navigation as nav
from autococ.clan_games_scene import STATES, read_panel, Profile
from autococ.errors import FlowError, StopRequested
from autococ.scene import SceneSnapshot
from autococ.single_round import PendingAction

LABELS = {v: k for k, v in STATES.items()}
GOLD = "主村多人对战累计掠夺金币100,000积分100时限2小时"
ELIXIR = GOLD.replace("金币", "圣水")
DESTRUCTION = "主村多人对战累计摧毁率50%积分100时限2小时"


def entry(text, box, confidence=.99):
    return dict(text=text, bbox=box, confidence=confidence)


def listing():
    return [entry("活动", [608, 34, 672, 76]), entry("今日活动", [213, 98, 281, 126]),
            entry("部落竞赛", [215, 136, 290, 164]), entry("5天16小时", [939, 130, 1054, 165]),
            entry("打开", [925, 279, 966, 310]), entry("9天16小时", [937, 348, 1052, 378]),
            entry("0/6", [450, 375, 500, 398])]


class Replay:
    client_version = "19.32.21"
    client_version_code = 190032022
    single_round = True

    def __init__(self, root):
        self.config = NS(source_path=root / "config.toml", runtime=NS(dry_run=False, task_timeout_sec=300),
                         hybrid_ai=NS(activity_enabled=True))
        self.pending = PendingAction(root / "pending.json", "offline")
        self.searches_left = 10
        self.deadline = self.task_deadline = time.monotonic() + 2000
        self.root = root
        self.frames = self.fights = self.score = self.progress = 0
        self.zone, self.page, self.card, self.cap = "home", "board", GOLD, 500
        self.calls, self.actions, self.events = [], [], []
        self.second = "主村多人对战使用雷龙一场获胜"
        self.transitions = []
        self.modify = lambda data: data
        self.edit_reply = lambda result: result
        self.profile = dict(
            client_version=self.client_version, actions_verified=True, starts_at=int(time.time()) - 2000,
            ends_at=int(time.time()) + 10800, scope_sha256=sha256(b"synthetic").hexdigest(),
            scope=[20, 135, 170, 175], state=[300, 155, 600, 198], score=[240, 80, 520, 140],
            remaining=[570, 80, 980, 140], model=[200, 15, 1060, 600], challenge=[250, 240, 990, 300],
            accept=[480, 500, 800, 580], progress=[300, 330, 620, 390], countdown=[300, 410, 640, 470],
            slots=[[250, 240, 990, 300], [250, 330, 990, 390]],
            estimates={"loot_gold": [100000, 300], "loot_elixir": [100000, 300], "destruction": [50, 300]})
        self.save()
        self.accept_delay = 0
        self.bad_return = False
        self.stopped = False

    def save(self):
        path = self.root / "reports" / "clan-games.local.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(self.profile), encoding="utf-8")

    def check_deadline(self):
        if self.stopped:
            raise StopRequested
        if time.monotonic() >= self.task_deadline:
            raise FlowError("deadline")

    check_device = check_deadline

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    def observe(self, label):
        self.frames += 1
        path = self.root / f"{self.frames}.png"
        obs = dict(observed_at_monotonic=time.monotonic(), baseline_resolution=[1280, 720],
                   source_resolution=[2560, 1440], ocr=[])
        scene = "unknown"
        if self.zone == "home" and not self.bad_return:
            scene = "village"
            obs.update(village_type="home", buttons=[{"name": "attack"}, {"name": "shop"}])
        elif self.zone == "list":
            obs.update(ocr=listing())
        elif self.zone == "panel":
            if self.page == "detail" and self.pending.action and self.accept_delay <= 0:
                self.page = "active"
            if self.pending.action:
                self.accept_delay -= 1
            ocr = [entry("部落竞赛", [500, 25, 710, 67]), entry("synthetic", [25, 140, 160, 168]),
                   entry(LABELS[self.page], [320, 160, 510, 191]),
                   entry(f"个人积分{self.score}/{self.cap}", [250, 90, 490, 124]),
                   entry("竞赛剩余时间3小时", [590, 90, 955, 124]),
                   entry("部落积分5100/10000", [825, 630, 1090, 680]),
                   entry(self.card, [275, 250, 970, 292])]
            if self.page == "board":
                ocr.append(entry(self.second, [265, 340, 980, 380]))
            if self.page == "active":
                target = 50 if self.card == DESTRUCTION else 100000
                ocr.extend([entry(f"挑战进度{self.progress}/{target}", [310, 340, 610, 380]),
                            entry("挑战剩余时间2小时", [310, 420, 630, 460])])
            if self.page == "detail":
                ocr.append(entry("接受挑战", [500, 510, 780, 570]))
                image = np.zeros((1440, 2560, 3), dtype=np.uint8)
                image[1000:1160, 960:1600, 1] = 255
                assert cv2.imwrite(str(path), image)
            obs["ocr"] = self.modify(ocr)
        self.last_snapshot = SceneSnapshot(scene, .99, path, obs)
        return self.last_snapshot

    def tap(self, frame, point, *, reason):
        assert frame is self.last_snapshot
        self.actions.append(reason)
        if self.zone == "home":
            assert point == (314, 674)
            self.zone = "list"
        elif self.zone == "list":
            assert point == (946, 294)
            self.zone = "panel"
        elif self.page == "board":
            assert point in {(620, 270), (620, 360)}
            if point == (620, 360):
                self.card = self.second
            self.page = "detail"
        else:
            assert point == (640, 540) and self.page == "detail"
            assert self.pending.path.exists() and self.pending.action == "clan_games_accept"

    def back(self, frame, *, reason):
        assert frame is self.last_snapshot and frame.scene == "goal_panel"
        self.actions.append(reason)
        self.zone = {"panel": "list", "list": "home"}[self.zone]

    def choose_activity(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs["deadline"] > time.monotonic()
        assert "synthetic" not in json.dumps(kwargs, default=str)
        cards = [dict(id=k, **{key: value for key, value in item.items() if key not in {"bbox", "estimated_sec"}})
                 for k, item in kwargs["candidates"].items()]
        choice = "C1" if self.page == "board" and not kwargs["context"]["read_only"] else None
        return self.edit_reply(dict(page=self.page, choice=choice, cards=cards, reason="verified"))

    def battle(self):
        assert self.zone == "home" and self.page == "active"
        self.pending.check()
        self.fights += 1
        self.searches_left -= 1
        self.page, self.score, self.progress = self.transitions.pop(0)
        return dict(returned_home=True, inventory_reconciled=True, rounds_completed=1, battle_id=str(self.fights))

    def run(self, mode="continuous", battle=None, **overrides):
        task = dict(kind="clan_games", games_mode=mode, max_battles=5, max_challenges=3,
                    max_duration_sec=1800, max_stalled_battles=2, personal_target=None,
                    goal=NS(target=None))
        task.update(overrides)
        evidence = []
        result = games.run_clan_games(self, NS(**task), battle=battle or self.battle, evidence=evidence)
        assert self.zone == "home" and result["returned_home"]
        assert len(evidence) == len(set(evidence))
        json.dumps(result)
        return result


@pytest.fixture
def replay(tmp_path, monkeypatch):
    device = Replay(tmp_path)
    monkeypatch.setattr(nav, "time", NS(monotonic=time.monotonic, sleep=lambda _: None))
    monkeypatch.setattr(games, "_client", lambda session: device)
    monkeypatch.setattr(nav, "calendar_point", lambda *a: (314, 674))
    return device


def test_read_only_unconfigured_sampling_never_calls_model(replay):
    (replay.root / "reports" / "clan-games.local.json").unlink()
    result = replay.run("read_only")
    assert result["reason"] == "calibration_required" and result["personal_score"] == 0
    assert not replay.calls and not replay.fights
    assert len(replay.actions) == 4


def test_verified_icon_board_only_proves_personal_counters(replay, monkeypatch):
    from autococ import clan_games_scene as scene
    (replay.root / "reports" / "clan-games.local.json").unlink()
    observed = scene.Reading("active", 2200, 10000, 255600, progress=0)
    monkeypatch.setattr(scene, "observed_board", lambda f: observed if replay.zone == "panel" else None)
    monkeypatch.setattr(scene, "observed_progress", lambda f: (0, 5))
    def inspect(navigator, frame, board, progress):
        assert board == observed and progress == (0, 5)
        navigator.close(frame)
        return dict(objective="win_streak", target=5, progress=0, points=800, countdown=5400)
    monkeypatch.setattr(nav.Navigator, "read_current", inspect)
    read = replay.run("read_only")
    assert read["status"] == "succeeded" and read["read_scope"] == "observed_counters"
    assert read["ineligible_reason"] == "requires_win_streak" and read["observed_task"]["points"] == 800
    assert (read["personal_score"], read["personal_cap"]) == (2200, 10000)
    assert (read["progress"], read["progress_target"]) == (0, 5)
    assert not read["calibrated"] and not read["candidates"] and read["challenge"] is None
    assert replay.run("current")["reason"] == "calibration_required"
    assert replay.run("continuous")["reason"] == "calibration_required"
    assert not replay.calls and not replay.fights and not replay.pending.action


def test_active_inspection_requires_same_ratio_in_both_frames(replay, monkeypatch):
    from autococ import clan_games_scene as scene
    replay.zone = "panel"
    navigator = nav.Navigator(replay, None, [])
    first = navigator.observe("first")
    reading = scene.Reading("active", 2200, 10000, 255600, progress=0)
    monkeypatch.setattr(scene, "observed_board", lambda f: reading)
    monkeypatch.setattr(scene, "observed_progress", lambda f: (0, 5 if f is first else 10))
    with pytest.raises(FlowError, match="changed before"):
        navigator.inspect_current(first)
    assert not replay.actions


def timed_list():
    return [entry("活动", [608, 34, 672, 76]), entry("X", [1032, 32, 1077, 74], .945),
            entry("部落竞赛", [216, 274, 290, 302]), entry("剩余时间：7小时36分钟", [824, 268, 1054, 303]),
            entry("打开", [928, 419, 966, 446]), entry("其他活动", [221, 488, 418, 514]),
            entry("剩余时间：", [823, 488, 910, 514]), entry("8小时", [946, 482, 1054, 518]),
            entry("123456", [1099, 22, 1219, 52]), entry("1-234-567", [1118, 70, 1220, 100]),
            entry("2345", [1128, 122, 1219, 148]), entry("123", [1157, 172, 1221, 200])]


@pytest.mark.parametrize("fault", ["", "short", "past", "long", "extra", "prefix", "offset", "confidence",
                                   "day", "misplaced", "one", "other", "payment", "amount", "minus", "duplicate",
                                   "panel", "repeat", "cloud", "cancel", "button"])
def test_merged_clan_clock_is_only_a_passive_anchor(fault):
    from autococ import tool_campaign as c
    data = timed_list()
    frame = SceneSnapshot("unknown", 0, None, dict(ocr=data, event_panel={"events": True}))
    balances = dict(gold=123456, elixir=1234567, dark_elixir=2345, gems=123)
    times = {"short": "剩余时间:1小时1分", "past": "剩余时间：0小时0分钟", "long": "剩余时间：24小时8分",
             "extra": "剩余时间：3小时40分钟续时", "prefix": "剩余：2小时18分钟", "day": "剩余时间：1天2小时"}
    if fault in times:
        data[3]["text"] = times[fault]
    if fault == "offset":
        data[3]["bbox"][0] = 790
    if fault == "confidence":
        data[3]["confidence"] = .94
    if fault == "misplaced":
        data[3]["bbox"][1:4:2] = [300, 330]
    if fault == "one":
        del data[5:8]
    if fault == "other":
        data[2]["text"] = "另外的活动"
    if fault == "payment":
        data.append(entry("支付", [750, 420, 850, 450]))
    if fault == "amount":
        balances["elixir"] += 1
    if fault == "minus":
        data[9]["text"] = "-1234567"
    if fault == "duplicate":
        data.append(dict(data[3]))
    if fault == "panel":
        frame.observations["event_panel"] = None
    if fault == "repeat":
        frame.observations["repeated_pixels"] = True
    if fault == "cloud":
        frame.observations["cloud_cover"] = dict(obscured=True)
    if fault == "cancel":
        frame.observations["surrender_dialog"] = dict(active=True)
    if fault == "button":
        data[4]["text"] = "领取"
    if fault in ("", "short"):
        assert nav.safe_event_list(frame) and len(nav._event_rows(frame)) == 2
        assert c._list_exit_target(frame, balances) == nav.open_control(frame)
    else:
        with pytest.raises((c.REFUSED, FlowError)):
            c._list_exit_target(frame, balances)


@pytest.mark.parametrize("fault", ["ok", "high", "wrong", "weak", "size", "missing", "multiple",
                                   "low", "offset", "mismatch", "extra", "prompt", "no_reader", "no_image"])
def test_dim_event_balance_needs_unambiguous_native_digits(monkeypatch, fault):
    from autococ import images, tool_campaign as c
    data = timed_list()
    data[9]["confidence"] = {"high": .96, "low": .89}.get(fault, .944)
    if fault == "offset":
        data[9]["bbox"][0] = 1111
    if fault == "mismatch":
        data[9]["text"] = "1-234-568"
    if fault == "extra":
        data.append(dict(data[9]))
    if fault == "prompt":
        data.append(entry("支付", [750, 420, 850, 450]))
    frame = SceneSnapshot("unknown", 0, None, dict(ocr=data, event_panel={"events": True}))
    balances = dict(gold=123456, elixir=1234567, dark_elixir=2345, gems=123)
    shape = (720, 1280, 3) if fault == "size" else (1440, 2560, 3)
    monkeypatch.setattr(images, "read_frame", lambda _: None if fault == "no_image" else np.zeros(shape))

    def read(image):
        assert image.shape == (74, 226, 3)
        row = NS(text="1234568" if fault == "wrong" else "1234567", confidence=.97 if fault == "weak" else .99)
        return [row]*{"missing": 0, "multiple": 2}.get(fault, 1)

    provider = None if fault == "no_reader" else NS(recognize_line_image=read)
    if fault in ("ok", "high"):
        assert c._list_exit_target(frame, balances, provider=provider) == nav.open_control(frame)
    else:
        with pytest.raises(FlowError):
            c._list_exit_target(frame, balances, provider=provider)


@pytest.mark.parametrize("fault", ["", "clock", "label", "wrong_row", "offset", "duration", "weak", "missing",
                                   "repeat", "extra", "confirm", "purchase", "open", "gems", "bottom", "shift"])
def test_first_scroll_requires_two_timed_rows_and_bottom_heading(fault):
    from autococ import tool_campaign as c
    data = timed_list()[:2] + [
        entry("活动预告", [214, 181, 290, 208]), entry("剩余时间：", [826, 181, 912, 208]),
        entry("2天1小时", [947, 176, 1054, 209]), entry("突袭周末", [216, 394, 290, 420]),
        entry("剩余时间：3小时27分钟", [825, 390, 1054, 420]), entry("部落竞赛", [216, 608, 290, 634]),
    ] + timed_list()[8:]
    balances = dict(gold=123456, elixir=1234567, dark_elixir=2345, gems=123)
    frame = SceneSnapshot("unknown", 0, None, dict(ocr=data, event_panel={"events": True}))
    if fault == "clock":
        data[6]["text"] = "剩余时间：0小时0分"
    if fault == "label":
        data[5]["text"] = "其他活动"
    if fault == "wrong_row":
        data[6]["bbox"] = [825, 384, 1054, 412]
    if fault == "offset":
        data[5]["bbox"][0] = 190
    if fault == "duration":
        data[6]["text"] = "剩余时间：3小时60分钟"
    if fault == "weak":
        data[6]["confidence"] = .94
    if fault == "missing":
        del data[3]
    if fault == "repeat":
        data.append(data[6].copy())
    if fault == "extra":
        data.append(data[7].copy())
    if fault == "confirm":
        data.append(entry("确认", [670, 438, 728, 465]))
    if fault == "purchase":
        data.append(entry("购买宝石", [670, 438, 781, 465]))
    if fault == "open":
        data.append(entry("打开", [928, 650, 966, 677]))
    if fault == "gems":
        balances["gems"] += 1
    if fault == "bottom":
        data[7]["text"] = "部落冲突"
    if fault == "shift":
        data[7]["bbox"] = [216, 598, 290, 620]
    if not fault:
        assert nav.event_list(frame) and nav.safe_event_list(frame)
        assert c._list_exit_target(frame, balances) == ("partial", 194, 407, 621)
        with pytest.raises(FlowError):
            nav.open_control(frame)
    else:
        with pytest.raises(FlowError):
            c._list_exit_target(frame, balances)


def _first_events():
    return listing()[:2] + [
        entry("X", [1031, 32, 1077, 75]),
        entry("1宝石哥布林研究工人", [220, 348, 381, 372]),
        entry("剩余时间：", [824, 348, 909, 372]), entry("13天", [999, 342, 1054, 374]),
        entry("Clash圣诞节到啦！1宝石哥布林研究工人也来为", [570, 386, 1026, 416])]


def test_real_list_geometry_needs_two_timers_for_lower_confidence_passive_x():
    lines = [entry("活动", [608, 34, 672, 76]), entry("X", [1031, 32, 1077, 75], .934),
             entry("突袭周末", [215, 243, 290, 267]), entry("剩余时间：", [826, 243, 917, 267]),
             entry("2天22小时", [936, 238, 1053, 268]), entry("部落竞赛", [217, 457, 290, 482]),
             entry("剩余时间：", [826, 456, 913, 483]), entry("2天23小时", [936, 452, 1054, 482]),
             entry("打开", [928, 601, 967, 628])]
    frame = SceneSnapshot("village", .9, None, {"ocr": lines})
    assert nav.safe_event_list(frame) and nav.open_control(frame) == (948, 614)
    del lines[2:5]
    assert not nav.event_list(frame) and not nav.safe_event_list(frame)


def test_scroll_before_games_and_recheck_moving_button(replay, monkeypatch):
    first = _first_events()
    next_page = listing()
    swipes = []
    monkeypatch.setitem(Replay.observe.__globals__, "listing", lambda: next_page if swipes else first)
    replay.swipe_event_list = lambda frame: swipes.append(frame)
    assert replay.run("read_only")["reason"] == "board_read"
    assert len(swipes) == 1 and nav.safe_event_list(swipes[0])
    assert replay.actions == ["Open event list", "View Clan Games", "Close Clan Games", "Close event list"]


@pytest.mark.parametrize("extra", [entry("支付", [820, 201, 927, 223]),
                                   entry("1宝石哥布林研究工人", [910, 420, 1055, 445]),
                                   entry("1宝石", [226, 348, 277, 372])])
def test_passive_header_does_not_allow_payment_or_misplaced_banner(replay, monkeypatch, extra):
    first = _first_events() + [extra]
    monkeypatch.setitem(Replay.observe.__globals__, "listing", lambda: first)
    with pytest.raises(FlowError, match="Unsafe games screen"):
        replay.run("read_only")
    assert replay.actions == ["Open event list"]


def test_initial_event_zoom_settles_before_the_first_list_capture(replay, monkeypatch):
    settled = []
    ready = listing()
    moving = _first_events() + [entry("1宝石哥布林研究工人", [180, 346, 357, 372])]
    monkeypatch.setattr(nav.time, "sleep", lambda sec: settled.append((tuple(replay.actions), sec)))
    monkeypatch.setitem(Replay.observe.__globals__, "listing",
                        lambda: ready if any(a == ("Open event list",) and s >= .5
                                             for a, s in settled) else moving)
    assert replay.run("read_only")["reason"] == "board_read"
    assert replay.actions.count("Open event list") == 1
    assert replay.actions.count("View Clan Games") == 1


def test_scroll_stops_on_unchanged_listing(replay, monkeypatch):
    first, swipes = _first_events(), []
    monkeypatch.setitem(Replay.observe.__globals__, "listing", lambda: first)
    replay.swipe_event_list = lambda frame: swipes.append(frame)
    with pytest.raises(FlowError, match="visible events"):
        replay.run("read_only")
    assert len(swipes) == 1 and replay.actions == ["Open event list"]


def test_moving_event_button_cannot_authorize_tap(replay, monkeypatch):
    earlier, later = listing(), listing()
    later[4]["bbox"] = [925, 260, 966, 290]
    frames = iter([earlier, later, earlier, later])
    monkeypatch.setitem(Replay.observe.__globals__, "listing", lambda: next(frames))
    with pytest.raises(FlowError, match="moved"):
        replay.run("read_only")
    assert replay.actions == ["Open event list"]


def test_coasting_event_list_requires_two_settled_observations(replay, monkeypatch):
    earlier, settled = listing(), listing()
    earlier[4]["bbox"] = [925, 284, 966, 315]
    frames = iter([earlier, settled, settled, settled])
    monkeypatch.setitem(Replay.observe.__globals__, "listing", lambda: next(frames))
    assert replay.run("read_only")["reason"] == "board_read"
    assert replay.actions.count("View Clan Games") == 1


def test_read_only_returns_cards_without_action(replay):
    result = replay.run("read_only")
    assert result["reason"] == "board_read" and result["personal_target"] == 500
    assert list(result["candidates"]) == ["C1"]
    assert replay.calls[0]["context"]["read_only"] and not replay.fights and len(replay.actions) == 4


@pytest.mark.parametrize("page", ["closed", "expired", "ineligible", "rewards"])
def test_inactive(replay, page):
    replay.page = page
    assert replay.run()["reason"] == page
    assert not replay.calls and len(replay.actions) == 4


def test_current_empty(replay):
    assert replay.run("current")["reason"] == "no_active_challenge"
    assert not replay.calls


@pytest.mark.parametrize("card", [GOLD, ELIXIR, DESTRUCTION])
def test_current_progress_then_completion(replay, card):
    replay.card, replay.page = card, "active"
    replay.transitions = [("active", 0, 25), ("completed", 100, 0)]
    result = replay.run("current")
    assert result["challenges_completed"] == 1 and result["battles"] == 2 and result["personal_score"] == 100
    assert result["challenges_accepted"] == 0 and len(replay.calls) == 1
    assert [e["points_added"] for e in result["history"] if "battle_id" in e] == [0, 100]


def test_accept_one_delayed_and_cap(replay):
    replay.score = 450
    replay.accept_delay = 2
    replay.transitions = [("board", 500, 0)]
    result = replay.run("accept_one")
    assert result["challenges_accepted"] == 1 and result["history"][-1]["points_added"] == 50
    assert replay.actions.count("Accept verified Clan Games challenge") == 1
    assert not replay.pending.path.exists()


def test_two_cards_and_stop_on_personal_target(replay):
    replay.transitions = [("board", 100, 0), ("board", 200, 0)]
    result = replay.run(personal_target=175)
    assert result["reason"] == "personal_target_reached" and result["personal_score"] == 200
    assert result["challenges_accepted"] == result["challenges_completed"] == replay.fights == 2
    assert len({c["request_id"] for c in replay.calls}) == 4
    assert [c["context"]["remaining_points"] for c in replay.calls] == [175, 175, 75, 75]


def test_already_done(replay):
    replay.score = 200
    assert replay.run(personal_target=200)["reason"] == "personal_target_reached"
    assert not replay.calls and not replay.fights and len(replay.actions) == 4


def test_pending_survives_restart_no_new_input(replay):
    replay.accept_delay = 9
    with pytest.raises(FlowError, match="unconfirmed"):
        replay.run()
    assert replay.pending.path.exists() and not replay.fights
    initial = replay.actions.copy()
    replay.pending = PendingAction(replay.pending.path, "restart")
    with pytest.raises(FlowError, match="Previous"):
        replay.run()
    assert initial == replay.actions and initial.count("Accept verified Clan Games challenge") == 1


def test_expired_restart_no_input(replay):
    replay.profile["ends_at"] = int(time.time()) - 1
    replay.save()
    with pytest.raises(FlowError, match="out-of-period"):
        replay.run()
    assert not replay.actions


@pytest.mark.parametrize("before,after", [(10, ("active", 0, 5)), (0, ("board", 0, 0)),
                                          (0, ("completed", 101, 0)), (0, ("active", 100, 10))])
def test_conflicting_progress_stops(replay, before, after):
    replay.page, replay.progress = "active", before
    replay.transitions = [after]
    with pytest.raises(FlowError):
        replay.run()
    assert replay.fights == 1


def test_stalled_challenge_stops(replay):
    replay.page = "active"
    replay.transitions = [("active", 0, 0)] * 2
    result = replay.run()
    assert (result["status"], result["reason"], replay.fights) == ("failed", "challenge_stalled", 2)


@pytest.mark.parametrize("condition", ["一场", "累计使用雷龙", "累计获胜", "累计获得一星"])
def test_unsupported_conditions(replay, condition):
    replay.card = GOLD.replace("累计", condition)
    assert replay.run()["reason"] == "no_feasible_challenge"
    assert not replay.calls and not replay.fights


def test_replaced_after_model(replay):
    def replace_card(reply):
        replay.card = ELIXIR
        return reply

    replay.edit_reply = replace_card
    with pytest.raises(FlowError, match="changed"):
        replay.run()
    assert len(replay.actions) == 2 and not replay.pending.path.exists()


def test_replaced_detail(replay):
    replay.modify = lambda data: [dict(row, text=ELIXIR) if replay.page == "detail" and row["text"] == GOLD
                                  else row for row in data]
    with pytest.raises(FlowError, match="changed"):
        replay.run()
    assert not replay.pending.path.exists() and not replay.fights


@pytest.mark.parametrize("kind", ["timeout", "stopped", "extra", "invalid", "win"])
def test_unsafe_reply(replay, kind):
    def reply(result):
        if kind == "timeout":
            raise FlowError("timeout")
        if kind == "stopped":
            replay.stopped = True
        if kind == "extra":
            result["cards"] *= 2
        if kind == "invalid":
            result["choice"] = "C9"
        if kind == "win":
            result["cards"][0]["requires_win"] = True
        return result

    replay.edit_reply = reply
    with pytest.raises(StopRequested if kind == "stopped" else FlowError):
        replay.run()
    assert not replay.pending.path.exists() and len(replay.actions) == 2


def test_failed_battle_never_retried(replay):
    replay.page = "active"

    def fail():
        replay.fights += 1
        raise FlowError("unsettled")

    with pytest.raises(FlowError, match="unsettled"):
        replay.run(battle=fail)
    assert replay.fights == 1


def test_return_unclear(replay):
    replay.page = "active"
    replay.edit_reply = lambda reply: setattr(replay, "bad_return", True) or reply
    with pytest.raises(FlowError, match="transition"):
        replay.run()
    assert replay.fights == 0


@pytest.mark.parametrize("option", ["no_estimate", "no_budget", "no_ai", "no_release"])
def test_no_authorization_or_budget(replay, option):
    if option == "no_estimate":
        replay.profile["estimates"] = {}
    elif option == "no_budget":
        replay.searches_left = 0
    elif option == "no_ai":
        replay.config.hybrid_ai.activity_enabled = False
    else:
        replay.profile["actions_verified"] = False
    replay.save()
    assert replay.run()["status"] == "skipped"
    assert len(replay.actions) == 4 and not replay.fights


def test_extra_score_or_changed_identity(replay):
    replay.zone = "panel"
    for row in [entry("100/200", [251, 120, 440, 132]), entry("other", [140, 140, 160, 174])]:
        frame = replay.observe("test")
        frame.observations["ocr"].append(row)
        with pytest.raises(FlowError):
            read_panel(frame, Profile.load(replay))


def test_listing_rejects_second_timer_or_duplicate_open():
    for extra in [entry("2小时", [750, 170, 810, 200]), entry("打开", [880, 201, 950, 235])]:
        frame = SceneSnapshot("unknown", .1, None, {"ocr": listing() + [extra]})
        with pytest.raises(FlowError):
            nav.open_control(frame)



def test_delayed_score_never_starts_another_battle(replay):
    replay.page = "active"
    replay.transitions = [("board", 0, 0)]
    reads = 0

    def lag(ocr):
        nonlocal reads
        if replay.fights:
            reads += 1
            if reads == 1:
                replay.score = 100
        return ocr

    replay.modify = lag
    assert replay.run(personal_target=100)["reason"] == "personal_target_reached"
    assert replay.fights == 1 and reads >= 3


def test_challenge_denominator_is_not_personal_target(replay):
    replay.page = "active"
    result = replay.run(goal=NS(target=12345))
    assert result["reason"] == "challenge_target_mismatch" and result["personal_target"] == 500
    assert not replay.fights and not replay.calls


def test_battle_limit_stops_before_next_acceptance(replay):
    replay.transitions = [("board", 100, 0)]
    result = replay.run(max_battles=1)
    assert result["status"] == "skipped" and result["challenges_accepted"] == 1 and replay.fights == 1


def test_challenge_limit_includes_existing(replay):
    replay.page = "active"
    replay.transitions = [("board", 100, 0)]
    result = replay.run(max_challenges=1)
    assert result["reason"] == "challenge_limit" and result["challenges_accepted"] == 0


def test_unverified_return_receipt_is_terminal(replay):
    replay.page = "active"
    with pytest.raises(FlowError, match="receipt"):
        replay.run(battle=lambda: dict(returned_home=False))
    assert replay.zone == "home" and len(replay.calls) == 1


def test_pending_guard_veto_before_accept(replay):
    def veto(action):
        assert action == "clan_games_accept"
        raise FlowError("no budget")

    replay.pending.before_begin = veto
    with pytest.raises(FlowError, match="no budget"):
        replay.run()
    assert "Accept verified Clan Games challenge" not in replay.actions and not replay.pending.action


@pytest.mark.parametrize("change", ["danger", "stale", "period", "score", "account", "progress", "clock"])
def test_ambiguity_never_issues_sensitive_input(replay, change):
    replay.page = "active"

    def modify(ocr):
        if change == "danger":
            ocr.append(entry("花费宝石", [500, 600, 700, 642], confidence=.6))
        if change == "score":
            ocr.append(entry("1/2", [241, 83, 270, 119], confidence=.5))
        if change == "period":
            ocr[4]["text"] = "竞赛剩余时间2小时"
        if change == "account":
            ocr[1]["text"] = "other"
        if change == "progress":
            ocr[-2]["text"] = "挑战进度10/100"
        if change == "clock":
            ocr[-1]["text"] = "挑战剩余时间0秒"
        return ocr

    replay.modify = modify
    if change == "stale":
        observe = replay.observe

        def stale(label):
            frame = observe(label)
            frame.observations["observed_at_monotonic"] -= 100
            return frame

        replay.observe = stale
    with pytest.raises(FlowError):
        replay.run()
    assert not replay.calls and not replay.fights and not replay.pending.action


def test_changed_task_during_battle(replay):
    replay.page = "active"
    replay.transitions = [("active", 0, 50)]

    def swap():
        result = replay.battle()
        replay.card = ELIXIR
        return result

    with pytest.raises(FlowError, match="changed"):
        replay.run(battle=swap)
    assert replay.fights == 1


def test_missing_card_is_recognition_only(replay):
    replay.card = "指定兵种"
    assert replay.run("read_only")["candidates"] == {}
    assert replay.calls[0]["candidates"] == {} and replay.calls[0]["context"]["read_only"]


def test_late_model_response_stops_before_inspection(replay, monkeypatch):
    now = time.monotonic()
    monkeypatch.setattr(games, "time", NS(monotonic=lambda: now, time=time.time))

    def delayed(result):
        nonlocal now
        now += 21
        return result

    replay.edit_reply = delayed
    with pytest.raises(FlowError, match="Late"):
        replay.run()
    assert len(replay.actions) == 2 and not replay.pending.action



def test_model_can_choose_second_verified_card(replay):
    replay.second = ELIXIR
    replay.edit_reply = lambda data: {**data, "choice": "C2" if data["page"] == "board" else None}
    replay.transitions = [("board", 100, 0)]
    result = replay.run("accept_one")
    assert result["history"][-1]["challenge"]["objective"] == "loot_elixir"
    assert replay.calls[0]["candidates"]["C2"]["estimated_sec"] == 360
    assert set(replay.calls[1]["candidates"]) == {"C2"}


def test_stale_active_after_accept_keeps_pending(replay):
    replay.modify = lambda data: [dict(row, text="挑战剩余时间1小时") if "挑战剩余" in row["text"]
                                  else row for row in data]
    with pytest.raises(FlowError, match="unconfirmed"):
        replay.run()
    assert replay.pending.action == "clan_games_accept" and not replay.fights


def test_queue_and_protocol_offline(tmp_path, monkeypatch):
    """Real queue guard, budget, activity schema and ticket. No device, network or OCR."""
    from autococ import deepseek_protocol
    from autococ.deepseek_client import DeepSeekClient, HybridAIConfig
    from autococ.hybrid_queue import games_task
    from autococ.reporting import TaskResult
    from autococ.routine_config import TaskSpec

    session = Replay(tmp_path)
    balance = dict(gold=100000, elixir=10, dark_elixir=10, gems=0)
    observe = session.observe

    def observe_with_inventory(label):
        snap = observe(label)
        if snap.scene == "village":
            snap.observations["resources"] = balance.copy()
        return snap

    def offline_transport(payload, ticket, key_env):
        assert ticket.kind == "activity"
        card = dict(id="C1", objective="loot_gold", village="home", mode="multiplayer", target=100000,
                    points=100, duration_sec=7200, cumulative=True, requires_win=False)
        answer = dict(page=session.page, choice="C1" if session.page == "board" else None,
                      cards=[card], reason="verified")
        return json.dumps(dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(answer)))]))

    session.observe = observe_with_inventory
    session.transitions = [("board", 100, 0), ("board", 200, 0)]
    session.config.stop = NS(max_runs=10)
    session.config.battle = NS(strategy="two_edge")
    session.config.hybrid_ai = HybridAIConfig(activity_enabled=True)
    session._hybrid_client = DeepSeekClient(session.config.hybrid_ai, transport=offline_transport, session=session)
    monkeypatch.setattr(nav, "calendar_point", lambda *a: (314, 674))
    monkeypatch.setattr(deepseek_protocol, "render", lambda *a: b"offline")
    runner = NS(balance=balance, initial=balance.copy(), _check_stop=lambda: None)
    stats = NS(battles_completed=0)

    def execute(task, n, progress):
        assert progress["personal_score"] == n * 100 and progress["challenge"]["target"] == 100000
        stats.battles_completed += 1
        return TaskResult(task.id, "succeeded", "offline", metrics=session.battle(),
                          evidence=[session.last_snapshot.screenshot_path]), True

    task = TaskSpec("games", "clan_games", games_mode="continuous", personal_target=200, max_challenges=3)
    result = games_task(runner, session, task, time.monotonic(), stats, execute)
    assert result.status == "succeeded" and result.metrics["challenges_completed"] == 2
    assert result.metrics["battle_ids"] == ["1", "2"] and result.metrics["personal_score"] == 200
    assert len(session._hybrid_client.records) == 4 and not session.pending.action


def calendar_image(path, point=(627, 1348), *, top=0, damage=False):
    # Public repository template only. No live frames or identity data.
    icon = cv2.resize(nav.read_frame(nav.TEMPLATE), (84, 70), interpolation=cv2.INTER_LINEAR)
    icon[:top] = 0
    if damage:
        icon[30] = 0
    pixels = np.zeros((1440, 2560, 3), dtype=np.uint8)
    x, y = point
    pixels[y-35:y+35, x-42:x+42] = icon
    assert cv2.imwrite(str(path), pixels)


@pytest.mark.parametrize("y,top", [(1347, 0), (1348, 3)])
def test_calendar_whole_and_core_same_location(tmp_path, y, top):
    path = tmp_path / "home.png"
    calendar_image(path, (627, y), top=top)
    assert nav.calendar_point(Replay(tmp_path), NS(screenshot_path=path)) == (314, 674)


@pytest.mark.parametrize("case,reason", [
    ("shifted", "position"), ("old_position_weak", "whole icon"), ("weak", "whole icon"),
    ("damaged", "interior"), ("version", "version"), ("build", "version"), ("size", "resolution"),
])
def test_calendar_bad_evidence_before_any_tap(tmp_path, case, reason):
    session = Replay(tmp_path)
    point = {"shifted": (635, 1348), "old_position_weak": (627, 1347)}.get(case, (627, 1348))
    path = tmp_path / "1.png"
    calendar_image(path, point, top={"weak": 6, "old_position_weak": 3}.get(case, 0),
                   damage=case == "damaged")
    if case == "version":
        session.client_version = "18.647.2"
    if case == "build":
        session.client_version_code += 1
    if case == "size":
        assert cv2.imwrite(str(path), np.zeros((720, 1280, 3), dtype=np.uint8))
    with pytest.raises(FlowError, match=reason):
        nav.Navigator(session, None, []).open()
    assert not session.actions and not session.pending.action


@pytest.mark.parametrize("mode,quantity,expected", [
    ("current", 100000, 1), ("current", 50000, 0), ("accept_one", 100000, 0),
])
def test_comparison_never_uses_a_second_battle_or_an_unrequested_active_card(replay, mode, quantity, expected):
    replay.campaign_trial = True
    replay.page = "active"
    replay.profile["estimates"]["loot_gold"][0] = quantity
    replay.save()
    replay.transitions = [("completed", 100, 0)]
    result = replay.run(mode, max_battles=1)
    assert replay.fights == expected and result["challenges_completed"] == expected
    assert result["challenges_accepted"] == 0 and len(replay.calls) == expected


@pytest.mark.parametrize("fault", ["", "other_panel", "stale", "pending", "changed"])
def test_exhausted_calendar_only_backs_out_of_stable_safe_list(replay, monkeypatch, fault):
    def frame(i):
        lines = _first_events()
        if fault == "changed" and i == 2:
            lines = listing()
        return SceneSnapshot("unknown", .9, f"frame-{i}", dict(ocr=lines, frame_id=str(i),
                             event_panel=fault != "other_panel", buttons=[], repeated_pixels=fault == "stale"))
    first, second = frame(1), frame(2)
    replay.zone = "list"
    replay.last_snapshot = second
    if fault == "pending":
        replay.pending.begin("battle")
    agent = nav.Navigator(replay, None, [])
    monkeypatch.setattr(agent, "wait", lambda *a: NS(scene="village"))
    if fault:
        with pytest.raises(FlowError):
            agent.leave_exhausted(first, second)
        assert not replay.actions
    else:
        agent.leave_exhausted(first, second)
        assert replay.actions == ["Close event list"] and replay.zone == "home"
