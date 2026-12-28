"""League recap recovery has a single free action, separate from any search."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import league_menu as league, tool_campaign as c
from autococ.scene import SceneSnapshot


def recap(monkeypatch):
    image = np.zeros((720, 1280, 3), np.uint8)
    for x, y, right, bottom in league.ANCHORS:
        image[y:bottom:2, x:right] = 110
    crop = image[50:95, 1215:1260]
    crop[1:43, :44] = (15, 25, 210)
    crop[6:38, 5:39] = 0
    yy, xx = np.mgrid[:45, :45]
    cross = (abs(xx-yy) <= 2) | (abs(xx+yy-44) <= 2)
    crop[cross & (yy >= 6) & (yy < 38)] = 255
    monkeypatch.setattr(league, "image_at", lambda path: image)
    words = ["X", "联赛介绍", "总榜单", "我的部落", "本期联赛相关信息介绍", "本次联赛奖励已准备完毕！",
             "12", "图标", "返回", "下一页"]
    ocr = [dict(bbox=area, text=word, confidence=.98) for word, (_, area) in zip(words, league.FIELDS, strict=True)]
    obs = dict(buttons=[], ocr=ocr, source_resolution=[2560, 1440], baseline_resolution=[1280, 720])
    return SceneSnapshot("unknown", 0, Path("page.png"), obs), image


def test_recap_matches_only_this_menu_and_an_independent_close(monkeypatch):
    frame, image = recap(monkeypatch)
    point, text = league.panel(frame)
    assert point == [1237, 72]
    verified = replace(frame, scene="league_recap", confidence=.98)
    assert league.target(verified, (image, text)) == (point, league.CLOSE)
    with pytest.raises(c.REFUSED):
        league.target(frame, (image, text))
    with pytest.raises(c.REFUSED):
        league.target(verified, (image, text[:-1]))
    frame.observations["ocr"].pop(7)
    assert league.panel(frame, entering=True)[0] == point
    with pytest.raises(c.REFUSED):
        league.panel(frame)


@pytest.mark.parametrize("change", ["cross", "absent", "button", "buttons", "resolution", "repeated", "cloud",
                                    "conflict", "dialog", "payment", "tap", "body", "confidence", "duplicate",
                                    "next", "x_color", "x_shape", "x_shift", "account", "disconnect"])
def test_other_controls_and_risky_overlays_are_rejected(monkeypatch, change):
    frame, image = recap(monkeypatch)
    obs = frame.observations
    rows = obs["ocr"]
    if change == "cross":
        rows[0]["text"] = "+"
    if change == "absent":
        rows.pop()
    if change == "button":
        rows[0]["bbox"] = (955, 100, 990, 140)
    if change == "buttons":
        obs["buttons"] = [{"name": "confirm"}]
    if change == "resolution":
        obs["source_resolution"] = [1280, 720]
    if change == "repeated":
        obs["repeated_pixels"] = True
    if change == "cloud":
        obs["cloud_cover"] = {"obscured": True}
    if change == "conflict":
        obs["account_in_use"] = {}
    if change == "dialog":
        obs["surrender_dialog"] = {}
    if change == "payment":
        rows[1]["text"] = "联赛支付"
    if change == "tap":
        rows[7]["text"] = "领取"
    if change == "body":
        rows[5]["text"] = "本次充值奖励已准备完毕！"
    if change == "confidence":
        rows[2]["confidence"] = .94
    if change == "duplicate":
        rows[-1] = rows[0]
    if change == "next":
        rows[-1]["text"] = "去购买"
    if change == "x_color":
        image[:, :, 2] = 0
    if change == "x_shape":
        image[56:88, 1220:1254] = 0
        image[65:75, 1221:1253] = 255
    if change == "x_shift":
        image[:] = np.roll(image, 35, axis=0)
    if change == "account":
        frame = replace(frame, scene="account_in_use")
    if change == "disconnect":
        frame = replace(frame, scene="disconnected")
    with pytest.raises((c.REFUSED, ValueError)):
        league.panel(frame)


def test_only_idle_over_the_original_recap_can_reload(monkeypatch):
    frame, image = recap(monkeypatch)
    frame = replace(frame, scene="disconnected", confidence=.99)
    image[:] = np.random.default_rng(21).integers(0, 255, size=image.shape, dtype=np.uint8)
    ref = image.copy()
    retry = Mock(return_value=[400, 411])
    monkeypatch.setattr(league.recovery, "reload_point", retry)
    with pytest.raises(c.REFUSED):
        league.target(frame, (ref, []))
    image[:] = (ref*.4).astype(np.uint8)
    assert league.target(frame, (ref, [])) == ([400, 411], league.RELOAD)
    image[45:98, 1210:1267] = 0
    with pytest.raises(c.REFUSED):
        league.target(frame, (ref, []))
    retry.side_effect = c.REFUSED("different dialog")
    image[:] = (ref*.4).astype(np.uint8)
    with pytest.raises(c.REFUSED):
        league.target(frame, (ref, []))


@pytest.mark.parametrize("options", [dict(games="current"), dict(allow_games=True), dict(allow_scout=True),
                                     dict(replace_failed="bad"), dict(unpaid="bad"), dict(project_frames=True),
                                     dict(close_detail="bad"), dict(live=True), dict(reviewed="bad")])
def test_isolated_stage_does_not_admit_other_operations(tmp_path, monkeypatch, options):
    monkeypatch.setattr(c, "directory", lambda: tmp_path)
    with pytest.raises(c.REFUSED):
        c.run(league.STAGE, tmp_path, check_ledger=True, **options)


def test_failed_input_retains_its_irreversible_intent(tmp_path, monkeypatch):
    old = tmp_path/"retested-old.json"
    old.write_bytes(b"result")
    folder = tmp_path/"review-run"
    folder.mkdir()
    summary = folder/"summary.json"
    summary.write_bytes(b"summary")
    info = dict(reviewed="run", origin=dict(previous="old", result=c.digest(old)), receipt=c.digest(summary))
    session = Mock(directory=tmp_path/"attempt")
    frames = [SimpleNamespace(screenshot_path=tmp_path/f"{i}.png",
                              observations=dict(observed_at_monotonic=i)) for i in (1, 2)]
    for frame in frames:
        frame.screenshot_path.write_bytes(frame.screenshot_path.name.encode())
    session.observe.side_effect = frames
    monkeypatch.setattr(league, "target", lambda *_: ([1237, 72], league.CLOSE))
    monkeypatch.setattr(league, "proof", lambda *_: (None, info, None))
    session.tap.side_effect = RuntimeError("uncertain")
    with pytest.raises(RuntimeError):
        league.dismiss(session, tmp_path, info, None)
    assert (tmp_path/"league-return-run-intent.json").exists()
    assert not (tmp_path/"league-return-run-returned.json").exists()
    session.tap.assert_called_once()
    with pytest.raises(c.REFUSED):
        league.available(tmp_path, info)


def transcript():
    run = "20260714-123456-000001-abcdef01"
    initial = dict(gold=9000, elixir=6000, dark_elixir=500, gems=10)
    attack = dict(name="attack", point=[82, 628], text="进攻", confidence=.99)
    launch = dict(task="launch", status="succeeded")
    metrics = dict(receipt_kind="battle", strategy="edrag_hybrid", deployment=None, search_count=0,
                   search_cost_gold=0, confirmed_search_cost_gold=0, search_cost_elixir=0, search_cost_dark_elixir=0,
                   resources_before=initial, searches=[], settlement_observed=None)
    trial = dict(task="trial", status="failed", reason=league.TIMEOUT+"panel2", evidence=[], metrics=metrics)
    single = dict(initial=initial, final=None, core_complete=False, completed=["launch"], recovery=[],
                  recovery_stats=dict(requests=0))
    data = dict(single_round=single, errors=[], hybrid_ai=dict(records=[]))
    report = dict(run_id=run, mode="live", profile="daily", failures=1, battles_completed=0, goals_completed=0,
                  task_results=[launch, trial], provenance=data)
    events = []

    def record(kind, n, **values):
        i = len(events)
        events.append(dict(kind=kind, frame_number=n, time=i, monotonic=i, run=run,
                           battle_id=1 if i >= 4 else None, **values))

    record("session_connected", 0, client_version="19.32.21", client_version_code=190032022, transport="mumu_native",
           logical_display_id=3, physical_display_id="display", reused_foreground=False, launch_requested=False,
           launch_issued=False)
    record("observation", 1, scene="village", frame="initial")
    record("single_checkpoint", 1, task="launch", state="confirmed", balances=initial)
    record("task_result", 1, **launch)
    record("single_checkpoint", 1, task="battle", state="started", completed=["launch"])
    record("observation", 2, scene="village", frame="home", observations={"buttons": [attack]})
    record("tap", 2, scene="village", frame="home", point=[82, 628], reason="Recognized attack: 进攻")
    record("input_prepared", 2, operation="tap", input_id=1, point=[164, 1256], display=3)
    record("input_returned", 2, operation="tap", input_id=1, point=[164, 1256], display=3, simulated=False)
    record("observation", 3, scene="unknown", frame="panel1")
    record("observation", 4, scene="unknown", frame="panel2")
    record("task_result", 4, **trial)
    review = dict(run=run, failures=1, counts=dict(Counter(e["kind"] for e in events)), calls=[], unknown_inputs=[],
                  unpaired=[], returned_inputs=[1])
    return report, events, review, run


def test_only_the_free_menu_tap_was_issued():
    views, index, display = league._timeline(*transcript())
    assert (len(views), index, display) == (4, 2, [3, "display"])


@pytest.mark.parametrize("error", ["version", "time", "wrong_run", "extra", "no_ack", "uncertain", "unpaired",
                                   "simulated", "display", "tap", "operation", "point", "battle", "price", "search",
                                   "deployment", "calls", "recovery", "source", "stage", "timeout", "launch",
                                   "status", "account", "wrong_summary", "reservation", "shift"])
def test_rejects_any_other_menu_history(error):
    report, events, summary, run = transcript()
    p = report["provenance"]
    m = report["task_results"][-1]["metrics"]
    if error == "version":
        events[0]["client_version"] = "old"
    if error == "time":
        events[10]["monotonic"] = 0
    if error == "wrong_run":
        events[4]["run"] = "other"
    if error == "extra":
        events.insert(7, events[6].copy())
    if error == "no_ack":
        del events[8]
    if error == "uncertain":
        summary["unknown_inputs"] = [2]
    if error == "unpaired":
        summary["unpaired"] = [1]
    if error == "simulated":
        events[8]["simulated"] = True
    if error == "display":
        events[7]["display"] = 2
    if error == "tap":
        events[6]["reason"] = "Recognized other: 进攻"
    if error == "operation":
        events[7]["operation"] = "back"
    if error == "point":
        events[8]["point"] = [0, 0]
    if error == "battle":
        events[-1]["battle_id"] = 4
    if error == "price":
        m["search_cost_gold"] = 1800
    if error == "search":
        m["searches"] = [{}]
    if error == "deployment":
        m["deployment"] = {}
    if error == "calls":
        p["hybrid_ai"]["records"] = [{}]
    if error == "recovery":
        p["single_round"]["recovery_stats"]["requests"] = 1
    if error == "source":
        events[5]["scene"] = "search"
    if error == "stage":
        events[4]["task"] = "other"
    if error == "timeout":
        report["task_results"][-1]["reason"] = league.TIMEOUT+"other"
    if error == "launch":
        events[0]["launch_issued"] = True
    if error == "status":
        events[-1]["status"] = "succeeded"
    if error == "account":
        events[2]["balances"] = dict(gems=9)
    if error == "wrong_summary":
        summary["returned_inputs"] = []
    if error == "reservation":
        events.insert(-1, dict(events[8], kind="search_reserved"))
    if error == "shift":
        events[6]["frame_number"] = 3
    with pytest.raises(c.REFUSED):
        league._timeline(report, events, summary, run)


@pytest.mark.parametrize("case", ["intent", "ack", "replacement", "active", "summary", "result", "later"])
def test_only_the_latest_untouched_failure_allows_recovery(tmp_path, case):
    root = tmp_path/"ledger"
    root.mkdir()
    result = root/"retested-old.json"
    result.write_bytes(b"result")
    folder = root/"review-run"
    folder.mkdir()
    summary = folder/"summary.json"
    summary.write_bytes(b"summary")
    info = dict(reviewed="run", origin=dict(previous="old", result=c.digest(result)), receipt=c.digest(summary))
    league.available(root, info)
    path = {"intent": root/"league-return-run-intent.json", "ack": root/"league-return-run-returned.json",
            "replacement": root/"replacement-run.json", "active": root/"active.lock", "summary": summary,
            "result": result, "later": root/"readonly-later.json"}[case]
    path.write_bytes(b"change")
    with pytest.raises(c.REFUSED):
        league.available(root, info)


@pytest.mark.parametrize("change", ["point", "reason", "frame", "pixels", "scene"])
def test_final_tap_must_match_authorized_frame_and_action(monkeypatch, change):
    frame, image = recap(monkeypatch)
    point, text = league.panel(frame)
    frame = replace(frame, scene="league_recap", confidence=.99)
    session = SimpleNamespace(authorized=(point.copy(), league.CLOSE), reference=(image.copy(), text),
                              last_snapshot=frame)
    tap = Mock()
    monkeypatch.setattr(league.recovery.GameSession, "tap", tap)
    reason = league.CLOSE
    if change == "point":
        point = [1000, 600]
    if change == "reason":
        reason = league.RELOAD
    if change == "frame":
        frame = replace(frame)
    if change == "pixels":
        image[50:95, 1215:1260] = 0
    if change == "scene":
        session.last_snapshot = frame = replace(frame, scene="unknown")
    with pytest.raises(c.REFUSED):
        league.LeagueSession.tap(session, frame, point, reason=reason)
    tap.assert_not_called()


def test_replacement_depends_on_the_original_ack_and_keeps_zero_search_cost(monkeypatch, tmp_path):
    run = "20260714-123456-000001-abcdef01"
    info = dict(reviewed=run, source="a"*64, receipt="b"*64, ended=123, origin={"previous": "old"},
                display=[3, "display"], balances=dict(gold=9100, gems=4))
    step = c.slice_for("short-3")
    monkeypatch.setattr(league, "proof", lambda *_: ("short-3", info, "reference"))
    verify = Mock(return_value=("c"*64, 128))
    monkeypatch.setattr(league, "verify_action", verify)
    failed = league.archived(tmp_path, step, run)
    verify.assert_called_once_with(tmp_path, info, "reference", 123, stage="league-return")
    assert failed["league_stop"]["returned"] == "c"*64
    assert failed["gold"] == failed["searches"] == 0
    assert failed["closing_home"] == info["balances"]
    assert failed["ended"] == 128 and failed["retained_cny"] == step["cny"]
    with pytest.raises(c.REFUSED):
        league.archived(tmp_path, c.slice_for("short-4"), run)
    verify.side_effect = c.REFUSED("receipt changed")
    with pytest.raises(c.REFUSED):
        league.archived(tmp_path, step, run)
