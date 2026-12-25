import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from autococ.hybrid_samples import build_index, write_index


def _png():
    return cv2.imencode(".png", np.zeros((12, 8, 3), dtype=np.uint8))[1].tobytes()


def _log(root, name, rows):
    folder = root / name
    (folder / "frames").mkdir(parents=True)
    for event in rows:
        if event["kind"] == "observation":
            (folder / "frames" / Path(event["frame"]).name).write_bytes(_png())
    (folder / "events.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")


def _obs(name, scene, second, *texts):
    return dict(kind="observation", frame=name, scene=scene, time=second + .4,
                observations=dict(ocr=[dict(text=t, confidence=.99, bbox=[600, 32, 660, 74]) for t in texts],
                                  captured_at_utc=f"1970-01-01T00:00:{second:02}+00:00",
                                  capture_timestamp_basis="capture_request_start"))


def _battle(root, name, *, bad_previous=False):
    scout = "first.png"
    anchor = f"reports\\{name}\\frames\\stable.png"
    action = dict(unit_id="test", before_frame="4-line-boundary.png", after_frame="5-after.png",
                  points=[[4, 5], [4, 5]], before_count=2, after_count=0, consumed=2)
    decision = dict(should_attack=True)
    metrics = dict(battle_id="b1", searches=[dict(frame=anchor, decision=decision)],
                   settlement_reads=[dict(frame="6.png")], deployment=dict(actions=[action]))
    receipt = dict(kind="task_result", metrics=metrics)
    rows = [
        _obs(scout, "enemy_village", 1, "开战倒计时", "27秒", "private-player"),
        dict(kind="scout_camera_readiness", frame=scout, cloud=dict(obscured=False)),
        *([dict(kind="search_reserved")] if bad_previous else []),
        _obs("stable.png", "enemy_village", 5, "开战倒计时", "24秒"),
        dict(kind="scout_camera_readiness", ready=True, frame=anchor, previous_frame=scout,
             cloud=dict(obscured=False)),
        dict(kind="battle_candidate", frame=anchor, decision=decision, time=8),
        _obs("3-line-zoom-verified.png", "enemy_village", 11),
        dict(kind="line_minimum_zoom", verified=True, time=12, frame="3-line-zoom-verified.png"),
        _obs("4-line-boundary.png", "enemy_village", 14),
        dict(kind="tap", reason="Place selected troop along planned line", time=15, frame="4-line-boundary.png"),
        _obs("5-after.png", "battle", 16),
        _obs("6.png", "settlement", 20),
        _obs("7.png", "village", 22),
        dict(kind="battle_round_verified", settlement_frame="6.png", home_frame="7.png"),
        receipt, receipt,
    ]
    _log(root, name, rows)
    (root / f"run-{name}.json").write_text(json.dumps(dict(run_id=name, task_results=[receipt, receipt])))


def test_group_receipts_and_content_without_losing_session_or_timings(tmp_path):
    _battle(tmp_path, "a")
    _battle(tmp_path, "b")
    (tmp_path / "run-b.json").unlink()  # event receipt fallback
    data = build_index(tmp_path, ["a", "b", "a"])
    assert len(data["battles"]) == 2
    assert len(data["content_groups"]) == 1
    assert len(data["frames"]) == 14
    assert "private-player" not in json.dumps(data)
    battle = data["battles"][0]
    assert not battle["issues"] and battle["single_point"]
    assert battle["roles"]["previous"] == "a/frames/first.png"
    assert battle["roles"]["settlement"] == "a/frames/6.png"
    assert battle["timing_sec"] == dict(previous_to_decision=7, stable_to_decision=3,
                                       decision_to_zoom=4, zoom_to_first=3, before_to_first=.6,
                                       decision_to_first=7, initial_window=15)
    output = tmp_path / "out"
    write_index(data, output)
    assert not list(output.rglob("*.png"))
    assert "a/frames/first.png" in (output / "index.html").read_text(encoding="utf-8")
    assert len((output / "timing.csv").read_text(encoding="utf-8-sig").splitlines()) == 3


def test_reject_cross_opponent_and_missing_evidence(tmp_path):
    _battle(tmp_path, "a", bad_previous=True)
    (tmp_path / "a/frames/5-after.png").unlink()
    data = build_index(tmp_path, ["a"])
    b = data["battles"][0]
    assert b["timing_sec"]["initial_window"] is None
    assert b["roles"]["previous"] is None
    assert "missing_after" in b["issues"]
    assert data["frames"]["a/frames/5-after.png"]["status"] == "missing"


def test_icon_board_and_current_task_are_local_browsing_labels(tmp_path):
    labels = ("部落竞赛", "挑战", "部落", "奖励", "您的积分")
    _log(tmp_path, "games", [_obs("one.png", "unknown", 1, *labels),
                            _obs("two.png", "unknown", 2, *labels, "放弃"),
                            _obs("three.png", "unknown", 3, "活动", "部落竞赛", "打开", "剩余时间：")])
    data = build_index(tmp_path, [], scan_activities=True)
    assert data["summary"]["activities"] == dict(icon_board=1, current_detail=1, event_list_entry=1)
    assert data["summary"]["board_status"] == "unverified"
    assert not any(a["verified"] for a in data["activities"])


def test_activity_evidence_never_confirms_board_and_checks_paths(tmp_path):
    rows = [_obs("a.png", "unknown", 0, "活动", "今日活动", "部落竞赛", "打开"),
            _obs("b.png", "unknown", 1, "活动", "今日活动"),
            _obs("c.png", "unknown", 2, "十二月赛季日历", "部落竞赛"),
            _obs("d.png", "starting", 3, "正在载入", "带领部落加入部落竞赛"),
            _obs("other/frames/e.png", "unknown", 4, "部落竞赛", "个人积分")]
    _log(tmp_path, "a", rows)
    with (tmp_path / "a/events.jsonl").open("a") as stream:
        stream.write("\n{")
    data = build_index(tmp_path, [], scan_activities=True)
    assert data["summary"]["activities"] == dict(event_list_entry=1, event_list=1, calendar=1,
                                                 loading_tip=1, needs_review=1)
    assert data["activities"][-1]["status"] == "missing"
    assert data["summary"]["unique_activities"] == 1
    assert data["sessions"][0]["invalid_lines"] == 1
    assert all(not a["verified"] for a in data["activities"])
    with pytest.raises(ValueError):
        build_index(tmp_path, ["../a"])


def test_report_without_events_is_incomplete(tmp_path):
    _battle(tmp_path, "a")
    (tmp_path / "a/events.jsonl").unlink()
    data = build_index(tmp_path, ["a"])
    assert not data["sessions"][0]["events"]
    assert "missing_or_ambiguous_candidate" in data["battles"][0]["issues"]
    assert data["summary"]["board_status"] == "no_board_evidence"


def test_new_hybrid_taps_and_games_activity_labels_are_linked_conservatively(tmp_path):
    _battle(tmp_path, "a")
    for path in [tmp_path / "run-a.json", tmp_path / "a/events.jsonl"]:
        text = path.read_text(encoding="utf-8")
        text = text.replace("line-boundary", "hybrid-boundary").replace("line-zoom-verified", "hybrid-zoom")
        path.write_text(text.replace("Place selected troop along planned line", "Place hybrid electro_dragon"),
                        encoding="utf-8")
    for old, new in [("4-line-boundary.png", "4-hybrid-boundary.png"), ("3-line-zoom-verified.png", "3-hybrid-zoom.png")]:
        (tmp_path / "a/frames" / new).write_bytes((tmp_path / "a/frames" / old).read_bytes())
    with (tmp_path / "a/events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n" + json.dumps(_obs("8-games-panel.png", "unknown", 23)))
        stream.write("\n" + json.dumps(dict(kind="games_battle_verified", battle_id="b1", points_added=15)))
    data = build_index(tmp_path, ["a"])
    b = data["battles"][0]
    assert b["roles"]["boundary"].endswith("-hybrid-boundary.png")
    assert b["zoom_frames"][0].endswith("-hybrid-zoom.png")
    assert b["timing_sec"]["decision_to_first"] == 7
    assert b["games_receipts"][0]["points_added"] == 15
    assert data["summary"]["board_status"] == "unverified"
    assert data["activities"][0]["status"] == "missing"
