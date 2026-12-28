"""Synthetic local evidence only. No game or network access."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import campaign_recovery as cr, tool_campaign as c
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot

RUN = "20261225-090000-000000-abcdef01"
BALANCES = dict(gold=12000, elixir=450, dark_elixir=30)
RESULT = dict(percentage=21, balances=BALANCES)


@pytest.mark.parametrize("issue", ["", "shaded", "weak", "bad_text", "height", "position", "missing",
                                    "contrast", "overlap", "one_read", "different", "extra", "uncertain"])
def test_weak_settlement_gold_requires_the_native_digits_in_both_views(tmp_path, monkeypatch, issue):
    from autococ import hybrid_samples_capture as samples
    from autococ.ocr import OCRText
    path = tmp_path/"hud.png"
    path.write_bytes(b"test")
    frame = SceneSnapshot("disconnected" if issue == "shaded" else "unknown", 0, path, {})
    row = dict(text="1 234 567", confidence=.93, bbox=[1100, 24, 1222, 54])
    if issue == "weak":
        row["confidence"] = .89
    if issue == "bad_text":
        row["text"] = "1 234-567"
    if issue == "position":
        row["bbox"][0] = 1050
    image = np.zeros((120, 2500, 3), dtype="uint8")
    for i, x in enumerate((12, 54, 80, 106, 148, 174, 200)):
        if i == 1 and issue == "missing":
            continue
        if i == 4 and issue == "overlap":
            x -= 17
        top = 70 if issue == "height" and i == 2 else 60
        image[top:top+30, 2200+x:2223+x] = {"shaded": 51, "contrast": 225}.get(issue, 128)
    monkeypatch.setattr(samples, "_decode", lambda data: image)
    reader = Mock()
    second = [OCRText("1234568" if issue == "different" else "1234567", .97 if issue == "uncertain" else .999)]
    reader.provider.recognize_line_image.side_effect = [
        [OCRText("1 234 567", .999)], second*{"one_read": 0, "extra": 2}.get(issue, 1)]
    if not issue:
        assert cr._gold_row(frame, row, reader) == 1234567
        assert [args[0][0].ndim for args in reader.provider.recognize_line_image.call_args_list] == [3, 2]
    else:
        with pytest.raises(FlowError):
            cr._gold_row(frame, row, reader)


@pytest.mark.parametrize("issue", ["", "attempt", "late", "rejected", "not_ready", "different", "amount", "target",
                                    "wrong", "selection", "unpriced", "second", "mismatch", "other", "low", "opponent"])
def test_completed_attack_requires_one_consistent_and_timely_scout(issue):
    from autococ.deepseek_protocol import RULE_VERSION
    target = dict(gold=200000, elixir=100000, dark_elixir=9)
    decision = dict(target=target, gold_elixir_total=300000, should_attack=True, can_search_next=False,
                    reasons=["all resource floors met"])
    search = dict(frame="scout.png", candidate=1, search_cost_gold=1800, decision=decision)
    deploy = dict(verified=True, completed=True, evidence=["first.png", "scout.png"], request_sec=.3,
                  decision_sec=4., decision_window_sec=12.)
    metrics = dict(searches=[search], deployment=deploy, preflight_rejections=[], selected_target=target,
                   battle_id="battle")
    call = dict(rules=RULE_VERSION, prepared_ms=1000, first_body_ms=1500, elapsed_ms=2000, window_ms=10000,
                sequence=1, opponent=1, prompt_tokens=600, completion_tokens=25, estimated_cny=.0014)
    view = dict(frame="scout.png", frame_number=4, kind="observation", scene="enemy_village", confidence=.9,
                observations=dict(resource_source="enemy_available", resources=target.copy()))
    ready = dict(kind="scout_camera_readiness", ready=True, frame="scout.png", frame_number=4, battle_id="battle")
    candidate = dict(kind="battle_candidate", battle_id="battle", frame_number=4, **search)
    events = [view, ready, candidate]
    if issue == "attempt":
        deploy["verified"] = False
    if issue == "late":
        deploy["decision_sec"] = 2.2
    if issue == "rejected":
        call["rejected_part"] = "schema"
    if issue == "not_ready":
        ready["ready"] = False
    if issue == "different":
        ready["frame_number"] += 1
    if issue == "amount":
        view["observations"]["resources"]["gold"] -= 1
    if issue == "target":
        metrics["selected_target"] = {}
    if issue == "wrong":
        candidate["battle_id"] = "wrong"
    if issue == "selection":
        decision["should_attack"] = False
    if issue == "unpriced":
        call["estimated_cny"] = 0
    if issue == "second":
        events.extend(events)
    if issue == "mismatch":
        candidate["search_cost_gold"] += 1
    if issue == "other":
        deploy["evidence"][1] = "second.png"
    if issue == "low":
        call["window_ms"] = 1000
    if issue == "opponent":
        call["opponent"] = 0
    if issue:
        with pytest.raises(FlowError):
            cr._full_scout(metrics, call, events)
    else:
        cr._full_scout(metrics, call, events)


def idle(path):
    def text(label, box):
        return dict(text=label, confidence=.998, bbox=box)

    retry = text("重新载入游戏", [330, 406, 430, 430])
    rows = [text("提示信息", [330, 292, 416, 324]),
            text("因为太久没有进行操作，您已断开连接。", [329, 333, 648, 358]), retry,
            text("失败", [605, 192, 671, 234]), text("领取奖励", [580, 608, 649, 634]),
            text("21%", [610, 100, 670, 125]), text("12 000", [1100, 21, 1220, 55]),
            text("450", [1150, 74, 1220, 100]), text("30", [1150, 123, 1219, 145])]
    return SceneSnapshot("disconnected", .95, path, dict(ocr=rows, buttons=[
        dict(retry, point=[380, 418], name="retry")]))


@pytest.fixture
def background(monkeypatch):
    ref = np.random.default_rng(9).integers(0, 250, (720, 1280, 3), dtype=np.uint8)
    monkeypatch.setattr(cr, "image_at", lambda path: (ref*.4).astype("uint8"))
    monkeypatch.setattr(cr, "_score", lambda *args: .999)
    return ref


@pytest.mark.parametrize("issue", ["ok", "登录", "维护", "验证", "另一台设备", "宝石", "购买", "支付",
    "切换账号", "网络", "充值", "other", "scene", "duplicate", "repeated", "shade", "background",
    "position", "retry", "message", "amount", "weak", "result", "percentage", "claim", "overlay"])
def test_only_idle_over_same_settlement(tmp_path, background, monkeypatch, issue):
    frame = idle(tmp_path/"idle.png")
    obs = frame.observations
    rows = obs["ocr"]
    if issue == "ok":
        assert cr.idle_point(frame, RESULT, background) == [380, 418]
        return
    if issue == "scene":
        frame = SceneSnapshot("popup", .99, frame.screenshot_path, obs)
    elif issue == "other":
        obs["account_in_use"] = {}
    elif issue == "duplicate":
        obs["buttons"] *= 2
    elif issue == "repeated":
        obs["repeated_pixels"] = True
    elif issue == "shade":
        monkeypatch.setattr(cr, "image_at", lambda path: background)
    elif issue == "background":
        background = np.flipud(background).copy()
    elif issue == "position":
        obs["buttons"][0]["point"] = [345, 420]
    elif issue == "retry":
        rows[2]["text"] = "重试"
    elif issue == "message":
        rows[1]["text"] = "您已断开连接。"
    elif issue == "amount":
        rows[-1]["text"] = "300"
    elif issue == "weak":
        rows[1]["confidence"] = .8
    elif issue == "result":
        rows[3]["text"] = "胜利"
    elif issue == "percentage":
        rows[5]["text"] = "22%"
    elif issue == "claim":
        monkeypatch.setattr(cr, "_score", lambda *args: .93)
    elif issue == "overlay":
        rows.append(dict(rows[2], text="更多"))
    else:
        rows.append(dict(rows[-1], text=issue))
    with pytest.raises(FlowError):
        cr.idle_point(frame, RESULT, background)


@pytest.mark.parametrize("case", ["ok", "normal", "weak", "pixel", "interior", "extra", "different", "purchase"])
def test_log_only_title_requires_identical_pixels(tmp_path, background, monkeypatch, case):
    frame = idle(tmp_path/"title.png")
    rows = frame.observations["ocr"]
    rows[0]["confidence"] = .895
    ref = background.copy()
    monkeypatch.setattr(cr, "image_at", lambda _: background)
    if case == "ok":
        assert cr.reload_point(frame, log_dialog=ref) == [380, 418]
        return
    if case == "normal":
        ref = None
    elif case == "weak":
        rows[0]["confidence"] = .7
    elif case == "pixel":
        ref[300, 361, 0] ^= 1
    elif case == "interior":
        ref[380:416, 450:640] = 0
    elif case == "extra":
        rows.append(dict(rows[0], text="更多"))
    elif case == "different":
        rows[1]["text"] = "您已断开连接。"
    elif case == "purchase":
        rows.append(dict(rows[-1], text="充值"))
    with pytest.raises(FlowError):
        cr.reload_point(frame, log_dialog=ref)


@pytest.mark.parametrize("change", ["ok", "wrong", "missing", "active", "archived", "receipt", "replaced"])
def test_pending_owner(tmp_path, change):
    root = tmp_path/"ledger"
    folder = root/f"review-{RUN}"
    folder.mkdir(parents=True)
    p = tmp_path/"single-pending.json"
    if change != "missing":
        p.write_text(json.dumps(dict(run="wrong" if change == "wrong" else RUN, action="battle")))
    if change == "ok":
        assert cr.pending(root, RUN) == c.digest(p)
        return
    if change in ("archived", "active", "receipt", "replaced"):
        {"archived": folder/p.name, "active": root/"active.lock", "receipt": folder/"receipt.json",
         "replaced": root/f"replacement-{RUN}.json"}[change].touch()
    with pytest.raises(FlowError):
        cr.pending(root, RUN)


@pytest.mark.parametrize("fault", ["ok", "crash", "stale", "duplicate", "different", "marker"])
def test_one_shot_intent_and_distinct_captures(tmp_path, background, fault):
    root = tmp_path/"ledger"
    folder = root/f"review-{RUN}"
    session = Mock(directory=folder/"attempt", action_count=0, _uncertain_input=False)
    session.directory.mkdir(parents=True)
    session.events_path = session.directory/"events.jsonl"
    marker = tmp_path/"single-pending.json"
    marker.write_text(json.dumps(dict(run=RUN, action="battle")))
    evidence = dict(run=RUN, pending=c.digest(marker), result=RESULT)
    frames = []
    for i in range(2):
        frame = idle(session.directory/f"{i}.png")
        frame.screenshot_path.write_bytes(b"x" if fault == "duplicate" else bytes([i]))
        frame.observations["observed_at_monotonic"] = i*(20 if fault == "stale" else 2)
        frames.append(frame)
    if fault == "different":
        frames[1].observations["ocr"][-1]["text"] = "999"
    if fault == "marker":
        evidence["pending"] = "f"*64
    session.observe.side_effect = frames*2
    intent = folder/"idle-intent.json"
    returned = folder/"idle-returned.json"

    def tap(f, point, *, reason):
        assert f is frames[1] and point == [380, 418] and intent.exists()
        if fault == "crash":
            raise OSError()
        session.action_count = 1
        session.events_path.write_bytes(b"ack")

    session.tap.side_effect = tap
    if fault == "ok":
        result = cr.reconnect(session, root, evidence, background)
        assert result["pending"] and result["inputs"] == 1 and returned.exists()
    else:
        with pytest.raises((FlowError, OSError)):
            cr.reconnect(session, root, evidence, background)
        assert not returned.exists()
    if fault in ("ok", "crash"):
        with pytest.raises(FileExistsError):
            cr.reconnect(session, root, evidence, background)
        assert session.tap.call_count == 1
    else:
        assert not intent.exists() and not session.tap.called
    assert marker.exists()


@pytest.mark.parametrize("args", [dict(live=True, allow_scout=True), dict(live=True, games="current"),
    dict(live=True, allow_games=True), dict(live=True, project_frames=True), dict(live=True, replace_failed=RUN),
    dict(live=True, unpaid=RUN), dict(live=True, close_detail=RUN), dict(live=True, check_ledger=True), {}])
def test_no_combined_tasks(tmp_path, args):
    with pytest.raises(FlowError):
        c.run("recover-idle", tmp_path/"missing", reviewed=RUN, **args)


@pytest.mark.parametrize("blockers", [[], ["存在未核清的操作", "设备操作锁被占用或不可访问"], ["预检失败"]])
def test_only_matching_pending_blocker_allowed(monkeypatch, tmp_path, blockers):
    from dataclasses import dataclass

    @dataclass
    class Runtime:
        report_dir: object = None
        screenshot_dir: object = None

    @dataclass
    class Config:
        runtime: Runtime

    monkeypatch.setattr(c.prior, "_config", lambda *a, **kw: (Config(Runtime()), None))
    monkeypatch.setattr(cr, "offline", lambda cfg: dict(blockers=blockers, fingerprint="ok"))
    monkeypatch.setattr(cr, "_Reader", lambda *a: pytest.fail("unexpected device access"))
    with pytest.raises(FlowError):
        cr.run(tmp_path/"missing", RUN, live=True, check_ledger=False)
