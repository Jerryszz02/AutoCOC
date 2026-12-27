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
