from contextlib import nullcontext
import json
import time
from unittest.mock import Mock

import pytest

from autococ.agent import scroll
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot


@pytest.mark.parametrize("fault", ["", "stop", "old", "unverified", "owner", "foreign", "attack", "uncertain",
                                   "duplicate", "paused", "lost", "moved", "changed", "mismatch", "expired"])
def test_scroll_recovery_requires_victory_and_two_new_owned_frames(tmp_path, monkeypatch, fault):
    device = Mock()
    device.stop.is_set.return_value = fault == "stop"
    session = device.session
    session.client_version = "19.32.21"
    session.directory = tmp_path / ("b" if fault == "owner" else "a")
    action = dict(id="token", run="a", kind="regular", deployed=fault != "attack", sent=True)
    if fault == "duplicate":
        action["scroll_step"] = "three"
    if fault == "mismatch":
        action["bonus_step"] = "another"
    state = dict(status="paused" if fault == "paused" else "running", action=action.copy())
    if fault == "changed":
        state["action"]["id"] = "other"
    device.store.change.return_value = nullcontext(state)
    stamp = time.monotonic() - (25 if fault == "expired" else 2)
    def frame(n):
        return SceneSnapshot("popup", .99, tmp_path / (str(n) + ".png"),
                             dict(frame_id=str(n), observed_at_monotonic=stamp+n, victory_scroll="three"))
    a, b = frame(0), frame(1)
    if fault == "foreign":
        a.observations["account_in_use"] = True
    if fault == "old":
        b.observations["repeated_pixels"] = True
    session.last_snapshot = a if fault == "moved" else b
    home = SceneSnapshot("village", .95, tmp_path/"home.png", {})
    session.observe.side_effect = [b, home]
    monkeypatch.setattr(scroll, "settlement", lambda *_: fault != "unverified")
    monkeypatch.setattr(scroll, "stage", lambda *_: None if fault == "lost" else "three")
    monkeypatch.setattr(scroll, "check_maa", Mock())
    if fault == "uncertain":
        session.tap.side_effect = FlowError("lost")
    if fault in ("", "old"):
        scroll.recover(device, a, action)
    else:
        with pytest.raises(FlowError):
            scroll.recover(device, a, action)
    if fault in ("", "uncertain"):
        session.tap.assert_called_once_with(b, (640, 338), reason="victory-scroll-three")
        assert state["action"]["scroll_step"] == "three"
        session.observe.side_effect = [b]
        with pytest.raises(FlowError):
            scroll.recover(device, a, state["action"].copy())
        session.tap.assert_called_once()
    else:
        session.tap.assert_not_called()


@pytest.mark.parametrize("text", ["购买", "宝石", "充值", "登录", "¥", "其他设备", "选择"])
def test_scroll_forbids_additional_controls(text):
    obs = dict(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
               ocr=[{"text": "点击！", "confidence": 1, "bbox": [600, 80, 696, 130]}, {"text": text}])
    assert scroll.stage(None, obs) is None


@pytest.mark.parametrize("fault", ["", "old", "one", "same", "owner", "unverified", "lost", "tap", "plan"])
def test_scroll_requires_own_settlement_after_deployment(tmp_path, monkeypatch, fault):
    run = "a" * 32
    action = dict(run=run, id="token")
    folder = tmp_path / run / "frames"
    folder.mkdir(parents=True)
    rows = [dict(kind="desktop_ready", verified=fault != "unverified"),
            dict(kind="timeline_effect", command=dict(kind="select" if fault == "plan" else "deploy_troop"))]
    for i in range(1 if fault == "one" else 2):
        path = folder / ("0.png" if fault == "same" else f"{i}.png")
        path.touch()
        rows.append(dict(kind="observation", time=time.time() - (8000 if fault == "old" else 5),
                         scene="unknown", frame=str(path), observations={}))
    if fault in ("tap", "lost"):
        rows.append(dict(kind="tap" if fault == "tap" else "input_unknown"))
    data = [json.dumps(dict(run=run, battle_id="other" if fault == "owner" else "token", **r)) for r in rows]
    (folder.parent / "events.jsonl").write_text("\n".join(data), encoding="utf8")
    monkeypatch.setattr(scroll, "stage", lambda *_: "claim")
    assert scroll.settlement(tmp_path, action) is (not fault)


def test_scroll_chain_never_replays_or_selects_a_reward(tmp_path, monkeypatch):
    device = Mock()
    device.stop.is_set.return_value = False
    session = device.session
    session.client_version = "19.32.21"
    session.directory = tmp_path / "a"
    action = dict(run="a", kind="regular", id="token", sent=True, deployed=True)
    state = dict(status="running", action=action.copy())
    device.store.change.return_value = nullcontext(state)
    monkeypatch.setattr(scroll, "check_maa", Mock())
    monkeypatch.setattr(scroll, "settlement", lambda *_: True)
    monkeypatch.setattr(scroll, "stage", lambda path, obs: obs["victory_scroll"])
    steps = ["claim", "three", "two", "one", "continue"]
    sequence = iter([step for step in steps for _ in range(2)])
    def observe(label):
        n = session.observe.call_count
        session.last_snapshot = SceneSnapshot("popup", .99, tmp_path / f"{n}.png",
                                             dict(frame_id=str(n), victory_scroll=next(sequence),
                                                  observed_at_monotonic=time.monotonic() - 1 + n/20))
        return session.last_snapshot
    session.observe.side_effect = observe
    scroll.recover(device, session.observe("first"), action)
    assert [call.kwargs["reason"] for call in session.tap.call_args_list] == ["victory-scroll-" + s for s in steps]
    assert state["action"]["scroll_step"] == "continue"
