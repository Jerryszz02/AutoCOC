from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import time

import numpy as np
import pytest

from autococ import current_ore as ore
from autococ.agent.device import Device, Reloaded, SERIAL
from autococ.errors import FlowError


def test_shadow_requires_grass_and_close_signature():
    grass = np.full((10, 12, 3), (62, 145, 105), np.uint8)
    assert ore._grass_shadow(grass, 9)
    assert not ore._grass_shadow(grass, 11)
    assert not ore._grass_shadow(grass[:-1], 1)
    grass[5, 5] = (62, 145, 139)
    assert not ore._grass_shadow(grass, 1)


@pytest.mark.parametrize("fault", ["", "foreign", "menu", "overlap", "label", "stale", "wall", "left", "right"])
def test_close_view_needs_both_landmarks_and_contacts(monkeypatch, fault):
    image = np.zeros((1440, 2560, 3), np.uint8)
    monkeypatch.setattr(ore, "_home", lambda frame: fault != "foreign")
    monkeypatch.setattr(ore, "_looks_selected", lambda frame: fault == "menu")
    monkeypatch.setattr(ore, "inventory", lambda frame: {"gems": 50})
    monkeypatch.setattr(ore, "read_frame", lambda path: image)
    hashes = [v[-1] for v in ore._CLOSE_VIEW]
    if fault in ("wall", "left", "right"):
        hashes[{"wall": 0, "left": 2, "right": 3}[fault]] ^= 1
    monkeypatch.setattr(ore, "_gradient_signature", Mock(side_effect=hashes))
    f = SimpleNamespace(screenshot_path="frame", observations=dict(
        frame_id="one", repeated_pixels=fault == "stale", buttons=[],
        collectibles=[dict(bbox=(933, 325, 955, 351))] if fault == "overlap" else [],
        ocr=[dict(text="购买", bbox=(320, 150, 380, 220))] if fault == "label" else []))
    assert not ore.close_view(f, {"gems": 49})
    assert ore.close_view(f, {"gems": 50}) == (not fault)


@pytest.mark.parametrize("fault", ["", "lost", "pending", "serial", "search", "account", "version",
                                   "on_hold", "token", "stale", "same", "changed", "stop"])
def test_single_pinch_requires_current_ore_owner(monkeypatch, fault):
    d = Mock()
    session = d.session
    d.stop.is_set.return_value = fault == "stop"
    session.capture.serial = "other" if fault == "serial" else SERIAL
    session.searches_left = int(fault == "search")
    session.client_version, session.client_version_code = "19.32.21", 190032022
    session.verified_home = fault != "account"
    if fault == "pending":
        session.pending.check.side_effect = FlowError("pending")
    now = time.monotonic() - (15 if fault == "stale" else 0)
    session.last_snapshot.observations = dict(frame_id="a", observed_at_monotonic=now-2)
    frame = session.observe.return_value
    frame.observations = dict(frame_id="a" if fault == "same" else "b", observed_at_monotonic=now)
    state = dict(status="paused" if fault == "on_hold" else "running", version=1,
                 action=dict(kind="ore_inventory", id="other" if fault == "token" else "one",
                             version=2 if fault == "version" else 1, run=d.run))
    d.store.change.return_value = nullcontext(state)
    monkeypatch.setattr("autococ.device_reader._check_home", Mock())
    monkeypatch.setattr("autococ.agent.device.check_maa", Mock())
    monkeypatch.setattr(ore, "close_view", lambda f, values: not (fault == "changed" and f is frame))
    zoom = Mock(side_effect=FlowError("unknown") if fault == "lost" else None)
    monkeypatch.setattr("autococ.session.issue_zoom", zoom)
    with pytest.raises(Reloaded if not fault else FlowError):
        Device.inspect_ore_zoom(d, "one", {})
    with pytest.raises(FlowError):
        Device.inspect_ore_zoom(d, "one", {})
    if fault in ("", "lost"):
        assert state["ore_zoom"]["frames"] == ["a", "b"]
        zoom.assert_called_once_with(session)
    else:
        zoom.assert_not_called()
    session.tap.assert_not_called()


@pytest.mark.parametrize("fault", ["", "changed", "selected", "equipment", "hero"])
def test_zoom_hook_only_while_looking_for_roof(monkeypatch, fault):
    session = Mock()
    session.expected_balance = {"gems": 4}
    frame = SimpleNamespace(observations={"ocr": []})
    if fault == "hero":
        frame.observations["ocr"].append(dict(text="英雄殿堂", bbox=(450, 560, 490, 589)))
    monkeypatch.setattr(ore, "_home", lambda f: True)
    monkeypatch.setattr(ore, "_looks_selected", lambda f: fault == "selected")
    monkeypatch.setattr(ore, "_missing_gems_only", lambda *args: False)
    monkeypatch.setattr(ore, "inventory", lambda f: {"gems": 5 if fault == "changed" else 4})
    monkeypatch.setattr(ore, "_proof", lambda *args: None)
    session.observe.side_effect = [frame, frame, FlowError("stop")]
    with pytest.raises(FlowError):
        ore._open(session, ore._menu if fault == "equipment" else ore._roof, "test", time.monotonic() + 120)
    assert session.inspect_ore_zoom.call_count == (0 if fault else 2)
    session.tap.assert_not_called()
