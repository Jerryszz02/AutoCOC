from contextlib import nullcontext
import json
import time
from unittest.mock import Mock

import pytest

from autococ.agent import ore_return as recovery
from autococ.agent.device import Device
from autococ.errors import FlowError
from autococ.ocr import OCRText
from autococ.vision import ScreenshotRecognizer


@pytest.mark.parametrize("fault", ["", "manual", "wrong_run", "no_read", "changed", "other", "already_closed",
                                   "uncertain", "old", "foreign", "different", "moved"])
def test_prior_page_needs_owned_last_input(tmp_path, monkeypatch, fault):
    run = "a" * 32
    folder = tmp_path / run / "frames"
    folder.mkdir(parents=True)
    path = folder / "frame.png"
    path.touch()
    events = [
        dict(kind="desktop_ready", verified=fault != "foreign"),
        dict(kind="ore_navigation", target="ore-equipment", current={"point": [710, 551]}, frame_number=7),
        dict(kind="tap", scene="village", point=[710, 551], frame_number=7,
             reason="manual" if fault == "manual" else "ore-equipment"),
        dict(kind="input_prepared", operation="tap", input_id=1, point=[1420, 1102]),
        dict(kind="input_returned", operation="tap", input_id=2 if fault == "other" else 1,
             point=[1420, 1102], simulated=False),
        dict(kind="observation", scene="popup", frame=str(path), confidence=.95,
             observations={"ore_inventory": {"frame_sha256": "a"}})]
    if fault == "uncertain":
        events.pop(4)
    if fault == "no_read":
        events.pop()
    if fault == "wrong_run":
        events[0]["run"] = "f" * 32
    if fault == "already_closed":
        events.append(dict(kind="input_prepared"))
    if fault == "moved":
        events[1]["current"]["point"] = [490, 510]
    if fault == "different":
        events.append(events[-1].copy())
    start = time.time() - (1500 if fault == "old" else 60)
    data = [json.dumps({"run": run, "time": start+i, **e}) for i, e in enumerate(events)]
    (folder.parent / "events.jsonl").write_text("\n".join(data))
    monkeypatch.setattr(recovery, "read_ore_inventory_snapshot", Mock(side_effect=[
        dict(frame_sha256="b" if fault == "changed" else "a", balances={"shiny": 4}),
        dict(frame_sha256="a", balances={"shiny": 5})]))
    assert recovery.previous_reading(tmp_path, run) == (None if fault else {"shiny": 4})


@pytest.mark.parametrize("fault", ["", "stop", "uncertain", "different", "no_record", "busy", "paused"])
def test_same_task_close_only_once_and_home_before_counting(monkeypatch, fault):
    d = Mock()
    d.stop.is_set.return_value = fault == "stop"
    action = dict(id="one", kind="ore_inventory", run="a"*32)
    state = dict(action=action, sealed=True, version=2, last_home={"gems": 40},
                 status="paused" if fault == "paused" else "running")
    d.store.load.return_value = state
    before_open = state.copy()
    d.store.change.return_value = nullcontext(state)
    d.session.pending.action = "battle" if fault == "busy" else None
    monkeypatch.setattr(recovery, "check_maa", Mock())
    old = {"shiny": 10} if fault != "no_record" else None
    monkeypatch.setattr(recovery, "previous_reading", Mock(return_value=old))
    proof = dict(ores={"shiny": {"amount": 9 if fault == "different" else 10}}, frames=["a", "b"])
    monkeypatch.setattr(recovery, "_read_pair", Mock(return_value=(d.session.last_snapshot, proof)))
    close = Mock(side_effect=FlowError("lost") if fault == "uncertain" else None)
    monkeypatch.setattr(recovery, "close_ore_inventory", close)
    if not fault:
        recovery.resume(d, action)
    else:
        with pytest.raises(FlowError):
            recovery.resume(d, action)
    with pytest.raises(FlowError):
        recovery.resume(d, action)
    if fault in ("", "uncertain"):
        close.assert_called_once()
        monkeypatch.setattr("autococ.agent.device.inventory", lambda _: dict(gems=40))
        d.session.verified_home = False
        with pytest.raises(FlowError):
            Device.reconcile(d, before_open)
        d.session.verified_home = True
        assert "ore_return" not in before_open
        assert Device.reconcile(d, before_open)["ores"] == old
        state["ore_return"]["token"] = "unrelated"
        with pytest.raises(FlowError):
            Device.reconcile(d, before_open)
    else:
        close.assert_not_called()


def test_star_icon_and_unverified_cross_never_trigger_replacement(tmp_path, monkeypatch):
    import numpy as np
    reader = ScreenshotRecognizer(provider=Mock())
    monkeypatch.setattr("autococ.images.read_frame", lambda _: np.zeros((1440, 2560, 3), np.uint8))
    star = OCRText("X", .81, (730, 618, 769, 657))
    close = OCRText("X", .81, (1208, 62, 1242, 98))
    for rows in ([star], [star, close], [close, close]):
        assert reader._verify_ore_cross(tmp_path / "panel.png", rows) == rows
    reader.provider.recognize_line.assert_not_called()
