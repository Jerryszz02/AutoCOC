"""Synthetic replay proof and one-shot behavior. No game or model access."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import hashlib
import time

import numpy as np
import pytest

from autococ.agent import defense
from autococ.agent.device import Device, NetworkReview
from autococ.errors import FlowError


def frame(uid, live=False):
    labels = (defense._LIVE if live else defense._RESULT).copy()
    labels["TestVillage" if live else "TESTVILLAGE"] = (62, 30, 188, 64) if live else (364, 84, 487, 116)
    if not live:
        labels["35%"] = (602, 199, 677, 240)
    return SimpleNamespace(
        screenshot_path=uid, scene="battle" if live else "popup", confidence=.99,
        observations=dict(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
                          buttons=[], frame_id=uid, observed_at_monotonic=time.monotonic() - 1,
                          matched_reasons=[] if live else ["verified_live_defense_result"],
                          ocr=[dict(text=k, bbox=v, confidence=.99) for k, v in labels.items()]))


@pytest.fixture
def pixels(monkeypatch):
    image = np.zeros((1440, 2560, 3), dtype=np.uint8)
    monkeypatch.setattr(defense, "_BUTTON", hashlib.sha256(image[1158:1406, 44:296].tobytes()).hexdigest())
    monkeypatch.setattr(defense, "read_frame", lambda path: image)
    return image


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("invalid", ["missing", "duplicate", "shift", "purchase", "button", "account",
                                     "low", "resolution", "stale", "name"])
def test_defense_rejects_unsafe_proof(pixels, live, invalid):
    f = frame("a", live)
    assert defense.defender(f, live=live)
    o = f.observations
    rows = o["ocr"]
    if invalid == "missing":
        rows.pop()
    if invalid == "duplicate":
        rows.append(rows[0])
    if invalid == "shift":
        rows[0]["bbox"] = [0, 0, 50, 35]
    if invalid == "purchase":
        rows.append(dict(text="购买", bbox=[80, 40, 100, 60], confidence=1))
    if invalid == "button":
        o["buttons"] = [{"name": "close"}]
    if invalid == "account":
        o["account_in_use"] = True
    if invalid == "low":
        rows[0]["confidence"] = .94
    if invalid == "resolution":
        o["source_resolution"] = [1280, 720]
    if invalid == "stale":
        o["repeated_pixels"] = True
    if invalid == "name":
        next(r for r in rows if "test" in r["text"].lower())["confidence"] = .70
    assert not defense.defender(f, live=live)


def test_defense_button_cannot_change(pixels):
    f = frame("a")
    assert defense.defender(f)
    pixels[1300, 160] = 1
    assert not defense.defender(f)


@pytest.fixture
def device(pixels):
    d = Mock()
    d.stop.is_set.return_value = False
    d.session.client_version, d.session.client_version_code = "19.32.21", 190032022
    d.session.pending.action = None
    s = dict(version=3, gems=50, observed=time.time()-200, last_reload=time.time()-150, status="running")
    d.store.load.side_effect = lambda t: dict(s)
    d.store.change.side_effect = lambda *args, **kwargs: nullcontext(s)
    return d, s


def show(d, live=False):
    a, b = frame("a", live), frame("b", live)
    b.observations["observed_at_monotonic"] = time.monotonic()
    d.session.observe.side_effect = [a, b]
    d.session.last_snapshot = b
    return a, b


def witness(d):
    show(d, True)
    with pytest.raises(NetworkReview):
        Device.restore(d, None, {})
    d.session.tap.assert_not_called()


def test_replay_once_and_resume_without_counting_attack(device):
    d, s = device
    witness(d)
    assert "TESTVILLAGE" not in str(s["defense"])
    show(d)
    Device.restore(d, None, {})
    assert s["defense"]["attempted"] and "count" not in s
    show(d)
    with pytest.raises(FlowError):
        Device.restore(d, None, {})
    d.session.tap.assert_called_once()


@pytest.mark.parametrize("case", ["missing", "old", "new_reload", "different", "no_home", "sent",
                                  "paused", "pending", "stop", "same", "expired", "version", "time"])
def test_defense_requires_current_ownership_and_matching_replay(device, case):
    d, s = device
    if case != "missing":
        witness(d)
    a, b = show(d)
    if case == "old":
        s.update(last_reload=time.time()-700, observed=time.time()-900)
        s["defense"]["reload"] = s["last_reload"]
    if case == "new_reload":
        s["last_reload"] += 1
    if case == "different":
        for f in (a, b):
            f.observations["ocr"][-2]["text"] = "SomeoneElse"
    if case == "no_home":
        s["observed"] = None
    if case == "sent":
        s["action"] = {"sent": True}
    if case == "paused":
        s["status"] = "paused"
    if case == "pending":
        d.session.pending.action = "battle"
    if case == "stop":
        d.stop.is_set.return_value = True
    if case == "same":
        b.observations["frame_id"] = "a"
    if case == "expired":
        a.observations["observed_at_monotonic"] -= 15
        b.observations["observed_at_monotonic"] -= 15
    if case == "version":
        d.session.client_version = "other"
    if case == "time":
        b.observations["observed_at_monotonic"] = a.observations["observed_at_monotonic"]
    with pytest.raises(FlowError):
        Device.restore(d, None, {})
    d.session.tap.assert_not_called()


def test_unknown_return_receipt_not_replayed(device):
    d, s = device
    witness(d)
    show(d)
    d.session.tap.side_effect = FlowError("input result unknown")
    with pytest.raises(FlowError):
        Device.restore(d, None, {})
    assert s["defense"]["attempted"]
    show(d)
    with pytest.raises(FlowError):
        Device.restore(d, None, {})
    d.session.tap.assert_called_once()
