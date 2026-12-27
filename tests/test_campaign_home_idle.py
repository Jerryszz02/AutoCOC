"""Home reload consumes a previously unused sample, never a battle authorization."""
import os
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import campaign_home_idle as h, tool_campaign as c
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot

ID = "e"*32


def root_with_read(tmp_path):
    root = tmp_path/"ledger"
    root.mkdir()
    path = root/f"readonly-{ID}.json"
    path.touch()
    os.utime(path, (5100, 5100))
    return root


@pytest.mark.parametrize("case", ["ok", "later", "reserved", "stage", "active", "pending", "intent", "returned"])
def test_latest_unconsumed_sample_only(tmp_path, case):
    root = root_with_read(tmp_path)
    if case == "ok":
        earlier = root/"run-earlier.json"
        earlier.touch()
        os.utime(earlier, (100, 100))
        h.available(root, ID)
        return
    path = dict(later=root/"readonly-another.json", reserved=root/"replacement-another.json",
                stage=root/"run-another.json", active=root/"active.lock", pending=tmp_path/"single-pending.json",
                intent=root/f"home-idle-{ID}-intent.json", returned=root/f"home-idle-{ID}-returned.json")[case]
    path.touch()
    with pytest.raises(FlowError):
        h.available(root, ID)


def test_readonly_has_no_matching_run_report_exception(tmp_path):
    root = root_with_read(tmp_path)
    report = root/f"run-{ID}.json"
    report.touch()
    os.utime(report, (5100, 5100))
    with pytest.raises(FlowError):
        h.available(root, ID)


@pytest.mark.parametrize("case", ["ok", "flat", "gem", "account", "attack", "number"])
def test_reload_requires_the_original_shaded_village(tmp_path, monkeypatch, case):
    old = np.random.default_rng(24).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    now = (old*.4).astype(np.uint8)
    if case == "flat":
        now = old
    elif case == "gem":
        now[164:206, 1100:1225] = 0
    elif case == "account":
        now[51:85, 120:190] = 0
    elif case == "attack":
        now[585:667, 44:120] = 0
    elif case == "number":
        now[25:55, 1100:1225] = 0
    monkeypatch.setattr(h.recovery, "reload_point", lambda _: [381, 419])
    monkeypatch.setattr(h, "image_at", lambda _: now)
    frame = SceneSnapshot("disconnected", .95, tmp_path/"idle.png", {})
    if case == "ok":
        assert h.target(frame, old) == [381, 419]
    else:
        with pytest.raises(FlowError):
            h.target(frame, old)


@pytest.mark.parametrize("case", ["ok", "unknown", "last_mismatch", "active", "repeated"])
def test_no_second_attempt_after_any_intent(tmp_path, monkeypatch, case):
    root = root_with_read(tmp_path)
    session = Mock(directory=root/"session", action_count=1, _uncertain_input=False)
    session.events_path = root/"events.jsonl"
    session.events_path.touch()
    frames = []
    for n in (1, 2):
        p = tmp_path/f"{n}.png"
        p.write_bytes(bytes([1 if case == "repeated" else n]))
        frames.append(SceneSnapshot("disconnected", .95, p, dict(observed_at_monotonic=n)))
    session.observe.side_effect = frames*2
    if case == "active":
        (root/"active.lock").touch()
    if case == "unknown":
        session.tap.side_effect = TimeoutError
    monkeypatch.setattr(h, "target", lambda f, _: [380+int(f is frames[1] and case == "last_mismatch"), 418])
    args = session, root, dict(reviewed=ID), None
    if case in ("repeated", "last_mismatch", "active"):
        with pytest.raises(FlowError):
            h.reload_once(*args)
        session.tap.assert_not_called()
        return
    if case == "unknown":
        with pytest.raises(TimeoutError):
            h.reload_once(*args)
    else:
        assert h.reload_once(*args)["needs_new_readonly"]
        assert (root/f"home-idle-{ID}-returned.json").exists()
    with pytest.raises(FlowError):
        h.reload_once(*args)
    session.tap.assert_called_once()
    with pytest.raises(FlowError, match="重连"):
        c._check_sample(root, ID, "a"*64)


@pytest.mark.parametrize("option", ["allow_games", "games", "allow_scout", "unpaid", "replace_failed", "project_frames"])
def test_cannot_mix_reconnect_with_other_actions(tmp_path, monkeypatch, option):
    monkeypatch.setattr(c, "directory", lambda: tmp_path)
    with pytest.raises(FlowError):
        c.run(h.STAGE, tmp_path/"unused", reviewed=ID, check_ledger=True, **{option: True})
