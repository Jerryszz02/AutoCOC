"""An explicit new-draft check may acknowledge a stopped battle without reviving it."""
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from autococ.agent import review
from autococ.agent.desktop import Desktop
from autococ.agent.goals import initial
from autococ.agent.store import Store
from autococ.errors import FlowError
from autococ.queue_lock import run_lock
from autococ.single_round import PendingAction


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("performance_scope", "awake"):
        monkeypatch.setattr(review, name, nullcontext)
    monkeypatch.setattr(review, "check_maa", lambda: None)
    monkeypatch.setattr(review, "account_reference", lambda: "ref")
    monkeypatch.setattr(review, "file_hash", lambda p: p)
    monkeypatch.setattr(review, "profile", lambda *args: None)
    monkeypatch.setattr(review, "inventory", lambda f: f.values)
    db = Store(tmp_path/"ledger", initialize=True)
    app = Desktop(db, "config")
    run = "f"*32
    old = db.create(dict(initial(), desktop=True, status="stopped", gems=11,
                         action=dict(kind="regular", run=run, sent=True),
                         binding=[review.SERIAL, "ref", "config"]))
    marker = tmp_path/".autococ/single-pending.json"
    session = MagicMock()
    session.pending = PendingAction(marker, run)
    session.pending.begin("battle")
    frames = [SimpleNamespace(scene="village", values=dict(gold=5000, gems=11),
                              observations=dict(frame_id=uid, source_resolution=[2560, 1440])) for uid in "ab"]
    session.observe.side_effect = frames
    connection = MagicMock(return_value=session)
    monkeypatch.setattr(review, "connect", connection)
    draft = app.call("new")["id"]
    return app, old, draft, marker, connection, session, frames


def test_stop_observation_only_on_explicit_confirmation(setup):
    app, old, draft, marker, connection, session, _ = setup
    history = app.call("state", old)
    assert app.call("state", draft)["review"] == old
    assert "review" not in history
    connection.assert_not_called()
    args = dict(op="review", task=draft, version=0, expected=old)
    with run_lock(), pytest.raises(FlowError):
        app.call(**args)
    connection.assert_not_called()
    result = app.call(**args)
    assert "review" not in result and result["state"]["status"] == "draft"
    assert not marker.exists() and app.call("state", old) == history
    assert session.observe.call_count == 2 and session.close.called
    session.click.assert_not_called()
    session.tap.assert_not_called()
    with pytest.raises(FlowError):
        app.call(**args)
    connection.assert_called_once()


@pytest.mark.parametrize("fault", ["gems", "stock", "scene", "serial", "stale", "other_owner", "request", "running",
                                   "old_version", "wrong_task", "repeated", "account", "not_desktop", "unverified",
                                   "resolution", "launch_failure", "changed_owner", "draft_changed"])
def test_pending_survives_inconclusive_or_stale_review(setup, fault):
    app, old, draft, marker, connection, session, frames = setup
    if fault == "gems":
        for f in frames:
            f.values["gems"] = 12
    if fault == "stock":
        frames[1].values["gold"] = 12
    if fault == "scene":
        frames[0].scene = "settlement"
    if fault == "serial":
        with app.store.change(old) as s:
            s["binding"][0] = "other"
    if fault == "stale":
        frames[1].observations["frame_id"] = "a"
    if fault in ("other_owner", "request"):
        marker.write_text(json.dumps(dict(run="e"*32 if fault == "other_owner" else "f"*32,
                                          action="request" if fault == "request" else "battle")))
    if fault == "running":
        with app.store.change(old) as s:
            s["status"] = "running"
    if fault == "repeated":
        frames[1].observations["repeated_pixels"] = True
    if fault == "account":
        frames[1].observations["account_in_use"] = True
    if fault == "not_desktop":
        with app.store.change(old) as s:
            s["desktop"] = False
    if fault == "unverified":
        session.verified_home = False
    if fault == "resolution":
        frames[1].observations["source_resolution"] = [1280, 720]
    if fault == "launch_failure":
        connection.side_effect = FlowError("foreground")
    if fault == "changed_owner":
        session.check_device.side_effect = lambda: marker.write_text("{}")
    if fault == "draft_changed":
        session.check_device.side_effect = lambda: app.store.adjust(draft, "2", 0)
    with pytest.raises(FlowError):
        app.call("review", draft, version=int(fault == "old_version"), expected=draft if fault == "wrong_task" else old)
    assert marker.exists()
    if connection.called and fault != "launch_failure":
        session.close.assert_called_once()
    session.click.assert_not_called()
    session.tap.assert_not_called()
