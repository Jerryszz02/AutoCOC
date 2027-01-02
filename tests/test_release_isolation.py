"""Installed desktop and source worktrees must not share persistent actions."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from autococ.errors import FlowError
from autococ.overlay import Recovery
from autococ.queue_lock import live_guard, plan_lock, run_lock
from autococ.runtime_paths import initialize_release, pending_path, release_dir, state_dir
from autococ.single_round import PendingAction
from autococ.task_startup import account_reference


@pytest.fixture
def legacy(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    old = state_dir()
    old.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    return old


def test_release_has_its_own_actions_and_only_the_device_is_shared(legacy, tmp_path, monkeypatch):
    marker = legacy / "single-pending.json"
    marker.write_text(json.dumps(dict(action="battle", run="a" * 32)))
    initialize_release()
    assert state_dir() == release_dir() / "state"
    assert not pending_path().exists()
    cfg = SimpleNamespace(runtime=SimpleNamespace(dry_run=False, report_dir=tmp_path))
    with live_guard(cfg), plan_lock():
        action = PendingAction(pending_path(), "prod")
        action.begin("battle")
        with monkeypatch.context() as dev:
            dev.setattr(sys, "frozen", False)
            assert pending_path() == marker
            with plan_lock(), pytest.raises(FlowError):
                with run_lock():
                    pytest.fail("Concurrent device access")
    marker.unlink()
    with pytest.raises(FlowError, match="unconfirmed"):
        with live_guard(cfg):
            pytest.fail("Unresolved release action")
    action.confirm("battle")
    marker.write_text("corrupted dev state")
    initialize_release()
    with live_guard(cfg):
        assert not pending_path().exists()
    assert marker.read_text() == "corrupted dev state"


@pytest.mark.parametrize("record", ['{"run":"20270101-123456-123456-abcdef12","action":"battle"}', "broken"])
def test_migration_keeps_v1_or_unknown_pending(legacy, record):
    (legacy / "single-pending.json").write_text(record)
    initialize_release()
    assert pending_path().read_text() == record


def test_copy_once_without_links_or_budget_reset(legacy):
    for name in ("task-ui-cost", "exception-budget"):
        (legacy / name).mkdir()
        (legacy / name / "hold").write_text("first")
    (legacy / "task-home.png").write_bytes(b"abc")
    (legacy / "task-home.json").write_text(json.dumps({"hud": sha256(b"abc").hexdigest()}))
    initialize_release()
    (legacy / "task-home.png").write_bytes(b"changed")
    (legacy / "task-ui-cost" / "hold").write_text("edited")
    (state_dir() / "exception-budget" / "hold").write_text("release only")
    initialize_release()
    assert account_reference().read_bytes() == b"abc"
    assert (state_dir() / "task-ui-cost" / "hold").read_text() == "first"
    assert (Recovery().directory / "hold").read_text() == "release only"
    assert (legacy / "exception-budget" / "hold").read_text() == "first"


def test_failed_import_does_not_publish_partial_state(legacy):
    (legacy / "task-home.png").write_bytes(b"abc")
    with pytest.raises(FlowError):
        initialize_release()
    assert not state_dir().exists()
    (legacy / "task-home.png").unlink()
    initialize_release()
    with pytest.raises(FlowError):
        account_reference()
