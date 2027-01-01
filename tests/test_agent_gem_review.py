"""A higher reading alone is never permission to clear a pending battle."""
from types import SimpleNamespace
from unittest.mock import Mock
import json
import threading

import pytest

from autococ.agent import device
from autococ.agent.goals import initial
from autococ.agent.store import Store
from autococ.errors import Refused


def battle_log(action, before, after):
    rows = []
    seq = 0
    def record(kind, **extra):
        rows.append(dict(kind=kind, battle_id=action["id"], run=action["run"], frame_number=n, **extra))

    for n, scene in enumerate(["village"] * 3 + ["search", "training", "enemy_village", "battle",
                                                "settlement"] + ["village"] * 3, 1):
        record("observation", scene=scene, observations=dict(
            frame_id=str(n), village_type="home", resources=(before if n <= 3 else after).copy()))
        if n == 5:
            record("search_reserved", cost=1800)
        if n == 7:
            record("timeline_effect", command=dict(kind="deploy_troop", status="confirmed"))
        if 3 <= n <= 8:
            seq += 1
            point = {3: [164, 1256], 4: [388, 1034], 5: [2296, 1286], 8: [1282, 1238]}.get(n)
            key = dict(operation="tap" if point else "frozen_tap", point=point or [50, 80],
                       display=2, input_id=seq)
            record("input_prepared", **key)
            record("input_returned", simulated=False, **key)
    return rows


@pytest.mark.parametrize("fault", ["", "decrease", "strict", "not_home", "conflict", "other_owner", "wrong_token",
                                  "changed", "incomplete", "extra_input", "payment", "mismatch", "stale",
                                  "account", "late_change", "repeated", "simulated", "no_receipt", "stopped",
                                  "wrong_type", "no_deploy", "bad_cost", "duplicate", "other_path", "popup"])
def test_only_reconcile_audited_positive_battle_delta(tmp_path, monkeypatch, fault):
    db = Store(tmp_path / "tasks.db", initialize=True)
    action = dict(kind="regular", run="b" * 32, id="a" * 32, reserved=True, deployed=True, sent=True, scouted=True)
    before = dict(gems=100, gold=9000, elixir=2000, dark_elixir=30)
    after = dict(before, gems=99 if fault == "decrease" else 110)
    rows = battle_log(action, before, after)
    if fault == "wrong_type":
        action["kind"] = "collect"
    if fault == "no_deploy":
        action["deployed"] = False
    task = db.create(dict(initial(), status="running", action=action, last_home=before, gems=100))
    d = object.__new__(device.Device)
    d.store, d.task, d.folder = db, task, tmp_path
    d.stop, d.strict, d.run = threading.Event(), fault == "strict", "c" * 32
    session = d.session = Mock()
    session.verified_home = fault != "not_home"
    session.pending.action = "request" if fault == "conflict" else "battle"
    session.last_snapshot = SimpleNamespace(observations={"frame_id": "new1"}, values=after)
    second = SimpleNamespace(observations={"frame_id": "new2"}, values=after.copy())
    session.observe.return_value = second
    monkeypatch.setattr(device, "inventory", lambda f: f.values)
    if fault == "other_owner":
        session.pending._check_owner.side_effect = Refused("owner")
    if fault == "stopped":
        d.stop.set()
    if fault == "late_change":
        second.values["gems"] += 1
    if fault == "repeated":
        second.observations["frame_id"] = "new1"
    if fault == "account":
        second.observations["account_in_use"] = True
    if fault == "changed":
        rows[-1]["observations"]["resources"]["gold"] += 1
    if fault == "stale":
        rows[-1]["observations"]["frame_id"] = "1"
    if fault == "popup":
        rows[-2]["scene"] = "popup"
    if fault == "incomplete":
        rows.pop(-4)
    if fault == "extra_input":
        rows.extend([dict(r, frame_number=11, input_id=7) for r in rows[-5:-3]])
    if fault == "bad_cost":
        next(r for r in rows if r["kind"] == "search_reserved")["cost"] = 5000
    if fault in ("payment", "mismatch", "simulated", "duplicate"):
        first = next(r for r in rows if r["kind"] == "input_returned")
        if fault == "payment":
            first["point"][:] = [2010, 135]
        if fault == "mismatch":
            first["point"] = [10, 12]
        if fault == "simulated":
            first["simulated"] = True
        if fault == "duplicate":
            rows.insert(rows.index(first), first)
    if fault == "other_path":
        rows[1]["run"] = "d" * 32
    folder = tmp_path / action["run"]
    folder.mkdir()
    (folder / "events.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    if fault != "no_receipt":
        db.log(task, event="工具回执", tool="regular", run=action["run"], ended=True, deployed=True,
               token="other" if fault == "wrong_token" else action["id"],
               reason="Gem balance changed during battle or could not be reverified")
    s = db.load(task)
    if fault:
        with pytest.raises(Refused):
            d.review_increase(s)
        assert s == db.load(task) and s["gems"] == 100
    else:
        d.review_increase(s)
        updated = db.load(task)
        assert updated["gems"] == s["gems"] == 110 and updated["last_home"] == before
        assert updated["gem_review"]["inputs"] == 6 and updated["action"] == action
        assert db.recent(task)[0]["before"] == 100
    session.tap.assert_not_called()
    session.pending.confirm.assert_not_called()
