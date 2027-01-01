import json
from dataclasses import asdict

import pytest

from autococ.agent.desktop import Desktop
from autococ.agent.goals import Plan, begin, confirm, initial
from autococ.agent.planner import diagnose, propose
from autococ.agent.store import BudgetError, Store, Wallet
from autococ.errors import FlowError


@pytest.fixture
def app(tmp_path):
    return Desktop(Store(tmp_path / "test.db", initialize=True), tmp_path / "config.toml")


def reply(data):
    return json.dumps(dict(choices=[dict(message=dict(content=json.dumps(data)), finish_reason="stop")],
                           usage=dict(prompt_tokens=800, completion_tokens=50))).encode()


def test_no_device_on_history_or_plan(app):
    task = app.call("new")["id"]
    plan = app.call("plan", task, version=0, message="a", plan=dict(battles=1), budget=.05)
    assert plan["bill"]["limit"] == .05
    with pytest.raises(FlowError):
        app.call("plan", task, version=1, message="a", plan=dict(battles=9), budget=None)
    assert app.call("state", task)["state"]["plan"]["battles"] == 1
    assert app.call("state", task)["bill"]["limit"] == .05 and app.engine is None
    with app.store.change(task) as s:
        s["status"] = "done"
    for op in ("start", "budget", "plan"):
        with pytest.raises(FlowError):
            app.call(op, task, version=1)
    assert app.engine is None


def test_deadline_charge_and_local_budget(app):
    t = app.store.create(initial(), ".04")
    wallet = Wallet(app.store, t, available=lambda _: 5)
    calls = []

    def timeout(*args):
        calls.append(1)
        raise TimeoutError()

    with pytest.raises(FlowError):
        propose(wallet, "打一局", "1", transport=timeout)
    assert app.store.bill(t)["pending"] == .036864
    with pytest.raises(BudgetError):
        propose(wallet, "打一局", "2", transport=timeout)
    assert propose(wallet, "停止", "3", transport=timeout)["action"] == "stop"
    app.store.adjust(t, .2, 0)
    with pytest.raises(BudgetError):
        propose(wallet, "打一局", "1", transport=timeout)
    result = propose(wallet, "打一局", "2", transport=lambda *_: reply(dict(action="set", plan={"battles": 1})))
    assert result["preview"]["battles"] == 1
    assert calls == [1] and app.store.bill(t)["cost"] == .002
    assert app.store.load(t)["plan"] is None


def test_late_proposal_charged_without_replacing_newer_goal(app):
    t = app.store.create(initial())
    wallet = Wallet(app.store, t, available=lambda _: 5)

    def slow(*args):
        confirm(app.store, t, 0, "new", dict(battles=6))
        return reply(dict(action="set", plan=dict(battles=2)))

    with pytest.raises(FlowError, match="过期"):
        propose(wallet, "打两场", "old", transport=slow)
    assert app.store.load(t)["plan"]["battles"] == 6
    assert app.store.bill(t)["cost"] == .002


def test_confirmation_is_tied_to_preview(app):
    t = app.store.create(initial())
    confirm(app.store, t, 0, "a", dict(full=["gold"]))
    with app.store.change(t) as s:
        s.update(status="running", count=2)
        begin(s, "regular")
        s["action"]["deployed"] = True
    stale = asdict(Plan(full=["gold"], battles=7))
    with pytest.raises(FlowError, match="进度"):
        confirm(app.store, t, 1, "b", dict(battles=5), "append", budget=None, preview=stale)
    assert app.store.bill(t)["limit"] == 1
    assert app.store.load(t)["plan"]["battles"] == 0


def test_recovery_has_no_coordinates_or_arbitrary_output(app):
    t = app.store.create(initial())
    wallet = Wallet(app.store, t, available=lambda _: 5)
    with pytest.raises(FlowError):
        diagnose(wallet, "popup", False, "p", transport=lambda *_: reply({"action": "inspect", "x": 2}))
    assert diagnose(wallet, "unknown", True, "q", transport=lambda *_: reply({"action": "wait"})) == "wait"
    assert app.store.bill(t)["cost"] == .004


def test_private_content_stays_local(app):
    t = app.store.create(initial())
    wallet = Wallet(app.store, t, available=lambda _: 5)
    for text in ("我的账号是某某", "看看 https://example.org", "验证码1234", "邮箱 a@example.org"):
        with pytest.raises(ValueError):
            propose(wallet, text, "msg", transport=lambda *_: pytest.fail("unexpected external request"))
    assert app.store.bill(t)["calls"] == 0


def test_refresh_cannot_start_a_different_revision(app, monkeypatch):
    task = app.call("new")["id"]
    app.call("plan", task, version=0, message="a", plan={"battles": 1}, text="打一场")
    app.call("plan", task, version=1, message="b", plan={"battles": 3}, text="改为三场")
    monkeypatch.setattr("autococ.agent.desktop.Engine", lambda *_: pytest.fail("unexpected device owner"))
    with pytest.raises(FlowError, match="重新核对"):
        app.call("start", task, version=1)
    for i in range(90):
        app.store.log(task, event="库存判定", count=i)
    recent = app.call("state", task)
    assert recent["messages"] == ["打一场", "改为三场"]
    assert len(recent["events"]) == 80
    assert app.engine is None and recent["state"]["status"] == "draft"


def test_completed_round_with_missing_result_is_not_a_loss():
    from autococ.agent.goals import finish

    s = dict(initial(), status="running", plan=asdict(Plan(battles=3)))
    for result in ({"victory": True}, {"victory": False}, {}):
        finish(s, begin(s, "regular"), dict(result, ended=True, deployed=True))
    assert (s["count"], s["wins"], s["unknown_results"]) == (3, 1, 1)
