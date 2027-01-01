"""Fault injection, including all fourteen recorded v1 interruption causes (no original frames)."""
from threading import Event
from types import SimpleNamespace

import pytest

from autococ.agent.device import ordinary_disconnect
from autococ.agent.engine import Engine
from autococ.agent.goals import confirm, initial
from autococ.agent.planner import validate
from autococ.agent.store import Store, Wallet
from autococ.errors import FlowError


class FakeDevice:
    run = "simulated"

    def __init__(self, store, task, path, stop, **kwargs):
        self.store, self.task = store, task
        self.wallet = Wallet(store, task, available=lambda _: 10)
        self.called = []
        self.entered, self.go = Event(), Event()

    def open(self, s):
        self.called.append("open")

    def observe(self, s):
        self.open(s)
        return dict(gold=9000, gems=10), {"gold": 10000}

    def log(self, *a, **k):
        pass

    def perform(self, kind, token, values):
        self.called.append(kind)
        self.entered.set()
        assert self.go.wait(10)
        return dict(ended=True, deployed=True, victory=False)

    def reconcile(self, s):
        self.called.append("reconcile")
        return dict(ended=True, recovered=True)

    def compact(self):
        pass

    def disconnect(self):
        pass


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    from contextlib import nullcontext
    monkeypatch.setattr("autococ.agent.engine.performance_scope", nullcontext)
    db = Store(tmp_path/"test.db", initialize=True)
    task = db.create(initial())
    confirm(db, task, 0, "plan", {"battles": 1})
    return db, task, Engine(db, task, None, factory=FakeDevice)


@pytest.mark.parametrize("failure", ["dns", "timeout", 408, 429, 503, 401, 403, 200])
def test_balance_failure_never_opens_search_or_reserves(scenario, monkeypatch, failure):
    import socket
    from unittest.mock import Mock
    from autococ.task_ledger import BalanceUnavailable, balance
    from autococ.agent.store import BudgetError

    db, task, e = scenario
    e.device = FakeDevice(db, task, None, e.stop)
    e.device.wallet.available = balance
    e.wake.set()
    with db.change(task) as s:
        s.update(status="running", started=1)
    connection = Mock()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setattr("autococ.task_ledger.http.client.HTTPSConnection", lambda *a, **k: connection)
    if failure in ("dns", "timeout"):
        connection.request.side_effect = socket.gaierror() if failure == "dns" else TimeoutError()
    else:
        response = connection.getresponse.return_value
        response.status = failure
        response.read.return_value = (b'{"is_available":false,"balance_infos":'
                                      b'[{"currency":"CNY","total_balance":"0"}]}')
    retry = failure in ("dns", "timeout", 408, 429, 503)
    with pytest.raises(BalanceUnavailable if retry else BudgetError) as caught:
        e.step(db.load(task))
    e.on_error(caught.value)
    s = db.load(task)
    assert s["status"] == ("running" if retry else "budget")
    assert ("30 秒后复查" in s["phase"]) == retry
    assert not s["action"] and not s["searches"] and db.bill(task)["calls"] == 0
    assert e.device.called == ["open"]
    connection.close.assert_called_once()
    if retry:
        e.device.wallet.available = lambda _: 10
        e.device.go.set()
        e.step(s)
        assert db.load(task)["count"] == 1
        assert e.device.called == ["open", "open", "regular"]


@pytest.mark.parametrize("state", ["off", "ready", "booting", "stopping"])
def test_interrupted_close_never_starts_or_closes_again(tmp_path, monkeypatch, state):
    from unittest.mock import Mock
    from autococ.agent import device

    d = Mock(path=tmp_path/"config", marker=tmp_path/"marker", binding=[device.SERIAL, "hash", "hash"])
    startup = Mock()
    monkeypatch.setattr(device, "Startup", lambda *a: startup)
    monkeypatch.setattr(device, "state", lambda _: state)
    monkeypatch.setattr(device, "storage", lambda _: 5 * 1024**3)
    monkeypatch.setattr(device, "file_hash", lambda _: "hash")
    monkeypatch.setattr(device, "check_maa", lambda: None)
    monkeypatch.setattr(device, "profile", lambda *a: None)
    s = dict(action=dict(kind="close"))
    if state == "off":
        device.Device.open(d, s)
    else:
        with pytest.raises(FlowError, match="等待" if state == "stopping" else "禁止重复发送"):
            device.Device.open(d, s)
    startup.command.assert_called_once_with("info", "--vmindex", "1")
    startup.connect.assert_not_called()


def test_single_owner_and_read_only_history(scenario):
    db, t, e = scenario
    e.start(1)
    try:
        assert e.device.entered.wait(3)
        assert db.recent(t) and db.load(t)["status"] == "running"
        with pytest.raises(FlowError):
            Engine(db, t, None, factory=FakeDevice).start(2)
        e.control("pause")
        assert db.load(t)["status"] == "pausing"
        e.device.go.set()
        for _ in range(100):
            if db.load(t)["status"] == "paused":
                break
            Event().wait(.02)
        assert db.load(t)["status"] == "paused"
        with pytest.raises(FlowError, match="计划已更新"):
            e.control("resume", version=2)
        assert db.load(t)["status"] == "paused"
        with pytest.raises(FlowError):
            Engine(db, t, None, factory=FakeDevice).start(3)
        e.control("resume")
        e.thread.join(3)
        assert db.load(t)["status"] == "done"
        assert e.device.called.count("regular") == 1
    finally:
        e.stop.set()
        e.wake.set()
        e.device.go.set()


def test_stop_never_resurrects(scenario):
    db, t, e = scenario
    e.start(1)
    assert e.device.entered.wait(3)
    e.control("stop")
    e.device.go.set()
    e.thread.join(3)
    assert db.load(t)["status"] == "stopped"
    with pytest.raises(FlowError):
        Engine(db, t, None, factory=FakeDevice).start(3)
    with pytest.raises(FlowError):
        confirm(db, t, 3, "late", {"battles": 9})


# Captured stop reason categories in chronological order. Simulate control flow only.
@pytest.mark.parametrize("cause", [
    "033026 convex hull", "035034 consumption", "064509 disconnected collect",
    "065652 first deployment boundary", "073640 account HUD", "080705 disconnected scout",
    "083234 disconnected battle", "085242 account HUD", "090416 disconnected battle",
    "095846 disconnected home", "104721 inventory discrepancy", "110731 disconnected return",
    "122249 disconnected settlement", "134716 missing card",
])
def test_v1_recovery(scenario, cause):
    db, t, e = scenario
    e.device = FakeDevice(db, t, None, e.stop)
    with db.change(t) as s:
        s.update(status="running", started=1)
        if "home" not in cause and "HUD" not in cause:
            s["action"] = dict(kind="collect" if "collect" in cause else "regular", id="old",
                               deployed=any(k in cause for k in ("consumption", "settlement", "return",
                                                                 "discrepancy", "battle")))
    e.wake.set()
    e.on_error(FlowError(cause))
    before = db.load(t)
    assert before["status"] == "running" and before["retries"] == 1
    if before["action"]:
        e.step(before)
        assert db.load(t)["count"] == int(before["action"]["deployed"])
        assert e.device.called == ["open", "reconcile"]
    else:
        assert e.device.called == []


@pytest.mark.parametrize("reply", [
    {"action": "tap", "x": 17}, {"action": "set", "plan": {"before": ["buy"]}},
    {"action": "set", "plan": {"battles": True}}, {"action": "stop", "budget": None},
    {"action": "edit", "plan": {"coordinates": [2, 4]}}, {"action": "append", "plan": {"battles": -1}},
])
def test_no_arbitrary_tools(reply):
    with pytest.raises((ValueError, TypeError)):
        validate(initial(), reply)


@pytest.mark.parametrize("label", ["另一台设备", "重新登录", "购买", "充值", "切换账号", "更新"])
def test_unsafe_reconnect(label):
    frame = SimpleNamespace(scene="disconnected", confidence=1, observations={"ocr": [{"text": label}]})
    assert not ordinary_disconnect(frame)


def test_ore_after_battle_cannot_search(tmp_path, monkeypatch):
    from autococ.agent import device
    from autococ.agent.device import Device
    from autococ.task_ledger import file_hash

    cfg = tmp_path / "fixture"
    cfg.write_bytes(b"local fixture")
    sim = object.__new__(Device)
    sim.strict = True
    sim.reference = sim.path = cfg
    sim.binding = [device.SERIAL, file_hash(cfg), file_hash(cfg)]
    sim.stop, sim.folder = Event(), tmp_path
    sim.log = lambda *args, **kwargs: None
    sim.session = SimpleNamespace(check_device=lambda: None, begin_task=lambda: None,
                                  pending=SimpleNamespace(check=lambda: None, action=None))

    def ore(session):
        assert session.searches_left == session.battle_search_limit == 0
        return SimpleNamespace(status="succeeded", reason="stable", metrics={
            "inventory": {"ores": {"shiny": {"amount": 75}, "glowy": {"amount": 22}, "starry": {"amount": 0}}}
        })

    monkeypatch.setattr(device, "profile", lambda *args: None)
    monkeypatch.setattr(device, "SingleRunner", lambda *args, **kw: SimpleNamespace(_handler=lambda name: ore))
    result = sim.perform("ore_inventory", "one", {})
    assert result["ores"] == {"shiny": 75, "glowy": 22, "starry": 0}


def test_sealed_ore_retry_after_stock_goal(scenario):
    from autococ.agent.goals import begin, finish, pick

    db, t, _ = scenario
    confirm(db, t, 1, "change", dict(full=["gold"], ore=True, close=True))
    s = db.load(t)
    s.update(started=0, status="running", inventory=dict(gold=10000), capacities=dict(gold=10000))
    assert pick(s, 2) == "ore_inventory"
    token = begin(s, "ore_inventory")
    s.update(inventory=None, capacities={})
    finish(s, token, dict(ores={"shiny": 5}))
    assert pick(s, 50) == "close"
    finish(s, begin(s, "close"), {})
    assert pick(s, 60) == "done"

def test_only_fresh_pinned_hud_can_back_defense(tmp_path, monkeypatch):
    from autococ import device_reader, hybrid_battle_map, task_welcome
    from autococ.agent import device

    d = object.__new__(device.Device)
    d.folder = tmp_path / "runs" / "task"
    d.folder.mkdir(parents=True)
    d.run = "a" * 32
    d.binding = ["serial", "verified", "settings"]
    d.marker = tmp_path / "pending"
    d.reference = tmp_path / "home"
    d.reference.write_bytes(b"user")
    frame = SimpleNamespace(screenshot_path=tmp_path / "verified")
    frame.screenshot_path.write_bytes(b"hud")
    calls = []
    monkeypatch.setattr(device_reader, "_check_home", lambda a, b: calls.append((a, b)))
    monkeypatch.setattr(hybrid_battle_map, "image_at", lambda p: p.read_bytes())
    monkeypatch.setattr(device, "inventory", lambda _: {"gems": 42})
    session = SimpleNamespace(agent_daily=True, agent_home=d.home_reference)
    with pytest.raises(FlowError):
        task_welcome._reference(session)
    d.remember_home(frame)
    assert task_welcome._reference(session) == (b"hud", 42, d.run)
    assert calls == [(b"user", b"hud")] * 2
    with monkeypatch.context() as m:
        m.setattr(device.time, "time", lambda: 10**11)
        with pytest.raises(FlowError):
            task_welcome._reference(session)
    with monkeypatch.context() as m:
        m.setattr(d, "binding", ["different"])
        with pytest.raises(FlowError):
            task_welcome._reference(session)
    (d.folder.parent / "last-verified.png").write_bytes(b"changed")
    with pytest.raises(FlowError):
        task_welcome._reference(session)
    d.remember_home(frame)
    d.marker.touch()
    with pytest.raises(FlowError):
        task_welcome._reference(session)

def test_compact_only_current_and_confirmed_run(tmp_path):
    from autococ.agent.device import Device

    d = object.__new__(Device)
    d.marker = tmp_path / "pending"
    d.folder = tmp_path.resolve() / "task"
    old, other, current = ("a" * 32, "b" * 32, "c" * 32)
    d.session = SimpleNamespace(directory=d.folder / current)
    folders = [d.folder / name / "frames" for name in (old, other, current)]
    for folder in folders:
        folder.mkdir(parents=True)
        for i in range(10):
            (folder / f"{i:05d}-frame.png").touch()
        (folder / "unrelated.png").touch()
    d.marker.touch()
    d.compact(reconciled=old)
    assert [len(list(p.iterdir())) for p in folders] == [11, 11, 11]
    d.marker.unlink()
    d.compact(reconciled="../" + other)
    assert [len(list(p.iterdir())) for p in folders] == [11, 11, 2]
    d.compact(reconciled=old)
    assert [len(list(p.iterdir())) for p in folders] == [7, 11, 2]
    assert all((p / "unrelated.png").exists() for p in folders)


def test_compact_retains_unresolved_reconnects_and_unrelated_files(tmp_path):
    from autococ.agent.device import Device

    d = object.__new__(Device)
    d.marker = tmp_path / "pending"
    d.folder = tmp_path.resolve() / "task"
    old, other, current = ("a" * 32, "b" * 32, "c" * 32)
    d.session = SimpleNamespace(directory=d.folder / current / old)
    cases = [("1" * 32, old), ("2" * 32, old), ("3" * 32, other), ("foreign", old)]
    folders = [d.folder / attempt / target / "frames" for attempt, target in cases]
    for folder in folders:
        folder.mkdir(parents=True)
        for i in range(35):
            (folder / f"{i:05d}-desktop-ready.png").touch()
        (folder / "reference.png").touch()
    d.marker.touch()
    d.compact(failed=True, reconciled=old)
    assert all(len(list(p.iterdir())) == 36 for p in folders)
    d.marker.unlink()
    d.compact(failed=True, reconciled=old)
    assert [len(list(p.iterdir())) for p in folders] == [7, 7, 36, 36]
    assert all((p / "reference.png").exists() for p in folders)


def test_unknown_scene_diagnosed_once_until_confirmed_home(scenario, monkeypatch):
    from autococ.agent import planner
    from autococ.agent.device import Device

    db, task, _ = scenario
    obj = object.__new__(Device)
    obj.task, obj.store, obj.run, obj.wallet, obj.stop = task, db, "fixture", object(), Event()
    obj.session = SimpleNamespace(observe=lambda _: SimpleNamespace(scene="unknown", observations={}))
    with db.change(task) as s:
        s.update(status="running", retries=3)
    calls = []
    monkeypatch.setattr(planner, "diagnose", lambda *a, **k: calls.append(a[1]) or "wait")
    with pytest.raises(FlowError, match="等待画面恢复"):
        obj.restore(None, {})
    obj.restore(None, {})
    assert calls == ["unknown"] and db.load(task)["diagnosed"] == ["unknown"]


@pytest.mark.parametrize("stage,placed", [
    ("enemy_village", False), ("battle", True), ("settlement", True), ("village", True),
    ("village", False), ("collect", False), ("request", False),
])
def test_reconnect_before_during_after_deployment(scenario, monkeypatch, stage, placed):
    from unittest.mock import Mock, call
    from autococ.agent import device
    from autococ.agent.goals import begin, finish
    from autococ.recovery import RETRY_REGION

    db, task, _ = scenario
    d = object.__new__(device.Device)
    d.store, d.task, d.session, d.stop, d.log = db, task, Mock(), Mock(), Mock()
    d.stop.is_set.return_value = False
    before = dict(gold=9000, gems=10)
    after = dict(gold=7200 if not placed else 9500, gems=10)
    kind = stage if stage in ("collect", "request") else "regular"
    with db.change(task) as s:
        s.update(status="running", started=1, gems=10, last_home=before)
        token = begin(s, kind)
        s["action"].update(deployed=placed, reserved=True, sent=True)
    action = db.load(task)["action"]

    def disconnected(number):
        return SimpleNamespace(scene="disconnected", confidence=1, observations=dict(
            frame_id=number, buttons=[dict(name="retry", point=[381, 419], bbox=[320, 390, 480, 440], confidence=1)],
            ocr=[dict(text=t, confidence=1, bbox=[400, y, 650, y+20]) for t, y in (
                ("还在吗？", 290), ("因为太久没有进行操作，您已断开连接。", 330), ("重新载入游戏", 400))]))

    a, b = disconnected("a"), disconnected("b")
    home = SimpleNamespace(scene="village", observations={})
    settlement = SimpleNamespace(scene="settlement", observations={})
    actual = (home if stage in ("village", "collect", "request") else settlement if stage == "settlement"
              else SimpleNamespace(scene=stage, observations={}))
    d.session.observe.side_effect = [a, a, a, b, a, b, actual]
    d.session.wait_for.side_effect = [settlement, home] if stage in ("battle", "enemy_village") else [home]
    d.session.pending.action = "battle" if kind == "regular" else kind
    with pytest.raises(FlowError, match="断线画面已变化"):
        d.restore(Mock(), action)
    d.session.click.assert_not_called()
    with pytest.raises(FlowError, match="重连后重新绑定"):
        d.restore(Mock(), action)
    with pytest.raises(FlowError, match="等待上一轮重连"):
        d.restore(Mock(), action)
    d.restore(Mock(), action)
    calls = [call(b, "retry", region=RETRY_REGION)]
    if actual is not home:
        calls.append(call(settlement, "return_home"))
    assert d.session.click.call_args_list == calls
    assert db.load(task)["action"] == action
    d.strict = False
    d.session.last_snapshot = home
    monkeypatch.setattr(device, "inventory", lambda frame: after if frame is home else None)
    if kind == "request":
        with pytest.raises(device.Refused, match="禁止重放"):
            d.reconcile(db.load(task))
        d.session.pending.confirm.assert_not_called()
        return
    result = d.reconcile(db.load(task))
    d.session.pending.confirm.assert_called_once_with(d.session.pending.action)
    with db.change(task) as s:
        finish(s, token, result)
        with pytest.raises(FlowError, match="重复"):
            finish(s, token, result)
    assert db.load(task)["count"] == int(placed)
    d.session.tap.assert_not_called()


@pytest.mark.parametrize("fault", ["", "bad_text", "header", "low", "shift", "account", "duplicate", "payment"])
def test_network_disconnect_requires_the_exact_central_dialog(fault):
    rows = [
        dict(text="连接中断", bbox=(329, 291, 429, 326), confidence=.999),
        dict(text="与服务器失去连接，请检查您的网络连接后再次尝试。", bbox=(330, 332, 756, 358), confidence=.999),
        dict(text="重试", bbox=(337, 407, 375, 430), confidence=.999),
    ]
    button = dict(name="retry", text="重试", point=[356, 418], bbox=list(rows[-1]["bbox"]), confidence=.999)
    if fault == "bad_text":
        rows[1]["text"] = "操作失败，请重试"
    if fault == "header":
        rows[0]["bbox"] = (329, 120, 429, 160)
    if fault == "low":
        rows[1]["confidence"] = .85
    if fault == "shift":
        button["bbox"][0] += 2
    if fault == "account":
        rows.append(dict(text="其他设备登录"))
    if fault == "duplicate":
        rows.append(rows[2])
    if fault == "payment":
        rows.append(dict(text="确认支付"))
    frame = SimpleNamespace(scene="disconnected", confidence=.95, observations=dict(ocr=rows, buttons=[button]))
    assert ordinary_disconnect(frame) == (not fault)


@pytest.mark.parametrize("fault", ["", "login_choice", "credentials", "active", "other", "stopped", "unverified",
                                  "first_load", "different", "duplicate", "later"])
def test_one_frozen_restart_after_verified_reload(scenario, monkeypatch, fault):
    from unittest.mock import MagicMock
    from autococ.agent import device

    db, task, _ = scenario
    d = object.__new__(device.Device)
    d.store, d.task, d.session, d.stop, d.log = db, task, MagicMock(), Event(), MagicMock()
    monkeypatch.setattr(d.stop, "wait", lambda _: False)
    monkeypatch.setattr(device, "check_maa", lambda: None)
    d.session.config.runtime.dry_run = False
    d.session.capture.serial = "other" if fault == "other" else device.SERIAL
    rows = [dict(text=label, confidence=.999, bbox=(330, y, 426, y+20)) for label, y in (
        ("登录失败", 294), ("请稍后重试。", 334), ("重试", 408), ("正在载入", 590))]
    if fault == "login_choice":
        rows[2]["text"] = "切换账号"
    if fault == "credentials":
        rows.append(dict(text="密码", confidence=1, bbox=(320, 500, 420, 530)))
    button = dict(name="retry", text="重试", point=[360, 418], bbox=list(rows[2]["bbox"]), confidence=.99)

    def frame(uid):
        return SimpleNamespace(scene="popup", confidence=.8, observations=dict(
            frame_id=uid, source_resolution=[2560, 1440], repeated_pixels=fault != "active",
            buttons=[button], ocr=rows))

    with db.change(task) as s:
        s.update(status="paused" if fault == "stopped" else "running", gems=None if fault == "unverified" else 12)
        if fault != "first_load":
            s["last_reload"] = device.time.time() - (1900 if fault == "later" else 100)
    first, second, third = frame("a"), frame("b"), frame("c")
    if fault == "different":
        third.scene = "village"
    if fault in ("login_choice", "credentials"):
        assert not device.transient_load_failure(first)
        return
    assert device.transient_load_failure(first)
    d.session.observe.side_effect = [second, second if fault == "duplicate" else third]
    with pytest.raises(FlowError):
        d.restart_frozen_load(first)
    d.session.click.assert_not_called()
    if fault:
        d.session.capture.adb.run.assert_not_called()
    else:
        with pytest.raises(device.Refused):
            d.restart_frozen_load(first)
        d.session.capture.adb.run.assert_called_once_with(["shell", "am", "force-stop", device.PACKAGE],
                                                         serial=device.SERIAL, timeout_sec=6)


@pytest.mark.parametrize("fault", ["partial", "moved", "wrong", "duplicate", "weak", "missing_file"])
def test_clipped_loading_caption_alone_is_not_proof(tmp_path, fault):
    from autococ.agent.device import _loading_caption
    import cv2
    import numpy as np

    path = tmp_path / "wrong.png"
    cv2.imencode(".png", np.zeros((1440, 2560, 3), np.uint8))[1].tofile(str(path))
    frame = SimpleNamespace(screenshot_path=path if fault != "missing_file" else None)
    row = dict(text="正在载", confidence=.999, bbox=[601, 595, 670, 619])
    if fault == "moved":
        row["bbox"][0] = 540
    if fault == "wrong":
        row["text"] = "正在登"
    if fault == "weak":
        row["confidence"] = .98
    assert not _loading_caption(frame, [row] * (2 if fault == "duplicate" else 1))


@pytest.mark.parametrize("fault", ["", "other_pid", "old_frame", "changed", "same_run", "too_soon", "expired",
                                   "repeated", "stopped", "account", "second_restart"])
def test_post_restart_network_recheck_requires_two_fresh_sessions(scenario, monkeypatch, fault):
    from unittest.mock import MagicMock
    from autococ.agent import device

    db, task, _ = scenario
    d = object.__new__(device.Device)
    d.store, d.task, d.session, d.stop, d.log = db, task, MagicMock(), Event(), MagicMock()
    d.run = "first"
    monkeypatch.setattr(d.stop, "wait", lambda _: False)
    monkeypatch.setattr(device, "check_maa", lambda: None)
    d.session.config.runtime.dry_run = False
    d.session.capture.serial = device.SERIAL
    d.session.capture.adb.run.return_value.stdout = "123"
    with db.change(task) as s:
        s.update(status="running", gems=10, frozen_restart=True, frozen_frame="original",
                 last_reload=device.time.time() - 200)
    rows = [dict(text=label, confidence=.999, bbox=(330, y, 426, y+20)) for label, y in (
        ("登录失败", 294), ("请稍后重试。", 334), ("重试", 408), ("正在载入", 590))]
    rows.append(dict(text="地狱之塔每次切换目标后攻击力将降至最低。", confidence=.99, bbox=(200, 655, 920, 682)))
    button = dict(name="retry", text="重试", point=[360, 418], bbox=list(rows[2]["bbox"]), confidence=.99)
    frame = SimpleNamespace(scene="popup", confidence=.8, observations=dict(
        frame_id="a", source_resolution=[2560, 1440], buttons=[button], ocr=rows))
    rows.append(dict(text="切换账号", confidence=.99, bbox=(200, 660, 480, 690)))
    assert not device.transient_load_failure(frame)
    rows.pop()
    with pytest.raises(FlowError, match="等待独立复查"):
        d.restart_frozen_load(frame)
    d.session.click.assert_not_called()
    with db.change(task) as s:
        s["load_check"]["at"] -= {"too_soon": 5, "expired": 700}.get(fault, 100)
        if fault == "stopped":
            s["status"] = "stopped"
        if fault == "second_restart":
            s["restart_retry"] = dict(at=1)
    d.run = "first" if fault == "same_run" else "second"
    frame.observations.update(frame_id="a" if fault == "old_frame" else "b", repeated_pixels=fault == "repeated")
    if fault == "changed":
        rows[0]["text"] = "其他提示"
    if fault == "other_pid":
        d.session.capture.adb.run.return_value.stdout = "987"
    if fault == "account":
        rows[1]["text"] = "账号验证"
    with pytest.raises(FlowError):
        d.restart_frozen_load(frame)
    if fault:
        d.session.click.assert_not_called()
    else:
        frame.observations["frame_id"] = "c"
        with pytest.raises(device.Refused):
            d.restart_frozen_load(frame)
        d.session.click.assert_called_once_with(frame, "retry", region=device.RETRY_REGION)
        d.run = "third"
        with pytest.raises(FlowError, match="等待最近一次网络重试"):
            d.restart_frozen_load(frame)
        with db.change(task) as s:
            s["last_reload"] -= 400
            s["restart_retry"]["at"] -= 310
        monkeypatch.setattr(device, "recent_socket_timeout", lambda *args: False)
        with pytest.raises(device.Refused, match="未核实新的游戏网络超时"):
            d.restart_frozen_load(frame)
        monkeypatch.setattr(device, "recent_socket_timeout", lambda *args: True)
        with pytest.raises(FlowError, match="等待独立复查"):
            d.restart_frozen_load(frame)
        assert d.session.click.call_count == 1
        with db.change(task) as s:
            s["network_recheck"]["load_check"]["at"] -= 110
        frame.observations["frame_id"] = "d"
        d.run = "fourth"
        with pytest.raises(device.Reloaded):
            d.restart_frozen_load(frame)
        assert d.session.click.call_count == 2
        assert db.load(task)["network_recheck"]["restart_retry"]["frame"] == "d"
    d.session.tap.assert_not_called()


def test_retry_history_only_reopens_after_verified_home_and_new_disconnect(scenario):
    from autococ.agent.device import Device

    db, task, _ = scenario
    with db.change(task) as s:
        s.update(restart_retry=dict(at=100), last_reload=200)
        for observed in (None, 50, 100, 200, 210):
            s["observed"] = observed
            assert Device.load_record(s)["restart_retry"]["at"] == 100
        s["observed"] = 150
        assert Device.load_record(s) == {}
        Device.load_record(s)["restart_retry"] = dict(at=250)
    s = db.load(task)
    assert Device.load_record(s)["restart_retry"]["at"] == 250
    s.update(last_reload=310, observed=300)
    assert Device.load_record(s) == {}
    assert s["later_loads"]["150"]["restart_retry"]["at"] == 250
    assert s["restart_retry"]["at"] == 100


@pytest.mark.parametrize("case", ["valid", "old", "future", "wrong_pid", "other_tag", "no_timeout", "unavailable",
                                  "before_retry"])
def test_socket_timeout_evidence_is_scoped_to_the_current_game_and_attempt(monkeypatch, case):
    from unittest.mock import MagicMock
    from autococ.agent import device

    monkeypatch.setattr(device.time, "time", lambda: 2000)
    adb = MagicMock()
    pid = "14" if case == "wrong_pid" else "24"
    at = {"old": 1099, "future": 2010, "before_retry": 1610}.get(case, 1990)
    tag = "Other" if case == "other_tag" else "GameApp"
    message = "login failed" if case == "no_timeout" else "java.net.SocketTimeoutException: read timed out"
    adb.run.return_value.returncode = int(case == "unavailable")
    adb.run.return_value.stdout = f"{at}.502 {pid} 63 E {tag} : {message}"
    assert device.recent_socket_timeout(adb, "24", 1700 if case != "old" else 1000) == (case == "valid")
    args, kwargs = adb.run.call_args
    assert "--pid=24" in args[0] and "GameApp:E" in args[0] and kwargs["serial"] == device.SERIAL


def test_additional_network_checks_are_bounded_and_do_not_discard_prior_attempts():
    from autococ.agent.device import Device

    s = dict(restart_retry=dict(at=110))
    for previous, now in [(110, 520), (520, 1020)]:
        record, last = Device.load_attempt(s)
        assert not record and last["at"] == previous
        record["restart_retry"] = dict(at=now)
    record, last = Device.load_attempt(s)
    assert record["restart_retry"]["at"] == 1020 and last["at"] == 520
    assert s["restart_retry"]["at"] == 110
    s.update(observed=1040, last_reload=1050)
    assert Device.load_attempt(s) == ({}, None)


def test_scheduled_network_review_has_its_own_delay_without_resetting_failure_backoff(scenario, monkeypatch):
    from autococ.agent.device import NetworkReview

    db, task, e = scenario
    with db.change(task) as s:
        s.update(status="running", retries=13)
    e.device = FakeDevice(db, task, None, e.stop)
    delays = []
    monkeypatch.setattr(e.wake, "wait", delays.append)
    e.on_error(NetworkReview("待复核"))
    e.on_error(FlowError("载入失败"))
    assert delays == [95, 300]
    assert db.load(task)["retries"] == 15


@pytest.mark.parametrize("observed,expected", [(100, 0), (300, 11)])
def test_home_after_network_loss_resets_only_that_incidents_backoff(scenario, observed, expected):
    db, task, e = scenario
    e.device = FakeDevice(db, task, None, e.stop)
    e.device.go.set()
    with db.change(task) as s:
        s.update(status="running", started=1, last_reload=200, observed=observed, retries=11, issues=16, count=1)
    e.step(db.load(task))
    s = db.load(task)
    assert s["retries"] == expected and s["issues"] == 16
    assert s["status"] == "done" and s["last_reload"] == 200


@pytest.mark.parametrize("fault", ["", "no_timeout", "other_pid", "too_soon", "paused", "account", "buttons",
                                   "new_frame", "non_repeat", "first_launch", "duplicate", "changed_image"])
def test_stalled_bar_after_game_timeout_only_restarts_a_verified_process_once(scenario, monkeypatch, fault):
    from unittest.mock import MagicMock
    from autococ.agent import device

    db, task, _ = scenario
    d = object.__new__(device.Device)
    d.store, d.task, d.session, d.stop, d.log = db, task, MagicMock(), Event(), MagicMock()
    d.run = "first"
    d.session.config.runtime.dry_run = False
    d.session.capture.serial = device.SERIAL
    adb = d.session.capture.adb
    adb.run.return_value.stdout = "34" if fault == "other_pid" else "23"
    monkeypatch.setattr(d.stop, "wait", lambda _: False)
    monkeypatch.setattr(device, "file_hash", lambda path: path)
    monkeypatch.setattr(device, "check_maa", lambda: None)
    monkeypatch.setattr(device, "recent_socket_timeout", lambda *args: fault != "no_timeout")
    now = device.time.time()
    with db.change(task) as s:
        s.update(status="running", gems=12, last_reload=now-600)
        if fault != "first_launch":
            s["restart_retry"] = dict(pid="23", at=now-400)

    def frame(uid, text="兵种提示", buttons=()):
        rows = [dict(text=label, confidence=.99, bbox=[320, y, 412, y+19])
                for label, y in [("部落冲突", 80), ("正在载入", 591), (text, 650)]]
        return SimpleNamespace(scene="starting", confidence=.65, screenshot_path="loading", observations=dict(
            frame_id=uid, source_resolution=[2560, 1440], ocr=rows, buttons=buttons,
            repeated_pixels=fault != "non_repeat"))

    if fault in ("no_timeout", "other_pid", "first_launch"):
        d.check_stalled_start(frame("a"))
        assert "bar_check" not in db.load(task)
    else:
        with pytest.raises(device.NetworkReview):
            d.check_stalled_start(frame("a"))
        with db.change(task) as s:
            s["bar_check"]["at"] -= 20 if fault == "too_soon" else 100
            if fault == "paused":
                s["status"] = "paused"
        d.run = "second"
        again = frame("b" if fault == "duplicate" else "c", "账号验证" if fault == "account" else "提示",
                      ["retry"] if fault == "buttons" else [])
        if fault == "new_frame":
            again.scene = "village"
        if fault == "changed_image":
            again.screenshot_path = "new"
        d.session.observe.return_value = again
        if not fault:
            with pytest.raises(device.Reloaded):
                d.check_stalled_start(frame("b"))
            d.check_stalled_start(frame("d"))
        elif fault == "paused":
            with pytest.raises(FlowError):
                d.check_stalled_start(frame("b"))
        else:
            d.check_stalled_start(frame("b"))
    d.session.click.assert_not_called()
    calls = [args[0][0] for args in adb.run.call_args_list if "force-stop" in args[0][0]]
    assert calls == ([] if fault else [["shell", "am", "force-stop", device.PACKAGE]])
