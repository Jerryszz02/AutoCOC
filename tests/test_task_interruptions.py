"""Stop and contention drills. All Android and network boundaries are isolated."""
from threading import Event
import time
from unittest.mock import Mock
import pytest

from autococ import combat, task_runtime
from autococ.errors import FlowError
from autococ.queue_lock import live_guard, run_lock
from autococ.task_runtime import TaskController
from test_hybrid_queue import offline
from test_task_ui import window, tk_host
from test_task_dispatch import device, only


def until(w, complete, seconds=10):
    deadline = time.monotonic() + seconds
    while not complete() and time.monotonic() < deadline:
        w.root.update()
        time.sleep(.01)
    assert complete()


def isolate_worker(w, device, monkeypatch):
    w.controller.stop_event = device.stop
    w.mode.set("实机执行")
    w.summary()
    monkeypatch.setattr(task_runtime, "record", lambda *args: dict(
        fingerprint="simulator", revision="offline", model_requests=0, blockers=[]))


@pytest.mark.parametrize("stage", ["模拟器", "ADB", "游戏", "主村", "搜敌前", "手势", "核账"])
def test_stop_from_native_button(tmp_path, window, device, monkeypatch, stage):
    w = window
    isolate_worker(w, device, monkeypatch)
    arrived = Event()
    actions = []

    def pause():
        arrived.set()
        assert device.stop.wait(12)

    def wait_for_boot(self, *args):
        self.step("正在确认" + stage)
        pause()
        self.left()

    if stage in ("模拟器", "ADB", "游戏"):
        monkeypatch.setattr(task_runtime.Startup, "connect", wait_for_boot)
    elif stage == "主村":
        monkeypatch.setattr(task_runtime.Startup, "confirm", wait_for_boot)
    else:
        def battle(session):
            if stage == "搜敌前":
                pause()
                session.check_deadline()
            session.reserve_search(1800, 0)
            with session.device_call("swipe"):
                actions.append(("begin", time.monotonic()))
                try:
                    if stage == "手势":
                        pause()
                finally:
                    actions.append(("release", time.monotonic()))
            if stage == "核账":
                pause()
            session.observe("return")
            pytest.fail("stop was ignored")
        monkeypatch.setattr(combat, "run_battle", battle)
    w.primary.invoke()
    until(w, arrived.is_set)
    started = time.monotonic()
    w.primary.invoke()
    w.root.update_idletasks()
    latency = time.monotonic() - started
    assert latency < 1 and w.primary["text"] == "正在停止"
    until(w, lambda: not w.busy and not w.controller.running, seconds=5)
    assert w.result["cancelled"] and not w.result["battles_completed"]
    assert [op for op, _ in actions] == (["begin", "release"] if stage in ("手势", "核账") else [])
    late = [op for op, t in actions if t >= started and op != "release"]
    assert not late
    assert (tmp_path / ".autococ/single-pending.json").exists() == bool(actions)
    with run_lock():
        pass
    print(stage, "stop_feedback_ms", round(latency * 1000), "worker_exit_ms",
          round((time.monotonic() - started) * 1000), "inputs_after_stop", len(late))


def test_competing_desktop_cli_picker_and_repeat_start(tmp_path, monkeypatch, window, device):
    from autococ.picker_collection import collect_picker
    w = window
    isolate_worker(w, device, monkeypatch)
    entered = Event()
    launches = []

    def wait_for_boot(self):
        launches.append("only")
        entered.set()
        self.stop.wait(12)
        self.left()

    monkeypatch.setattr(task_runtime.Startup, "connect", wait_for_boot)
    w.primary.invoke()
    try:
        until(w, entered.is_set)
        for _ in range(9):
            with pytest.raises(RuntimeError):
                w.controller.start_job(w.job)
        second = TaskController()
        second.start_job(w.job)
        until(w, lambda: not second.running)
        recorded = [second.events.get_nowait() for _ in range(second.events.qsize())]
        result = [e for e in recorded if e["kind"] == "finished"]
        assert result[-1]["summary"]["failures"] == 1
        with pytest.raises(FlowError, match="已有日常"):
            with live_guard(w.job.prepare()):
                pytest.fail("CLI acquired a second lease")
        with pytest.raises(FlowError, match="已有日常"):
            collect_picker(w.path, tmp_path / "isolated-picker")
        assert launches == ["only"]
    finally:
        w.stop()
        until(w, lambda: not w.busy)


def test_no_device_on_empty_preflight_and_preview(window, device, monkeypatch):
    w = window
    contact = Mock(side_effect=AssertionError("offline controls contacted a device or model"))
    monkeypatch.setattr(task_runtime.Startup, "connect", contact)
    monkeypatch.setattr(task_runtime, "balance", contact)
    monkeypatch.setattr(task_runtime, "Allowance", contact)
    monkeypatch.setattr(task_runtime, "account_reference", contact)
    messages = []
    monkeypatch.setattr(w, "text_window", lambda title, msg: messages.append(title))
    only(w)
    for _ in range(10):
        w.primary.invoke()
    assert not w.controller.running and w.primary["state"] == "disabled"
    only(w, "train")
    for _ in range(10):
        w.preflight()
        w.primary.invoke()
        until(w, lambda: not w.busy and not w.controller.running)
        assert not w.result["failures"] and w.result["mode"] == "dry-run"
        assert not w.result["provenance"]["desktop"]["holds"]
    assert messages == ["运行前检查"] * 10
    assert not contact.called and not device.calls


@pytest.mark.parametrize("stage", ["startup", "search", "return"])
def test_interruption_preserves_pending_owner_and_never_replays(window, device, monkeypatch, tmp_path, stage):
    from autococ.single_round import PendingAction
    from autococ import task_startup
    w = window
    only(w, "resources")
    issued = []
    states = []
    def power(value):
        states.append(value)
        return 0x80000000
    if task_startup.sys.platform == "win32":
        monkeypatch.setattr(task_startup.ctypes.windll.kernel32, "SetThreadExecutionState", power)
    if stage == "startup":
        monkeypatch.setattr(task_runtime.Startup, "connect", Mock(side_effect=RuntimeError("interruption")))
    else:
        def crash(session):
            session.reserve_search(1800, 0)
            with session.device_call("tap"):
                issued.append("one")
            if stage == "return":
                session.observe("returned")
            raise RuntimeError("interruption")
        monkeypatch.setattr(combat, "run_battle", crash)
    result = device.execute()
    assert result.failures and not result.battles_completed
    if task_startup.sys.platform == "win32":
        assert states == [0x80000003, 0x80000000]
    with run_lock():
        pending = PendingAction(tmp_path / ".autococ/single-pending.json", "new")
        if stage == "startup":
            pending.check()
            assert not issued
        else:
            with pytest.raises(FlowError):
                pending.check()
            marker = pending.path.read_bytes()
    if stage != "startup":
        with pytest.raises(FlowError):
            device.execute()
        assert issued == ["one"] and pending.path.read_bytes() == marker


def test_close_waits_for_worker_and_keeps_the_specific_log(window, device, monkeypatch, tk_host):
    w = window
    isolate_worker(w, device, monkeypatch)
    entered = Event()

    def hold(startup):
        entered.set()
        startup.stop.wait(8)
        startup.left()

    monkeypatch.setattr(task_runtime.Startup, "connect", hold)
    w.primary.invoke()
    until(w, entered.is_set)
    w.close()
    assert device.stop.is_set() and w.closing
    end = time.monotonic() + 5
    while w.root.winfo_exists() and time.monotonic() < end:
        tk_host.update()
        time.sleep(.015)
    assert not w.root.winfo_exists() and not w.controller.running
    assert w.report.is_file() and w.result["cancelled"]
    info = w.result["provenance"]["desktop"]
    assert info["snapshot"]["sha256"] in (w.folder / info["log"]).read_text("utf8")
    with run_lock():
        pass


@pytest.mark.parametrize("role", ["check", "picker"])
def test_tools_do_not_connect_during_reserved_shift(tmp_path, monkeypatch, role):
    from autococ.config import load_config
    from autococ import picker_collection
    controller = task_runtime.ToolsController()
    def blocked(*args):
        raise FlowError("MAA")
    monkeypatch.setattr(task_runtime, "available", blocked)
    unexpected = Mock(side_effect=AssertionError("contact"))
    monkeypatch.setattr(controller, "_event_check_locked", unexpected)
    monkeypatch.setattr(picker_collection, "collect_picker", unexpected)
    if role == "check":
        cfg = tmp_path / "config.toml"
        cfg.write_text("", "utf8")
        controller._run_event_check(load_config(cfg), cfg)
    else:
        controller._run_picker(tmp_path / "config.toml", tmp_path / "result", 1, 90)
    assert controller.events.get_nowait()["result"]["reason"] == "MAA"
    assert not unexpected.called
