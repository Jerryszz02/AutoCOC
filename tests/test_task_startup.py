"""B1/B3. Exercise the production state machine, no real ADB, process or account."""
from dataclasses import replace
from itertools import product
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from autococ import task_startup as boot
from autococ.config import load_config, MuMuConfig
from autococ.device import DisplayTarget
from autococ.errors import FlowError, StopRequested
from autococ.queue_lock import live_guard
from autococ.task_plans import Preferences


class Rig:
    def __init__(self, monkeypatch, folder, initial, emu=True, game=True):
        monkeypatch.setattr(Path, "home", lambda: folder)
        path = folder / "base.toml"
        path.write_text("", "utf8")
        config = load_config(path)
        self.config = replace(config, mumu=MuMuConfig(folder, 1),
                              runtime=replace(config.runtime, report_dir=folder, dry_run=False))
        self.launch_reply = {"errcode": 0, "errmsg": ""}
        self.status, self.front = initial, boot.PACKAGE if initial == "village" else "com.android.launcher3"
        self.stop = Event()
        start = time.monotonic()
        self.runner = boot.Startup(self.config, Preferences(emu, game), self.stop, lambda event: None, start, start+300)
        self.runner.wait = self.wait
        self.runner.command = self.command
        self.commands, self.frames = [], []
        self.meta = "versionName=19.32.21\nversionCode=190032022"
        self.android, self.ready, self.port = True, True, 16416
        self.scenes = ["village", "village"]
        self.session = NS(check_device=Mock(), event=Mock(), deadline=start+300, observe=self.observe)
        self.session.reader = NS(binding=(DisplayTarget(0, "12"), "123",
                                          "mCurrentFocus=Window{abc u0 " + boot.PACKAGE + "/A}"))
        self.verify = Mock()
        monkeypatch.setattr(boot, "verify_instance", self.verify)
        monkeypatch.setattr(boot, "ADBClient", lambda *a, **kw: self)
        self.tasks = 0

    def wait(self):
        if self.status in ("booting", "launching"):
            self.status = "ready"
        if not self.ready or not self.android:
            self.runner.deadline = 0
        self.runner.left()

    def observe(self, label):
        scene = self.scenes.pop(0)
        self.frames.append(scene)
        return NS(scene=scene, screenshot_path=Path(f"{len(self.frames)}.png"), confidence=1,
                  observations=dict(village_type="home", buttons=[dict(name="attack"), dict(name="shop")],
                                    resources=dict(gold=123, elixir=3, dark_elixir=2, gems=1),
                                    source_resolution=(2560, 1440), ocr=[dict(text=getattr(self, "words", ""))]))

    def command(self, *args):
        if args == ("control", "-v", "1", "launch"):
            assert self.status == "off"
            self.commands.append("emulator")
            self.status = "launching"
            return self.launch_reply
        assert args == ("info", "--vmindex", "1")
        return dict(index=1, error_code=0, is_process_started=self.status != "off",
                    is_android_started=self.status in ("ready", "village"),
                    adb_port=self.port, adb_host_ip="127.0.0.1")

    def connect(self, serial, **kwargs):
        assert serial == boot.SERIAL

    def run(self, args, serial, **kwargs):
        assert serial == boot.SERIAL
        if args == ["get-state"]:
            value = "device" if self.ready else "offline"
        elif "getprop" in args:
            value = str(int(self.android))
        elif "resolve-activity" in args:
            value = getattr(self, "home", "app.lawnchair/.LawnchairLauncher")
        elif "pm" in args:
            value = (getattr(self, "apk", "package:/system/priv-app/Lawnchair/Lawnchair.apk")
                     if "path" in args else getattr(self, "system", "package:app.lawnchair"))
        elif "package" in args:
            value = self.meta
        elif "pidof" in args:
            value = "123"
        elif "display" in args:
            value = "DisplayViewport{displayId=0, uniqueId='local:12'}"
        elif "window" in args:
            value = "mTopFocusedDisplayId=0\n Display #0\n mCurrentFocus=Window{abc u0 " + self.front + "/" + getattr(self, "activity", "A") + "}"
        else:
            assert args == ["shell", "monkey", "-p", boot.PACKAGE, "-c", "android.intent.category.LAUNCHER", "1"]
            self.commands.append("game")
            self.front = boot.PACKAGE
            self.activity = "A"
            value = ""
        return NS(returncode=0, stdout=value)

    def execute(self):
        self.runner.connect()
        self.runner.confirm(self.session)
        self.tasks += 1


@pytest.mark.parametrize("count", [1, 2])
def test_stale_adb_server_state_is_not_a_running_guest(tmp_path, monkeypatch, count):
    import subprocess
    from autococ.errors import AdbError

    rig = Rig(monkeypatch, tmp_path, "village")
    original = rig.run
    reads = []
    def query(args, *a, **kw):
        if "getprop" in args and len(reads) < count:
            reads.append(args)
            raise AdbError("timeout") from subprocess.TimeoutExpired(["adb"], 5)
        return original(args, *a, **kw)
    monkeypatch.setattr(rig, "run", query)
    if count == 1:
        rig.execute()
        assert rig.tasks == 1
    else:
        with pytest.raises(FlowError, match="Android 连续无响应"):
            rig.execute()
        assert not rig.tasks
    assert not rig.commands and len(reads) == count


def test_startup_waits_for_shutdown_then_launches_once(tmp_path, monkeypatch):
    rig = Rig(monkeypatch, tmp_path, "off")
    command = rig.command
    first = [True]
    def staged(*args):
        if first:
            first.clear()
            return dict(index=1, error_code=0, is_process_started=True, is_android_started=False,
                        player_state="stopping")
        return command(*args)
    monkeypatch.setattr(rig.runner, "command", staged)
    monkeypatch.setattr(boot, "check_maa", Mock())
    rig.execute()
    assert rig.runner.log["initial"] == "stopping"
    assert rig.commands == ["emulator", "game"]


@pytest.mark.parametrize("fault", ["settings", "path", "home", "system", "changed", "off", "valid"])
def test_only_preinstalled_lawnchair_home(tmp_path, monkeypatch, fault):
    rig = Rig(monkeypatch, tmp_path, "ready", emu=False, game=fault != "off")
    rig.front = "app.lawnchair"
    rig.activity = ".Settings" if fault == "settings" else ".LawnchairLauncher"
    if fault == "path":
        rig.apk = "package:/data/app/Lawnchair.apk"
    if fault == "home":
        rig.home = "other/.Launcher"
    if fault == "system":
        rig.system = ""
    if fault == "changed":
        original = rig.run
        def switch(*args, **kw):
            result = original(*args, **kw)
            if "window" in args[0]:
                rig.activity = ".Settings"
            return result
        monkeypatch.setattr(rig, "run", switch)
    if fault == "valid":
        rig.execute()
        assert rig.commands == ["game"] and rig.runner.log["foreground"] == "launcher"
    else:
        with pytest.raises(FlowError):
            rig.execute()
        assert not rig.commands


@pytest.mark.parametrize("initial,emu,game", list(product(("off", "booting", "ready", "village"), (False, True), (False, True))))
def test_startup_matrix(tmp_path, monkeypatch, initial, emu, game):
    rig = Rig(monkeypatch, tmp_path, initial, emu, game)
    can_start = initial == "village" or (game and (initial != "off" or emu))
    if can_start:
        rig.execute()
        assert rig.tasks == 1 and len(set(rig.runner.log["home"])) == 2 and rig.verify.call_count == 1
    else:
        with pytest.raises(FlowError):
            rig.execute()
        assert not rig.tasks and not rig.frames
    assert rig.commands.count("emulator") == (initial == "off" and emu)
    assert rig.commands.count("game") == (can_start and initial != "village")


@pytest.mark.parametrize("interrupt", ["none", "other", "user", "display", "cancel", "timeout"])
def test_launch_waits_for_stable_window_before_binding(tmp_path, monkeypatch, interrupt):
    rig = Rig(monkeypatch, tmp_path, "ready")
    original = rig.run
    polls = []

    def query(args, *a, **kw):
        reply = original(args, *a, **kw)
        if "window" not in args or not rig.commands:
            return reply
        polls.append(len(polls) + 1)
        if len(polls) == 2:
            if interrupt == "cancel":
                rig.stop.set()
            if interrupt == "timeout":
                rig.runner.deadline = 0
            if interrupt == "other":
                reply.stdout = reply.stdout.replace(boot.PACKAGE, "com.other.app")
            elif interrupt == "user":
                reply.stdout = reply.stdout.replace(" u0 ", " u9 ")
            elif interrupt == "display":
                reply.stdout = reply.stdout.replace("Id=0", "Id=1").replace("#0", "#1")
            else:
                reply.stdout = reply.stdout.split("mCurrentFocus=")[0] + "mCurrentFocus=null"
        elif len(polls) >= 4:
            reply.stdout = reply.stdout.replace("{abc ", "{final ")
            binding = rig.session.reader.binding
            rig.session.reader.binding = (*binding[:2], binding[2].replace("{abc ", "{final "))
        return reply

    monkeypatch.setattr(rig, "run", query)
    if interrupt == "none":
        rig.execute()
        assert len(polls) == 6 and rig.tasks == 1
        assert rig.runner.log["foreground_polls"] == 6
    else:
        with pytest.raises(StopRequested if interrupt == "cancel" else FlowError):
            rig.execute()
        assert len(polls) == 2 and not rig.tasks and not rig.frames
    assert rig.commands == ["game"]


@pytest.mark.parametrize("issue", ["late", "physical", "process", "multiple", "handoff"])
def test_launched_game_has_a_stable_display_and_process(tmp_path, monkeypatch, issue):
    rig = Rig(monkeypatch, tmp_path, "off")
    original = rig.run
    reads = 0

    def query(args, *a, **kw):
        nonlocal reads
        reply = original(args, *a, **kw)
        if "pidof" in args:
            reads += 1
            if issue == "multiple":
                reply.stdout = "123 999"
            if issue == "process" and reads == 2:
                reply.stdout = "999"
        if "display" in args:
            if issue == "late" and reads == 1:
                reply.stdout = ""
            if issue == "physical" and reads == 2:
                reply.stdout = reply.stdout.replace("local:12", "local:13")
        return reply

    monkeypatch.setattr(rig, "run", query)
    if issue == "late":
        rig.execute()
        assert reads == 6 and rig.runner.log["binding_waits"] == 1
    else:
        if issue == "handoff":
            rig.session.reader.binding = (rig.session.reader.binding[0], "999", rig.session.reader.binding[2])
        with pytest.raises(FlowError, match="进程|显示器"):
            rig.execute()
        assert not rig.tasks and not rig.frames
    assert rig.commands == ["emulator", "game"]


@pytest.mark.parametrize("reply", [
    {"errcode": 0, "errmsg": "ok"}, {"error_code": 0}, {"errcode": 0, "error_code": 0, "index": "1"},
])
def test_launch_ack_still_waits_for_instance(tmp_path, monkeypatch, reply):
    rig = Rig(monkeypatch, tmp_path, "off")
    rig.launch_reply = reply
    rig.execute()
    assert rig.status == "ready" and rig.commands == ["emulator", "game"]
    assert rig.runner.log["emulator_ack"] == ("errcode" if "errcode" in reply else "error_code")
    assert rig.verify.call_count == 1 and rig.frames == ["village", "village"]


@pytest.mark.parametrize("reply", [
    None, [], {}, {"errcode": 1}, {"errcode": "0"}, {"error_code": False}, {"errcode": 0.0},
    {"errcode": 1, "error_code": 0}, {"errcode": 0, "error_code": 2}, {"errcode": 0, "index": 0},
])
def test_bad_control_ack_never_reissues_launch(tmp_path, monkeypatch, reply):
    rig = Rig(monkeypatch, tmp_path, "off")
    rig.launch_reply = reply
    with pytest.raises(FlowError, match="未确认启动"):
        rig.execute()
    assert rig.commands == ["emulator"] and not rig.frames and not rig.tasks


@pytest.mark.parametrize("fault", ["missing", "instance", "timeout", "android", "adb", "port", "install",
                                   "version", "account", "display", "other", "login", "update",
                                   "payment", "pending", "lock"])
def test_b3_no_business_action(tmp_path, monkeypatch, fault):
    rig = Rig(monkeypatch, tmp_path, "village")
    runner = rig.runner
    if fault in ("missing", "timeout"):
        runner.command = boot.Startup.command.__get__(runner)
        if fault == "timeout":
            runner.manager.parent.mkdir()
            runner.manager.touch()
            monkeypatch.setattr(boot.subprocess, "run", Mock(side_effect=boot.subprocess.TimeoutExpired("info", 1)))
    if fault == "instance":
        runner.command = lambda *a: {"error_code": 1}
    if fault == "android":
        rig.android = False
    if fault == "adb":
        rig.ready = False
    if fault == "port":
        rig.port = 16384
    if fault == "install":
        rig.meta = ""
    if fault == "version":
        rig.meta = "versionName=wrong"
    if fault == "account":
        rig.session.observe = Mock(side_effect=FlowError("账号不符"))
    if fault == "display":
        rig.session.check_device.side_effect = FlowError("显示绑定变化")
    if fault == "other":
        rig.front = "com.other.app"
    if fault in ("login", "update", "payment"):
        rig.scenes = ["unknown"]
        rig.words = {"login": "登录", "update": "更新", "payment": "支付"}[fault]
    if fault == "pending":
        (tmp_path / ".autococ").mkdir()
        (tmp_path / ".autococ/single-pending.json").touch()
    def attempt():
        with live_guard(rig.config):
            rig.execute()
    with pytest.raises(FlowError, match=".+"):
        if fault == "lock":
            with live_guard(rig.config):
                attempt()
        else:
            attempt()
    assert not rig.tasks and not rig.commands


def test_loading_reused_and_cancel_on_second_frame(tmp_path, monkeypatch):
    rig = Rig(monkeypatch, tmp_path, "village")
    rig.scenes.insert(0, "loading")
    rig.execute()
    assert not rig.commands and len(rig.frames) == 3
    rig = Rig(monkeypatch, tmp_path, "village")
    rig.runner.wait = rig.stop.set
    with pytest.raises(StopRequested):
        rig.execute()
    assert len(rig.frames) == 1 and not rig.tasks


@pytest.mark.parametrize("phase", ["正在启动", "核对 ADB", "打开游戏", "确认指定"])
def test_cancel_at_phase(tmp_path, monkeypatch, phase):
    rig = Rig(monkeypatch, tmp_path, "off")
    rig.runner.notify = lambda e: rig.stop.set() if phase in e["text"] else None
    with pytest.raises(StopRequested):
        rig.execute()
    assert not rig.tasks


def test_maa_uses_active_process_not_fixed_hours(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(boot.sys, "platform", "win32")
    monkeypatch.setattr(boot.subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    processes = SimpleNamespace(stdout=b'"explorer.exe","1"')
    monkeypatch.setattr(boot.subprocess, "run", lambda *a, **kw: processes)
    boot.check_maa()
    processes.stdout += b'\n"MAA.exe","2"'
    with pytest.raises(FlowError, match="MAA"):
        boot.check_maa()


def test_unknown_device():
    with pytest.raises(FlowError):
        boot.state({"error_code": 0, "index": 1})
    with pytest.raises(FlowError):
        boot.focused("mCurrentFocus=Window{abc u0 unrelated/A}")


def test_idle_recovery_requires_exact_message_and_permission(tmp_path, monkeypatch):
    from autococ import recovery
    texts = ["还在吗？", "因为太久没有进行操作，您已断开连接。", "重新载入游戏"]
    rig = Rig(monkeypatch, tmp_path, "village")
    monkeypatch.setattr(boot, "verify_reload", Mock(), raising=False)
    retry = Mock(return_value=NS(status="succeeded", metrics={"retry_actions": 1, "village_verified": True}, evidence=[]))
    monkeypatch.setattr(recovery, "recover_connection", retry)
    def disconnected():
        frame = rig.observe("idle")
        frame.observations["ocr"] = [dict(text=t, confidence=.97, bbox=[330, y, 500, y+26])
                                     for t, y in zip(texts, (292, 333, 407))]
        return frame
    def observe(label):
        return disconnected() if rig.scenes[0] == "disconnected" else rig.observe(label)
    rig.session.observe = observe
    rig.scenes.insert(0, "disconnected")
    rig.execute()
    assert retry.call_count == 1 and rig.tasks == 1 and not rig.commands
    boot.verify_reload.assert_called_once_with(rig.config, rig.session)
    for permitted, message in [(False, texts[1]), (True, "另一台设备正在连接"), (True, "请登录")]:
        rig.runner.pref = Preferences(game=permitted)
        texts[1] = message
        rig.scenes = ["disconnected"]
        with pytest.raises(FlowError):
            rig.execute()
    assert retry.call_count == 1


@pytest.mark.parametrize("change", ["window", "display", "device", "moving", "old_capture"])
def test_reload_requires_stable_game_on_the_same_display(tmp_path, monkeypatch, change):
    from autococ import device_reader
    binding = ("same", "2", "new-window")
    fresh = NS(binding=binding, serial=boot.SERIAL)
    if change == "display":
        fresh.binding = ("other", "2", "new-window")
    if change == "device":
        fresh.serial = "other"
    reader = NS(serial=boot.SERIAL, binding=("same", "1", "old-window"),
                _binding=lambda: binding if change != "moving" else ("same", "3", "moved-again"))
    session = NS(reader=reader, check_device=Mock())
    if change == "old_capture":
        session.check_device.side_effect = FlowError("stale session")
    monkeypatch.setattr(device_reader, "_Reader", lambda _: fresh)
    if change == "window":
        boot.verify_reload(None, session)
        assert reader.binding == binding
        session.check_device.assert_called_once()
    else:
        with pytest.raises(FlowError):
            boot.verify_reload(None, session)
        assert reader.binding == ("same", "1", "old-window")


@pytest.mark.parametrize("label,starting,home,pixel,retries", [
    ("recovery-after", True, False, 0, 3), ("desktop-ready", True, False, 0, 3),
    ("recovery-after", True, False, 1, 0), ("recovery-after", False, False, 0, 0),
    ("desktop-ready", True, True, 0, 0), ("battle", True, False, 0, 0),
])
def test_startup_black_transition_is_never_a_usable_frame(tmp_path, monkeypatch, label, starting, home,
                                                          pixel, retries):
    import numpy as np
    from autococ import images
    from autococ.live_session import LiveSession
    rig = Rig(monkeypatch, tmp_path, "village")
    capture = Mock()
    capture.capture_screenshot_artifact.return_value = NS(width=2560, height=1440)
    pixels = np.full((1440, 2560, 3), pixel, dtype=np.uint8)
    monkeypatch.setattr(images, "read_frame", lambda path: pixels)
    s = LiveSession(rig.config, capture, Mock(), tmp_path)
    s._binding, s.verified_home = True, home
    s.check_deadline = Mock()
    wait = Mock()
    if starting:
        s.startup_wait = wait
    with pytest.raises(FlowError, match="uniform"):
        s.observe(label)
    assert wait.call_count == retries
    assert s.frame_number == retries + 1 and s.last_snapshot is None and s.action_count == 0
    assert not s.recognizer.recognize.called


@pytest.mark.parametrize("cancel", [True, False])
def test_startup_rechecks_after_black_or_stops(monkeypatch, tmp_path, cancel):
    from autococ.live_session import LiveSession
    from autococ.session import BlackFrame
    from autococ.single_round import RoundSession

    rig = Rig(monkeypatch, tmp_path, "village")
    s = LiveSession(rig.config, Mock(), Mock(), tmp_path)
    s.startup_wait = Mock(side_effect=StopRequested() if cancel else None)
    good = NS(scene="starting")
    observe = Mock(side_effect=[BlackFrame("uniform"), good])
    monkeypatch.setattr(RoundSession, "observe", observe)
    if cancel:
        with pytest.raises(StopRequested):
            s.observe("recovery-after")
    else:
        assert s.observe("recovery-after") is good
    assert observe.call_count == (1 if cancel else 2)
    assert s.startup_wait.call_count == 1 and s.action_count == 0


@pytest.mark.parametrize("fault", ["none", "disabled", "changed", "stale", "wrong_dialog"])
def test_defense_after_reload_requires_rebind_before_any_confirmation(tmp_path, monkeypatch, fault):
    from autococ import recovery, task_welcome
    rig = Rig(monkeypatch, tmp_path, "village", game=fault != "disabled")
    popup = NS(scene="popup")
    rig.session.last_snapshot = None if fault == "stale" else popup
    visits = []

    def reload(config, session):
        visits.append("rebind")
        if fault == "changed":
            raise FlowError("display changed")

    monkeypatch.setattr(boot, "verify_reload", reload)
    monkeypatch.setattr(recovery, "welcome_back_point", lambda _: None if fault == "wrong_dialog" else [655, 601])
    monkeypatch.setattr(task_welcome, "dismiss", lambda s: visits.append("confirmed") or dict(confirm_actions=1))
    if fault in ("changed", "stale"):
        with pytest.raises(FlowError):
            rig.runner.welcome(rig.session, popup, reload=True)
        assert "confirmed" not in visits
    elif fault != "none":
        assert not rig.runner.welcome(rig.session, popup, reload=True) and not visits
    else:
        assert rig.runner.welcome(rig.session, popup, reload=True)
        assert not rig.runner.welcome(rig.session, popup, reload=True)
        assert visits == ["rebind", "confirmed"]


@pytest.mark.parametrize("fault", ["none", "pay", "gems", "duplicate", "other", "account", "shift"])
def test_defense_confirm_is_not_an_arbitrary_popup(tmp_path, monkeypatch, fault):
    import cv2
    import numpy as np
    from autococ import task_welcome as w
    frame = tmp_path / "summary.png"
    frame.write_bytes(b"test")
    rows = [dict(text=t, bbox=b, confidence=.99) for t, b in (
        ("首领，欢迎回来！", [524, 72, 750, 112]), ("您离开村庄的这段时间里.", [524, 138, 756, 171]),
        ("您的村庄被袭击了", [571, 252, 707, 276]), ("确定", [637, 590, 673, 613]),
        ("128", [1151, 170, 1220, 200]))]
    buttons = [dict(name="shop", point=[1212, 390], confidence=.99),
               dict(name="confirm", point=[655, 601], confidence=.99)]
    if fault == "pay":
        rows.append(dict(text="购买", bbox=[451, 404, 503, 441], confidence=.99))
    if fault == "other":
        buttons.append(dict(name="buy", point=[580, 600], confidence=.99))
    if fault == "duplicate":
        rows.append(rows[-2])
    sample = NS(scene="popup", screenshot_path=frame, confidence=.95, observations=dict(
        ocr=rows, buttons=buttons, observed_at_monotonic=time.monotonic(), source_resolution=(2560, 1440)))
    gray = np.random.default_rng(1).integers(0, 255, (720, 1280), dtype=np.uint8)
    ref = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    img = ref // 2
    if fault == "account":
        img[52:76, 109:164] = 0
    x = 600 if fault == "shift" else 582
    cv2.rectangle(img, (x, 570), (x + 145, 630), (30, 219, 30), -1)
    monkeypatch.setattr(w, "image_at", lambda _: img)
    if fault == "none":
        assert w._target(sample, ref, 128)["point"] == [655, 601]
    else:
        with pytest.raises(FlowError):
            w._target(sample, ref, 180 if fault == "gems" else 128)


@pytest.mark.parametrize("fault", ["", "level", "action", "unknown", "extra", "weak", "moved"])
def test_offline_mine_report_needs_exact_completed_card(monkeypatch, fault):
    import numpy as np
    from autococ import task_welcome as w
    from types import SimpleNamespace
    rows = [dict(text=t, bbox=b, confidence=.99) for t, b in (
        ("完成的升级", [596, 258, 685, 282]), ("地雷", [624, 440, 657, 462]), ("9级", [624, 467, 656, 491]))]
    if fault == "level":
        rows[-1]["text"] = "10级"
    if fault == "action":
        rows[0]["text"] = "立即升级"
    if fault == "extra":
        rows.append(dict(text="免费", bbox=[560, 300, 612, 324], confidence=1))
    if fault == "weak":
        rows[0]["confidence"] = .91
    if fault == "moved":
        rows[-1]["bbox"][0] = 577
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    if fault != "unknown":
        digest = "4ddfb4c22ab370c8bd95bed589da595a313be1edf70bc52793450296c5f19d21"
        monkeypatch.setattr(w, "hashlib", SimpleNamespace(sha256=lambda raw: SimpleNamespace(hexdigest=lambda: digest)))
    if fault:
        with pytest.raises(FlowError):
            w._completed_mine(rows, image)
    else:
        w._completed_mine(rows, image)


def test_defense_must_still_observe_two_homes(tmp_path, monkeypatch):
    from autococ import task_welcome, recovery
    rig = Rig(monkeypatch, tmp_path, "village")
    old = rig.session.observe

    def observe(label):
        rig.session.last_snapshot = old(label)
        return rig.session.last_snapshot

    rig.session.observe = observe
    rig.scenes.insert(0, "popup")
    monkeypatch.setattr(recovery, "welcome_back_point", lambda _: [655, 601])
    monkeypatch.setattr(task_welcome, "dismiss", lambda s: dict(confirm_actions=1))
    rig.execute()
    assert rig.tasks == 1 and rig.frames == ["popup", "village", "village"]
    assert rig.runner.log["defense"]["confirm_actions"] == 1


@pytest.mark.parametrize("case", [
    "cleared", "lost_pixel", "second_spot", "stays", "late_change", "inventory", "prior_input",
    "repeat", "changed_device", "no_desktop", "same_id", "cancelled",
])
def test_account_glint_discards_failed_image_and_needs_two_clean_homes(monkeypatch, tmp_path, case):
    import numpy as np
    from autococ import device_reader as capture
    from autococ import live_session as live
    from autococ.single_round import RoundSession

    session = live.LiveSession(Rig(monkeypatch, tmp_path, "village").config, Mock(), Mock(), tmp_path)
    session.reference = tmp_path / "reference"
    session.reference.write_bytes(b"ref")
    if case != "no_desktop":
        session.desktop_allowance = object()
    session.check_device = Mock()
    session.event = Mock()
    mask = np.zeros((44, 224), dtype=bool)
    mask[12:32, 10:90] = True
    flash = mask.copy()
    flash[2:12, 200:210] = True
    if case == "lost_pixel":
        flash[15, 20] = False
    if case == "second_spot":
        flash[40, 15] = True
    samples = {b"ref": mask, b"0": mask, b"1": flash, b"2": flash if case == "stays" else mask,
               b"3": flash if case == "late_change" else mask}
    monkeypatch.setattr(capture, "_home_mask", samples.__getitem__)
    monkeypatch.setattr(live, "inventory", lambda f: f.observations["resources"])
    frames = []
    for i in range(4):
        path = tmp_path / f"{i}.png"
        path.write_bytes(str(i).encode())
        frames.append(NS(screenshot_path=path, scene="village", observations={
            "frame_id": str(1 if case == "same_id" and i == 3 else i),
            "observed_at_monotonic": time.monotonic() - 4 + i, "source_resolution": (2560, 1440),
            "repeated_pixels": i == 3 and case == "repeat",
            "resources": {"gold": 12 + int(case == "inventory" and i == 2)}}))
    seen = []

    def observe(self, label):
        self.last_snapshot = frames[len(seen)]
        seen.append(label)
        return self.last_snapshot

    monkeypatch.setattr(RoundSession, "observe", observe)
    assert session.observe("home-check") is frames[0]
    if case == "prior_input":
        session._input_attempt_generation += 1
    if case in ("changed_device", "cancelled"):
        session.check_device.side_effect = StopRequested() if case == "cancelled" else FlowError("device")
    if case == "cleared":
        assert session.observe("request-start") is frames[3]
        assert session.last_snapshot is frames[3] and len(seen) == 4
        assert session.check_device.call_count >= 3
    else:
        with pytest.raises(StopRequested if case == "cancelled" else FlowError):
            session.observe("request-start")
        if case in ("lost_pixel", "second_spot", "prior_input", "no_desktop"):
            assert len(seen) == 2
    assert session.action_count == 0


@pytest.mark.parametrize("case", [
    "clear", "second_failure", "lost_pixel", "other_mark", "changed_inventory", "prior_home_missing",
    "changed_owner", "no_settlement", "different_path", "unconfirmed_input", "no_desktop", "reused_frame",
])
def test_returning_from_settlement_discards_only_bright_glyph_edges(monkeypatch, tmp_path, case):
    import numpy as np
    from autococ import device_reader as capture
    from autococ import live_session as live
    from autococ.single_round import RoundSession, PendingAction

    session = live.LiveSession(Rig(monkeypatch, tmp_path, "village").config, Mock(), Mock(), tmp_path)
    session.reference = tmp_path / "reference"
    session.reference.write_bytes(b"ref")
    if case != "no_desktop":
        session.desktop_allowance = object()
    session.check_device = Mock()
    session.event = Mock()
    session.pending = PendingAction(tmp_path / "stamp", "test")
    session.pending.begin("battle")
    if case == "changed_owner":
        session.pending.run_id = "other"
    mask = np.zeros((44, 224), dtype=bool)
    mask[12:32, 10:90] = True
    bright = mask.copy()
    bright[11, 10:90] = True
    if case == "lost_pixel":
        bright[20, 30] = False
    if case == "other_mark":
        bright[33, 30] = True
    masks = {b"ref": mask, b"0": mask, b"2": bright, b"3": mask, b"4": bright if case == "second_failure" else mask}
    monkeypatch.setattr(capture, "_home_mask", masks.__getitem__)
    monkeypatch.setattr(live, "inventory", lambda f: f.observations["resources"])
    samples = []
    for i in range(5):
        path = tmp_path / f"{i}.png"
        path.write_bytes(str(i).encode())
        scene = ("popup" if case == "no_settlement" else "settlement") if i == 1 else "village"
        samples.append(NS(scene=scene, screenshot_path=path, observations={
            "frame_id": str(3 if case == "reused_frame" and i == 4 else i),
            "observed_at_monotonic": time.monotonic() - 5 + i, "source_resolution": [2560, 1440],
            "resources": {"gold": 15 + int(case == "changed_inventory" and i == 4)}}))
    seen = []

    def observe(self, label):
        self.last_snapshot = samples[len(seen)]
        seen.append(label)
        return self.last_snapshot

    monkeypatch.setattr(RoundSession, "observe", observe)
    if case == "prior_home_missing":
        seen.append("skipped")
    else:
        session.observe("verified-home")
    session._input_attempt_generation += 1
    session.observe("battle-settlement")
    session._uncertain_input = case == "unconfirmed_input"
    label = "other" if case == "different_path" else "battle-return-home"
    if case == "clear":
        assert session.observe(label) is samples[4]
        assert seen[-2:] == ["desktop-account-recheck"] * 2
        assert session.last_snapshot is samples[4]
    else:
        with pytest.raises(FlowError):
            session.observe(label)
        if case not in ("second_failure", "changed_inventory", "reused_frame"):
            assert len(seen) == 3
        assert session.last_snapshot is None
    assert session.action_count == 0 and session.pending.path.exists()


@pytest.mark.parametrize(("task", "case"), [(task, case) for task in ("battle", "collect") for case in (
    "clipped", "actual_spend", "lost_stroke", "wrong_ocr", "other_stock", "changed_again",
    "low_confidence", "stale", "reused", "no_desktop", "intervening_input", "cancelled",
    "frozen", "not_pinned", "account_changed", "unsupported_reader", "lost_pending", "extra_pixels",
)] + [("collect", case) for case in ("attempted", "unverified_capacity", "not_full")])
def test_balance_clipped_gem_digit_requires_original_pixels_and_two_new_homes(monkeypatch, tmp_path, case, task):
    import cv2
    import numpy as np
    from autococ import live_session as live, single_round as sr
    from autococ.reporting import TaskResult

    session = live.LiveSession(Rig(monkeypatch, tmp_path, "village").config, Mock(), Mock(), tmp_path)
    session.check_device = Mock()
    session.event = Mock()
    session.pending = sr.PendingAction(tmp_path / "pending.json", "run")
    session.reference = tmp_path / "reference"
    session.client_version, session.client_version_code = "19.32.21", 190032022
    if case == "not_pinned":
        session.client_version_code += 1
    session.searches_left = 2
    if case != "no_desktop":
        session.desktop_allowance = object()
    monkeypatch.setattr(live, "account", Mock())
    session.live_timeline = True
    session.config = replace(session.config, hybrid_ai=replace(session.config.hybrid_ai, battle_enabled=True))
    monkeypatch.setattr("autococ.live_battle.verified", lambda *_: True)
    monkeypatch.setattr(sr, "home_navigation_verified", lambda f: f.scene == "village")
    expected = dict(gold=10000, elixir=20000, dark_elixir=500, gems=1234)
    frames = []
    for i in range(5):
        path = tmp_path / f"{i}.png"
        observed = {**expected}
        if i == 2 or (case == "changed_again" and i == 4):
            observed["gems"] = 234
        if case == "other_stock" and i == 2:
            observed["gold"] -= 1
        pixels = np.zeros((1440, 2560, 3), np.uint8)
        for x in [2318, 2350, 2382, 2415]:
            pixels[357:386, x:x+11] = 255
        if i == 2:
            pixels[360:364, 2317] = 255
            if case == "actual_spend":
                pixels[350:395, 2310:2340] = 0
            if case == "lost_stroke":
                pixels[361, 2319] = 0
            if case == "extra_pixels":
                pixels[360:370, 2317] = 255
        cv2.imencode(".png", pixels)[1].tofile(str(path))
        frames.append(NS(scene="village", screenshot_path=path, observations={
            "resources": observed, "village_type": "home", "frame_id": str(i),
            "source_resolution": [2560, 1440], "baseline_resolution": [1280, 720],
            "observed_at_monotonic": time.monotonic() - 6 + i,
            "ocr": [{"text": str(observed["gems"]), "confidence": .99999,
                     "bbox": [1164 if i == 2 else 1153, 172, 1221, 200]}],
        }))
    if case == "stale":
        frames[1].observations["observed_at_monotonic"] -= 30
    if case == "reused":
        frames[4].observations["frame_id"] = "3"
    if case == "frozen":
        frames[3].observations["repeated_pixels"] = True
    if case == "account_changed":
        def account(frame, reference):
            if frame is frames[4]:
                raise FlowError("account")
        monkeypatch.setattr(live, "account", account)
    session.recognizer.provider.recognize_line_image.return_value = [
        NS(text="234" if case == "wrong_ocr" else "1234", confidence=.93 if case == "low_confidence" else .99997)]
    if case == "unsupported_reader":
        session.recognizer.provider = NS()
    seen = []

    def observe(self, label):
        if len(seen) == 2 and case == "intervening_input":
            self._input_attempt_generation += 1
        if len(seen) == 3 and case == "lost_pending":
            session.pending.path.write_text('{"run": "other", "action": "battle"}', encoding="utf8")
        if len(seen) == 3 and case == "cancelled":
            raise StopRequested()
        self.last_snapshot = frames[len(seen)]
        seen.append(label)
        return self.last_snapshot

    def action(s):
        if task == "collect":
            s.observe("storage-home")
            capacities = {} if case == "unverified_capacity" else {"gold": {"capacity": expected["gold"]}}
            return TaskResult("collect", "skipped", "no_collectibles" if case == "not_full" else "storage_full",
                              evidence=[frames[1].screenshot_path],
                              metrics=dict(resources_before=expected, resources_after=expected,
                                           storage_evidence=capacities, attempted_targets=int(case == "attempted"),
                                           verified_collections=[]))
        s.pending.begin("battle")
        s.searches_left -= 1
        s.observe("battle-return-home")
        return TaskResult("battle", "succeeded", "verified", evidence=[frames[1].screenshot_path], metrics=dict(
            search_cost_gold=1800, search_count=1, victory=True, stars=1, inventory_reconciled=True,
            resources_before=expected, resources_after=expected))

    monkeypatch.setattr(sr.RoundSession, "observe", observe)
    monkeypatch.setattr(sr.FlowRunner, "_handler", lambda *_: action)
    monkeypatch.setattr(sr, "return_to_village", lambda s: s.observe("home-check"))
    runner = object.__new__(sr.SingleRunner)
    runner.balance = runner.initial = expected
    runner.completed, runner.summary, runner.recovery = [], {"final": expected, "net": {}}, None
    run = runner._handler(task)
    if case == "cancelled":
        with pytest.raises(StopRequested):
            run(session)
    else:
        result = run(session)
        assert result.metrics.get("search_cost_gold", 0) == (1800 if task == "battle" else 0)
        if case == "clipped":
            assert result.status == ("succeeded" if task == "battle" else "skipped") and len(seen) == 5
            assert runner.summary["final"] == expected
            assert result.evidence[-2:] == [f.screenshot_path for f in frames[-2:]]
            assert session.last_snapshot is frames[-1]
        else:
            assert result.status == "failed"
            assert runner.summary["final"] is None and runner.summary["net"] is None
            if case not in ("changed_again", "reused", "account_changed", "frozen", "lost_pending"):
                assert len(seen) == 3
    assert session.action_count == 0 and session.searches_left == (1 if task == "battle" else 2)
    assert session.pending.path.exists() == (case == "lost_pending" or task == "battle" and case != "clipped")

def test_agent_needs_two_new_home_frames_after_ocr_gap(tmp_path, monkeypatch):
    rig = Rig(monkeypatch, tmp_path, "village")
    rig.session.agent_daily = True
    rig.scenes = ["village", "unknown", "village", "village"]
    rig.execute()
    assert len(rig.frames) == 4 and not rig.commands
    assert rig.runner.log["verified"]
