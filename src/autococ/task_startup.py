"""The only startup authority for the task desktop. Called inside live_guard."""
from contextlib import contextmanager
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from .adb import ADBClient
from .device import parse_display_targets
from .errors import AdbError, FlowError, StopRequested
from .mumu import verify_instance
from .single_round import PACKAGE, inventory
from .task_plans import save_json

SERIAL = "127.0.0.1:16416"
LAUNCHERS = frozenset(("com.android.launcher3", "com.mumu.launcher", "com.netease.launcher",
                       "com.mumu.launcher3", "com.netease.mumu.launcher"))


@contextmanager
def awake():
    if sys.platform != "win32":
        yield
        return
    request = ctypes.windll.kernel32.SetThreadExecutionState
    if not request(0x80000003):
        raise FlowError("无法临时保持系统和屏幕唤醒")
    try:
        yield
    finally:
        if not request(0x80000000):
            raise FlowError("无法释放临时唤醒请求")


def check_maa():
    if sys.platform == "win32":
        processes = subprocess.run(["tasklist.exe", "/fo", "csv", "/nh"], timeout=4,
                                   capture_output=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        if re.search(rb'(?im)^"(?:MAA|MaaWpfGui|MaaCore|MeoAssistant|maa-cli)\.exe"', processes.stdout):
            raise FlowError("检测到 MAA 正在运行，不能确认实例空闲")


def account_reference():
    """Import only a previously verified local HUD. Never enroll the current foreground."""
    folder = Path.home() / ".autococ"
    target = folder / "task-home.png"
    marker = folder / "task-home.json"
    if not target.exists() and not marker.exists():
        from .account_guard import reference_home
        from .device_reader import _check_home
        data = reference_home().read_bytes()
        _check_home(data, data)
        with target.open("xb") as stream:
            stream.write(data)
        save_json(marker, {"hud": sha256(data).hexdigest()}, exclusive=True)
    if json.loads(marker.read_bytes()) != {"hud": sha256(target.read_bytes()).hexdigest()}:
        raise FlowError("指定账号的主村参考已变化")
    return target


def _launch_ack(reply):
    """MuMu control uses errcode on Windows. Also accept the info spelling."""
    if isinstance(reply, dict) and str(reply.get("index", 1)) == "1":
        keys = [key for key in ("errcode", "error_code") if key in reply]
        if keys and all(type(reply[key]) is int and reply[key] == 0 for key in keys):
            return keys[0]
    raise FlowError("模拟器未确认启动，请检查实例 1")


def state(info):
    if (not isinstance(info, dict) or info.get("error_code") != 0
            or str(info.get("index")) != "1"):
        raise FlowError("找不到指定的 MuMu 实例 1")
    running, android = info.get("is_process_started"), info.get("is_android_started")
    if type(running) is not bool or type(android) is not bool or (android and not running):
        raise FlowError("MuMu 实例状态不明")
    if not running:
        return "off"
    if info.get("player_state") == "stopping":
        return "stopping"
    if not android:
        return "booting"
    if f"{info.get('adb_host_ip')}:{info.get('adb_port')}" != SERIAL:
        raise FlowError("MuMu 1 的 ADB 端口不匹配")
    return "ready"


def _focus_window(text):
    top = set(re.findall(r"\bmTopFocusedDisplayId=(\d+)", text))
    if len(top) != 1:
        raise FlowError("无法核实 Android 前台显示器")
    target = top.pop()
    current, matches = None, []
    for line in text.splitlines():
        display = re.match(r"^\s*Display(?:: mDisplayId=| #)(\d+)", line)
        if display:
            current = display[1]
        if current == target and "mCurrentFocus=" in line:
            matches.append(line.strip())
    if len(matches) != 1:
        raise FlowError("Android 前台不唯一")
    return target, matches[0]


def _component(window):
    name = re.search(r"mCurrentFocus=Window\{\S+ u0 ([A-Za-z0-9._]+/[A-Za-z0-9._$]+)(?=[ }\t])", window)
    return name[1] if name else None


def _focused_component(text):
    return _component(_focus_window(text)[1])


def focused(text):
    component = _focused_component(text)
    return component.split("/")[0] if component else None


def launcher(component, query):
    """Require the actual preinstalled HOME activity, never its settings page."""
    if not component:
        return False
    if component.split("/")[0] in LAUNCHERS:
        return True
    if component not in ("app.lawnchair/.LawnchairLauncher", "app.lawnchair/app.lawnchair.LawnchairLauncher"):
        return False
    home = query("cmd", "package", "resolve-activity", "--brief", "-a", "android.intent.action.MAIN",
                 "-c", "android.intent.category.HOME").strip().splitlines()
    return (home[-1:] == ["app.lawnchair/.LawnchairLauncher"]
            and query("pm", "list", "packages", "-s", "app.lawnchair").strip() == "package:app.lawnchair"
            and query("pm", "path", "app.lawnchair").strip()
            == "package:/system/priv-app/Lawnchair/Lawnchair.apk")


def idle_dialog(frame):
    if frame.scene != "disconnected":
        return False
    rows = frame.observations.get("ocr") or []
    if any(w in str(r.get("text", "")) for w in
           ("登录", "另一台", "其他设备", "购买", "支付", "更新", "切换", "账号", "帐号") for r in rows):
        return False
    for text, low, high in (("还在吗？", 275, 330), ("因为太久没有进行操作，您已断开连接。", 325, 375),
                            ("重新载入游戏", 380, 460)):
        valid = [r for r in rows if r.get("text") == text and r.get("confidence", 0) >= .85
                 and len(r.get("bbox", ())) == 4 and 305 <= r["bbox"][0] < r["bbox"][2] <= 975
                 and low <= r["bbox"][1] < r["bbox"][3] <= high]
        if len(valid) != 1:
            return False
    return True


def verify_reload(config, session):
    """Only the one verified idle reload may replace the game's window token."""
    from .device_reader import _Reader

    old = session.reader
    original = old.binding
    # A new reader verifies instance, package, exact version, foreground and display.
    fresh = _Reader(config)
    if (fresh.serial != SERIAL or old.serial != fresh.serial or original[0] != fresh.binding[0]
            or old._binding() != fresh.binding):
        raise FlowError("重连后设备、显示器或游戏窗口不稳定")
    old.binding = fresh.binding
    try:
        session.check_device()
    except BaseException:
        old.binding = original
        raise


class Startup:
    def __init__(self, config, pref, stop, notify, started, end):
        self.config, self.pref, self.stop, self.notify = config, pref, stop, notify
        self.started, self.end = started, end
        self.deadline = min(started + 120, end)
        self.manager = config.mumu.install_dir / "nx_main/MuMuManager.exe"
        self.launch_binding = None
        self.log = dict(emulator_launches=0, game_launches=0, steps=[])
        self.waiting = "模拟器"

    def left(self, seconds=5):
        if self.stop.is_set():
            raise StopRequested()
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise FlowError(self.waiting + "超时")
        return min(left, seconds)

    def wait(self):
        self.stop.wait(self.left(1))
        self.left()

    def step(self, message):
        self.waiting = message
        self.log["steps"].append([message, round(time.monotonic() - self.started, 3)])
        self.notify({"kind": "startup", "text": message})

    def command(self, *args):
        if not self.manager.is_file():
            raise FlowError("未找到 MuMuManager")
        try:
            result = subprocess.run([str(self.manager), *args], cwd=self.manager.parent,
                                    timeout=self.left(), check=True, capture_output=True,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return json.loads(result.stdout)
        except subprocess.TimeoutExpired:
            raise FlowError("MuMuManager 超时，禁止重复启动") from None
        except (OSError, ValueError, subprocess.SubprocessError):
            raise FlowError("MuMuManager 返回不明") from None

    def _wait_for_game(self, query, desktop):
        """Do not bind the reader to a transient launch window."""
        target = previous = identity = None
        stable = 0
        self.log.update(foreground_polls=0, binding_waits=0)
        # On cold boot Android may still be registering MuMu's secondary displays.
        required = 5 if self.log["initial"] != "ready" else 3
        while stable < required:
            self.wait()
            display, window = _focus_window(query("dumpsys", "window"))
            self.left()
            self.log["foreground_polls"] += 1
            if target is not None and display != target:
                raise FlowError("游戏启动时前台显示器发生变化")
            current = _component(window)
            if window == "mCurrentFocus=null" or (target is None and current == desktop):
                previous, stable = None, 0
                continue
            if not current or current.split("/")[0] != PACKAGE:
                raise FlowError("其他应用占用前台或无法核实游戏窗口")
            target = display
            pid = query("pidof", PACKAGE).strip()
            monitors = parse_display_targets(query("dumpsys", "display"))
            screen = next((m for m in monitors if m.logical_id == int(display)), None)
            if pid and not pid.isdigit():
                raise FlowError("游戏进程不唯一")
            if not pid or screen is None:
                self.log["binding_waits"] += 1
                previous, stable = None, 0
                continue
            if identity is not None and (screen, pid) != identity:
                raise FlowError("游戏启动时进程或显示器发生变化")
            identity = screen, pid
            stable = stable + 1 if window == previous else 1
            previous = window
        self.launch_binding = (*identity, previous)

    def connect(self):
        self.step("查询 MuMu 1")
        status = state(self.command("info", "--vmindex", "1"))
        self.log["initial"] = status
        if status == "stopping":
            self.step("等待 MuMu 1 完成关机")
            while status == "stopping":
                self.wait()
                status = state(self.command("info", "--vmindex", "1"))
            check_maa()
        if status == "off":
            if not self.pref.emulator:
                raise FlowError("模拟器未运行，自动启动模拟器已关闭")
            self.step("正在启动 MuMu 1")
            self.log["emulator_launches"] += 1
            reply = self.command("control", "-v", "1", "launch")
            self.log["emulator_ack"] = _launch_ack(reply)
        if status != "ready":
            self.step("等待 Android 就绪")
            while status != "ready":
                self.wait()
                status = state(self.command("info", "--vmindex", "1"))
        self.step("核对 ADB 和实例端口")
        adb = ADBClient(self.config.adb.adb_path, default_timeout_sec=self.left())
        def query(*args):
            return adb.run(["shell", *args], serial=SERIAL, timeout_sec=self.left(), check=False).stdout

        connected = False
        stalled = False
        while True:
            online = adb.run(["get-state"], serial=SERIAL, timeout_sec=self.left(), check=False)
            if online.returncode == 0 and online.stdout.strip() == "device":
                try:
                    booted = query("getprop", "sys.boot_completed").strip() == "1"
                except AdbError as exc:
                    if not isinstance(exc.__cause__, subprocess.TimeoutExpired):
                        raise
                    if stalled:
                        raise FlowError("MuMu 1 的 ADB 在线，但 Android 连续无响应") from None
                    self.step("ADB 在线，重新检查 Android 是否响应")
                    stalled = True
                    self.wait()
                    continue
                if booted:
                    break
            elif not connected:
                adb.connect(SERIAL, timeout_sec=self.left())
                connected = True
            self.wait()
        verify_instance(self.config.mumu.install_dir, 1, SERIAL, timeout_sec=self.left())
        self.left()
        ready = time.monotonic()
        self.log["emulator_sec"] = round(ready - self.started, 3)
        self.deadline = min(ready + min(90, self.config.game.startup_timeout_sec), self.started + 210, self.end)
        self.step("核对游戏和前台")
        meta = query("dumpsys", "package", PACKAGE)
        versions = re.findall(r"(?m)^\s*versionName=(\S+)", meta)
        if not versions:
            raise FlowError("未安装指定游戏或无法读取安装信息")
        if versions != ["19.32.21"] or re.findall(r"(?m)^\s*versionCode=(\d+)", meta) != ["190032022"]:
            raise FlowError("仅支持国际服 19.32.21（190032022）")
        window = query("dumpsys", "window")
        front = focused(window)
        component = _focused_component(window)
        desktop = launcher(component, query)
        self.log["foreground"] = "game" if front == PACKAGE else "launcher" if desktop else "other"
        if desktop:
            if not self.pref.game:
                raise FlowError("游戏不在前台，自动启动游戏已关闭")
            self.step("正在打开游戏")
            if not launcher(component, query) or _focused_component(query("dumpsys", "window")) != component:
                raise FlowError("启动前桌面发生变化")
            self.log["game_launches"] += 1
            adb.run(["shell", "monkey", "-p", PACKAGE, "-c", "android.intent.category.LAUNCHER", "1"],
                    serial=SERIAL, timeout_sec=self.left(10))
            self._wait_for_game(query, component)
        elif front != PACKAGE:
            raise FlowError("前台不是游戏或已核实的 Android 桌面，禁止抢占")
        self.left()
        self.step("确认指定账号和主村")
        return adb

    def welcome(self, session, frame, *, reload=False):
        from .recovery import welcome_back_point
        if (not self.pref.game or "defense" in self.log or not welcome_back_point(frame)):
            return False
        if frame is not session.last_snapshot:
            raise FlowError("战报已不是当前画面")
        if reload:
            # A verified idle reload can replace the window token before Home.
            # Rebind before collecting either proof, never reuse the old popup.
            verify_reload(self.config, session)
        self.left()
        from .task_welcome import dismiss
        self.step("核对离线防守战报")
        self.log["defense"] = dismiss(session)
        self.step("战报已关闭，重新确认主村")
        return True

    def confirm(self, session, expected=None):
        """Allow one known idle reconnect. Never issue task input before the HUD check."""
        if self.launch_binding is not None and session.reader.binding != self.launch_binding:
            raise FlowError("游戏启动后进程、显示器或前台窗口发生变化")
        first = None
        reconnected = False
        session.deadline = min(self.end, session.deadline)
        session.task_deadline = min(session.deadline, self.deadline)
        while True:
            self.left()
            session.check_device()
            frame = session.observe("desktop-ready")
            self.left()
            if self.pref.game and not reconnected and first is None and idle_dialog(frame):
                from .recovery import recover_connection
                reconnected = True
                self.step("游戏空闲断线，正在恢复连接")
                result = recover_connection(session, initial_snapshot=frame,
                                            welcome_handler=lambda s, f: self.welcome(s, f, reload=True))
                self.log["idle_recovery"] = dict(status=result.status, evidence=list(map(str, result.evidence)),
                                                 metrics=result.metrics)
                if (result.status != "succeeded" or result.metrics.get("retry_actions") != 1
                        or result.metrics.get("village_verified") is not True
                        or result.metrics.get("gems_delta") not in (None, 0)):
                    raise FlowError("空闲断线未恢复，已停止 " + result.reason)
                self.left()
                verify_reload(self.config, session)
                self.step("重连后再次确认账号与主村")
                continue
            if first is None and frame.scene == "popup" and self.welcome(session, frame):
                continue
            if frame.scene == "village":
                if tuple(frame.observations.get("source_resolution", ())) != (2560, 1440):
                    raise FlowError("主村画面尺寸不匹配")
                values = inventory(frame)
                if expected is not None and values != expected:
                    raise FlowError("续办库存与已核验的回村记录不符")
                if first and frame.screenshot_path != first[0] and not frame.observations.get("repeated_pixels"):
                    if values != first[1]:
                        raise FlowError("主村库存不稳定")
                    session.check_device()
                    self.left()
                    total = round(time.monotonic() - self.started, 3)
                    self.log.update(total_sec=total, game_sec=round(total - self.log["emulator_sec"], 3),
                                    home=[str(first[0]), str(frame.screenshot_path)], verified=True)
                    session.event("desktop_ready", **self.log)
                    self.step("主村已确认")
                    return
                first = (frame.screenshot_path, values)
            elif (frame.scene in ("unknown", "loading", "starting")
                  and (first is None or getattr(session, "agent_daily", False) is True)):
                # A partial HUD breaks the pair. Retry from scratch within the
                # original startup deadline. Never use the first reading across a gap.
                first = None
                text = "".join(row.get("text", "") for row in frame.observations.get("ocr", ()))
                text = text.replace("正在登录", "")
                for word in ("登录", "更新", "支付", "购买", "切换账号", "重新加载", "重试"):
                    if word in text:
                        raise FlowError("启动遇到" + word + "提示，未操作")
            else:
                raise FlowError("非主村页面或遮挡，未操作 " + frame.scene)
            self.wait()
