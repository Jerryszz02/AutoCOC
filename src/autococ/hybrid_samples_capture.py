"""Explicitly armed, bounded screenshot capture for the fixed single-account profile."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from uuid import uuid4

from .adb import ADBClient
from .config import load_config
from .device import discover_displays, find_ready_device
from .errors import FlowError
from .hybrid_samples import DEFAULT_OUTPUT, LABELS, build_index, write_index
from .mumu import verify_instance
from .queue_lock import run_lock
from .single_round import PACKAGE, preset


def _foreground(text):
    """Require current window on the top display, never a background focused app."""
    top = set(re.findall(r"\bmTopFocusedDisplayId=(\d+)", text))
    if len(top) != 1:
        raise FlowError("无法确定前台显示器")
    target = top.pop()
    current = None
    windows = []
    for line in text.splitlines():
        match = re.search(r"^\s*Display(?:: mDisplayId=| #)(\d+)", line)
        if match:
            current = match[1]
        if current == target and "mCurrentFocus=" in line:
            windows.append(line.strip())
    if len(windows) != 1 or not re.search(r"mCurrentFocus=Window\{\S+ u0 " + re.escape(PACKAGE) + "/", windows[0]):
        raise FlowError("游戏未在指定用户的前台窗口")
    return int(target), windows[0]


def _decode(data):
    import cv2
    import numpy as np

    if not data.startswith(b"\x89PNG\r\n\x1a\n") or not data.endswith(b"IEND\xaeB\x60\x82"):
        raise FlowError("截图格式错误")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (1440, 2560):
        raise FlowError("截图尺寸错误")
    return image


_replay_reference: ContextVar[dict | None] = ContextVar("replay_reference", default=None)


@contextmanager
def reuse_home_reference():
    """Keep just the last reference mask during one synchronous receipt replay."""
    cache = {}
    token = _replay_reference.set(cache)
    try:
        yield
    finally:
        cache.clear()
        _replay_reference.reset(token)


def _home_mask(data):
    # Bright glyph strokes on the fixed client's home HUD. Never persist names.
    return _decode(data)[110:154, 246:470].min(axis=-1) > 200


def _reference_mask(data):
    cache = _replay_reference.get()
    if cache is None:
        return _home_mask(data)
    key = hashlib.sha256(data).digest()
    if key not in cache:
        cache.clear()
        cache[key] = _home_mask(data)
    return cache[key]


def _check_home(reference, current):
    import numpy as np

    expected, actual = _reference_mask(reference), _home_mask(current)
    if not .08 < expected.mean() < .65 or (
        2 * np.count_nonzero(expected & actual) < .98 * (expected.sum() + actual.sum())
    ):
        raise FlowError("主村昵称区域无法匹配指定账号参考图")


class _Reader:
    def __init__(self, config):
        if config.runtime.dry_run is not False:
            raise FlowError("离线配置禁止采集")
        config = preset(config)  # pins MuMu instance 1, manual serial, package and baseline
        self.serial = config.adb.manual_serial.strip()
        self.display_id = config.game.display_id
        verify_instance(config.mumu.install_dir, config.mumu.instance_index, self.serial, timeout_sec=5)
        self.adb = ADBClient(config.adb.adb_path, default_timeout_sec=5)
        if not find_ready_device(self.adb.devices(), self.serial):
            raise FlowError("指定设备未就绪，不自动连接")
        meta = self._query("dumpsys", "package", PACKAGE)
        if (re.findall(r"(?m)^\s*versionName=(\S+)", meta) != ["19.32.21"]
                or re.findall(r"(?m)^\s*versionCode=(\d+)", meta) != ["190032022"]):
            raise FlowError("不支持的游戏版本")
        self.binding = self._binding()

    def _query(self, *args):
        return self.adb.run(["shell", *args], serial=self.serial, timeout_sec=5).stdout

    def _binding(self):
        displays = discover_displays(self.adb, self.serial, timeout_sec=5)
        pid = self._query("pidof", PACKAGE).strip()
        logical, window = _foreground(self._query("dumpsys", "window"))
        targets = [d for d in displays if d.logical_id == logical]
        if (len(targets) != 1 or not pid.isdigit()
                or self.display_id not in (None, logical)):
            raise FlowError("游戏进程或显示器不匹配")
        return targets[0], pid, window

    def read(self):
        if self._binding() != self.binding:
            raise FlowError("截图前游戏窗口已改变")
        started = datetime.now(timezone.utc).isoformat()
        payload = self.adb.run_bytes(
            ["exec-out", "screencap", "-p", "-d", self.binding[0].physical_id],
            serial=self.serial, timeout_sec=5)
        if self._binding() != self.binding:
            raise FlowError("截图后游戏窗口已改变，丢弃当前帧")
        return started, payload


def capture(config_path: Path, home_reference: Path, label: str, *, confirm_account=False,
            count=1, interval=1., prepare=15, output=DEFAULT_OUTPUT):
    if (confirm_account is not True or label not in LABELS or type(count) is not int
            or not 1 <= count <= 20 or not .5 <= interval <= 10 or not 0 <= prepare <= 90):
        raise FlowError("须确认指定账号，并提供有效的标签、张数和时间范围")
    with run_lock():
        if (Path.home() / ".autococ/single-pending.json").exists():
            raise FlowError("有待确认操作，禁止采集")
        reader = _Reader(load_config(config_path))
        _check_home(home_reference.read_bytes(), reader.read()[1])
        print(f"主村参考区域已匹配，请在 {prepare} 秒内手动打开目标页面，期间禁止切号。", flush=True)
        time.sleep(prepare)
        name = datetime.now(timezone.utc).strftime("capture-%Y%m%d-%H%M%S-") + uuid4().hex[:10]
        directory = output / "captures" / name
        (directory / "frames").mkdir(parents=True)
        with (directory / "events.jsonl").open("x", encoding="utf-8") as stream:
            for i in range(count):
                if i:
                    time.sleep(interval)
                requested, payload = reader.read()
                _decode(payload)
                frame = directory / "frames" / f"{i+1:05d}-{label}.png"
                frame.write_bytes(payload)
                event = dict(kind="observation", scene="unknown", manual_label=label,
                             frame=frame.relative_to(directory.parent).as_posix(), time=time.time(),
                             sha256=hashlib.sha256(payload).hexdigest(),
                             observations=dict(captured_at_utc=requested, source_resolution=[2560, 1440],
                                               capture_timestamp_basis="capture_request_start"))
                stream.write(json.dumps(event) + "\n")
                stream.flush()
    write_index(build_index(directory.parent, [name]), directory)
    return directory
