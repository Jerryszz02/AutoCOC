"""Check the fixed emulator instance, game version and local home reference."""
import re

from .device import discover_displays, find_ready_device
from .errors import FlowError
from .adb import ADBClient
from .mumu import verify_instance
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


def _home_mask(data):
    # Bright glyph strokes on the fixed client's home HUD. Never persist names.
    return _decode(data)[110:154, 246:470].min(axis=-1) > 200


def _check_home(reference, current):
    import numpy as np

    expected, actual = _home_mask(reference), _home_mask(current)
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
