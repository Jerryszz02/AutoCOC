from pathlib import Path
from types import SimpleNamespace
import json

import cv2
import numpy as np
import pytest

from autococ import hybrid_samples_capture as live
from autococ.adb import DeviceInfo
from autococ.device import DisplayTarget
from autococ.errors import FlowError
from autococ.queue_lock import run_lock


WINDOW = f"""mTopFocusedDisplayId=2
Display: mDisplayId=0
  mCurrentFocus=Window{{a u0 launcher/.Main}}
Display: mDisplayId=2
  mCurrentFocus=Window{{b u0 {live.PACKAGE}/.GameApp}}
"""


def _png():
    image = np.zeros((1440, 2560, 3), dtype=np.uint8)
    image[110:154, 246:470:3] = 255
    return cv2.imencode(".png", image)[1].tobytes()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(live, "load_config", lambda _: None)
    monkeypatch.setattr(live, "_Reader", lambda _: pytest.fail("unexpected device initialization"))
    reference = tmp_path / "home.png"
    reference.write_bytes(_png())
    return dict(config_path=tmp_path / "test.toml", home_reference=reference, label="board",
                output=tmp_path, prepare=0, confirm_account=True)


def test_lock_contention_and_pending_are_checked_before_device(isolated, tmp_path):
    with run_lock(), pytest.raises(FlowError, match="已有日常"):
        live.capture(**isolated)
    (tmp_path / ".autococ/single-pending.json").touch()
    with pytest.raises(FlowError, match="待确认"):
        live.capture(**isolated)


@pytest.mark.parametrize("bad", [dict(count=0), dict(count=21), dict(interval=float("nan")),
                                  dict(prepare=91), dict(label="freeform"), dict(confirm_account=False)])
def test_unarmed_or_unbounded_never_accesses_device(isolated, bad):
    with pytest.raises(FlowError):
        live.capture(**(isolated | bad))


def test_capture_sequence_manual_only(isolated, monkeypatch):
    png = _png()
    reads = []

    class Stub:
        def read(self):
            with pytest.raises(FlowError, match="已有日常"), run_lock():
                pytest.fail("lock not held")
            reads.append(True)
            return "2026-12-25T00:00:00+00:00", png

    monkeypatch.setattr(live, "_Reader", lambda _: Stub())
    folder = live.capture(**isolated, count=2, interval=.5)
    data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert len(reads) == 3  # transient account check, then two retained frames
    assert len(list(folder.rglob("*.png"))) == 2
    assert data["summary"]["board_status"] == "unverified"
    assert len(data["activities"]) == 2 and data["summary"]["unique_activities"] == 1
    assert all(a["label"] == "board" and not a["verified"] for a in data["activities"])
    with run_lock():
        pass


def test_replay_reuses_only_the_same_reference_and_always_decodes_current(monkeypatch):
    reference = _png()
    changed = cv2.imencode(".png", np.zeros((1440, 2560, 3), dtype=np.uint8))[1].tobytes()
    decoded = []
    decode = live._decode

    def counting(data):
        decoded.append(data)
        return decode(data)

    monkeypatch.setattr(live, "_decode", counting)
    with live.reuse_home_reference():
        live._check_home(reference, reference)
        live._check_home(bytes(bytearray(reference)), reference)
        assert decoded == [reference] * 3
        with pytest.raises(FlowError, match="昵称"):
            live._check_home(reference, changed)
        assert decoded[-1] == changed and len(decoded) == 4
        with pytest.raises(FlowError, match="昵称"):
            live._check_home(changed, reference)
        assert decoded[4:] == [changed, reference]
        with pytest.raises(FlowError, match="格式"):
            live._check_home(reference[:-1], reference)
    assert live._replay_reference.get() is None


def test_replay_scope_clears_on_failure_and_does_not_affect_live_checks(monkeypatch):
    image = _png()
    calls = []
    decode = live._decode
    monkeypatch.setattr(live, "_decode", lambda data: calls.append(True) or decode(data))
    with pytest.raises(FlowError, match="格式"), live.reuse_home_reference():
        cache = live._replay_reference.get()
        live._check_home(image, image)
        live._check_home(image, b"broken")
    assert not cache and live._replay_reference.get() is None and len(calls) == 3
    with live.reuse_home_reference():
        live._check_home(image, image)
    live._check_home(image, image)
    live._check_home(image, image)
    assert len(calls) == 9


def test_invalid_account_or_size_is_rejected():
    with pytest.raises(FlowError, match="昵称"):
        live._check_home(_png(), cv2.imencode(".png", np.zeros((1440, 2560, 3), dtype=np.uint8))[1].tobytes())
    with pytest.raises(FlowError, match="尺寸"):
        live._decode(cv2.imencode(".png", np.zeros((10, 10, 3), dtype=np.uint8))[1].tobytes())


@pytest.mark.parametrize("bad", [WINDOW.replace("mTopFocusedDisplayId=2", ""),
                                  WINDOW.replace("DisplayId=2\nDisplay", "DisplayId=0\nDisplay"),
                                  WINDOW.replace("mCurrentFocus=", "mFocusedApp="),
                                  WINDOW.replace("u0 ", "u10 "),
                                  WINDOW.replace(live.PACKAGE, live.PACKAGE + ".other")])
def test_strict_foreground(bad):
    assert live._foreground(WINDOW)[0] == 2
    with pytest.raises(FlowError):
        live._foreground(bad)


def test_real_reader_only_queries_and_discards_if_focus_changes(monkeypatch):
    calls = []

    class Adb:
        def devices(self):
            return [DeviceInfo("fixed", "device")]

        def run(self, args, *, serial, timeout_sec):
            assert serial == "fixed" and timeout_sec == 5
            calls.append(tuple(args))
            return SimpleNamespace(stdout={
                ("shell", "dumpsys", "package", live.PACKAGE): "versionName=19.32.21\nversionCode=190032022",
                ("shell", "pidof", live.PACKAGE): "123",
                ("shell", "dumpsys", "window"): WINDOW if "shot" not in calls else WINDOW.replace("b u0", "c u0"),
            }[tuple(args)])

        def run_bytes(self, args, *, serial, timeout_sec):
            assert serial == "fixed" and args == ["exec-out", "screencap", "-p", "-d", "1234"]
            calls.append("shot")
            return b"do not retain"

    cfg = SimpleNamespace(runtime=SimpleNamespace(dry_run=False), game=SimpleNamespace(display_id=2),
                          adb=SimpleNamespace(manual_serial="fixed", adb_path="ignored"),
                          mumu=SimpleNamespace(install_dir="local", instance_index=1))
    monkeypatch.setattr(live, "preset", lambda value: value)
    monkeypatch.setattr(live, "ADBClient", lambda *args, **kwargs: Adb())
    monkeypatch.setattr(live, "verify_instance", lambda *args, **kwargs: None)
    monkeypatch.setattr(live, "discover_displays", lambda *args, **kwargs: [DisplayTarget(2, "1234")])
    with pytest.raises(FlowError, match="截图后"):
        live._Reader(cfg).read()
    assert calls.count("shot") == 1


def test_real_preset_rejects_wrong_serial_and_dry_run(monkeypatch):
    from autococ.errors import ConfigError

    def unreachable(*args, **kwargs):
        pytest.fail("device access before config check")

    monkeypatch.setattr(live, "verify_instance", unreachable)
    config = SimpleNamespace(runtime=SimpleNamespace(dry_run=True),
                             mumu=SimpleNamespace(instance_index=1),
                             adb=SimpleNamespace(manual_serial="not-this-device"))
    with pytest.raises(FlowError):
        live._Reader(config)
    config.runtime.dry_run = False
    with pytest.raises(ConfigError):
        live._Reader(config)
