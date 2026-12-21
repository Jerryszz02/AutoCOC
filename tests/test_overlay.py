"""No device or external requests. Only synthetic panels are used."""
import json
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np
import pytest

from autococ import overlay
from autococ.errors import FlowError, StopRequested
from autococ.scene import SceneSnapshot


def response(action="dismiss", **extra):
    decision = dict(action=action, target_id="A" if action == "dismiss" else None,
                    reason_code="promo_close" if action == "dismiss" else "unsure", **extra)
    return {"choices": [{"message": {"content": json.dumps(decision)}, "finish_reason": "stop"}]}


def popup(tmp_path):
    im = np.full((720, 1280, 3), 20, np.uint8)
    cv2.rectangle(im, (230, 90), (1050, 610), (200, 200, 200), -1)
    template = overlay.read_template(overlay.CLOSE)
    h, w = template.shape[:2]
    im[100:100+h, 980:980+w] = template
    cv2.putText(im, "PRIVATE", (400, 360), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 4)
    path = tmp_path / "private.png"
    cv2.imencode(".png", cv2.resize(im, (2560, 1440), interpolation=cv2.INTER_NEAREST))[1].tofile(path)
    return SceneSnapshot("popup", .9, path, {"source_resolution": [2560, 1440], "buttons": [],
        "ocr": [{"text": "公告", "confidence": .99, "bbox": [600, 105, 672, 135]}]})


def test_local_mask_and_rejection(tmp_path):
    frame = popup(tmp_path)
    title, point, digest, png = overlay.candidate(frame)
    assert title == "公告" and point[0] > 980
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert image.any() and not image[110:].any() and not image[:, :-150].any()
    for text in ("支付", "账号", "更新", "验证码", "购买", "确定", "另一个设备", "登录"):
        frame.observations["ocr"][1:] = [{"text": text}]
        assert overlay.candidate(frame) is None


@pytest.mark.parametrize("action", ["stop", "wait", "dismiss"])
def test_protocol(action):
    assert overlay.parse(response(action)) == action
    with pytest.raises(ValueError):
        overlay.parse(response(action, x=15))
    with pytest.raises(ValueError):
        overlay.parse(response("tap"))


def test_durable_cap(tmp_path):
    for _ in range(3):
        overlay.reserve(tmp_path)
    with pytest.raises(FlowError):
        overlay.reserve(tmp_path)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    monkeypatch.setattr(overlay, "home_navigation_verified", lambda x: x.scene == "village")
    monkeypatch.setattr(overlay.time, "sleep", lambda _: None)
    frame = popup(tmp_path)
    home = lambda i: SceneSnapshot("village", .9, Path(str(i)), {"village_type": "home"})
    frames = [frame, frame, frame, home(1), home(2)]
    taps = []
    deadline = time.monotonic() + 60
    session = SimpleNamespace(boundary="train", check_device=lambda: None, check_deadline=lambda: None,
                              deadline=deadline, task_deadline=deadline, observe=lambda _: frames.pop(0),
                              event=lambda *a, **kw: None, tap=lambda f, point, **kw: taps.append(point))
    return frame, frames, session, taps


@pytest.mark.parametrize("mode", ["dismiss", "wait", "stop", "malformed", "changed", "disappeared",
                                  "timeout", "cancel", "disabled", "no_key", "late", "unknown_result",
                                  "not_recovered", "insufficient_time"])
def test_handoff(fake, tmp_path, monkeypatch, mode):
    frame, frames, session, taps = fake
    calls = []

    def reply(*args):
        calls.append(True)
        if mode == "timeout":
            raise TimeoutError("never logged")
        if mode == "late":
            monkeypatch.setattr(overlay.time, "monotonic", lambda: session.deadline)
        if mode == "malformed":
            return response(x=1)
        return response(mode if mode in {"wait", "stop"} else "dismiss")

    if mode == "changed":
        frames[2] = SceneSnapshot("battle", .99, Path("new"))
    if mode == "disappeared":
        frames.pop(2)
    if mode == "not_recovered":
        frames[4] = frame
    if mode == "cancel":
        session.check_device = lambda: (_ for _ in ()).throw(StopRequested())
    if mode == "no_key":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    if mode == "insufficient_time":
        session.task_deadline = time.monotonic() + 9
    if mode == "unknown_result":
        session.boundary = None
    recovery = overlay.Recovery(enabled=mode != "disabled", directory=tmp_path, transport=reply)
    if mode in {"dismiss", "wait", "disappeared"}:
        assert recovery.recover(session, frame).scene == "village"
        assert recovery.records[0]["status"] == "recovered"
    else:
        with pytest.raises((FlowError, StopRequested)):
            recovery.recover(session, frame)
    assert len(taps) == int(mode in {"dismiss", "not_recovered"})
    assert len(calls) == int(mode not in {"disabled", "no_key", "cancel", "insufficient_time", "unknown_result"})
    assert "fake" not in str(recovery.records)


def test_real_adapter_contract_without_network(monkeypatch):
    calls = []

    class Connection:
        def __init__(self, host, timeout):
            assert host == "api.deepseek.com" and timeout == 8

        def request(self, method, path, payload, headers):
            assert (method, path) == ("POST", "/chat/completions")
            assert headers["Authorization"] == "Bearer test-key"
            assert b"test-key" not in payload
            calls.append(json.loads(payload))

        def getresponse(self):
            return SimpleNamespace(status=200, read=lambda n: json.dumps(response()).encode())

        def close(self):
            pass

    monkeypatch.setattr(overlay.http.client, "HTTPSConnection", Connection)
    assert overlay.parse(overlay.request("test-key", b"test", "request")) == "dismiss"
    body, = calls
    assert body["model"] == "deepseek-flash" and body["max_tokens"] == 100
    assert body["messages"][0]["content"][1]["image_url"]["url"] == "data:image/png;base64,dGVzdA=="
    assert "tools" not in body


def test_repeated_panel_stops_without_second_request(fake, tmp_path):
    frame, frames, session, taps = fake
    calls = []
    recovery = overlay.Recovery(True, directory=tmp_path,
                                transport=lambda *args: calls.append(True) or response())
    recovery.recover(session, frame)
    frames.extend([frame, frame])
    with pytest.raises(FlowError):
        recovery.recover(session, frame)
    assert len(calls) == len(taps) == 1


def test_unknown_scene_requires_explicit_local_announcement_detection(tmp_path):
    from autococ.ocr import OCRText
    from autococ.vision import ScreenshotRecognizer
    path = popup(tmp_path).screenshot_path
    provider = SimpleNamespace(
        recognize=lambda path, roi=None: [OCRText("公告", .99, (1200, 210, 1344, 270))] if roi is None else [],
        recognize_line=lambda path, roi: [])
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    assert reader.recognize(path).scene == "unknown"
    reader.recognize_announcements = True
    result = reader.recognize(path)
    assert result.scene == "popup" and overlay.candidate(result)
