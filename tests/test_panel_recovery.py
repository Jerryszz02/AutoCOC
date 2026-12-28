from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from autococ import panel_recovery as panels
from autococ.errors import FlowError
from autococ.local_navigation import Intent
from autococ.scene import SceneSnapshot

STEP = panels.Context("board", "home", "simulator")
FRAMES = [panels.Panel(str(i), i/4, "signature", (1010, 123)) for i in range(1, 5)]
CLOSE = '{"page":"notice","action":"close","control":"A"}'


def ask(recovery, *, context=STEP, frames=None, budget=True, refresh=None, reply=None, now=lambda: 1):
    return recovery.suggest(context, FRAMES[:3] if frames is None else frames, budget=budget,
                            reply=reply or (lambda *_: CLOSE), refresh=refresh or (lambda: (STEP, FRAMES[-1])),
                            deadline=9, now=now)


def test_revalidate_then_resume_and_restart_cannot_duplicate():
    journal, requests = set(), []

    def reply(payload, limit):
        requests.append(payload)
        return CLOSE

    assert ask(panels.Recovery(journal), reply=reply) == Intent("tap", (1010, 123))
    assert ask(panels.Recovery(journal), reply=reply) is None
    assert requests == [dict(step="board", expected="home", controls={"A": panels.CLOSE.read_bytes()})]


@pytest.mark.parametrize("case", ["battle", "pending", "stopped", "unknown_context", "budget", "unsafe",
                                  "moving", "duplicate", "late", "not_stable"])
def test_no_advice(case):
    params = {
        "battle": dict(context=replace(STEP, in_battle=True)), "pending": dict(context=replace(STEP, pending=True)),
        "stopped": dict(context=replace(STEP, stopped=True)), "unknown_context": dict(context=replace(STEP, step="pay")),
        "budget": dict(budget=False), "unsafe": dict(frames=[None]*3),
        "moving": dict(frames=[*FRAMES[:2], replace(FRAMES[2], digest="other")]),
        "duplicate": dict(frames=[FRAMES[0]]*3), "late": dict(now=lambda: 9),
        "not_stable": dict(frames=[replace(f, time=f.time/2) for f in FRAMES[:3]]),
    }[case]
    assert ask(panels.Recovery(), **params, reply=lambda *_: pytest.fail()) is None


@pytest.mark.parametrize("panel", [None, FRAMES[0], replace(FRAMES[3], close=(200, 50)), replace(FRAMES[3], digest="x")])
def test_lost_panel_after_reply(panel):
    assert ask(panels.Recovery(), refresh=lambda: (STEP, panel)) is None


def test_timeout_changed_device_or_interrupted():
    assert ask(panels.Recovery(), refresh=lambda: (replace(STEP, device="other"), FRAMES[3])) is None
    now = [1]

    def late(*_):
        now[0] = 9
        return CLOSE

    assert ask(panels.Recovery(), now=lambda: now[0], reply=late) is None
    recovery = panels.Recovery()
    with pytest.raises(TimeoutError):
        ask(recovery, reply=lambda *_: (_ for _ in ()).throw(TimeoutError()))
    assert ask(recovery, reply=lambda *_: pytest.fail()) is None
    with pytest.raises(FlowError):
        ask(panels.Recovery(), reply=lambda *_: '{"page":"notice","action":"tap","point":[1,2]}')


@pytest.mark.parametrize("text", ["确认购买", "验证码", "聊天", "登陆", "支付", "宝石", "切换账号", "重连"])
def test_dangerous_content_never_opens_image(text):
    obs = dict(ocr=[dict(text=text)], source_resolution=[2560, 1440], baseline_resolution=[1280, 720])
    frame = SceneSnapshot("unknown", 0, Path("unavailable"), obs)
    assert panels.inspect(frame, known=False, safe_crop=True) is None


def test_unknown_panel_requires_independent_icon(monkeypatch):
    pixels = np.zeros((720, 1280, 3), dtype=np.uint8)
    pixels[70:630, 200:1080] = 180
    monkeypatch.setattr(panels, "image_at", lambda _: pixels)
    obs = dict(ocr=[dict(text="季节资讯")], source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
               frame_id="a", observed_at_monotonic=5)
    frame = SceneSnapshot("popup", .98, Path("synthetic"), obs)
    assert panels.inspect(frame, known=False, safe_crop=True) is None
    icon = panels.read_template(panels.CLOSE)
    h, w = icon.shape[:2]
    pixels[90:90+h, 1010:1010+w] = icon
    assert panels.inspect(frame, known=True, safe_crop=True) is None
    assert panels.inspect(frame, known=False, safe_crop=False) is None
    assert panels.inspect(frame, known=False, safe_crop=True).close == (1010+w//2, 90+h//2)
