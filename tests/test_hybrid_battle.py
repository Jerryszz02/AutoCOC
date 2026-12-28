"""Offline hybrid path with a controlled clock, ticket, HUD and action ledger."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autococ import combat, hybrid_battle as h, hybrid_battle_map as maps, single_round
from autococ.errors import DeploymentError, FlowError, StopRequested
from autococ.scene import SceneSnapshot


class Clock:
    now = 100.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def frame(label, at, seconds, active=False):
    path = Path(label + ".png")
    slots = [{"kind": "troop", "source": "army", "unit_id": unit, "count": count,
              "bbox": [90+95*i, 595, 179+95*i, 710], "point": [135+95*i, 650],
              "confidence": .99, "evidence": {"identity": {"version_verified": True}}}
             for i, (unit, count) in enumerate(h.ROSTER)]
    return SceneSnapshot("battle" if active else "enemy_village", .99, path, {
        "observed_at_monotonic": at, "frame_id": label,
        "resource_source": "enemy_available", "resources": {"gold": 250000, "elixir": 150000},
        "expected_army_manifest": {"complete": True, "troops": slots},
        "battle": {"phase": "active" if active else "scout", "slots": slots,
                   "countdown_seconds": seconds, "countdown_evidence": {
                       "source": "current_frame_ocr", "frame": str(path), "confidence": .99}}})


@pytest.mark.parametrize("fault", [
    "", "active", "changed", "number", "different", "weak", "another", "moved", "edge",
    "blank", "lost_pixel", "faint_stroke", "wrong_size", "stale", "missing_loot", "different_loot", "map",
])
def test_header_ocr_dropout_requires_identical_glyphs_and_map(monkeypatch, fault):
    from autococ import images
    a, b = frame("base", 100, 25), frame("second", 104, 20, active=fault == "active")
    for view, text in [(a, "castle7"), (b, "casle7")]:
        view.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
                                 ocr=[dict(text=text, bbox=[80, 14, 204, 46], confidence=.94)])
        view.observations["resources"]["dark_elixir"] = 331
    row = b.observations["ocr"][0]
    if fault == "changed":
        row["text"] = "cattle7"
    if fault == "number":
        row["text"] = "castle"
    if fault == "different":
        row["text"] = "other7"
    if fault == "weak":
        row["confidence"] = .88
    if fault == "another":
        b.observations["ocr"].append(dict(row))
    if fault == "moved":
        row["bbox"][0] -= 6
    if fault == "edge":
        row["bbox"][0] = 84
    if fault == "stale":
        b.observations["repeated_pixels"] = True
    if fault == "missing_loot":
        del b.observations["resources"]["dark_elixir"]
    if fault == "different_loot":
        b.observations["resources"]["gold"] += 1
    base = np.zeros((1440, 2560, 3), np.uint8)
    if fault != "blank":
        for i in range(7):
            base[44:78, 166+30*i:183+30*i] = 255
    current = base.copy()
    if fault == "lost_pixel":
        current[48, 170] = 254
    if fault == "faint_stroke":
        current[50:63, 190:193] = 236
    if fault == "wrong_size":
        current = current[:720]
    monkeypatch.setattr(images, "read_frame", lambda path: base if path == a.screenshot_path else current)

    def motion(*args, **kwargs):
        if fault == "map":
            raise FlowError("wrong map")
        return False  # A verified change of zoom, not yet converged.

    monkeypatch.setattr(h, "_motion", motion)
    if fault in {"", "active"}:
        h._same_opponent(a, b, active=fault == "active")
    else:
        with pytest.raises(FlowError):
            h._same_opponent(a, b)


@pytest.mark.parametrize("fault", [
    "", "reverse", "weak", "both_medium", "middle", "digit", "replace", "extra_row", "shifted", "mark",
    "no_mark", "no_letter", "additional", "lost", "outline", "color", "space", "moved", "map", "battle",
    "loot", "missing", "phase", "cloud", "repeat", "short", "gap", "truncated", "resize", "clipped",
])
def test_spaced_scout_heading_includes_marks_and_outline(monkeypatch, fault):
    from autococ import images

    a, b = frame("base", 100, 25), frame("edge", 109, 16, fault == "battle")
    for shot, label, score in ((a, "abcde", .925), (b, "bcde", .996)):
        shot.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
                                 ocr=[dict(text=label, confidence=score, bbox=[61, 12, 204, 45])])
        shot.observations["resources"]["dark_elixir"] = 30
    row = b.observations["ocr"][0]
    row["text"] = dict(middle="acde", digit="bcd1", replace="abcef").get(fault, row["text"])
    if fault == "weak":
        row["confidence"] = .89
    if fault == "both_medium":
        row["confidence"] = .96
    if fault == "extra_row":
        b.observations["ocr"].append(dict(row))
    if fault == "shifted":
        row["bbox"][0] += 5
    if fault == "truncated":
        row["bbox"][2] -= 3
    if fault == "loot":
        b.observations["resources"]["elixir"] += 1
    if fault == "missing":
        del b.observations["resources"]["dark_elixir"]
    if fault == "phase":
        b.observations["battle"]["phase"] = "active"
    if fault == "cloud":
        b.observations["cloud_cover"] = dict(obscured=True)
    if fault == "repeat":
        b.observations["repeated_pixels"] = True
    base = np.zeros((1440, 2560, 3), np.uint8)
    for left, width in ((138, 30), (189, 12), (222, 35), (274, 40), (333, 31), (384, 10), (417, 12)):
        base[64 if left in (189, 417) else 44:79, left:left+width] = 255
    if fault == "mark":
        base[44:64, 417:429] = 255
    if fault == "no_mark":
        base[:, 417:429] = 0
    if fault == "no_letter":
        base[:, 138:168] = 0
    if fault == "additional":
        base[44:73, 470:490] = 255
    if fault == "short":
        base[44:65, 138:168] = 0
    if fault == "gap":
        base[44:79, 168:187] = 255
    if fault == "clipped":
        base[44:79, 116:138] = 255
    fresh = base.copy()
    if fault == "lost":
        fresh[75, 420] = 0
    if fault == "outline":
        fresh[79, 425] = 2
    if fault == "space":
        fresh[71, 410] = 5
    if fault == "color":
        fresh[55, 138, 1] = 254
    if fault == "moved":
        fresh = np.roll(fresh, 1, axis=1)
    if fault == "resize":
        fresh = fresh[:720]
    monkeypatch.setattr(images, "read_frame", lambda p: base if p == a.screenshot_path else fresh)

    def motion(*args, **kwargs):
        if fault == "map":
            raise FlowError("different map")
        return True

    monkeypatch.setattr(h, "_motion", motion)
    if fault in ("", "reverse"):
        h._same_opponent(*(b, a) if fault == "reverse" else (a, b))
    else:
        with pytest.raises(FlowError):
            h._same_opponent(a, b, active=fault == "battle")


@pytest.mark.parametrize("fault", [
    "", "reverse", "both_weak", "both_strong", "below", "different", "numeric", "ascii", "multiple",
    "lost", "extra", "faint", "merged", "edge", "motion", "missing", "loot", "battle", "box", "height",
])
def test_scout_substitution_requires_full_glyphs_and_one_strong_read(monkeypatch, fault):
    from autococ import images

    a = frame("first", 92, 28)
    b = frame("retry", 105, 12, active=fault == "battle")
    for shot, text, score in ((a, "ab文d", .88), (b, "abcd", .97)):
        shot.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
                                 ocr=[dict(text=text, confidence=score, bbox=[62, 8, 145, 43])])
        shot.observations["resources"]["dark_elixir"] = 30
    first, second = a.observations["ocr"][0], b.observations["ocr"][0]
    if fault == "both_weak":
        second["confidence"] = .91
    if fault == "both_strong":
        first["confidence"] = .99
    if fault == "below":
        # A weak heading below the candidate threshold supplies no comparison.
        first["confidence"] = .84
        assert not h._same_name_pixels(a, b, first["text"], second["text"])
        return
    if fault == "different":
        second["text"] = "adcd"
    if fault == "numeric":
        second["text"] = "ab3d"
    if fault == "ascii":
        first["text"] = "abxd"
    if fault == "multiple":
        a.observations["ocr"].append(dict(first))
    if fault == "missing":
        del a.observations["resources"]["dark_elixir"]
    if fault == "loot":
        b.observations["resources"]["elixir"] += 1
    if fault == "box":
        first["bbox"][2] = 130
    first_image = np.zeros((1440, 2560, 3), np.uint8)
    for i in range(4):
        first_image[32:72, 136+37*i:162+37*i] = 255
    if fault == "merged":
        first_image[48, 156:178] = 255
    if fault == "height":
        first_image[32:60, 136:162] = 0
    if fault == "edge":
        first_image[40:60, 116:127] = 255
    current = first_image.copy()
    if fault == "lost":
        current[50, 211] = 247
    if fault == "extra":
        current[51, 237] = 255
    if fault == "faint":
        current[35:66, 239:241] = 235
    monkeypatch.setattr(images, "read_frame", lambda path: first_image if path == a.screenshot_path else current)
    def motion(*args, **kwargs):
        if fault == "motion":
            raise FlowError("different map")
        return False
    monkeypatch.setattr(h, "_motion", motion)
    if fault in ("", "reverse"):
        h._same_opponent(*(b, a) if fault else (a, b))
    else:
        with pytest.raises(FlowError):
            h._same_opponent(a, b, active=fault == "battle")


@pytest.mark.parametrize("fault", [
    "", "right", "reverse", "middle", "both", "weak", "letter", "lost", "mark", "rim", "dot", "active",
    "contradiction", "darker", "added", "no_evidence", "wrong_count", "shift",
])
def test_spurious_outer_punctuation_needs_a_complete_unchanged_run(monkeypatch, fault):
    from autococ import images

    a = frame("scout", 98., 24)
    b = frame("edge", 108., 14, fault == "active")
    text = {"right": "ruby!", "middle": "ru!by", "both": "!ruby!", "letter": "Xruby"}.get(fault, "!ruby")
    for shot, label, score in ((a, "ruby", .89), (b, text, .89 if fault == "weak" else .91)):
        shot.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
                                 ocr=[dict(text=label, confidence=score, bbox=[61, 12, 148, 42])])
        shot.observations["resources"]["dark_elixir"] = 27
    if fault == "contradiction":
        b.observations["resources"]["dark_elixir"] += 1
    if fault == "no_evidence":
        del b.observations["resources"]["dark_elixir"]
    image = np.zeros((1440, 2560, 3), np.uint8)
    for i in range(3 if fault == "wrong_count" else 4):
        image[43:78, 139+i*38:169+i*38] = 255
    image[32:38, 189:194] = 255  # detached dot within a letter
    if fault == "mark":
        image[58:65, 124:129] = 255
    if fault == "rim":
        image[57:65, 124:129] = 237
    if fault == "dot":
        image[70, 286] = 255
    changed = image.copy()
    if fault == "lost":
        changed[48, 150] = 254
    if fault == "darker":
        changed[39, 175] = 230
    if fault == "added":
        changed[70, 285] = 255
    monkeypatch.setattr(images, "read_frame", lambda p: image if p == a.screenshot_path else changed)
    def motion(*args, **kwargs):
        if fault == "shift":
            raise FlowError("shift")
        return False
    monkeypatch.setattr(h, "_motion", motion)
    if fault in ("", "right", "reverse"):
        h._same_opponent(*(b, a) if fault == "reverse" else (a, b))
    else:
        with pytest.raises(FlowError):
            h._same_opponent(a, b, active=fault == "active")


@pytest.mark.parametrize("fault", [
    "", "weak", "strong", "moved", "dot", "stroke", "recolor", "edge", "dim", "cost", "map", "battle",
    "active", "gap", "changed", "extra", "suffix", "two", "non_ascii", "digit", "stale", "small", "fog",
    "cut", "duplicate", "reverse", "narrow", "size", "missing", "clipped",
])
def test_leading_mark_on_short_scout_name_needs_three_intact_glyphs(monkeypatch, fault):
    from autococ import images

    a, b = frame("scout", 100., 26), frame("zoom", 105., 21, fault == "battle")
    first = "x2z" if fault == "digit" else "xyz"
    other = {"changed": "!xya", "suffix": "xyz!", "two": "!!xyz", "non_ascii": "、xyz"}.get(fault, "!"+first)
    for shot, text, score in ((a, first, .98 if fault == "weak" else .999),
                              (b, other, .94 if fault == "strong" else .876)):
        shot.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
                                 ocr=[dict(text=text, confidence=score, bbox=[62, 12, 130, 42])])
        shot.observations["resources"]["dark_elixir"] = 1
    obs = b.observations
    if fault == "cost":
        obs["resources"]["gold"] += 1
    if fault == "missing":
        del obs["resources"]["dark_elixir"]
    if fault == "duplicate":
        obs["ocr"] += obs["ocr"]
    if fault == "clipped":
        obs["ocr"][0]["bbox"][0] += 6
    if fault == "stale":
        obs["repeated_pixels"] = True
    if fault == "fog":
        obs["cloud_cover"] = {"obscured": True}
    if fault == "active":
        obs["battle"]["phase"] = "active"
    base = np.zeros((1440, 2560, 3), np.uint8)
    for i in range(3):
        width = 13 if fault == "small" else 22
        base[39:73, 136+i*40:136+i*40+width] = 255
    if fault == "dot":
        base[48:54, 126:130] = 255
    if fault == "gap":
        base[50:54, 158:176] = 255
    if fault == "extra":
        base[43:72, 270:291] = 230
    if fault == "cut":
        base[39:73, 116:136] = 255
    if fault == "narrow":
        base[39:73, 142:158] = 0
    base[38, 137] = 240
    now = base.copy()
    if fault == "moved":
        now = np.roll(now, 1, axis=1)
    if fault == "stroke":
        now[48, 147] = 254
    if fault == "recolor":
        now[38, 137, 0] += 4
    if fault == "edge":
        now[36, 137] = 10
    if fault == "dim":
        now[38, 137] = 229
    if fault == "size":
        now = now[:720]
    monkeypatch.setattr(images, "read_frame", lambda p: base if p == a.screenshot_path else now)

    def motion(*args, **kwargs):
        if fault == "map":
            raise FlowError("map mismatch")
        return False

    monkeypatch.setattr(h, "_motion", motion)
    if fault:
        with pytest.raises(FlowError):
            h._same_opponent(*(b, a) if fault == "reverse" else (a, b), active=fault == "battle")
    else:
        h._same_opponent(a, b)


@pytest.mark.parametrize("fault", [
    "", "reverse", "script", "both_weak", "weak", "real_mark", "tone", "color", "rim", "dot", "lost",
    "extra", "shift", "active", "phase", "loot", "missing", "cloud", "repeat", "moved", "crop", "row",
    "gap", "short", "digit", "outer", "two", "ascii", "replace", "map", "narrow", "cut", "resized",
])
def test_dense_letter_heading_requires_complete_strokes(monkeypatch, fault):
    from autococ import images

    a, b = frame("scout", 100., 26), frame("zoom", 105., 21, fault == "active")
    first = "abcdefgh"
    other = {"script": "αbcdefgh", "ascii": "abcd!efgh", "digit": "abcd2efgh", "outer": "、abcdefgh",
             "replace": "abcxefgh", "two": "abcd、、efgh"}.get(fault, "abcd、efgh")
    for shot, text, score in ((a, first, .995), (b, other, .98)):
        shot.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
                                 ocr=[dict(text=text, confidence=score, bbox=[64, 12, 188, 42])])
        shot.observations["resources"]["dark_elixir"] = 30
    row = b.observations["ocr"][0]
    if fault == "weak":
        row["confidence"] = .96
    if fault == "both_weak":
        a.observations["ocr"][0]["confidence"] = .98
    if fault == "row":
        b.observations["ocr"].append(dict(row))
    if fault == "crop":
        row["bbox"][2] = 172
    if fault == "phase":
        b.observations["battle"]["phase"] = "active"
    if fault == "loot":
        a.observations["resources"]["gold"] += 1
    if fault == "missing":
        del a.observations["resources"]["dark_elixir"]
    if fault == "cloud":
        a.observations["cloud_cover"] = dict(obscured=True)
    if fault == "repeat":
        b.observations["repeated_pixels"] = True
    base = np.zeros((1440, 2560, 3), np.uint8)
    for i in range(8):
        base[39:72, 138+30*i:158+30*i] = 255
    base[38, 138:158] = 238
    if fault == "real_mark":
        base[63:67, 250:255] = 255
    if fault == "extra":
        base[40:68, 415:435] = 255
    if fault == "gap":
        base[54:57, 158:168] = 255
    if fault == "short":
        base[53:72, 198:218] = 0
    if fault == "narrow":
        base[39:72, 205:218] = 0
    if fault == "cut":
        base[39:72, 116:158] = 255
    now = base.copy()
    if fault == "color":
        now[38, 138, 1] = 243
    if fault == "tone":
        now[38, 139] = 229
    if fault == "rim":
        now[36, 144] = 9
    if fault == "dot":
        now[74, 227] = 230
    if fault == "lost":
        now[42, 140] = 254
    if fault == "moved":
        now = np.roll(now, 1, axis=1)
    if fault == "shift":
        row["bbox"][0] += 6
    if fault == "resized":
        now = now[:720]
    monkeypatch.setattr(images, "read_frame", lambda p: base if p == a.screenshot_path else now)

    def motion(*args, **kwargs):
        if fault == "map":
            raise FlowError("map mismatch")
        return False

    monkeypatch.setattr(h, "_motion", motion)
    if fault in ("", "reverse", "script"):
        h._same_opponent(*(b, a) if fault == "reverse" else (a, b))
    else:
        with pytest.raises(FlowError):
            h._same_opponent(a, b, active=fault == "active")


@pytest.mark.parametrize("fault", [
    "", "suffix", "label", "strong", "different", "duplicate", "weak", "clock", "old", "shape",
    "repeat", "phase", "version", "absent", "contradiction", "unknown", "wrong_count", "more",
])
def test_scout_clock_corroboration_never_extends_window(monkeypatch, fault):
    from autococ import images
    from autococ.ocr import OCRText
    f = frame("weak", 107., 13)
    hud = f.observations["battle"]
    hud.pop("countdown_evidence")
    hud.pop("countdown_seconds")
    label = dict(text="开战倒计时", bbox=[582, 9, 681, 39], confidence=.999)
    line = dict(text="13秒", bbox=[605, 34, 685, 79], confidence=.895)
    f.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720],
                          ocr=[label, line])
    image = np.zeros((1440, 2560, 3), np.uint8)
    for i in range(3 if fault != "wrong_count" else 2):
        image[86:141, 1220+i*31:1245+i*31] = 255
    monkeypatch.setattr(images, "read_frame", lambda path: image)
    if fault == "suffix":
        line.update(text="秒", confidence=.998)
    elif fault == "label":
        label["text"] = "战斗结束"
    elif fault == "strong":
        line["confidence"] = .96
    elif fault == "different":
        line["text"] = "12秒"
    elif fault == "duplicate":
        f.observations["ocr"].append(dict(line))
    elif fault == "clock":
        f.observations["observed_at_monotonic"] = 112.
    elif fault == "old":
        f.observations["observed_at_monotonic"] = 99.
    elif fault == "shape":
        f.observations["source_resolution"] = [1280, 720]
    elif fault == "repeat":
        f.observations["repeated_pixels"] = True
    elif fault == "phase":
        hud["phase"] = "active"
    elif fault == "unknown":
        line["text"] = "?"
    elif fault == "more":
        hud["countdown_seconds"] = 16
    events = []
    reads = iter([[OCRText("13秒", .95 if fault == "weak" else .99)],
                  [] if fault == "absent" else [OCRText("14秒" if fault == "contradiction" else "13秒", .99)]])
    session = SimpleNamespace(recognizer=SimpleNamespace(
        provider=SimpleNamespace(recognize_line_image=lambda v: next(reads))),
        client_version="other" if fault == "version" else "19.32.21",
        event=lambda name, **kw: events.append(name))
    window = h.Window(119.5, 114.5, 100., 20)
    saved = deepcopy(hud)
    h._verify_scout_clock(session, f, window)
    if fault in ("", "suffix"):
        assert h._remaining_seconds(f) == 13 and events == ["hybrid_scout_clock_verified"]
        monkeypatch.setattr(h.time, "monotonic", lambda: 110.)
        window.tighten(f)
        assert (window.expires, window.deadline) == (119.5, 114.5)
    else:
        assert hud == saved and not events


@pytest.mark.parametrize("fault", ["", "label", "missing", "other", "geometry", "drift", "moved", "gap",
                                   "count", "digits", "single", "first", "gray", "white", "weak", "epoch"])
def test_missing_timer_box_needs_three_matching_current_reads(monkeypatch, fault):
    from autococ import images
    from autococ.ocr import OCRText
    f = frame("clock", 107., 13)
    hud = f.observations["battle"]
    hud.pop("countdown_evidence")
    hud.pop("countdown_seconds")
    label = dict(text="开战倒计时", bbox=[582, 12, 681, 39], confidence=.98 if fault == "label" else .999)
    f.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720], ocr=[label])
    if fault == "missing":
        f.observations["ocr"] = []
    if fault == "other":
        f.observations["ocr"].append(dict(label, text="12秒"))
    if fault == "geometry":
        label["bbox"][0] = 540
    if fault == "epoch":
        f.observations["observed_at_monotonic"] = 98.
    image = np.zeros((1440, 2560, 3), np.uint8)
    for i in range(2 if fault == "count" else 3):
        x = (1196 if fault == "moved" else 1230) + i*(38 if fault == "gap" else 26)
        image[87:137, x:x+20] = 255
    monkeypatch.setattr(images, "read_frame", lambda path: image)
    events, reads = [], []
    def recognize(view):
        name = ("first", "gray", "white")[len(reads)]
        reads.append(view.ndim)
        text = {"digits": "13", "single": "9秒", name: "12秒"}.get(fault, "13秒")
        return [OCRText(text, .96 if fault == "weak" and name == "gray" else .99)]
    session = SimpleNamespace(recognizer=SimpleNamespace(provider=SimpleNamespace(recognize_line_image=recognize)),
                              client_version="19.32.21", event=lambda name, **kw: events.append(kw))
    window = h.Window(118.5 if fault == "drift" else 119.5, 114.5, 100., 20)
    before = deepcopy(hud)
    h._verify_scout_clock(session, f, window)
    if fault:
        assert hud == before and not events
    else:
        assert reads == [3, 2, 2] and events == [dict(frame=str(f.screenshot_path), seconds=13, scores=[.99]*3)]
        assert h._remaining_seconds(f) == 13
        assert hud["countdown_evidence"]["timer"]["source"] == "triple_scout_clock"
        monkeypatch.setattr(h.time, "monotonic", lambda: 110.)
        window.tighten(f)
        assert (window.expires, window.deadline) == (119.5, 114.5)


class Ticket:
    ready = 102.
    delay = 0.
    cancelled = False
    requests = 0
    answer = {"entry": ["B", "A"], "threat": ["Z1"], "reason": "chain"}

    def start_battle(self, **kwargs):
        assert self.requests == 0 and kwargs["image_path"] == Path("second.png")
        assert set(kwargs["directions"]) == {"A", "B"}
        assert kwargs["deadline"] == 115.
        self.requests += 1
        return self

    def done(self):
        return h.time.monotonic() >= self.ready

    def result(self):
        assert self.done() and not self.cancelled
        h.time.sleep(self.delay)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def cancel(self):
        self.cancelled = True


LINE = [[320-8*i, 170+6*i] for i in range(10)]


class Session:
    task_deadline = deadline = 500.
    action_count = 0
    stopped = False
    fault = None
    override = None
    selected = None

    def __init__(self):
        self.ticket = Ticket()
        self.previous = frame("first", 92., 28)
        self.scout = self.last_snapshot = frame("second", 96., 24)
        self.native = self
        self.recognizer = SimpleNamespace(battle_observer=SimpleNamespace(remember=lambda f: None))
        self.config = SimpleNamespace(battle=SimpleNamespace(deploy_timeout_sec=180))
        self.labels, self.placements, self.selections = [], [], []
        self.remaining = dict(h.ROSTER)

    def check_deadline(self):
        if self.stopped:
            raise StopRequested
        if h.time.monotonic() >= self.task_deadline:
            raise FlowError("deadline")

    def _validate_snapshot(self, f):
        assert f is self.last_snapshot
        self.check_deadline()

    def event(self, *args, **kwargs):
        pass

    def zoom_out(self):
        assert self.ticket.requests == 1 and not self.ticket.cancelled
        h.time.sleep(1)

    def tap(self, f, point, *, reason):
        if self.fault == "device_delay" and reason.startswith("Place"):
            h.time.sleep(20)
        self._validate_snapshot(f)
        if point[1] > 570:
            self.selected = h.ROSTER[(point[0]-135)//95][0]
            self.selections.append(self.selected)
            return
        assert self.ticket.cancelled
        self.placements.append(point)
        if self.fault == "input":
            raise FlowError("uncertain input")
        if self.fault != "stuck":
            self.remaining[self.selected] -= 1
        if self.fault == "stop":
            self.stopped = True

    def observe(self, label):
        self.labels.append(label)
        now = h.time.monotonic()
        active = bool(self.placements)
        f = frame(str(len(self.labels)), now, 150 if active else int(120-now), active)
        for slot in f.observations["battle"]["slots"]:
            slot["count"] = self.remaining[slot["unit_id"]]
        if self.override:
            self.override(label, f)
        h.time.sleep(1.5)
        self.last_snapshot = f
        return f

    def run(self):
        return h.deploy_hybrid(self, self.scout, self.previous, screened_at=100., client=self.ticket)


def stack(f, card):
    return next(c["count"] for c in f.observations["battle"]["slots"] if c["unit_id"] == card["unit_id"])


@pytest.fixture
def game(monkeypatch):
    monkeypatch.setattr(h, "time", Clock())
    monkeypatch.setattr(h, "_clear_view", lambda f: f)
    monkeypatch.setattr(h, "_motion", lambda *a, **kw: True)
    monkeypatch.setattr(h, "line_options", lambda f: {"A": deepcopy(LINE)})
    monkeypatch.setattr(h, "native_options", lambda image, path: {})
    monkeypatch.setattr(h, "validate_ground", lambda *a: None)
    monkeypatch.setattr(h, "flank_state", lambda *a: "cleared")
    monkeypatch.setattr(h, "selected_card_bbox", lambda p, b: b)
    monkeypatch.setattr(h, "_verified_line_card_reading", lambda s, f, c: {
        "frame": str(f.screenshot_path), "slot_bbox": c["bbox"], "count": stack(f, c),
        "portrait_score": .99, "confidence": .99})
    monkeypatch.setattr(h, "_remaining", lambda f, c, **k: stack(f, c))
    return Session()


def metrics(game):
    receipt = game.run().observations["deployment"]
    return dict(strategy="edrag_hybrid", rounds_completed=1, returned_home=True, inventory_reconciled=True,
                victory=False, stars=0, search_cost_gold=h.PRICE, deployment=receipt)


@pytest.mark.parametrize("ready", [100., 102., 107.])
def test_parallel_preparation_and_exact_batches(game, ready):
    game.ticket.ready = ready
    result = metrics(game)
    d = result["deployment"]
    assert ("hybrid-refresh" in game.labels) == (ready == 107.)
    assert d["direction"] == "A" and d["funnel"] == "both_observed"
    assert game.labels.count("hybrid-flanks") == 2
    assert game.selections == [unit for unit, _ in h.ROSTER]
    assert game.placements[:10] == [LINE[0], LINE[-1], *LINE[1:9]]
    assert len(game.placements) == 17 and not any(game.remaining.values())
    assert game.ticket.cancelled and game.ticket.requests == 1
    assert [a["after_count"] for a in d["actions"]] == [9, 8, 0, 0, 0, 0]
    assert h.verified_hybrid_battle(result)
    assert not single_round.verified_battle(result)


def test_audit_fail_closed(game):
    result = metrics(game)
    for field, value in (("stars", False), ("rounds_completed", True), ("victory", True),
                         ("returned_home", False), ("inventory_reconciled", False),
                         ("search_cost_gold", 3600), ("strategy", "single_edge")):
        assert not h.verified_hybrid_battle({**result, field: value}, max_searches=1)
    for key, value in (("card_bbox", [90, 595, 180, 710]), ("source", "event"), ("after_count", 7),
                       ("consumed", True), ("issued_points", [LINE[0]]), ("attempted_placements", 2),
                       ("before_frame", result["deployment"]["actions"][0]["after_frame"])):
        broken = deepcopy(result)
        broken["deployment"]["actions"][1][key] = value
        assert not h.verified_hybrid_battle(broken)
    for key, value in (("actions", [result["deployment"]["actions"][0]]*6), ("line", [LINE[0]]*10),
                       ("completed", False), ("attempted_placements", 18), ("evidence", []),
                       ("advice", {"entry": ["B"]}), ("flank_observations", []), ("decision_sec", 25)):
        d = {**result["deployment"], key: value}
        assert not h.verified_hybrid_battle({**result, "deployment": d})


@pytest.mark.parametrize("state", ["unknown", "present", "one"])
def test_incomplete_flanks_use_only_approved_middle(game, monkeypatch, state):
    monkeypatch.setattr(h, "flank_state", lambda a, b, box:
                        ("cleared" if box[0] > 330 else "present") if state == "one" else state)
    result = metrics(game)
    assert result["deployment"]["funnel"] == "timeout" and h.verified_hybrid_battle(result)
    assert game.placements[2:10] == LINE[1:9]


@pytest.mark.parametrize("answer", [None, {}, FlowError("offline"), {"entry": ["A"]},
    {"entry": ["C"], "threat": [], "reason": "chain"},
    {"entry": [], "threat": [], "reason": "skip"},
    {"entry": ["A", "A"], "threat": [], "reason": "core"},
    {"entry": ["A"], "threat": ["Z9"], "reason": "chain"},
    {"entry": ["A"], "threat": [], "reason": "skip"}])
def test_no_input_on_bad_advice(game, answer):
    game.ticket.answer = answer
    with pytest.raises(DeploymentError):
        game.run()
    assert not game.placements and not game.selections and game.ticket.cancelled


@pytest.mark.parametrize("fault", ["input", "stuck", "stop", "device_delay"])
def test_no_replay_even_if_input_uncertain(game, fault):
    game.fault = fault
    with pytest.raises(StopRequested if fault == "stop" else DeploymentError):
        game.run()
    assert game.placements == ([] if fault == "device_delay" else [LINE[0]])
    assert game.ticket.cancelled and game.task_deadline == 500.


@pytest.mark.parametrize("fault", ["changed", "tight", "active", "duplicate", "lost_border", "no_line",
                                    "late", "stop", "same_timer", "no_timer", "old", "wrong_army"])
def test_stop_before_opening(game, monkeypatch, fault):
    def interfere(label, f):
        if fault == "changed":
            f.observations["resources"]["gold"] += 1
        if fault == "tight":
            f.observations["battle"]["countdown_seconds"] = 4
        if fault == "active":
            f.observations["battle"]["phase"] = "active"
        if fault == "duplicate":
            f.observations["frame_id"] = "first"
        if fault == "stop":
            game.stopped = True
    game.override = interfere
    if fault == "late":
        game.ticket.ready = 200
    if fault == "lost_border":
        monkeypatch.setattr(h, "selected_card_bbox", lambda *a: None)
    if fault == "no_line":
        monkeypatch.setattr(h, "line_options", lambda f: {"A": [LINE[0]] * 10})
    if fault == "same_timer":
        game.previous.observations["battle"]["countdown_seconds"] = 24
    if fault == "no_timer":
        del game.previous.observations["battle"]["countdown_evidence"]
    if fault == "old":
        game.task_deadline = 349
    if fault == "wrong_army":
        game.scout.observations["expected_army_manifest"]["complete"] = False
    with pytest.raises(StopRequested if fault == "stop" else DeploymentError):
        game.run()
    assert not game.placements
    if fault in {"same_timer", "no_timer", "old", "wrong_army"}:
        assert not game.ticket.requests
    else:
        assert game.ticket.cancelled


def test_changing_ground_on_timeout(game, monkeypatch):
    monkeypatch.setattr(h, "flank_state", lambda *a: "unknown")
    def veto(image, points):
        if len(points) == 8:
            raise FlowError("blocked")
    monkeypatch.setattr(h, "validate_ground", veto)
    with pytest.raises(DeploymentError, match="blocked"):
        game.run()
    assert len(game.placements) == 2


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 5])
def test_obscured_grass_checks_the_same_points_once(game, monkeypatch, batch):
    _, _, _, indices = h.BATCHES[batch]
    points = [LINE[i] for i in indices]
    checked = []
    def validate(image, planned):
        if planned != points or len(game.placements) != sum(len(b[3]) for b in h.BATCHES[:batch]):
            return
        checked.append(image.screenshot_path)
        if len(checked) == 1:
            raise h.ObscuredGrass("obscured")
    monkeypatch.setattr(h, "validate_ground", validate)
    result = metrics(game)
    assert h.verified_hybrid_battle(result) and len(game.placements) == 17
    assert len(set(checked)) == 2 and game.labels.count("hybrid-ground-reread") == 1
    assert result["deployment"]["actions"][batch]["before_frame"] == str(checked[-1])


@pytest.mark.parametrize("fault", ["", "blocked", "time", "clock", "card", "input", "uncertain",
                                   "same", "identity", "stale", "frame"])
def test_recheck_at_funnel_timeout_never_extends_original_deadline(game, monkeypatch, fault):
    monkeypatch.setattr(h, "flank_state", lambda *a: "unknown")
    attempts = []
    def validate(image, points):
        if len(points) == 8:
            attempts.append(points)
            if len(attempts) == 1 or fault == "blocked":
                raise h.ObscuredGrass("obscured")
    def change(label, f):
        if label != "hybrid-ground-reread":
            return
        if fault == "time":
            h.time.sleep(10)
        if fault == "clock":
            f.observations["battle"]["countdown_seconds"] = 151
        if fault == "card":
            f.observations["battle"]["slots"][0]["count"] = 7
        if fault == "input":
            game.action_count += 1
        if fault == "uncertain":
            game._uncertain_input = True
        if fault == "same":
            f.observations["repeated_pixels"] = True
        if fault == "identity":
            monkeypatch.setattr(combat, "_candidate_identity",
                                lambda frame: ((), ("other" if frame is f else "original",)))
            monkeypatch.setattr(h, "_same_name_pixels", lambda *args: False)
        if fault == "stale":
            f.observations["observed_at_monotonic"] -= 20
        if fault == "frame":
            f.observations["frame_id"] = "first"
    game.override = change
    monkeypatch.setattr(h, "validate_ground", validate)
    if fault:
        with pytest.raises(DeploymentError):
            game.run()
        assert game.placements == [LINE[0], LINE[-1]]
    else:
        result = metrics(game)
        assert h.verified_hybrid_battle(result) and result["deployment"]["funnel"] == "timeout"
        assert attempts == [LINE[1:9], LINE[1:9]]
    assert game.labels.count("hybrid-ground-reread") == 1 and game.ticket.requests == 1


@pytest.mark.parametrize("fault", ["", "input", "uncertain", "missing", "expired", "unrelated", "ridge"])
def test_reuse_only_after_two_acknowledged_wizards(game, monkeypatch, fault):
    original = game.tap
    game._input_attempt_generation = 0
    def tap(f, point, *, reason):
        original(f, point, reason=reason)
        game.action_count += 1
        game._input_attempt_generation += 1
        if reason == "Select hybrid archer":
            if fault == "input":
                game._input_attempt_generation += 1
            if fault == "uncertain":
                game._uncertain_input = True
            if fault == "missing":
                game.action_count -= 1
    game.tap = tap
    def validate(image, points):
        if len(game.placements) == 15 or fault == "unrelated" and len(game.placements) == 13:
            if fault == "ridge" and game.labels[-1] == "hybrid-ground-reread":
                raise FlowError("ridge")
            raise h.ObscuredGrass("busy")
    calls = []
    def verify(frames, points, direction, *, boundary):
        assert boundary.scene == "enemy_village"
        calls.append(points)
        if fault == "expired":
            h.time.sleep(12)
        return dict(frames=[str(f.screenshot_path) for f in frames], points=points)
    monkeypatch.setattr(h, "validate_ground", validate)
    monkeypatch.setattr(h, "verify_support_ground", verify)
    if fault:
        with pytest.raises(DeploymentError):
            game.run()
        assert len(game.placements) == (13 if fault == "unrelated" else 15)
        assert len(calls) == int(fault == "expired")
    else:
        result = metrics(game)
        d = result["deployment"]
        assert h.verified_hybrid_battle(result) and len(game.placements) == 17
        assert calls == [game.placements[-4:-2]] == [game.placements[-2:]]
        assert d["support_ground"]["frames"] == d["evidence"][-5:-1]
    assert game.ticket.requests == 1 and game.labels.count("hybrid-ground-reread") <= 1


@pytest.mark.parametrize("fault", ["", "mirrored", "clock", "stale", "static", "blocked", "anchor",
                                   "grass", "ridge", "shift", "weak", "repeated", "unverified", "original"])
def test_support_pair_requires_movement_and_a_stationary_grass_strip(monkeypatch, fault):
    from autococ import support_ground as sg
    side = "B" if fault == "mirrored" else "A"
    sign = 1 if side == "B" else -1
    points = [[260, 420], [284, 438]] if sign == 1 else [LINE[3], LINE[6]]
    frames = [frame(f"pair{i}", 2.*i, 150-2*i, True) for i in range(4)]
    ground = np.full((720, 1280, 3), [50, 165, 90], np.uint8)
    images = [ground.copy() for _ in frames]
    for x, y in points:
        for i, color in enumerate(([200, 100, 50], [120, 90, 110], [180, 60, 160]), 1):
            images[i][y-3:y+4, x-3:x+4] = color
    x, y = points[0]
    if fault == "clock":
        frames[-1].observations["battle"]["countdown_seconds"] -= 5
    if fault == "stale":
        frames[0].observations["observed_at_monotonic"] -= 10
    if fault == "static":
        images[-1] = images[-2]
    if fault == "blocked":
        images[-1][y-4:y+5, x-4:x+5] = 0
    if fault == "anchor":
        images[-1][y+sign*22-4:y+sign*22+5, x-21:x-12] = (80, 195, 110)
    if fault == "grass":
        images[2][y+sign*13-4:y+sign*13+5, x-14:x-5] = 0
    if fault == "ridge":
        front = np.full(720, 600)
        front[y] = x+13
        monkeypatch.setattr(maps, "_western_line_frontier", lambda r: front)
    if fault == "repeated":
        frames[2].observations["repeated_pixels"] = True
    if fault == "unverified":
        frames[1].observations["battle"]["countdown_evidence"]["confidence"] = .7
    if fault == "original":
        images[0][y-4:y+5, x-4:x+5] = 0
    movement = dict(matched_points=100, inliers=94 if fault == "weak" else 98, stationary=True,
                    affine=[[1, 0, 2 if fault == "shift" else 0], [0, 1, 0]])
    monkeypatch.setattr(sg, "measure_camera_motion", lambda *a, **kw: movement)
    monkeypatch.setattr(sg, "image_at", dict(zip([f.screenshot_path for f in frames], images)).__getitem__)
    if fault in ("", "mirrored"):
        proof = sg.verify_support_ground(frames, points, side)
        assert proof["points"] == points and proof["offsets"] == [[0, 0]]*4
    else:
        with pytest.raises(FlowError):
            sg.verify_support_ground(frames, points, side)


@pytest.mark.parametrize("fault", ["", "upper", "stale", "moved", "same", "weak", "not_scout",
                                   "disjoint", "static", "inside", "edge", "cross", "area", "blocked",
                                   "no_reference", "ridge", "both"])
def test_single_obstruction_needs_stationary_prebattle_terrain(monkeypatch, fault):
    from autococ import support_ground as sg
    side = "A" if fault == "upper" else "B"
    sign = -1 if side == "A" else 1
    points = [LINE[3], LINE[6]] if side == "A" else [[280, 447], [303, 464]]
    frames = [frame(f"four{i}", 2.*i+10, 150-2*i, True) for i in range(4)]
    edge = frame("edge", 1, 10)
    ground = np.full((720, 1280, 3), [50, 165, 90], np.uint8)
    x, y = points[1]
    # A permanent feature crosses the diagonal but neither orthogonal strip.
    ground[y+sign*16-3:y+sign*16+4, x-15:x-8] = 0
    images = [ground.copy() for _ in range(5)]
    for i, color in enumerate(([200, 100, 50], [120, 90, 110], [180, 60, 160]), 2):
        images[i][y-3:y+4, x-3:x+4] = color
    if fault == "stale":
        edge.observations["observed_at_monotonic"] = 15.
    if fault == "same":
        edge.observations["repeated_pixels"] = True
    if fault == "weak":
        edge = frame("edge", 1, 10, True)
    if fault == "not_scout":
        edge.observations["battle"]["phase"] = "active"
    if fault in ("disjoint", "both"):
        a, b = points[0]
        images[-2][b-4:b+5, a-4:a+5] = 0
        if fault == "both":
            images[-1][b-4:b+5, a-4:a+5] = 0
    if fault == "static":
        images[-1] = images[-2]
    if fault == "inside":
        images[1][y-4:y+5, x-4:x+5] = 0
    if fault == "edge":
        images[0][y-4:y+5, x-4:x+5] = 0
    if fault == "cross":
        images[3][y-4:y+5, x-24:x-16] = 0
    if fault == "area":
        images[3][y+6:y+33, x-33:x-6] = [80, 175, 100]
    if fault == "blocked":
        images[-1][y-4:y+5, x-4:x+5] = 0
    if fault == "ridge":
        front = np.full(720, 600)
        front[y] = x+13
        monkeypatch.setattr(maps, "_western_line_frontier", lambda r: front)
    def motion(first, other, **kwargs):
        dx = int(fault == "moved" and other == edge.screenshot_path)
        return dict(matched_points=100, inliers=98, stationary=True, affine=[[1, 0, dx], [0, 1, 0]])
    monkeypatch.setattr(sg, "measure_camera_motion", motion)
    paths = [f.screenshot_path for f in [edge, *frames]]
    monkeypatch.setattr(sg, "image_at", dict(zip(paths, images)).__getitem__)
    if fault in ("", "upper"):
        proof = sg.verify_support_ground(frames, points, side, boundary=edge)
        assert proof["boundary"] == str(edge.screenshot_path)
        assert proof["obscured"] == points[1] and proof["points"] == points
    else:
        with pytest.raises(FlowError):
            sg.verify_support_ground(frames, points, side, boundary=None if fault == "no_reference" else edge)


@pytest.mark.parametrize("case", ["ok", "upper", "drift", "still", "missing", "visible", "exterior",
                                  "shifted", "grass", "static", "reappears", "both", "ridge", "late"])
def test_support_when_camera_returns_needs_original_pixels_and_moving_cover(monkeypatch, case):
    from autococ import support_ground as sg
    side = "A" if case == "upper" else "B"
    sign = -1 if side == "A" else 1
    points = [[265, 236], [289, 218]] if side == "A" else [[265, 420], [289, 438]]
    edge = frame("edge", 1, 10)
    frames = [frame(f"return{i}", 10.+i*4, 154-i*4, True) for i in range(4)]
    if case == "late":
        frames[-1] = frame("late", 25., 139, True)
    shifts = [(0, 0), (0, 0), (1, 1), (1, -1), (0, 0)]
    if case == "drift":
        shifts[-1] = (1, 0)
    if case == "still":
        shifts[2] = (0, 0)
    ground = np.full((720, 1280, 3), [50, 165, 90], np.uint8)
    images = [ground.copy() for _ in shifts]
    a, b = points[0]
    x, y = points[1]
    # The wizard covers the horizontal strip but not the exterior diagonal.
    images[2][y-2:y+3, x-13:x-7] = 0
    for i, color in enumerate(([200, 100, 50], [120, 90, 110], [180, 60, 160]), 2):
        images[i][y-3:y+4, x-3:x+4] = color
    if case == "missing":
        images[3][y-3:y+4, x-3:x+4] = ground[y-3:y+4, x-3:x+4]
    if case == "visible":
        images[-1][b, a] += 1
    if case == "exterior":
        images[-1][y-4:y+5, x-29:x-20] += 1
    if case == "shifted":
        images[3][y-32:y+33, x-32:x-6] = [80, 175, 100]
    if case == "grass":
        images[3][y+sign*23-4:y+sign*23+5, x-21:x-10] = 0
    if case == "static":
        images[4] = images[3].copy()
    if case == "reappears":
        images[4] = images[2].copy()
    if case == "both":
        images[4][b-3:b+4, a-3:a+4] = 0
    if case == "ridge":
        front = np.full(720, 600)
        front[y] = x+13
        monkeypatch.setattr(maps, "_western_line_frontier", lambda r: front)
    paths = [f.screenshot_path for f in [edge, *frames]]
    motion = dict(zip(paths, shifts))
    monkeypatch.setattr(sg, "_offset", lambda first, other, points: motion[other])
    registered = {p: np.roll(image, (dy, dx), axis=(0, 1))
                  for p, image, (dx, dy) in zip(paths, images, shifts)}
    monkeypatch.setattr(sg, "image_at", registered.__getitem__)
    if case in ("ok", "upper"):
        proof = sg.verify_support_ground(frames, points, side, boundary=edge)
        assert proof["camera_returned"] is True and proof["points"] == points
        assert proof["obscured"] == points[1] and proof["offsets"][-1] == [0, 0]
    else:
        with pytest.raises(FlowError):
            sg.verify_support_ground(frames, points, side, boundary=edge)


@pytest.mark.parametrize("fault", ["", "A", "ridge", "clock", "stale", "static", "edge", "spent",
                                   "both", "blocked", "exterior", "moved", "repeat", "flat", "no_change"])
def test_wizard_requires_clear_history_and_registered_grass(monkeypatch, fault):
    from autococ import support_ground as sg
    side = "A" if fault == "A" else "B"
    points = [LINE[3], LINE[6]] if side == "A" else [[240, 390], [263, 407]]
    edge = frame("edge", 1, 9)
    frames = [frame(f"wiz{i}", 30.+i*4, 148-i*4, True) for i in range(3)]
    base = np.full((720, 1280, 3), [50, 165, 90], np.uint8)
    images = [base.copy() for _ in range(4)]
    for x, y in points:
        for im in images[1:]:
            im[y-4:y+5, x-4:x+5] = [35, 230, 145]
    x, y = points[0]
    for i, im in enumerate(images[2:]):
        im[y-4:y+5, x-4:x+5] = [115, 140, 75]
        im[y-2:y+2, x-2:x+3] = [210, 60+i*45, 140]
    if fault == "ridge":
        front = np.full(720, 600)
        front[y] = x+13
        monkeypatch.setattr(maps, "_western_line_frontier", lambda r: front)
    if fault == "clock":
        frames[-1].observations["battle"]["countdown_seconds"] += 6
    if fault == "stale":
        frames[0].observations["observed_at_monotonic"] -= 8
    if fault == "repeat":
        frames[-1].observations["repeated_pixels"] = True
    if fault == "static":
        images[-1] = images[-2]
    if fault == "flat":
        images[-1][y-4:y+5, x-4:x+5] = [100, 140, 75]
    if fault == "no_change":
        images[1] = base
    if fault in ("edge", "spent", "blocked"):
        images[{"edge": 0, "spent": 1, "blocked": 3}[fault]][y-4:y+5, x-4:x+5] = 0
    if fault == "both":
        a, b = points[1]
        images[2][b-4:b+5, a-4:a+5] = 0
    if fault == "exterior":
        images[3][y+5:y+32, x-32:x-6] = [75, 195, 130]
    paths = [f.screenshot_path for f in [edge, *frames]]
    monkeypatch.setattr(sg, "image_at", dict(zip(paths, images)).__getitem__)
    monkeypatch.setattr(sg, "measure_camera_motion", lambda *a, **kw: dict(
        matched_points=100, inliers=99, stationary=True, affine=[[1, 0, 2 if fault == "moved" else 0], [0, 1, 0]]))
    if fault in ("", "A"):
        proof = sg.verify_wizard_ground(frames, points, side, boundary=edge)
        assert proof["obscured"] == points[0] and proof["frames"] == list(map(str, paths[1:]))
    else:
        with pytest.raises(FlowError):
            sg.verify_wizard_ground(frames, points, side, boundary=edge)


@pytest.mark.parametrize("fault", ["", "expired", "uncertain", "extra", "wrong_sweep"])
def test_wizard_reuses_confirmed_sweep_only_within_original_deadline(game, monkeypatch, fault):
    tap = game.tap
    game._input_attempt_generation = 0
    def counted(f, point, *, reason):
        tap(f, point, reason=reason)
        game.action_count += 1
        game._input_attempt_generation += 1
        if reason == "Select hybrid wizard":
            if fault == "extra":
                game._input_attempt_generation += 1
            if fault == "uncertain":
                game._uncertain_input = True
    def obstructed(image, points):
        if len(game.placements) == 13:
            raise h.ObscuredGrass("busy")
    def verify(frames, points, direction, *, boundary):
        assert len(frames) == 3 and points == [game.placements[4], game.placements[7]]
        if fault == "expired":
            h.time.sleep(12)
        return dict(frames=[str(f.screenshot_path) for f in frames], points=points)
    if fault == "wrong_sweep":
        original = h._Attack.recheck_ground
        def changed(self, *args):
            self.receipt["actions"][2]["issued_points"][2] = [20, 33]
            original(self, *args)
        monkeypatch.setattr(h._Attack, "recheck_ground", changed)
    monkeypatch.setattr(h, "validate_ground", obstructed)
    monkeypatch.setattr(h, "verify_wizard_ground", verify)
    game.tap = counted
    if fault:
        with pytest.raises(DeploymentError):
            game.run()
        assert len(game.placements) == 13
    else:
        result = metrics(game)
        assert h.verified_hybrid_battle(result) and len(game.placements) == 17
        assert result["deployment"]["wizard_ground"]["points"] == game.placements[13:15]
    assert game.ticket.requests == 1


@pytest.mark.parametrize("number", [5, 6])
@pytest.mark.parametrize("fault", ["", "missing", "shifted", "interleaved", "event", "lost", "extra", "batch"])
def test_completed_pair_is_recomputed_from_the_four_images(game, monkeypatch, tmp_path, fault, number):
    from autococ import ground_review as g
    from autococ.scout_review import Refused
    d = metrics(game)["deployment"]
    w, a = d["actions"][number-2:number]
    paths = [w["before_frame"], w["after_frame"], "selected.png", a["before_frame"]]
    d["evidence"].insert(d["evidence"].index(paths[-1]), paths[2])
    key = "wizard_ground" if number == 5 else "support_ground"
    count = 3 if number == 5 else 4
    proof = dict(frames=paths[-count:], points=a["points"], offsets=[[0, 0]]*count)
    d[key] = deepcopy(proof)
    events = []
    def shot(path):
        events.append(dict(kind="observation", frame=path))
    def tap(path, point):
        events.extend([dict(kind="tap", frame=path, point=point), dict(kind="input_returned")])
    shot(paths[0])
    for p in w["points"]:
        tap(paths[0], p)
    shot(paths[1])
    cards = frame("z", 1, 10).observations["battle"]["slots"]
    tap(paths[1], cards[number-3]["point"])
    shot(paths[2])
    events.append(dict(kind="hybrid_ground_reread", batch=4 if fault == "batch" else number, frame=paths[2]))
    shot(paths[3])
    if fault != "missing":
        events.append(dict(kind="hybrid_"+key+"_verified", **deepcopy(proof)))
    if fault == "event":
        events[-1]["offsets"] = []
    if fault == "interleaved":
        shot("extra.png")
    if fault == "extra":
        events.append(dict(kind="input_returned"))
    for p in a["points"]:
        tap(paths[3], p)
    shot(a["after_frame"])
    if fault == "shifted":
        events[-3]["point"] = [100, 100]
    if fault == "lost":
        del d[key]
    monkeypatch.setattr(g.Evidence, "scout", lambda self, p: game.scout)
    def snapshot(self, p, scene):
        shot = frame(Path(p).stem, 1, 100, True)
        self.views[p]["observations"] = shot.observations
        return shot
    monkeypatch.setattr(g.Evidence, "snapshot", snapshot)
    monkeypatch.setattr(g, "ScreenshotRecognizer", lambda *args: game.recognizer)
    monkeypatch.setattr(h, "_same_opponent", lambda *a, **k: None)
    monkeypatch.setattr(h, "_confirm_card", lambda *a, **k: None)
    monkeypatch.setattr(h, "image_at", lambda p: p)
    monkeypatch.setattr(g, "_obscured", lambda *a: None)
    monkeypatch.setattr(h, "verify_"+key, lambda frames, pts, side, **kw: dict(
        frames=[str(f.screenshot_path) for f in frames], points=pts, offsets=[[0, 0]]*len(frames)))
    if fault:
        with pytest.raises(Refused):
            g.check_support(tmp_path, "run", d, events)
    else:
        g.check_support(tmp_path, "run", d, events)
        assert not any("observations" in e for e in events)


def test_ridge_veto_takes_precedence_over_earlier_grass_occlusion(monkeypatch):
    frontier = np.full(720, 500)
    monkeypatch.setattr(maps, "_western_line_frontier", lambda ridge: frontier)
    image = np.zeros((720, 1280, 3), np.uint8)
    with pytest.raises(h.ObscuredGrass):
        h.validate_ground(image, LINE)
    frontier[LINE[-1][1]] = LINE[-1][0] + 13
    with pytest.raises(FlowError) as error:
        h.validate_ground(image, LINE)
    assert not isinstance(error.value, h.ObscuredGrass)


def test_windows_and_deadline_boundary(game):
    window = h.Window.start(game.previous, game.scout, 100., 500.)
    assert window.deadline == 115.
    h.time.now = 102.
    window.tighten(frame("short", 101., 15))
    assert window.deadline == 111.
    h.time.now = 104.
    window.tighten(frame("longer", 103., 14))
    assert window.deadline == 111.
    h.time.now = 111. - .001
    assert h._advice(game.ticket, 111.) == game.ticket.answer
    game.ticket.delay = .001
    with pytest.raises(FlowError):
        h._advice(game.ticket, 111.)
    for now in (111., 111.001):
        h.time.now = now
        with pytest.raises(FlowError):
            h._advice(game.ticket, 111.)


def test_short_budget_and_new_scout(game):
    h.time.now = 115.
    with pytest.raises(DeploymentError):
        game.run()
    assert game.ticket.requests == 0
    h.time.now = 100.
    game.previous.observations["resources"]["elixir"] -= 1
    with pytest.raises(DeploymentError):
        game.run()
    assert game.ticket.requests == 0


def test_map_sweep_requires_connected_ground():
    image = np.full((720, 1280, 3), (62, 160, 121), np.uint8)
    assert not maps.line_options(image)
    cv2.line(image, (380, 150), (220, 270), (40, 75, 190), 2)
    line = maps.line_options(image)["A"]
    assert h._valid_line("A", line)
    maps.validate_ground(image, line)
    image[182:242] = 0
    assert not maps.line_options(image)
    with pytest.raises(FlowError):
        maps.validate_ground(image, line)


@pytest.mark.parametrize("flank", ["A", "B"])
@pytest.mark.parametrize("fault", [
    "", "interrupted", "too_faint", "skin", "short", "interior", "different", "missing", "shape", "no_grass",
])
def test_native_sweep_uses_same_frame_and_both_ground_masks(monkeypatch, flank, fault):
    source = np.full((1440, 2560, 3), (62, 160, 121), np.uint8)
    start, x, sign = (180, 354, -1) if flank == "A" else (370, 236, 1)
    for j in range(42 if fault == "short" else 74):
        y, left = 2*(start+j), 2*round(x+sign*j/.75)
        if 32 <= j < 42 or fault == "too_faint":
            # The native stripe covers two pixels, but becomes greenish
            # when averaged with two grass pixels.
            source[y, left:left+(1 if fault == "interrupted" else 2)] = (80, 110, 163)
        else:
            source[y:y+2, left:left+2] = (40, 75, 190)
        if fault == "skin":
            source[y:y+2, left-90:left-25] = (130, 100, 85)
        if fault == "interior":
            source[y:y+2, left-48:left-46] = (40, 75, 190)
            source[y:y+2, left-135:left-85] = 0
    image = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
    if fault == "no_grass":
        get_grass = maps._grass
        monkeypatch.setattr(maps, "_grass", lambda im: (np.zeros(im.shape[:2], np.uint8)
                                                        if im is source else get_grass(im)))
    if fault == "different":
        source[200:204, 350:354] = 0
    if fault == "shape":
        source = source[:-1]
    monkeypatch.setattr(maps, "read_frame", lambda path: None if fault == "missing" else source)
    if fault in ("different", "missing", "shape"):
        with pytest.raises(FlowError):
            maps.native_options(image, Path("edge"))
        return
    if fault:
        assert not maps.native_options(image, Path("edge"))
    else:
        assert not maps.line_options(image)
        options = maps.native_options(image, Path("edge"))
        assert list(options) == [flank] and h._valid_line(flank, options[flank])
        maps.validate_ground(image, options[flank])


def test_native_fallback_keeps_the_order_and_original_inputs(game, monkeypatch):
    calls = []
    def native(image, path):
        calls.append((image, path))
        return {"A": deepcopy(LINE)}
    monkeypatch.setattr(h, "native_options", native)
    assert h.boundary_options(None, None, ["B", "A"], h.BOUNDARY_SCAN) == {"A": LINE}
    assert not calls
    monkeypatch.setattr(h, "line_options", lambda image: {})
    assert h.boundary_options(None, None, ["A"], None) == {} and not calls
    with pytest.raises(FlowError):
        h.boundary_options(None, None, ["A"], "unknown")
    receipt = metrics(game)
    assert h.verified_hybrid_battle(receipt)
    deploy = receipt["deployment"]
    assert deploy["boundary_scan"] == h.BOUNDARY_SCAN and deploy["line"] == LINE
    assert len(calls) == 1 and str(calls[0][1]) in deploy["evidence"]
    assert game.ticket.requests == 1 and len(game.placements) == 17


def test_local_funnel_needs_target_loss_and_excludes_smoke():
    green = np.full((48, 48, 3), (62, 160, 121), np.uint8)
    target = np.random.default_rng(3).integers(0, 255, green.shape, dtype=np.uint8)
    box = [0, 0, 48, 48]
    assert maps.flank_state(target, green, box) == "cleared"
    assert maps.flank_state(target, target, box) == "present"
    assert maps.flank_state(target, np.full_like(target, 212), box) == "unknown"
    assert maps.flank_state(green, green, box) == "unknown"


@pytest.mark.parametrize("fault", ["none", "different", "weak", "zero", "strong", "conflict", "other",
                                    "unbound", "missing", "edge", "stale", "no_reader", "gray", "gray_conflict"])
def test_current_active_timer_pair_is_local_and_conservative(monkeypatch, fault):
    from autococ import images
    from autococ.ocr import OCRText
    f = frame("active", 104., 780, active=True)
    f.observations.update(source_resolution=[2560, 1440], baseline_resolution=[1280, 720])
    hud = f.observations["battle"]
    hud["countdown_evidence"]["confidence"] = .99 if fault == "strong" else .83
    if fault == "zero":
        hud["countdown_seconds"] = 0
    elif fault == "conflict":
        hud["countdown_seconds"] = 160
    elif fault == "missing":
        hud["countdown_seconds"] = None
    elif fault == "other":
        hud["phase"] = "scout"
    elif fault == "unbound":
        f.observations["source_resolution"] = [1280, 720]
    elif fault == "stale":
        f.observations["repeated_pixels"] = True
    old = deepcopy(hud)
    full = np.zeros((1440, 2560, 3), np.uint8)
    for x in [90, 140, 200, 260, 310]:
        full[86:140, 1060+x:1085+x] = 255
    if fault == "edge":
        full[86:140, 1060:1080] = 255
    monkeypatch.setattr(images, "read_frame", lambda p: full)
    events, views = [], []
    def read(view):
        views.append(view.ndim)
        if fault.startswith("gray"):
            if len(views) == 1:
                return [OCRText("unreadable", .93)]
            if fault == "gray_conflict" and len(views) == 3:
                return [OCRText("2分58秒", .99)]
        return [OCRText("2分59秒" if fault == "different" and view.ndim == 2 else "3分0秒",
                        .96 if fault == "weak" else .99)]
    provider = SimpleNamespace(recognize_line_image=read if fault != "no_reader" else None)
    current = SimpleNamespace(client_version="19.32.21", recognizer=SimpleNamespace(provider=provider),
                              event=lambda name, **kw: events.append(name))
    h._verify_active_clock(current, f)
    if fault in {"none", "missing", "gray"}:
        assert views == ([3, 2, 2] if fault == "gray" else [3, 2])
        assert events == ["hybrid_timer_verified"]
        assert hud["countdown_seconds"] == 180
        assert hud["countdown_evidence"]["source"] == "active_clock_pair"
    else:
        assert not events and hud == old


def test_missing_active_timer_can_prove_count_but_not_input(game):
    def missing(label, f):
        if label in ("hybrid-consumption", "hybrid-second-flank"):
            f.observations["battle"]["countdown_seconds"] = None
    game.override = missing
    with pytest.raises(DeploymentError, match="timer") as ex:
        game.run()
    assert ex.value.partial_receipt["actions"][0]["after_count"] == 9
    assert game.placements == [LINE[0]]


def test_active_timer_restored_before_next_batch(game):
    def missing(label, f):
        if label == "hybrid-consumption":
            f.observations["battle"]["countdown_seconds"] = None
    game.override = missing
    assert h.verified_hybrid_battle(metrics(game))
    assert game.labels.count("hybrid-support-check") == 3


@pytest.mark.parametrize("phase", ["selected", "consumption"])
def test_shifted_card_is_observed_again_without_repeating_input(game, monkeypatch, phase):
    shifted = False

    def motion(before, after, **kwargs):
        nonlocal shifted
        if not shifted and game.labels[-1] == "hybrid-" + phase:
            shifted = True
            raise h._TransientShift("shifted")
        return True

    monkeypatch.setattr(h, "_motion", motion)
    result = metrics(game)
    assert h.verified_hybrid_battle(result)
    assert game.labels.count("hybrid-" + phase + "-reread") == 1
    assert len(game.placements) == 17 and game.selections == [unit for unit, _ in h.ROSTER]
    assert game.ticket.requests == 1


@pytest.mark.parametrize("fault", ["none", "missing", "conflict", "changed", "repeated", "wrong",
                                    "stop", "late", "uncertain", "intervening", "attempt", "unknown"])
def test_selected_card_reread_needs_new_full_evidence(game, monkeypatch, fault):
    def interfere(label, f):
        hud = f.observations["battle"]
        if label == "hybrid-selected":
            hud["countdown_seconds"] = None
            if fault == "conflict":
                hud["slots"][1]["count"] = 2
        if label != "hybrid-selected-reread":
            return
        if fault == "missing":
            hud["countdown_seconds"] = None
        if fault == "changed":
            hud["slots"][1]["count"] = 2
        if fault == "repeated":
            f.observations["repeated_pixels"] = True
        if fault == "wrong":
            hud["phase"] = "scout"
        if fault == "intervening":
            game.action_count += 1
        if fault == "attempt":
            game._input_attempt_generation = 1
        if fault == "unknown":
            game._uncertain_input = True
        if fault == "stop":
            game.stopped = True
        if fault == "late":
            h.time.sleep(200)

    game.override = interfere
    if fault == "uncertain":
        def moving(*args, **kw):
            if game.labels[-1] == "hybrid-selected":
                raise FlowError("uncertain map")
            return True
        monkeypatch.setattr(h, "_motion", moving)
    if fault == "none":
        assert h.verified_hybrid_battle(metrics(game))
        assert game.labels.count("hybrid-selected-reread") == 3
        assert len(game.placements) == 17
        return
    with pytest.raises(StopRequested if fault == "stop" else DeploymentError):
        game.run()
    assert game.labels.count("hybrid-selected-reread") == int(fault not in {"conflict", "uncertain"})
    assert len(game.placements) == 10 and game.selections == ["electro_dragon", "healer"]


@pytest.mark.parametrize("delta,inliers,error", [(3.1, 95, h._TransientShift), (3.1, 75, FlowError),
                                                 (4.0, 95, FlowError), (20., 95, FlowError)])
def test_only_small_well_tracked_active_shifts_can_be_reread(monkeypatch, delta, inliers, error):
    fit = {"matched_points": 100, "inliers": inliers, "stationary": True,
           "affine": [[1., 0., delta], [0., 1., 0.]]}
    monkeypatch.setattr(h, "measure_camera_motion", lambda *a, **k: fit)
    start = frame("scout", 96., 24)
    for active in (True, False):
        with pytest.raises(FlowError) as ex:
            h._motion(start, frame("new", 120., 140, active=active))
        assert type(ex.value) is (error if active else FlowError)


def test_no_late_next_or_scout_exit(game):
    game.click = lambda *args: pytest.fail("expired preview click")
    game.wait_for = lambda *a, **k: frame("active", 101., 180, True)
    assert h.cleanup_view(game, game.scout, {"expires": 101.}, []).scene == "battle"
    for button in ("next", "end_battle"):
        with pytest.raises(FlowError):
            h.preview_input(game, game.scout, button, 101.)


def test_restricted_scout_failure_never_attempts_surrender(game):
    from autococ.hybrid_acceptance import AcceptanceSession

    game.click = lambda *args: pytest.fail("no surrender during acceptance")
    assert h.cleanup_view(game, game.scout, {"expires": 120.}, []) is game.scout
    game.allow_scout_exit = AcceptanceSession.allow_scout_exit
    evidence = []
    active = frame("active", 121., 180, True)

    def wait(scenes, *, timeout_sec, label):
        assert scenes == {"battle", "settlement"} and timeout_sec == 40
        return active

    game.wait_for = wait
    assert h.cleanup_view(game, game.scout, {"expires": 120.}, evidence) is active
    assert evidence == [active.screenshot_path]
    assert game.placements == [] and not game.ticket.requests


def test_camera_requires_positive_correspondence(monkeypatch):
    a, b = frame("a", 91, 29), frame("b", 95, 25)
    fit = {"matched_points": 100, "inliers": 95, "stationary": False,
           "affine": [[.95, 0., 32.], [0., .95, 18.]]}
    monkeypatch.setattr(h, "measure_camera_motion", lambda *a, **k: fit)
    assert not h._motion(a, b, zoom=True)
    with pytest.raises(FlowError):
        h._motion(a, b)
    fit["affine"][0][2] = 90
    with pytest.raises(FlowError):
        h._motion(a, b, zoom=True)
    fit.update(stationary=True, affine=[[1., 0., 0.], [0., 1., 0.]])
    assert h._motion(a, b)
    fit["inliers"] = 39
    with pytest.raises(FlowError):
        h._motion(a, b, zoom=True)


@pytest.mark.parametrize("mode", ["success", "disabled", "uncertain", "opposite"])
def test_combat_dispatch_and_cleanup(game, monkeypatch, mode):
    from autococ import deepseek_client, strategy_execution
    from autococ.config import BattleConfig
    from autococ.routine_config import ResourceFilter

    monkeypatch.setattr(combat, "time", h.time)
    monkeypatch.setattr(deepseek_client, "get_client", lambda s: s.ticket)
    monkeypatch.setattr(strategy_execution, "execute_strategy", lambda *a, **k: pytest.fail("legacy fallback"))
    game.config.battle = BattleConfig(strategy="edrag_hybrid", max_searches=1,
        strategy_file=str(single_round.ROOT / "strategies/single_edge.toml"),
        resource_filter=ResourceFilter(enabled=True, min_total=300000))
    game.config.hybrid_ai = SimpleNamespace(battle_enabled=mode != "disabled")
    game.config.runtime = SimpleNamespace(poll_interval_sec=.1)
    game.single_round = True
    game.hybrid_previous_scout = game.previous
    game.expected_balance = {"gold": 100000, "elixir": 10000, "dark_elixir": 100, "gems": 5}
    menu = SceneSnapshot("search", 1., Path("menu"), {"search_cost_gold": h.PRICE})
    army = SceneSnapshot("training", 1., Path("army"))
    home = SceneSnapshot("village", 1., Path("home"),
                         {"resource_source": "village_inventory", "resources": game.expected_balance})
    loot = dict(gold=h.PRICE, elixir=0, dark_elixir=0)
    settlement = dict(percentage=40, stars=0, loot=loot, bonus=dict.fromkeys(loot, 0))
    settled = [SceneSnapshot("settlement", 1., Path(f"s{i}"), {"settlement": settlement}) for i in range(2)]
    supplied = iter([menu, army, settled[0], home])
    clicks, reserved = [], []
    game.click = lambda f, button: clicks.append(button)
    game.wait_for = lambda *a, **k: next(supplied)
    game.validate_price = lambda *a: None
    game.reserve_search = lambda price, total: reserved.append(price)
    original_observe = game.observe
    game.observe = lambda label, **k: settled[1] if label == "battle-settlement-reread" else original_observe(label)
    if mode == "uncertain":
        game.fault = "stuck"
    if mode == "opposite":
        game.ticket.answer = {"entry": ["B"], "threat": [], "reason": "chain"}
        game.allow_scout_exit = False
        events = []
        game.event = lambda name, **kw: events.append((name, kw))

    def inventory(session, f, evidence):
        session.last_snapshot = f
        return game.expected_balance

    def candidate(session):
        session.last_snapshot = game.scout
        return game.scout

    monkeypatch.setattr(combat, "return_to_village", lambda *a, **k: home)
    monkeypatch.setattr(combat, "_next_candidate", candidate)
    monkeypatch.setattr(combat, "_verified_stars", lambda value: 0)
    monkeypatch.setattr(combat, "_settlement", lambda f: settlement)
    monkeypatch.setattr(single_round, "read_inventory", inventory)
    monkeypatch.setattr(single_round, "verify_army", lambda *a: (army, {
        "recipe": {"manifest": game.scout.observations["expected_army_manifest"]}}))
    result = combat.run_battle(game)
    if mode == "disabled":
        assert result.status == "failed" and not clicks and not game.ticket.requests
        return
    assert reserved == [h.PRICE] and clicks[-1] == "return_home"
    assert result.metrics["inventory_reconciled"] and result.metrics["returned_home"]
    if mode == "success":
        assert result.status == "succeeded" and h.verified_hybrid_battle(result.metrics)
    elif mode == "opposite":
        assert result.status == "failed" and not game.placements
        veto, = result.metrics["preflight_rejections"]
        assert veto["recommended"] == ["B"] and veto["detected"] == ["A"]
        assert veto["boundary_scan"] == h.BOUNDARY_SCAN
        assert ("battle_preflight_rejected", veto) in events
    else:
        assert result.status == "failed" and not h.verified_hybrid_battle(result.metrics)
        assert game.placements == [LINE[0]]


@pytest.mark.parametrize("remaining,allowed", [(35, 25), (30, 25), (20, 15), (5, 0)])
def test_window_caps(remaining, allowed):
    assert h.decision_deadline(100, 100+remaining, 500) == 100+allowed
    assert h.decision_deadline(100, 130, 355) == 105


def test_safe_skip_retry_requires_a_fresh_current_preview(game):
    game.ticket.answer = {"entry": [], "threat": [], "reason": "skip"}
    with pytest.raises(DeploymentError) as error:
        game.run()
    partial = error.value.partial_receipt
    fresh = h.retry_preview(game, game.scout, partial, [])
    assert fresh is game.last_snapshot and game.ticket.cancelled
    with pytest.raises(FlowError):
        h.retry_preview(game, game.scout, {**partial, "attempted_placements": 1}, [])
    game.override = lambda label, f: f.observations["resources"].update(gold=20)
    with pytest.raises(FlowError):
        h.retry_preview(game, game.scout, partial, [])


@pytest.mark.parametrize("fault", ["", "time", "late", "same", "stale", "unknown", "input", "reset",
                                   "weak", "invalid", "changed", "again", "repeated", "active", "shift"])
def test_switch_timer_can_only_use_one_unchanged_independent_read(game, monkeypatch, fault):
    labels, evidence = [], []
    partial = dict(expires=120., retryable=True, attempted_placements=0, evidence=[])
    if fault == "time":
        h.time.now = 112.

    def observe(label):
        labels.append(label)
        now = h.time.monotonic()
        f = frame(str(len(labels)), now, int(120-now), active=len(labels) == 2 and fault == "active")
        game.last_snapshot = f
        hud = f.observations["battle"]
        if len(labels) == 1 or fault == "again":
            if fault == "weak":
                hud["countdown_evidence"]["confidence"] = .3
            else:
                hud.pop("countdown_seconds")
                hud.pop("countdown_evidence")
        if len(labels) == 2:
            if fault == "same":
                f.observations["frame_id"] = "1"
            if fault == "stale":
                f.observations["observed_at_monotonic"] -= 3
            if fault == "unknown":
                game._uncertain_input = True
            if fault == "input":
                game.action_count += 1
            if fault == "reset":
                hud["countdown_seconds"] = 29
            if fault == "invalid":
                hud["countdown_evidence"]["confidence"] = .8
            if fault == "changed":
                f.observations["resources"]["elixir"] += 1
            if fault == "repeated":
                f.observations["repeated_pixels"] = True
            if fault == "late":
                h.time.sleep(12)
            if fault == "shift":
                def shift(*args, **kwargs):
                    raise FlowError("different view")
                monkeypatch.setattr(h, "_motion", shift)
        h.time.sleep(2)
        return f

    game.observe = observe
    if fault:
        with pytest.raises(FlowError):
            h.retry_preview(game, game.scout, partial, evidence)
    else:
        fresh = h.retry_preview(game, game.scout, partial, evidence)
        assert fresh is game.last_snapshot and h._remaining_seconds(fresh) == 18
    assert labels == ["hybrid-retry-check"] + ([] if fault in ("weak", "time") else ["hybrid-retry-reread"])
    assert len(evidence) == len(labels) and partial["expires"] == 120.
    assert not game.placements and not game.selections and not game.ticket.requests


def test_late_retry_observation_cannot_use_a_new_clock(game, monkeypatch):
    now = h.time.monotonic()
    partial = dict(expires=now+6, retryable=True, attempted_placements=0, evidence=[])
    def observe(label):
        assert label == "hybrid-retry-check"
        h.time.sleep(1)
        return frame("elapsed", now, 25)
    monkeypatch.setattr(game, "observe", observe)
    evidence = []
    with pytest.raises(FlowError, match="Insufficient preview time"):
        h.retry_preview(game, game.scout, partial, evidence)
    assert evidence == [Path("elapsed.png")] and not game.placements


def test_lower_sweep_does_not_use_upper_points(game, monkeypatch):
    lower = [[220+8*i, 370+6*i] for i in range(10)]
    monkeypatch.setattr(h, "line_options", lambda _: {"A": LINE, "B": lower})
    result = metrics(game)
    assert h.verified_hybrid_battle(result)
    assert result["deployment"]["direction"] == "B"
    assert game.placements[:10] == [lower[0], lower[-1], *lower[1:9]]


def test_real_scout_pair_without_legacy_strategy_lookup(game, monkeypatch):
    from autococ import terrain
    monkeypatch.setattr(combat, "time", h.time)
    monkeypatch.setattr(terrain, "measure_camera_motion", lambda *a: {"stationary": True})
    monkeypatch.setattr(terrain, "measure_cloud_cover", lambda *a: {"obscured": False})
    game.config.runtime = SimpleNamespace(poll_interval_sec=.1)
    game.config.battle = SimpleNamespace(strategy="edrag_hybrid", strategy_file="single_edge.toml",
                                        resource_filter=SimpleNamespace(enabled=True))
    game.single_round = True
    frames = iter([game.previous, game.scout])
    game.wait_for = lambda *a, **k: next(frames)
    assert combat._next_candidate(game) is game.scout
    assert game.hybrid_previous_scout is game.previous


def test_missing_preflight_cannot_enter_legacy_lookup(game):
    from autococ.config import BattleConfig
    game.config.battle = BattleConfig(strategy="edrag_hybrid")
    failed = combat.run_battle(game)
    assert failed.status == "failed" and not game.ticket.requests and not game.placements


@pytest.mark.parametrize("fault", ["once", "always", "conflict", "switched", "out_of_order", "action"])
def test_bounded_toolbar_reread(game, fault):
    def override(label, f):
        if label == "hybrid-zoom" or label == "hybrid-toolbar-reread" and fault == "always":
            slots = f.observations["battle"]["slots"]
            if fault == "conflict":
                slots[0]["count"] = 1
            else:
                slots.pop(1)
        if label == "hybrid-toolbar-reread":
            if fault == "switched":
                f.observations["resources"]["gold"] += 10000
            if fault == "out_of_order":
                f.observations["observed_at_monotonic"] = 96
            if fault == "action":
                game.action_count += 1
    game.override = override
    if fault == "once":
        assert metrics(game)["deployment"]["verified"]
    else:
        with pytest.raises(DeploymentError):
            game.run()
        assert not game.placements and not game.selections
    assert game.labels.count("hybrid-toolbar-reread") == {"conflict": 0, "always": 2}.get(fault, 1)
    assert game.ticket.requests == 1
