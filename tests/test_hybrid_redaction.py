"""Synthetic scout scenes only. No saved player pixels, OCR models or transport."""

import cv2
import numpy as np
import pytest

from autococ import deepseek_images as images


HUD = [((62, 12, 235, 40), ""), ((62, 38, 168, 63), "")]


def _scene():
    frame = np.full((720, 1280, 3), 91, np.uint8)
    frame[510:] = (230, 155, 180)
    # A textured two-tone heading with a colored suffix. No OCR transcript.
    strip = frame[38:63, 65:165]
    strip[:] = 17
    rng = np.random.default_rng(32)
    glyphs = rng.integers(0, 2, (5, 32), dtype=np.uint8)
    strip[4:19, 2:98][glyphs.repeat(3, 0).repeat(3, 1) != 0] = (218, 247, 255)
    strip[4:19, 91:97] = (15, 140, 240)
    return frame


def _place(frame, x, y, scale=.46):
    patch = cv2.resize(frame[38:63, 65:165], None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    h, w = patch.shape[:2]
    frame[y-28:y-7, x-12:x+12] = (195, 20, 226)
    # Low contrast, with no OCR detection over the map.
    frame[y-h//2:y-h//2+h, x-w//2:x-w//2+w] = patch//2 + 40


def _detect(monkeypatch, boxes):
    def detect(frame, *, recognize):
        assert not recognize and frame.shape == (720, 1280, 3)
        return boxes
    monkeypatch.setattr(images, "_text_boxes", detect)


@pytest.mark.parametrize("factor", [1, 2])
@pytest.mark.parametrize("x,y,scale", [(368, 198, .45), (913, 399, .47), (782, 516, .46),
                                       (783, 310, .52), (520, 297, .51), (890, 405, .53)])
def test_render_covers_off_centre_label_shield_and_bottom_ui(monkeypatch, factor, x, y, scale):
    frame = _scene()
    _place(frame, x, y, scale)
    source = frame.repeat(factor, 0).repeat(factor, 1)
    monkeypatch.setattr(images, "read_frame", lambda path: source)
    _detect(monkeypatch, HUD)
    png = images.render("battle", "unused", {"A": (.25, .3)}, {"Z3": (.51, .46)})
    crop = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape == (418, 1080, 3)
    x, y = x-100, y-110
    assert not crop[y-28:y-7, x-12:x+12].any()
    half = round(100 * scale) // 2
    assert not crop[y-6:y+6, x-half:x+half].any()
    assert not crop[392:].any()
    assert not crop[:150, :195].any()
    assert (crop[180:210, 480:510] == 91).all()
    for color in (images._YELLOW, images._RED):
        assert (crop == color).all(axis=2).any()
    assert np.array_equal(source[::factor, ::factor], frame)


def test_outline_pass_masks_undetected_strokes_with_colored_tail(monkeypatch):
    frame = np.full((720, 1280, 3), 91, np.uint8)
    frame[306:329, 868:892] = (220, 100, 190)
    frame[329:341, 854:908] = 15
    for left in range(856, 895, 4):
        frame[332:337, left:left+3] = (170, 185, 195)
    frame[332:337, 896:906] = (20, 110, 230)
    _detect(monkeypatch, HUD[:1])
    crop = images._battle(frame, {}, {})
    assert not crop[196:219, 768:792].any()
    assert not crop[222:227, 756:806].any()
    assert (crop[220:230, 690:705] == 91).all()


@pytest.mark.parametrize("problem", ["missing", "duplicate", "different_zooms", "no_boxes", "missed_heading",
                                     "color_only", "flat", "short"])
def test_uncertain_scout_never_reaches_encoding(monkeypatch, problem):
    frame = _scene()
    boxes = HUD
    if problem in ("duplicate", "different_zooms"):
        _place(frame, 342, 294)
        _place(frame, 885, 363, .52 if problem == "different_zooms" else .46)
    elif problem == "no_boxes":
        boxes = []
    elif problem in ("missed_heading", "color_only"):
        boxes = HUD[:1]
        if problem == "color_only":
            frame[38:63, 65:165] = (5, 55, 219)
    elif problem == "flat":
        frame[38:63, 65:165] = 42
    elif problem == "short":
        boxes = [((62, 38, 88, 63), "")]
    _detect(monkeypatch, boxes)
    monkeypatch.setattr(images, "read_frame", lambda path: frame)
    monkeypatch.setattr(cv2, "imencode", lambda *args: pytest.fail("unsafe image encoded"))
    with pytest.raises(ValueError):
        images.render("battle", "unused", {}, {})


@pytest.mark.parametrize("factor", [None, *(.405+.021*i for i in range(10))])
def test_only_public_label_uncertainty_can_be_ignored(monkeypatch, factor):
    frame = _scene()
    frame[110:506, 240:1040] = (41, 106, 80)
    if factor is not None:
        _place(frame, 768, 333, factor)
    else:
        frame[38:63, 65:165] = 15
    headers = HUD if factor is not None else HUD[:1]
    rows = headers + [((1152, 480, 1232, 519), "下一个"), ((60, 527, 126, 552), "结束战斗")]
    monkeypatch.setattr(images, "_text_boxes", lambda *_a, **_kw: rows)
    monkeypatch.setattr(images, "read_frame", lambda _: frame)
    png = images.render("battle", "unused", {"A": (.25, .3)}, {}, public_names=True)
    crop = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape == (418, 1080, 3) and not crop[-26:].any()
    assert not crop[:150, :195].any()
    with pytest.raises(ValueError):
        images.render("activity", "unused", None, {}, {}, public_names=True)
