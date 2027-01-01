"""Guard the fallback from a six-glyph HUD to an erroneous seven-digit OCR guess."""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from autococ.ocr import OCRText
from autococ.vision import ScreenshotRecognizer


def test_only_hud_crop_disables_rotation_classification(tmp_path):
    from types import SimpleNamespace
    from autococ.ocr import RapidOCRProvider

    path = tmp_path / "hud.png"
    cv2.imencode(".png", np.zeros((1440, 2560, 3), np.uint8))[1].tofile(str(path))
    provider = RapidOCRProvider.__new__(RapidOCRProvider)
    provider._engine = Mock(return_value=SimpleNamespace(txts=None))
    reader = ScreenshotRecognizer(provider=provider)
    reader._upright_hud_rows(path, (1970, 0, 2560, 510), (2560, 1440))
    provider.recognize(path)
    assert [c.kwargs for c in provider._engine.call_args_list] == [
        dict(use_det=True, use_cls=False, use_rec=True),
        dict(use_det=True, use_cls=True, use_rec=True),
    ]


@pytest.mark.parametrize("masked,confidence,expected", [
    ("324 892", .999, True), ("324 892", .92, False), ("324-892", .999, False),
    ("3244892", .999, False), ("324 893", .999, False),
])
def test_single_correct_native_read_needs_strong_matching_mask(tmp_path, masked, confidence, expected):
    path = tmp_path / "hud.png"
    image = np.zeros((1440, 2560, 3), np.uint8)
    for x in (2259, 2284, 2308, 2351, 2380, 2407):
        image[257:287, x:x+22] = 255
    cv2.imencode(".png", image)[1].tofile(str(path))
    provider = Mock()
    provider.recognize_line.side_effect = [[OCRText(t, .93, (0, 0, 1, 1))]
                                           for t in ("324-892", "324 892", "324-892")]
    provider.recognize_line_image.return_value = [OCRText(masked, confidence, (0, 0, 1, 1))]
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    result = reader._native_amount(path, 272, 2440, hud=True)
    assert bool(result) == expected
    if result:
        item, evidence = result
        assert item.text == "324892" and evidence["digit_count"] == 6
        assert evidence["second_source"] == "white_glyphs"


def test_weak_full_screen_number_cannot_replace_missing_native_proof(tmp_path):
    reader = ScreenshotRecognizer(provider=Mock(recognize_line=None))
    reader.client_version = "19.32.21"
    values, _ = reader._village_resources(tmp_path / "missing.png",
                                         [OCRText("3244892", .85, (1124, 122, 1220, 148))],
                                         (2560, 1440), new_home_hud=True)
    assert values["dark_elixir"] is None


@pytest.mark.parametrize("fault", ["", "split", "three_groups", "bad_split", "partial", "conflict",
                                  "other_gold", "wrong_gems", "weak", "missing", "missing_dark",
                                  "dark_conflict", "dark_box", "dark_low", "dark_zero", "dark_zero_conflict"])
def test_clipped_gold_and_elixir_require_two_complete_crops_and_digit_proof(tmp_path, fault):
    from autococ.home_evidence import RESOURCE_ROIS
    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    data = dict(gold="29811239", elixir="27382658", dark_elixir="410908", gems="1419")
    if "dark_zero" in fault:
        data["gold"] = "32000000"
    rows = [OCRText(value, .99, RESOURCE_ROIS[k]) for k, value in data.items()]
    crop = [OCRText(r.text, .99, tuple(2 * v for v in r.bbox)) for r in rows]
    initial = [OCRText("382", .99, (1125, 74, 1172, 100)), OCRText("658", .99, (1169, 74, 1219, 100)),
               *rows[2:]]
    other = crop.copy()
    if "dark" in fault:
        initial.remove(rows[2])
        initial.extend([OCRText("29 811 239", .98, (1088, 24, 1221, 54)),
                        OCRText("27", 1, (1091, 74, 1124, 100))])
        provider.recognize_line.return_value = [
            OCRText("410909" if fault == "dark_conflict" else "410908", .89 if fault == "dark_low" else .94,
                    rows[2].bbox if fault == "dark_box" else crop[2].bbox)]
        if "dark_zero" in fault:
            initial.pop(-2)
            provider.recognize_line.side_effect = [
                [OCRText("31000000" if fault.endswith("conflict") else "32000000", .99, crop[0].bbox)],
                [crop[2]]]
    if fault == "three_groups":
        initial.extend([OCRText("29 811 239", .94, (1088, 24, 1221, 54)),
                        OCRText("27", 1, (1091, 74, 1124, 100))])
        other[-1] = OCRText("1419", .85, crop[-1].bbox)
        provider.recognize_line.return_value = [crop[-1]]
    if fault == "partial":
        initial.pop(0)
    if fault == "conflict":
        other[1] = OCRText("26382658", .99, crop[1].bbox)
    if fault == "other_gold":
        initial.append(rows[0])
    if fault in ("split", "bad_split"):
        initial += [OCRText("29", .99, (1090, 26, 1124, 50)),
                    OCRText("811239" if fault == "split" else "811238", .99, (1117, 24, 1220, 52))]
    if fault == "wrong_gems":
        initial[-1] = OCRText("999", .99, rows[-1].bbox)
    if fault == "weak":
        other[1] = OCRText(other[1].text, .94, crop[1].bbox)
    provider.recognize.side_effect = [crop, other]
    reader._native_amount = Mock(side_effect=[(r, dict(digit_count=len(r.text),
                                                        native_reads=[] if fault == "missing" else [1, 2]))
                                              for r in rows[:3]])
    checked = reader._clipped_home_hud(tmp_path / "hud.png", initial, (2560, 1440))
    if fault not in ("", "split", "three_groups", "missing_dark", "dark_zero"):
        assert checked is None
    else:
        assert checked[0]["elixir"]["value"] == 27382658 and len(checked[2]) == 2


@pytest.mark.parametrize("fault", ["", "gold", "suffix", "prefix", "weak", "shift", "count", "too_short", "split",
                                   "weak_dark", "weak_dark_conflict", "weak_dark_shift"])
def test_seven_digit_gold_next_to_truncated_elixir_needs_two_fixed_lines(tmp_path, fault):
    from autococ.home_evidence import RESOURCE_ROIS
    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    data = dict(gold="3828548", elixir="22837074", dark_elixir="322076", gems="1437")
    rows = [OCRText(value, .99, RESOURCE_ROIS[k]) for k, value in data.items()]
    initial = [OCRText("828548" if fault == "too_short" else "3 828548", .94, (1100, 22, 1220, 52)),
               OCRText("838" if fault == "suffix" else "837", .99, (1124, 74, 1170, 100)),
               OCRText("074", .99, (1170, 74, 1219, 100)), *rows[2:]]
    crop = [OCRText(r.text, .99, tuple(2 * v for v in r.bbox)) for r in rows]
    other = crop.copy()
    if fault == "split":
        other[1] = OCRText("837074", .99, crop[1].bbox)
    lines = []
    if fault.startswith("weak_dark"):
        other[1] = OCRText("22837074", .94, crop[1].bbox)
        other[2] = OCRText("322076", .93, crop[2].bbox)
        lines = [[crop[1]], [OCRText("322075" if fault.endswith("conflict") else "322076", .97,
                                     crop[1].bbox if fault.endswith("shift") else crop[2].bbox)]]
    provider.recognize.side_effect = [crop, other]
    provider.recognize_line.side_effect = lines + [
        [OCRText("3828547" if fault == "gold" else "3828548", .99, crop[0].bbox)],
        [OCRText("23837074" if fault == "prefix" else "22837074", .97 if fault == "weak" else .99,
                 crop[0].bbox if fault == "shift" else crop[1].bbox)]]
    if fault == "weak":
        provider.recognize_line.side_effect = [*provider.recognize_line.side_effect, []]
    def glyphs(path, center, right, **kwargs):
        r = rows[{75: 0, 173: 1, 272: 2}[center]]
        if center == 272 and fault.startswith("weak_dark"):
            r = OCRText("322076", .94, r.bbox)
        return r, dict(native_reads=[1, 2], digit_count=6 if fault == "count" else len(r.text))
    reader._native_amount = glyphs
    checked = reader._clipped_home_hud(tmp_path / "hud.png", initial, (2560, 1440))
    if fault not in ("", "weak_dark"):
        assert checked is None
    else:
        assert checked[0]["elixir"]["value"] == 22837074
        assert checked[2] == [[1950, 0, 2560, 550], [1900, 0, 2560, 510]]


@pytest.mark.parametrize("fault", ["", "space", "gap", "prefix", "suffix", "gold", "weak", "crop", "fixed"])
def test_complete_two_plus_six_elixir_fragments_must_match_every_digit(tmp_path, fault):
    from autococ.home_evidence import RESOURCE_ROIS
    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    data = dict(gold="3828548", elixir="22855662", dark_elixir="322076", gems="1437")
    rows = [OCRText(value, .99, RESOURCE_ROIS[k]) for k, value in data.items()]
    initial = [OCRText("3828547" if fault == "gold" else "3828548", .94, (1100, 22, 1220, 52)),
               OCRText("23" if fault == "prefix" else "22", .999, (1096, 76, 1126, 98)),
               OCRText("855663" if fault == "suffix" else "855 662" if fault == "space" else "855662",
                       .89 if fault == "weak" else .94, (1135 if fault == "gap" else 1121, 74, 1220, 100)),
               *rows[2:]]
    crop = [OCRText(r.text, .99, tuple(2 * v for v in r.bbox)) for r in rows]
    other = crop.copy()
    other[1] = OCRText("22855663" if fault == "crop" else "22855662", .93, crop[1].bbox)
    provider.recognize.side_effect = [crop, other]
    def read(path, box):
        if fault == "fixed" and box == crop[1].bbox:
            return [OCRText("22855667", .99, box)]
        return [r for r in crop if r.bbox == box]
    provider.recognize_line.side_effect = read
    reader._native_amount = Mock(side_effect=[(r, dict(native_reads=[1, 2], digit_count=len(r.text)))
                                               for r in rows[:3]])
    checked = reader._clipped_home_hud(tmp_path / "hud.png", initial, (2560, 1440))
    assert bool(checked) == (fault in ("", "space"))


@pytest.mark.parametrize("fault", ["", "wrong", "extra", "weak", "box", "absent", "conflict", "low", "changed"])
def test_two_tight_lines_can_only_verify_a_matching_hud_value(tmp_path, fault):
    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    def read(path, box):
        primary = box[0] != 2160
        if primary:
            return [OCRText("322077" if fault == "conflict" else "322076", .88 if fault == "low" else .94, box)]
        if box[2] == 2442:
            return [OCRText("322075" if fault == "changed" else "322076", .99, box)]
        row = OCRText("322078" if fault == "wrong" else "322076", .97 if fault == "weak" else .99,
                      (2160, 246, 2442, 298) if fault == "box" else box)
        return [] if fault == "absent" else [row, row] if fault == "extra" else [row]
    provider.recognize_line.side_effect = read
    assert reader._confirm_hud_line(tmp_path / "hud.png", "dark_elixir", 322076, .95) is (not fault)
    if not fault:
        assert provider.recognize_line.call_count == 3


@pytest.mark.parametrize("fault", ["", "price", "title", "stale", "account", "repeat"])
def test_phase_notice_rechecks_at_most_once(tmp_path, monkeypatch, fault):
    from types import SimpleNamespace
    from autococ.agent import device
    from autococ.agent.goals import initial
    from autococ.agent.store import Store
    from autococ.errors import FlowError
    from autococ.overlay import phase_end_notice

    rows = [dict(text=t, bbox=b, confidence=.999) for t, b in (
        ("X", (945, 140, 986, 178)), ("精工防御阶段已结束！", (534, 154, 740, 182)),
        ("当前精制阶段已结束，精制台已重置。为下个精制阶段做准备吧！", (340, 402, 935, 428)),
        ("继续", (614, 549, 666, 582)), ("100", (1161, 174, 1220, 198)))]
    first = SimpleNamespace(scene="popup", screenshot_path=tmp_path / "missing.png",
                            observations=dict(source_resolution=[2560, 1440], buttons=[], ocr=rows,
                                              frame_id="a", observed_at_monotonic=device.time.monotonic()))
    if fault in ("price", "title"):
        rows[1]["text"] = "购买" if fault == "price" else "新消息"
        assert not phase_end_notice(first)
        return
    obj = object.__new__(device.Device)
    obj.store = Store(tmp_path / "db", initialize=True)
    obj.task = obj.store.create(dict(initial(), gems=101 if fault == "account" else 100))
    with obj.store.change(obj.task) as state:
        state.update(status="running", notice_attempted=fault == "repeat")
    obj.session, obj.stop, obj.log = Mock(), Mock(), Mock()
    obj.session.pending.action = None
    second = SimpleNamespace(scene="popup", observations=dict(first.observations, frame_id="a" if fault == "stale" else "b"))
    obj.session.observe.return_value = second
    monkeypatch.setattr(device, "phase_end_notice", lambda _: True)
    if fault:
        with pytest.raises(FlowError):
            obj.dismiss_phase_end(first)
        obj.session.tap.assert_not_called()
    else:
        obj.dismiss_phase_end(first)
        with pytest.raises(FlowError):
            obj.dismiss_phase_end(first)
        obj.session.tap.assert_called_once_with(second, (965, 159), reason="Close verified defense phase notice")


@pytest.mark.parametrize("fault", ["", "reversed", "elixir", "other", "version", "gems", "fixed", "crop",
                                  "conflict", "native", "proof", "duplicate", "low", "bbox"])
def test_rotated_zero_hud_needs_independent_complete_lines(tmp_path, fault):
    from dataclasses import replace
    from autococ.home_evidence import RESOURCE_ROIS

    reader = ScreenshotRecognizer(provider=Mock())
    reader.client_version = "18.647.5" if fault == "version" else "19.32.21"
    values = ["32000000", "29928010", "427933", "1419"]
    if fault == "other":
        values[0] = "31998765"
    if fault == "elixir":
        values[1] = "32000000"
    rows = [OCRText(value, .99, roi) for value, roi in zip(values, RESOURCE_ROIS.values())]
    full = [replace(rows[0], text="000 000 2E", confidence=.92 if fault == "reversed" else .88),
            rows[1], rows[3]]
    if fault == "gems":
        full.pop()
    if fault == "conflict":
        full[0] = replace(rows[0], text="31000000")
    if fault == "duplicate":
        full.append(rows[1])
    crop = [replace(r, bbox=tuple(x*2 for x in r.bbox)) for r in rows]
    if fault == "crop":
        crop[1] = replace(crop[1], confidence=.94)
    reader.provider.recognize.return_value = crop

    def fixed(path, box):
        item = next(r for r in crop if r.bbox == box)
        return [replace(item, text="123" if fault == "fixed" else item.text,
                        confidence=.94 if fault == "low" else .99,
                        bbox=rows[0].bbox if fault == "bbox" else box)]

    reader.provider.recognize_line.side_effect = fixed
    reader._native_amount = Mock(side_effect=[
        (replace(r, text="31000000" if fault == "native" else r.text),
         dict(digit_count=len(r.text), native_reads=[1] if fault == "proof" else [1, 2]))
        for r in rows[:3]])
    result = reader._rotated_zero_hud(tmp_path / "hud.png", full, (2560, 1440))
    if fault in ("", "reversed", "elixir"):
        assert [v["value"] for v in result[0].values()] == list(map(int, values))
    else:
        assert result is None


@pytest.mark.parametrize("fault", ["", "overlap", "conflict", "gap", "duplicate", "missing", "native",
                                   "gem", "weak", "digit_count", "disagree", "version"])
def test_fragmented_rows_need_joint_proof(tmp_path, fault):
    from dataclasses import replace
    from autococ.home_evidence import RESOURCE_ROIS

    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "18.647.5" if fault == "version" else "19.32.21"
    values = ["30480000", "28856186", "421380", "1419"]
    rows = [OCRText(x, .99, box) for x, box in zip(values, RESOURCE_ROIS.values())]
    crop = [replace(r, bbox=tuple(v * 2 for v in r.bbox)) for r in rows]
    full = [OCRText("30", .99, (1080, 26, 1119, 52)), OCRText("480", .99, (1111, 26, 1172, 50)),
            OCRText("000", .99, (1161, 26, 1218, 50)),
            OCRText("28 856" if fault == "" else "288561", .96, (1093, 72, 1185, 100)),
            OCRText("286" if fault == "conflict" else "186", .99,
                    (1186 if fault == "gap" else 1174, 74, 1218, 100)), *rows[2:]]
    if fault == "duplicate":
        full.append(rows[-1])
    if fault == "missing":
        full.pop(-2)
    other = crop.copy()
    if fault == "weak":
        other[1] = replace(other[1], confidence=.94)
    if fault == "disagree":
        other[2] = replace(other[2], text="421390")
    provider.recognize.side_effect = [crop, other]
    provider.recognize_line.return_value = [replace(crop[-1], text="1418" if fault == "gem" else "1419")]
    reader._native_amount = Mock(side_effect=[
        (replace(r, text="200" if fault == "native" else r.text),
         dict(digit_count=2 if fault == "digit_count" else len(r.text), native_reads=[1, 2])) for r in rows[:3]])
    proof = reader._fragmented_home_hud(tmp_path / "test.png", full, (2560, 1440))
    if fault in ("", "overlap"):
        assert [x["value"] for x in proof[0].values()] == list(map(int, values))
    else:
        assert proof is None

@pytest.mark.parametrize("fault", ["", "weak_dark", "wrong_elixir", "wrong_gold", "wrong_native"])
def test_split_round_elixir_needs_two_complete_views_and_native_digits(tmp_path, fault):
    from dataclasses import replace
    from autococ.home_evidence import RESOURCE_ROIS

    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    values = ["32500000", "33000000", "530000", "1437"]
    rows = [OCRText(x, .99, box) for x, box in zip(values, RESOURCE_ROIS.values())]
    crop = [replace(r, bbox=tuple(v * 2 for v in r.bbox)) for r in rows]
    full = [rows[0], OCRText("33", .99, (1094, 76, 1121, 98)),
            OCRText("000 000", .93, (1121, 74, 1220, 100)), *rows[2:]]
    other = crop.copy()
    if fault == "weak_dark":
        other[2] = replace(other[2], confidence=.94)
    if fault == "wrong_elixir":
        other[1] = replace(other[1], text="32000000")
    if fault == "wrong_gold":
        full[0] = replace(full[0], text="32000000")
    provider.recognize.side_effect = [crop, other]
    provider.recognize_line.return_value = [crop[-1]]
    reader._native_amount = Mock(side_effect=[
        (replace(r, text="12000000" if fault == "wrong_native" else r.text),
         dict(digit_count=len(r.text), native_reads=[1, 2])) for r in rows[:3]])
    proof = reader._fragmented_home_hud(tmp_path / "test.png", full, (2560, 1440))
    assert bool(proof) == (not fault)
    if proof:
        assert proof[2] == [[1880, 0, 2560, 540], [1920, 0, 2560, 470]]


@pytest.mark.parametrize("fault", ["", "wrong_gold", "not_full", "weak", "wrong_prefix", "stray", "weak_gem"])
def test_split_elixir_with_an_upside_down_full_gold_label(tmp_path, fault):
    from dataclasses import replace
    from autococ.home_evidence import RESOURCE_ROIS

    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    values = ["32000001" if fault == "not_full" else "32000000", "32854895", "451427", "1419"]
    rows = [OCRText(x, .99, box) for x, box in zip(values, RESOURCE_ROIS.values())]
    crop = [replace(r, bbox=tuple(v * 2 for v in r.bbox)) for r in rows]
    full = [OCRText("000 00023", .88, (1080, 24, 1220, 54)),
            OCRText("33" if fault == "wrong_prefix" else "32", .99, (1094, 76, 1121, 98)),
            OCRText("854 895", .98, (1121, 74, 1220, 100)), *rows[2:]]
    if fault == "stray":
        full.append(replace(rows[0], text="123"))
    provider.recognize.side_effect = [crop, crop]
    provider.recognize_line.side_effect = [
        [replace(crop[0], text="31000000" if fault == "wrong_gold" else values[0],
                 confidence=.96 if fault == "weak" else .99)],
        [replace(crop[-1], confidence=.87 if fault == "weak_gem" else .99)]]
    reader._native_amount = Mock(side_effect=[
        (r, dict(digit_count=len(r.text), native_reads=[1, 2])) for r in rows[:3]])
    proof = reader._fragmented_home_hud(tmp_path / "test.png", full, (2560, 1440))
    assert bool(proof) == (not fault)
    if proof:
        assert [x["value"] for x in proof[0].values()] == list(map(int, values))


@pytest.mark.parametrize("fault", ["", "other_version", "not_round", "wrong_dark", "wrong_gold", "wrong_gems",
                                   "extra", "no_gems", "mismatch", "weak", "native", "proof", "box", "digit",
                                   "reread", "weak_conflict", "weak_repeat", "weak_duplicate"])
def test_two_round_bars_require_matching_full_rows_and_complete_glyph_counts(tmp_path, fault):
    from dataclasses import replace
    from autococ.home_evidence import RESOURCE_ROIS

    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "other" if fault == "other_version" else "19.32.21"
    values = ["32000001" if fault == "not_round" else "32000000", "33000000", "464495", "1419"]
    rows = [OCRText(x, .99, box) for x, box in zip(values, RESOURCE_ROIS.values())]
    crop = [replace(r, bbox=tuple(v * 2 for v in r.bbox)) for r in rows]
    full = [replace(rows[0], text="31000000" if fault == "wrong_gold" else "000 00023"),
            rows[1], replace(rows[-1], text="1418" if fault == "wrong_gems" else "1419")]
    if fault == "extra":
        full.append(rows[1])
    if fault == "no_gems":
        full.pop()
    if fault == "wrong_dark":
        full.append(replace(rows[2], text="464494"))
    other = [replace(crop[0], confidence=.942), *crop[1:]]
    if fault == "mismatch":
        other[2] = replace(other[2], text="464490")
    if fault in ("reread", "weak_conflict", "weak_repeat", "weak_duplicate"):
        weak = [*other]
        weak[2] = replace(weak[2], confidence=.94, text="485582" if fault == "weak_conflict" else values[2])
        if fault == "weak_duplicate":
            weak.append(crop[2])
        provider.recognize.side_effect = [crop, weak, weak, weak if fault == "weak_repeat" else other]
    else:
        provider.recognize.side_effect = [crop, other]

    def fixed(path, box):
        row = next(a for a in crop if a.bbox == box)
        return [replace(row, confidence=.93 if fault == "weak" else .987,
                        bbox=rows[-1].bbox if fault == "box" else box)]

    provider.recognize_line.side_effect = fixed
    reader._native_amount = Mock(side_effect=[
        (replace(r, text="123" if fault == "native" else r.text),
         dict(digit_count=3 if fault == "digit" else len(r.text), native_reads=[1] if fault == "proof" else [1, 2]))
        for r in rows[:3]])
    result = reader._full_bars_hud(tmp_path / "test.png", full, (2560, 1440))
    assert bool(result) == (fault in ("", "reread"))
    if result:
        assert [x["value"] for x in result[0].values()] == list(map(int, values))
        assert len(result[2]) == 2
    if fault == "reread":
        assert provider.recognize.call_count == 4
