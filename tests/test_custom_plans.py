from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from autococ.config import load_config
from autococ.errors import CapabilityUnavailable, FlowError
from autococ.objectives import resource_progress
from autococ.task_plans import Preferences, searches, short_goal
from autococ.queue_lock import run_lock
from autococ.routine_config import GoalConfig, RoutineConfig, TaskSpec
from autococ.single_round import template


def test_full_or_numeric():
    goal = GoalConfig(resource_targets={"gold": 100}, full_resources=("elixir",))
    frame = SimpleNamespace(scene="village", confidence=1, screenshot_path=Path("test"),
        observations={"resources": {"gold": 99, "elixir": 50}, "resource_source": "village_inventory",
                      "resource_capacities": {"elixir": 50}})
    task = TaskSpec("farm", "resources", strategy="edrag_hybrid", goal=goal)
    assert not resource_progress(frame, task).completed
    assert resource_progress(frame, replace(task, goal=replace(goal, match_any=True))).completed
    frame.observations["resource_capacities"].clear()
    with pytest.raises(CapabilityUnavailable):
        resource_progress(frame, task)


def test_named_plans():
    plans = [RoutineConfig((TaskSpec("gather", "collect"),), name="早间"),
             template(1), RoutineConfig((TaskSpec("a", "resources", strategy="edrag_hybrid", goal=GoalConfig(battles=2)),
                 TaskSpec("b", "resources", strategy="edrag_hybrid", goal=GoalConfig(full_resources=("gold",)))), name="晚间")]
    assert searches(plans[0], Preferences()) == 0
    assert searches(plans[1], Preferences()) == 1
    assert [short_goal(t) for t in plans[2].tasks] == ["打 2 场", "金币满仓"]


def test_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with run_lock(), pytest.raises(FlowError):
        with run_lock():
            pytest.fail()
    with run_lock():
        pass


@pytest.mark.parametrize("second,expected", [("16063825", 16063825), ("26063825", None)])
@pytest.mark.parametrize("full_text", ["063 825", "669 6£2"])
def test_truncated_gold_needs_matching_native_crops(second, expected, full_text, tmp_path, monkeypatch):
    import numpy as np
    from autococ.vision import ScreenshotRecognizer, OCRText
    from unittest.mock import Mock
    config = load_config(Path(__file__).parents[1] / "config.example.toml")
    provider = Mock()
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    for x in range(2200, 2425, 30):
        frame[60:90, x:x+18] = 255
    path = tmp_path / "frame.png"
    path.touch()
    monkeypatch.setattr("autococ.vision.read_frame", lambda *args: frame)

    def read(path, box):
        value = {2196: "16063 825", 2190: second}.get(box[0])
        return [OCRText(value, .99, box)] if value else []

    provider.recognize_line.side_effect = read
    reader = ScreenshotRecognizer(config.ocr, (1280, 720), provider=provider)
    reader.client_version = "19.32.21"
    result, evidence = reader._village_resources(path, [
        OCRText(full_text, .95, (1121, 22, 1221, 54))], (2560, 1440), new_home_hud=True)
    assert result["gold"] == expected
    if expected:
        assert evidence["gold"]["digit_count"] == 8


def test_zoom_landmarks_require_distributed_exact_matches():
    import numpy as np
    from autococ.terrain import _stationary_landmarks

    points = np.array([(x, y) for x in range(300, 1000, 35) for y in range(160, 480, 20)])
    distances = [8] * len(points)
    assert _stationary_landmarks(points, points, distances)["inliers"] == len(points)
    assert _stationary_landmarks(points, points + 1, distances) is None
    assert _stationary_landmarks(points, points, [12] * len(points)) is None
    shifted = points.copy()
    shifted[:40] += 1
    assert _stationary_landmarks(points, shifted, distances) is None
    left = points.copy()
    left[:, 0] //= 2
    assert _stationary_landmarks(left, left, distances) is None


@pytest.mark.parametrize("last,expected", [("x0", 0), ("x1", None)])
def test_dimmed_zero_needs_two_strong_rereads(tmp_path, last, expected):
    import cv2
    import numpy as np
    from unittest.mock import Mock
    from autococ.vision import OCRText, ScreenshotRecognizer

    frame = tmp_path / "card.png"
    cv2.imencode(".png", np.full((720, 1280, 3), 80, np.uint8))[1].tofile(frame)
    provider = Mock()
    provider.recognize.return_value = []
    provider.recognize_line.return_value = []
    provider.recognize_line_image.side_effect = [
        [OCRText(text, confidence, (1, 1, 30, 16))]
        for text, confidence in [("x0", .86), ("x0", .96), (last, .95)]]
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    assert reader.recognize_slot_count(frame, (15, 591, 105, 708))["count"] == expected


@pytest.mark.parametrize("last,expected", [("x0", 0), ("x2", None)])
def test_spent_card_localizes_both_glyphs(tmp_path, last, expected):
    import cv2
    import numpy as np
    from unittest.mock import Mock
    from autococ.vision import OCRText, ScreenshotRecognizer

    frame = tmp_path / "gray.png"
    pixels = np.full((1440, 2560, 3), 70, np.uint8)
    pixels[1203:1229, 328:355] = 130
    pixels[1197:1229, 358:387] = 130
    cv2.imencode(".png", pixels)[1].tofile(frame)
    provider = Mock()
    provider.recognize.return_value = []
    provider.recognize_line.return_value = []
    provider.recognize_line_image.side_effect = [[], [OCRText("x0", .98, None)], [OCRText(last, .96, None)]]
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    assert reader.recognize_slot_count(frame, (113, 595, 201, 711))["count"] == expected


def test_home_roi_recheck_needs_three_matching_rows_and_no_conflict(tmp_path):
    from unittest.mock import Mock
    from autococ.vision import ScreenshotRecognizer, OCRText
    from autococ.home_evidence import RESOURCE_ROIS

    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    rows = [OCRText(str(i+111), .99, roi) for i, roi in enumerate(RESOURCE_ROIS.values())]
    provider.recognize.return_value = [replace(row, bbox=tuple(x*2 for x in row.bbox)) for row in rows]
    check = lambda full: reader._recheck_home_hud(tmp_path / "hud.png", full, (2560, 1440))
    assert check(rows[1:])[1] == rows[:1]
    assert check(rows[2:]) is None
    assert check([replace(rows[0], text="1234"), *rows[1:]]) is None
    strong = provider.recognize.return_value
    weak = [*strong[:2], replace(strong[2], confidence=.92), strong[3]]
    provider.recognize.side_effect = [weak, strong[2:]]
    weak_full = [rows[1], replace(rows[2], confidence=.91), rows[3]]
    assert check(weak_full)[0]["dark_elixir"]["value"] == 113
    provider.recognize.side_effect = [weak, [replace(strong[2], text="999")]]
    assert check(weak_full) is None


@pytest.mark.parametrize("fault", ["", "crop", "native", "weak", "low_crop", "misaligned",
                                   "missing", "other", "double", "version", "malformed"])
def test_split_dark_balance_requires_independent_complete_reads(tmp_path, fault):
    from unittest.mock import Mock
    from autococ.vision import OCRText, ScreenshotRecognizer
    from autococ.home_evidence import RESOURCE_ROIS

    reader = ScreenshotRecognizer(provider=Mock())
    reader.client_version = "18.647.5" if fault == "version" else "19.32.21"
    rows = [OCRText(str(i+111), .99, roi) for i, roi in enumerate(RESOURCE_ROIS.values())]
    rows[2] = replace(rows[2], text="345001")
    native = replace(rows[2], text="345002" if fault == "native" else "345001")
    reader._native_amount = Mock(return_value=None if fault == "missing" else (native, {}))
    full = [*rows[:2], rows[3],
            OCRText("345", .94 if fault == "weak" else .99, (1140, 122, 1178, 148)),
            OCRText("0O1" if fault == "malformed" else "001", .99,
                    (1171, 136 if fault == "misaligned" else 122, 1220, 150))]
    if fault == "other":
        full.pop(0)
    if fault == "double":
        full.append(full[-1])
    crop = [replace(row, bbox=tuple(x*2 for x in row.bbox)) for row in rows]
    if fault == "crop":
        crop[2] = replace(crop[2], text="345002")
    if fault == "low_crop":
        crop[2] = replace(crop[2], confidence=.94)
    reader.provider.recognize.return_value = crop
    result = reader._recheck_home_hud(tmp_path/"hud.png", full, (2560, 1440))
    if fault:
        assert result is None
    else:
        assert result[0]["dark_elixir"]["value"] == 345001 and result[1] == [rows[2]]
        reader._native_amount.assert_called_once_with(tmp_path/"hud.png", 272, 2440, hud=True)


@pytest.mark.parametrize("fault", ["", "weak_native", "native_conflict", "row_conflict", "weak_fixed",
                                   "fixed_conflict", "fixed_box", "missing", "extra", "second_weak"])
def test_split_dark_and_weak_gold_need_a_matching_fixed_line(tmp_path, fault):
    from unittest.mock import Mock
    from autococ.vision import OCRText, ScreenshotRecognizer
    from autococ.home_evidence import RESOURCE_ROIS

    provider = Mock()
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    gold, elixir, dark, gems = RESOURCE_ROIS.values()
    original = [OCRText("1234567", .92, gold), OCRText("1200000", .99, elixir),
                OCRText("345", .98, (1140, 122, 1178, 148)), OCRText("001", .99, (1171, 122, 1220, 150)),
                OCRText("100", .99, gems)]
    if fault == "second_weak":
        original[1] = replace(original[1], confidence=.92)
    native_dark = OCRText("345001", .99, dark)
    native_gold = OCRText("1234568" if fault == "native_conflict" else "1234567",
                          .89 if fault == "weak_native" else .91, gold)
    reader._native_amount = Mock(side_effect=lambda p, center, right, hud: {
        75: (native_gold, {}), 272: (native_dark, {})}.get(center))
    crop = [replace(original[0], text="1234568" if fault == "row_conflict" else "1234567"),
            original[1], native_dark, original[-1]]
    provider.recognize.return_value = [replace(row, bbox=tuple(v*2 for v in row.bbox)) for row in crop]
    region = tuple(v*2 for v in gold)
    fixed = OCRText("1234568" if fault == "fixed_conflict" else "1234567",
                    .94 if fault == "weak_fixed" else .99, gold if fault == "fixed_box" else region)
    provider.recognize_line.return_value = [] if fault == "missing" else [fixed]*(2 if fault == "extra" else 1)
    path = tmp_path/"hud.png"
    result = reader._recheck_home_hud(path, original, (2560, 1440))
    if fault:
        assert result is None
    else:
        assert result[0]["gold"]["value"] == 1234567
        assert result[0]["gold"]["line_verification"]["roi_native"] == list(region)
        assert result[0]["dark_elixir"]["value"] == 345001
        provider.recognize_line.assert_called_once_with(path, region)
