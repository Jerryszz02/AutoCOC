from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from autococ.config import load_config
from autococ.errors import CapabilityUnavailable, FlowError
from autococ.objectives import resource_progress
from autococ.plans import load_library, preview, save_library
from autococ.queue_lock import run_lock
from autococ.reporting import TaskResult
from autococ.routine_config import GoalConfig, RoutineConfig, TaskSpec
from autococ.single_round import SingleRunner, prepare_queue, template


def test_full_or_numeric():
    goal = GoalConfig(resource_targets={"gold": 100}, full_resources=("elixir",))
    frame = SimpleNamespace(scene="village", confidence=1, screenshot_path=Path("test"),
        observations={"resources": {"gold": 99, "elixir": 50}, "resource_source": "village_inventory",
                      "resource_capacities": {"elixir": 50}})
    task = TaskSpec("farm", "resources", goal=goal)
    assert not resource_progress(frame, task).completed
    assert resource_progress(frame, replace(task, goal=replace(goal, match_any=True))).completed
    frame.observations["resource_capacities"].clear()
    with pytest.raises(CapabilityUnavailable):
        resource_progress(frame, task)


def test_named_plans(tmp_path):
    path = tmp_path / "plans.json"
    plans = [RoutineConfig((TaskSpec("gather", "collect"),), name="早间"),
             template(1), RoutineConfig((TaskSpec("a", "resources", goal=GoalConfig(battles=2)),
                 TaskSpec("b", "resources", goal=GoalConfig(full_resources=("gold",)))), name="晚间")]
    save_library(path, {plan.name: plan for plan in plans})
    assert list(load_library(path).values()) == plans
    assert "0 金币" in preview(plans[0])
    assert "1,800 金币" in preview(plans[1])
    assert "2 场" in preview(plans[2]) and "金币满仓" in preview(plans[2])


def test_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with run_lock(), pytest.raises(FlowError):
        with run_lock():
            pytest.fail()
    with run_lock():
        pass


@pytest.mark.parametrize("gold,goal,expected,reason", [
    (3600, GoalConfig(battles=2), 2, "goal_reached"),
    (1800, GoalConfig(battles=2), 1, "task_limit_reached"),
    (3600, GoalConfig(resource_targets={"gold": 100}), 0, "goal_reached"),
    (3600, GoalConfig(resource_targets={"gold": 120}), 2, "goal_reached"),
])
def test_goal_before_next_charge(tmp_path, monkeypatch, gold, goal, expected, reason):
    from autococ import daily, flow
    config = load_config(Path(__file__).parents[1] / "config.example.toml")
    routine = RoutineConfig((TaskSpec("farm", "resources", max_battles=2, goal=goal),), max_gold=gold)
    cfg = prepare_queue(replace(config, routine=routine, runtime=replace(config.runtime, dry_run=True)))
    runner = SingleRunner(replace(cfg, runtime=replace(cfg.runtime, dry_run=False, report_dir=tmp_path)), None, "test")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    runner.balance = {"gold": 100}
    frame = SimpleNamespace(scene="village", confidence=1, screenshot_path=tmp_path/"test.png",
        observations={"resources": runner.balance, "resource_source": "village_inventory", "village_type": "home"})
    session = SimpleNamespace(last_snapshot=frame, begin_task=lambda: None, deadline=time.monotonic()+900,
                              task_deadline=time.monotonic()+600, events_path=None, close=lambda: None)
    runner.session_factory = lambda *args, **kw: session
    runner._record_event = lambda *args: True
    monkeypatch.setattr(daily, "read_progress", lambda s, t: resource_progress(frame, t))
    monkeypatch.setattr(flow, "return_to_village", lambda s: frame)
    calls = []

    def handle(task):
        def run(s):
            calls.append(task)
            if task == "battle":
                s.searches_left -= 1
                runner.balance["gold"] += 10
            return TaskResult(task, "succeeded", "ok", evidence=[frame.screenshot_path], metrics={"returned_home": True, "rounds_completed": 1, "inventory_reconciled": True})
        return run

    runner._handler = handle
    stats = runner.run_routine(cfg.routine)
    assert calls == ["launch"] + ["battle"] * expected
    assert stats.task_results[-1].reason == reason
    assert stats.battles_completed == expected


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


def test_single_edge_requires_long_supported_upper_sweep(monkeypatch):
    import cv2
    import numpy as np
    from autococ import terrain
    image = np.full((720, 1280, 3), (50, 115, 77), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    cv2.line(image, (300, 275), (500, 125), (25, 40, 180), 2)
    assert not terrain.find_line_deployment_edges("single")
    edges = terrain.find_line_deployment_edges("single", first_only=True)
    assert len(edges) == 2 and all(e["edge"] == 0 for e in edges)
    image[:] = 0
    assert not terrain.find_line_deployment_edges("empty", first_only=True)


def test_blue_floor_requires_supported_ridge(monkeypatch):
    import cv2
    import numpy as np
    from autococ import terrain

    image = np.full((1440, 2560, 3), (180, 135, 5), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    assert terrain.blue_floor_probe("blank", (1280, 720)) is None
    cv2.line(image, (740, 435), (820, 375), (105, 85, 104), 2)
    assert terrain.blue_floor_probe("short", (1280, 720)) is None
    cv2.line(image, (740, 435), (900, 315), (105, 85, 104), 2)
    result = terrain.blue_floor_probe("line", (1280, 720))
    x, y = result["point"]
    assert 465 <= y + .75 * x <= 480
    assert result["evidence"]["columns"] >= 108


def test_pale_tile_probe_requires_distinct_sides_and_clear_point(monkeypatch):
    import cv2
    import numpy as np
    from autococ import terrain

    image = np.full((1440, 2560, 3), (187, 214, 157), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    cv2.line(image, (600, 442), (800, 292), (90, 113, 200), 2)
    assert terrain.blue_floor_probe("same-side", (1280, 720)) is None
    cv2.fillConvexPoly(image, np.array([(600, 444), (800, 294), (800, 530), (600, 530)]),
                       (157, 187, 157))
    result = terrain.blue_floor_probe("two-sides", (1280, 720))
    assert result["evidence"]["method"] == "pale_tile_ridge"
    assert result["evidence"]["columns"] >= 95
    x, y = result["point"]
    assert 422 < y + .75 * x < 430
    cv2.line(image, (546, 442), (746, 292), (0, 0, 0), 16)
    assert terrain.blue_floor_probe("covered", (1280, 720)) is None


def test_warm_floor_requires_long_ridge_tint_change_and_clear_exterior(monkeypatch):
    import cv2
    import numpy as np
    from autococ import terrain

    image = np.full((1440, 2560, 3), (156, 191, 214), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    cv2.line(image, (600, 501), (800, 351), (76, 96, 236), 2)
    assert terrain.blue_floor_probe("same-side", (1280, 720)) is None
    cv2.fillConvexPoly(image, np.array([(600, 503), (660, 458), (660, 530), (600, 530)]),
                       (138, 165, 218))
    assert terrain.blue_floor_probe("too-short", (1280, 720)) is None
    cv2.fillConvexPoly(image, np.array([(600, 503), (800, 353), (800, 530), (600, 530)]),
                       (138, 165, 218))
    result = terrain.blue_floor_probe("warm", (1280, 720))
    assert result["evidence"]["method"] == "warm_tile_ridge"
    assert result["evidence"]["columns"] >= 90
    x, y = result["point"]
    assert 452 < y + .75 * x < 458
    cv2.line(image, (546, 501), (746, 351), (0, 0, 0), 16)
    assert terrain.blue_floor_probe("covered", (1280, 720)) is None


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


def test_western_corner_needs_dark_clear_exterior_and_strong_local_ridge():
    import cv2
    import numpy as np
    from autococ import terrain

    image = np.full((1440, 2560, 3), (104, 91, 53), dtype=np.uint8)
    cv2.fillConvexPoly(image, np.array([(320, 716), (560, 536), (560, 750), (320, 750)]),
                       (78, 75, 82))
    cv2.line(image, (320, 714), (560, 534), (28, 35, 170), 2)
    probe = terrain._fragmented_ridge_probe(image, (1280, 720))
    assert probe["evidence"]["local_columns"] >= 70
    assert 160 <= probe["point"][0] <= 227 and 304 <= probe["point"][1] <= 360
    cv2.line(image, (290, 714), (530, 534), (220, 220, 220), 25)
    assert terrain._fragmented_ridge_probe(image, (1280, 720)) is None


def test_fragmented_ridge_needs_local_support_and_matching_exterior(monkeypatch):
    import cv2
    import numpy as np
    from autococ import terrain

    image = np.full((1440, 2560, 3), (58, 58, 58), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    cv2.fillConvexPoly(image, np.array([(420, 679), (1020, 229), (1020, 700), (420, 700)]),
                       (55, 55, 89))
    for x in range(420, 1020, 60):
        y = 994 - x * 3 // 4
        cv2.line(image, (x, y), (x + 32, y - 24), (30, 32, 162), 2)
    assert terrain.blue_floor_probe("scattered", (1280, 720)) is None
    cv2.line(image, (640, 514), (820, 379), (30, 32, 162), 2)
    result = terrain.blue_floor_probe("supported", (1280, 720))
    assert result["evidence"]["method"] == "fragmented_ridge"
    assert result["evidence"]["columns"] >= 300
    assert result["evidence"]["local_columns"] >= 63
    cv2.line(image, (382, 679), (982, 229), (111, 111, 111), 22)
    assert terrain.blue_floor_probe("mismatch", (1280, 720)) is None
    image[:] = (76, 25, 37)
    cv2.fillConvexPoly(image, np.array([(420, 679), (1020, 229), (1020, 700), (420, 700)]),
                       (67, 29, 60))
    cv2.line(image, (420, 679), (1020, 229), (30, 32, 162), 2)
    result = terrain.blue_floor_probe("narrow", (1280, 720))
    assert result["evidence"]["offset"] == 28
    cv2.line(image, (392, 679), (992, 229), (0, 0, 0), 10)
    assert terrain.blue_floor_probe("blocked", (1280, 720)) is None


def test_first_edge_rejects_parallel_road_and_interior_at_both_scales():
    from autococ.deployment import _first_edge_in_field

    for scale in (1, 2):
        def valid(*points):
            terrain = [{"edge": 0, "point": [x * scale, y * scale]} for x, y in points]
            return _first_edge_in_field(terrain, (1280 * scale, 720 * scale))

        assert valid((213, 209), (181, 234))
        assert not valid((244, 163), (191, 202))
        assert not valid((278, 141), (226, 177))
        assert not valid((432, 175), (342, 245))
        assert not valid((213, 209), (191, 202))


def test_dark_floor_requires_clear_narrow_strip_matching_the_edge(monkeypatch):
    import cv2
    import numpy as np
    from autococ import terrain

    image = np.full((1440, 2560, 3), (89, 91, 58), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    cv2.line(image, (640, 516), (900, 321), (42, 40, 160), 2)
    assert terrain.blue_floor_probe("no-shift", (1280, 720)) is None
    cv2.fillConvexPoly(image, np.array([(640, 518), (900, 323), (900, 540), (640, 540)]),
                       (72, 72, 78))
    result = terrain.blue_floor_probe("dark", (1280, 720))
    assert result["evidence"]["method"] == "dark_tile_ridge"
    assert result["evidence"]["columns"] >= 95
    x, y = result["point"]
    assert 484 < y + .75 * x < 490
    cv2.line(image, (610, 516), (870, 321), (150, 130, 95), 10)
    assert terrain.blue_floor_probe("decorated", (1280, 720)) is None
    cv2.line(image, (610, 516), (870, 321), (0, 0, 0), 24)
    assert terrain.blue_floor_probe("covered", (1280, 720)) is None


def test_western_grass_corner_needs_extra_clearance_and_stays_below_hud(monkeypatch):
    import numpy as np
    from autococ import terrain

    image = np.zeros((1440, 2560, 3), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    patch = np.full((56, 56, 3), (40, 170, 130), dtype=np.uint8)
    patch[::4] += 25
    image[320:376, 280:336] = patch
    image[650:682, 290:322] = patch[:32, :32]
    assert terrain.outer_grass_probe("hud-or-small", (1280, 720)) is None
    image[636:692, 278:334] = patch
    x, y = terrain.outer_grass_probe("corner", (1280, 720))["point"]
    assert 140 <= x <= 230 and 275 <= y <= 350 and 412 <= y + .75 * x <= 450
    image[:] = 0
    image[704:760, 192:248] = patch
    x, y = terrain.outer_grass_probe("far-corner", (1280, 720))["point"]
    assert 105 <= x < 124 and 352 <= y < 380 and 412 <= y + .75 * x <= 450
    image[:] = 0
    image[720:776, 152:208] = patch
    assert terrain.outer_grass_probe("outside-map", (1280, 720)) is None


def test_grass_probe_ranks_only_textured_candidates(monkeypatch):
    import numpy as np
    from autococ import terrain

    image = np.zeros((1440, 2560, 3), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    image[420:520, 460:560] = (35, 166, 160)
    assert terrain.outer_grass_probe("flat", (1280, 720)) is None
    image[358:398, 640:680] = (35, 166, 160)
    image[358:398:4, 640:680] += 25
    result = terrain.outer_grass_probe("smaller", (1280, 720))
    x, y = result["point"]
    assert 320 <= x < 340 and 179 <= y < 199
    assert 2 <= result["evidence"]["texture"] <= 26


def test_small_grass_probe_excludes_flat_ground_and_interior(monkeypatch):
    import numpy as np
    from autococ import terrain

    image = np.full((1440, 2560, 3), (35, 166, 160), dtype=np.uint8)
    monkeypatch.setattr(terrain, "read_frame", lambda path: image)
    assert terrain.outer_grass_probe("flat", (1280, 720)) is None
    image[:] = 0
    patch = np.full((40, 40, 3), (35, 166, 160), dtype=np.uint8)
    patch[::4] += 25
    image[400:440, 900:940] = patch
    assert terrain.outer_grass_probe("inner", (1280, 720)) is None
    image[370:410, 580:620] = patch
    x, y = terrain.outer_grass_probe("outer", (1280, 720))["point"]
    assert 412 <= y + .75 * x <= 450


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


def test_grass_ridge_requires_same_exterior_patch_and_boundary_twice(monkeypatch):
    import cv2
    import numpy as np
    from autococ import terrain

    def frame(*, length=165, offset=0, shift=0, inside=(46, 150, 160)):
        result = np.zeros((1440, 2560, 3), dtype=np.uint8)
        y, x = np.indices((380, 500))
        diff = y + 200 + .75 * (x + 550) - 970 - offset
        roi = result[200:580, 550:1050]
        roi[diff > 0] = inside
        roi[diff <= 0] = (45, 175, 135)
        roi[(abs(diff) < 1.3) & (x > 245) & (x < 245 + length)] = (34, 52, 232)
        # Only a small patch is textured. An unrelated red roof is not enough.
        roi[91:128:4, 233+shift:270+shift] += 25
        return result

    images = {"prior": frame(), "now": frame(), "short": frame(length=78),
              "motion": frame(offset=15), "decoration": frame(inside=(45, 175, 135)),
              "changed": frame(shift=70), "scaled": cv2.resize(frame(), (1280, 720))}
    images["blocked"] = images["now"].copy()
    images["blocked"][270:350, 770:840] = (0, 0, 0)
    monkeypatch.setattr(terrain, "read_frame", images.__getitem__)
    for name in ("prior", "short", "motion", "decoration", "blocked", "changed", "scaled"):
        assert terrain.grass_ridge_probe("prior", name, (1280, 720)) is None
    result = terrain.grass_ridge_probe("prior", "now", (1280, 720))
    x, y = result["point"]
    assert 390 <= x <= 415 and 140 < y < 170
    assert result["evidence"]["method"] == "grass_ridge"
    assert result["evidence"]["columns"] >= 108
    assert result["evidence"]["previous_frame"] == "prior"
