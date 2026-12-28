"""Synthetic 19.32.21 geometry. No account data, screenshots or devices."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autococ import images
from autococ.clan_games_scene import Reading, observed_board, observed_progress, read_panel
from autococ.clan_games_scene import observed_detail
from autococ.scene import SceneSnapshot
from autococ.clan_games_navigation import confirm_display_timer


def row(text, bbox):
    return {"text": text, "bbox": bbox, "confidence": .99}


@pytest.fixture
def board(monkeypatch):
    ocr = [
        row("部落竞赛", [154, 26, 340, 112]), row("挑战", [478, 34, 516, 60]),
        row("部落", [646, 32, 686, 62]), row("奖励", [816, 34, 854, 60]),
        row("剩余时间：", [207, 541, 285, 562]), row("2天23小时", [166, 558, 333, 604]),
        row("您的积分", [207, 612, 282, 636]), row("1,700 / 8,000", [189, 636, 334, 663]),
        row("0/5", [526, 266, 567, 288]), row("部落积分", [500, 607, 650, 642]),
        row("7000/30000", [690, 620, 795, 651]), row("0/2", [1200, 538, 1253, 568]),
        row("15分钟", [1120, 320, 1190, 345]),
    ]
    for y in (276, 471):
        for x in (546, 701, 856, 1011):
            if (x, y) != (546, 276):
                ocr.append(row("300", [x-14, y-14, x+40, y+14]))
    frame = SceneSnapshot("unknown", .10, Path("synthetic.png"), dict(
        ocr=ocr, baseline_resolution=[1280, 720], source_resolution=[2560, 1440]))
    hsv = np.zeros((720, 1280, 3), np.uint8)
    hsv[20:85, 420:570] = (30, 9, 232)
    hsv[20:85, 590:910] = (18, 42, 121)
    hsv[135:300, 481:611] = (24, 152, 234)
    hsv[148:253, 493:598] = (110, 65, 200)

    def source(path):
        assert path == frame.screenshot_path
        return cv2.resize(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (2560, 1440),
                          interpolation=cv2.INTER_NEAREST)

    monkeypatch.setattr(images, "read_frame", source)
    return frame, ocr, hsv


def test_icon_progress_is_not_a_challenge_definition(board):
    frame, ocr, _ = board
    assert observed_board(frame) == read_panel(frame, None) == Reading("active", 1700, 8000, 255600, progress=0)
    assert observed_progress(frame) == (0, 5)
    ocr[8]["text"] = "3 / 12"
    ocr[5]["text"] = "1天5小时"
    assert observed_progress(frame) == (3, 12)
    assert observed_board(frame) == Reading("active", 1700, 8000, 104400, progress=3)


@pytest.mark.parametrize("text,confidence,ok", [("5小时51分钟", .99, True),
                                                ("5小时15分钟", .99, False), ("5小时51分钟", .91, False)])
def test_second_timer_read_needs_confirmation_at_physical_scale(board, text, confidence, ok):
    frame, ocr, _ = board
    ocr.extend([row("放弃", [896, 350, 939, 380]), row("5小时 51分钟", [696, 346, 810, 376])])
    ocr[-1]["confidence"] = .939

    def reread(image, roi):
        assert image == frame.screenshot_path and roi == (1392, 692, 1620, 752)
        return [SimpleNamespace(text=text, confidence=confidence)]

    new = confirm_display_timer(frame, SimpleNamespace(recognize_line=reread))
    assert (new is not frame) == ok
    assert ocr[-1]["confidence"] == .939


@pytest.mark.parametrize("fault", ["", "mixed", "partial", "numeric", "complete", "duplicate",
                                   "dialog", "timer", "overlay", "offer", "score"])
def test_red_slot_is_passive_and_never_active(board, fault):
    from autococ.clan_games_scene import red_counter
    from autococ.clan_games_navigation import Navigator, panel
    from autococ.errors import FlowError

    frame, ocr, hsv = board
    hsv[135:300, 481:611] = (3, 191, 218)
    hsv[148:253, 493:598] = (110, 65, 200)
    if fault == "mixed":
        hsv[156:187, 602:609] = (24, 152, 234)
    if fault == "partial":
        hsv[156:250, 482:489] = 0
    if fault == "numeric":
        ocr[8]["text"] = "200"
    if fault == "complete":
        ocr[8]["text"] = "5/5"
    if fault == "duplicate":
        ocr.append(ocr[8].copy())
    if fault == "dialog":
        ocr.append(row("确认", [515, 410, 595, 436]))
    if fault == "timer":
        ocr[5]["text"] = "0分钟"
    if fault == "overlay":
        ocr.append(row("放弃", [886, 319, 964, 371]))
    if fault == "offer":
        ocr.append(row("宝石续时", [682, 402, 784, 445]))
    if fault == "score":
        ocr[7]["confidence"] = .81
    if not fault:
        assert panel(frame) and read_panel(frame, None) == Reading("red_card", 1700, 8000, 255600)
        assert red_counter(frame) == (0, 5)
    else:
        assert observed_board(frame) is None and red_counter(frame) is None
    assert observed_progress(frame) is None and observed_detail(frame) is None
    with pytest.raises(FlowError):
        Navigator(SimpleNamespace(last_snapshot=frame), None, []).inspect_current(frame)


def test_plain_award_cards_never_supply_progress(board):
    frame, ocr, hsv = board
    ocr[8]["text"] = "200"
    hsv[135:300, 481:611] = (0, 0, 122)
    assert observed_board(frame) == Reading("board", 1700, 8000, 255600)
    assert observed_progress(frame) is None


@pytest.mark.parametrize("fault", ["none", "active", "valid_conflict", "weak", "different", "clock",
                                    "misplaced", "overlay", "missing", "duplicate", "high", "label"])
def test_native_counter_recheck_is_passive_and_requires_agreement(board, monkeypatch, fault):
    from autococ import clan_games_navigation as nav

    frame, ocr, hsv = board
    if fault != "active":
        ocr[8]["text"] = "200"
        hsv[135:300, 481:611] = (0, 0, 122)
    ocr[5].update(text="1天13小时", confidence=.93)
    ocr[7].update(text="33000/0000", confidence=.87)
    if fault == "valid_conflict":
        ocr[7]["text"] = "3800/10000"
    elif fault == "misplaced":
        ocr[7]["bbox"] = [125, 636, 334, 663]
    elif fault == "overlay":
        ocr.append(row("确认", [760, 215, 798, 238]))
    elif fault == "duplicate":
        ocr.append(ocr[7].copy())
    elif fault == "high":
        ocr[7]["confidence"] = .99
    elif fault == "label":
        ocr[6]["confidence"] = .89
    original = ocr[7].copy()
    source = np.zeros((1440, 2560, 3), np.uint8)
    source[:, ::3] = 255
    monkeypatch.setattr(nav, "read_frame", lambda path: source)

    def read(img):
        if fault == "missing":
            return []
        if img.shape[0] > 70:
            text = "1天12小时" if fault == "clock" else "1天13小时"
        else:
            text = "3400/10000" if fault == "different" and img.ndim == 2 else "3300/10000"
        return [SimpleNamespace(text=text, confidence=.97 if fault == "weak" else .999)]

    result = nav.confirm_board_counters(frame, SimpleNamespace(recognize_line_image=read))
    assert ocr[7] == original
    if fault == "none":
        assert observed_board(result) == Reading("board", 3300, 10000, 133200)
        assert not observed_progress(result)
    else:
        assert result is frame


@pytest.mark.parametrize("change", ["none", "payment", "fake_red", "target", "wrong_button", "expired", "other"])
def test_active_task_summary_never_becomes_an_actionable_card(board, change):
    frame, ocr, hsv = board
    del ocr[13:16]
    ocr.extend([
        row("连战连捷", [801, 128, 872, 152]), row("在联机模式中连胜5场。", [750, 192, 912, 213]),
        row("800", [696, 296, 751, 326]), row("5小时54分钟", [695, 344, 818, 378]),
        row("放弃", [896, 350, 939, 380])])
    if change != "fake_red":
        hsv[303:385, 840:995] = (0, 230, 210)
    if change == "payment":
        ocr.append(row("使用宝石", [650, 460, 715, 495]))
    elif change == "target":
        ocr[8]["text"] = "0/6"
    elif change == "wrong_button":
        ocr[-1]["text"] = "开始挑战"
    elif change == "expired":
        ocr[-2]["text"] = "0秒"
    elif change == "other":
        ocr[-4]["text"] = "在联机模式中累计胜利5场。"
    assert observed_board(frame) is None and observed_progress(frame) is None
    result = observed_detail(frame)
    if change not in {"none", "other"}:
        assert result is None
    else:
        assert result == dict(objective="win_streak" if change == "none" else "unsupported",
                              progress=0, target=5, points=800, countdown=21240, personal_score=1700,
                              personal_cap=8000)


@pytest.mark.parametrize("index,value", [
    (0, "活动"), (1, "部落"), (2, "挑战"), (3, "领奖"),
    (4, "挑战剩余时间"), (5, "0秒"), (5, "3天25小时"), (6, "部落积分"),
    (7, "1700"), (7, "8001/8000"), (8, "5/5"), (8, "0/0"), (8, "300"), (13, "2/3"),
])
def test_missing_or_contradictory_anchor(board, index, value):
    frame, ocr, _ = board
    ocr[index]["text"] = value
    assert observed_board(frame) is observed_progress(frame) is None


@pytest.mark.parametrize("case", ["rewards", "clan", "inactive", "gray", "partial", "duplicate",
                                   "low_confidence", "payment", "detail", "resolution", "other_scene"])
def test_untrusted_visuals_are_not_inspectable(board, case):
    frame, ocr, image = board
    if case == "rewards":
        image[20:85, 760:910] = (30, 9, 232)
    elif case == "clan":
        image[20:85, 590:740] = (30, 9, 232)
    elif case == "inactive":
        image[20:85, 420:570] = (18, 42, 121)
    elif case == "gray":
        image[135:300, 481:611] = (0, 0, 110)
    elif case == "partial":
        image[135:300, 481:490] = 0
    elif case == "duplicate":
        ocr.append(row("1/100", [145, 640, 180, 670]))
    elif case == "low_confidence":
        ocr[8]["confidence"] = .91
    elif case == "payment":
        ocr.append(row("使用宝石", [620, 350, 800, 390]))
    elif case == "detail":
        ocr.append(row("挑战详情", [620, 350, 800, 390]))
    elif case == "resolution":
        frame.observations["source_resolution"] = [1280, 720]
    elif case == "other_scene":
        frame = SceneSnapshot("disconnected", .99, frame.screenshot_path, frame.observations)
    assert observed_board(frame) is observed_progress(frame) is None
