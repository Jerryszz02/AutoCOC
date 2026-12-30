"""League recap recovery has a single free action, separate from any search."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import league_menu as league, account_guard as c
from autococ.scene import SceneSnapshot


def recap(monkeypatch):
    image = np.zeros((720, 1280, 3), np.uint8)
    crop = image[50:95, 1215:1260]
    crop[1:43, :44] = (15, 25, 210)
    crop[6:38, 5:39] = 0
    yy, xx = np.mgrid[:45, :45]
    cross = (abs(xx-yy) <= 2) | (abs(xx+yy-44) <= 2)
    crop[cross & (yy >= 6) & (yy < 38)] = 255
    monkeypatch.setattr(league, "image_at", lambda path: image)
    words = ["X", "联赛介绍", "总榜单", "我的部落", "本期联赛相关信息介绍", "本次联赛奖励已准备完毕！",
             "12", "图标", "返回", "下一页"]
    ocr = [dict(bbox=area, text=word, confidence=.98) for word, (_, area) in zip(words, league.FIELDS, strict=True)]
    obs = dict(buttons=[], ocr=ocr, source_resolution=[2560, 1440], baseline_resolution=[1280, 720])
    return SceneSnapshot("unknown", 0, Path("page.png"), obs), image


def test_recap_matches_only_this_menu_and_an_independent_close(monkeypatch):
    frame, image = recap(monkeypatch)
    point, text = league.panel(frame)
    assert point == [1237, 72]
    verified = replace(frame, scene="league_recap", confidence=.98)
    assert league.panel(verified) == (point, text)
    frame.observations["ocr"].pop(7)
    assert league.panel(frame, entering=True)[0] == point
    with pytest.raises(c.Refused):
        league.panel(frame)


@pytest.mark.parametrize("change", ["cross", "absent", "button", "buttons", "resolution", "repeated", "cloud",
                                    "conflict", "dialog", "payment", "tap", "body", "confidence", "duplicate",
                                    "next", "x_color", "x_shape", "x_shift", "account", "disconnect"])
def test_other_controls_and_risky_overlays_are_rejected(monkeypatch, change):
    frame, image = recap(monkeypatch)
    obs = frame.observations
    rows = obs["ocr"]
    if change == "cross":
        rows[0]["text"] = "+"
    if change == "absent":
        rows.pop()
    if change == "button":
        rows[0]["bbox"] = (955, 100, 990, 140)
    if change == "buttons":
        obs["buttons"] = [{"name": "confirm"}]
    if change == "resolution":
        obs["source_resolution"] = [1280, 720]
    if change == "repeated":
        obs["repeated_pixels"] = True
    if change == "cloud":
        obs["cloud_cover"] = {"obscured": True}
    if change == "conflict":
        obs["account_in_use"] = {}
    if change == "dialog":
        obs["surrender_dialog"] = {}
    if change == "payment":
        rows[1]["text"] = "联赛支付"
    if change == "tap":
        rows[7]["text"] = "领取"
    if change == "body":
        rows[5]["text"] = "本次充值奖励已准备完毕！"
    if change == "confidence":
        rows[2]["confidence"] = .94
    if change == "duplicate":
        rows[-1] = rows[0]
    if change == "next":
        rows[-1]["text"] = "去购买"
    if change == "x_color":
        image[:, :, 2] = 0
    if change == "x_shape":
        image[56:88, 1220:1254] = 0
        image[65:75, 1221:1253] = 255
    if change == "x_shift":
        image[:] = np.roll(image, 35, axis=0)
    if change == "account":
        frame = replace(frame, scene="account_in_use")
    if change == "disconnect":
        frame = replace(frame, scene="disconnected")
    with pytest.raises((c.Refused, ValueError)):
        league.panel(frame)
