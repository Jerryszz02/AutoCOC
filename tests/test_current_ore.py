"""Reject ambiguous or stale positions, especially the former Equipment button."""
from types import SimpleNamespace as NS
import time
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import current_ore as ore
from autococ.desktop import stop_summary, task_reason
from autococ.errors import ConfigError, FlowError
from autococ.images import read_template
from test_task_dispatch import device, offline, only, tk_host, window


def tile(name):
    return read_template(ore._TEMPLATES / f"ore_{name}_19_32_21.png")


@pytest.mark.parametrize("scale", ["far", "near", "start", "reconnect", "defense"])
def test_two_landmarks_unique_no_touch_under_capture_bubble(scale):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[181:203, 720:738] = tile(scale + "_roof")
    assert not ore._roof(image, dict(ocr=[]))
    image[176:193, 725:749] = tile(scale + "_chimney")
    assert ore._roof(image, dict(ocr=[]))["point"] == [730, 192]
    assert not ore._roof(image, dict(ocr=[], collectibles=[dict(bbox=[724, 182, 756, 210])]))
    assert not ore._roof(image, dict(ocr=[dict(text="升级", bbox=[600, 600, 640, 625])]))
    image[260:282, 460:478] = tile(scale + "_roof")
    assert not ore._roof(image, dict(ocr=[]))


def test_equipment_icon_label_and_two_separate_upgrade_controls():
    image = np.zeros((720, 1280, 3), np.uint8)
    rows = [dict(text=t, bbox=[x, y, x + 45, y + 12], confidence=1) for t, x, y in
            (("铁匠铺（10级", 561, 473), ("信息", 410, 582), ("升级", 540, 582),
             ("升级", 681, 582), ("装备", 821, 582))]
    image[527:575, 683:735] = tile("equipment")
    assert not ore._menu(image, dict(ocr=rows))
    image[527:575, 823:875] = tile("equipment")
    assert not ore._menu(image, dict(ocr=rows))
    image[527:575, 683:735] = 0
    assert ore._menu(image, dict(ocr=rows))["point"] == [848, 551]
    for row in rows:
        assert not ore._menu(image, dict(ocr=[r for r in rows if r is not row]))
    assert not ore._menu(image, dict(ocr=rows + [rows[-1]]))


@pytest.mark.parametrize(("box", "confidence", "valid"), [
    ([502, 460, 716, 500], .986, True), ([513, 463, 716, 498], .961, True),
    ([502, 460, 716, 500], .89, False), ([502, 460, 686, 500], .99, False),
    ([502, 460, 716, 530], .99, False), ([461, 460, 716, 500], .99, False),
])
def test_blacksmith_title_after_reconnect_stays_above_complete_menu(box, confidence, valid):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[527:575, 823:875] = tile("equipment")
    rows = [dict(text=t, bbox=[x, 582, x + 42, 614], confidence=.999)
            for t, x in (("信息", 411), ("升级", 550), ("升级", 690), ("装备", 828))]
    title = dict(text="铁匠铺（10级", bbox=box, confidence=confidence)
    assert bool(ore._menu(image, dict(ocr=[title, *rows]))) == valid
    assert not ore._menu(image, dict(ocr=[title, *rows[1:]]))
    assert not ore._menu(image, dict(ocr=[title, title, *rows]))


@pytest.mark.parametrize("case", [
    "wide", "ascii", "low", "wrong_name", "wrong_level", "partial", "no_icon", "moved",
    "bad_name_mask", "bad_level_mask", "wrong_menu", "duplicate",
])
def test_title_text_and_independent_glyphs_for_reconnect_menu(case):
    image = np.zeros((720, 1280, 3), np.uint8)
    glyphs = tile("title")
    if case != "bad_name_mask":
        image[467:492, 547:622] = glyphs[:, :75]
    if case != "bad_level_mask":
        image[467:492, 648:682] = glyphs[:, 75:]
    if case != "no_icon":
        image[527:575, 823:875] = tile("equipment")
    rows = [dict(text=t, bbox=[x, 582, x + 42, 614], confidence=.999)
            for t, x in (("信息", 411), ("升级", 550), ("升级", 690), ("装备", 828))]
    text = {"wrong_name": "英雄殿堂(10级", "wrong_level": "铁匠铺(11级", "partial": "铁匠铺(10",
            "wide": "铁匠铺（10级"}.get(case, "铁匠铺(10级")
    row = dict(text=text, bbox=[503, 460, 685 if case == "moved" else 716, 500],
               confidence=.89 if case == "low" else .927)
    if case == "wrong_menu":
        rows.pop(1)
    rows += [row] * (2 if case == "duplicate" else 1)
    assert bool(ore._menu(image, dict(ocr=rows))) == (case in ("wide", "ascii"))


@pytest.mark.parametrize("fault", ["stale", "changed", "identical", "occluded", "valid"])
def test_current_pair_only(monkeypatch, fault):
    t = time.monotonic() - (15 if fault == "stale" else 3)
    session = Mock(expected_balance={})
    session.last_snapshot = NS(observations={})
    session.observe.return_value = session.last_snapshot
    monkeypatch.setattr(ore, "inventory", lambda _: {})
    monkeypatch.setattr(ore, "_home", lambda _: True)
    def item(i):
        return dict(point=[848, 551], frame=str(i), frame_id=i, captured=t + i)
    last = 1 if fault == "identical" else 2
    reads = [item(1), item(last), item(3 if fault == "changed" else last)]
    monkeypatch.setattr(ore, "_proof", Mock(side_effect=[None] * 10 if fault == "occluded" else reads))
    if fault == "valid":
        ore._open(session, ore._menu, "menu", t + 60)
        session.tap.assert_called_once_with(session.last_snapshot, (848, 551), reason="menu")
    else:
        with pytest.raises(FlowError):
            ore._open(session, ore._menu, "menu", t + 60)
        session.tap.assert_not_called()


@pytest.mark.parametrize("case", ["late", "never", "no_time", "changed", "moved", "clears_after_veto", "late_deadline"])
def test_roof_can_wait_for_two_new_clear_frames_within_task_time(monkeypatch, case):
    clock = [0]
    session = Mock(expected_balance={})
    monkeypatch.setattr(ore.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ore, "inventory", lambda _: {})
    monkeypatch.setattr(ore, "_home", lambda _: case != "changed" or clock[0] < 33)
    monkeypatch.setattr(ore, "_looks_selected", lambda _: False)

    def observe(label):
        clock[0] += 3
        session.last_snapshot = NS(observations={}, number=clock[0] // 3)
        return session.last_snapshot

    def proof(frame, detector):
        i = frame.number
        if ((i in (9, 12, 13) and case != "never")
                or (i in (31, 32) and case in ("clears_after_veto", "late_deadline"))):
            return dict(frame=str(i), frame_id=i, point=[739, 175], captured=clock[0] - 1)

    session.observe.side_effect = observe
    monkeypatch.setattr(ore, "_proof", proof)
    veto = Mock(return_value=case != "moved")
    if case in ("clears_after_veto", "late_deadline"):
        veto.side_effect = [False, True]
    monkeypatch.setattr(ore, "_clear_approach", veto)
    if case in ("late", "clears_after_veto"):
        pair = ore._open(session, ore._roof, "map", 180)
        expected = [12, 13] if case == "late" else [31, 32]
        assert [p["frame_id"] for p in pair] == expected
        session.tap.assert_called_once_with(session.last_snapshot, (739, 175), reason="map")
        assert veto.call_count == (1 if case == "late" else 2)
    else:
        with pytest.raises(FlowError):
            end = {"no_time": 75, "late_deadline": 135}.get(case, 180)
            ore._open(session, ore._roof, "map", end)
        assert session.observe.call_count == {"changed": 11, "no_time": 10, "moved": 42}.get(case, 30)
        assert veto.call_count == int(case in ("moved", "late_deadline"))
        session.tap.assert_not_called()


@pytest.mark.parametrize("case", ["transient", "persistent", "changed", "popup", "account", "other_base"])
def test_unknown_shop_animation_resets_both_position_proofs(monkeypatch, case):
    session = Mock(expected_balance={"gems": 8})
    now = [0]
    monkeypatch.setattr(ore.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ore, "_home", lambda f: f.scene == "village")
    monkeypatch.setattr(ore, "_looks_selected", lambda _: False)
    monkeypatch.setattr(ore, "inventory", lambda _: session.expected_balance)
    monkeypatch.setattr("autococ.vision.recognize_village_type",
                        lambda *a, **k: {"type": "builder" if case == "other_base" else "home"})
    monkeypatch.setattr(ore, "_proof", lambda f, _: dict(
        frame=str(f.index), frame_id=f.index, captured=f.index, point=[710, 551]))

    def observe(label):
        now[0] += 1
        i = now[0]
        resources = dict(gold=None, elixir=None, dark_elixir=None, gems=7 if case == "changed" else None)
        rows = [dict(text="建造", confidence=1, bbox=[1170, 665, 1230, 700])]
        if case == "popup":
            rows.append(dict(text="确认购买"))
        session.last_snapshot = NS(scene="unknown" if i == 2 or case == "persistent" else "village",
                                   index=i, screenshot_path=str(i), observations=dict(
                                       frame_id=str(i), resources=resources, ocr=rows,
                                       account_in_use=True if case == "account" else None))
        return session.last_snapshot

    session.observe.side_effect = observe
    if case == "transient":
        assert [x["frame_id"] for x in ore._open(session, ore._menu, "menu", 180)] == [3, 4]
        session.tap.assert_called_once_with(session.last_snapshot, (710, 551), reason="menu")
    else:
        with pytest.raises(FlowError):
            ore._open(session, ore._menu, "menu", 180)
        assert now[0] == (5 if case == "persistent" else 2)
        session.tap.assert_not_called()


@pytest.mark.parametrize("case", ["missing", "persistent", "changed", "wrong_home", "menu"])
def test_incomplete_gem_read_never_supplies_an_ore_position(monkeypatch, case):
    expected = dict(gold=100, elixir=120, dark_elixir=55, gems=22)
    session = Mock(expected_balance=expected)
    monkeypatch.setattr(ore, "_home", lambda f: f.index != 2 or case != "wrong_home")
    monkeypatch.setattr(ore, "_looks_selected", lambda _: False)
    monkeypatch.setattr(ore, "_clear_approach", Mock(return_value=True))
    clock = [0]
    monkeypatch.setattr(ore.time, "monotonic", lambda: clock[0])

    def balance(f):
        values = f.observations["resources"]
        if values["gems"] is None:
            raise FlowError("Main village inventory unverified")
        return values

    def observe(label):
        clock[0] += 1
        i = clock[0]
        values = dict(expected)
        if i == 2 or case == "persistent" and i > 2:
            values["gems"] = None
            if case == "changed":
                values["gold"] += 1
        session.last_snapshot = NS(index=i, observations=dict(resources=values))
        return session.last_snapshot

    monkeypatch.setattr(ore, "inventory", balance)
    monkeypatch.setattr(ore, "_proof", lambda f, _: dict(
        frame=str(f.index), frame_id=f.index, captured=f.index, point=[734, 186]))
    session.observe.side_effect = observe
    if case == "missing":
        pair = ore._open(session, ore._roof, "map", 180)
        assert [p["frame_id"] for p in pair] == [3, 4]
        session.tap.assert_called_once()
    else:
        with pytest.raises(FlowError):
            ore._open(session, ore._menu if case == "menu" else ore._roof, "map", 180)
        assert session.observe.call_count == (4 if case == "persistent" else 2)
        session.tap.assert_not_called()


def test_motion_around_roof_vetoes_even_with_visible_roof():
    a = np.zeros((1440, 2560, 3), np.uint8)
    b = a.copy()
    b[:50] = 255
    b[335:343, 1450:1458] = 255
    assert not ore._moving(a, b, [739, 175])
    b[300:345, 1422:1450] = 200
    assert ore._moving(a, b, [739, 175])
    assert ore._moving(b, a, [739, 175])


def test_moving_unit_below_the_roof_also_vetoes_the_tap():
    a = np.zeros((1440, 2560, 3), np.uint8)
    b = a.copy()
    b[390:408, 1460:1482] = 220
    assert ore._moving(a, b, [736, 181])
    assert ore._moving(b, a, [736, 181])
    assert not ore._moving(b, b, [736, 181])


@pytest.mark.parametrize("fault", ["blocked", "new_motion", "stale", "duplicate", "menu", "clear"])
def test_map_tap_requires_clear_approach_and_final_veto(tmp_path, monkeypatch, fault):
    from autococ import device_reader
    import cv2

    group = 0
    session = Mock(expected_balance={}, evidence_budget=None)
    image = np.zeros((1440, 2560, 3), np.uint8)
    obstruction = image.copy()
    obstruction[300:345, 1422:1450] = 200
    monkeypatch.setattr(ore, "inventory", lambda _: {})
    monkeypatch.setattr(ore, "_home", lambda _: True)
    monkeypatch.setattr(ore, "_looks_selected", lambda _: False)
    monkeypatch.setattr(device_reader, "_check_home", Mock())
    monkeypatch.setattr(ore, "_roof", Mock(return_value=dict(scale="start", point=[739, 175])))

    def observe(label):
        nonlocal group
        group += 1
        path = tmp_path / f"{group}.png"
        pixels = obstruction if fault == "blocked" and group % 2 else image
        cv2.imencode(".png", pixels)[1].tofile(str(path))
        rows = [dict(text="强化英雄", bbox=[536, 584, 610, 612])] if fault == "menu" else []
        session.last_snapshot = NS(screenshot_path=path, observations=dict(
            ocr=rows, frame_id=str(group), observed_at_monotonic=time.monotonic() - 1))
        return session.last_snapshot

    def fresh(path):
        now = time.monotonic()
        px = obstruction if fault == "new_motion" else image.copy()
        px[90:96, 40:46] = 200
        cv2.imencode(".png", px)[1].tofile(str(path))
        return NS(path=path, width=2560, height=1440, requested_at_monotonic=now - (3 if fault == "stale" else 0),
                  frame_id=str(group) if fault == "duplicate" else "veto-" + str(group))

    session.observe.side_effect = observe
    session.capture.capture_screenshot_artifact.side_effect = fresh
    if fault == "clear":
        ore._open(session, ore._roof, "map", time.monotonic() + 60)
        session.tap.assert_called_once_with(session.last_snapshot, (739, 175), reason="map")
        assert session.capture.capture_screenshot_artifact.call_count == 1
    else:
        with pytest.raises(FlowError):
            ore._open(session, ore._roof, "map", time.monotonic() + 60)
        session.tap.assert_not_called()
        if fault in ("blocked", "menu"):
            session.capture.capture_screenshot_artifact.assert_not_called()


def test_already_selected_requires_the_same_complete_menu(monkeypatch):
    session = Mock(expected_balance={})
    session.observe.return_value = NS(observations={})
    monkeypatch.setattr(ore, "inventory", lambda _: {})
    monkeypatch.setattr(ore, "_home", lambda _: True)
    monkeypatch.setattr(ore, "_looks_selected", lambda _: True)
    proof = Mock(return_value=None)
    monkeypatch.setattr(ore, "_proof", proof)
    with pytest.raises(FlowError):
        ore._open(session, ore._roof, "map", time.monotonic() + 30)
    proof.return_value = dict(point=[848, 551])
    assert ore._open(session, ore._roof, "map", time.monotonic() + 30) == []
    assert all(call.args[1] is ore._menu for call in proof.call_args_list)
    session.tap.assert_not_called()


@pytest.mark.parametrize("case", ["animation", "forever", "conflict", "other", "interrupted"])
def test_ignore_only_initial_zoom_and_require_consecutive_complete_readings(monkeypatch, case):
    zoom = NS(scene="unknown", observations=dict(ocr=[dict(text="英雄装备")]))
    page = NS(scene="popup", observations=dict(ore_inventory={"ores": True}))
    session = Mock()
    session.observe.side_effect = {
        "animation": [zoom, zoom, page, page], "forever": [zoom] * 4, "interrupted": [page, zoom],
        "other": [NS(scene="unknown", observations={})], "conflict": [page, page]}[case]
    monkeypatch.setattr(ore.time, "sleep", lambda _: None)
    monkeypatch.setattr(ore, "read_ore_inventory_snapshot", Mock(return_value={"valid": True}))
    verify = Mock(return_value=None if case == "conflict" else {"pair": True})
    monkeypatch.setattr(ore, "verify_stable_ore_inventory", verify)
    if case == "animation":
        assert ore._read_pair(session, time.monotonic() + 10) == (page, {"pair": True})
        verify.assert_called_once()
    else:
        with pytest.raises(FlowError):
            ore._read_pair(session, time.monotonic() + 10)
    session.tap.assert_not_called()


@pytest.mark.parametrize(("case", "count"), [
    ("ok", 2), ("gap", 4), ("two_gaps", 4), ("keeps_missing", 3),
    ("changed", 2), ("wrong_scene", 2), ("reused", 2), ("same_pixels", 2), ("deadline", 0),
])
def test_return_home_requires_a_new_complete_pair_after_missing_gems(monkeypatch, case, count):
    expected = dict(gold=100, elixir=120, dark_elixir=55, gems=22)
    session = Mock(expected_balance=expected)
    monkeypatch.setattr(ore, "_home", lambda f: f.scene == "village")
    monkeypatch.setattr(ore, "inventory", lambda f: f.observations["resources"])
    monkeypatch.setattr(ore, "_sha256", lambda p: p)
    missing = {"gap": [2], "two_gaps": [1, 2], "keeps_missing": [1, 2, 3]}.get(case, [])

    def snapshot(i):
        stock = dict(expected)
        if i in missing:
            stock["gems"] = None
        elif i == 2 and case == "changed":
            stock["gems"] -= 1
        return NS(scene="unknown" if case == "wrong_scene" and i == 2 else "village",
                  screenshot_path=str(i), observations=dict(resources=stock,
                  frame_id="1" if case == "reused" else str(i),
                  repeated_pixels=case == "same_pixels" and i == 2))

    session.last_snapshot = snapshot(1)
    session.observe.side_effect = [snapshot(i) for i in range(2, 6)]
    if case in ("ok", "gap", "two_gaps"):
        result = ore._home_pair(session, time.monotonic() + 90)
        assert [e["frame_id"] for e in result] == [str(count - 1), str(count)]
    else:
        with pytest.raises(FlowError):
            ore._home_pair(session, time.monotonic() + (90 if count else -1))
    assert session.observe.call_count == max(0, count - 1)
    session.tap.assert_not_called()


def test_version_pinned():
    session = Mock(client_version="19.32.21", client_version_code=1)
    with pytest.raises(FlowError):
        ore.read(session, timeout_sec=30)
    session.observe.assert_not_called()


def test_only_independent_visit(window):
    only(window, "train")
    window.add("ore_inventory")
    with pytest.raises(ConfigError, match="单独运行"):
        window.snapshot(live=True).prepare()


def test_ore_dispatch_free_and_balanced(window, device, monkeypatch):
    only(window)
    window.add("ore_inventory")
    result = dict(status="stable_inventory_read", returned_home=True, account_verified=True,
                  home_evidence=[dict(frame="home1"), dict(frame="home2")],
                  inventory=dict(status="stable_inventory_read", ores={
                      "shiny": dict(amount=14108), "glowy": dict(amount=461), "starry": dict(amount=96)}))
    read = Mock(return_value=result)
    monkeypatch.setattr(ore, "read", read)
    stats = device.execute()
    assert not stats.failures, stats.stop_reason
    read.assert_called_once()
    assert not device.calls and device.session.searches_left == 0
    with pytest.raises(FlowError):
        device.session.reserve_search(1800, 0)
    assert stats.provenance["single_round"]["net"] == dict.fromkeys(device.stock, 0)
    task = vars(stats.task_results[-1])
    assert task["metrics"]["account_verified"] and not task["metrics"]["reward_inventory_verified"]
    assert "闪亮 14,108，璀璨 461，星辉 96" in task_reason(task)
    assert task_reason(task) == stop_summary(dict(task_results=[task]))
    assert "14,108" not in task_reason(dict(task, status="failed"))

def test_return_zoom_requires_unique_dual_signatures_and_position(monkeypatch):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[164:186, 729:747] = tile("start_roof")
    image[159:176, 734:758] = tile("start_chimney")
    assert not ore._match(image, "return_roof")
    assert not ore._match(image, "return_chimney")
    monkeypatch.setattr(ore, "_gradient_signature", lambda a: ore._RETURN["roof" if a.shape[0] == 22
                                                                          else "chimney"][-1])
    assert ore._match(image, "return_roof") and ore._match(image, "return_chimney")
    assert not ore._match(np.roll(image, 1, axis=0), "return_roof")
    image[260:282, 460:478] = tile("start_roof")
    assert not ore._match(image, "return_roof")


def test_idle_zoom_requires_both_signatures_and_rejects_duplicates(monkeypatch):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[170:192, 726:744] = tile("near_roof")
    image[165:182, 731:755] = tile("near_chimney")
    assert not ore._match(image, "idle_roof")
    assert not ore._match(image, "idle_chimney")
    monkeypatch.setattr(ore, "_gradient_signature", lambda a: ore._IDLE[
        "roof" if a.shape[0] == 22 else "chimney"][-1])
    assert ore._match(image, "idle_roof") and ore._match(image, "idle_chimney")
    assert not ore._match(np.roll(image, 1, axis=1), "idle_chimney")
    image[260:282, 460:478] = tile("near_roof")
    assert not ore._match(image, "idle_roof")


@pytest.mark.parametrize("view", list(ore._VIEWS))
@pytest.mark.parametrize("landmark", ["roof", "chimney"])
def test_post_battle_zoom_rejects_shifted_duplicate_or_changed_landmark(monkeypatch, view, landmark):
    family, specs = ore._VIEWS[view]
    (x, y), _, _, distance, signature = specs[landmark]
    image = np.zeros((720, 1280, 3), np.uint8)
    part = tile(f"{family}_{landmark}")
    h, w = part.shape[:2]
    image[y:y+h, x:x+w] = part
    name = f"{view}_{landmark}"
    monkeypatch.setattr(ore, "_gradient_signature", lambda _: signature ^ ((1 << (distance + 1)) - 1))
    assert not ore._match(image, name)
    monkeypatch.setattr(ore, "_gradient_signature", lambda _: signature)
    assert ore._match(image, name)
    assert not ore._match(np.roll(image, 1, axis=1), name)
    image[300:300+h, 480:480+w] = part
    assert not ore._match(image, name)


def test_level_eleven_pinned_return_labels_reject_other_pixel_changes():
    image = np.zeros((720, 1280, 3), np.uint8)
    # Each integer is one row of the white lettering only, MSB first.
    for x, y, width, rows in (
            (548, 590, 45, [0x4002000, 0x10403ff80, 0x17fc20080, 0x200030080,
                            0x220020080, 0x600020080, 0xe00020080, 0x23fc20080,
                            0x20001ff80, 0x23f800000, 0x220429880, 0x220448840,
                            0x220c48240, 0x220c0fe00]),
            (689, 589, 42, [0x108020000, 0xd0803fc00, 0x108060c00, 0x3080b1800,
                            0x1d0c00f000, 0x10001f000, 0x1e0700, 0x1fff000000,
                            0x1a00ffc00, 0x332084200, 0xe1c0ffe00, 0x140c084200,
                            0xc3084600, 0x2010c0600])):
        for offset, row in enumerate(rows):
            image[y + offset, x:x + width] = ((row >> np.arange(width - 1, -1, -1)) & 1)[:, None] * 255
    assert ore._level_eleven_labels(image)
    alternate = image.copy()
    alternate[594, 563] = alternate[597:601, 559] = alternate[602, 559] = 0
    alternate[597, 700] = 255
    assert ore._level_eleven_labels(alternate)
    alternate[597, 701] ^= 255
    assert not ore._level_eleven_labels(alternate)
    image[603, 559] = 0
    assert ore._level_eleven_labels(image)
    image[603, 560] ^= 255
    assert not ore._level_eleven_labels(image)
    image[603, 560] ^= 255
    image[597:603, 559] = 0
    image[594, 563] = image[596, 557] = image[598, 585] = 0
    assert ore._level_eleven_labels(image)
    image[597, 559] = 255
    assert not ore._level_eleven_labels(image)
    image[597, 559] = 0
    image[596, 557] = 255
    assert ore._level_eleven_labels(image)
    # The independent cold start and post-reload menus share one extra
    # edge pixel on Equipment. Changes elsewhere must still fail.
    image[597, 721] = 255
    assert ore._level_eleven_labels(image)
    image[599, 710] ^= 255
    assert not ore._level_eleven_labels(image)
    image[599, 710] ^= 255
    image[597, 721] = 0
    image[599, 710] ^= 255
    assert not ore._level_eleven_labels(image)


def test_anvil_requires_the_fixed_position_even_when_its_neighbour_wins():
    scores = np.zeros((59, 494), np.float32)
    scores[25, 311:313] = (.9578, .957)
    assert ore._anvil_score(scores.copy()) == pytest.approx(.957)
    for x, y, value in [(311, 25, .96), (312, 25, .954), (313, 25, .958),
                        (312, 26, .958), (400, 25, .9)]:
        altered = scores.copy()
        altered[y, x] = value
        assert ore._anvil_score(altered) is None


@pytest.mark.parametrize("label", ["铁匠铺(11级)", "铁匠铺（11级)", "铁匠铺(11级）", "铁匠铺（11级"])
def test_eleven_normalizes_only_the_parentheses(label):
    assert ore._eleven_title(label)
    assert not ore._eleven_title(label.replace("11", "10"))
    assert not ore._eleven_title(label + "升级")
    assert not ore._eleven_title(label.replace("铁匠铺", "英雄殿堂"))


def test_only_verified_pet_house_badge_outside_the_menu_is_exempt():
    badge = dict(text="战宠升级", bbox=[939, 400, 992, 422], confidence=.999)
    assert not ore._unsafe_label(badge)
    for text in ["升级", "确认战宠升级", "花费", "购买", "升级战宠"]:
        assert ore._unsafe_label(dict(badge, text=text))
    assert ore._unsafe_label(dict(badge, confidence=.96))
    assert ore._unsafe_label(dict(badge, bbox=[680, 576, 738, 611]))


@pytest.mark.parametrize("text", ["战宠升级", "确认战宠升级", "升级", "购买"])
def test_weak_pet_badge_without_exact_strokes_always_blocks(text):
    image = np.zeros((720, 1280, 3), np.uint8)
    badge = dict(text=text, bbox=[951, 400, 1006, 418], confidence=.96)
    assert ore._unsafe_label(badge, image)
    image[400:417, 951:1006] = 255
    assert ore._unsafe_label(badge, image)
    assert ore._unsafe_label(dict(badge, bbox=[680, 576, 738, 611]), image)


def test_level_eleven_never_uses_the_upgrade_position_based_on_ocr_alone():
    rows = [dict(text="铁匠铺（11级）", bbox=[546, 457, 719, 502], confidence=.95),
            dict(text="信息", bbox=[552, 584, 592, 612], confidence=1),
            dict(text="装备", bbox=[689, 585, 731, 611], confidence=1)]
    image = np.zeros((720, 1280, 3), np.uint8)
    image[527:575, 684:736] = tile("equipment")
    assert not ore._menu(image, dict(ocr=rows))
    rows.append(dict(text="升级", bbox=[678, 584, 731, 611], confidence=1))
    assert not ore._menu(image, dict(ocr=rows))
    rows[0]["text"] = "铁匠铺（10级）"
    assert not ore._menu(image, dict(ocr=rows))
