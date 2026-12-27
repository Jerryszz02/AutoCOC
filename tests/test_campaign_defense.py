"""Synthetic inputs for post-settlement navigation. No device, network or local account."""
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import campaign_defense as d, tool_campaign as c
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot

VALUES = dict(gold=2222, elixir=11, dark_elixir=8, gems=50)


def menu(path):
    rows = [dict(text=str(VALUES[k]), bbox=[1120, y, 1200, y+23], confidence=.998)
            for k, y in zip(d.recovery.HUD, (22, 72, 120))]
    buttons = [dict(name=name, point=[145, y], confidence=.998)
               for name, y in (("find_match_regular", 515), ("edit_army", 678))]
    return SceneSnapshot("search", .92, path, dict(mode="regular", search_cost_gold=d.recovery.PRICE,
                                                   source_resolution=[2560, 1440], ocr=rows, buttons=buttons))


@pytest.mark.parametrize("issue", ["ok", "repeated", "wrong_page", "price", "mode", "amount", "missing", "icon",
                                    "low", "login", "button", "overlay", "cost", "shift", "cloud", "resolution"])
def test_only_the_distinct_battle_log_button(tmp_path, monkeypatch, issue):
    image = np.random.default_rng(7).integers(0, 190, (720, 1280, 3), dtype=np.uint8)
    image[137:176, 86:110] = 230
    ref = image.copy()
    frame = menu(tmp_path/"frame.png")
    o = frame.observations
    monkeypatch.setattr(d, "image_at", lambda _: image)
    if issue == "ok":
        assert d.point(frame, d.LOG, dict(balances=VALUES), dict(menu=ref)) == [108, 160]
        return
    if issue == "repeated":
        o["repeated_pixels"] = True
    elif issue == "wrong_page":
        frame = SceneSnapshot("enemy_village", .99, frame.screenshot_path, o)
    elif issue == "price":
        o["search_cost_gold"] += 1
    elif issue == "mode":
        o["mode"] = "ranked"
    elif issue == "amount":
        o["ocr"][0]["text"] = "2221"
    elif issue == "missing":
        o["ocr"].pop()
    elif issue == "icon":
        image[135:182, 80:120] = 200
    elif issue == "low":
        o["ocr"][1]["confidence"] = .7
    elif issue == "login":
        o["ocr"].append({"text": "其他设备登录"})
    elif issue == "button":
        o["buttons"][0]["point"] = [108, 160]
    elif issue == "overlay":
        o["account_in_use"] = {}
    elif issue == "cost":
        o["ocr"].append({"text": "宝 石"})
    elif issue == "shift":
        ref[22:100, 8:495] = 0
    elif issue == "cloud":
        o["cloud_cover"] = {"obscured": True}
    elif issue == "resolution":
        o["source_resolution"] = [1280, 720]
    with pytest.raises(FlowError):
        d.point(frame, d.LOG, dict(balances=VALUES), dict(menu=ref))


@pytest.mark.parametrize("change", ["ok", "mismatch", "fake_shade", "background"])
def test_idle_requires_same_home_and_gem_panel(tmp_path, monkeypatch, change):
    village = np.random.default_rng(12).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    dialog = (village*.4).astype(np.uint8)
    image = dialog.copy()
    if change == "mismatch":
        image[164:201, 1090:1225] = 55
    if change == "fake_shade":
        image = village
    if change == "background":
        image[51:84, 120:240] = 5
    monkeypatch.setattr(d.recovery, "reload_point", lambda frame: [380, 419])
    monkeypatch.setattr(d, "image_at", lambda _: image)
    frame = SceneSnapshot("disconnected", .95, tmp_path/"frame.png", {})
    refs = dict(village=village, dialog=dialog)
    if change == "ok":
        assert d.point(frame, d.IDLE, {}, refs) == [380, 419]
    else:
        with pytest.raises(FlowError):
            d.point(frame, d.IDLE, {}, refs)


@pytest.mark.parametrize("change", ["ok", "same", "late", "earlier", "different"])
def test_unique_concordant_pair(change):
    item = dict(sha256="a", captured=2, point=[108, 160])
    other = dict(item, sha256="b", captured=3)
    if change == "ok":
        assert d.pair([item, other]) == item["point"]
        return
    if change == "same":
        other["sha256"] = "a"
    elif change == "late":
        other["captured"] += 14
    elif change == "earlier":
        other["captured"] = 1
    else:
        other["point"] = [195, 519]
    with pytest.raises(FlowError):
        d.pair([item, other])


@pytest.mark.parametrize("stage", d.STAGES)
def test_ambiguous_input_has_no_retry(tmp_path, monkeypatch, stage):
    folder = tmp_path/"review-test"
    folder.mkdir()
    session = Mock(directory=folder/"session")
    monkeypatch.setattr(d.recovery, "pending", lambda *_: "same")
    evidence = dict(pending="same", run="test")
    counter = iter(range(4))

    def item(*a):
        i = next(counter)
        return dict(captured=i, sha256=str(i), point=[108, 160])

    monkeypatch.setattr(d, "item", item)
    session.tap.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        d.inspect(session, tmp_path, evidence, stage, {})
    assert (folder/f"{stage}-intent.json").is_file()
    assert not (folder/f"{stage}-returned.json").exists()
    with pytest.raises(FileExistsError):
        d.inspect(session, tmp_path, evidence, stage, {})
    session.tap.assert_called_once()


@pytest.mark.parametrize("stage", d.STAGES)
@pytest.mark.parametrize("option", ["allow_scout", "allow_games", "games", "project_frames", "unpaid", "replace_failed"])
def test_deny_other_modes(tmp_path, stage, option, monkeypatch):
    monkeypatch.setattr(c, "directory", lambda: tmp_path)
    with pytest.raises(FlowError):
        c.run(stage, tmp_path/"unused", check_ledger=True, **{option: True})


@pytest.mark.parametrize("stage", d.STAGES)
def test_cannot_tap_unrelated_target(stage):
    s = object.__new__(d.DefenseSession)
    s.stage = stage
    s.target = [108, 160]
    s.last_snapshot = SceneSnapshot(d.SCENES[stage], .99, None, {})
    with pytest.raises(FlowError):
        s.tap(s.last_snapshot, [195, 519], reason=d.REASONS[stage])
    with pytest.raises(FlowError):
        s.tap(s.last_snapshot, s.target, reason="Search")
