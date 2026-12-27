"""The involuntary second defense is neither a paid search nor the original attack."""
import numpy as np
import pytest

from autococ import campaign_defense as d, defense_review as dr, spectator_review as sr
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot


def outcome(path):
    def row(t, x, y, w=40):
        return dict(text=t, confidence=.999, bbox=[x, y, x+w, y+20])

    rows = [row("防守", 440, 63), row("进攻", 783, 63), row("Fixture", 367, 85),
            row("可获得的战利品", 380, 139), row("已获得的战利品", 750, 139),
            row("100%", 602, 205), row("损耗的部队：", 580, 438), row("回营", 62, 656),
            row("200000", 790, 166), row("300000", 790, 210), row("12000", 790, 252)]
    return SceneSnapshot("settlement", .95, path, dict(ocr=rows, buttons=[], source_resolution=[2560, 1440]))


@pytest.mark.parametrize("case", ["ok", "changed", "reversed", "partial", "claim", "unknown", "weak", "duplicate",
                                  "login", "moved", "footer", "price", "shade", "icon", "button", "dialog"])
def test_return_only_from_the_correct_defenders_complete_result(tmp_path, monkeypatch, case):
    image = np.zeros((720, 1280, 3), np.uint8)
    for top, color in zip((160, 203, 246), ([40, 200, 255], [235, 77, 210], [50, 45, 77])):
        image[top+7:top+31, 756:781] = color
    image[667, 33] = image[675, 130] = [148, 186, 205]
    monkeypatch.setattr(sr, "image_at", lambda _: image)
    frame = outcome(tmp_path/"test.png")
    obs = frame.observations
    rows = obs["ocr"]
    if case == "ok":
        assert sr.outcome(frame, "Fixture") == dict(gold=200000, elixir=300000, dark_elixir=12000)
        return
    if case == "changed":
        rows[2]["text"] = "Other"
    elif case == "reversed":
        rows[0]["text"], rows[1]["text"] = rows[1]["text"], rows[0]["text"]
    elif case == "partial":
        rows[5]["text"] = "95%"
    elif case == "claim":
        obs["battle_reward_claim"] = {}
    elif case == "unknown":
        frame = SceneSnapshot("unknown", .95, frame.screenshot_path, obs)
    elif case == "weak":
        rows[-1]["confidence"] = .97
    elif case == "duplicate":
        rows.append(rows[7])
    elif case == "login":
        rows.append(dict(rows[3], text="切换账号"))
    elif case == "moved":
        rows[7]["bbox"] = [530, 629, 670, 654]
    elif case == "footer":
        rows.append(dict(rows[7], text="更多"))
    elif case == "price":
        rows.append(dict(rows[4], text="购买"))
    elif case == "shade":
        image[667, 33] = 0
    elif case == "icon":
        image[247:280] = 0
    elif case == "button":
        obs["buttons"] = [{}]
    else:
        obs["account_in_use"] = {}
    with pytest.raises(FlowError):
        sr.outcome(frame, "Fixture")


@pytest.mark.parametrize("case", ["ok", "gems", "unknown", "negative", "zero", "unexplained", "different_read"])
def test_second_loss_is_measured_from_the_first_verified_return(monkeypatch, case):
    before = dict(gold=1000000, elixir=2000000, dark_elixir=100000, gems=70)
    after = dict(gold=860000, elixir=1720000, dark_elixir=95000, gems=70)
    total = dict(gold=200000, elixir=350000, dark_elixir=7700)
    evidence = dict(balances=before, spectator=dict(defense_total=total))
    monkeypatch.setattr(d, "inventory", lambda _: after)
    if case == "ok":
        assert dr.final_balances(evidence, None) == after
        assert evidence["second_defense"]["warehouse_debit"] == dict(gold=140000, elixir=280000, dark_elixir=5000)
        assert evidence["balances"] == before
        return
    if case == "gems":
        after["gems"] -= 1
    elif case == "unknown":
        after["gold"] -= 1
    elif case == "negative":
        after["gold"] = -3
    elif case == "zero":
        after["dark_elixir"] = before["dark_elixir"]
    elif case == "unexplained":
        total["gold"] = 130000
    else:
        evidence["second_defense"] = {"balances": before}
    with pytest.raises(FlowError):
        dr.final_balances(evidence, None)


def test_new_observation_requires_separate_review(tmp_path):
    assert dr.last_stage(tmp_path) == d.LOG_IDLE
    directory = tmp_path/"siege-sample"
    directory.mkdir()
    (directory/"sample.json").touch()
    assert dr.last_stage(tmp_path) == d.SPECTATOR
