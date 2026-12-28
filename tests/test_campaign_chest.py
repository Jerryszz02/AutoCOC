"""Only a current, cost-free closed chest can authorize a single strike."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autococ import campaign_chest as b, tool_campaign as c
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot


@pytest.fixture
def frame(monkeypatch, tmp_path):
    shot = tmp_path/"frame.png"
    shot.write_bytes(b"synthetic")
    monkeypatch.setattr(b, "image_at", lambda path: object())
    monkeypatch.setattr(b.rewards, "_score", lambda *a: .999)
    monkeypatch.setattr(b.rewards, "_hammers", lambda image: (4, [.3]*4))
    rows = [dict(text="点击！", bbox=[594, 162, 662, 202], confidence=.99),
            dict(text="普通", bbox=[604, 513, 656, 548], confidence=.99)]
    return SceneSnapshot("unknown", 0., shot, dict(ocr=rows, buttons=[], source_resolution=[2560, 1440]))


@pytest.mark.parametrize("issue", ["ok", "rare", "delayed", "rare4", "weak", "offer", "宝石", "跳过", "登录", "确认",
                                  "free", "title", "location", "extra", "template", "zero", "missing", "overlay"])
def test_closed_chest_only(frame, issue, monkeypatch):
    obs = frame.observations
    if issue in ("rare", "rare4"):
        obs["ocr"][1]["text"] = "稀有"
    if issue == "delayed":
        obs["ocr"].append(dict(text="跳过", bbox=[1172, 640, 1213, 665], confidence=.99))
    if issue in ("ok", "rare", "delayed"):
        if issue == "rare":
            monkeypatch.setattr(b.rewards, "_hammers", lambda image: (3, [0, .3, .3, .3]))
        proof = b.chest(frame)
        assert proof["remaining"] == (3 if issue == "rare" else 4)
        assert proof["button"]["point"] == [640, 390]
        return
    if issue == "weak":
        obs["ocr"][0]["confidence"] = .81
    elif issue == "offer":
        obs["buttons"] = [dict(name="purchase")]
    elif issue == "title":
        obs["ocr"][0]["text"] = "点击购买"
    elif issue == "location":
        obs["ocr"][0]["bbox"] = [0, 0, 50, 100]
    elif issue == "extra":
        obs["ocr"] *= 2
    elif issue == "template":
        monkeypatch.setattr(b.rewards, "_score", lambda *a: .97)
    elif issue in ("zero", "missing"):
        monkeypatch.setattr(b.rewards, "_hammers", lambda image: (0, [0]*4) if issue == "zero" else None)
    elif issue == "overlay":
        obs["account_in_use"] = {}
    elif issue != "rare4":
        obs["ocr"].append(dict(obs["ocr"][0], text=issue))
    with pytest.raises(FlowError):
        b.chest(frame)


@pytest.mark.parametrize("issue", ["ok", "skip", "mismatch", "duplicate", "crash", "downgrade"])
def test_each_explicit_step_is_exclusive(tmp_path, frame, issue, monkeypatch):
    root = tmp_path/"ledger"
    folder = root/"review-test"
    session = Mock(directory=folder/"chest-4", client_version="19.32.21", action_count=0, _uncertain_input=False)
    session.directory.mkdir(parents=True)
    session.events_path = session.directory/"events.jsonl"
    session.config.ocr = None
    evidence = dict(run="test", pending="pending")
    monkeypatch.setattr(b.recovery, "pending", lambda *a: "pending")
    monkeypatch.setattr(b, "ChestRecognizer", lambda *a: SimpleNamespace())
    monkeypatch.setattr(b.time, "sleep", lambda *a: None)
    proof = b.chest(frame)
    second = dict(proof, sha256="b"*64)
    if issue == "mismatch":
        second["remaining"] = 3
    if issue == "duplicate":
        second = proof
    session.observe.side_effect = [SimpleNamespace(observations=dict(battle_reward=row, observed_at_monotonic=t))
                                   for t, row in enumerate([proof, second])]*2
    name = "chest-3" if issue == "skip" else "chest-4"
    intent = folder/f"{name}-intent.json"
    returned = folder/f"{name}-returned.json"

    def act(snapshot, point, *, reason):
        assert intent.exists() and reason == b.STRIKE
        if issue == "crash":
            raise OSError()
        session.action_count = 1
        session.events_path.write_bytes(b"ok")

    session.tap.side_effect = act
    if issue == "ok":
        assert b.strike(session, root, evidence, name, "ordinary")["pending"]
        assert returned.exists() and session.tap.call_count == 1
    else:
        with pytest.raises((OSError, FlowError)):
            b.strike(session, root, evidence, name, "rare" if issue == "downgrade" else "ordinary")
        assert not returned.exists()
    if issue in ("ok", "crash"):
        with pytest.raises(FileExistsError):
            b.strike(session, root, evidence, name, "ordinary")
        assert session.tap.call_count == 1
    else:
        assert not intent.exists() and not session.tap.called


@pytest.mark.parametrize("name", ["chest-5", "chest-0", "chest--1", "chest-4", "chest-1"])
def test_no_arbitrary_stages_or_model_authorizations(name):
    with pytest.raises(FlowError):
        c.run(name, Path("missing"), live=True, reviewed="invalid", allow_games=name in b.STAGES)


@pytest.mark.parametrize("change", ["motion", "blink", "pay", "weak", "wrong", "extra", "overlay", "empty"])
def test_motion_only_allows_waiting(frame, monkeypatch, change):
    obs = frame.observations
    if change == "motion":
        monkeypatch.setattr(b.rewards, "_score", lambda _, label, roi: .78 if "ordinary" in label else 1.)
    else:
        obs["ocr"].pop(0)
    if change == "pay":
        obs["ocr"].append(dict(obs["ocr"][0], text="购买"))
    if change == "extra":
        obs["buttons"] = [dict(name="retry")]
    if change == "weak":
        obs["ocr"][0]["confidence"] = .4
    if change == "overlay":
        obs["event_panel"] = {}
    if change == "empty":
        obs["ocr"].clear()
    if change == "wrong":
        monkeypatch.setattr(b.rewards, "_score", lambda *a: .31)
    with pytest.raises(FlowError):
        b.chest(frame)
    if change in ("motion", "blink"):
        assert b.animation(frame) == dict(rarity="ordinary", remaining=4, sha256=c.digest(frame.screenshot_path))
    else:
        with pytest.raises(FlowError):
            b.animation(frame)


@pytest.mark.parametrize("case", ["pair", "none", "count", "rarity", "repeat"])
def test_motion_breaks_consecutive_pair(tmp_path, monkeypatch, frame, case):
    root = tmp_path/"ledger"
    folder = root/"review-test"
    session = Mock(directory=folder/"chest-4", client_version="19.32.21", action_count=0, _uncertain_input=False)
    session.directory.mkdir(parents=True)
    session.events_path = session.directory/"events.jsonl"
    monkeypatch.setattr(b.recovery, "pending", lambda *a: "pending")
    monkeypatch.setattr(b, "ChestRecognizer", lambda *a: SimpleNamespace())
    monkeypatch.setattr(b.time, "sleep", lambda *a: None)
    frames = []
    for i in range(b.MAX_VIEWS):
        proof = dict(b.chest(frame), sha256=str(i)*64)
        obs = dict(observed_at_monotonic=i)
        if i%2 and not (case == "pair" and i == 3):
            obs["chest_animation"] = dict(remaining=3 if case == "count" else 4,
                                          rarity="rare" if case == "rarity" else "ordinary")
            obs["repeated_pixels"] = case == "repeat"
        else:
            obs["battle_reward"] = proof
        frames.append(SimpleNamespace(observations=obs))
    session.observe.side_effect = frames

    def act(snapshot, point, *, reason):
        session.action_count = 1
        session.events_path.write_bytes(b"ok")

    session.tap.side_effect = act
    evidence = dict(run="test", pending="pending")
    if case == "pair":
        b.strike(session, root, evidence, "chest-4", "ordinary")
        assert session.tap.call_count == 1 and session.tap.call_args.args[0] is frames[3]
        items = c.read(folder/"chest-4-intent.json")["frames"]
        assert [item["captured"] for item in items] == [2, 3]
    else:
        with pytest.raises(FlowError):
            b.strike(session, root, evidence, "chest-4", "ordinary")
        assert not session.tap.called and session.observe.call_count == (8 if case == "none" else 2)


@pytest.mark.parametrize("change", ["ok", "overlay", "label", "login", "count", "old", "unknown"])
def test_chest_idle_reuses_only_the_dialog_and_checks_dimming(monkeypatch, frame, change):
    import numpy as np
    rng = np.random.default_rng(5)
    ref = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    dark = (ref*.4).astype(np.uint8)
    monkeypatch.setattr(b, "image_at", lambda path: dark)
    monkeypatch.setattr(b.rewards, "_hammers", lambda image: (3 if change == "count" else 4, []))
    retry = dict(text="重新载入游戏", confidence=.999, bbox=[330, 406, 430, 430])
    obs = frame.observations
    obs["buttons"] = [dict(retry, name="retry", point=[380, 418])]
    rows = obs["ocr"]
    rows.extend([dict(retry, text="提示信息", bbox=[330, 290, 415, 324]),
                 dict(retry, text="因为太久没有进行操作，您已断开连接。", bbox=[330, 333, 648, 358]),
                 retry, dict(retry, text="跳过", bbox=[1172, 640, 1213, 665])])
    modal = SceneSnapshot("disconnected", .95, frame.screenshot_path, obs)
    if change == "ok":
        assert b.chest_idle_point(modal, (ref, dark)) == [380, 418]
        return
    if change == "login":
        rows[2]["text"] = "切换账号"
    if change == "overlay":
        obs["account_in_use"] = {}
    if change == "label":
        rows[-1]["text"] = "支付"
    if change == "unknown":
        rows.append(dict(retry, text="其他"))
    with pytest.raises(FlowError):
        b.chest_idle_point(modal, (ref, np.flipud(dark) if change == "old" else dark))


@pytest.mark.parametrize("kind", ["input_prepared", "input_unknown", "input_returned", "tap"])
def test_unstruck_rejects_any_prior_input(tmp_path, kind):
    directory = tmp_path/("chest-4-"+"a"*32)
    directory.mkdir()
    (directory/"events.jsonl").write_text(json.dumps(dict(kind=kind)))
    with pytest.raises(FlowError):
        b._unstruck(tmp_path, {}, 0, before_reload=True)


@pytest.mark.parametrize("dy,dx,allowed", [(-14, 1, True), (-18, 0, True), (-14, 5, False),
                                           (-24, 0, False), (-28, 0, False), (2, 0, False), (0, 0, False)])
def test_rising_template_does_not_move_the_click(monkeypatch, dy, dx, allowed):
    import numpy as np
    template = np.random.default_rng(6).integers(0, 256, (230, 240, 3), dtype=np.uint8)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[260+dy:490+dy, 520+dx:760+dx] = template
    monkeypatch.setattr(b.cv2, "imread", lambda *a: template)
    assert b._rising(image, "rare") is allowed


def test_bounce_without_stable_proof_can_only_wait(frame, monkeypatch):
    monkeypatch.setattr(b.rewards, "_score", lambda _, name, roi: .54 if "ordinary" in name else 1.)
    monkeypatch.setattr(b, "_expanded", lambda *a: False)
    monkeypatch.setattr(b, "_rising", lambda *a: True)
    assert "button" not in b.animation(frame)
    with pytest.raises(FlowError):
        b.chest(frame)
    monkeypatch.setattr(b, "_rising", lambda *a: False)
    with pytest.raises(FlowError):
        b.animation(frame)


@pytest.mark.parametrize("issue", ["trim", "label", "regular", "high", "shift", "short", "stationary", "cost"])
def test_trim_never_authorizes_strike(monkeypatch, frame, issue):
    rows = frame.observations["ocr"]
    if issue != "label":
        rows.pop(0)
    rows.append(dict(text="宝石" if issue == "cost" else "12", confidence=.9 if issue == "high" else .77,
                     bbox=[655 if issue == "shift" else 707, 284, 768, 300 if issue == "short" else 391]))
    score = .999 if issue == "stationary" else .53
    monkeypatch.setattr(b.rewards, "_score", lambda _, name, roi: score if "ordinary" in name else 1.)
    monkeypatch.setattr(b, "_expanded", lambda *a: issue != "regular")
    monkeypatch.setattr(b, "_rising", lambda *a: False)
    with pytest.raises(FlowError):
        b.chest(frame)
    if issue == "trim":
        assert "button" not in b.animation(frame)
    else:
        with pytest.raises(FlowError):
            b.animation(frame)


@pytest.mark.parametrize("issue", ["ok", "footer", "shifted_footer", "paid", "offer", "amount", "choice", "other", "weak", "button",
                                  "duplicate", "shift", "changed", "missing", "overlay"])
def test_only_same_ore_result_can_continue(frame, monkeypatch, issue):
    import numpy as np
    image = np.random.default_rng(32).integers(60, 224, (720, 1280, 3), dtype=np.uint8)
    image[:, :, 1] = 30
    image[605:663, 559:741] = [10, 240, 50]
    image[620:645, 636:665] = 235
    original = image.copy()
    monkeypatch.setattr(b, "image_at", lambda path: image)
    rows = [dict(text="璀璨矿石", confidence=.999, bbox=[604, 198, 695, 232]),
            dict(text="30", confidence=.999, bbox=[633, 476, 674, 508]),
            dict(text="继续", confidence=1., bbox=[627, 620, 672, 650])]
    frame.observations["ocr"] = rows
    if issue in ("footer", "shifted_footer"):
        box = [1172, 640, 1213, 665] if issue == "footer" else rows[2]["bbox"]
        rows.append(dict(rows[2], text="跳过", bbox=box))
    if issue in ("ok", "footer"):
        proof = b._ore_result(frame, (original, 30))
        assert proof["amount"] == 30 and proof["button"]["point"] == [650, 634]
        assert proof["inventory_verified"] is False
        return
    if issue == "paid":
        rows[2]["text"] = "购买"
    elif issue == "offer":
        rows.append(dict(rows[2], text="宝石"))
    elif issue == "amount":
        rows[1]["text"] = "31"
    elif issue == "choice":
        rows[2]["text"] = "选择一项奖励"
    elif issue == "other":
        rows[0]["text"] = "星辉矿石"
    elif issue == "weak":
        rows[1]["confidence"] = .89
    elif issue == "button":
        monkeypatch.setattr(b.rewards, "_score", lambda *a: .8)
    elif issue == "duplicate":
        image[300:358, 220:402] = [10, 240, 50]
    elif issue == "shift":
        rows[2]["bbox"] = [500, 400, 600, 450]
    elif issue == "changed":
        original[250:470, 512:770] = np.flipud(image[250:470, 512:770])
    elif issue == "missing":
        image[600:670] = 0
    elif issue == "overlay":
        frame.observations["account_in_use"] = {}
    with pytest.raises(FlowError):
        b._ore_result(frame, (original, 30))


@pytest.mark.parametrize("fault", ["", "symbol", "number", "fee", "use", "choice", "wrong", "title", "weak",
                                   "hint", "shape", "badge", "icon", "colour", "moved", "changed", "reference",
                                   "repeat", "covered", "dialog", "extra", "template", "duplicate", "missing"])
def test_potion_continuation_only_accepts_the_same_bottle_and_information_icon(frame, monkeypatch, fault):
    import cv2
    import numpy as np

    image = np.random.default_rng(23).integers(20, 90, (720, 1280, 3), dtype=np.uint8)
    image[605:663, 559:741] = [10, 240, 50]
    image[620:645, 636:665] = 235
    colour = lambda h: cv2.cvtColor(np.array([[[h, 200, 220]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[313:393, 590:640] = colour(22)
    image[320:388, 651:701] = colour(156)
    badge = image[292:317, 710:735]
    badge[:] = colour(102)
    for y in (0, 20):
        for x in (0, 20):
            badge[y:y+5, x:x+5] = 0
    badge[4:9, 10:15] = 255
    badge[4, 10:14] = 0
    badge[11:20, 10:15] = 255
    original = image.copy()
    monkeypatch.setattr(b, "image_at", lambda path: image)
    rows = [dict(text="研究药水", confidence=.999, bbox=[604, 198, 695, 232]),
            dict(text="i", confidence=.99, bbox=[712, 292, 732, 318]),
            dict(text="继续", confidence=1., bbox=[627, 620, 672, 650])]
    frame.observations["ocr"] = rows
    reference = (original, b.POTION)
    if fault == "symbol":
        rows[1]["text"] = "!"
    if fault == "number":
        rows[1].update(text="1", confidence=.81)
    if fault in ("", "symbol", "number"):
        result = b._potion_result(frame, reference)
        assert result["button"]["point"] == [650, 634] and result["item"] == b.POTION
        assert result["amount"] is None and result["inventory_verified"] is False
        return
    if fault in ("fee", "use", "choice"):
        rows[2]["text"] = {"fee": "购买", "use": "使用", "choice": "选择奖励"}[fault]
    if fault == "wrong":
        rows[0]["text"] = "训练药水"
    if fault == "title":
        rows[0]["confidence"] = .98
    if fault == "weak":
        rows[2]["confidence"] = .9
    if fault == "hint":
        rows[1]["text"] = "5"
    if fault == "shape":
        badge[4:9] = 0
    if fault == "badge":
        badge[:] = 0
    if fault == "icon":
        rows[1]["bbox"] = [609, 482, 627, 495]
    if fault == "colour":
        image[320:388, 651:701] = 0
    if fault == "moved":
        rows[2]["bbox"] = [700, 610, 750, 640]
    if fault == "changed":
        original[290:438, 560:709] = np.flipud(image[290:438, 560:709])
    if fault == "reference":
        reference = (original, 50)
    if fault == "repeat":
        frame.observations["repeated_pixels"] = True
    if fault == "covered":
        frame.observations["cloud_cover"] = dict(obscured=True)
    if fault == "dialog":
        frame.observations["account_in_use"] = {}
    if fault == "extra":
        rows.append(dict(rows[2], text="宝石"))
    if fault == "template":
        monkeypatch.setattr(b.rewards, "_score", lambda *a: .6)
    if fault == "duplicate":
        image[300:358, 220:402] = [10, 240, 50]
    if fault == "missing":
        image[600:670] = 0
    with pytest.raises(FlowError):
        b._potion_result(frame, reference)
