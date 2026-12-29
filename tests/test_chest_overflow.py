from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import campaign_chest, timeline_rewards as rewards
from autococ.hybrid_acceptance import Refused
from autococ.ocr import OCRText
from autococ.scene import SceneSnapshot


@pytest.mark.parametrize("fault", ["", "cost", "other_item", "wrong_notice", "extra_button",
                                   "weak_title", "wrong_amount", "wrong_position", "bad_icon",
                                   "weak_read", "group_changed", "reused"])
def test_only_the_exact_free_dark_elixir_result_has_an_overflow_receipt(monkeypatch, tmp_path, fault):
    def row(text, box):
        return dict(text=text, bbox=box, confidence=.999)
    rows = [row("暗黑重油", [605, 200, 694, 232]), row("11 900", [605, 472, 702, 510]),
            row("仓库快满了！资源将溢出存储空间。", [475, 557, 805, 588]), row("继续", [626, 618, 673, 650])]
    if fault == "cost":
        rows.append(row("支付", [620, 360, 680, 400]))
    if fault == "other_item":
        rows[0]["text"] = "圣水"
    if fault == "weak_title":
        rows[0]["confidence"] = .96
    if fault == "wrong_notice":
        rows[2]["text"] = "资源不足，确认购买？"
    if fault == "wrong_amount":
        rows[1]["text"] = "11 980"
    if fault == "wrong_position":
        rows[1]["bbox"] = [578, 103, 682, 151]
    path = tmp_path / "result.png"
    path.write_bytes(b"proof")
    frame = SceneSnapshot("unknown", 0, path, dict(ocr=rows, source_resolution=[2560, 1440],
        repeated_pixels=fault == "reused", buttons=[{"name": "purchase"}] if fault == "extra_button" else []))
    native = np.zeros((1440, 2560, 3), np.uint8)
    for x, w in [(1223, 15), (1243, 15), (1279, 32), (1314, 37), (1355, 37)]:
        native[961:999, x:x+w] = 255
    monkeypatch.setattr("autococ.images.read_frame", lambda path: native)
    def surface(f):
        if f.observations["buttons"] or f.observations["repeated_pixels"] or len(f.observations["ocr"]) != 3:
            raise Refused("wrong screen")
        img = np.full((720, 1280, 3), 192, np.uint8)
        img[262:362, 540:636] = 0
        if fault != "bad_icon":
            img[363:463, 540:608] = [180, 35, 40]
        return img, dict(name="continue_battle_reward", point=[650, 634])
    monkeypatch.setattr(campaign_chest, "_result_surface", surface)
    ocr = Mock()
    ocr.recognize_line_image.side_effect = [[OCRText(v, .96 if fault == "weak_read" else .999, None)]
        for v in ("11900", "11", "900" if fault != "group_changed" else "980")]
    if fault:
        with pytest.raises(Refused):
            rewards.dark_overflow(frame, ocr)
    else:
        item = rewards.dark_overflow(frame, ocr)
        assert item["item"] == "dark_elixir" and item["amount"] == 11900
        assert item["overflow_warning"] and not item["inventory_verified"]
        assert ocr.recognize_line_image.call_count == 3


def test_verified_result_never_implies_permission_to_accept_overflow(monkeypatch):
    from autococ.errors import FlowError

    frames = [SceneSnapshot("unknown", 0, Path(f"{i}.png"), dict(
        ocr=[dict(text="暗黑重油")], buttons=[], repeated_pixels=False)) for i in (1, 2)]
    session = NS(client_version="19.32.21", client_version_code=190032022, last_snapshot=None,
                 pending=Mock(), check_device=Mock(), recognizer=NS(provider=Mock()),
                 observe=Mock(side_effect=frames), tap=Mock())
    monkeypatch.setattr(rewards, "identify", lambda f: None)
    monkeypatch.setattr(rewards, "dark_overflow", lambda f, reader: dict(
        item="dark_elixir", amount=11900, overflow_warning=True, inventory_verified=False,
        button={"name": "continue_battle_reward"}, sha256="unspent"))
    reserve = Mock()
    with pytest.raises(FlowError, match="未点击继续"):
        rewards._chain(session, None, [], remaining_start=0, reserve=reserve)
    assert session.battle_reward_receipt["status"] == "overflow_review"
    assert session.battle_reward_receipt["overflow_frames"] == ["1.png", "2.png"]
    assert session.battle_reward_receipt["reward_amount"] is None
    assert session._battle_reward_chain_incomplete
    assert not session.tap.called and not reserve.called


@pytest.mark.parametrize("stock,after,chest,valid", [
    (531900, 531900, False, True), (531900, 530000, False, False),
    (531900, 531901, False, False), (541901, 541901, False, False),
    (530000, 541900, True, True), (530000, 530000, True, True),
    (530000, 530010, True, False), (520000, 531900, True, True),
    (520000, 530000, True, True), (520000, 529999, True, False),
])
def test_overflow_separates_loot_chest_and_prior_surplus(monkeypatch, stock, after, chest, valid):
    from autococ import combat
    before = dict(gold=9000, elixir=5, dark_elixir=stock, gems=1)
    final = dict(before, gold=7200, dark_elixir=after)
    loot = dict(gold=0, elixir=0, dark_elixir=0 if stock == 520000 else 500)
    settlement = dict(loot=loot, bonus=dict.fromkeys(loot, 0))
    receipt = None
    if chest:
        receipt = dict(overflow_authorized=True, returned_home=True, reward_item="dark_elixir",
                       kind="battle_chest_ui", item_quantity=11900, reward_amount=None,
                       overflow_result=dict(overflow_warning=True, amount=11900, item="dark_elixir", sha256="file"),
                       input_attempts=[dict(input_returned=True, frame_sha256="file", point=[650, 634]) for _ in range(6)])
    session = NS(allow_free_overflow=True, client_version="19.32.21", client_version_code=190032022,
                 battle_reward_receipt=receipt)
    frame = NS(observations=dict(resources=final))
    monkeypatch.setattr(combat, "read_resource_capacity", lambda *a: ({"capacity": 530000}, frame, []))

    def check():
        return combat._reconcile_return_inventory(session, frame, before, final, settlement, 1800, [],
                                                   allow_capacity=True, chest_reward=receipt)[0]

    result = check()
    assert result["inventory_reconciled"] is valid
    if valid:
        assert result["battle_credited_dark_elixir"] == 0
        assert result["overflow_dark_elixir"] == loot["dark_elixir"]
        if chest:
            assert result["expected_chest_reward"]["dark_elixir"] == 11900
            assert result["chest_credited_dark_elixir"] == after - stock
            assert result["chest_overflow_dark_elixir"] == 11900 - (after - stock)
            assert receipt["reward_inventory_verified"] is True
    if chest:
        session.allow_free_overflow = False
        assert check()["chest_reward_rejected"]
        session.allow_free_overflow = True
        receipt["input_attempts"][-1]["input_returned"] = False
        assert check()["chest_reward_rejected"]


def test_overflow_continue_requires_consent_and_fresh_pair(monkeypatch, tmp_path):
    import time

    def frame(i):
        path = tmp_path / str(i)
        path.write_bytes(bytes([i]))
        return SceneSnapshot("unknown" if i < 3 else "village", .99, path, dict(
            ocr=[dict(text="暗黑重油")], buttons=[], repeated_pixels=False, frame_id=str(i),
            observed_at_monotonic=time.monotonic()))

    frames = iter(map(frame, range(1, 5)))
    def observe(*args):
        session.last_snapshot = next(frames)
        return session.last_snapshot
    session = NS(client_version="19.32.21", client_version_code=190032022, last_snapshot=None,
                 pending=Mock(), check_device=Mock(), recognizer=NS(provider=Mock()), _uncertain_input=False,
                 observe=observe, tap=Mock(), allow_free_overflow=True, event=Mock())
    monkeypatch.setattr(rewards, "identify", lambda f: None)
    monkeypatch.setattr(rewards, "dark_overflow", lambda f, reader: dict(
        item="dark_elixir", amount=11900, overflow_warning=True, inventory_verified=False,
        button={"name": "continue_battle_reward", "point": [650, 634], "confidence": .99},
        sha256=rewards.digest(f.screenshot_path)))
    monkeypatch.setattr(rewards, "record_chest_home", Mock())
    monkeypatch.setattr(rewards.time, "sleep", Mock())
    reserve = Mock()
    _, receipt = rewards._chain(session, None, [], remaining_start=0, reserve=reserve)
    assert receipt["overflow_authorized"] and receipt["item_quantity"] == 11900
    assert receipt["input_attempts"][0]["input_returned"] and not receipt["reward_inventory_verified"]
    session.tap.assert_called_once()
    reserve.assert_called_once()
