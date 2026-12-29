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
