"""The only battle image sent to DeepSeek is a diagram without HUD pixels."""
import base64
import hashlib

import cv2
import numpy as np
import pytest

from autococ import deepseek_images as images, timeline_protocol as timeline


def test_diagram_excludes_hud_and_map_text_without_matching_a_nickname(tmp_path, monkeypatch):
    from autococ.battle_vision import BattleObserver
    from autococ import terrain
    frame = np.full((720, 1280, 3), (55, 118, 85), dtype=np.uint8)
    path = tmp_path / "scout.png"
    monkeypatch.setattr(BattleObserver, "modal_visible", staticmethod(lambda im: False))
    monkeypatch.setattr(terrain, "measure_cloud_cover", lambda _: {"obscured": False})
    rows = [((1152, 480, 1232, 519), "下一个"), ((60, 527, 126, 552), "结束战斗"),
            ((400, 300, 550, 332), "标记")]
    def render():
        raw = cv2.imencode(".png", frame.repeat(2, axis=0).repeat(2, axis=1))[1].tobytes()
        path.write_bytes(raw)
        encoded = timeline.diagram(path, hashlib.sha256(raw).hexdigest(), rows, timeline.LiveGrid())
        image = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (408, 1152, 3)
        return image

    clean = render()
    frame[:96] = 247
    frame[525:] = 215
    frame[300:332, 400:550] = 199
    assert np.array_equal(clean, render())


@pytest.mark.parametrize("label", ["验证码", "玩家标签", "支付", "聊天", "user_id", "12345678901"])
def test_sensitive_scout_never_reaches_encoding(monkeypatch, label):
    monkeypatch.setattr(cv2, "imencode", lambda *args: pytest.fail("unsafe image encoded"))
    with pytest.raises(images.ScoutRedactionError):
        timeline.private_rows([((420, 225, 542, 252), label)])


def test_outline_cover_masks_unrecognized_strokes_and_colored_tail():
    from autococ.hybrid_redaction import _cover, _outlined_lines
    frame = np.full((720, 1280, 3), 91, np.uint8)
    frame[306:329, 868:892] = (220, 100, 190)
    frame[329:341, 854:908] = 15
    for left in range(856, 895, 4):
        frame[332:337, left:left+3] = (170, 185, 195)
    frame[332:337, 896:906] = (20, 110, 230)
    for point in _outlined_lines(frame):
        _cover(frame, *point)
    assert not frame[306:329, 868:892].any()
    assert not frame[332:337, 856:906].any()
    assert (frame[330:340, 790:805] == 91).all()
