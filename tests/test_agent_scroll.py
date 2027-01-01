"""Only an exact current main village battle button may use this variant."""
import hashlib

import numpy as np
import pytest

from autococ import vision
from autococ.home_evidence import CURRENT_ICON_FILES, SCROLL_ICON


def test_scroll_is_limited_to_one_version():
    assert [v for v, icons in CURRENT_ICON_FILES.items() if SCROLL_ICON in icons] == ["19.32.21"]


@pytest.mark.parametrize("pixel", [(45, 60), (112, 59), (4, 43), (91, 107), (12, 0)])
def test_scroll_hash_requires_shield_text_and_surroundings(tmp_path, pixel):
    region = np.zeros((130, 120, 3), np.uint8)
    region[28:66, 45:73] = (100, 150, 200)
    region[92:122, 25:95] = 245
    ref = tmp_path / SCROLL_ICON
    assert not vision._scroll_icon(region, ref)
    ref.write_text(hashlib.sha256(region.tobytes()).hexdigest())
    region[21:68, 30:43] = 15
    assert vision._scroll_icon(region, ref)
    ref.write_bytes(b"0" * 64 + b"\r\n" + ref.read_bytes() + b"\r\n")
    assert vision._scroll_icon(region, ref)
    assert not vision._scroll_icon(region[1:], ref)
    region[pixel] ^= 1
    assert not vision._scroll_icon(region, ref)


def test_scroll_anchor_keeps_existing_point_and_requires_native_frame(monkeypatch, tmp_path):
    frame = np.zeros((1440, 2560, 3), np.uint8)
    monkeypatch.setattr(vision, "read_frame", lambda *_: frame)
    monkeypatch.setattr(vision, "_scroll_icon", lambda region, ref: ref.name == SCROLL_ICON)
    file = tmp_path / "synthetic.png"
    assert vision.recognize_village_type(file)["type"] == "unknown"
    result = vision.recognize_village_type(file, client_version="19.32.21")
    assert result["type"] == "home" and result["point"] == [82, 627]
    frame = frame[::2, ::2]
    assert vision.recognize_village_type(file, client_version="19.32.21")["type"] == "unknown"
