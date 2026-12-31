"""Guard the fallback from a six-glyph HUD to an erroneous seven-digit OCR guess."""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from autococ.ocr import OCRText
from autococ.vision import ScreenshotRecognizer


@pytest.mark.parametrize("masked,confidence,expected", [
    ("324 892", .999, True), ("324 892", .92, False), ("324-892", .999, False),
    ("3244892", .999, False), ("324 893", .999, False),
])
def test_single_correct_native_read_needs_strong_matching_mask(tmp_path, masked, confidence, expected):
    path = tmp_path / "hud.png"
    image = np.zeros((1440, 2560, 3), np.uint8)
    for x in (2259, 2284, 2308, 2351, 2380, 2407):
        image[257:287, x:x+22] = 255
    cv2.imencode(".png", image)[1].tofile(str(path))
    provider = Mock()
    provider.recognize_line.side_effect = [[OCRText(t, .93, (0, 0, 1, 1))]
                                           for t in ("324-892", "324 892", "324-892")]
    provider.recognize_line_image.return_value = [OCRText(masked, confidence, (0, 0, 1, 1))]
    reader = ScreenshotRecognizer(provider=provider)
    reader.client_version = "19.32.21"
    result = reader._native_amount(path, 272, 2440, hud=True)
    assert bool(result) == expected
    if result:
        item, evidence = result
        assert item.text == "324892" and evidence["digit_count"] == 6
        assert evidence["second_source"] == "white_glyphs"


def test_weak_full_screen_number_cannot_replace_missing_native_proof(tmp_path):
    reader = ScreenshotRecognizer(provider=Mock(recognize_line=None))
    reader.client_version = "19.32.21"
    values, _ = reader._village_resources(tmp_path / "missing.png",
                                         [OCRText("3244892", .85, (1124, 122, 1220, 148))],
                                         (2560, 1440), new_home_hud=True)
    assert values["dark_elixir"] is None
