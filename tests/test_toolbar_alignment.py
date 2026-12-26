"""Small counterexamples for the measured scout toolbar. No device or network."""
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from autococ import toolbar
from autococ.ocr import OCRText

VERSION = "19.32.21"


def synthetic_row():
    img = np.zeros((720, 1280, 3), np.uint8)
    for x in (130, 227, 324, 421):
        for start in (x, x+13):
            img[600:616, start:start+9] = 245
    # Map lettering immediately above a quantity must stay out of its crop.
    img[576:585, 317:341] = 200
    return img


def test_quantity_components_need_vertical_overlap_and_keep_local_evidence():
    def line(roi):
        assert roi.shape == (26, 32, 3) and 200 not in roi
        return [OCRText("x7", .97, None)]

    row = list(toolbar._local_counts(synthetic_row(), line))
    assert [t.text for t in row] == ["x7"]*4
    assert toolbar._pitch(row) == 97
    assert row[2].bbox == (320, 596, 350, 620)


@pytest.mark.parametrize("index", [0, 1, 3])
def test_reread_cannot_override_a_strong_count(index):
    img = synthetic_row()
    line = lambda roi: [OCRText("x7", .99, None)]
    texts = list(toolbar._local_counts(img, line))
    texts[index] = OCRText("x5", .95, texts[index].bbox)
    del texts[2]
    with patch.object(toolbar, "_recover", side_effect=AssertionError("conflict was ignored")):
        assert toolbar.fuse_toolbar(img, texts, [], VERSION, line_reader=line) == []


def test_missing_header_must_not_be_filled_by_position():
    img = synthetic_row()
    line = lambda roi: [OCRText("x7", .99, None)]
    texts = list(toolbar._local_counts(img, line))
    img[:, 300:360] = 0
    del texts[2]
    with patch.object(toolbar, "_recover", side_effect=AssertionError("no fourth quantity")):
        assert toolbar.fuse_toolbar(img, texts, [], VERSION, line_reader=line) == []


def test_wrong_pitch_and_overlapping_quantity_are_not_four_anchors():
    row = [OCRText("x2", .99, (x, 592, x+32, 618)) for x in (140, 240, 245, 440)]
    assert toolbar._pitch(row) is None


def test_isolated_edge_does_not_pull_the_border_onto_the_next_card():
    gray = np.zeros((150, 1280), np.uint8)
    gx = np.zeros(1280)
    gx[93], gx[181], gx[188] = 500, -360, -394
    assert toolbar._card_edges(gray, gx, 179, 97, 0)[:2] == (93, 182)
    assert toolbar._card_edges(gray, gx, 179, 97, 100) is None
    gray[:, 93:96] = 240
    assert toolbar._card_edges(gray, gx, 179, 97, 0) is None


def test_unassigned_blue_region_is_only_ignored_if_empty_and_featureless():
    hsv = np.full((720, 1280, 3), (105, 150, 85), np.uint8)
    slots = [dict(kind="troop", unit_id="archer", bbox=[93, 595, 182, 711])]
    assert toolbar.blank_gap(hsv, slots, [], 20)
    assert toolbar.blank_gap(hsv, slots, [], 63)
    assert not toolbar.blank_gap(hsv, slots, [], 64)
    assert not toolbar.blank_gap(hsv, [], [], 20)
    assert not toolbar.blank_gap(hsv, slots, [OCRText("x1", .83, (46, 595, 80, 615))], 20)
    for box, value in [((20, 600), 230), ((23, 641), 235)]:
        copy = hsv.copy()
        x, y = box
        copy[y:y+5, x:x+6, 2] = value
        assert not toolbar.blank_gap(copy, slots, [], 20)
    hsv[630:695, 5:10, 2] = 120
    assert not toolbar.blank_gap(hsv, slots, [], 20)


def test_height_alignment_never_converts_a_named_or_reinforcement_slot():
    hsv = np.full((720, 1280, 3), (105, 150, 205), np.uint8)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    headers = [OCRText("x2", .99, (x, 605, x+30, 625)) for x in (125, 222, 319, 416)]
    missing = dict(kind="siege", unit_id=None, source="army", count=2,
                   bbox=[90, 595, 178, 711], evidence={"identity": {}})
    slots = [missing, dict(missing, unit_id="known"), dict(missing, source="clan_reinforcement"),
             dict(missing, evidence={"identity": {"reason": "ambiguous_identity"}})]
    fixed = list(toolbar._aligned_slots(image, slots, headers))
    assert fixed[0]["kind"] == "troop"
    assert fixed[1:] == slots[1:]
    assert slots[0]["kind"] == "siege"
