from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from autococ.ocr import OCRText
from autococ.vision import ScreenshotRecognizer, _colliding_card_groups


class BattleCardTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_healer_collision_keeps_both_independently_verified_cards(self):
        # The two contour boxes from a 19.32.21 scout overlap. On actual
        # pixels the strongest rising edge of the first card can be x=15.
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[595:711, 16:104] = (255, 180, 70)
        image[595:711, 113:201] = (255, 180, 70)
        texts = [OCRText("x10", .99, (52, 594, 101, 622)), OCRText("x3", .98, (159, 591, 199, 622))]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "toolbar.png"
            cv2.imencode(".png", image)[1].tofile(path)
            for case in ("one_pixel", "two_pixels", "three_pixels", "too_far", "weak_portrait", "old_version", "ambiguous"):
                with self.subTest(case=case):
                    def contours(boxes):
                        boxes[:] = [({"two_pixels": 17, "three_pixels": 18, "too_far": 19}.get(case, 16), 595, 104, 711),
                                    (101, 595, 201, 711)]
                        return _colliding_card_groups(boxes)

                    def portrait(image, box, kind, **kwargs):
                        unit = "electro_dragon" if box[0] < 100 else "healer"
                        weak = case == "weak_portrait" and unit == "healer"
                        return dict(unit_id=unit if kind == "troop" or case == "ambiguous" else None,
                                    confidence=.94 if weak else .99, version_verified=True,
                                    template_client_version=kwargs["client_version"])

                    rec = ScreenshotRecognizer(provider=object())
                    rec.client_version = "18.647.2" if case == "old_version" else "19.32.21"
                    with patch("autococ.vision._colliding_card_groups", side_effect=contours), \
                            patch("autococ.unit_catalog.recognize_card_identity", side_effect=portrait):
                        slots = rec._battle_observation(path, texts, "enemy_village")["slots"]
                    self.assertEqual([(s["unit_id"], s["count"]) for s in slots],
                                     [("electro_dragon", 10), ("healer", 3)] if case in ("one_pixel", "two_pixels", "three_pixels") else [])

    def test_clipped_selected_electro_requires_two_complete_header_reads(self):
        path = self.root / "tests/fixtures/selected-electro-dragon-adjacent-20261015.png"
        provider = Mock()
        vision = ScreenshotRecognizer(provider=provider)
        vision.client_version = "19.32.21"
        clipped = OCRText("x1", .9939, (130, 588, 165, 616))
        for second, confidence, expected in (("x10", .99, 10), ("x1", .99, None),
                                             ("x10", .96, None), ("x100", .99, None)):
            with self.subTest(second=second, confidence=confidence):
                reads = iter([("x10", .99), (second, confidence)])
                provider.recognize_line.side_effect = lambda p, roi: [OCRText(*next(reads), roi)]
                slot = vision._battle_observation(path, [clipped], "enemy_village")["slots"][0]
                self.assertEqual(slot["count"], expected)
                proof = slot["evidence"]["count"]
                if expected is None:
                    self.assertIsNone(proof)
                else:
                    self.assertEqual(proof["clipped"]["bbox"], clipped.bbox)
                    self.assertEqual(proof["source"], "selected_electro_header")
                    self.assertEqual(len(set(proof["native_rois"])), 2)
                    self.assertEqual([row["text"] for row in proof["readings"]], ["x10", "x10"])

        provider.recognize_line.reset_mock()
        for texts, expected in (([replace(clipped, bbox=(149, 590, 181, 616))], 1),
                                ([clipped, replace(clipped, text="x2")], None)):
            slot = vision._battle_observation(path, texts, "battle")["slots"][0]
            self.assertEqual(slot["count"], expected)
        provider.recognize_line.assert_not_called()

    def test_nested_troop_contour_requires_matching_portraits_and_one_header(self):
        vision = ScreenshotRecognizer(provider=Mock())
        vision.client_version = "19.32.21"
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[595:711, 209:297] = (255, 180, 70)
        image[630:636, 296:305] = (255, 180, 70)
        image[625:695, 302:305] = (75, 24, 19)
        image[595:711, 306:394] = (255, 180, 70)
        with TemporaryDirectory() as folder, patch("autococ.unit_catalog.recognize_card_identity") as identify:
            path = Path(folder) / "toolbar.png"
            cv2.imencode(".png", image)[1].tofile(path)
            for case in ("aligned", "identity_conflict", "count_conflict"):
                with self.subTest(case=case):
                    def portrait(image, box, kind, **kwargs):
                        wrong = case == "identity_conflict" and box[2] == 305
                        return dict(unit_id="archer" if wrong else "wizard", confidence=.99,
                                    version_verified=True, template_client_version="19.32.21")

                    identify.side_effect = portrait
                    texts = [OCRText("x2", .99, (258, 594, 294, 621))]
                    if case == "count_conflict":
                        texts.append(OCRText("x1", .99, (260, 596, 292, 619)))
                    slots = vision._battle_observation(path, texts, "enemy_village")["slots"]
                    self.assertEqual([s["bbox"] for s in slots if s["bbox"][0] == 209],
                                     [[209, 595, 297, 711]] if case == "aligned" else [])

    def test_left_strip_needs_previous_card_and_consistent_archer_evidence(self):
        vision = ScreenshotRecognizer(provider=Mock())
        vision.provider.recognize_line.return_value = []
        vision.client_version = "19.32.21"
        with TemporaryDirectory() as folder, patch("autococ.unit_catalog.recognize_card_identity") as identify:
            for case in ("aligned", "same_corrected_box", "no_neighbor", "other_portrait", "two_counts"):
                with self.subTest(case=case):
                    image = np.zeros((720, 1280, 3), dtype=np.uint8)
                    if case != "no_neighbor":
                        image[595:711, 287:375] = (255, 180, 70)
                    image[595:711, 383:472] = (215, 138, 48)
                    # A weaker map strip makes the full contour and header
                    # converge to the exact same independently verified box.
                    image[625:695, 376:379] = (255, 180, 70)
                    if case == "same_corrected_box":
                        image[625:695, 376:379] = (140, 90, 32)
                        image[625:695, 383] = (170, 106, 40)
                    image[630:636, 376:384] = (255, 180, 70)
                    path = Path(folder) / f"{case}.png"
                    cv2.imencode(".png", image)[1].tofile(path)

                    def portrait(image, box, kind, **kwargs):
                        wrong = case == "other_portrait" and box[0] == 376
                        return dict(unit_id="wizard" if wrong else "archer", confidence=.98,
                                    version_verified=True, template_client_version="19.32.21")

                    identify.side_effect = portrait
                    texts = [OCRText("x2", .99, (433, 594, 470, 621))]
                    if case == "two_counts":
                        texts.append(OCRText("x1", .99, (434, 595, 469, 620)))
                    slots = vision._battle_observation(path, texts, "enemy_village")["slots"]
                    self.assertEqual([(s["bbox"], s["unit_id"], s["count"]) for s in slots if s["bbox"][2] == 472],
                                     [([383, 595, 472, 711], "archer", 2)]
                                     if case in {"aligned", "same_corrected_box"} else [])

    def test_spent_neighbor_requires_closed_gray_card_and_agreeing_zeros(self):
        vision = ScreenshotRecognizer(provider=Mock())
        vision.provider.recognize_line.return_value = []
        vision.client_version = "19.32.21"
        with TemporaryDirectory() as folder, patch("autococ.unit_catalog.recognize_card_identity") as identify:
            identify.return_value = dict(unit_id="archer", confidence=.98,
                                         version_verified=True, template_client_version="19.32.21")
            for case in ("spent", "no_bottom", "colored", "weak", "nonzero", "conflict", "scout"):
                with self.subTest(case=case):
                    image = np.zeros((720, 1280, 3), dtype=np.uint8)
                    image[595:711, 287:375] = 76
                    if case == "no_bottom":
                        image[710:715, 287:375] = 76
                    if case == "colored":
                        image[625:695, 295:365] = (20, 60, 150)
                    image[595:711, 383:472] = (215, 138, 48)
                    image[625:695, 376:379] = (255, 180, 70)
                    image[630:636, 376:384] = (255, 180, 70)
                    path = Path(folder) / f"{case}.png"
                    cv2.imencode(".png", image)[1].tofile(path)
                    texts = [OCRText("x2", .99, (433, 594, 470, 621))]
                    if case == "conflict":
                        texts.append(OCRText("x1", .99, (337, 594, 373, 621)))
                    vision.provider.recognize_line_image.side_effect = [
                        [OCRText("x0", .97, None)],
                        [OCRText("x1" if case == "nonzero" else "x0", .89 if case == "weak" else .97, None)]]
                    scene = "enemy_village" if case == "scout" else "battle"
                    slots = vision._battle_observation(path, texts, scene)["slots"]
                    live = [s for s in slots if s["bbox"][2] == 472]
                    self.assertEqual([(s["unit_id"], s["count"]) for s in live],
                                     [("archer", 2)] if case == "spent" else [])
                    if live:
                        proof = live[0]["evidence"]["spent_left_neighbor"]
                        self.assertEqual(proof["frame"], str(path))
                        self.assertEqual([item["threshold"] for item in proof["readings"]], [100, 110])

    def test_exhausted_card_ignores_only_map_text_above_two_verified_zeros(self):
        provider = Mock()
        vision = ScreenshotRecognizer(provider=provider)
        vision.client_version = "19.32.21"
        provider.recognize_line.return_value = []
        with TemporaryDirectory() as folder:
            path = Path(folder) / "card.png"
            cv2.imencode(".png", np.full((1440, 2560, 3), 65, dtype=np.uint8))[1].tofile(path)
            for label, bottom, second, expected in (
                ("日", 596, "x0", 0), ("日", 599, "x0", None), ("x1", 596, "x0", None),
                ("0", 596, "x0", None), ("日", 596, "x1", None),
            ):
                with self.subTest(label=label, bottom=bottom, second=second):
                    provider.recognize.return_value = [OCRText(label, .96, (310, 1158, 346, 2 * bottom))]
                    provider.recognize_line_image.side_effect = [
                        [OCRText("x0", .80, None)], [OCRText("x0", .97, None)], [OCRText(second, .96, None)]]
                    reading = vision.recognize_slot_count(path, (113, 595, 201, 711))
                    self.assertEqual(reading["count"], expected)

    def test_missing_archer_requires_borders_portrait_and_both_reads(self):
        provider = Mock()
        vision = ScreenshotRecognizer(provider=provider)
        vision.client_version = "19.32.21"
        with TemporaryDirectory() as folder, patch("autococ.unit_catalog.recognize_card_identity") as identify:
            path = Path(folder) / "toolbar.png"
            for case in ("complete", "existing_box", "extra_pixel", "wide_overlap", "conflict",
                         "unverified", "missing_side", "existing_count"):
                with self.subTest(case=case):
                    image = np.zeros((720, 1280, 3), dtype=np.uint8)
                    image[595:711, 306:394] = (255, 180, 70)
                    if case in ("extra_pixel", "wide_overlap"):
                        image[595:619, 394:395 if case == "extra_pixel" else 396] = (255, 180, 70)
                    elif case != "existing_box":
                        image[595:619, 300:450] = (255, 180, 70)
                    if case == "missing_side":
                        image[625:695, 300:330] = 0
                    cv2.imencode(".png", image)[1].tofile(path)
                    identify.return_value = dict(unit_id="archer", confidence=.99,
                                                 version_verified=case != "unverified",
                                                 template_client_version="19.32.21")
                    provider.recognize_line.side_effect = lambda _, roi: [
                        OCRText("x3" if case == "conflict" and roi[0] == 358 else "x2", .99, roi)]
                    texts = [OCRText("x0", .97, (360, 595, 391, 617))] if case == "existing_count" else []
                    for scene in ("enemy_village", "battle"):
                        with self.subTest(scene=scene):
                            slots = vision._battle_observation(path, texts, scene)["slots"]
                            self.assertEqual([s["point"] for s in slots if s["count"] == 2],
                                             [[350, 653]] if case in ("complete", "existing_box", "extra_pixel") else [])

    def test_joined_archer_with_existing_count_needs_one_matching_battle_header(self):
        provider = Mock()
        vision = ScreenshotRecognizer(provider=provider)
        vision.client_version = "19.32.21"
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[595:711, 306:394] = (255, 180, 70)
        image[595:619, 300:450] = (255, 180, 70)
        header = OCRText("x2", .9143, (357, 594, 384, 619))
        with TemporaryDirectory() as folder, patch("autococ.unit_catalog.recognize_card_identity") as identify:
            path = Path(folder) / "toolbar.png"
            cv2.imencode(".png", image)[1].tofile(path)
            for case, texts in (
                ("battle", [header]), ("scout", [header]), ("double", [header, header]),
                ("off_center", [OCRText("x2", .99, (310, 595, 345, 617))]),
                ("clipped", [OCRText("x2", .99, (360, 595, 384, 629))]),
                ("weak", [OCRText("x2", .89, header.bbox)]),
                ("other_count", [OCRText("x1", .99, header.bbox)]),
                ("other_unit", [header]), ("unverified", [header]), ("disagreement", [header]),
            ):
                with self.subTest(case=case):
                    identify.return_value = dict(unit_id="wizard" if case == "other_unit" else "archer",
                                                 confidence=.99, version_verified=case != "unverified",
                                                 template_client_version="19.32.21")
                    provider.recognize_line.side_effect = lambda _, roi: [
                        OCRText("x1" if case == "disagreement" and roi[0] == 358 else "x2", .99, roi)]
                    scene = "enemy_village" if case == "scout" else "battle"
                    obs = vision._battle_observation(path, texts, scene)
                    slots = [s for s in obs["slots"] if s["count"] is not None]
                    if case == "battle":
                        self.assertEqual([(s["unit_id"], s["count"]) for s in slots], [("archer", 2)])
                        self.assertFalse(obs["unmatched_troop_header"])
                        proof = slots[0]["evidence"]["count"]
                        self.assertEqual(proof["bbox"], header.bbox)
                        self.assertEqual(len(proof["readings"]), 2)
                    else:
                        self.assertFalse(slots)

    def test_colliding_card_components_include_transitive_overlap_in_any_order(self) -> None:
        first = (10, 595, 100, 711)
        middle = (95, 595, 185, 711)
        last = (180, 595, 270, 711)
        separate = (300, 595, 390, 711)
        for order in ((first, last, middle, separate), (last, first, middle, separate),
                      (middle, separate, last, first)):
            with self.subTest(order=order):
                self.assertEqual({frozenset(group) for group in _colliding_card_groups(list(order))},
                                 {frozenset((first, middle, last))})

    def test_live_hero_and_spell_templates_remain_available(self):
        from autococ.live_battle import EXTRA, portrait

        for _, x, unit, _ in EXTRA:
            with self.subTest(unit=unit):
                path = self.root / "assets/catalogs/units" / f"{unit}_battle_18_647_2.png"
                sample = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                image = np.zeros((720, 1280, 3), dtype=np.uint8)
                height, width = sample.shape[:2]
                left = x - width // 2
                image[610:610 + height, left:left + width] = sample
                self.assertGreaterEqual(portrait(image, unit, x), .95)

    def observe(self, fixture: tuple[Path, list[OCRText], str]) -> list[dict]:
        vision = ScreenshotRecognizer(provider=Mock())
        vision.client_version = "19.32.21"
        return vision._battle_observation(*fixture)["slots"]

    def test_a_wide_colored_region_does_not_imply_multiple_cards(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wide.png"
            hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
            hsv[595:711, 180:429] = [105, 200, 180]
            image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            cv2.imencode(".png", image)[1].tofile(path)
            self.assertEqual(self.observe((path, [], "battle")), [])
            self.assertEqual(self.observe((path, [OCRText("x10", .99, (380, 596, 427, 620))], "battle")), [])


if __name__ == "__main__":
    unittest.main()
