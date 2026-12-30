from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from autococ.ocr import OCRText, RapidOCRProvider
from autococ.scene import SceneSnapshot
from autococ.strategy_execution import _match_card
from autococ.unit_catalog import recognize_card_identity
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

    def test_current_archer_battle_template_is_bound_to_live_preview(self) -> None:
        from autococ.unit_catalog import template_manifest

        entry = next(item for item in template_manifest(client_version="18.647.2")["templates"]
                     if item["unit_id"] == "archer" and item["surface"] == "battle")
        template_path = self.root / "assets/catalogs" / entry["path"]
        self.assertEqual(hashlib.sha256(template_path.read_bytes()).hexdigest(),
                         entry["template_sha256"])
        source = Path(r"E:\projects\AutoCOC") / entry["source_frame"]
        if source.is_file():
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                             entry["source_sha256"])
            image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
            image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
            left, top, right, bottom = entry["source_bbox_1280"]
            template = cv2.imdecode(np.fromfile(template_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertTrue(np.array_equal(template, image[top:bottom, left:right]))

    def test_current_archer_battle_replays_five_real_troops(self) -> None:
        metadata = json.loads((self.root / "tests/fixtures/battle_toolbar_archer_18_647_2_20261015.json")
                              .read_text(encoding="utf-8"))
        expected = [("electro_dragon", 10), ("dragon", 1), ("baby_dragon", 1),
                    ("balloon", 2), ("archer", 3)]
        provider = RapidOCRProvider()
        for entry in metadata["frames"]:
            with self.subTest(frame=entry["fixture"]):
                path = self.root / "tests/fixtures" / entry["fixture"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                                 entry["fixture_sha256"])
                source = Path(r"E:\projects\AutoCOC") / entry["source_frame"]
                if source.is_file():
                    self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                                     entry["source_sha256"])
                    original = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
                    original = cv2.resize(original, (1280, 720), interpolation=cv2.INTER_AREA)
                    fixture = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    left, top, right, bottom = entry["retained_roi_1280"]
                    self.assertTrue(np.array_equal(fixture[top:bottom, left:right],
                                                   original[top:bottom, left:right]))
                texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"]))
                         for item in entry["ocr"]]
                vision = ScreenshotRecognizer(provider=provider)
                vision.client_version = metadata["client_version"]
                slots = vision._battle_observation(path, texts, "enemy_village")["slots"]
                self.assert_independent(slots)
                troops = [slot for slot in slots if slot["kind"] == "troop"]
                self.assertEqual([(slot["unit_id"], slot["count"]) for slot in troops],
                                 expected)
                archer = troops[-1]
                self.assertEqual(archer["bbox"], [432, 595, 520, 711])
                self.assertTrue(archer["evidence"]["identity"]["version_verified"])
                self.assertGreaterEqual(archer["evidence"]["identity"]["confidence"], .94)

    def test_current_archer_battle_rejects_wrong_version_missing_face_or_count(self) -> None:
        metadata = json.loads((self.root / "tests/fixtures/battle_toolbar_archer_18_647_2_20261015.json")
                              .read_text(encoding="utf-8"))
        entry = metadata["frames"][-1]
        path = self.root / "tests/fixtures" / entry["fixture"]
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"]))
                 for item in entry["ocr"]]
        provider = RapidOCRProvider()
        for case in ("wrong_version", "missing_face", "missing_count"):
            with self.subTest(case=case), TemporaryDirectory() as folder:
                changed = image.copy()
                readings = list(texts)
                if case == "missing_face":
                    changed[634:674, 452:503] = 0
                elif case == "missing_count":
                    changed[590:625, 477:520] = 0
                    readings = [item for item in readings if not (
                        item.text == "x3" and item.bbox[0] > 450)]
                replay = Path(folder) / "anonymous-toolbar.png"
                cv2.imencode(".png", changed)[1].tofile(replay)
                vision = ScreenshotRecognizer(provider=provider)
                vision.client_version = ("18.647.3" if case == "wrong_version" else
                                         "18.647.2")
                slots = vision._battle_observation(replay, readings, "enemy_village")["slots"]
                self.assertFalse(any(slot["unit_id"] == "archer" and
                                     type(slot["count"]) is int and slot["count"] > 0
                                     for slot in slots))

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

    def test_current_spell_contour_collision_recovers_two_independent_cards(self) -> None:
        metadata = json.loads((self.root / "tests/fixtures/battle_toolbar_spell_collision_18_647_2_20261015.json")
                              .read_text(encoding="utf-8"))
        for entry in metadata["frames"]:
            with self.subTest(frame=entry["fixture"]), TemporaryDirectory() as folder:
                fixture = self.root / "tests/fixtures" / entry["fixture"]
                self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(), entry["fixture_sha256"])
                source = Path(r"E:\projects\AutoCOC") / entry["source_frame"]
                if source.is_file():
                    self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), entry["source_sha256"])
                toolbar = cv2.imdecode(np.fromfile(fixture, dtype=np.uint8), cv2.IMREAD_COLOR)
                if source.is_file():
                    original = cv2.resize(cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR),
                                          (1280, 720), interpolation=cv2.INTER_AREA)
                    self.assertTrue(np.array_equal(toolbar, original[585:720, 970:1190]))
                image = np.zeros((720, 1280, 3), dtype=np.uint8)
                image[585:720, 970:1190] = toolbar
                path = Path(folder) / "anonymous-spells.png"
                cv2.imencode(".png", image)[1].tofile(path)
                texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"]))
                         for item in entry["ocr"]]
                vision = ScreenshotRecognizer(provider=Mock())
                vision.client_version = metadata["client_version"]
                slots = vision._battle_observation(path, texts, "enemy_village")["slots"]
                spells = [(slot["unit_id"], slot["count"], slot["bbox"])
                          for slot in slots if slot["kind"] == "spell"]
                self.assertEqual(spells, [
                    ("lightning_spell", 6, [998, 595, 1086, 711]),
                    ("totem_spell", 5, [1094, 595, 1183, 711]),
                ])
                self.assert_independent(slots)

    def test_current_spell_collision_rejects_incomplete_or_conflicting_evidence(self) -> None:
        metadata = json.loads((self.root / "tests/fixtures/battle_toolbar_spell_collision_18_647_2_20261015.json")
                              .read_text(encoding="utf-8"))
        entry = metadata["frames"][-1]
        toolbar = cv2.imdecode(np.fromfile(self.root / "tests/fixtures" / entry["fixture"],
                                             dtype=np.uint8), cv2.IMREAD_COLOR)
        baseline = np.zeros((720, 1280, 3), dtype=np.uint8)
        baseline[585:720, 970:1190] = toolbar
        texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"]))
                 for item in entry["ocr"]]
        for case in ("missing_side", "missing_bottom", "missing_portrait", "count_conflict",
                     "count_unverified", "unresolved_overlap", "wrong_version"):
            with self.subTest(case=case), TemporaryDirectory() as folder:
                image = baseline.copy()
                readings = list(texts)
                if case == "missing_side":
                    image[625:695, 1074:1106] = 0
                elif case == "missing_bottom":
                    image[700:716, 1004:1180] = 0
                elif case == "missing_portrait":
                    image[632:699, 1009:1077] = 0
                elif case == "count_conflict":
                    readings.append(replace(texts[0], text="x7", confidence=.99))
                elif case == "count_unverified":
                    readings[0] = replace(texts[0], confidence=.89)
                elif case == "unresolved_overlap":
                    # Both positive quantities claim the same physical card.
                    readings[1] = replace(texts[1], bbox=(1055, 592, 1097, 622))
                path = Path(folder) / "anonymous-spells.png"
                cv2.imencode(".png", image)[1].tofile(path)
                vision = ScreenshotRecognizer(provider=Mock())
                vision.client_version = "18.647.3" if case == "wrong_version" else "18.647.2"
                slots = vision._battle_observation(path, readings, "enemy_village")["slots"]
                self.assertFalse(any(slot["kind"] == "spell" and type(slot["count"]) is int
                                     for slot in slots))

    def test_current_weak_full_ocr_recovers_baby_only_from_same_frame_local_proof(self) -> None:
        metadata = json.loads((self.root / "tests/fixtures/battle_toolbar_weak_baby_18_647_2_20261015.json")
                              .read_text(encoding="utf-8"))
        provider = RapidOCRProvider()
        for entry in metadata["frames"]:
            with self.subTest(frame=entry["fixture"]), TemporaryDirectory() as folder:
                fixture = self.root / "tests/fixtures" / entry["fixture"]
                self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(), entry["fixture_sha256"])
                source = Path(r"E:\projects\AutoCOC") / entry["source_frame"]
                if source.is_file():
                    self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), entry["source_sha256"])
                toolbar = cv2.imdecode(np.fromfile(fixture, dtype=np.uint8), cv2.IMREAD_COLOR)
                if source.is_file():
                    original = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
                    original = cv2.resize(original, (1280, 720), interpolation=cv2.INTER_AREA)
                    self.assertTrue(np.array_equal(toolbar, original[585:720, 85:1190]))
                image = np.zeros((720, 1280, 3), dtype=np.uint8)
                image[585:720, 85:1190] = toolbar
                path = Path(folder) / "anonymous-toolbar.png"
                cv2.imencode(".png", image)[1].tofile(path)
                texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"]))
                         for item in entry["full_ocr"]]
                self.assertEqual(next(item.confidence for item in texts if item.bbox[0] == 341), .80682)
                vision = ScreenshotRecognizer(provider=provider)
                vision.client_version = "18.647.2"
                slots = vision._battle_observation(path, texts, "enemy_village")["slots"]
                troops = [(slot["unit_id"], slot["count"]) for slot in slots if slot["kind"] == "troop"]
                self.assertEqual(troops, [("electro_dragon", 10), ("dragon", 1),
                                          ("baby_dragon", 1), ("balloon", 2)])
                baby = next(slot for slot in slots if slot["unit_id"] == "baby_dragon")
                self.assertEqual(baby["evidence"]["count"]["source"], "same_frame_local_header_ocr")
                self.assertGreaterEqual(baby["evidence"]["count"]["confidence"], .9)
                self.assertTrue(baby["evidence"]["identity"]["version_verified"])

    def test_current_weak_full_ocr_never_bypasses_local_conflict_portrait_or_border(self) -> None:
        metadata = json.loads((self.root / "tests/fixtures/battle_toolbar_weak_baby_18_647_2_20261015.json")
                              .read_text(encoding="utf-8"))
        entry = metadata["frames"][-1]
        toolbar = cv2.imdecode(np.fromfile(self.root / "tests/fixtures" / entry["fixture"],
                                             dtype=np.uint8), cv2.IMREAD_COLOR)
        baseline = np.zeros((720, 1280, 3), dtype=np.uint8)
        baseline[585:720, 85:1190] = toolbar
        texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"]))
                 for item in entry["full_ocr"]]
        weak = next(item for item in texts if item.bbox[0] == 341)
        for case in ("local_missing", "local_low", "conflicting_high", "portrait_missing",
                     "bottom_missing", "wrong_version"):
            with self.subTest(case=case), TemporaryDirectory() as folder:
                image = baseline.copy()
                if case == "portrait_missing":
                    image[633:677, 304:365] = 0
                if case == "bottom_missing":
                    image[700:716, 288:376] = 0
                path = Path(folder) / "anonymous-toolbar.png"
                cv2.imencode(".png", image)[1].tofile(path)
                provider = RapidOCRProvider() if case in {"conflicting_high", "portrait_missing",
                                                        "bottom_missing", "wrong_version"} else Mock()
                if case in {"local_missing", "local_low"}:
                    provider.recognize_line_image.return_value = ([] if case == "local_missing" else
                        [OCRText("x1", .85, (0, 0, 43, 38))])
                readings = texts + ([replace(weak, text="x2", confidence=.99)]
                                    if case == "conflicting_high" else [])
                vision = ScreenshotRecognizer(provider=provider)
                vision.client_version = "18.647.3" if case == "wrong_version" else "18.647.2"
                slots = vision._battle_observation(path, readings, "enemy_village")["slots"]
                self.assertFalse(any(slot["unit_id"] == "baby_dragon"
                                     and type(slot["count"]) is int and slot["count"] > 0
                                     for slot in slots))

    def test_deployed_duke_keeps_named_binding_only_with_own_card_and_hp(self) -> None:
        # Held-out 00076 card from the same observed select/tap/deploy chain
        # that produced the 00075 portrait catalog variant.
        image = cv2.imdecode(np.fromfile(
            self.root / "tests/fixtures/hero-duke-deployed-20260926.png",
            dtype=np.uint8), cv2.IMREAD_COLOR)
        with TemporaryDirectory() as directory:
            for mode in ("complete", "wrong_version", "missing_left", "missing_right",
                         "missing_bottom", "missing_hp"):
                with self.subTest(mode=mode):
                    changed = image.copy()
                    if mode == "missing_left":
                        changed[625:695, 597:603] = 0
                    elif mode == "missing_right":
                        changed[625:695, 685:691] = 0
                    elif mode == "missing_bottom":
                        changed[703:715, 607:681] = 0
                    elif mode == "missing_hp":
                        changed[567:581, 605:683] = 0
                    path = Path(directory) / f"duke-{mode}.png"
                    cv2.imencode(".png", changed)[1].tofile(path)
                    vision = ScreenshotRecognizer(provider=Mock())
                    vision.client_version = "18.600.8" if mode == "wrong_version" else "18.600.7"
                    observation = vision._battle_observation(path, [], "battle")
                    duke = [card for card in observation["slots"] if card["unit_id"] == "dragon_duke"]
                    if mode == "complete":
                        self.assertEqual(len(duke), 1)
                        card = _match_card(SceneSnapshot("battle", .99, path, {"battle": observation}),
                                           "dragon_duke", "hero")
                        self.assertEqual(card["bbox"], [599, 595, 689, 711])
                        self.assertGreaterEqual(card["confidence"], .97)
                    else:
                        self.assertEqual(duke, [])

    def test_unequipped_duke_card_needs_versioned_face_and_both_borders(self) -> None:
        # Redacted card crop from hero-only-1 scout frame 00011. The top-left
        # icon is absent, so the old whole-colour contour omits this hero.
        crop = cv2.imdecode(np.fromfile(
            self.root / "tests/fixtures/hero-duke-no-icon-scout-20260926.png",
            dtype=np.uint8), cv2.IMREAD_COLOR)
        with TemporaryDirectory() as directory:
            for mode in ("complete", "wrong_version", "missing_left", "missing_right", "missing_bottom"):
                with self.subTest(mode=mode):
                    image = np.zeros((720, 1280, 3), dtype=np.uint8)
                    image[565:715, 590:700] = crop
                    if mode == "missing_left":
                        image[625:695, 597:603] = 0
                    elif mode == "missing_right":
                        image[625:695, 685:691] = 0
                    elif mode == "missing_bottom":
                        image[703:715, 607:681] = 0
                    path = Path(directory) / f"{mode}.png"
                    cv2.imwrite(str(path), image)
                    vision = ScreenshotRecognizer(provider=Mock())
                    vision.client_version = "18.600.8" if mode == "wrong_version" else "18.600.7"
                    observation = vision._battle_observation(path, [], "enemy_village")
                    frame = SceneSnapshot("enemy_village", .99, path, {"battle": observation})
                    if mode == "complete":
                        card = _match_card(frame, "dragon_duke", "hero")
                        self.assertEqual(card["bbox"], [599, 595, 689, 711])
                        self.assertGreaterEqual(card["confidence"], .97)
                    else:
                        self.assertFalse(any(card["unit_id"] == "dragon_duke"
                                             for card in observation["slots"]))
                        if mode != "wrong_version":
                            identity = recognize_card_identity(
                                image, (599, 595, 689, 711), "hero", client_version="18.600.7")
                            self.assertEqual(identity["unit_id"], "dragon_duke")
            portrait = cv2.imdecode(np.fromfile(
                self.root / "assets/catalogs/units/dragon_duke_battle_18_600_7.png",
                dtype=np.uint8), cv2.IMREAD_COLOR)
            edge = np.zeros((720, 1280, 3), dtype=np.uint8)
            edge[636:636 + portrait.shape[0], 2:2 + portrait.shape[1]] = portrait
            path = Path(directory) / "edge-face-without-card.png"
            cv2.imwrite(str(path), edge)
            vision = ScreenshotRecognizer(provider=Mock())
            vision.client_version = "18.600.7"
            self.assertFalse(any(card["unit_id"] == "dragon_duke" for card in
                                 vision._battle_observation(path, [], "enemy_village")["slots"]))

    def test_deployed_and_used_hero_cards_keep_named_strategy_binding(self) -> None:
        # Redacted card crops from the controlled Warden deploy/ability frames.
        for phase in ("deployed", "used"):
            with self.subTest(phase=phase):
                crop = cv2.imdecode(np.fromfile(
                    self.root / f"tests/fixtures/hero-warden-{phase}-card-20260922.png",
                    dtype=np.uint8), cv2.IMREAD_COLOR)
                image = np.zeros((720, 1280, 3), dtype=np.uint8)
                image[565:715, 595:695] = crop
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "battle.png"
                    cv2.imwrite(str(path), image)
                    vision = ScreenshotRecognizer(provider=Mock())
                    vision.client_version = "18.600.7"
                    observation = vision._battle_observation(path, [], "battle")
                    frame = SceneSnapshot("battle", .99, path, {"battle": observation})
                    card = _match_card(frame, "grand_warden", "hero")
                    self.assertEqual(card["bbox"], [599, 595, 688, 711])
                    self.assertGreaterEqual(card["confidence"], .9)
                    vision.client_version = "18.600.8"
                    wrong_version = vision._battle_observation(path, [], "battle")["slots"]
                    self.assertFalse(any(slot["unit_id"] == "grand_warden" for slot in wrong_version))
                    vision.client_version = "18.600.7"
                    image[708:714, 607:680] = 0
                    cv2.imwrite(str(path), image)
                    no_bottom = vision._battle_observation(path, [], "battle")["slots"]
                    self.assertFalse(any(slot["unit_id"] == "grand_warden" for slot in no_bottom))

    def fixture(self, directory: str, number: int) -> tuple[Path, list[OCRText], str]:
        folder = self.root / directory
        if not folder.is_dir():
            self.skipTest("Optional live battle-card fixture is absent")
        frame = next((folder / "frames").glob(f"{number:05d}-*.png"))
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        observed = next(event for event in events if event.get("kind") == "observation"
                        and Path(event["frame"]).name == frame.name)
        texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"]))
                 for item in observed["observations"]["ocr"] if item.get("bbox")]
        return frame, texts, observed["scene"]

    def observe(self, fixture: tuple[Path, list[OCRText], str]) -> list[dict]:
        return ScreenshotRecognizer(provider=Mock())._battle_observation(*fixture)["slots"]

    def assert_independent(self, slots: list[dict]) -> None:
        for first, second in zip(slots, slots[1:]):
            self.assertLessEqual(first["bbox"][2], second["bbox"][0])
        for slot in slots:
            left, top, right, bottom = slot["bbox"]
            self.assertGreaterEqual(right - left, 80)
            self.assertGreaterEqual(bottom - top, 105)

    def test_live_scout_recovers_leftmost_meteor_card_at_screen_edge(self) -> None:
        # The real 18.600.7 scout frame's first card has only .724 cyan side
        # support where it meets the map. Its own x8 label, edge gradients and
        # bottom border must locate it without inferring a missing army slot.
        path = self.root / "tests/fixtures/scout_battle_bar_20260926.png"
        texts = [OCRText(value, .98, bbox) for value, bbox in (
            ("x8", (61, 592, 104, 622)), ("x2", (160, 592, 200, 621)),
            ("x1", (264, 594, 295, 621)), ("x1", (358, 592, 392, 622)),
        )]
        slots = self.observe((path, texts, "enemy_village"))
        self.assert_independent(slots)
        self.assertEqual([slot["count"] for slot in slots if slot["kind"] == "troop"], [8, 2, 1, 1])
        self.assertEqual(slots[0]["bbox"], [16, 595, 104, 711])

    def test_zoomed_battle_bar_refines_header_overlap_without_losing_neighbors(self) -> None:
        path = self.root / "tests/fixtures/zoomed_battle_bar_20260926.png"
        texts = [OCRText(value, .99, bbox) for value, bbox in (
            ("x8", (61, 592, 104, 622)), ("x2", (161, 592, 200, 621)),
            ("x1", (264, 594, 295, 621)), ("x1", (360, 594, 392, 621)),
        )]
        vision = ScreenshotRecognizer(provider=Mock())
        vision.client_version = "18.600.7"
        slots = vision._battle_observation(path, texts, "enemy_village")["slots"]
        self.assert_independent(slots)
        troops = [slot for slot in slots if slot["kind"] == "troop"]
        self.assertEqual([(slot["count"], slot["unit_id"]) for slot in troops],
                         [(8, "meteor_golem"), (2, "bowler"), (1, "wall_breaker"), (1, "archer")])

    def test_swiped_real_bar_recovers_all_four_spell_cards_without_guessing_low_ocr(self) -> None:
        expected = ["totem_spell", "overgrowth_spell", "revival_spell", "freeze_spell"]
        for label, revival_confidence, revival_count in (("first", .99878, 1),
                                                          ("middle", .82878, None),
                                                          ("last", .99878, 1)):
            with self.subTest(frame=label):
                path = self.root / f"tests/fixtures/swiped_battle_bar_{label}_20260926.png"
                texts = [OCRText(value, confidence, bbox) for value, confidence, bbox in (
                    ("x3", .9988, (930, 592, 970, 622)),
                    ("x2", .99802, (1027, 592, 1066, 622)),
                    ("x1", revival_confidence, (1128, 593, 1164, 622)),
                    ("x2", .9984, (1221, 592, 1260, 622)),
                )]
                vision = ScreenshotRecognizer(provider=Mock())
                vision.client_version = "18.600.7"
                slots = vision._battle_observation(path, texts, "enemy_village")["slots"]
                spells = [slot for slot in slots if slot["kind"] == "spell"]
                self.assertEqual([slot["unit_id"] for slot in spells], expected)
                self.assertEqual([slot["count"] for slot in spells], [3, 2, revival_count, 2])
                self.assert_independent(slots)
                vision.client_version = "18.600.8"
                mismatched = vision._battle_observation(path, texts, "enemy_village")["slots"]
                self.assertFalse(any(slot["unit_id"] in expected for slot in mismatched))

    def test_background_bridges_do_not_duplicate_siege_or_split_last_spell(self) -> None:
        fixtures = (("reports/live-20260922/terrain-stop-check-015411", 1),
                    ("reports/20260923-015217-869637-e2129181", 13))
        for directory, number in fixtures:
            with self.subTest(directory=directory):
                slots = self.observe(self.fixture(directory, number))
                self.assertEqual(Counter(slot["kind"] for slot in slots),
                                 Counter(troop=4, siege=1, hero=4, spell=2))
                self.assert_independent(slots)
                siege = next(slot for slot in slots if slot["kind"] == "siege")
                self.assertEqual(siege["bbox"], [498, 595, 587, 711])
                self.assertEqual(siege["point"], [542, 653])
                last = slots[-1]
                self.assertEqual(last["bbox"], [1094, 595, 1183, 711])
                self.assertEqual(last["count"], 5)
                self.assertEqual([slot["count"] for slot in slots if slot["kind"] == "troop"], [10, 1, 2, 1])

    def test_normal_selected_and_gray_frames_keep_explicit_card_counts(self) -> None:
        for number, troop_counts in ((11, [10, 1, 2, 1]), (16, [1, 1, 2, 1]), (19, [1, 2, 1])):
            with self.subTest(frame=number):
                slots = self.observe(self.fixture("reports/20260923-012829-323923-b0c8cf92", number))
                self.assert_independent(slots)
                self.assertEqual([slot["count"] for slot in slots if slot["kind"] == "troop"], troop_counts)
                self.assertEqual(Counter(slot["kind"] for slot in slots),
                                 Counter(troop=len(troop_counts), siege=1, hero=4, spell=2))
                self.assertFalse(any(slot["count"] == 0 for slot in slots), "A missing gray contour is not an explicit zero")

    def test_received_clan_spell_is_distinct_from_own_recipe(self) -> None:
        for folder, expected in (("reports/live-20260922/reconnected-precheck-230909", 3),
                                 ("reports/live-20260922/current-result-observation-231122", 1)):
            with self.subTest(folder=folder):
                slots = self.observe(self.fixture(folder, 1))
                clan = [slot for slot in slots if slot["source"] == "clan_reinforcement"]
                self.assertEqual(len(clan), 1)
                self.assertEqual(clan[0]["kind"], "spell")
                self.assertEqual(clan[0]["count"], expected)
                self.assertGreaterEqual(clan[0]["evidence"]["clan_badge"]["confidence"], .95)
        own = self.observe(self.fixture("reports/20260923-021847-763016-3632dc81", 9))
        self.assertTrue(all(slot["source"] == "army" for slot in own))

    def test_hero_icon_anchors_recover_complete_borders_in_scout_background(self) -> None:
        slots = self.observe(self.fixture("reports/20260923-015217-869637-e2129181", 10))
        self.assert_independent(slots)
        heroes = [slot for slot in slots if slot["kind"] == "hero"]
        self.assertEqual(len(heroes), 4)
        for hero in heroes:
            self.assertIsNone(hero["count"])
            self.assertGreaterEqual(hero["evidence"]["hero_pet_icon"]["confidence"], .9)

    def test_hero_icon_without_card_borders_does_not_create_a_slot(self) -> None:
        template = cv2.imdecode(np.fromfile(self.root / "assets/templates/battle_hero_pet_0.png", dtype=np.uint8), cv2.IMREAD_COLOR)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "icon.png"
            image = np.zeros((720, 1280, 3), dtype=np.uint8)
            height, width = template.shape[:2]
            image[600:600 + height, 604:604 + width] = template
            cv2.imencode(".png", image)[1].tofile(path)
            self.assertEqual(self.observe((path, [], "battle")), [])

    def test_intermediate_selected_hero_scale_keeps_its_identity(self) -> None:
        slots = self.observe(self.fixture("reports/20260924-003409-344711-0e4a3e7a", 24))
        heroes = [slot for slot in slots if slot["kind"] == "hero"]
        self.assertEqual(len(heroes), 4)
        self.assert_independent(slots)
        warden = heroes[0]
        self.assertEqual(warden["bbox"], [500, 590, 593, 713])
        self.assertEqual(warden["evidence"]["hero_pet_icon"]["scale"], 1.05)
        self.assertGreaterEqual(warden["evidence"]["hero_pet_icon"]["confidence"], .98)

    def test_smaller_selected_queen_still_requires_its_complete_white_border(self) -> None:
        fixture = self.fixture("reports/20260924-004347-675110-2e2b80bd", 37)
        slots = self.observe(fixture)
        queen = [slot for slot in slots if slot["kind"] == "hero" and 790 <= slot["bbox"][0] <= 800]
        self.assertEqual(len(queen), 1)
        self.assertEqual(queen[0]["bbox"][:3], [793, 595, 880])
        self.assert_independent(slots)
        image = cv2.resize(cv2.imread(str(fixture[0])), (1280, 720), interpolation=cv2.INTER_AREA)
        image[620:700, 790:799] = (25, 25, 25)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing-side.png"
            cv2.imwrite(str(path), image)
            broken = self.observe((path, fixture[1], fixture[2]))
            self.assertFalse(any(slot["kind"] == "hero" and 790 <= slot["bbox"][0] <= 800 for slot in broken))

    def test_blue_background_preserves_every_numeric_troop_and_spell_card(self) -> None:
        slots = self.observe(self.fixture("reports/20260923-021847-763016-3632dc81", 9))
        self.assert_independent(slots)
        self.assertEqual(Counter(slot["kind"] for slot in slots), Counter(troop=4, siege=1, hero=4, spell=2))
        self.assertEqual([slot["count"] for slot in slots if slot["kind"] == "troop"], [10, 1, 2, 1])
        self.assertEqual([slot["count"] for slot in slots if slot["kind"] == "spell"], [6, 5])
        self.assertEqual([slot["bbox"][0] for slot in slots if slot["kind"] in {"troop", "spell"}],
                         [93, 190, 287, 383, 998, 1094])

    def test_selected_enlarged_hero_keeps_identity_and_other_numeric_cards(self) -> None:
        before = self.observe(self.fixture("reports/20260923-021847-763016-3632dc81", 14))
        selected = self.observe(self.fixture("reports/20260923-021847-763016-3632dc81", 15))
        for slots in (before, selected):
            self.assert_independent(slots)
            self.assertEqual([slot["count"] for slot in slots if slot["kind"] == "troop"], [10, 1, 2])
            self.assertEqual([slot["count"] for slot in slots if slot["kind"] == "spell"], [6, 5])
            self.assertEqual(sum(slot["kind"] == "hero" for slot in slots), 4)
        hero = next(slot for slot in selected if slot["kind"] == "hero")
        original = next(slot for slot in before if slot["kind"] == "hero")
        self.assertEqual(hero["bbox"], [594, 586, 692, 715])
        self.assertEqual(hero["evidence"]["hero_pet_icon"]["scale"], 1.1)
        self.assertGreater(hero["evidence"]["hero_pet_icon"]["confidence"], .96)
        self.assertTrue(all(abs(a - b) < 25 for a, b in zip(original["point"], hero["point"])))
        self.assertIsNone(hero["count"])
        self.assertNotIn("deployed", hero)
        self.assertNotIn("ability_ready", hero)

    def test_selected_wall_breaker_thin_white_border_keeps_its_numeric_card(self) -> None:
        slots = self.observe(self.fixture("reports/20260923-235238-479708-a0aa6220", 17))
        self.assert_independent(slots)
        selected = next(slot for slot in slots if 180 <= slot["bbox"][0] <= 195)
        self.assertEqual(selected["kind"], "troop")
        self.assertEqual(selected["count"], 1)
        self.assertEqual(selected["bbox"], [185, 587, 283, 715])
        self.assertEqual([slot["count"] for slot in slots if slot["kind"] == "troop"], [1, 1])

    def test_selected_electro_border_cannot_steal_adjacent_dragon_left_edge(self) -> None:
        # Only the two current-version cards are retained from live 00016;
        # account and opponent details are absent from this fixture.
        path = self.root / "tests/fixtures/selected-electro-dragon-adjacent-20261015.png"
        texts = [OCRText("x10", .99814, (130, 588, 182, 616)),
                 OCRText("x1", .99512, (244, 594, 276, 621))]
        vision = ScreenshotRecognizer(provider=Mock())
        vision.client_version = "18.647.2"
        slots = vision._battle_observation(path, texts, "battle")["slots"]
        self.assert_independent(slots)
        self.assertEqual([(slot["unit_id"], slot["count"], slot["bbox"]) for slot in slots], [
            ("electro_dragon", 10, [92, 591, 183, 708]),
            ("dragon", 1, [190, 595, 278, 711]),
        ])

        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        image[625:695, 183:205] = 0  # The occupied edge remains; no separate left side survives.
        with TemporaryDirectory() as directory:
            missing_side = Path(directory) / "missing-dragon-side.png"
            cv2.imencode(".png", image)[1].tofile(missing_side)
            broken = vision._battle_observation(missing_side, texts, "battle")["slots"]
        self.assertEqual([(slot["unit_id"], slot["count"]) for slot in broken],
                         [("electro_dragon", 10)])
        low_count = [texts[0], replace(texts[1], confidence=.89)]
        self.assertFalse(any(slot["unit_id"] == "dragon" for slot in
                             vision._battle_observation(path, low_count, "battle")["slots"]))
        vision.client_version = "18.647.1"
        self.assertFalse(any(slot["unit_id"] == "dragon" for slot in
                             vision._battle_observation(path, texts, "battle")["slots"]))

    def test_broken_white_side_does_not_supply_a_selected_card(self) -> None:
        frame, texts, scene = self.fixture("reports/20260923-235238-479708-a0aa6220", 17)
        image = cv2.resize(cv2.imdecode(np.fromfile(frame, dtype=np.uint8), cv2.IMREAD_COLOR),
                           (1280, 720), interpolation=cv2.INTER_AREA)
        image[638:669, 278:285] = 0
        with TemporaryDirectory() as directory:
            path = Path(directory) / "broken-side.png"
            cv2.imencode(".png", image)[1].tofile(path)
            slots = self.observe((path, texts, scene))
        self.assertFalse(any(180 <= slot["bbox"][0] <= 195 for slot in slots))

    def test_cyan_siege_header_recovers_card_connected_to_hero_background(self) -> None:
        for number in (10, 16, 17):
            with self.subTest(frame=number):
                slots = self.observe(self.fixture("reports/20260923-235238-479708-a0aa6220", number))
                self.assert_independent(slots)
                siege = [slot for slot in slots if slot["kind"] == "siege"]
                self.assertEqual(len(siege), 1)
                self.assertEqual(siege[0]["bbox"], [401, 595, 490, 711])
                self.assertEqual(sum(slot["kind"] == "hero" for slot in slots), 4)

    def test_cyan_header_without_long_side_borders_cannot_locate_siege(self) -> None:
        frame, texts, scene = self.fixture("reports/20260923-235238-479708-a0aa6220", 17)
        image = cv2.resize(cv2.imdecode(np.fromfile(frame, dtype=np.uint8), cv2.IMREAD_COLOR),
                           (1280, 720), interpolation=cv2.INTER_AREA)
        image[625:695, 398:408] = 0
        image[625:695, 484:494] = 0
        with TemporaryDirectory() as directory:
            path = Path(directory) / "header-only.png"
            cv2.imencode(".png", image)[1].tofile(path)
            slots = self.observe((path, texts, scene))
        self.assertFalse(any(slot["kind"] == "siege" for slot in slots))

    def test_blue_background_recovery_does_not_trust_low_or_conflicting_counts(self) -> None:
        frame, texts, scene = self.fixture("reports/20260923-021847-763016-3632dc81", 9)
        original = next(item for item in texts if item.text == "x10")
        low = [replace(item, confidence=.89) if item is original else item for item in texts]
        self.assertFalse(any(slot["bbox"][0] == 93 for slot in self.observe((frame, low, scene))))
        conflict = self.observe((frame, texts + [replace(original, text="x0")], scene))
        self.assertIsNone(next(slot for slot in conflict if slot["bbox"][0] == 93)["count"])

    def test_conflicting_or_unreliable_quantity_stays_unknown(self) -> None:
        frame, texts, scene = self.fixture("reports/live-20260922/terrain-stop-check-015411", 1)
        original = next(item for item in texts if item.text == "x10")
        variants = [texts + [replace(original, text="x0")]]
        for confidence in (.89, float("nan"), float("inf")):
            variants.append([replace(item, confidence=confidence) if item is original else item for item in texts])
        for modified in variants:
            with self.subTest(readings=modified):
                slots = self.observe((frame, modified, scene))
                self.assertEqual(slots[0]["kind"], "troop")
                self.assertIsNone(slots[0]["count"])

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
