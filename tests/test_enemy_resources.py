import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from autococ.ocr import OCRText
from autococ.vision import ScreenshotRecognizer


ROOT = Path(__file__).resolve().parents[1]


class EnemyResourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "hud.png"
        self.provider = Mock()
        self.provider.recognize_line.return_value = []
        self.recognizer = ScreenshotRecognizer(provider=self.provider)
        self.write_hud()

    def write_hud(self, *, missing=(), dy=0, resolution=(1280, 720)):
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        for name, left, top in (("gold", 31, 99), ("elixir", 31, 137), ("dark_elixir", 34, 178)):
            if name in missing:
                continue
            template = cv2.imread(str(ROOT / "assets/templates" / f"enemy_{name}.png"))
            height, width = template.shape[:2]
            image[top + dy:top + dy + height, left:left + width] = template
        cv2.imwrite(str(self.path), cv2.resize(image, resolution, interpolation=cv2.INTER_NEAREST))

    def read(self, texts, resolution=(1280, 720)):
        return self.recognizer._enemy_resources(self.path, texts, resolution)

    def test_higher_confidence_defender_levels_do_not_replace_any_resource(self):
        texts = [
            OCRText("1688575", .99994, (63, 98, 172, 124)),
            OCRText("897 982", .93363, (61, 136, 156, 162)),
            OCRText("15439", .99987, (60, 172, 138, 202)),
            OCRText("94", .99995, (86, 118, 108, 134)),
            OCRText("93", 1, (86, 156, 108, 172)),
            OCRText("71", 1, (86, 194, 108, 210)),
            OCRText("99999999", 1, (1148, 69, 1228, 92)),
        ]
        values, evidence = self.read(texts)
        self.assertEqual(values, {"gold": 1688575, "elixir": 897982, "dark_elixir": 15439, "gems": None})
        self.assertEqual(evidence["gold"]["text"], "1688575")
        self.assertIn("resource_icon", evidence["gold"])
        self.provider.recognize_line.assert_not_called()

    def test_missing_amount_does_not_turn_a_defender_level_into_loot(self):
        values, _ = self.read([OCRText("94", 1, (86, 118, 108, 134)),
                               OCRText("93", 1, (63, 141, 82, 157))])
        self.assertTrue(all(value is None for value in values.values()))
        self.assertEqual(self.provider.recognize_line.call_count, 3)

    def test_no_icon_means_unknown_even_with_valid_looking_numeric_rows(self):
        self.write_hud(missing=("gold", "elixir", "dark_elixir"))
        values, evidence = self.read([OCRText("999999", 1, (63, 98, 170, 124))])
        self.assertTrue(all(value is None for value in values.values()))
        self.assertEqual(evidence, {})
        self.provider.recognize_line.assert_not_called()

    def test_missing_dark_icon_never_substitutes_an_elixir_icon(self):
        self.write_hud(missing=("dark_elixir",))
        values, _ = self.read([OCRText("999", 1, (60, 172, 105, 202))])
        self.assertIsNone(values["dark_elixir"])
        self.assertEqual(self.provider.recognize_line.call_count, 2)

    def test_small_amount_and_zero_are_valid_without_magnitude_guessing(self):
        values, _ = self.read([OCRText("94", .95, (63, 98, 99, 124)),
                               OCRText("0", .95, (61, 136, 80, 162)),
                               OCRText("0", .95, (60, 172, 79, 202))])
        self.assertEqual((values["gold"], values["elixir"], values["dark_elixir"]), (94, 0, 0))

    def test_conflicting_or_fragmented_same_row_numbers_stay_unknown(self):
        for other in (OCRText("9999999", 1, (63, 98, 172, 124)),
                      OCRText("575", 1, (139, 98, 172, 124))):
            with self.subTest(other=other):
                values, evidence = self.read([OCRText("1688", .95, (63, 98, 115, 124)), other])
                self.assertIsNone(values["gold"])
                self.assertNotIn("gold", evidence)

    def test_rows_follow_icons_when_the_hud_moves(self):
        self.write_hud(dy=7)
        values, evidence = self.read([OCRText("125", .95, (63, 105, 110, 131))])
        self.assertEqual(values["gold"], 125)
        self.assertEqual(evidence["gold"]["resource_icon"]["bbox_at_1280x720"], (31, 106, 59, 136))

    def test_custom_baseline_and_native_resolution_are_scaled_once(self):
        self.write_hud(resolution=(2560, 1440))
        self.recognizer = ScreenshotRecognizer(provider=self.provider, baseline_resolution=(2560, 1440))
        values, _ = self.read([OCRText("1688575", .99, (126, 196, 344, 248)),
                               OCRText("94", 1, (172, 236, 216, 268))], (2560, 1440))
        self.assertEqual(values["gold"], 1688575)

    def test_line_fallback_uses_icon_anchored_crop_above_defender_level(self):
        self.write_hud(resolution=(2560, 1440))
        self.provider.recognize_line.side_effect = lambda path, roi: [OCRText("1688575", .99, roi)] if roi[1] == 192 else []
        values, evidence = self.read([OCRText("94", 1, (86, 118, 108, 134))], (2560, 1440))
        self.assertEqual(values["gold"], 1688575)
        self.provider.recognize_line.assert_any_call(self.path, (120, 192, 448, 244))
        self.assertEqual(evidence["gold"]["source"], "line_roi")
        self.assertEqual(evidence["gold"]["bbox"], (60, 96, 224, 122))

    def weak_scout(self, name="dark_elixir", *, glyph_count=5, confidence=.77, scout=True):
        self.write_hud(resolution=(2560, 1440))
        self.recognizer.client_version = "19.32.21"
        y = {"gold": 98, "elixir": 136, "dark_elixir": 172}[name]
        image = cv2.imread(str(self.path))
        for i in range(glyph_count):
            start = 132 + 28*i
            image[2*y+13:2*y+43, start:start+19] = 255
        cv2.imwrite(str(self.path), image)
        row = OCRText("120 04", confidence, (61, y, 141, y+30))
        return self.recognizer._enemy_resources(self.path, [row], (2560, 1440), scout=scout)

    def test_scout_checks_color_and_glyphs_for_each_weak_amount(self):
        for name in ("gold", "elixir", "dark_elixir"):
            with self.subTest(resource=name):
                read = self.provider.recognize_line_image
                read.reset_mock()
                read.side_effect = [[OCRText("12304", .999)], [OCRText("12 304", .992)]]
                values, evidence = self.weak_scout(name)
                self.assertEqual(values[name], 12304)
                self.assertEqual(evidence[name]["source"], "native_scout_amount")
                self.assertEqual(evidence[name]["original"]["text"], "120 04")
                self.assertEqual([args.args[0].ndim for args in read.call_args_list], [3, 2])
                self.assertEqual(len(evidence[name]["native_reads"]), 2)

    def test_missing_separator_needs_three_matching_reads_and_one_complete_native_format(self):
        image = np.zeros((64, 300, 3), np.uint8)
        read = self.provider.recognize_line_image
        for left, right, original, quality, count, ok in [
            ("1234,567", "1,234,567", "1234567", .96, 7, True),
            ("1234567", "1 234567", "1 234 567", .95, 7, True),
            ("1234,567", "1,234,568", "1234567", .99, 7, False),
            ("1234,567", "1,234,567", "1234568", .99, 7, False),
            ("1234,567", "1,234,567", "1234567", .94, 7, False),
            ("1234,567", "1,234567", "1234567", .99, 7, False),
            ("12345,67", "1234567", "1234567", .99, 7, False),
            ("1234-567", "1234567", "1234567", .99, 7, False),
            ("1234,567", "1234567", "1234567", .99, 6, False),
        ]:
            with self.subTest(left=left, right=right, original=original, quality=quality):
                image.fill(0)
                for i in range(count):

                    image[13:43, 10+28*i:29+28*i] = 255
                read.side_effect = [[OCRText(left, quality)], [OCRText(right, .99)]]
                box = (0, 0, 150, 32)
                result = self.recognizer._confirm_scout_amount(image, box, OCRText(original, .93, box))
                self.assertEqual(result[0].text if result else None, "1234567" if ok else None)

    def test_uncorroborated_amount_cannot_be_used_as_scout_identity(self):
        for a, b, options in [
            (OCRText("12304", .999), OCRText("12305", .999), {}),
            (OCRText("12304", .979), OCRText("12304", .999), {}),
            (OCRText("12304", .999), OCRText("12304", .999), dict(confidence=.93)),
            (OCRText("12304", .999), OCRText("12304", .999), dict(glyph_count=4)),
            (OCRText("1230", .999), OCRText("1230", .999), {}),
            (OCRText("123:04", .999), OCRText("123:04", .999), {}),
            (OCRText("12304", float("nan")), OCRText("12304", .999), {}),
        ]:
            with self.subTest(a=a, b=b, **options):
                self.provider.recognize_line_image.side_effect = [[a], [b]]
                values, evidence = self.weak_scout(**options)
                self.assertIsNone(values["dark_elixir"])
                self.assertEqual(evidence["dark_elixir"]["source"], "unverified_scout_amount")

    @staticmethod
    def grouped_image(*, fault=""):
        image = np.zeros((60, 230, 3), dtype=np.uint8)
        for i, x in enumerate((12, 48, 72, 96, 132, 156, 180)):
            if fault == "missing" and i == 2:
                continue
            if fault == "shift" and i == 4:
                x -= 7
            top = 19 if fault == "misaligned" and i == 2 else 12
            image[top:top+30, x:x+20] = 255
        if fault == "dash":
            image[25:28, 118:130] = 255
        if fault == "extra":
            image[12:42, 206:220] = 255
        return image

    def test_native_dash_artifact_requires_empty_gaps_two_rows_and_all_group_pairs(self):
        self.recognizer.client_version = "19.32.21"
        box = (0, 0, 115, 30)
        read = self.provider.recognize_line_image
        for fault in ("", "strong", "dash", "missing", "extra", "shift", "misaligned", "original", "binary",
                      "weak", "bad_triplet", "exception", "strict", "partial", "extra_read", "nan", "colour"):
            with self.subTest(fault=fault):
                image = self.grouped_image(fault=fault)
                text = {"strong": "1234-567", "original": "1234 568"}.get(fault, "1234 567")
                original = OCRText(text, .96 if fault == "strong" else .92, box)
                rows = [[OCRText(s, .999)] for s in
                        ("1234-567", "1 234 567", "1", "1", "234", "234", "567", "567", "1234567")]
                if fault in ("colour", "binary", "weak", "bad_triplet", "exception", "strict",
                             "partial", "extra_read", "nan"):
                    index, replacement = {
                        "colour": (0, [OCRText("1234-568", .92)]), "binary": (1, [OCRText("1 234 568", .99)]),
                        "weak": (5, [OCRText("234", .97)]), "bad_triplet": (7, [OCRText("568", .99)]),
                        "exception": (4, ValueError()), "strict": (8, [OCRText("1234568", .999)]),
                        "partial": (1, [OCRText("1234 567", .999)]), "extra_read": (2, rows[2]*2),
                        "nan": (8, [OCRText("1234567", float("nan"))])}[fault]
                    rows[index] = replacement
                read.side_effect = rows
                result = self.recognizer._confirm_scout_amount(image, box, original)
                if fault in ("", "strong"):
                    self.assertEqual(result[0].text, "1234567")
                    self.assertEqual(len(result[1]), 9)
                else:
                    self.assertIsNone(result)

    def test_missing_gold_space_needs_two_complete_rows_and_six_group_reads(self):
        box = (0, 0, 115, 30)
        for fault in ("", "other", "version", "dash", "missing", "extra", "shift", "misaligned", "original",
                      "wide", "weak", "mono", "both", "triplet", "exception", "tight", "last", "nan", "extra_read"):
            with self.subTest(fault=fault):
                self.recognizer.client_version = "18.647.2" if fault == "version" else "19.32.21"
                original = OCRText("1234 569" if fault == "original" else "1234 567", .942, box)
                rows = [[OCRText("1234 567", .939)], [OCRText("1 234 567", .971)]]
                rows += [[OCRText(s, .999)] for s in ("1", "1", "234", "234", "567", "567", "1234567", "1 234 567")]
                changes = {"wide": (0, [OCRText("1234 568", .94)]), "weak": (0, [OCRText("1234 567", .89)]),
                           "mono": (1, [OCRText("1 234 567", .94)]), "both": (1, [OCRText("1234 567", .99)]),
                           "triplet": (4, [OCRText("214", .99)]), "exception": (5, OSError()),
                           "tight": (8, [OCRText("1234567", .97)]), "last": (9, [OCRText("1234568", .999)]),
                           "nan": (6, [OCRText("567", float("nan"))]), "extra_read": (7, rows[7]*2)}
                if fault in changes:
                    i, value = changes[fault]
                    rows[i] = value
                self.provider.recognize_line_image.side_effect = rows
                result = self.recognizer._confirm_scout_amount(self.grouped_image(fault=fault), box, original,
                                                               grouped_gold=fault != "other")
                if fault:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result[0].text, "1234567")
                    self.assertEqual(result[0].confidence, .999)
                    self.assertEqual([v.get("crop") for v in result[1]], [None]*2+["group"]*6+["glyphs"]*2)

    def test_split_gold_outer_fragments_never_supply_the_missing_middle_digits(self):
        self.write_hud(resolution=(2560, 1440))
        self.recognizer.client_version = "19.32.21"
        image = cv2.imdecode(np.fromfile(self.path, dtype=np.uint8), cv2.IMREAD_COLOR)
        image[188:248, 120:350] = self.grouped_image()
        cv2.imencode(".png", image)[1].tofile(self.path)
        for fault in ("", "head", "tail", "clash", "low", "other", "no_scout", "move", "colour", "binary",
                      "triplet", "extra", "no_read", "io", "nan"):
            with self.subTest(fault=fault):
                self.recognizer.client_version = "18.647.2" if fault == "other" else "19.32.21"
                head = OCRText("2" if fault == "head" else "1", .97 if fault == "low" else .99, (65, 99, 79, 118))
                tail = OCRText("568" if fault == "tail" else "567", .99,
                               (102 if fault == "move" else 123, 96, 164, 122))
                texts = [head, tail]
                if fault == "clash":
                    texts.append(OCRText("290", .99, (87, 96, 114, 122)))
                rows = [[OCRText(s, .999)] for s in ("1", "1", "234", "234", "567", "567", "1234567", "1 234 567")]
                if fault in ("colour", "binary", "triplet", "extra", "no_read", "io", "nan"):
                    index, replacement = {
                        "colour": (6, [OCRText("1233567", .999)]), "binary": (7, [OCRText("1 235 567", .999)]),
                        "triplet": (3, [OCRText("235", .999)]), "extra": (7, rows[7]*2), "no_read": (7, []),
                        "io": (6, OSError()), "nan": (2, [OCRText("234", float("nan"))])}[fault]
                    rows[index] = replacement
                self.provider.recognize_line_image.side_effect = rows
                values, evidence = self.recognizer._enemy_resources(self.path, texts, (2560, 1440),
                                                                   scout=fault != "no_scout")
                if fault:
                    self.assertIsNone(values["gold"])
                else:
                    self.assertEqual(values["gold"], 1234567)
                    self.assertEqual(len(evidence["gold"]["group_reads"]), 6)
                    self.assertEqual(len(evidence["gold"]["native_reads"]), 2)

    def test_two_gold_triplets_require_six_native_reads_and_both_originals(self):
        self.write_hud(resolution=(2560, 1440))
        image = cv2.imdecode(np.fromfile(self.path, dtype=np.uint8), cv2.IMREAD_COLOR)
        for fault in ("", "reversed", "overlap", "low", "wrong", "zero", "clash", "shift", "dash", "extra",
                      "missing", "off_row", "legacy", "active", "group", "full", "empty", "weak", "io", "nan"):
            with self.subTest(fault=fault):
                self.recognizer.client_version = "18.647.2" if fault == "legacy" else "19.32.21"
                image[188:248, 120:350] = 0
                for i, x in enumerate((12, 36, 60, 96, 120, 144)):
                    if fault == "missing" and i == 1:
                        continue
                    if fault == "shift" and i == 3:
                        x -= 7
                    image[201:231, 120+x:140+x] = 255
                if fault == "dash":
                    image[213:216, 203:213] = 255
                if fault == "extra":
                    image[201:231, 290:306] = 255
                cv2.imencode(".png", image)[1].tofile(self.path)
                head = OCRText("023" if fault == "zero" else "123", .97 if fault == "low" else .999,
                               (64, 99, 105 if fault == "overlap" else 103, 123))
                tail = OCRText("457" if fault == "wrong" else "456", .999,
                               (102 if fault == "overlap" else 104, 98, 146, 141 if fault == "off_row" else 124))
                texts = [tail, head] if fault == "reversed" else [head, tail]
                if fault == "clash":
                    texts.append(OCRText("333", .999, (84, 100, 111, 122)))
                rows = [[OCRText(s, .999)] for s in ("123", "123", "456", "456", "123456", "123 456")]
                if fault in ("group", "full", "empty", "weak", "io", "nan"):
                    i, rows_value = {
                        "group": (2, [OCRText("457", .999)]), "full": (5, [OCRText("124 456", .999)]),
                        "empty": (0, []), "weak": (4, [OCRText("123456", .97)]), "io": (3, OSError()),
                        "nan": (5, [OCRText("123456", float("nan"))])}[fault]
                    rows[i] = rows_value
                self.provider.recognize_line_image.side_effect = rows
                values, evidence = self.recognizer._enemy_resources(self.path, texts, (2560, 1440),
                                                                   scout=fault != "active")
                if fault in ("", "reversed", "overlap"):
                    self.assertEqual(values["gold"], 123456)
                    self.assertEqual(len(evidence["gold"]["group_reads"]), 4)
                    self.assertEqual(len(evidence["gold"]["native_reads"]), 2)
                else:
                    self.assertIsNone(values["gold"])

    def test_clean_native_rows_keep_their_independent_separator_check(self):
        self.recognizer.client_version = "19.32.21"
        box = (0, 0, 115, 30)
        original = OCRText("1234-567", .93, box)
        read = self.provider.recognize_line_image
        for final in ("1 234.567", "1 234.568"):
            with self.subTest(final=final):
                read.side_effect = [[OCRText("1234.567", .97)], [OCRText(final, .96)]]
                result = self.recognizer._confirm_scout_amount(self.grouped_image(), box, original)
                self.assertEqual(result[0].text if result else None, "1234567" if final.endswith("7") else None)

    def test_active_battles_and_strong_reads_never_correct_from_the_crop(self):
        for options in [dict(scout=False), dict(confidence=.99)]:
            values, evidence = self.weak_scout(**options)
            self.assertEqual(values["dark_elixir"], 12004)
            self.assertEqual(evidence["dark_elixir"]["source"], "full_ocr")
        self.provider.recognize_line_image.assert_not_called()

    def test_adjacent_row_needs_both_local_reads_even_if_original_is_strong(self):
        self.weak_scout(confidence=.99)
        row = OCRText("12304", .999, (56, 172, 141, 202))
        for second in ("12304", "12309"):
            with self.subTest(second=second):
                self.provider.recognize_line_image.side_effect = [[OCRText("12304", .99)], [OCRText(second, .99)]]
                values, evidence = self.recognizer._enemy_resources(self.path, [row], (2560, 1440), scout=True)
                self.assertEqual(values["dark_elixir"], 12304 if second == "12304" else None)
                self.assertEqual(evidence["dark_elixir"]["original"]["source"], "adjacent_row")

    def test_line_fallback_cannot_append_a_background_digit(self):
        self.weak_scout(confidence=.99)
        for amount in ("12304", "123046"):
            with self.subTest(amount=amount):
                self.provider.recognize_line.side_effect = lambda _, box: (
                    [OCRText(amount, .999, box)] if box[1] == 344 else [])
                self.provider.recognize_line_image.side_effect = [[OCRText("12304", .99)], [OCRText("12 304", .99)]]
                values, evidence = self.recognizer._enemy_resources(self.path, [], (2560, 1440), scout=True)
                self.assertEqual(values["dark_elixir"], 12304 if amount == "12304" else None)
                self.assertEqual(evidence["dark_elixir"]["original"]["source"], "line_roi")

    def test_clutter_after_digits_requires_three_matching_reads(self):
        self.weak_scout(confidence=.99)
        for wide, confidence, narrow, quality, accepted in [
            ("12304ab", .81, "12304", .99, True),
            ("12304ab", .81, "12305", .99, False),
            ("12304ab", .81, "12304", .97, False),
            ("12304ab", .79, "12304", .99, False),
            ("12304ab", .91, "12304", .99, False),
            ("12304ab5", .81, "12304", .99, False),
            ("12304.5", .81, "12304", .99, False),
            ("12304abc", .81, "12304", .99, False),
        ]:
            with self.subTest(wide=wide, narrow=narrow, confidence=confidence, quality=quality):
                self.provider.recognize_line.side_effect = lambda _, box: (
                    [OCRText(wide, confidence, box)] if box[1] == 344 else [])
                self.provider.recognize_line_image.side_effect = [[OCRText(narrow, quality)]] * 2
                values, evidence = self.recognizer._enemy_resources(self.path, [], (2560, 1440), scout=True)
                self.assertEqual(values["dark_elixir"], 12304 if accepted else None)
                if accepted:
                    self.assertEqual(evidence["dark_elixir"]["original"]["source"], "line_with_suffix")
                if narrow != "12304" or quality < .98:
                    self.assertEqual(evidence["dark_elixir"]["source"], "unverified_scout_amount")

    def test_suffix_with_one_weak_colour_read_needs_two_strong_glyph_reads(self):
        self.weak_scout(confidence=.99)
        for fault in ("", "weak", "binary", "clash", "tight_colour", "tight_binary", "digit", "extra",
                      "missing", "format", "exception", "other", "nan"):
            with self.subTest(fault=fault):
                original = "12305ab" if fault == "other" else "12304ab"
                self.provider.recognize_line.side_effect = lambda _, box: (
                    [OCRText(original, .86, box)] if box[1] == 344 else [])
                wide = [OCRText("12 304", .94 if fault == "weak" else .96)]
                binary = [OCRText("12 305" if fault == "clash" else "12 304", .97 if fault == "binary" else .99)]
                colour = [OCRText("12304", .97 if fault == "tight_colour" else .99)]
                tight = [OCRText({"digit": "12305", "format": "1 2304"}.get(fault, "12 304"),
                                 {"tight_binary": .97, "nan": float("nan")}.get(fault, .99))]
                read = self.provider.recognize_line_image
                read.reset_mock()
                read.side_effect = [wide, binary, colour, {"extra": tight*2, "missing": [],
                                                          "exception": ValueError()}.get(fault, tight)]
                values, evidence = self.recognizer._enemy_resources(self.path, [], (2560, 1440), scout=True)
                self.assertEqual(values["dark_elixir"], None if fault else 12304)
                if not fault:
                    self.assertEqual([c.args[0].ndim for c in read.call_args_list], [3, 2, 3, 2])
                    self.assertEqual(read.call_args_list[-1].args[0].shape, (42, 143))
                    self.assertEqual(len(evidence["dark_elixir"]["native_reads"]), 4)
                    self.assertEqual(evidence["dark_elixir"]["confidence"], .99)
                else:
                    self.assertEqual(evidence["dark_elixir"]["source"], "unverified_scout_amount")

    def test_inspected_live_frame_and_recorded_ocr_regression(self):
        run = ROOT / "reports/20260923-012829-323923-b0c8cf92"
        path = run / "frames/00010-battle-candidate.png"
        if not path.is_file():
            self.skipTest("Optional inspected live fixture is absent")
        events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        event = next(event for event in events if event.get("kind") == "observation"
                     and event["frame"].endswith("00010-battle-candidate.png"))
        texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"])) for item in event["observations"]["ocr"]]
        values, _ = self.recognizer._enemy_resources(path, texts, (2560, 1440))
        self.assertEqual(values, {"gold": 1688575, "elixir": 897982, "dark_elixir": 15439, "gems": None})


if __name__ == "__main__":
    unittest.main()
