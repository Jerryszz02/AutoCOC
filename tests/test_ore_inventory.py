"""Saved hero-equipment evidence: read-only inventory and guarded close."""

from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import cv2

from autococ.errors import FlowError
from autococ.ore_inventory import (close_ore_inventory, observe_ore_inventory,
                                   read_ore_inventory_snapshot, verify_stable_ore_inventory)
from autococ.ocr import OCRText
from autococ.scene import SceneSnapshot
from autococ.vision import ScreenshotRecognizer


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "hero_equipment_18_647_2"
VERSION = "19.32.21"
LINE_ROI = (764, 621, 856, 652)


def line_reading(text: str = "77/1000", confidence: float = .99994) -> list[dict]:
    return [{"text": text, "confidence": confidence, "bbox": list(LINE_ROI)}]


def ocr(name: str = "first") -> list[dict]:
    return json.loads((FIXTURES / f"{name}.ocr.json").read_text(encoding="utf-8"))


def snapshot(name: str, *, frame_id: str, observed: float) -> SceneSnapshot:
    path = FIXTURES / f"{name}.png"
    return SceneSnapshot("popup", .95, path,
                         {"ocr": ocr(name), "frame_id": frame_id,
                          "observed_at_monotonic": observed,
                          "baseline_resolution": [1280, 720], "account_in_use": None})


class FakeSession:
    def __init__(self, current: SceneSnapshot, subsequent: list[SceneSnapshot]):
        self.last_snapshot = current
        self.subsequent = list(subsequent)
        self.client_version = VERSION
        self.client_version_code = 190032022
        self.deadline = self.task_deadline = time.monotonic() + 30
        self.config = Mock()
        self.config.game.baseline_resolution = (1280, 720)
        self.config.game.package_name = "com.supercell.clashofclans"
        self.config.runtime.step_timeout_sec = 5
        self.capture = Mock(adb=object(), serial="fake-serial")
        self.taps: list[tuple] = []

    def check_deadline(self):
        if time.monotonic() >= min(self.deadline, self.task_deadline):
            raise FlowError("deadline")

    def tap(self, current, point, *, reason):
        if current is not self.last_snapshot:
            raise FlowError("obsolete")
        self.taps.append((tuple(point), reason))
        self.last_snapshot = None

    def observe(self, label, *, purpose="full"):
        current = self.subsequent.pop(0)
        self.last_snapshot = current
        return current


class OreInventoryTests(unittest.TestCase):
    def test_anonymous_fixture_and_template_provenance(self):
        provenance = json.loads((FIXTURES / "provenance.json").read_text(encoding="utf-8"))
        self.assertFalse(provenance["formal_acceptance"])
        self.assertFalse(provenance["reward_before_after"])
        for entry in provenance["fixtures"].values():
            for path_key, hash_key in (("derived_path", "derived_sha256"),
                                       ("ocr_path", "ocr_sha256")):
                path = ROOT / entry[path_key]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry[hash_key])
            image = cv2.imread(str(ROOT / entry["derived_path"]))
            self.assertEqual(image.shape[:2], (720, 1280))
            retained = provenance["transformation"]["retained_baseline_rois_xyxy"]
            for name, (x1, y1, x2, y2) in retained.items():
                pixels = image[y1:y2, x1:x2]
                self.assertEqual(hashlib.sha256(pixels.tobytes()).hexdigest(),
                                 entry["retained_roi_pixel_sha256"][name])
            mask = image.copy()
            for x1, y1, x2, y2 in retained.values():
                mask[y1:y2, x1:x2] = (24, 24, 24)
            self.assertTrue((mask == (24, 24, 24)).all())
            self.assertEqual(len(json.loads((ROOT / entry["ocr_path"]).read_text(encoding="utf-8"))), 6)
        for entry in provenance["assets"].values():
            self.assertEqual(hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest(), entry["sha256"])

    def test_two_saved_pages_read_same_three_ores_without_claim_status(self):
        for name in ("first", "second"):
            with self.subTest(name=name):
                path = FIXTURES / f"{name}.png"
                result = observe_ore_inventory(path, ocr(name), client_version=VERSION)
                self.assertIsNotNone(result)
                self.assertEqual(result["balances"], {"shiny": 15662, "glowy": 1225, "starry": 77})
                self.assertEqual(result["capacities"], {"shiny": 50000, "glowy": 5000, "starry": 1000})
                self.assertEqual(result["frame_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(result["button"]["name"], "close_ore_inventory")
                self.assertFalse(result["account_verified"])
                self.assertFalse(result["reward_inventory_verified"])
                self.assertFalse(result["formal_success"])

    def test_current_frames_require_strong_same_frame_line_read(self):
        first = None
        second = None
        for name in ("current_first", "current_second"):
            with self.subTest(name=name):
                frame = FIXTURES / f"{name}.png"
                raw = ocr(name)
                self.assertEqual(raw[-1]["text"], "000L/LL")
                self.assertIsNone(observe_ore_inventory(frame, raw, client_version=VERSION))
                reader = Mock(return_value=line_reading())
                result = observe_ore_inventory(frame, raw, client_version=VERSION,
                                               line_reader=reader)
                self.assertIsNotNone(result)
                reader.assert_called_once_with(frame, LINE_ROI)
                self.assertEqual(result["balances"], {"shiny": 15662, "glowy": 1225, "starry": 77})
                self.assertEqual(result["ores"]["starry"]["source"], "same_frame_line_roi")
                self.assertEqual(result["local_counts"]["starry"]["full_ocr"][0]["text"], "000L/LL")
                self.assertEqual(result["local_counts"]["starry"]["readings"], line_reading())
                self.assertEqual(result["local_counts"]["starry"]["frame_sha256"],
                                 hashlib.sha256(frame.read_bytes()).hexdigest())
                if name == "current_first":
                    first = result
                else:
                    second = result
        self.assertNotEqual(first["frame_sha256"], second["frame_sha256"])
        self.assertFalse(first["reward_inventory_verified"])
        self.assertFalse(second["formal_success"])

    def test_line_read_is_not_used_for_valid_full_count_or_conflicting_full_count(self):
        reader = Mock(return_value=line_reading())
        self.assertIsNotNone(observe_ore_inventory(FIXTURES / "first.png", ocr(),
                                                   client_version=VERSION, line_reader=reader))
        reader.assert_not_called()
        frame = FIXTURES / "current_first.png"
        base = ocr("current_first")
        for text, confidence in (("78/1000", .88), ("77/1001", .88)):
            changed = [dict(item, text=text, confidence=confidence) if item["text"] == "000L/LL"
                       else item for item in base]
            with self.subTest(text=text):
                self.assertIsNone(observe_ore_inventory(frame, changed, client_version=VERSION,
                                                        line_reader=reader))
        self.assertEqual(reader.call_count, 2)
        valid = observe_ore_inventory(frame, base, client_version=VERSION,
                                      line_reader=Mock(return_value=line_reading()))
        strong_conflict = [dict(item, text="78/1000", confidence=.999)
                           if item["text"] == "000L/LL" else item for item in base]
        self.assertIsNone(observe_ore_inventory(frame, strong_conflict, client_version=VERSION,
                                                cached_local=valid["local_counts"]))

    def test_local_reading_and_cache_are_bound_to_original_frame_roi_and_ocr(self):
        first_frame = FIXTURES / "current_first.png"
        base = ocr("current_first")
        accepted = observe_ore_inventory(first_frame, base, client_version=VERSION,
                                         line_reader=Mock(return_value=line_reading()))
        cache = accepted["local_counts"]
        self.assertIsNone(observe_ore_inventory(first_frame, base, client_version=VERSION,
                                                cached_local={}))
        same = observe_ore_inventory(first_frame, base, client_version=VERSION,
                                     cached_local=cache)
        self.assertEqual(same, accepted)
        self.assertIsNone(observe_ore_inventory(FIXTURES / "current_second.png",
                                                ocr("current_second"), client_version=VERSION,
                                                cached_local=cache))
        for mutation in (
                lambda c: c["starry"].update(roi=[765, 622, 854, 650]),
                lambda c: c["starry"]["readings"][0].update(text="78/1000"),
                lambda c: c["starry"]["full_ocr"][0].update(text="77/1000"),
                lambda c: c["starry"].update(frame_sha256="0" * 64),
                lambda c: c["starry"].update(evidence_sha256="0" * 64),
        ):
            with self.subTest(mutation=mutation):
                changed = copy.deepcopy(cache)
                mutation(changed)
                self.assertIsNone(observe_ore_inventory(first_frame, base, client_version=VERSION,
                                                        cached_local=changed))
        for readings in ([], line_reading(confidence=.989), line_reading(text="77/1001"),
                         line_reading(text="78/1000") + line_reading(),
                         [{"text": "77/1000", "confidence": .99994, "bbox": [0, 0, 1, 1]}],
                         [{"text": "77/1000", "confidence": True, "bbox": list(LINE_ROI)}]):
            with self.subTest(readings=readings):
                self.assertIsNone(observe_ore_inventory(first_frame, base, client_version=VERSION,
                                                        line_reader=Mock(return_value=readings)))

    def test_current_equipment_surface_never_combines_different_client_versions(self):
        now = time.monotonic()
        first = snapshot("first", frame_id="a", observed=now - 1)
        second = snapshot("second", frame_id="b", observed=now)
        current = "19.32.21"
        a = read_ore_inventory_snapshot(first, client_version=current)
        b = read_ore_inventory_snapshot(second, client_version=current)
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertEqual(verify_stable_ore_inventory(a, b)["client_version"], current)
        self.assertIsNone(verify_stable_ore_inventory(a, dict(b, client_version="18.647.2")))
        self.assertIsNone(read_ore_inventory_snapshot(first, client_version="19.32.22"))

    def test_version_page_anchors_and_icons_fail_closed(self):
        path = FIXTURES / "first.png"
        base = ocr()
        self.assertIsNone(observe_ore_inventory(path, base, client_version="18.647.3"))
        self.assertIsNone(observe_ore_inventory(path, base, client_version=VERSION,
                                                baseline_resolution=(1920, 1080)))
        for label in ("英雄装备", "拖动图标为英雄配置装备", "X"):
            with self.subTest(label=label):
                self.assertIsNone(observe_ore_inventory(path, [x for x in base if x["text"] != label],
                                                        client_version=VERSION))
                duplicate = base + [copy.deepcopy(next(x for x in base if x["text"] == label))]
                self.assertIsNone(observe_ore_inventory(path, duplicate, client_version=VERSION))
        with TemporaryDirectory() as directory:
            image = cv2.imread(str(path))
            for x1, y1, x2, y2 in ((399, 620, 430, 654), (565, 620, 597, 654),
                                   (734, 620, 767, 654), (1200, 58, 1247, 105)):
                with self.subTest(roi=(x1, y1, x2, y2)):
                    changed = image.copy()
                    changed[y1:y2, x1:x2] = 0
                    filename = Path(directory) / "changed.png"
                    self.assertTrue(cv2.imwrite(str(filename), changed))
                    self.assertIsNone(observe_ore_inventory(filename, base, client_version=VERSION))

    def test_dimmed_page_with_stale_original_ocr_is_not_inventory(self):
        with TemporaryDirectory() as directory:
            image = cv2.imread(str(FIXTURES / "first.png"))
            dimmed = (image.astype("float32") * .65).astype("uint8")
            filename = Path(directory) / "dimmed.png"
            self.assertTrue(cv2.imwrite(str(filename), dimmed))
            self.assertIsNone(observe_ore_inventory(filename, ocr(), client_version=VERSION))

    def test_count_missing_duplicate_weak_conflict_and_invalid_number(self):
        path = FIXTURES / "first.png"
        base = ocr()
        count = next(x for x in base if x["text"] == "1225/5000")
        cases = [
            [x for x in base if x is not count],
            base + [copy.deepcopy(count)],
            [dict(x, confidence=.989) if x is count else x for x in base],
            [dict(x, confidence=float("nan")) if x is count else x for x in base],
            [dict(x, confidence=True) if x is count else x for x in base],
            [dict(x, text="1225/5000 123") if x is count else x for x in base],
            [dict(x, text="5001/5000") if x is count else x for x in base],
            [dict(x, text="1225/50000") if x is count else x for x in base],
            [dict(x, text="0/0") if x is count else x for x in base],
            [dict(x, text="-1/5000") if x is count else x for x in base],
            [dict(x, text="1225/NaN") if x is count else x for x in base],
            [dict(x, bbox=[715, 626, 821, 648]) if x is count else x for x in base],
            base + [{"text": "9/5000", "confidence": .999, "bbox": [597, 626, 703, 648]}],
        ]
        for index, items in enumerate(cases):
            with self.subTest(case=index):
                self.assertIsNone(observe_ore_inventory(path, items, client_version=VERSION))

    def test_stable_read_requires_distinct_ordered_fresh_frames_and_same_values(self):
        now = time.monotonic()
        first = read_ore_inventory_snapshot(snapshot("first", frame_id="first-capture", observed=now - 2),
                                            client_version=VERSION)
        second = read_ore_inventory_snapshot(snapshot("second", frame_id="second-capture", observed=now - 1),
                                             client_version=VERSION)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        stable = verify_stable_ore_inventory(first, second)
        self.assertEqual(stable["status"], "stable_inventory_read")
        self.assertFalse(stable["reward_inventory_verified"])
        self.assertFalse(stable["account_verified"])
        for changed in (dict(second, frame_id=first["frame_id"]),
                        dict(second, frame=first["frame"]),
                        dict(second, observed_at_monotonic=first["observed_at_monotonic"]),
                        dict(second, observed_at_monotonic=now - 60),
                        dict(second, ores={**second["ores"], "glowy": {**second["ores"]["glowy"],
                                                                      "amount": 1226}}),
                        dict(second, ores={**second["ores"], "starry": {**second["ores"]["starry"],
                                                                       "capacity": 1001}})):
            self.assertIsNone(verify_stable_ore_inventory(first, changed))
        self.assertIsNone(verify_stable_ore_inventory(first, second, max_gap_sec=float("nan")))

    def test_current_line_readings_stabilize_without_repeating_ocr(self):
        now = time.monotonic()
        captured = []
        for name, frame_id, observed in (("current_first", "first-current", now - 2),
                                         ("current_second", "second-current", now - 1)):
            shot = snapshot(name, frame_id=frame_id, observed=observed)
            shot.observations["ore_inventory"] = observe_ore_inventory(
                shot.screenshot_path, shot.observations["ocr"], client_version=VERSION,
                line_reader=Mock(return_value=line_reading()))
            captured.append(read_ore_inventory_snapshot(shot, client_version=VERSION))
        self.assertIsNotNone(captured[0])
        self.assertIsNotNone(captured[1])
        stable = verify_stable_ore_inventory(*captured)
        self.assertEqual(stable["ores"]["starry"], {"amount": 77, "capacity": 1000})
        self.assertNotEqual(stable["frames"][0]["frame_sha256"], stable["frames"][1]["frame_sha256"])
        self.assertFalse(stable["account_verified"])
        self.assertFalse(stable["reward_inventory_verified"])

    def test_vision_uses_same_frame_roi_for_current_full_ocr_regression(self):
        frame = FIXTURES / "current_first.png"
        provider = Mock()
        provider.recognize.return_value = [OCRText(item["text"], item["confidence"],
                                                   tuple(item["bbox"]))
                                           for item in ocr("current_first")]
        provider.recognize_line.return_value = [OCRText("77/1000", .99994, LINE_ROI)]
        recognizer = ScreenshotRecognizer(provider=provider)
        recognizer.client_version = VERSION
        recognizer.read_current_ores = True
        result = recognizer.recognize(frame, battle_details=False)
        self.assertEqual(result.scene, "popup")
        self.assertEqual(result.observations["ore_inventory"]["balances"]["starry"], 77)
        self.assertEqual([button["name"] for button in result.observations["buttons"]],
                         ["close_ore_inventory"])
        provider.recognize_line.assert_called_once_with(frame, LINE_ROI)

    def test_stable_read_malformed_frame_and_reordered_ores(self):
        now = time.monotonic()
        first = read_ore_inventory_snapshot(snapshot("first", frame_id="one", observed=now - 2),
                                            client_version=VERSION)
        second = read_ore_inventory_snapshot(snapshot("second", frame_id="two", observed=now - 1),
                                             client_version=VERSION)
        for malformed in (None, 123, ""):
            self.assertIsNone(verify_stable_ore_inventory({**first, "frame": malformed}, second))
        missing = dict(first)
        missing.pop("frame")
        self.assertIsNone(verify_stable_ore_inventory(missing, second))
        reordered = {**second, "ores": {name: second["ores"][name]
                                         for name in ("starry", "shiny", "glowy")}}
        self.assertIsNotNone(verify_stable_ore_inventory(first, reordered))

    def test_close_only_current_recognized_page_and_fresh_home(self):
        current = snapshot("first", frame_id="live-frame", observed=time.monotonic())
        current.observations["ore_inventory"] = observe_ore_inventory(
            current.screenshot_path, current.observations["ocr"], client_version=VERSION)
        home = SceneSnapshot("village", .95, FIXTURES / "second.png",
                             {"village_type": "home", "resource_source": "village_inventory",
                              "buttons": [{"name": "attack"}, {"name": "shop"}]})
        session = FakeSession(current, [home])
        with patch("autococ.ore_inventory.foreground_package", return_value=session.config.game.package_name):
            receipt = close_ore_inventory(session, current)
        self.assertEqual(receipt["status"], "home")
        self.assertEqual(len(session.taps), 1)
        self.assertFalse(receipt["reward_inventory_verified"])

        for mutation in (lambda s: replace(s, scene="unknown"),
                         lambda s: s.observations.update(ore_inventory=None),
                         lambda s: s.observations.update(observed_at_monotonic=time.monotonic() - 31),
                         lambda s: s.observations.update(account_in_use={"warning": True}),
                         lambda s: s.observations["ore_inventory"].update(frame_sha256="0" * 64)):
            with self.subTest(mutation=mutation):
                altered = snapshot("first", frame_id="live-frame", observed=time.monotonic())
                altered.observations["ore_inventory"] = observe_ore_inventory(
                    altered.screenshot_path, altered.observations["ocr"], client_version=VERSION)
                updated = mutation(altered)
                if isinstance(updated, SceneSnapshot):
                    altered = updated
                blocked = FakeSession(altered, [])
                with patch("autococ.ore_inventory.foreground_package", return_value=blocked.config.game.package_name):
                    with self.assertRaises(FlowError):
                        close_ore_inventory(blocked, altered)
                self.assertEqual(blocked.taps, [])

    def test_close_revalidates_cached_line_read_without_second_ocr(self):
        shot = snapshot("current_first", frame_id="current-live", observed=time.monotonic())
        reader = Mock(return_value=line_reading())
        shot.observations["ore_inventory"] = observe_ore_inventory(
            shot.screenshot_path, shot.observations["ocr"], client_version=VERSION,
            line_reader=reader)
        reader.assert_called_once()
        home = SceneSnapshot("village", .95, FIXTURES / "second.png",
                             {"village_type": "home", "resource_source": "village_inventory",
                              "buttons": [{"name": "attack"}, {"name": "shop"}]})
        session = FakeSession(shot, [home])
        with patch("autococ.ore_inventory.foreground_package",
                   return_value=session.config.game.package_name):
            self.assertEqual(close_ore_inventory(session, shot)["status"], "home")
        reader.assert_called_once()
        self.assertEqual(len(session.taps), 1)

        tampered = snapshot("current_first", frame_id="tampered", observed=time.monotonic())
        tampered.observations["ore_inventory"] = copy.deepcopy(shot.observations["ore_inventory"])
        tampered.observations["ore_inventory"]["local_counts"]["starry"]["readings"][0]["text"] = "78/1000"
        blocked = FakeSession(tampered, [])
        with patch("autococ.ore_inventory.foreground_package",
                   return_value=blocked.config.game.package_name):
            with self.assertRaises(FlowError):
                close_ore_inventory(blocked, tampered)
        self.assertEqual(blocked.taps, [])

    def test_close_rechecks_after_foreground_work(self):
        def current(path=FIXTURES / "first.png", *, age=0):
            now = time.monotonic()
            shot = SceneSnapshot("popup", .95, path,
                                 {"ocr": ocr(), "frame_id": "live-frame",
                                  "observed_at_monotonic": now - age,
                                  "baseline_resolution": [1280, 720], "account_in_use": None})
            shot.observations["ore_inventory"] = observe_ore_inventory(
                shot.screenshot_path, shot.observations["ocr"], client_version=VERSION)
            return shot

        for mode in ("local_timeout", "stale_age", "new_snapshot", "changed_frame"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                source = cv2.imread(str(FIXTURES / "first.png"))
                path = Path(directory) / "current.png"
                self.assertTrue(cv2.imwrite(str(path), source))
                shot = current(path, age=7.85 if mode == "stale_age" else 0)
                session = FakeSession(shot, [])

                def foreground(*args, **kwargs):
                    if mode == "local_timeout":
                        self.assertLessEqual(kwargs["timeout_sec"], .1)
                        time.sleep(.11)
                    elif mode == "stale_age":
                        time.sleep(.25)
                    elif mode == "new_snapshot":
                        session.last_snapshot = snapshot("second", frame_id="new", observed=time.monotonic())
                    elif mode == "changed_frame":
                        changed = source.copy()
                        changed[0, 0] = (0, 0, 0)
                        self.assertTrue(cv2.imwrite(str(path), changed))
                    return session.config.game.package_name

                with patch("autococ.ore_inventory.foreground_package", side_effect=foreground):
                    with self.assertRaises(FlowError):
                        close_ore_inventory(session, shot,
                                            timeout_sec=.1 if mode == "local_timeout" else 2)
                self.assertEqual(session.taps, [])


if __name__ == "__main__":
    unittest.main()
