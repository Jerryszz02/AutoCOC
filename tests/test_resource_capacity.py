"""Check storage evidence and input guards for the 19.32.21 village HUD."""

from pathlib import Path
from types import SimpleNamespace
from itertools import cycle
import time
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from autococ.combat import _reconcile_return_inventory
from autococ.errors import FlowError, StopRequested
from autococ.ocr import OCRText
from autococ.resource_capacity import (_tooltip_border_absent, read_resource_capacity,
                                       read_tooltip_capacity, verified_overstock, verified_unknown_tooltip)
from autococ.scene import SceneSnapshot
from autococ.session import GameSession


INVENTORY = {"gold": 100, "elixir": 200, "dark_elixir": 30, "gems": 5}


def home(name="home.png", *, scene="village", resources=None):
    path = Path(name)
    return SceneSnapshot(scene, .95, path, {
        "village_type": "home", "village_type_evidence": {"type": "home", "frame": str(path)},
        "resource_source": "village_inventory", "resources": INVENTORY.copy() if resources is None else resources,
        "resource_evidence": {key: {"confidence": .99} for key in ("gold", "elixir", "dark_elixir")},
        "buttons": [{"name": "attack", "confidence": .95}], "baseline_resolution": [1280, 720],
        "frame_id": name, "observed_at_monotonic": time.monotonic(),
    })


class Provider:
    def __init__(self, texts):
        self.texts = iter(texts)

    def recognize_line_image(self, image):
        return [OCRText(*next(self.texts))]


class ReaderSession:
    client_version = "19.32.21"
    client_version_code = 190032022

    def __init__(self, frames):
        self.frames = iter(frames)
        self.recognizer = SimpleNamespace(provider=Provider([]))
        self.taps = []

    def tap(self, snapshot, point, *, reason):
        self.taps.append((snapshot, point))

    def observe(self, label):
        return next(self.frames)


class CapacityTests(unittest.TestCase):
    def _gold_detail(self):
        import cv2

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "gold.png"
        image = np.zeros((1440, 2560, 3), dtype=np.uint8)
        image[120:122, 1734:2430] = 255
        path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
        detail = SceneSnapshot("unknown", 0, path, {
            "baseline_resolution": [1280, 720], "source_resolution": [2560, 1440], "ocr": [],
        })
        provider = Provider(cycle([
            ("最大储量:", .917), ("最大储量：", .999), ("32000000", .999),
            ("32 000 000", .999), ("最大储量:", .917), ("最大储量：", .999), ("最大储量：", .999),
        ]))
        return detail, provider

    def _home_icon(self, path):
        mocked = patch("autococ.resource_capacity.recognize_village_type", return_value={
            "type": "home", "frame": str(path), "scores": {"home": .98, "builder_base": .11},
        })
        self.addCleanup(mocked.stop)
        return mocked.start()

    def test_unknown_tooltip_has_strict_source_bound_proof(self):
        detail, provider = self._gold_detail()
        path = detail.screenshot_path
        icon = self._home_icon(path)
        proof = read_tooltip_capacity(path, "gold", provider)
        self.assertEqual(proof["capacity"], 32_000_000)
        self.assertEqual(proof["ocr"]["label_source"], "native_2x")
        self.assertTrue(all(proof["ocr"][key] >= .95 for key in (
            "label_raw", "label_white", "number_raw", "number_white")))
        self.assertTrue(verified_unknown_tooltip(detail, "gold", proof, provider))
        for key in ("account_in_use", "request_dialog"):
            detail.observations[key] = {"message": "modal"}
            self.assertFalse(verified_unknown_tooltip(detail, "gold", proof, provider))
            detail.observations.pop(key)
        detail.observations["ocr"].append({"text": "另一个设备正在连接这个村庄。", "confidence": .99})
        self.assertFalse(verified_unknown_tooltip(detail, "gold", proof, provider))
        detail.observations["ocr"].pop()
        self.assertFalse(verified_unknown_tooltip(detail, "gold", {**proof, "capacity": 28_000_000}, provider))
        icon.return_value["type"] = "builder_base"
        self.assertFalse(verified_unknown_tooltip(detail, "gold", proof, provider))
        icon.return_value["type"] = "home"
        path.write_bytes(b"changed")
        self.assertFalse(verified_unknown_tooltip(detail, "gold", proof, provider))

    def test_unrecognized_version_cannot_open_or_authorize_close(self):
        detail, provider = self._gold_detail()
        proof = read_tooltip_capacity(detail.screenshot_path, "gold", provider)
        session = ReaderSession([])
        session.client_version = "unsupported"
        with self.assertRaisesRegex(FlowError, "unsupported"):
            read_resource_capacity(session, home(), "gold")
        self.assertEqual(session.taps, [])
        self.assertIsNone(read_tooltip_capacity(detail.screenshot_path, "gold", provider, session.client_version))
        self.assertFalse(verified_unknown_tooltip(detail, "gold", proof, provider, session.client_version))

    def test_dark_elixir_overstock_exception_is_bounded_to_the_verified_build(self):
        session = ReaderSession([])
        self.assertTrue(verified_overstock(session, "dark_elixir", 541_900, 530_000))
        self.assertFalse(verified_overstock(session, "dark_elixir", 541_901, 530_000))
        self.assertFalse(verified_overstock(session, "gold", 541_900, 530_000))
        self.assertFalse(verified_overstock(session, "dark_elixir", 541_900, 531_000))
        session.client_version_code = 0
        self.assertFalse(verified_overstock(session, "dark_elixir", 541_900, 530_000))

    def test_native_label_fallback_rejects_conflict_and_number_disagreement(self):
        detail, _ = self._gold_detail()
        path = detail.screenshot_path
        common = [("最大储量:", .917), ("最大储量：", .999),
                  ("29000000", .999), ("29 000 000", .999), ("最大储量:", .917)]
        self.assertIsNone(read_tooltip_capacity(path, "gold", Provider(common + [
            ("最大储量：", .999), ("每小时产量：", .999)])))
        conflict = common.copy()
        conflict[3] = ("28 000 000", .999)
        self.assertIsNone(read_tooltip_capacity(path, "gold", Provider(conflict + [
            ("最大储量：", .999), ("最大储量：", .999)])))
        # A strong, conflicting baseline white label must not be overwritten.
        white_conflict = common.copy()
        white_conflict[1] = ("每小时产量：", .999)
        self.assertIsNone(read_tooltip_capacity(path, "gold", Provider(white_conflict)))
        # The native fallback is an atomic pair; old baseline white cannot
        # substitute for a missing or conflicting native white result.
        self.assertIsNone(read_tooltip_capacity(path, "gold", Provider(common + [
            ("最大储量：", .999), ("每小时产量：", .91)])))

    def test_tooltip_source_must_remain_unchanged_during_ocr(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mutable.png"
            path.write_bytes(b"before")
            image = np.zeros((720, 1280, 3), dtype=np.uint8)
            image[60, 867:1215] = 255

            class MutatingProvider(Provider):
                def recognize_line_image(self, image):
                    path.write_bytes(b"after")
                    return super().recognize_line_image(image)

            texts = [("最大储量：", .99), ("最大储量：", .99),
                     ("29000000", .99), ("29 000 000", .99)]
            with patch("autococ.resource_capacity.read_frame", return_value=image):
                self.assertIsNone(read_tooltip_capacity(path, "gold", MutatingProvider(texts)))

    def test_unknown_tooltip_close_is_one_source_bound_input(self):
        detail, provider = self._gold_detail()
        self._home_icon(detail.screenshot_path)
        proof = read_tooltip_capacity(detail.screenshot_path, "gold", provider)
        detail.observations["observed_at_monotonic"] = time.monotonic()
        sent = []
        session = GameSession.__new__(GameSession)
        session.client_version, session.client_version_code = "19.32.21", 190032022
        session._binding = None
        session._uncertain_input = False
        session.config = SimpleNamespace(game=SimpleNamespace(baseline_resolution=(1280, 720),
                                                              package_name="com.supercell.clashofclans"),
                                         runtime=SimpleNamespace(step_timeout_sec=5, dry_run=False))
        session.capture = SimpleNamespace(adb=object(), serial="fake", input_display_id=1)
        session.context = SimpleNamespace(capture=session.capture, screen_resolution=(2560, 1440),
                                          _scale_point=lambda p: tuple(2*v for v in p),
                                          tap_xy=lambda *args, **kwargs: sent.append((args, kwargs)))
        session.recognizer = SimpleNamespace(provider=provider)
        session.last_snapshot = detail
        session._active_resource_capacity = {"resource": "gold", "input_generation": 1}
        session._input_attempt_generation = 1
        session.action_count = 1
        session.check_deadline = lambda: None
        session.event = lambda *args, **kwargs: None
        with patch("autococ.session.foreground_package", return_value="com.supercell.clashofclans"):
            with self.assertRaises(FlowError):
                session.close_verified_resource_tooltip(detail, "gold", (1150, 37), proof)
            self.assertEqual(sent, [])
            session.close_verified_resource_tooltip(detail, "gold", (980, 12), proof)
            self.assertEqual(len(sent), 1)
            self.assertEqual(session.action_count, 2)
            self.assertEqual(session._input_attempt_generation, 2)
            self.assertIsNone(session.last_snapshot)
            with self.assertRaises(FlowError):
                session.close_verified_resource_tooltip(detail, "gold", (980, 12), proof)
        self.assertEqual(len(sent), 1)
        for change in ("stale", "stop", "foreground", "display", "modal", "expired_after_ocr"):
            with self.subTest(change=change):
                session.last_snapshot = detail
                session._active_resource_capacity = {"resource": "gold", "input_generation": 2}
                detail.observations["observed_at_monotonic"] = time.monotonic()
                session.check_deadline = lambda: None
                session.capture.input_display_id = 1
                detail.observations["request_dialog"] = None
                if change == "stale":
                    detail.observations["observed_at_monotonic"] -= 31
                elif change == "stop":
                    session.check_deadline = lambda: (_ for _ in ()).throw(StopRequested("stop"))
                elif change == "display":
                    session.capture.input_display_id = None
                elif change == "modal":
                    detail.observations["request_dialog"] = {"open": True}
                with patch("autococ.session.foreground_package", return_value=(
                        "other.package" if change == "foreground" else "com.supercell.clashofclans")):
                    if change == "expired_after_ocr":
                        real_monotonic = time.monotonic
                        readings = iter((real_monotonic(), real_monotonic() + 31))
                        with patch("autococ.session.time.monotonic",
                                   side_effect=lambda: next(readings, real_monotonic() + 31)):
                            with self.assertRaises(FlowError):
                                session.close_verified_resource_tooltip(detail, "gold", (980, 12), proof)
                    else:
                        with self.assertRaises((FlowError, StopRequested)):
                            session.close_verified_resource_tooltip(detail, "gold", (980, 12), proof)
                self.assertEqual(len(sent), 1)
        detail.observations["request_dialog"] = None
        detail.observations["observed_at_monotonic"] = time.monotonic()
        session.check_deadline = lambda: None
        session.capture.input_display_id = 1
        session.last_snapshot = detail
        session._active_resource_capacity = {"resource": "gold", "input_generation": 2}
        session.context.tap_xy = lambda *args, **kwargs: (_ for _ in ()).throw(OSError("uncertain transport"))
        with patch("autococ.session.foreground_package", return_value="com.supercell.clashofclans"):
            with self.assertRaises(OSError):
                session.close_verified_resource_tooltip(detail, "gold", (980, 12), proof)
            self.assertIsNone(session.last_snapshot)
            self.assertIsNone(session._active_resource_capacity)
            self.assertEqual(session._input_attempt_generation, 3)
            with self.assertRaises(FlowError):
                session.close_verified_resource_tooltip(detail, "gold", (980, 12), proof)
        self.assertEqual(len(sent), 1)

    def test_dark_elixir_uses_its_own_border_and_requires_agreeing_reads(self):
        import cv2

        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[158, 913:1260] = 210
        labels = [("最大储量：", .99)] * 2
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dark.png"
            path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            proof = read_tooltip_capacity(path, "dark_elixir", Provider(labels + [("530 000", .99)] * 2))
            self.assertEqual(proof["capacity"], 530_000)
            self.assertEqual(proof["geometry"]["number_roi"], (1144, 160, 1250, 186))
            self.assertFalse(_tooltip_border_absent(path, "dark_elixir"))
            self.assertTrue(_tooltip_border_absent(path, "gold"))
            self.assertIsNone(read_tooltip_capacity(path, "gold", Provider([])))
            for other in [("530000", .91), ("30000", .99)]:
                provider = Provider(labels + [("530000", .99), other])
                self.assertIsNone(read_tooltip_capacity(path, "dark_elixir", provider))

    def test_tooltip_requires_border_and_dual_ocr_agreement(self):
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[60, 867:1215] = 255
        texts = [("最大储量：", .99), ("最大储量：", .99),
                 ("29000000", .99), ("29 000 000", .99)]
        with TemporaryDirectory() as directory, patch("autococ.resource_capacity.read_frame", return_value=image):
            frame = Path(directory) / "synthetic.png"
            frame.write_bytes(b"synthetic fixture; image supplied by read_frame")
            self.assertEqual(read_tooltip_capacity(frame, "gold", Provider(texts))["capacity"], 29_000_000)
            image[60] = 0
            self.assertIsNone(read_tooltip_capacity(frame, "gold", Provider(texts)))
            image[60, 867:1215] = 255
            wrong = texts[:3] + [("28 000 000", .99)]
            self.assertIsNone(read_tooltip_capacity(frame, "gold", Provider(wrong)))

    def test_reader_closes_only_verified_home_detail_and_checks_inventory(self):
        before, detail, closing, closed = home(), home("detail.png"), home("closing.png"), home("closed.png")
        session = ReaderSession([detail, closing, closed])
        proof = {"capacity": 500, "resource": "gold", "frame": str(detail.screenshot_path)}
        with patch("autococ.resource_capacity.read_tooltip_capacity", side_effect=[proof, None, None]), patch(
                "autococ.resource_capacity._tooltip_border_absent", return_value=True), patch(
                "autococ.resource_capacity.recognize_village_type", return_value={"type": "home"}):
            result, final, paths = read_resource_capacity(session, before, "gold")
        self.assertEqual(result["capacity"], 500)
        self.assertIs(final, closed)
        self.assertEqual(paths, [detail.screenshot_path, closing.screenshot_path, closed.screenshot_path])
        self.assertEqual([point for _, point in session.taps], [(1150, 37), (980, 12)])

        session = ReaderSession([home("unknown.png", scene="unknown"),
                                 home("unknown-settled.png", scene="unknown")])
        with patch("autococ.resource_capacity.read_tooltip_capacity", return_value=proof), patch(
                "autococ.resource_capacity.recognize_village_type", return_value={"type": "home"}):
            with self.assertRaises(FlowError):
                read_resource_capacity(session, before, "gold")
        self.assertEqual(len(session.taps), 1)

    def test_reader_rejects_unreadable_but_visibly_open_tooltip_after_close_tap(self):
        before, detail = home(), home("detail.png")
        session = ReaderSession([detail, *(home(f"closing-{n}.png") for n in range(4))])
        proof = {"capacity": 500, "resource": "gold", "frame": str(detail.screenshot_path)}
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[60, 867:1215] = 255
        with patch("autococ.resource_capacity.read_tooltip_capacity", side_effect=[proof, None, None, None, None]), patch(
                "autococ.resource_capacity.recognize_village_type", return_value={"type": "home"}), patch(
                "autococ.resource_capacity.read_frame", return_value=image):
            with self.assertRaises(FlowError):
                read_resource_capacity(session, before, "gold")
        self.assertEqual(len(session.taps), 2)

    def test_network_interruption_preempts_tooltip_detection_and_further_input(self):
        for stage in ("first", "second", "close"):
            with self.subTest(stage=stage):
                detail = home("detail.png")
                lost = home("network.png", scene="disconnected")
                session = ReaderSession([lost] if stage == "first" else [detail, lost])
                result = {"capacity": 500, "resource": "gold"} if stage == "close" else None
                with patch("autococ.resource_capacity.read_tooltip_capacity", return_value=result) as read, patch(
                        "autococ.resource_capacity.recognize_village_type", return_value={"type": "home"}):
                    with self.assertRaisesRegex(FlowError, "Game interruption: disconnected"):
                        read_resource_capacity(session, home(), "gold")
                self.assertEqual(len(session.taps), 2 if stage == "close" else 1)
                self.assertEqual(read.call_count, int(stage != "first"))

    def test_reader_stops_on_modal_during_close_observation(self):
        before, detail = home(), home("detail.png")
        modal = home("account-modal.png", scene="unknown")
        modal.observations["account_in_use"] = {"message": "other device"}
        session = ReaderSession([detail, modal])
        proof = {"capacity": 500, "resource": "gold", "frame": str(detail.screenshot_path)}
        with patch("autococ.resource_capacity.read_tooltip_capacity", return_value=proof), patch(
                "autococ.resource_capacity.recognize_village_type", return_value={"type": "home"}):
            with self.assertRaisesRegex(FlowError, "another scene or modal"):
                read_resource_capacity(session, before, "gold")
        self.assertEqual(len(session.taps), 2)
        partial = home("partial-account.png", scene="unknown")
        partial.observations["ocr"] = [{"text": "另一个设备正在连接这个村庄。", "confidence": .99}]
        session = ReaderSession([detail, partial])
        with patch("autococ.resource_capacity.read_tooltip_capacity", return_value=proof), patch(
                "autococ.resource_capacity.recognize_village_type", return_value={"type": "home"}):
            with self.assertRaisesRegex(FlowError, "another scene or modal"):
                read_resource_capacity(session, before, "gold")
        self.assertEqual(len(session.taps), 2)

    def test_reader_waits_through_one_close_animation_for_two_clean_frames(self):
        before = home()
        opening, detail = home("opening.png", scene="unknown"), home("detail.png")
        closing, closed, closed_again = home("closing.png"), home("closed.png"), home("closed-again.png")
        session = ReaderSession([opening, detail, closing, closed, closed_again])
        proof = {"capacity": 500, "resource": "gold", "frame": str(detail.screenshot_path)}
        with patch("autococ.resource_capacity.read_tooltip_capacity", side_effect=[None, proof, proof, None, None]), patch(
                "autococ.resource_capacity._tooltip_border_absent", return_value=True), patch(
                "autococ.resource_capacity.recognize_village_type", return_value={"type": "home"}):
            result, final, paths = read_resource_capacity(session, before, "gold")
        self.assertEqual(result, proof)
        self.assertIs(final, closed_again)
        self.assertEqual(paths, [frame.screenshot_path for frame in (opening, detail, closing, closed, closed_again)])
        self.assertEqual(len(session.taps), 2)

    def test_reader_rejects_bad_inventory_or_confidence_before_input(self):
        bad = home(resources={**INVENTORY, "gems": None})
        session = ReaderSession([])
        with self.assertRaises(FlowError):
            read_resource_capacity(session, bad, "gold")
        self.assertEqual(session.taps, [])
        bad = home()
        bad.observations["resource_evidence"]["gold"]["confidence"] = float("nan")
        with self.assertRaises(FlowError):
            read_resource_capacity(session, bad, "gold")
        self.assertEqual(session.taps, [])

    def test_reconciliation_uses_verified_cap_only_for_positive_shortfall(self):
        settlement = {"loot": {"gold": 30, "elixir": 20, "dark_elixir": 0},
                      "bonus": {"gold": 10, "elixir": 0, "dark_elixir": 0}}
        before = INVENTORY.copy()
        after = {"gold": 120, "elixir": 220, "dark_elixir": 30, "gems": 5}
        session = SimpleNamespace(client_version="19.32.21", client_version_code=190032022)
        current = home(resources=after)
        proof = {"capacity": 120, "resource": "gold", "frame": "detail.png"}
        with patch("autococ.combat.read_resource_capacity", return_value=(proof, current, [Path("detail.png")])) as reader:
            metrics, _ = _reconcile_return_inventory(session, current, before, after, settlement, 0, [],
                                                     allow_capacity=True)
        reader.assert_called_once()
        self.assertTrue(metrics["inventory_reconciled"])
        self.assertEqual(metrics["inventory_reconciliation_method"], "capacity_capped")
        self.assertEqual((metrics["battle_credited_gold"], metrics["overflow_gold"]), (20, 20))

        exact = {**after, "gold": 140}
        with patch("autococ.combat.read_resource_capacity") as reader:
            metrics, _ = _reconcile_return_inventory(session, current, before, exact, settlement, 0, [],
                                                     allow_capacity=True)
        reader.assert_not_called()
        self.assertEqual(metrics["inventory_reconciliation_method"], "exact")
        self.assertEqual((metrics["battle_credited_gold"], metrics["overflow_gold"]), (40, 0))

        with patch("autococ.combat.read_resource_capacity") as reader:
            metrics, _ = _reconcile_return_inventory(session, current, before, after, settlement, 0, [],
                                                     allow_capacity=False)
        reader.assert_not_called()
        self.assertFalse(metrics["inventory_reconciled"])
        self.assertNotIn("battle_credited_gold", metrics)

        too_high = {**after, "gold": 141}
        with patch("autococ.combat.read_resource_capacity") as reader:
            metrics, _ = _reconcile_return_inventory(session, current, before, too_high, settlement, 0, [],
                                                     allow_capacity=True)
        reader.assert_not_called()
        self.assertFalse(metrics["inventory_reconciled"])

    def test_modern_eight_digit_gold_needs_first_digit_and_two_strong_reads(self):
        import cv2
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[60, 867:1215] = 210
        # The first digit of a 32M gold cap begins at x=1067 at baseline.
        image[65:82, 1067:1071] = 255
        image[65:82, 1105:1115] = 210

        class Digits:
            def recognize_line_image(self, crop):
                if crop.shape[1] == 96:
                    return [OCRText("最大储量：", .99)]
                intact = crop[6, :8].max() == 255
                return [OCRText("32 000 000", .96 if intact else .9165)]

        with TemporaryDirectory() as root:
            path = Path(root) / "sample.png"
            path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            read = lambda provider: read_tooltip_capacity(path, "gold", provider, "19.32.21")
            result = read(Digits())
            self.assertIsNotNone(result)
            self.assertEqual(result["capacity"], 32_000_000)
            labels = [("最大储量：", .99)] * 2
            for other in [("32 000 000", .9165), ("2 000 000", .99)]:
                self.assertIsNone(read(Provider(labels + [("32 000 000", .99), other])))
            image[60] = 0
            path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            self.assertIsNone(read(Digits()))

    def test_modern_elixir_keeps_padding_and_rejects_weak_white_read(self):
        import cv2
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[109, 867:1215] = 210
        image[114:128, 1066:1075] = 255

        class Digits:
            def recognize_line_image(self, crop):
                if crop.shape[1] == 96:
                    return [OCRText("最大储量：", .99)]
                padding = np.flatnonzero(crop[6, :, 0] == 255)[0]
                return [OCRText("33 000 000", .965 if padding >= 6 else .9303)]

        with TemporaryDirectory() as root:
            path = Path(root) / "sample.png"
            path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            proof = read_tooltip_capacity(path, "elixir", Digits(), "19.32.21")
            self.assertIsNotNone(proof)
            self.assertEqual(proof["capacity"], 33_000_000)
            for reading in [("33 000 000", .93), ("3 000 000", .99)]:
                provider = Provider([("最大储量：", .99)]*2 + [("33 000 000", .99), reading])
                self.assertIsNone(read_tooltip_capacity(path, "elixir", provider, "19.32.21"))

if __name__ == "__main__":
    unittest.main()
