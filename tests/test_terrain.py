from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from autococ.terrain import measure_camera_motion, measure_cloud_cover


class CloudCoverTests(unittest.TestCase):
    def test_thin_cloud_needs_both_map_and_control_coverage(self):
        import cv2
        import numpy as np

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scout.png"
            for rows, controls, expected in ((50, 0, False), (0, 60, False), (50, 60, True),
                                              (90, 0, True), (0, 0, False)):
                with self.subTest(rows=rows, controls=controls):
                    image = np.full((720, 1280, 3), (50, 115, 77), dtype=np.uint8)
                    image[150:150 + rows, 240:1050] = 240
                    image[500:500 + controls, :180] = 240
                    cv2.imwrite(str(path), image)
                    self.assertIs(measure_cloud_cover(path)["obscured"], expected)

    def test_white_hud_outside_map_does_not_hide_clear_map(self):
        import cv2
        import numpy as np

        image = np.full((720, 1280, 3), 255, dtype=np.uint8)
        image[150:490, 240:1050] = (50, 115, 77)
        with TemporaryDirectory() as temp:
            path = Path(temp)/"clear-map.png"
            cv2.imwrite(str(path), image)
            self.assertFalse(measure_cloud_cover(path)["obscured"])
            image[:] = 240
            cv2.imwrite(str(path), image)
            self.assertTrue(measure_cloud_cover(path)["obscured"])


class CameraMotionTests(unittest.TestCase):
    def test_map_remains_stationary_when_labels_and_hud_change(self):
        import cv2
        import numpy as np

        source = np.random.default_rng(433).integers(0, 256, (720, 1280), dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            before, after = Path(tmp) / "before.png", Path(tmp) / "after.png"
            cv2.imwrite(str(before), source)
            source[:100] = 255
            source[560:] = 0
            cv2.putText(source, "Level", (500, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 2)
            cv2.imwrite(str(after), source)
            motion = measure_camera_motion(before, after, verify_landmarks=True)
            self.assertIs(motion["stationary"], True)
            self.assertGreater(motion["inliers"], 400)

    def test_translation_is_distinguished_from_stationary_map_at_two_resolutions(self) -> None:
        import cv2
        import numpy as np

        source = np.random.default_rng(417).integers(0, 256, (720, 1280), dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            before, after = Path(tmp) / "before.png", Path(tmp) / "after.png"
            cv2.imwrite(str(before), source)
            for dx, dy in ((0, 0), (80, 0), (-60, 30)):
                with self.subTest(translation=(dx, dy)):
                    shifted = cv2.warpAffine(source, np.float32([[1, 0, dx], [0, 1, dy]]), (1280, 720))
                    cv2.imwrite(str(after), cv2.resize(shifted, (2560, 1440), interpolation=cv2.INTER_NEAREST))
                    motion = measure_camera_motion(before, after)
                    self.assertIs(motion["stationary"], dx == dy == 0)
                    self.assertAlmostEqual(motion["affine"][0][2], dx, delta=2)
                    self.assertAlmostEqual(motion["affine"][1][2], dy, delta=2)

    def test_missing_unrelated_or_transformed_map_does_not_authorize_a_retry(self) -> None:
        import cv2
        import numpy as np

        rng = np.random.default_rng(418)
        source = rng.integers(0, 256, (720, 1280), dtype=np.uint8)
        cases = {
            "blank": np.zeros_like(source),
            "unrelated": rng.integers(0, 256, source.shape, dtype=np.uint8),
            "zoom": cv2.warpAffine(source, cv2.getRotationMatrix2D((640, 360), 0, 1.12), (1280, 720)),
            "rotation": cv2.warpAffine(source, cv2.getRotationMatrix2D((640, 360), 8, 1), (1280, 720)),
        }
        with TemporaryDirectory() as tmp:
            before, after = Path(tmp) / "before.png", Path(tmp) / "after.png"
            cv2.imwrite(str(before), source)
            for name, transformed in cases.items():
                with self.subTest(case=name):
                    cv2.imwrite(str(after), transformed)
                    self.assertIsNone(measure_camera_motion(before, after)["stationary"])


if __name__ == "__main__":
    unittest.main()
