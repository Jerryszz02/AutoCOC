"""Map feature reuse is local to an attack and keyed on detector input."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from autococ import terrain


def test_motion_still_compares_each_pair_and_invalidates_changed_input(monkeypatch):
    source = np.random.default_rng(42).integers(0, 255, (720, 1280), dtype=np.uint8)
    frames = {Path("start"): source, Path("same"): source.copy(),
              Path("moved"): np.roll(source, 20, axis=1)}
    monkeypatch.setattr(terrain, "read_frame", lambda path, flags: frames[path])

    def compare(name):
        return terrain.measure_camera_motion(Path("start"), Path(name), verify_landmarks=True)

    still = compare("same")
    moved = compare("moved")
    assert still["stationary"] is True and moved["stationary"] is False
    with terrain.camera_feature_scope():
        assert compare("same") == still
        cache = terrain._feature_cache.get()
        assert len(cache) == 1
        assert compare("moved") == moved
        frames[Path("same")] = frames[Path("moved")]
        assert compare("same") == moved
        assert len(cache) == 2
        frames[Path("same")] = np.zeros_like(source)
        assert compare("same")["stationary"] is None
    assert not cache and terrain._feature_cache.get() is None


def test_feature_window_is_bounded_and_cleared_on_error(monkeypatch):
    calls = []

    class Detector:
        def detectAndCompute(self, image, mask):
            assert mask.shape == (720, 1280) and np.count_nonzero(mask) == 340 * 810
            calls.append(int(image[200, 300]))
            return (), None

    monkeypatch.setattr(cv2, "ORB_create", lambda nfeatures: Detector())

    def extract(n):
        terrain._camera_features(np.full((720, 1280), n, np.uint8))

    with pytest.raises(RuntimeError), terrain.camera_feature_scope():
        cache = terrain._feature_cache.get()
        for i in range(1, 10):
            extract(0)
            extract(i)
            assert len(cache) <= 6
        extract(1)
        assert calls == [*range(10), 1]
        raise RuntimeError("stop")
    assert not cache and terrain._feature_cache.get() is None
    extract(0)
    extract(0)
    assert calls[-2:] == [0, 0]
