"""Parallel template work must agree with ordered, frame-local scans."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from autococ import hero_state
from autococ.vision import _match_templates


def test_match_results_keep_input_order_and_misses(monkeypatch):
    release = Event()
    image = object()
    paths = [Path("first"), Path("missing"), Path("last")]
    roi = (5, 10, 50, 95)

    def match(source, path, *, roi, scales, mask_kind):
        assert source is image and roi == (5, 10, 50, 95)
        assert scales == (1.0, 1.1) and mask_kind == "pet"
        if path == paths[0]:
            assert release.wait(timeout=5)
        elif path == paths[1]:
            return None
        else:
            release.set()
        return {"template": path.name, "confidence": .95}

    monkeypatch.setattr(hero_state, "_match", match)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = _match_templates(pool, image, paths, roi, (1.0, 1.1), mask_kind="pet")
    assert results == [{"template": "first", "confidence": .95}, None,
                       {"template": "last", "confidence": .95}]


def test_failed_match_cannot_produce_partial_results(monkeypatch):
    def match(image, path, **kwargs):
        if path.name == "broken":
            raise ValueError("unreadable")
        return {"confidence": 1.0}

    monkeypatch.setattr(hero_state, "_match", match)
    with ThreadPoolExecutor(max_workers=2) as pool, pytest.raises(ValueError, match="unreadable"):
        _match_templates(pool, object(), [Path("first"), Path("broken")], (0, 0, 100, 100))


@pytest.mark.parametrize("kind", [None, "pet"])
def test_repeated_scan_matches_serial_opencv_without_modifying_pixels(kind, tmp_path):
    rng = np.random.default_rng(10)
    image = rng.integers(0, 255, size=(90, 200, 3), dtype=np.uint8)
    before = image.copy()
    paths = [tmp_path / f"{i}.png" for i in range(4)]
    for i, path in enumerate(paths):
        cv2.imencode(".png", image[30:55, 10 + 40*i:42 + 40*i])[1].tofile(path)
    roi, scales = (4, 18, 194, 70), (1.0, 1.05, 1.1)
    expected = [hero_state._match(image, p, roi, scales, mask_kind=kind) for p in paths]
    assert all(expected)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(3):
            assert _match_templates(pool, image, paths, roi, scales, mask_kind=kind) == expected
    assert np.array_equal(image, before)
