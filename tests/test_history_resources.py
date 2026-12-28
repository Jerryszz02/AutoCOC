"""A replay can share computation, but never a prior decision or a live resource."""
from decimal import Decimal
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autococ import images, ocr, terrain, tool_campaign as campaign
from autococ.config import OCRConfig
from autococ.history_resources import current_history, history_resources


def test_engines_are_local_to_one_replay_and_configuration(monkeypatch):
    monkeypatch.setattr(ocr, "RapidOCRProvider", lambda cfg: object())
    make = ocr.create_ocr_provider
    cfg = OCRConfig()
    assert make(cfg) is not make(cfg)
    with history_resources():
        state = current_history.get()
        first = make(cfg)
        assert make(OCRConfig()) is first
        other = make(OCRConfig(max_side_len=1280))
        assert other is not first
        token = ocr.inference_threads.set(ocr.inference_threads.get() + 1)
        try:
            assert make(cfg) is not first
        finally:
            ocr.inference_threads.reset(token)
        assert len(state.providers) <= 2
        assert isinstance(make(OCRConfig(provider="disabled")), ocr.NullOCRProvider)
    assert not state.providers
    assert make(cfg) is not first


def test_nested_exception_releases_only_inner_replay(monkeypatch):
    monkeypatch.setattr(ocr, "RapidOCRProvider", lambda cfg: object())
    with history_resources():
        outer = current_history.get()
        features = terrain._feature_cache.get()
        engine = ocr.create_ocr_provider(OCRConfig())
        with pytest.raises(RuntimeError), history_resources():
            inner = current_history.get()
            assert inner is not outer
            assert terrain._feature_cache.get() is not features
            assert ocr.create_ocr_provider(OCRConfig()) is not engine
            raise RuntimeError
        assert not inner.providers
        assert current_history.get() is outer
        assert terrain._feature_cache.get() is features
        assert ocr.create_ocr_provider(OCRConfig()) is engine
    assert current_history.get() is terrain._feature_cache.get() is None


def test_history_frame_cache_is_bounded_separate_and_invalidated(tmp_path):
    def write(path, value):
        pixels = np.full((5, 5, 3), value, dtype=np.uint8)
        path.write_bytes(cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 0])[1].tobytes())

    path = tmp_path / "frame.png"
    write(path, 11)
    live = images.read_frame(path)
    before = images._frame.cache_info()
    with history_resources():
        cache = current_history.get().decode
        previous = images.read_frame(path)
        assert previous is not live
        assert images.read_frame(path) is previous
        st = path.stat()
        replacement = tmp_path / "replace.png"
        write(replacement, 40)
        assert st.st_size == replacement.stat().st_size
        os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
        replacement.replace(path)
        assert images.read_frame(path, cv2.IMREAD_GRAYSCALE)[0, 0] == 40
        for i in range(18):
            other = tmp_path / f"{i}.png"
            write(other, i)
            assert images.read_frame(other)[0, 0, 0] == i
        assert cache.cache_info().currsize == cache.cache_info().maxsize == 16
    assert cache.cache_info().currsize == 0
    assert images._frame.cache_info() == before
    assert before.maxsize == 4
    assert images.read_frame(path)[0, 0, 0] == 40


def test_history_rechecks_sample_on_every_call_and_releases_on_rejection(tmp_path, monkeypatch):
    seen = []

    def verify(*args):
        seen.append(current_history.get())
        if len(seen) == 2:
            raise campaign.REFUSED("changed sample")

    monkeypatch.setattr(campaign, "_check_sample", verify)
    plan = campaign.slice_for("short-1")
    args = tmp_path, plan, "sample", SimpleNamespace(max_cost_cny=30, max_requests=2), "source", Decimal(".80")
    assert campaign.check_history(*args) == Decimal(".80") + Decimal(plan["cny"])
    assert current_history.get() is None
    with pytest.raises(campaign.REFUSED, match="changed sample"):
        campaign.check_history(*args)
    assert current_history.get() is None
    assert all(seen) and len(seen) == 2 and seen[0] is not seen[1]
