"""Opt-in local boundary regression. No emulator, network or real game inputs."""
from collections import deque
import glob
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from autococ import deployment
from autococ.scene import SceneSnapshot
from autococ.vision import ScreenshotRecognizer


def _cases():
    pattern = os.getenv("AUTOCOC_COMBO_REPLAY")
    if not pattern:
        return
    found = False
    for path in sorted(map(Path, glob.glob(pattern))):
        report = json.loads(path.read_text(encoding="utf8"))
        for i, row in enumerate(report["task_results"]):
            metrics = row["metrics"]
            if (metrics.get("receipt_kind") != "battle" or metrics.get("objective") != "resources"
                    or (row["status"] != "succeeded" and
                        row["reason"] != "First deployment boundary could not be verified")):
                continue
            deployment_record = metrics["deployment"]
            names = [Path(item).name for item in deployment_record["evidence"]]
            names = [n for n in names if n.endswith(("-scout-camera-ready.png", "-line-zoom-out.png",
                                                     "-line-zoom-verified.png", "-line-boundary.png"))]
            directory = path.parent / report["run_id"]
            found = True
            original = (Path(deployment_record["actions"][0]["before_frame"]).name
                        if row["status"] == "succeeded" else None)
            yield pytest.param(directory, names, original, id=f"{directory.name}-{i}-{row['status']}")
    if not found:
        raise ValueError("AUTOCOC_COMBO_REPLAY matched no supported battle receipts")


@pytest.fixture(scope="module")
def recognizer():
    reader = ScreenshotRecognizer()
    reader.client_version = "19.32.21"
    return reader


@pytest.mark.parametrize("directory,names,original", list(_cases()))
def test_archived_boundary_candidate(directory, names, original, recognizer, monkeypatch, record_property):
    # Retain the recorded scout/toolbar observations. Re-run camera, selected
    # card, terrain and consumption-header detection on the original pixels.
    observed = {}
    with (directory / "events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "observation" and (name := Path(row["frame"]).name) in names:
                observed[name] = SceneSnapshot(row["scene"], row["confidence"],
                                               directory / "frames" / name, row["observations"])
    assert names and all(name in observed for name in names)
    frames = deque(observed[name] for name in names)
    monkeypatch.setattr(deployment, "time", SimpleNamespace(sleep=lambda _: None, monotonic=time.monotonic))
    taps = []

    def observe(label, **kwargs):
        frame = frames.popleft()
        assert frame.screenshot_path.name.endswith(f"-{label}.png")
        return frame

    session = SimpleNamespace(
        recognizer=recognizer, client_version=recognizer.client_version, single_round=True,
        native=SimpleNamespace(zoom_out=lambda: None), action_count=0, first_edge_only=True,
        config=SimpleNamespace(game=SimpleNamespace(baseline_resolution=(1280, 720))),
        observe=observe, _validate_snapshot=lambda frame: None, event=lambda *a, **kw: None,
        tap=lambda frame, point, reason: taps.append(reason))
    receipt = {"evidence": []}
    selected, edges = deployment._prepare_two_edge_view(session, frames.popleft(), receipt)
    assert taps == ["Reveal current deployment boundaries"]
    # Some old successful runs first selected an edge after the countdown.
    # Require a preview for every prior failure and forbid timing regressions.
    record_property("phase", selected.scene)
    if original is None or observed[original].scene == "enemy_village":
        assert selected.scene == "enemy_village"
    else:
        assert names.index(selected.screenshot_path.name) <= names.index(original)
    assert edges or receipt["ground_probe"]["frame"] == str(selected.screenshot_path)
