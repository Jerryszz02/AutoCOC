"""Optional local regression using the private 96-frame 19.32.21 run."""
from collections import deque
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from autococ import single_round
from autococ.config import load_config
from autococ.vision import ScreenshotRecognizer


@pytest.mark.skipif(not os.getenv("AUTOCOC_SINGLE_REPLAY"), reason="requires local 19.32.21 frames")
def test_replay_single_round(tmp_path, monkeypatch):
    source = Path(os.environ["AUTOCOC_SINGLE_REPLAY"])
    events = [json.loads(line) for line in (source / "events.jsonl").read_text("utf8").splitlines()]
    timeline = deque(row for row in events if row["kind"] in {"observation", "tap", "back", "swipe"})
    config = load_config(single_round.ROOT / "config.example.toml")
    config = single_round.preset(replace(config, runtime=replace(config.runtime, dry_run=True)), searches=1)
    config = replace(config, runtime=replace(config.runtime, dry_run=False, poll_interval_sec=0,
                                              report_dir=tmp_path),
                     reporting=replace(config.reporting, write_markdown=False))
    monkeypatch.setattr(single_round, "foreground_package", lambda *a, **kw: single_round.PACKAGE)

    class Fake:
        serial = config.adb.manual_serial.strip()
        adb = None
        pinches = 0

        def capture_screenshot_artifact(self, path):
            row = timeline.popleft()
            assert row["kind"] == "observation" and Path(row["frame"]).name == path.name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / "frames" / path.name, path)
            return SimpleNamespace(width=2560, height=1440, elapsed_sec=0.)

        def tap(self, x, y):
            row = timeline.popleft()
            assert row["kind"] == "tap" and [x, y] == [2*v for v in row["point"]]

        def back(self):
            assert timeline.popleft()["kind"] == "back"

        def swipe(self, x1, y1, x2, y2, duration):
            row = timeline.popleft()
            assert row["kind"] == "swipe" and duration == row["duration_ms"]
            assert [x1, y1, x2, y2] == [2*v for v in row["start"] + row["end"]]

        def zoom_out(self):
            self.pinches += 1

        def close(self):
            pass

    device = Fake()

    def factory(config, adb, serial, directory, **kwargs):
        reader = ScreenshotRecognizer(config.ocr, config.game.baseline_resolution)
        session = single_round.RoundSession(config, device, reader, directory, native=device)
        session.pending = single_round.PendingAction(tmp_path / "pending.json", directory.name)
        reader.recognize_announcements = True
        session.client_version = reader.client_version = "19.32.21"
        session.client_version_code = 190032022
        return session

    runner = single_round.SingleRunner(config, None, device.serial)
    runner.session_factory = factory
    stats = runner.run_profile("single")
    assert not stats.failures, stats.stop_reason
    assert not timeline and device.pinches == 4
    assert stats.battles_completed == stats.battles_won == 1
    assert not (tmp_path / "pending.json").exists()
    assert runner.summary["recovery_stats"]["requests"] == 0
    assert runner.summary["completed"] == list(single_round.TASKS)
    assert stats.task_results[2].reason == "clan_castle_full"
    assert runner.summary["core_complete"] and runner.summary["stars"] == 1
    assert runner.summary["net"] == dict(gold=835344, elixir=807596, dark_elixir=8905, gems=0)
    assert stats.task_results[-1].reason == "no_donation_requests_in_scanned_chat"
