"""Optional local regression using the first reconciled battle of a private 19.32.21 resource queue."""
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


@pytest.mark.skipif(not os.getenv("AUTOCOC_QUEUE_REPLAY"), reason="requires local 19.32.21 frames")
def test_replay_resource_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    source = Path(os.environ["AUTOCOC_QUEUE_REPLAY"])
    events = [json.loads(line) for line in (source / "events.jsonl").read_text("utf8").splitlines()]
    end = next(i for i, row in enumerate(events) if row["kind"] == "task_result"
               and row["reason"] == "goal_progress_observed")
    events = events[:end + 1]
    original = next(row["metrics"] for row in events if row["kind"] == "task_result"
                    and row["metrics"].get("receipt_kind") == "battle")
    timeline = deque(row for row in events if row["kind"] in {
        "observation", "tap", "back", "swipe", "verified_resource_tooltip_close_attempt"})
    config = load_config(single_round.ROOT / "config.example.toml")
    config = single_round.preset(replace(config, runtime=replace(config.runtime, dry_run=True)), searches=1)
    config = replace(config, runtime=replace(config.runtime, dry_run=False, poll_interval_sec=0,
                                              report_dir=tmp_path),
                     reporting=replace(config.reporting, write_markdown=False))
    monkeypatch.setattr(single_round, "foreground_package", lambda *a, **kw: single_round.PACKAGE)
    monkeypatch.setattr("autococ.session.foreground_package", lambda *a, **kw: single_round.PACKAGE)

    class Fake:
        serial = config.adb.manual_serial.strip()
        input_display_id = 2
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
            assert row["kind"] in {"tap", "verified_resource_tooltip_close_attempt"}
            assert [x, y] == [2*v for v in row["point"]]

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
        # The next archived capture is already available, including settlement.
        wait_for = session.wait_for
        def replay_wait(*a, **kw):
            kw["poll_interval_sec"] = 0
            return wait_for(*a, **kw)
        session.wait_for = replay_wait
        session.pending = single_round.PendingAction(tmp_path / "pending.json", directory.name)
        reader.recognize_announcements = True
        session.client_version = reader.client_version = "19.32.21"
        session.client_version_code = 190032022
        return session

    runner = single_round.SingleRunner(config, None, device.serial)
    runner.session_factory = factory
    routine = replace(single_round.template(2), tasks=(replace(single_round.template(2).tasks[3], id="farm"),))
    runner.config = replace(config, routine=routine)
    stats = runner.run_routine(routine)
    assert not stats.failures, stats.stop_reason
    assert not timeline and device.pinches == 4
    assert stats.battles_completed == stats.goals_completed == 1
    assert not (tmp_path / "pending.json").exists()
    assert runner.summary["recovery_stats"]["requests"] == 0
    assert runner.summary["completed"] == ["launch", "battle"]
    assert runner.summary["core_complete"]
    battle = next(row.metrics for row in stats.task_results if row.metrics.get("receipt_kind") == "battle")
    assert single_round.verified_battle(battle)
    assert battle["inventory_delta"] == original["inventory_delta"]
    assert runner.summary["net"] == original["inventory_delta"]
    assert runner.summary["net"]["gems"] == 0
    assert stats.task_results[-1].reason == "goal_reached"
