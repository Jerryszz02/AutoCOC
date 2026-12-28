"""Read-only replay of a short event window. No live session or transport."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import time

from .campaign_frames import RUN
from .errors import FlowError
from .local_navigation import Layout, Navigation, Intent, recognize
from .scene import SceneSnapshot


def _require(test, reason):
    if not test:
        raise FlowError(reason)


class Recording:
    """Index metadata once per selected run, open pixels only for the requested steps."""

    def __init__(self, directory: Path, archive: Path):
        directory = directory.absolute()
        self.run = directory.name
        log, marker = directory / "events.jsonl", directory / "project-frames"
        auxiliary = re.fullmatch(r"(?:home-idle|home-welcome|league-return|chest-(?:[1-4]|continue))-[a-f0-9]{32}",
                                 self.run)
        _require((re.fullmatch(RUN, self.run) or auxiliary) and log.resolve() == log, "Invalid recording location")
        summary = directory.parent / f"review-{self.run}" / "summary.json"
        if summary.is_file():
            audit = json.loads(summary.read_bytes())
            _require(audit["run"] == self.run and audit["events_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest(),
                     "Changed event history")
        if marker.exists() or marker.is_symlink():
            _require(marker.resolve() == marker and marker.read_bytes() == self.run.encode("ascii")
                     and not (directory / "frames").exists(), "Invalid frame location marker")
            self.folder = archive.absolute() / self.run / "frames"
        else:
            self.folder = directory / "frames"
        self.views, self.controls = {}, defaultdict(list)
        seen = set()
        last = -math.inf
        self.layout = None
        with log.open(encoding="utf8") as stream:
            for line in stream:
                event = json.loads(line)
                n, kind, at = event["frame_number"], event["kind"], event["monotonic"]
                _require(event["run"] == self.run and math.isfinite(at) and at >= last,
                         "Mixed run or reversed time")
                last = at
                if kind == "session_connected":
                    _require(self.layout is None and not self.views, "Unexpected session change")
                    self.layout = Layout(event["client_version"], event["client_version_code"])
                    self.display = event["logical_display_id"]
                elif kind == "observation":
                    frame_id = event["observations"].get("frame_id")
                    _require(self.layout == Layout() and n == len(self.views)+1 and frame_id and frame_id not in seen,
                             "Layout mismatch, missing or reused frame identity")
                    self.views[n] = event
                    seen.add(frame_id)
                elif kind in {"tap", "swipe_event_list", "back", "input_prepared", "input_returned", "input_unknown"}:
                    _require(n == len(self.views) and n > 0, "Input has no fresh source")
                    self.controls[n].append(event)
        _require(self.views, "No observations")

    def steps(self):
        for n, view in self.views.items():
            yield n, Path(view["frame"]).stem[6:], view["scene"], [c["kind"] for c in self.controls[n]]

    def snapshot(self, n):
        view = self.views[n]
        path = Path(view["frame"])
        _require(path.parent == self.folder and path.name.startswith(f"{n:05}-") and path.suffix == ".png"
                 and path.resolve() == path and path.is_file(), f"Missing or redirected frame {n}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        obs = deepcopy(view["observations"])
        proof = obs.get("home_hud_proof")
        if proof:
            # A separate worktree has the same template under a different root.
            # Rebind both references only after checking the original content hash.
            icon = proof["attack_icon"]
            template = Path(__file__).resolve().parents[2] / "assets" / "catalogs" / Path(icon["template"]).name
            _require(icon == obs["village_type_evidence"] and digest == proof["frame_sha256"]
                     and hashlib.sha256(template.read_bytes()).hexdigest() == proof["attack_template_sha256"],
                     "Changed home frame or template")
            icon["template"] = obs["village_type_evidence"]["template"] = str(template)
        return SceneSnapshot(view["scene"], view["confidence"], path, obs), digest

    def recorded(self, n):
        events = self.controls[n]
        if not events:
            return None, None
        _require(len(events) == 3, f"Unpaired or ambiguous input at {n}")
        source, prep, ack = events
        op = {"swipe_event_list": "swipe", "tap": "tap", "back": "back"}.get(source["kind"])
        _require(op and source["frame"] == self.views[n]["frame"] and prep["kind"] == "input_prepared"
                 and ack["kind"] == "input_returned" and ack["simulated"] is False
                 and prep["operation"] == op and prep["display"] == self.display
                 and all(prep[k] == ack[k] for k in ("operation", "input_id", "point", "display")),
                 f"Unverified input at {n}")
        if op == "swipe":
            intent = Intent(op, tuple(source["start"]), tuple(source["end"]), source["duration_ms"])
        elif op == "tap":
            _require(prep["point"] == [v*2 for v in source["point"]], "Coordinate mapping mismatch")
            intent = Intent(op, tuple(source["point"]))
        else:
            intent = Intent(op)
        return intent, prep["monotonic"]

    def start(self, route, at=None):
        """Locate the last preceding action. Restore only the required stable reads."""
        candidates = [n for n in self.views if self.controls[n] and (at is None or n < at)]
        if route == "checkpoint":
            _require(len(candidates) == 1, "Expected one standalone checkpoint input")
            return 1, None
        if at is None:
            scene = "settlement" if route == "return" else "village"
            candidates = [n for n in candidates if self.views[n]["scene"] == scene]
        _require(candidates and (at is None or at in self.views), "No preceding step for this route")
        n = candidates[-1] if at is not None else candidates[0]
        scene = self.views[n]["scene"]
        if scene == "village" or route == "return" and scene == "settlement":
            return n, None
        if route == "menu" and scene == "search":
            return n, "menu"
        if route == "games" and scene in ("unknown", "goal_panel"):
            kind = self.controls[n][0]["kind"]
            prior = candidates[-2] if len(candidates) > 1 else 0
            if kind == "back":
                return max(prior+1, n-2), "board"
            if kind in ("tap", "swipe_event_list"):
                return max(prior+1, n-1) if kind == "tap" else n, "events"
        raise FlowError("Unsupported checkpoint, choose an earlier navigation step")


def replay(recording, route, *, at=None, delay_ms=0, reader=None):
    start, phase = recording.start(route, at)
    machine = Navigation(route)
    if phase:
        machine.phase = phase
    origin = recording.views[start]["monotonic"]
    rows, seen_inputs = [], set()
    last_digest = None
    report = dict(route=route, source="pixels" if reader else "pixels+archived_ocr",
                  start=start, frames=rows, outcome="incomplete", phase=machine.phase)
    for n in range(start, len(recording.views)+1):
        before = time.perf_counter()
        stamp = recording.views[n]["monotonic"]
        frame, digest = recording.snapshot(n)
        if reader:
            frame = reader.recognize(frame.screenshot_path)
        if digest == last_digest:
            frame.observations["repeated_pixels"] = True
        last_digest = digest
        page = recognize(frame, recording.layout, route)
        action = machine.step(page, stamp)
        row = dict(frame=n, ms=round(1000*(stamp-origin)), page=page.name, phase=machine.phase,
                   sha256=digest, compute_ms=round(1000*(time.perf_counter()-before), 2))
        rows.append(row)
        report["phase"] = machine.phase
        if machine.phase == "done":
            # An action following this verified endpoint belongs to another task.
            report["outcome"] = "observed"
            break
        expected, issued = recording.recorded(n)
        if action:
            row.update(operation=action.operation, point=action.point)
        if expected:
            input_id = recording.controls[n][1]["input_id"]
            _require(input_id not in seen_inputs, "Repeated input receipt")
            seen_inputs.add(input_id)
            row["recorded_input_ms"] = round(1000*(issued-origin))
        # Use the archived cadence only for matched actions. No later pixels
        # can establish the outcome of a new action or timing change.
        if action != expected or action and delay_ms:
            report.update(outcome="diverged", first_difference=n,
                          reason="timing" if action == expected else "input", delay_ms=delay_ms)
            break
        if machine.phase == "acknowledgment":
            report["outcome"] = "acknowledged"
            break
    return report
