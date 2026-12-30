"""A live screenshot/action session with evidence and bounded execution."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import logging
import os
from contextlib import contextmanager
import math
import re
from pathlib import Path
from threading import Event
import time

from .actions import AutomationContext
from .adb import ADBClient
from .capture import CaptureClient
from .config import AppConfig
from .device import foreground_package, resolve_game_display
from .errors import DeviceConnectionError, FlowError, MuMuDisplayUnavailable, StopRequested
from .locator import find_template
from .mumu import MuMuClient
from .scene import SceneSnapshot
from .vision import ScreenshotRecognizer


class BlackFrame(FlowError):
    """Exact black pixels at the pinned size, never evidence for an action."""


def issue_swipe(session, operation, start, end, duration, *, reserve=False):
    """Use the same input journal for special-purpose navigation gestures."""
    owner = getattr(session, "_session", session)
    if isinstance(owner, GameSession):
        with owner.device_call(operation, point=[start, end]):
            session.context.swipe(*start, *end, duration)
    else:
        if reserve:
            session._input_attempt_generation += 1
        session.context.swipe(*start, *end, duration)
        session.action_count += 1


def issue_zoom(session):
    """Caller owns the current frame check and any shorter tactical deadline."""
    owner = getattr(session, "_session", session)
    if isinstance(owner, GameSession):
        with owner.device_call("zoom_out"):
            if not owner.config.runtime.dry_run:
                session.native.zoom_out()
    else:
        session.native.zoom_out()
        session.action_count += 1


class GameSession:
    single_round = False

    def _frame_directory(self) -> Path:
        return self.directory / "frames"

    def __init__(self, config: AppConfig, capture: CaptureClient, recognizer: ScreenshotRecognizer,
                 directory: Path, *, logger: logging.Logger | None = None, native: MuMuClient | None = None,
                 stop_event: Event | None = None) -> None:
        self.config = config
        self.capture = capture
        self.native = native
        self.stop_event = stop_event
        self.recognizer = recognizer
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.events_path = directory / "events.jsonl"
        runtime = replace(config.runtime, screenshot_dir=self._frame_directory(), report_dir=directory)
        self.context = AutomationContext(capture, runtime, baseline_resolution=config.game.baseline_resolution,
                                         logger=logger, native=native)
        self.deadline = time.monotonic() + config.stop.max_duration_sec
        self.task_deadline = self.deadline
        self.last_snapshot: SceneSnapshot | None = None
        self.frame_number = 0
        self.action_count = 0
        self._input_attempt_generation = 0
        self._uncertain_input = False
        self._binding = None
        self._active_resource_capacity: dict[str, object] | None = None
        self.logger = logger or logging.getLogger(__name__)
        self.client_version = "unknown"
        self.client_version_code: int | None = None

    @classmethod
    def connect(cls, config: AppConfig, adb: ADBClient, serial: str, directory: Path,
                *, launch: bool, logger: logging.Logger | None = None,
                stop_event: Event | None = None) -> "GameSession":
        def check_stop() -> None:
            if stop_event is not None and stop_event.is_set():
                raise StopRequested("interrupted by user")

        check_stop()
        started = time.monotonic()
        already_foreground = launch and foreground_package(
            adb, serial, timeout_sec=config.runtime.step_timeout_sec) == config.game.package_name
        if launch and not already_foreground:
            check_stop()
            activity = config.game.launch_activity.strip()
            if activity:
                component = activity if "/" in activity else f"{config.game.package_name}/{activity}"
                adb.run(["shell", "am", "start", "-n", component], serial=serial,
                        timeout_sec=config.game.startup_timeout_sec)
            else:
                adb.run(["shell", "monkey", "-p", config.game.package_name,
                         "-c", "android.intent.category.LAUNCHER", "1"], serial=serial,
                        timeout_sec=config.game.startup_timeout_sec)
        deadline = min(started + config.stop.max_duration_sec, time.monotonic() + (
            config.game.startup_timeout_sec if launch else config.runtime.step_timeout_sec))
        native = None
        try:
            pending_error = None
            while True:
                check_stop()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = f": {pending_error}" if pending_error is not None else ""
                    raise DeviceConnectionError("Game display connection deadline exceeded" + detail) from pending_error
                pending_error = None
                try:
                    target = resolve_game_display(adb, serial, config.game.package_name,
                                                   display_id=config.game.display_id,
                                                   timeout_sec=min(config.runtime.step_timeout_sec, remaining))
                except DeviceConnectionError as exc:
                    pending_error = exc
                if pending_error is None and config.mumu is not None:
                    check_stop()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise DeviceConnectionError("Game display connection deadline exceeded")
                    try:
                        native = MuMuClient(config.mumu.install_dir, config.mumu.instance_index, serial,
                                            config.game.package_name, target.logical_id,
                                            timeout_sec=min(config.runtime.step_timeout_sec, remaining),
                                            png_compression_level=config.runtime.png_compression_level)
                    except MuMuDisplayUnavailable as exc:
                        pending_error = exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise pending_error or DeviceConnectionError("Game display connection deadline exceeded")
                if pending_error is None:
                    break
                time.sleep(min(1, remaining))
            capture = CaptureClient(adb, serial, config.runtime.step_timeout_sec,
                                    screenshot_display_id=target.physical_id, input_display_id=target.logical_id,
                                    prefer_raw=True, native=native,
                                    png_compression_level=config.runtime.png_compression_level)
            session = cls(config, capture, ScreenshotRecognizer(config.ocr, config.game.baseline_resolution),
                          directory, logger=logger, native=native, stop_event=stop_event)
            session._binding = (serial, target.logical_id, target.physical_id, native)
            check_stop()
            session.deadline = min(session.deadline, started + config.stop.max_duration_sec)
            session.task_deadline = session.deadline
            # Read-only package metadata is provenance, never a connection
            # prerequisite. Do not persist the raw package dump.
            try:
                metadata = adb.run(["shell", "dumpsys", "package", config.game.package_name],
                                   serial=serial, timeout_sec=min(5, config.runtime.step_timeout_sec),
                                   check=False)
                if metadata.returncode == 0:
                    name = re.search(r"(?m)^\s*versionName=([^\s]+)", metadata.stdout)
                    code = re.search(r"(?m)^\s*versionCode=(\d+)", metadata.stdout)
                    if name:
                        session.client_version = name.group(1)
                    if code:
                        session.client_version_code = int(code.group(1))
            except Exception:
                pass
            session.recognizer.client_version = session.client_version
            session.event("session_connected", launch_requested=launch,
                          launch_issued=launch and not already_foreground,
                          reused_foreground=already_foreground,
                          transport="mumu_native" if native is not None else "adb",
                          logical_display_id=target.logical_id, physical_display_id=target.physical_id,
                          client_version=session.client_version,
                          client_version_code=session.client_version_code)
            return session
        except BaseException:
            if native is not None:
                native.close()
            raise

    def close(self) -> None:
        if self.native is not None:
            self.native.close()

    def begin_task(self) -> None:
        self.task_deadline = min(self.deadline, time.monotonic() + self.config.runtime.task_timeout_sec)
        self.check_deadline()

    def check_deadline(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise StopRequested("interrupted by user")
        if time.monotonic() >= min(self.deadline, self.task_deadline):
            raise FlowError("Session or task deadline exceeded")

    def event(self, kind: str, **data: object) -> None:
        with self.events_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps({"time": time.time(), "monotonic": time.monotonic(),
                                     "run": self.directory.name, "battle_id": getattr(self, "battle_id", None),
                                     "frame_number": self.frame_number, "kind": kind, **data},
                                    ensure_ascii=False, default=str) + "\n")
            if kind in {"input_prepared", "input_returned", "input_unknown", "search_reserved",
                        "single_checkpoint", "hybrid_batch", "games_accept_intent"}:
                output.flush()
                os.fsync(output.fileno())

    @contextmanager
    def device_call(self, operation, *, point=None):
        if self._uncertain_input:
            raise FlowError("Previous device input uncertain; observation only")
        self.check_deadline()
        binding = self._binding
        if binding is not None and (self.context.capture is not self.capture
                or self.context.native is not self.native or self.capture.native is not self.native
                or binding != (self.capture.serial, self.capture.input_display_id,
                               self.capture.screenshot_display_id, self.native)):
            raise FlowError("Capture/input display binding changed")
        self._input_attempt_generation += 1
        meta = dict(operation=operation, input_id=self._input_attempt_generation, point=point,
                    display=binding[1] if binding else None)
        self.event("input_prepared", **meta)
        self.check_deadline()
        self._uncertain_input = True
        try:
            yield
        except BaseException:
            self.last_snapshot = None
            self.event("input_unknown", **meta)
            raise
        self.action_count += 1
        self.event("input_returned", **meta, simulated=self.config.runtime.dry_run)
        self._uncertain_input = False
        self.check_deadline()

    def observe(self, label: str = "observe", *, purpose: str = "full", slot: dict | None = None) -> SceneSnapshot:
        self.check_deadline()
        previous = self.last_snapshot
        self.last_snapshot = None
        self.frame_number += 1
        safe_label = "".join(c if c.isalnum() or c in "-_" else "-" for c in label)
        path = self._frame_directory() / f"{self.frame_number:05d}-{safe_label}.png"
        captured_at = time.monotonic()
        artifact = self.capture.capture_screenshot_artifact(path)
        requested_at = getattr(artifact, "requested_at_monotonic", None)
        if isinstance(requested_at, (int, float)) and math.isfinite(requested_at):
            captured_at = min(captured_at, requested_at)
        resolution = (artifact.width, artifact.height)
        if self._binding is not None and (self.single_round and resolution != (2560, 1440)
                or self.frame_number > 1 and resolution != self.context.screen_resolution):
            raise FlowError("Capture dimensions changed")
        self.context.screen_resolution = resolution
        if self._binding and self.single_round:
            from .images import read_frame
            import cv2
            pixels = read_frame(path)
            if (pixels is None or pixels.shape[:2] != (1440, 2560)
                    or cv2.meanStdDev(pixels[::16, ::16])[1].max() < 3):
                error = BlackFrame if (pixels is not None and pixels.shape[:2] == (1440, 2560)
                                       and not pixels.any()) else FlowError
                raise error("Missing, uniform or mismatched game frame")
            signature = hashlib.sha256(pixels[::8, ::8].tobytes()).digest()
            repeated = signature == getattr(self, "_last_signature", None)
            self._last_signature = signature
        recognition_started = time.monotonic()
        if purpose != "full":
            snapshot = self.recognizer.recognize_battle(path, purpose=purpose, slot=slot, previous=previous)
        else:
            snapshot = self.recognizer.recognize(path)
        snapshot.observations["recognition_elapsed_sec"] = time.monotonic() - recognition_started
        snapshot.observations["observation_elapsed_sec"] = time.monotonic() - captured_at
        snapshot.observations["observed_at_monotonic"] = captured_at
        requested_at_utc = getattr(artifact, "requested_at_utc", None)
        if requested_at_utc is not None:
            # This is transport request start, not pixel rendering or log time.
            snapshot.observations["captured_at_utc"] = requested_at_utc
            snapshot.observations["capture_timestamp_basis"] = "capture_request_start"
        snapshot.observations["frame_id"] = getattr(artifact, "frame_id", None) or str(path)
        for name in ("requested_at_monotonic", "pixels_ready_at_monotonic",
                     "payload_ready_at_monotonic", "published_at_monotonic",
                     "pixels_elapsed_sec", "encode_elapsed_sec", "handoff_elapsed_sec"):
            value = getattr(artifact, name, None)
            if value is not None:
                snapshot.observations[name] = value
        snapshot.observations["capture_method"] = getattr(artifact, "capture_method", "unknown")
        capture_elapsed = getattr(artifact, "capture_elapsed_sec", None)
        snapshot.observations["capture_elapsed_sec"] = artifact.elapsed_sec if capture_elapsed is None else capture_elapsed
        if self._binding and self.single_round and repeated:
            snapshot.observations["repeated_pixels"] = True
        if snapshot.scene == "enemy_village" and self.single_round:
            snapshot.observations["scout_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.last_snapshot = snapshot
        self.event("observation", frame=str(path), scene=snapshot.scene, confidence=snapshot.confidence,
                   observations=snapshot.observations)
        self.logger.info("scene=%s confidence=%.2f capture=%.3fs recognition=%.3fs total=%.3fs frame=%s",
                         snapshot.scene, snapshot.confidence, snapshot.observations["capture_elapsed_sec"],
                         snapshot.observations["recognition_elapsed_sec"],
                         snapshot.observations["observation_elapsed_sec"], path.name)
        return snapshot

    def wait_for(self, scenes: set[str], *, timeout_sec: float = 30, label: str = "wait",
                 purpose: str = "full", poll_interval_sec: float | None = None) -> SceneSnapshot:
        deadline = min(time.monotonic() + timeout_sec, self.deadline, self.task_deadline)
        while True:
            if time.monotonic() >= deadline:
                raise FlowError(f"Expected {sorted(scenes)} before deadline")
            snapshot = self.observe(label, purpose=purpose) if purpose != "full" else self.observe(label)
            if time.monotonic() >= deadline:
                raise FlowError(f"Expected {sorted(scenes)} before deadline; frame={snapshot.screenshot_path}")
            if snapshot.scene in scenes and math.isfinite(snapshot.confidence) and snapshot.confidence >= 0.8:
                return snapshot
            if snapshot.scene in {"maintenance", "disconnected", "account_in_use"}:
                raise FlowError(f"Game interruption: {snapshot.scene}")
            interval = self.config.runtime.poll_interval_sec if poll_interval_sec is None else poll_interval_sec
            next_poll = min(time.monotonic() + interval, deadline)
            while time.monotonic() < next_poll:
                self.check_deadline()
                time.sleep(min(.1, max(0, next_poll - time.monotonic())))

    def _validate_snapshot(self, snapshot: SceneSnapshot) -> None:
        self.check_deadline()
        if snapshot is not self.last_snapshot:
            raise FlowError("Action refers to an obsolete observation")
        age = time.monotonic() - float(snapshot.observations.get("observed_at_monotonic", 0))
        if (snapshot.observations.get("repeated_pixels")
                or (snapshot.observations.get("cloud_cover") or {}).get("obscured")
                or not math.isfinite(age) or age < 0 or age > 30
                or snapshot.scene in {"unknown", "account_in_use"}
                or not math.isfinite(snapshot.confidence) or snapshot.confidence < 0.8):
            raise FlowError("Cannot act on a stale or unrecognized screenshot")

    def tap(self, snapshot: SceneSnapshot, point: tuple[int, int] | list[int], *, reason: str) -> None:
        self._validate_snapshot(snapshot)
        x, y = point
        width, height = self.config.game.baseline_resolution
        if not (type(x) is int and type(y) is int and 0 <= x < width and 0 <= y < height):
            raise FlowError(f"Click is outside the screenshot: {point}")
        self.event("tap", frame=str(snapshot.screenshot_path), scene=snapshot.scene, point=[x, y], reason=reason)
        with self.device_call("tap", point=self.context._scale_point((x, y))):
            self.context.tap_xy(x, y, reason=reason)

    def open_resource_capacity_tooltip(self, snapshot: SceneSnapshot, resource: str,
                                       point: tuple[int, int]) -> None:
        """Record the one HOME input that may authorize a narrow unknown-scene close."""
        from .resource_capacity import _LAYOUT

        if ((self.client_version, self.client_version_code) != ("19.32.21", 190032022)
                or resource not in _LAYOUT or point != _LAYOUT[resource][0]
                or snapshot.scene != "village"):
            raise FlowError("Resource tooltip open is not verified")
        self._active_resource_capacity = None
        self.tap(snapshot, point, reason=f"Open {resource} balance detail")
        self._active_resource_capacity = {"resource": resource,
                                          "input_generation": self._input_attempt_generation}

    def close_verified_resource_tooltip(self, snapshot: SceneSnapshot, resource: str,
                                        point: tuple[int, int], proof: dict) -> None:
        """Only dismiss this session's one source-bound, verified HOME HUD detail."""
        from .resource_capacity import _LAYOUT, verified_unknown_tooltip

        self.check_deadline()
        active = self._active_resource_capacity
        age = time.monotonic() - float(snapshot.observations.get("observed_at_monotonic", 0))
        if ((self.client_version, self.client_version_code) != ("19.32.21", 190032022)
                or resource not in _LAYOUT or point != (980, 12)
                or snapshot is not self.last_snapshot or snapshot.scene != "unknown"
                or not math.isfinite(age) or not 0 <= age <= 30
                or not isinstance(active, dict) or active.get("resource") != resource
                or active.get("input_generation") != self._input_attempt_generation
                or tuple(self.config.game.baseline_resolution) != (1280, 720)
                or self.capture.input_display_id is None or self.context.capture is not self.capture
                or tuple(self.context.screen_resolution) != tuple(snapshot.observations.get("source_resolution", ()))
                or not verified_unknown_tooltip(snapshot, resource, proof, self.recognizer.provider, self.client_version)):
            raise FlowError("Resource tooltip close proof is incomplete or stale")
        self.check_deadline()
        if foreground_package(self.capture.adb, self.capture.serial,
                              timeout_sec=self.config.runtime.step_timeout_sec) != self.config.game.package_name:
            raise FlowError("Game is not foreground before resource tooltip close")
        self.check_deadline()
        final_age = time.monotonic() - float(snapshot.observations.get("observed_at_monotonic", 0))
        if (snapshot is not self.last_snapshot or not math.isfinite(final_age)
                or not 0 <= final_age <= 30 or self._active_resource_capacity is not active
                or active.get("input_generation") != self._input_attempt_generation):
            raise FlowError("Resource tooltip close expired before input")
        self.event("verified_resource_tooltip_close_attempt", frame=str(snapshot.screenshot_path),
                   frame_sha256=proof["frame_sha256"], resource=resource, point=list(point),
                   input_attempt_generation=self._input_attempt_generation)
        self._active_resource_capacity = None
        # Transport uncertainty must never leave the old unknown frame actionable.
        self.last_snapshot = None
        with self.device_call("tooltip_close", point=self.context._scale_point(point)):
            self.context.tap_xy(*point, reason=f"Close verified {resource} balance detail")

    def frozen_battle_tap(self, point: tuple[int, int], *, timeout_sec: float, reason: str,
                          plan_id: str) -> None:
        """One bounded input for an already frozen battle plan, without observation.

        The fixed timeline calls this after validating its separate plan
        permission. An uncertain transport result is never retried here.
        """
        self.check_deadline()
        permission = getattr(self, "_active_frozen_plan", None)
        if (not isinstance(permission, tuple) or len(permission) != 3 or
                permission[0] != plan_id or permission[2] != tuple(point) or
                time.monotonic() >= permission[1]):
            raise FlowError("Frozen battle input has no active plan permission")
        x, y = point
        width, height = self.config.game.baseline_resolution
        if (type(x) is not int or type(y) is not int or not 0 <= x < width or
                not 0 <= y < height or not 0 < timeout_sec <= self.config.runtime.step_timeout_sec):
            raise FlowError("Frozen battle input has invalid coordinates or timeout")
        actual_x, actual_y = self.context._scale_point((x, y))
        source_width, source_height = self.context.screen_resolution
        if not (0 <= actual_x < source_width and 0 <= actual_y < source_height):
            raise FlowError("Frozen battle input scales outside the physical display")
        remaining = permission[1] - time.monotonic()
        if remaining <= 0:
            raise FlowError("Frozen battle input permission expired before send")
        timeout_sec = min(timeout_sec, remaining)
        with self.device_call("frozen_tap", point=(actual_x, actual_y)):
            if not self.config.runtime.dry_run:
                if self.native is not None:
                    self.native._request("tap", actual_x, actual_y, timeout_sec=timeout_sec)
                else:
                    self.capture.adb.run(self.context._input_command("tap", str(actual_x), str(actual_y)),
                                         serial=self.capture.serial, timeout_sec=timeout_sec)

    def swipe(self, snapshot: SceneSnapshot, start: tuple[int, int], end: tuple[int, int], *,
              duration_ms: int = 500, reason: str) -> None:
        """Scroll older clan messages without touching navigation or chat input."""
        self._validate_snapshot(snapshot)
        if snapshot.scene != "clan_chat":
            raise FlowError(f"Chat swipe is not permitted in {snapshot.scene}")
        for point in (start, end):
            if (len(point) != 2 or any(type(value) is not int for value in point)
                    or not (120 <= point[0] <= 240 and 150 <= point[1] <= 625)):
                raise FlowError("Swipe must remain inside the clan message area")
        if start[0] != end[0] or end[1] - start[1] < 200:
            raise FlowError("Chat swipe must move vertically toward older messages")
        if type(duration_ms) is not int or not 300 <= duration_ms <= 1000:
            raise FlowError("Chat swipe duration must be between 300 and 1000 ms")
        self.event("swipe", frame=str(snapshot.screenshot_path), scene=snapshot.scene,
                   start=list(start), end=list(end), duration_ms=duration_ms, reason=reason)
        with self.device_call("swipe"):
            self.context.swipe(*start, *end, duration_ms)

    def swipe_event_list(self, snapshot: SceneSnapshot) -> None:
        """Advance the event list inside the illustration column, away from controls."""
        from .clan_games_navigation import safe_event_list
        self._validate_snapshot(snapshot)
        if (not self.single_round or snapshot.scene != "goal_panel"
                or (self.client_version, self.client_version_code) != ("19.32.21", 190032022)
                or tuple(snapshot.observations.get("baseline_resolution", ())) != (1280, 720)
                or tuple(snapshot.observations.get("source_resolution", ())) != (2560, 1440)
                or not safe_event_list(snapshot)):
            raise FlowError("Cannot scroll an unverified event list")
        start, end = (390, 526), (390, 246)
        self.event("swipe_event_list", frame=str(snapshot.screenshot_path), start=start, end=end, duration_ms=800)
        self.last_snapshot = None
        with self.device_call("swipe"):
            self.context.swipe(*start, *end, 800)

    @staticmethod
    def buttons(snapshot: SceneSnapshot, name: str) -> list[dict]:
        return [button for button in snapshot.observations.get("buttons", []) if button["name"] == name]

    def click(self, snapshot: SceneSnapshot, name: str, *, region: tuple[int, int, int, int] | None = None) -> None:
        matches = self.buttons(snapshot, name)
        if region is not None:
            left, top, right, bottom = region
            matches = [b for b in matches if left <= b["point"][0] <= right and top <= b["point"][1] <= bottom]
        if len(matches) != 1:
            raise FlowError(f"Expected one {name!r} button, found {len(matches)}")
        self.tap(snapshot, matches[0]["point"], reason=f"Recognized {name}: {matches[0]['text']}")

    def click_template(self, snapshot: SceneSnapshot, name: str, *, roi: tuple[int, int, int, int]) -> None:
        self._validate_snapshot(snapshot)
        result = find_template(snapshot.screenshot_path, self.config.vision.template_dir / f"{name}.png",
                               threshold=0.88, roi=roi, roi_base_resolution=self.config.game.baseline_resolution)
        source_width, source_height = self.context.screen_resolution
        width, height = self.config.game.baseline_resolution
        point = (int(result.point[0] * width / source_width), int(result.point[1] * height / source_height))
        self.tap(snapshot, point, reason=f"Matched {name} template, confidence={result.confidence:.3f}")

    def back(self, snapshot: SceneSnapshot, *, reason: str) -> None:
        self._validate_snapshot(snapshot)
        if snapshot.scene not in {"training", "request", "donation", "clan_chat", "search", "popup", "goal_panel"}:
            raise FlowError(f"Back is not permitted in {snapshot.scene}")
        self.event("back", frame=str(snapshot.screenshot_path), reason=reason)
        with self.device_call("back"):
            self.context.back()
