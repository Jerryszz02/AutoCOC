"""Run selected tasks and count only verified game outcomes."""

from collections.abc import Callable
from dataclasses import replace
import logging
from threading import Event
import time

from .adb import ADBClient
from .config import AppConfig
from .errors import FlowError, StopRequested
from .home_evidence import home_navigation_verified
from .recovery import confirm_welcome_back, recover_connection, welcome_back_point
from .reporting import RunStats, TaskResult, write_report
from .scene import SceneSnapshot
from .session import GameSession
from .village import collect_resources


def return_to_village(session: GameSession, *, initial_snapshot: SceneSnapshot | None = None):
    exit_scenes = {"training", "request", "donation", "clan_chat", "search", "popup"}
    snapshot = initial_snapshot if initial_snapshot is not None else session.observe("home-check")
    if snapshot.scene == "account_in_use":
        raise FlowError("account_in_use: another device is connecting to this village")
    welcome_confirmed = False
    for exits in range(5):
        session.check_deadline()
        if snapshot.scene == "village":
            # Closing overlays can briefly expose a partial HOME background.
            # Wait for complete HOME navigation evidence without another input.
            for reread in range(3):
                if home_navigation_verified(snapshot):
                    break
                if reread == 2:
                    raise FlowError("Village is not verified by HOME navigation evidence")
                session.check_deadline()
                time.sleep(.2)
                snapshot = session.observe("home-controls-reread")
            break
        if exits == 4:
            raise FlowError("Village recovery exceeded four verified scene exits")
        if snapshot.scene == "popup" and welcome_back_point(snapshot) is not None:
            if not welcome_confirmed:
                confirm_welcome_back(session, snapshot)
                welcome_confirmed = True
            snapshot = session.wait_for((exit_scenes | {"village", "settlement"}) - {"popup"},
                                        timeout_sec=20, label="welcome-home")
            continue
        if getattr(session, "boundary", None) and snapshot.scene in {"unknown", "popup"}:
            from .overlay import candidate
            if snapshot.scene == "popup" or candidate(snapshot):
                snapshot = session.recovery.recover(session, snapshot)
                continue
        if snapshot.scene in exit_scenes:
            session.back(snapshot, reason=f"Return from {snapshot.scene} before selected task")
            snapshot = session.wait_for((exit_scenes | {"village", "settlement"}) - {snapshot.scene},
                                        timeout_sec=20, label="returning-home")
        elif snapshot.scene == "settlement":
            if getattr(session, "single_round", False) is True and getattr(session, "boundary", None):
                raise FlowError("Unexpected previous settlement at a Home checkpoint")
            session.click(snapshot, "return_home")
            snapshot = session.wait_for({"village"} | exit_scenes, timeout_sec=30, label="settlement-home")
        else:
            snapshot = session.wait_for({"village"} | exit_scenes,
                                        timeout_sec=session.config.game.startup_timeout_sec, label="starting-home")
    if not home_navigation_verified(snapshot):
        raise FlowError("Village is not verified by HOME navigation evidence")
    return snapshot


def verify_home(session: GameSession) -> TaskResult:
    initial = session.observe("launch-home-check")
    if initial.scene in {"disconnected", "account_in_use"}:
        recovery = recover_connection(session, initial_snapshot=initial)
        return replace(recovery, task="launch", metrics={**recovery.metrics, "startup_recovery": True})
    snapshot = return_to_village(session, initial_snapshot=initial)
    return TaskResult("launch", "succeeded", "Game village and navigation controls recognized",
                      evidence=[snapshot.screenshot_path])


class FlowRunner:
    def __init__(self, config: AppConfig, adb: ADBClient, serial: str,
                 *, logger: logging.Logger | None = None, session_factory=None,
                 stop_event: Event | None = None,
                 progress: Callable[[dict[str, object]], None] | None = None) -> None:
        self.config = config
        self.adb = adb
        self.serial = serial
        self.logger = logger or logging.getLogger(__name__)
        self.session_factory = session_factory or GameSession.connect
        self.stop_event = stop_event
        self.progress = progress

    def _check_stop(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise StopRequested("interrupted by user")

    def run_routine(self, routine) -> RunStats:
        from .daily import run_routine
        from .queue_lock import live_guard
        with live_guard(self.config):
            return run_routine(self, routine)

    def _notify(self, kind: str, **data: object) -> None:
        if self.progress is not None:
            try:
                self.progress({"kind": kind, **data})
            except Exception:
                self.logger.exception("Unable to deliver progress update")

    def _handler(self, task: str):
        if task == "launch":
            return verify_home
        if task == "collect":
            return collect_resources
        if task == "request":
            from .social import request_reinforcements
            return request_reinforcements
        if task in {"battle", "train"}:
            from .combat import run_battle, inspect_army
            return run_battle if task == "battle" else inspect_army
        raise FlowError(f"No task handler for {task!r}")

    def _write_report(self, stats: RunStats) -> None:
        if self.config.reporting.write_markdown:
            path = write_report(self.config.runtime.report_dir, stats,
                                save_decision_trace=self.config.reporting.save_decision_trace)
            self.logger.info("Report: %s", path)

    def _finish_report(self, stats: RunStats) -> None:
        try:
            self._write_report(stats)
        except (Exception, KeyboardInterrupt) as exc:
            reason = "interrupted by user while writing report" if isinstance(exc, KeyboardInterrupt) else str(exc)
            stats.record_task(TaskResult("report", "failed", reason))
            stats.stop_reason = f"{stats.stop_reason}; report failed: {reason}".strip("; ")
            self.logger.error("Unable to save run report; existing task results are retained: %s", reason)

    def _record_resolution(self, session: GameSession, stats: RunStats) -> None:
        if session.last_snapshot is None:
            return
        resolution = session.last_snapshot.observations.get("source_resolution")
        if isinstance(resolution, (tuple, list)) and len(resolution) == 2 and all(type(value) is int and value > 0 for value in resolution):
            stats.screenshot_resolution = tuple(resolution)
        else:
            self.logger.warning("Latest observation has no valid source resolution; task receipt is preserved")

    def _record_event(self, session: GameSession, stats: RunStats, result: TaskResult) -> bool:
        try:
            session.event("task_result", task=result.task, status=result.status, reason=result.reason,
                          evidence=result.evidence, metrics=result.metrics)
        except Exception as exc:
            reason = f"Unable to log {result.task} result: {exc}"
            stats.record_task(TaskResult("event_log", "failed", reason, evidence=result.evidence))
            stats.stop_reason = reason
            self.logger.exception("Task result event could not be saved")
            return False
        return True
