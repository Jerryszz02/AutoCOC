"""Shared scout timing, view geometry and card checks for both live executors."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import re
import time

from .battle_vision import BattleObserver
from .errors import FlowError, OCRError
from .hybrid_battle_map import image_at
from .scene import SceneSnapshot
from .single_round import ROSTER, verify_toolbar
from .terrain import measure_camera_motion, measure_cloud_cover

RETURN_RESERVE = 250  # 180 s active battle plus settlement, return and ledger


def _remaining(snapshot: SceneSnapshot, slot: dict, *, recognizer=None) -> int | None:
    """Read even an exhausted gray card from its original, still visible header."""
    left, top, right, bottom = slot["bbox"]
    matches = []
    for item in snapshot.observations.get("ocr", []):
        box = item.get("bbox")
        match = re.fullmatch(r"[xX×]\s*(\d+)", item["text"].strip())
        if box and match and math.isfinite(item["confidence"]) and item["confidence"] >= 0.9:
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if left - 4 <= x <= right + 4 and top - 16 <= y <= top + 40:
                matches.append(int(match[1]))
    if matches:
        # Contradictory/duplicate full-frame detections are not resolved by
        # choosing a more convenient local reading.
        return matches[0] if len(matches) == 1 else None
    if recognizer is None:
        return None
    reads = snapshot.observations.setdefault("deployment_count_reads", [])
    reading = next((item for item in reads if item["slot_bbox"] == list(slot["bbox"])), None)
    if reading is None:
        evidence = slot.get("evidence", {}).get("count") or {}
        count_bbox = evidence.get("bbox")
        confidence = evidence.get("confidence", 0.0)
        if (count_bbox is not None and math.isfinite(confidence) and .9 <= confidence <= 1
                and re.fullmatch(r"[xX×]\s*[0-9]+", evidence.get("text", "").strip())):
            reading = recognizer.recognize_slot_count(snapshot.screenshot_path, tuple(slot["bbox"]), count_bbox=tuple(count_bbox))
        else:
            reading = recognizer.recognize_slot_count(snapshot.screenshot_path, tuple(slot["bbox"]))
        reads.append(reading)
    count, confidence = reading.get("count"), reading.get("confidence", 0.0)
    if (type(count) is int and count >= 0 and math.isfinite(confidence) and .9 <= confidence <= 1
            and reading.get("frame") == str(snapshot.screenshot_path)
            and reading.get("slot_bbox") == list(slot["bbox"])):
        return count
    return None


def _minimum_zoom_motion(motion: dict) -> bool:
    """Require near-identity map motion after a completed native zoom gesture."""
    affine = motion.get("affine")
    matches, inliers = motion.get("matched_points"), motion.get("inliers")
    return bool(
        motion.get("stationary") is True
        and type(matches) is int and matches >= 40
        and type(inliers) is int and inliers >= 40 and inliers / matches >= .8
        and isinstance(affine, list) and len(affine) == 2
        and all(isinstance(row, list) and len(row) == 3 for row in affine)
        and all(type(value) in (int, float) and math.isfinite(value)
                for row in affine for value in row)
        and abs(affine[0][0] - 1) <= .002
        and abs(affine[0][1]) <= .002
        and abs(affine[1][0]) <= .002
        and abs(affine[1][1] - 1) <= .002
        and math.hypot(affine[0][2], affine[1][2]) < 3
    )


def _remaining_seconds(frame: SceneSnapshot) -> int:
    battle = frame.observations.get("battle")
    seconds = battle.get("countdown_seconds") if isinstance(battle, dict) else None
    evidence = battle.get("countdown_evidence") if isinstance(battle, dict) else None
    confidence = evidence.get("confidence") if isinstance(evidence, dict) else None
    if (type(seconds) is not int or not 1 <= seconds <= 120 or
            not isinstance(evidence, dict) or evidence.get("frame") != str(frame.screenshot_path) or
            evidence.get("source") != "current_frame_ocr" or
            type(confidence) not in (int, float) or not math.isfinite(confidence) or
            not .9 <= confidence <= 1):
        raise FlowError("Current preparation countdown is unavailable")
    return seconds


def _capture(frame):
    at = frame.observations.get("observed_at_monotonic")
    if type(at) not in (int, float) or not math.isfinite(at) or not 0 <= time.monotonic()-at < 15:
        raise FlowError("Invalid or stale hybrid capture")
    return at


def _preview(frame):
    if (frame.scene != "enemy_village" or not .8 <= frame.confidence <= 1
            or (frame.observations.get("battle") or {}).get("phase") != "scout"):
        raise FlowError("Hybrid scout is no longer a verified enemy preview")
    seconds = _remaining_seconds(frame)
    if seconds > 30:
        raise FlowError("Invalid hybrid preparation timer")
    return _capture(frame), seconds


class _TransientShift(FlowError):
    """A small, well-correlated displacement. Never sufficient to issue input."""


def _motion(before, after, *, zoom=False, timeline=False):
    motion = measure_camera_motion(before.screenshot_path, after.screenshot_path, verify_landmarks=True)
    if _minimum_zoom_motion(motion):
        return True
    if (not zoom and after.scene == "battle" and motion["stationary"] is True
            and motion["inliers"] >= max(40, .9 * motion["matched_points"])):
        (a, b, x), (c, d, y) = motion["affine"]
        if (max(abs(a-1), abs(d-1), abs(b), abs(c)) <= .002 and 3 <= math.hypot(x, y) < (8 if timeline else 4)):
            raise _TransientShift("Hybrid view temporarily displaced")
    # A centered pinch may reduce scale. Reject rotation, translation, a loose
    # fit or a new layout even if the opponent text and loot happen to match.
    if zoom and motion["inliers"] >= max(40, .8 * motion["matched_points"]):
        (a, b, x), (c, d, y) = motion["affine"]
        if (.75 <= a <= 1.002 and abs(b) <= .002
                and math.hypot(640*a + 360*b + x - 640, 640*c + 360*d + y - 360) <= 10):
            return False
    raise FlowError("Hybrid view moved or map correspondence is uncertain")


def decision_deadline(screened_at, expires, budget_end):
    return min(screened_at + 25, expires - 5, budget_end - RETURN_RESERVE)


@dataclass
class Window:
    expires: float
    deadline: float
    captured: float
    seconds: int

    @classmethod
    def from_timers(cls, previous, scout, screened_at, budget_end):
        first, a = _preview(previous)
        second, b = _preview(scout)
        if (not math.isfinite(screened_at) or screened_at > time.monotonic()
                or previous.screenshot_path == scout.screenshot_path or first >= second or second > screened_at
                or a <= b or abs(first+a-second-b) > 2
                or previous.observations.get("frame_id") is not None
                and previous.observations["frame_id"] == scout.observations.get("frame_id")):
            raise FlowError("Need two consistent, independent preparation timers")
        expires = min(first+a, second+b)
        return cls(expires, decision_deadline(screened_at, expires, budget_end), second, b)

    def tighten(self, frame):
        at, seconds = _preview(frame)
        if at <= self.captured or seconds > self.seconds or at >= self.expires:
            raise FlowError("Stale, reset or expired scout timer")
        self.expires = min(self.expires, at + seconds)
        self.deadline = min(self.deadline, self.expires - 5)
        self.captured, self.seconds = at, seconds


@contextmanager
def _input_window(session, end):
    # RoundSession checks the device again inside tap(). Enforce the earlier
    # deadline there too, then restore the original budget for safe cleanup.
    original = session.task_deadline
    session.task_deadline = min(original, end)
    try:
        session.check_deadline()
        yield
    finally:
        session.task_deadline = original


def _clear_view(frame):
    image = image_at(frame.screenshot_path)
    if measure_cloud_cover(frame.screenshot_path)["obscured"] or BattleObserver.modal_visible(image):
        raise FlowError("Hybrid battlefield obscured")
    return image


def _roster(frame):
    verify_toolbar(frame)
    cards = [s for s in frame.observations["battle"]["slots"] if s["kind"] == "troop"]
    previous_right = 0
    for card in cards:
        l, t, r, b = card["bbox"]
        x, y = card["point"]
        if (any(type(v) is not int for v in (x, y, l, t, r, b, card["count"]))
                or not previous_right <= l < x < r <= 1280 or not 570 <= t < y < b <= 720
                or not 75 <= r-l <= 110 or not 100 <= b-t <= 140):
            raise FlowError("Unsafe hybrid toolbar geometry")
        previous_right = r
    return cards


def preview_input(session, frame, button, expires=math.inf):
    at, seconds = _preview(frame)
    with _input_window(session, min(expires, at+seconds)-1.5):
        session.click(frame, button)


def cleanup_view(session, frame, partial, evidence):
    # OCR can finish after a preview timer has expired. Never use that frame
    # to authorize the old end button. Let the normal settlement path take over.
    try:
        at, seconds = _preview(frame)
        if (getattr(session, "allow_scout_exit", True) is True
                and time.monotonic()+3 < min(partial.get("expires", math.inf), at+seconds)):
            return frame
    except FlowError:
        pass
    current = session.wait_for({"battle", "settlement"}, timeout_sec=40, label="hybrid-expiry-check")
    evidence.append(current.screenshot_path)
    return current


def retry_preview(session, scout, partial, evidence):
    """Only an explicit skip may authorize a new paid preview."""
    if (partial.get("decision") != "skip" or partial.get("retryable") is not True or partial.get("attempted_placements") != 0
            or time.monotonic()+5 >= partial["expires"]):
        raise FlowError("Cannot safely replace this hybrid preview")
    if (scout is None or str(scout.screenshot_path) not in partial["evidence"]
            or abs(sum(_preview(scout)) - partial["expires"]) > 2):
        raise FlowError("Model request no longer matches this preview")
    frame = session.observe("hybrid-retry-check")
    evidence.append(frame.screenshot_path)
    # The already confirmed upper bound can expire while OCR is running.
    # A late frame may veto a new search, never extend its window.
    if time.monotonic()+5 >= partial["expires"]:
        raise FlowError("Insufficient preview time to search again")
    hud = frame.observations.get("battle") or {}
    if (frame.scene == "enemy_village" and .8 <= frame.confidence <= 1 and hud.get("phase") == "scout"
            and "countdown_seconds" not in hud and "countdown_evidence" not in hud
            and time.monotonic()+8 < partial["expires"]):
        generation = (session.action_count, getattr(session, "_input_attempt_generation", None))

        def current(view):
            return (session.last_snapshot is view and not view.observations.get("repeated_pixels")
                    and not getattr(session, "_uncertain_input", False)
                    and (session.action_count, getattr(session, "_input_attempt_generation", None)) == generation)

        before = frame
        _clear_view(before)
        _motion(scout, before)
        _roster(before)
        if (not current(before) or str(before.screenshot_path) in partial["evidence"]
                or _capture(before) <= scout.observations["observed_at_monotonic"]
                or time.monotonic()+8 >= partial["expires"]):
            raise FlowError("Unsafe switch clock observation")
        session.event("hybrid_switch_reread", frame=str(before.screenshot_path))
        frame = session.observe("hybrid-retry-reread")
        evidence.append(frame.screenshot_path)
        if (not current(frame) or frame.screenshot_path == before.screenshot_path
                or not frame.observations.get("frame_id")
                or frame.observations["frame_id"] == before.observations.get("frame_id")
                or _capture(frame) <= _capture(before) or time.monotonic()+5 >= partial["expires"]):
            raise FlowError("Unsafe switch clock reread")
        at, seconds = _preview(frame)
        if abs(at+seconds-partial["expires"]) > 2:
            raise FlowError("Switch clock disagrees with original scout")
        _motion(before, frame)
        _roster(frame)
    at, seconds = _preview(frame)
    _clear_view(frame)
    _motion(scout, frame)
    if (abs(at+seconds-partial["expires"]) > 2 or at <= _capture(scout)
            or str(frame.screenshot_path) in partial["evidence"]
            or time.monotonic()+5 >= min(at+seconds, partial["expires"])):
        raise FlowError("Insufficient preview time to search again")
    return frame


def _verify_scout_clock(session, frame, window):
    """Only corroborate damaged scout digits inside an already verified window."""
    import cv2
    import numpy as np
    from .battle_vision import _preparation_countdown_items, _preparation_seconds, _preparation_timer_aligned
    from .images import read_frame

    info = frame.observations
    hud = info.get("battle") or {}
    reader = getattr(getattr(getattr(session, "recognizer", None), "provider", None),
                     "recognize_line_image", None)
    if (frame.scene != "enemy_village" or not .8 <= frame.confidence <= 1 or hud.get("phase") != "scout"
            or "countdown_seconds" in hud or "countdown_evidence" in hud or info.get("repeated_pixels")
            or (info.get("cloud_cover") or {}).get("obscured") or not callable(reader)
            or getattr(session, "client_version", None) != "19.32.21"
            or tuple(info.get("source_resolution", ())) != (2560, 1440)
            or tuple(info.get("baseline_resolution", ())) != (1280, 720)):
        return
    items = _preparation_countdown_items(frame, (1280, 720), 0)
    if len(items) not in (1, 2):
        return
    label, *rest = sorted(items, key=lambda row: row["bbox"][1])
    l, t, r, b = label["bbox"]
    if (label["text"] != "开战倒计时" or label["confidence"] < (.97 if rest else .99)
            or not (575 <= l <= 590 and 8 <= t <= 16 and 670 <= r <= 690 and 35 <= b <= 45)):
        return
    weak = None
    if rest:
        timer, = rest
        weak = _preparation_seconds(timer["text"])
        if (not _preparation_timer_aligned(timer["bbox"], label["bbox"], (1280, 720))
                or not (590 <= timer["bbox"][0] < timer["bbox"][2] <= 700
                        and 30 <= timer["bbox"][1] < timer["bbox"][3] <= 90)
                or not ((timer["text"] == "秒" and timer["confidence"] >= .97)
                        or (weak and timer["text"] == f"{weak}秒" and .80 <= timer["confidence"] < .90))):
            return
    image = read_frame(frame.screenshot_path)
    if image is None or image.shape != (1440, 2560, 3):
        return
    crop = image[66:166, 1060:1500]
    white = (crop.min(axis=2) > 195).astype(np.uint8)*255
    glyphs = [(int(x), int(y), int(w), int(h))
              for x, y, w, h, area in cv2.connectedComponentsWithStats(white)[2][1:] if h >= 30 and area > 160]
    if (len(glyphs) not in (2, 3) or any(not (135 < x and x+w < 290 and 12 <= y <= 30
                                            and 36 <= h <= 62 and y+h < 90) for x, y, w, h in glyphs)):
        return
    left, top = min(x for x, *_ in glyphs), min(y for _, y, _, _ in glyphs)
    right, bottom = max(x+w for x, _, w, _ in glyphs), max(y+h for _, y, _, h in glyphs)
    values, scores = [], []
    if rest:
        views = (crop[top-6:bottom+6, left-6:right+6], white)
    else:
        # A narrow two-digit value may have no full-screen OCR box. Require
        # one aligned run, an explicit seconds suffix and three agreeing reads.
        ordered = sorted(glyphs)
        box = [(left+1060)/2, (top+66)/2, (right+1060)/2, (bottom+66)/2]
        if (len(ordered) != 3 or not _preparation_timer_aligned(box, label["bbox"], (1280, 720))
                or abs((box[0]+box[2]-l-r)/2) > 15 or bottom+8 > len(crop)
                or any(not 1 <= x-a-w <= 14 or abs(y-b0) > 10
                       for (a, b0, w, _), (x, y, _, _) in zip(ordered, ordered[1:]))):
            return
        tight = crop[top-8:bottom+8, left-8:right+8]
        views = (tight, cv2.cvtColor(tight, cv2.COLOR_BGR2GRAY), white)
    for view in views:
        try:
            rows = reader(view)
        except (OCRError, OSError, ValueError, cv2.error):
            return
        if len(rows) != 1 or not .97 <= rows[0].confidence <= 1:
            return
        seconds = _preparation_seconds(rows[0].text)
        if (not seconds or seconds > 30 or rows[0].text != f"{seconds}秒"
                or len(rows[0].text) != len(glyphs) or weak is not None and seconds != weak):
            return
        values.append(seconds)
        scores.append(rows[0].confidence)
    at = info.get("observed_at_monotonic")
    if (len(set(values)) != 1 or type(at) not in (int, float) or not math.isfinite(at)
            or not window.captured < at < window.expires or seconds > window.seconds
            or abs(at+seconds-window.expires) > (2 if rest else 1)):
        return
    proof = dict(frame=str(frame.screenshot_path), source="current_frame_ocr", label=label,
                 timer=dict(text=f"{seconds}秒", confidence=min(scores),
                            source="paired_scout_clock" if rest else "triple_scout_clock"),
                 confidence=min(label["confidence"], *scores), scores=scores)
    session.event("hybrid_scout_clock_verified", frame=proof["frame"], seconds=seconds, scores=scores)
    hud.update(countdown_seconds=seconds, countdown_evidence=proof)


class _Attack:
    def __init__(self, session, scout, receipt, screened_at):
        self.session = session
        self.scout = self.frame = scout
        self.receipt = receipt
        self.start = screened_at
        self.end = min(session.task_deadline, session.deadline,
                       screened_at + session.config.battle.deploy_timeout_sec)
        self.frame_ids = {scout.observations["frame_id"]}

    def check(self, reserve=0):
        self.session.check_deadline()
        if time.monotonic() + reserve >= self.end:
            raise FlowError("Hybrid local action budget expired")

    def observe(self, label):
        self.check()
        frame = self.session.observe("hybrid-" + label)
        path = str(frame.screenshot_path)
        fid = frame.observations.get("frame_id")
        if (not fid or fid in self.frame_ids or path in self.receipt["evidence"]
                or _capture(frame) <= self.frame.observations["observed_at_monotonic"]):
            raise FlowError("Duplicate or stale hybrid observation")
        self.receipt["evidence"].append(path)
        self.frame_ids.add(fid)
        self.frame = frame
        self.check()
        return _clear_view(frame)

    def verify_cards(self):
        # Only a missing observation can be retried. A positive conflict,
        # including two headers assigned to one slot, ends the attempt.
        generation = self.session.action_count
        for attempt in range(3):
            try:
                return _roster(self.frame)
            except FlowError:
                rows = [s for s in self.frame.observations["battle"]["slots"] if s["kind"] == "troop"]
                if (attempt == 2 or self.frame.observations["battle"].get("unmatched_troop_header")
                        or len(rows) > len(ROSTER)
                        or any(s.get("source") != "army" or s["evidence"].get("header_conflict")
                               or s.get("unit_id") not in dict(ROSTER)
                               or s.get("count") not in (None, dict(ROSTER)[s["unit_id"]])
                               for s in rows)
                        or len({s["unit_id"] for s in rows}) != len(rows)
                        or [s["unit_id"] for s in rows] != [
                            unit for unit, _ in ROSTER if any(r["unit_id"] == unit for r in rows)]
                        or len(rows) == len(ROSTER) and all(s.get("count") is not None for s in rows)):
                    raise
            self.check(8)
            if (self.session.action_count != generation or time.monotonic()+3 >= self.window.deadline):
                raise FlowError("Insufficient unchanged scout window for toolbar reread")
            previous = self.frame
            self.session.event("toolbar_reread", missing=len(ROSTER)-len(rows), attempt=attempt+1)
            self.observe("toolbar-reread")
            self.window.tighten(self.frame)
            _motion(previous, self.frame)
            if self.session.action_count != generation or time.monotonic() >= self.window.deadline:
                raise FlowError("Toolbar reread expired or input intervened")
