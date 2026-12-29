"""Opt-in edrag_hybrid for the fixed 352 army. One scout ticket, local input only.

A and B are the upper and lower western flanks. Z1/Z2 mark their approaches
and Z3 the centre. No point, action, count or timing comes from the model.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import time
from uuid import uuid4

from .battle_vision import BattleObserver, selected_card_bbox
from .deployment import _minimum_zoom_motion, _remaining, _verified_line_card_reading
from .errors import DeploymentError, FlowError, OCRError
from .hybrid_battle_map import (ObscuredGrass, flank_boxes, flank_state, image_at, line_options,
                                native_options, validate_ground)
from .prepared_battle import _remaining_seconds
from .single_round import PRICE, ROSTER, verify_toolbar
from .support_ground import verify_support_ground, verify_wizard_ground
from .terrain import camera_feature_scope, measure_camera_motion, measure_cloud_cover

DIRECTIONS = {"A": (.25, .30), "B": (.25, .60)}
ZONES = {"Z1": (.36, .36), "Z2": (.36, .55), "Z3": (.51, .46)}
RETURN_RESERVE = 250  # 180 s active battle plus settlement, return and ledger
OBSERVE_SEC = 14
BOUNDARY_SCAN = "native_if_missing_v1"
# roster index, expected counts, indices into the approved ten-point sweep
BATCHES = ((0, 10, 9, (0,)), (0, 9, 8, (9,)), (0, 8, 0, tuple(range(1, 9))),
           (1, 3, 0, (2, 5, 7)), (2, 2, 0, (3, 6)), (3, 2, 0, (3, 6)))


def _valid_line(direction, line):
    if (direction not in ("A", "B") or type(line) is not list or len(line) != 10
            or any(type(p) is not list or len(p) != 2 or any(type(v) is not int for v in p)
                   for p in line)):
        return False
    sign = -1 if direction == "A" else 1
    low, high = (125, 300) if direction == "A" else (360, 480)
    x0, y0 = line[0]
    return (line[-1][1] - y0 >= 48 and min(p[0] for p in line) <= 330
            and all(180 <= x <= 440 and low <= y <= high and (y >= 210 or x >= 230)
                    and y + .75*x >= 360 and y - .75*x <= 265
                    and abs((x-x0)*.75 - sign*(y-y0)) <= 1 for x, y in line)
            and all(4 <= b[1]-a[1] <= 20 for a, b in zip(line, line[1:])))


def boundary_options(image, path, entry, scan):
    """Use the original sweep first. A second scale cannot switch a usable flank."""
    options = line_options(image)
    if scan is None:
        return options  # Historical receipt, before the second scale was available.
    if scan != BOUNDARY_SCAN or not entry:
        raise FlowError("Unknown hybrid boundary scan")
    if not any(side in options for side in entry):
        extra = native_options(image, path)
        for side in entry:
            if side in extra:
                options[side] = extra[side]
    return options


def _verified_batches(deploy):
    return _batch_receipts(deploy, BATCHES)


def _batch_receipts(deploy, batches):
    actions, line = deploy.get("actions"), deploy.get("line")
    evidence = deploy.get("evidence")
    total = sum(len(row[3]) for row in batches)
    if (deploy.get("strategy") != "edrag_hybrid" or not _valid_line(deploy.get("direction"), line)
            or type(actions) is not list or len(actions) != len(batches)
            or type(evidence) is not list or any(type(p) is not str or not p for p in evidence)
            or len(set(evidence)) != len(evidence)
            or deploy.get("funnel") not in ("both_observed", "timeout")
            or any(type(deploy.get(k)) is not int or deploy[k] != total for k in
                   ("attempted_placements", "issued_placements", "deployed_units", "offensive_actions"))
            or any(deploy.get(k) != 0 for k in ("spells_used", "hero_abilities", "siege_deployed"))):
        return False
    last = -1
    cards = {}
    for action, (index, old, new, positions) in zip(actions, batches):
        if not isinstance(action, dict):
            return False
        card = action.get("card_bbox")
        points = [line[k] for k in positions]
        if (action.get("action") != "deploy_troop" or action.get("unit_id") != ROSTER[index][0]
                or action.get("source") != "army" or type(card) is not list or len(card) != 4
                or any(type(v) is not int for v in card) or not 0 <= card[0] < card[2] <= 1280
                or not 570 <= card[1] < card[3] <= 720 or cards.setdefault(index, card) != card
                or action.get("points") != points or action.get("issued_points") != points
                or any(type(action.get(k)) is not int or action[k] != value for k, value in (
                    ("before_count", old), ("after_count", new), ("consumed", old-new),
                    ("issued_placements", old-new), ("attempted_placements", old-new)))):
            return False
        for field in ("before_frame", "after_frame"):
            frame = action.get(field)
            if type(frame) is not str or frame not in evidence or evidence.index(frame) <= last:
                return False
            last = evidence.index(frame)
    return all(cards[i][2] <= cards[i+1][0] for i in range(len(cards)-1))


def _verified_observations(deploy):
    """Require full local planning evidence before marking a live deployment complete."""
    evidence, actions = deploy["evidence"], deploy["actions"]
    advice = deploy.get("advice")
    decision, limit = deploy.get("decision_sec"), deploy.get("decision_window_sec")
    if (not isinstance(advice, dict) or type(advice.get("entry")) is not list
            or deploy["direction"] not in advice["entry"]
            or type(decision) not in (int, float) or type(limit) not in (int, float)
            or not 0 <= decision < limit <= 25):
        return False
    observations = deploy.get("flank_observations")
    if (not isinstance(observations, list) or not observations
            or any(not isinstance(o, dict) or o.get("frame") not in evidence
                   or type(o.get("elapsed_sec")) not in (float, int)
                   or not math.isfinite(o["elapsed_sec"]) for o in observations)
            or observations[-1]["frame"] != actions[2]["before_frame"]):
        return False
    last = evidence.index(actions[1]["after_frame"])
    for observation in observations:
        position = evidence.index(observation["frame"])
        if position <= last:
            return False
        last = position
    if deploy["funnel"] == "both_observed":
        if (len(observations) < 2 or observations[-1]["elapsed_sec"] >= OBSERVE_SEC
                or any(o.get("states") != ["cleared", "cleared"] for o in observations[-2:])):
            return False
    elif observations[-1]["elapsed_sec"] < OBSERVE_SEC:
        return False
    return True


def verified_hybrid_battle(metrics, max_searches=2) -> bool:
    """Validate actual six-batch receipts and the same postconditions as single_round."""
    if not isinstance(metrics, dict) or type(max_searches) is not int or max_searches < 1:
        return False
    deploy = metrics.get("deployment")
    return (metrics.get("strategy") == "edrag_hybrid" and isinstance(deploy, dict)
            and type(metrics.get("rounds_completed")) is int and metrics["rounds_completed"] == 1
            and metrics.get("returned_home") is True and metrics.get("inventory_reconciled") is True
            and type(metrics.get("victory")) is bool and type(metrics.get("stars")) is int
            and 0 <= metrics["stars"] <= 3 and metrics["victory"] == (metrics["stars"] > 0)
            and type(metrics.get("search_cost_gold")) is int
            and metrics["search_cost_gold"] in range(PRICE, PRICE * max_searches + 1, PRICE)
            and deploy.get("verified") is True and deploy.get("completed") is True
            and _verified_batches(deploy)
            and (not any(key in deploy for key in ("advice", "decision_sec", "decision_window_sec",
                                                  "flank_observations", "zoom_probes"))
                 or _verified_observations(deploy)))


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


def _spaced_name(strips, boxes, scores, letters):
    """Check all strokes of a spaced scout heading, including both small marks."""
    import cv2
    import numpy as np

    if min(scores) < .90 or max(scores) < .97:
        return False
    a, b = strips
    ink = a.min(axis=2) >= 230
    if not np.array_equal(ink, b.min(axis=2) >= 230) or np.count_nonzero(ink) < 1000:
        return False
    y, x = np.where(ink)
    columns = np.flatnonzero(ink.any(axis=0))
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1)+1)
    if (len(groups) != letters+2 or x.min() < 4 or x.max()+4 >= a.shape[1]
            or y.min() < 4 or y.max()+4 >= a.shape[0]):
        return False
    heights = [int(np.ptp(np.where(ink[:, group])[0]))+1 for group in groups]
    if (sum(24 <= h <= 38 for h in heights) != letters or sum(10 <= h <= 18 for h in heights) != 2
            or not 10 <= heights[-1] <= 18 or any(not 8 <= len(g) <= 44 for g in groups)
            or any(not 10 <= right[0]-left[-1]-1 <= 26 for left, right in zip(groups, groups[1:]))):
        return False
    for l, t, r, bottom in boxes:
        if (not 58 <= l <= 65 or x.min()+116 < 2*l or y.min()+12 < 2*t or y.max()+12 >= 2*bottom
                or not groups[-2][-1]+116 < 2*r <= groups[-1][0]+116 or x.max()+116-2*r > 24):
            return False
    # Verify the full colored row, including the spaces, and a four-pixel
    # outline around every glyph. The OCR box itself misses the final mark.
    outline = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    outline[y.min():y.max()+1, x.min():x.max()+1] = True
    return np.array_equal(a[outline], b[outline])


def _intact_letters(strips, boxes, scores, count):
    """Validate a complete row of separate, full-height letters at two ink thresholds."""
    import cv2
    import numpy as np

    if count == 3:
        # Only the second reading added a leading mark. Its text is not
        # trusted to identify the opponent, even if it agrees after trimming.
        if not (scores[0] >= .99 and .85 <= scores[1] < .90):
            return False
    elif min(scores) < .97 or max(scores) < .99:
        return False
    a, b = strips
    grey, other = a.min(axis=2), b.min(axis=2)
    for level in (255, 230):
        strokes = grey >= level
        if not np.array_equal(strokes, other >= level):
            return False
        parts = cv2.connectedComponentsWithStats(strokes.astype(np.uint8))[2][1:]
        if len(parts) != count or any(not (8 <= w <= 42 and 24 <= h <= 39 and area >= 180)
                                      for _, _, w, h, area in parts):
            return False
        if count == 3 and (np.count_nonzero(strokes) < 1400 or min(parts[:, 4]) < 220):
            return False
        y, x = np.where(strokes)
        if (x.min() < 4 or x.max()+4 >= a.shape[1] or y.min() < 4 or y.max()+4 >= a.shape[0]
                or any(x.min()+116 < 2*l or x.max()+116 >= 2*r or y.min()+12 < 2*t or y.max()+12 >= 2*bottom
                       for l, t, r, bottom in boxes)):
            return False
    # A detached mark, clipped glyph or changed color cannot be resolved by
    # matching the recognized strings. Require the actual strokes and edges.
    diff = cv2.absdiff(a, b)
    edge = cv2.dilate(strokes.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if count == 3:
        return int(diff[strokes].max()) <= 3 and int(diff[edge].max()) <= 9
    return int(diff[strokes].max()) <= 2 and int(diff[edge].max()) <= 8


def _same_name_pixels(scout, frame, first, second):
    """Corroborate a single scout OCR discrepancy against the complete name strip."""
    import cv2
    import numpy as np
    import unicodedata
    from .images import read_frame

    short, long = sorted((first, second), key=len)
    changes = [(a, b) for a, b in zip(first, second) if a != b]
    substitute = (scout.scene == frame.scene == "enemy_village" and 4 <= len(first) == len(second) <= 32
                  and len(changes) == 1 and all(c.isalpha() for c in changes[0])
                  and changes[0][0].isascii() != changes[0][1].isascii()
                  and (first.isascii() or second.isascii()))
    punctuation = (scout.scene == frame.scene == "enemy_village"
                   and 4 <= len(short) < 32 and len(long) == len(short)+1
                   and short.isalnum() and long.isascii()
                   and any(long[:i] + long[i+1:] == short and unicodedata.category(long[i]) == "Po"
                           for i in (0, len(long)-1)))
    internal = (short.isascii() and short.isalpha() and len(long) == len(short)+1
                and any(not long[i].isascii() and unicodedata.category(long[i]) == "Po"
                        and long[:i]+long[i+1:] == short for i in range(1, len(long)-1)))
    letters = (scout.scene == frame.scene == "enemy_village" and 8 <= len(short) <= 16
               and (internal or substitute and first.isalpha() and second.isalpha())
               and all((v.observations.get("battle") or {}).get("phase") == "scout" for v in (scout, frame)))
    leading = (scout.scene == frame.scene == "enemy_village" and len(first) == 3 and first.isascii()
               and first.isalpha() and second.isascii() and second[1:] == first
               and unicodedata.category(second[0]) == "Po"
               and all((v.observations.get("battle") or {}).get("phase") == "scout" for v in (scout, frame)))
    if not (substitute or punctuation or letters or leading) and (len(short) < 4 or len(long) != len(short)+1 or len(long) > 32
            or not any("a" <= char <= "z" and long[:i]+long[i+1:] == short
                       for i, char in enumerate(long))):
        return False
    spaced = (scout.scene == frame.scene == "enemy_village" and long.isascii() and long.isalpha()
              and long[1:] == short and 4 <= len(short) <= 11
              and all((v.observations.get("battle") or {}).get("phase") == "scout" for v in (scout, frame))
              and any(row.get("bbox") and 58 <= row["bbox"][0] < 70 and 0 <= sum(row["bbox"][1::2]) <= 80
                      for row in scout.observations.get("ocr", [])))
    masks, boxes, scores = [], [], []
    start = 116 if substitute or punctuation or spaced or letters or leading else 140
    threshold = 248 if substitute else 255
    colored = []
    for view in (scout, frame):
        info = view.observations
        if (view.scene not in {"enemy_village", "battle"} or info.get("repeated_pixels")
                or (info.get("cloud_cover") or {}).get("obscured")
                or tuple(info.get("source_resolution", ())) != (2560, 1440)
                or tuple(info.get("baseline_resolution", ())) != (1280, 720)):
            return False
        rows = [row for row in info.get("ocr", []) if row.get("bbox")
                and 40 <= row["bbox"][0] < 360 and 0 <= sum(row["bbox"][1::2]) <= 80
                and .85 <= row.get("confidence", 0) <= 1]
        if len(rows) != 1 or not (substitute or punctuation or leading) and rows[0]["confidence"] < .90:
            return False
        scores.append(rows[0]["confidence"])
        box = rows[0]["bbox"]
        l, t, r, b = box
        if (not start // 2 <= l < r <= 360 or not 6 <= t < b <= 48 or not 20 <= b-t <= 38
                or boxes and any(abs(a-z) > (5 if substitute else 4) for a, z in zip(boxes[0], box))):
            return False
        boxes.append(box)
        image = read_frame(view.screenshot_path)
        if image is None or image.shape != (1440, 2560, 3):
            return False
        if letters or leading:
            colored.append(image[12:96, start:720].copy())
            if internal or leading:
                continue
        if spaced:
            masks.append(image[12:96, start:720].copy())
            continue
        # Compare a fixed strip including the ends outside both OCR boxes.
        # A changed bright stroke, cropped row or blank strip is a hard veto.
        brightness = image[12:96, start:720].min(axis=2)
        y, x = np.where(brightness >= threshold)
        if (len(x) < 1000 or x.min() <= 0 or x.max() >= brightness.shape[1]-1 or y.max()-y.min() < 20
                or x.min()+start < 2*l or x.max()+start >= 2*r or y.min()+12 < 2*t or y.max()+12 >= 2*b):
            return False
        if substitute or punctuation:
            ink = (brightness >= threshold).astype(np.uint8)
            components = [row for row in cv2.connectedComponentsWithStats(ink)[2][1:] if row[4] >= 70]
            if len(components) != len(short) or any(row[3] < 20 for row in components):
                return False
            if substitute and sum(int(row[4]) for row in components) != len(x):
                return False
            if punctuation:
                # Dots over letters can be detached. A real leading or trailing
                # mark, however small, cannot be part of the alphanumeric run.
                left = min(c[0] for c in components)
                right = max(c[0]+c[2] for c in components)
                if (left < 4 or right+4 > brightness.shape[1] or x.min() < left or x.max() >= right
                        or np.any(brightness[:, :left-3] >= 230)
                        or np.any(brightness[:, right+3:] >= 230)):
                    return False
        masks.append(brightness)
    if leading or letters and (internal or min(scores) >= .97):
        return _intact_letters(colored, boxes, scores, len(short))
    if spaced:
        return _spaced_name(masks, boxes, scores, len(long))
    a, b = masks
    if punctuation:
        return (max(scores) >= .90 and np.array_equal(a == 255, b == 255)
                and int(cv2.absdiff(a, b)[np.maximum(a, b) >= 230].max()) <= 3)
    if substitute:
        return (min(scores) < .90 and max(scores) >= .96
                and np.array_equal(a >= threshold, b >= threshold)
                and int(cv2.absdiff(a, b)[np.maximum(a, b) >= 230].max()) <= 2)
    return (np.array_equal(a == 255, b == 255)
            and int(cv2.absdiff(a, b)[np.maximum(a, b) >= 230].max()) <= 8)


def _same_opponent(scout, frame, *, active=False):
    from .combat import _candidate_identity

    resources, names = _candidate_identity(scout)
    current, headings = _candidate_identity(frame)
    if names and headings and names != headings:
        if (not active and (resources != current or any(type(v) is not int or v < 0 for v in current))
                or not _same_name_pixels(scout, frame, names[0], headings[0])):
            raise FlowError("Opponent changed")
        _motion(scout, frame, zoom=True)
    if not active and (any(f.observations.get("resource_source") != "enemy_available" for f in (scout, frame))
                       or any(type(v) is not int or v < 0 for v in resources[:2] + current[:2])
                       or resources[:2] != current[:2]
                       or all(type(v) is int for v in (resources[2], current[2])) and resources[2] != current[2]):
        raise FlowError("Scout identity changed")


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
    def start(cls, previous, scout, screened_at, budget_end):
        window = cls.from_timers(previous, scout, screened_at, budget_end)
        _same_opponent(scout, previous)
        return window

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


def _advice(ticket, deadline):
    if time.monotonic() >= deadline:
        raise FlowError("Hybrid advice deadline expired")
    if not ticket.done():
        return None
    result = ticket.result()
    if (type(result) is not dict or set(result) != {"entry", "threat", "reason"}
            or result["reason"] not in ("avoid_sweeper", "chain", "core", "funnel", "skip")
            or (result["reason"] == "skip") != (not result["entry"])
            or not result["entry"] and result["threat"]):
        raise FlowError("Invalid hybrid advice")
    for key, ids in (("entry", DIRECTIONS), ("threat", ZONES)):
        values = result[key]
        if (type(values) is not list or any(type(v) is not str or v not in ids for v in values)
                or len(values) != len(set(values))):
            raise FlowError("Unknown or duplicated hybrid advice ID")
    if time.monotonic() >= deadline:
        raise FlowError("Hybrid advice expired during validation")
    return result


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


def _confirm_card(session, frame, card, count, *, selected=False):
    for slot in frame.observations["battle"]["slots"]:
        if abs(slot["point"][0] - card["point"][0]) < 25 and (
                slot.get("unit_id") not in (None, card["unit_id"])
                or slot.get("count") not in (None, count)):
            raise FlowError("Contradictory current card identity or count")
    if selected and selected_card_bbox(frame.screenshot_path, card["bbox"]) is None:
        raise FlowError("Missing selected troop outline")
    if count:
        # Re-identify the portrait in the originally bound slot. Its expanded
        # selected outline is never used as a new card or as a shifted OCR ROI.
        reading = _verified_line_card_reading(session, frame, {**card, "count": count})
        if (reading.get("count") != count or reading.get("frame") != str(frame.screenshot_path)
                or reading.get("slot_bbox") != list(card["bbox"])
                or not .9 <= (reading.get("confidence") or 0) <= 1
                or not .92 <= (reading.get("portrait_score") or 0) <= 1):
            raise FlowError("Hybrid troop portrait or remaining stack not verified")
    if _remaining(frame, card, recognizer=session.recognizer) != count:
        raise FlowError("Hybrid placement count conflict or missing evidence")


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
    """Only an explicit skip or unusable line may authorize a new paid preview."""
    if (partial.get("retryable") is not True or partial.get("attempted_placements") != 0
            or time.monotonic()+5 >= partial["expires"]):
        raise FlowError("Cannot safely replace this hybrid preview")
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
        _same_opponent(scout, before)
        _motion(scout, before, zoom=True)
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
    _same_opponent(scout, frame)
    _motion(scout, frame, zoom=True)
    if (str(frame.screenshot_path) in partial["evidence"]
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


def _verify_active_clock(session, frame):
    """Corroborate a missing or weak active clock from the current image only."""
    import cv2
    import numpy as np
    from .images import read_frame
    from .vision import parse_countdown

    hud = frame.observations["battle"]
    old = hud.get("countdown_seconds")
    confidence = (hud.get("countdown_evidence") or {}).get("confidence", 0)
    reader = getattr(getattr(getattr(session, "recognizer", None), "provider", None),
                     "recognize_line_image", None)
    if (frame.scene != "battle" or hud.get("phase") != "active" or frame.observations.get("repeated_pixels")
            or (frame.observations.get("cloud_cover") or {}).get("obscured")
            or getattr(session, "client_version", None) != "19.32.21" or not callable(reader)
            or tuple(frame.observations.get("source_resolution", ())) != (2560, 1440)
            or tuple(frame.observations.get("baseline_resolution", ())) != (1280, 720)
            or old is not None and (type(old) is not int or old <= 0 or not 0 <= confidence < .90)):
        return
    image = read_frame(frame.screenshot_path)
    if image is None or image.shape != (1440, 2560, 3):
        return
    crop = image[66:166, 1060:1500]
    white = (crop.min(axis=2) > 195).astype(np.uint8)*255
    glyphs = [(x, y, w, h) for x, y, w, h, area in cv2.connectedComponentsWithStats(white)[2][1:]
              if h >= 36 and area > 160]
    if (not 2 <= len(glyphs) <= 6 or any(not (4 < x and x+w < 436 and 12 <= y <= 30
                                             and h <= 62 and y+h < 90) for x, y, w, h in glyphs)
            or abs(min(g[0] for g in glyphs) + max(g[0]+g[2] for g in glyphs) - 440) > 54):
        return
    values, scores = [], []
    gray = False
    for index, view in enumerate((crop, white)):
        try:
            rows = reader(view)
            if (index == 0 and len(rows) == 1 and 0 <= rows[0].confidence < .97
                    and parse_countdown(rows[0].text) is None):
                # Use luminance only when the colour read has no parseable
                # time. Never vote away an existing value or a disagreement.
                gray = True
                rows = reader(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY))
        except (OCRError, OSError, ValueError, cv2.error):
            return
        if len(rows) != 1 or not .97 <= rows[0].confidence <= 1:
            return
        seconds = parse_countdown(rows[0].text)
        if seconds is None or not 1 <= seconds <= 180:
            return
        values.append(seconds)
        scores.append(rows[0].confidence)
    if values[0] != values[1] or old is not None and old <= 180 and old != values[0]:
        return
    proof = dict(source="active_clock_pair", frame=str(frame.screenshot_path), confidence=min(scores),
                 seconds=values[0], scores=scores, grayscale=gray, roi=[1060, 66, 1500, 166])
    session.event("hybrid_timer_verified", **proof)
    hud.update(countdown_seconds=values[0], countdown_evidence=proof)


class _Attack:
    def __init__(self, session, scout, receipt, screened_at):
        self.session = session
        self.scout = self.frame = scout
        self.receipt = receipt
        self.start = screened_at
        self.end = min(session.task_deadline, session.deadline,
                       screened_at + session.config.battle.deploy_timeout_sec)
        self.frame_ids = {scout.observations["frame_id"]}
        self.advice = None
        self.accepted = None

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

    def poll(self, ticket):
        self.check()
        if self.advice is None:
            self.advice = _advice(ticket, self.window.deadline)
            if self.advice is not None:
                self.accepted = time.monotonic()
        if self.advice is not None:
            if self.accepted >= self.window.deadline:
                raise FlowError("Hybrid decision no longer fits tightened deadline")
            self.receipt.update(advice=self.advice, decision_sec=self.accepted-self.start)
            if not self.advice["entry"]:
                self.receipt["retryable"] = True
                raise FlowError("Hybrid scout skipped by model")

    def verify_cards(self, ticket=None):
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
            _same_opponent(self.scout, self.frame)
            _motion(previous, self.frame)
            if self.session.action_count != generation or time.monotonic() >= self.window.deadline:
                raise FlowError("Toolbar reread expired or input intervened")
            if ticket is not None:
                self.poll(ticket)

    def preview(self, label, ticket):
        image = self.observe(label)
        _verify_scout_clock(self.session, self.frame, self.window)
        self.window.tighten(self.frame)
        self.receipt.update(expires=self.window.expires, decision_window_sec=self.window.deadline-self.start)
        _same_opponent(self.scout, self.frame)
        self.poll(ticket)
        original = self.frame
        self.verify_cards(ticket)
        return image if original is self.frame else _clear_view(self.frame)

    def prepare(self, ticket):
        session = self.session
        for attempt in range(4):
            self.poll(ticket)
            before = self.frame
            with _input_window(session, min(self.end, self.window.expires-8,
                                            self.window.deadline if self.advice is None else math.inf)):
                session._validate_snapshot(before)
                from .session import issue_zoom
                issue_zoom(session)
            time.sleep(.25)
            image = self.preview("zoom", ticket)
            stable = _motion(before, self.frame, zoom=True)
            session.event("zoom_observed", converged=stable, frame=str(self.frame.screenshot_path))
            self.receipt.setdefault("zoom_probes", []).append({
                "frame": str(self.frame.screenshot_path), "converged": stable})
            if stable:
                break
        else:
            raise FlowError("Hybrid minimum zoom not established")
        self.receipt["minimum_zoom"] = {"verified": True, "gesture_count": attempt+1,
                                         "frame": str(self.frame.screenshot_path)}
        session.event("line_minimum_zoom", **self.receipt["minimum_zoom"])
        _motion(self.scout, self.frame, zoom=True)
        while True:
            # Compute both supported sweeps while the ticket is still in flight.
            # Only the full selected frame below can authorize a point.
            options = line_options(image)
            self.receipt["zoom_candidates"] = list(options)
            self.poll(ticket)
            if self.advice is not None:
                break
            before = self.frame
            image = self.preview("refresh", ticket)
            _motion(before, self.frame)

        before = self.frame
        self.cards = _roster(before)
        session.recognizer.battle_observer.remember(before)
        with _input_window(session, min(self.end, self.window.expires-5)):
            session.tap(before, self.cards[0]["point"], reason="Reveal hybrid troop boundary")
        time.sleep(.25)
        self.reference = self.preview("boundary", ticket)
        self.boundary = self.frame
        _motion(before, self.boundary)
        options = boundary_options(self.reference, self.frame.screenshot_path, self.advice["entry"], BOUNDARY_SCAN)
        self.receipt["boundary_scan"] = BOUNDARY_SCAN
        self.receipt["boundary_candidates"] = list(options)
        for direction in self.advice["entry"]:
            if direction in options and _valid_line(direction, options[direction]):
                self.line = options[direction]
                self.boxes = flank_boxes(self.line, direction)
                self.receipt.update(direction=direction, line=self.line, flank_boxes=self.boxes)
                break
        else:
            self.receipt["retryable"] = True
            raise FlowError("No continuous hybrid sweep on a recommended flank")
        for card, (_, count) in zip(self.cards, ROSTER):
            _confirm_card(session, self.frame, card, count, selected=card is self.cards[0])
        session.event("selection_verified", unit=self.cards[0]["unit_id"], frame=str(self.frame.screenshot_path))
        validate_ground(self.reference, self.line)
        self.check()
        if time.monotonic()+1.5 >= self.window.expires:
            raise FlowError("Too late for hybrid opening")

    def active(self, label, *, authorize=True):
        image = self.observe(label)
        frame = self.frame
        battle = frame.observations.get("battle") or {}
        seconds = battle.get("countdown_seconds")
        if (frame.scene != "battle" or not .8 <= frame.confidence <= 1
                or battle.get("phase") != "active"):
            raise FlowError("Active hybrid battle not verified")
        if seconds is None or not .9 <= (battle.get("countdown_evidence") or {}).get("confidence", 0) <= 1:
            _verify_active_clock(self.session, frame)
            seconds = battle.get("countdown_seconds")
        if seconds is None and not authorize:
            # A missing timer can never authorize another input. This frame
            # may only prove consumption. The next action needs its own read.
            pass
        elif (type(seconds) is not int or not 1 <= seconds <= 180
              or not .9 <= (battle.get("countdown_evidence") or {}).get("confidence", 0) <= 1):
            raise FlowError("Active hybrid timer not verified")
        else:
            self.end = min(self.end, _capture(frame)+seconds-5)
        _same_opponent(self.scout, frame, active=True)
        _motion(self.boundary, frame)
        self.check()
        return image

    def active_card(self, label, card, count, *, selected):
        """Reobserve once after an acknowledged action, never repeat the action."""
        session = self.session
        def current_input():
            return (session.action_count, getattr(session, "_input_attempt_generation", None))

        generation = current_input()
        try:
            image = self.active(label, authorize=False)
        except _TransientShift:
            reason = "camera_shift"
        else:
            if label == "consumption" or self.frame.observations["battle"].get("countdown_seconds") is not None:
                _confirm_card(session, self.frame, card, count, selected=selected)
                return image
            reason = "missing_selection_timer"

        # A transient camera/timer problem must not hide a count conflict.
        first = self.frame
        _confirm_card(session, first, card, count, selected=selected)
        self.check(3)
        if (current_input() != generation or getattr(session, "_uncertain_input", False)
                or session.last_snapshot is not first
                or first.observations.get("repeated_pixels")):
            raise FlowError("Stale hybrid card observation")
        session.event("hybrid_card_reread", reason=reason, frame=str(first.screenshot_path))
        image = self.active(label + "-reread")
        old_seconds = first.observations["battle"].get("countdown_seconds")
        if (current_input() != generation or getattr(session, "_uncertain_input", False)
                or session.last_snapshot is not self.frame
                or self.frame.observations.get("repeated_pixels")
                or old_seconds is not None and self.frame.observations["battle"]["countdown_seconds"] > old_seconds):
            raise FlowError("Hybrid card reread changed during observation")
        _confirm_card(session, self.frame, card, count, selected=selected)
        self.check()
        return image

    def funnel(self):
        consecutive = 0
        observations = self.receipt["flank_observations"] = []
        self.funnel_started = time.monotonic()
        while True:
            image = self.active("flanks")
            _confirm_card(self.session, self.frame, self.cards[0], 8, selected=True)
            states = [flank_state(self.reference, image, box) for box in self.boxes]
            elapsed = time.monotonic() - self.funnel_started
            observations.append({"frame": str(self.frame.screenshot_path), "states": states, "elapsed_sec": elapsed})
            consecutive = consecutive + 1 if states == ["cleared", "cleared"] else 0
            if elapsed >= OBSERVE_SEC:
                self.receipt["funnel"] = "timeout"
                return image
            if consecutive >= 2:
                self.receipt["funnel"] = "both_observed"
                return image
            self.check(8)
            time.sleep(.35)

    def recheck_ground(self, number, card, old, points, deadline):
        """One observation, on the original line and the original input deadline."""
        session, before = self.session, self.frame
        generation = (session.action_count, getattr(session, "_input_attempt_generation", None))
        def unchanged(frame):
            return (session.last_snapshot is frame and not frame.observations.get("repeated_pixels")
                    and not getattr(session, "_uncertain_input", False)
                    and (session.action_count, getattr(session, "_input_attempt_generation", None)) == generation)

        self.check(3)
        if not unchanged(before) or time.monotonic() + 3 >= deadline:
            raise FlowError("No unchanged ground observation window")
        session.event("hybrid_ground_reread", batch=number+1, frame=str(before.screenshot_path))
        image = self.active("ground-reread")
        _confirm_card(session, self.frame, card, old, selected=True)
        if (not unchanged(self.frame) or time.monotonic() >= deadline
                or self.frame.observations["battle"]["countdown_seconds"] > before.observations["battle"]["countdown_seconds"]):
            raise FlowError("Ground observation changed or expired")
        try:
            validate_ground(image, points)
        except ObscuredGrass:
            if number not in (4, 5) or not _batch_receipts(self.receipt, BATCHES[:number]):
                raise
            action = self.receipt["actions"][-1]
            previous, after, start = self.previous_pair
            frames = [previous, after, before, self.frame]
            paths = [str(f.screenshot_path) for f in frames]
            if (paths != self.receipt["evidence"][-4:] or paths[:2] != [action["before_frame"], action["after_frame"]]
                    or any(type(v) is not int for v in start)
                    or generation != tuple(v+action["issued_placements"]+1 for v in start)):
                raise
            if number == 4:
                sweep = self.receipt["actions"][2]["issued_points"]
                if points != [sweep[2], sweep[5]]:
                    raise
                kind = "wizard_ground"
                # The spent healer frame is a historical terrain reference.
                # The selected card and the reread share the original 12 s deadline.
                proof = verify_wizard_ground(frames[1:], points, self.receipt["direction"], boundary=self.boundary)
                _capture(before)
            else:
                if points != action["issued_points"]:
                    raise
                kind = "support_ground"
                proof = verify_support_ground(frames, points, self.receipt["direction"], boundary=self.boundary)
                _capture(previous)
            if not unchanged(self.frame) or time.monotonic() >= deadline:
                raise FlowError("Ground observation changed or expired")
            self.receipt[kind] = proof
            session.event("hybrid_"+kind+"_verified", **proof)
        if number == 2:
            states = [flank_state(self.reference, image, box) for box in self.boxes]
            elapsed = time.monotonic() - self.funnel_started
            if self.receipt["funnel"] == "both_observed" and (states != ["cleared", "cleared"] or elapsed >= OBSERVE_SEC):
                raise FlowError("Flanks changed during ground check")
            self.receipt["flank_observations"].append(
                {"frame": str(self.frame.screenshot_path), "states": states, "elapsed_sec": elapsed})

    def batch(self, number):
        index, old, new, positions = BATCHES[number]
        session = self.session
        card = self.cards[index]
        points = [self.line[k] for k in positions]
        if number == 1:
            image = self.active("second-flank")
            _confirm_card(session, self.frame, card, old, selected=True)
        elif number == 2:
            image = self.funnel()
        elif index:
            if self.frame.observations["battle"].get("countdown_seconds") is None:
                self.active("support-check")
            _confirm_card(session, self.frame, card, old)
            with _input_window(session, self.end):
                session.tap(self.frame, card["point"], reason="Select hybrid " + card["unit_id"])
            time.sleep(.25)
            image = self.active_card("selected", card, old, selected=True)
            session.event("selection_verified", unit=card["unit_id"], frame=str(self.frame.screenshot_path))
        else:
            image = self.reference
        deadline = min(self.end, _capture(self.frame)+12)
        if number:
            try:
                validate_ground(image, points)
            except ObscuredGrass:
                self.recheck_ground(number, card, old, points, deadline)
        action = {"action": "deploy_troop", "unit_id": card["unit_id"], "source": card["source"],
                  "card_bbox": list(card["bbox"]), "before_count": old, "before_frame": str(self.frame.screenshot_path),
                  "points": points, "attempted_placements": 0, "issued_placements": 0,
                  "issued_points": [], "consumed": 0}
        self.receipt["actions"].append(action)
        if number in (3, 4):
            selected = self.frame
            generation = (session.action_count, getattr(session, "_input_attempt_generation", None))
        self.check(2+len(points)*.5)
        deadline = min(self.end, deadline)
        if not number:
            deadline = min(deadline, self.window.expires-1.5)
            self.receipt["first_input_remaining_sec"] = self.window.expires - time.monotonic()
        for point in points:
            with _input_window(session, deadline):
                action["attempted_placements"] += 1
                self.receipt["attempted_placements"] += 1
                session.tap(self.frame, point, reason="Place hybrid " + card["unit_id"])
                action["issued_points"].append(list(point))
                action["issued_placements"] += 1
                self.receipt["issued_placements"] += 1
            time.sleep(.12)
        time.sleep(.35)
        self.active_card("consumption", card, new, selected=new > 0)
        action.update(after_frame=str(self.frame.screenshot_path), after_count=new, consumed=old-new)
        self.receipt["deployed_units"] += old-new
        self.receipt["offensive_actions"] += old-new
        session.event("hybrid_batch", batch=number+1, **action)
        if number in (3, 4):
            self.previous_pair = selected, self.frame, generation

    def run(self, previous, client):
        self.check()
        session = self.session
        self.window = Window.start(previous, self.scout, self.start, min(session.task_deadline, session.deadline))
        self.receipt.update(expires=self.window.expires, decision_window_sec=self.window.deadline-self.start)
        self.frame_ids.add(previous.observations["frame_id"])
        _clear_view(self.scout)
        self.verify_cards()
        manifest = self.scout.observations.get("expected_army_manifest") or {}
        if (manifest.get("complete") is not True or tuple((r["unit_id"], r["count"])
                for r in manifest["troops"]) != ROSTER):
            raise FlowError("Hybrid battle requires the independent fixed army manifest")
        self.scout = self.frame
        session._validate_snapshot(self.scout)
        if time.monotonic() >= self.window.deadline:
            raise FlowError("No time for hybrid advice")
        self.receipt["request_sec"] = time.monotonic() - self.start
        ticket = client.start_battle(image_path=self.scout.screenshot_path, directions=dict(DIRECTIONS),
                                     zones=dict(ZONES), request_id=uuid4().hex, deadline=self.window.deadline)
        try:
            self.prepare(ticket)
        finally:
            ticket.cancel()
        self.receipt["opening_ready_sec"] = time.monotonic()-self.start
        for number in range(len(BATCHES)):
            self.batch(number)
        if not _verified_batches(self.receipt) or not _verified_observations(self.receipt):
            raise FlowError("Incomplete hybrid batch evidence")
        self.receipt.update(verified=True, completed=True)
        self.frame.observations["deployment"] = self.receipt
        return self.frame


def deploy_hybrid(session, scout, previous, *, screened_at, client=None):
    receipt = {"strategy": "edrag_hybrid", "completed": False, "verified": False,
               "attempted_placements": 0, "issued_placements": 0, "deployed_units": 0,
               "offensive_actions": 0, "spells_used": 0, "hero_abilities": 0, "siege_deployed": 0,
               "actions": [], "evidence": [str(scout.screenshot_path)]}
    if previous is None:
        raise DeploymentError("Missing independent hybrid scout", partial_receipt=receipt)
    receipt["evidence"].insert(0, str(previous.screenshot_path))
    try:
        if client is None:
            from .deepseek_client import get_client
            client = get_client(session)
        with camera_feature_scope():
            return _Attack(session, scout, receipt, screened_at).run(previous, client)
    except Exception as exc:
        if "account_in_use" in str(exc) or getattr(session.last_snapshot, "scene", None) == "account_in_use":
            receipt["interruption"] = "account_in_use"
            receipt["retryable"] = False
        message = str(exc) if isinstance(exc, FlowError) else "Hybrid execution failed: " + type(exc).__name__
        raise DeploymentError(message, partial_receipt=receipt) from exc
