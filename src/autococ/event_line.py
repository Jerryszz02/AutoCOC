"""One model-free swipe of the extra troop stack on the 19.32.21 battle bar."""
from dataclasses import dataclass
import time

import cv2
import numpy as np

from .battle_timeline import require
from .battle_vision import selected_card_bbox
from .errors import DeploymentError, FlowError
from .hybrid_battle import (_Attack, Window, _capture, _clear_view, _input_window,
                            _motion, _verify_scout_clock)
from .hybrid_battle_map import image_at
from .live_battle import read_stack
from .session import issue_zoom
from .single_round import PRICE
from .terrain import camera_feature_scope


# At minimum zoom this segment follows the upper-left deployment margin.
# Never extend it across the loot panel, shop buttons or either corner.
LINE = ((408, 110), (184, 278))
CENTRES = (59, 156, 253, 350, 446)


def check_profile(session):
    config = session.config
    battle = config.battle
    require(getattr(session, "single_round", False) is True
            and getattr(session, "live_timeline", False) is True
            and getattr(session, "verified_home", False) is True
            and (session.client_version, session.client_version_code) == ("19.32.21", 190032022)
            and session.native is not None and session.searches_left == battle.max_searches == 1
            and battle.objective == "resources" and not battle.target_building
            and not battle.strategy_file and not battle.post_deployment_hero_skill
            and battle.resource_filter is not None and not battle.resource_filter.enabled
            and not config.vision_agent.enabled and not config.hybrid_ai.battle_enabled
            and not config.hybrid_ai.activity_enabled, "Event line needs the guarded one-search profile")


@dataclass(frozen=True)
class Stack:
    x: int
    count: int

    @property
    def slot(self):
        return dict(point=[self.x, 653], bbox=[self.x-44, 595, self.x+44, 711])

    @property
    def duration(self):
        return min(5000, max(600, self.count * 150))


def _header(image, x):
    # The left part of the header is independent of the quantity and artwork.
    return cv2.cvtColor(image[598:615, x-36:x-10], cv2.COLOR_BGR2HSV)


def extra_position(battle, manifest, image):
    """Subtract the verified home troops. A missing ordinary card is never a gift."""
    require(manifest.get("complete") is True and not battle.get("unmatched_troop_header"),
            "Incomplete army or battle bar")
    expected = [(row["unit_id"], row["count"]) for row in manifest["troops"]]
    slots = battle["slots"]
    owned = [s for s in slots if s["kind"] == "troop" and s.get("source") == "army"]
    require(len(expected) == len(CENTRES)-1 and len(owned) == len(expected)
            and [(s.get("unit_id"), s.get("count")) for s in owned] == expected
            and all(s.get("unit_id") and type(s["count"]) is int and s["count"] > 0
                    and .94 <= (s.get("confidence") or 0) <= 1
                    and s["evidence"]["identity"].get("version_verified") is True
                    and not s["evidence"].get("header_conflict") for s in owned),
            "Regular troops do not match the verified pre-battle army")
    available = set(CENTRES)
    for s in owned:
        px, py = s["point"]
        matches = [x for x in available if abs(x-px) <= 4 and abs(py-653) <= 5]
        require(len(matches) == 1, "Ambiguous troop spacing")
        available.remove(matches[0])
    x, = available
    # The generic hue classifier can label a silver bonus card as an anonymous
    # siege card or omit it. Require a distinct cyan siege group beyond it.
    siege = [s for s in slots if s["kind"] == "siege" and abs(s["point"][0]-561) <= 4
             and abs(s["point"][1]-653) <= 5 and s.get("source") == "army"]
    # The siege portrait extends into the right half of its header.
    require(len(siege) == 1 and (cv2.inRange(_header(image, 561)[:, :12], (85, 110, 90),
                                            (98, 255, 255)) > 0).mean() >= .90,
            "No independent siege boundary")
    extras = [s for s in slots if s not in owned and
              (s["point"][0] < 510 or s.get("source") == "event" or s["kind"] == "troop")]
    require(len(extras) <= 1 and all(
        abs(s["point"][0]-x) <= 4 and abs(s["point"][1]-653) <= 5
        and (s.get("source") == "event" and s["kind"] == "troop"
             or s.get("source") == "army" and s["kind"] in ("siege", "unknown") and not s.get("unit_id"))
        and not any(s.get("evidence", {}).get(key) for key in
                    ("clan_badge", "hero_pet_icon", "header_conflict")) for s in extras),
        "Extra slot overlaps another unit or group")
    silver = cv2.inRange(_header(image, x), (90, 12, 170), (120, 65, 255))
    face = cv2.cvtColor(image[626:678, x-34:x+34], cv2.COLOR_BGR2HSV)
    require((silver > 0).mean() >= .90 and np.std(face[:, :, 2]) > 15
            and np.median(face[:, :, 1]) > 30, "Missing live silver troop header or portrait")
    return x


def identify(frame, manifest, recognizer):
    battle = frame.observations["battle"]
    image = image_at(frame.screenshot_path)
    x = extra_position(battle, manifest, image)
    require(not any(same_face(image, image, x, other) for other in CENTRES if other != x),
            "Extra portrait duplicates a regular troop")
    slot = Stack(x, 0).slot
    count = read_stack(frame, slot, recognizer)
    require(type(count) is int and count > 0 and all(
        s.get("count") in (None, count) for s in battle["slots"] if abs(s["point"][0]-x) <= 4),
        "Missing or conflicting extra troop count")
    return Stack(x, count)


def same_face(original, current, x, other=None):
    """Match this battle's own icon, including its enlarged or exhausted state."""
    old = cv2.cvtColor(original[630:676, x-33:x+33], cv2.COLOR_BGR2GRAY)
    centre = x if other is None else other
    new = cv2.cvtColor(current[617:689, centre-43:centre+43], cv2.COLOR_BGR2GRAY)
    if old.std() < 10 or new.std() < 5:
        return False
    return any(cv2.minMaxLoc(cv2.matchTemplate(
        new, cv2.resize(old, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
        cv2.TM_CCOEFF_NORMED))[1] >= .91 for scale in (1., 1.04, 1.08, 1.12))


def _read_hud(session, log, label, scene):
    frame = session.observe("event-"+label, purpose="battle_hud")
    path = str(frame.screenshot_path)
    require(frame.scene == scene and .8 <= frame.confidence <= 1 and not frame.observations.get("modal_visible")
            and not frame.observations.get("repeated_pixels") and not frame.observations.get("account_in_use")
            and path not in log["evidence"], "Stale or unexpected event battle HUD")
    log["evidence"].append(path)
    return frame, _clear_view(frame)


def _bind(attack, manifest):
    """Only an absent ordinary count permits a read-only retry. Never guess a card."""
    expected = [row["unit_id"] for row in manifest["troops"]]
    counts = [row["count"] for row in manifest["troops"]]
    for _ in range(2):
        before = attack.frame
        bar = before.observations["battle"]
        owned = [s for s in bar["slots"] if s["kind"] == "troop" and s.get("source") == "army"]
        if (bar.get("unmatched_troop_header") or [s.get("unit_id") for s in owned] != expected
                or not any(s.get("count") is None for s in owned)
                or any(s.get("count") not in (None, count) or s["evidence"].get("header_conflict")
                       for s, count in zip(owned, counts))):
            break
        attack.observe("event-reread")
        _verify_scout_clock(attack.session, attack.frame, attack.window)
        attack.window.tighten(attack.frame)
        _motion(before, attack.frame)
    return identify(attack.frame, manifest, attack.session.recognizer)


def _execute(session, scout, previous, screened_at, log):
    require(previous is not None and session.pending.action == "battle" and session.searches_left == 0,
            "No bound event search")
    manifest = scout.observations["expected_army_manifest"]
    attack = _Attack(session, scout, log, screened_at)
    # There is no loot threshold or next opponent. Bind the two timers to
    # independent captures of the same stationary camera instead of loot OCR.
    attack.window = window = Window.from_timers(previous, scout, screened_at,
                                               min(session.task_deadline, session.deadline))
    _motion(previous, scout)
    stack = _bind(attack, manifest)
    first = attack.frame
    face = image_at(first.screenshot_path)
    log.update(before_count=stack.count, point=stack.slot["point"], before_frame=str(first.screenshot_path))
    for _ in range(4):
        before = attack.frame
        with _input_window(session, window.deadline):
            session._validate_snapshot(before)
            issue_zoom(session)
        time.sleep(.25)
        attack.observe("event-zoom")
        _verify_scout_clock(session, attack.frame, window)
        window.tighten(attack.frame)
        if _motion(before, attack.frame, zoom=True):
            break
    else:
        raise FlowError("Minimum zoom not confirmed")
    latest = _bind(attack, manifest)
    base = attack.frame
    require(latest == stack and same_face(face, image_at(base.screenshot_path), stack.x),
            "Extra troop changed during zoom")
    log.update(minimum_zoom=True, zoom_frame=str(base.screenshot_path))
    with _input_window(session, window.deadline):
        session.tap(base, stack.slot["point"], reason="Select verified additional troop")
    time.sleep(.35)
    selected, image = _read_hud(session, log, "selected", "enemy_village")
    _motion(base, selected)
    require(selected_card_bbox(selected.screenshot_path, stack.slot["bbox"]) is not None
            and same_face(face, image, stack.x)
            and read_stack(selected, stack.slot, session.recognizer) == stack.count,
            "Selected portrait, outline or count changed")
    log.update(selected_frame=str(selected.screenshot_path), line=[list(p) for p in LINE],
               duration_ms=stack.duration, select_input=session._input_attempt_generation)
    with _input_window(session, window.deadline):
        session._validate_snapshot(selected)
        require(time.monotonic()-_capture(selected) < 4, "Selection confirmation expired")
        points = [session.context._scale_point(p) for p in LINE]
        session.event("event_line_ready", **log)
        log["attempted_placements"] = 1
        with session.device_call("event_line", point=points):
            session.native.deploy_line(*points[0], *points[1], stack.duration)
        log.update(issued_placements=1, swipe_input=session._input_attempt_generation)

    # One gesture only. A residual or unreadable stack is evidence of an
    # incomplete deployment, never permission to repeat it.
    for _ in range(3):
        time.sleep(.35)
        after, image = _read_hud(session, log, "remaining", "battle")
        require(same_face(face, image, stack.x), "Extra troop portrait lost after swipe")
        count = read_stack(after, stack.slot, session.recognizer)
        if count is None:
            continue
        require(type(count) is int and 0 <= count <= stack.count, "Invalid remaining troop count")
        log.update(after_count=count, after_frame=str(after.screenshot_path),
                   deployed_units=stack.count-count, offensive_actions=int(count < stack.count))
        require(count == 0, f"{count} event troops remain after the swipe")
        saturation = cv2.cvtColor(image[630:676, stack.x-30:stack.x+30], cv2.COLOR_BGR2HSV)[:, :, 1]
        require(np.percentile(saturation, 90) < 24, "Zero count without exhausted portrait")
        log.update(completed=True, verified=True)
        session.event("event_line_verified", **log)
        after.observations["deployment"] = log
        return after
    raise FlowError("No remaining count after event swipe")


def deploy(session, scout, previous, *, screened_at):
    log = dict(strategy="event_line", completed=False, verified=False, attempted_placements=0,
               issued_placements=0, deployed_units=0, offensive_actions=0, evidence=[str(scout.screenshot_path)])
    try:
        with camera_feature_scope():
            return _execute(session, scout, previous, screened_at, log)
    except Exception as exc:
        if getattr(session.last_snapshot, "scene", None) == "account_in_use":
            log["interruption"] = "account_in_use"
        reason = str(exc) if isinstance(exc, FlowError) else type(exc).__name__
        session.event("event_line_stopped", reason=reason, receipt=log)
        raise DeploymentError(reason, partial_receipt=log) from exc


def verified(metrics, max_searches):
    d = metrics.get("deployment") or {}
    frames = [d.get(k+"_frame") for k in ("before", "zoom", "selected", "after")]
    return (type(metrics.get("percentage")) is int and 0 <= metrics["percentage"] <= 100
            and max_searches == metrics.get("search_count") == metrics.get("rounds_completed") == 1
            and metrics.get("search_cost_gold") == PRICE and metrics.get("returned_home") is True
            and metrics.get("inventory_reconciled") is True and type(metrics.get("stars")) is int
            and 0 <= metrics["stars"] <= 3 and metrics.get("victory") is (metrics["stars"] > 0)
            and d.get("strategy") == "event_line" and d.get("verified") is True and d.get("completed") is True
            and d.get("minimum_zoom") is True and d.get("line") == [list(p) for p in LINE]
            and d.get("attempted_placements") == d.get("issued_placements") == 1
            and type(d.get("select_input")) is int and d.get("swipe_input") == d["select_input"] + 1
            and type(d.get("before_count")) is int and d["before_count"] == d.get("deployed_units") > 0
            and type(d.get("after_count")) is int and d["after_count"] == 0
            and d.get("point") in [[x, 653] for x in CENTRES]
            and d.get("duration_ms") == Stack(d["point"][0], d["before_count"]).duration
            and all(frames) and len(set(frames)) == 4
            and all(p in d.get("evidence", ()) for p in frames))
