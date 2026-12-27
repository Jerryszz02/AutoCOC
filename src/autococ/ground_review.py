"""Reconcile a failed attack after the two verified flank placements, with no new input."""
from types import SimpleNamespace

from . import hybrid_battle as battle
from .campaign_frames import frame_directory
from .config import OCRConfig
from .scout_review import Evidence, require
from .single_round import PRICE
from .vision import ScreenshotRecognizer

GROUND_VETO = "Planned deployment ground no longer clear"


def _placement(audit, frame, point):
    tap = audit.take("tap")
    require(tap["scene"] == frame.scene and tap["frame"] == str(frame.screenshot_path)
            and tap["reason"] == "Place hybrid electro_dragon" and tap["point"] == point)
    audit.pair("tap", [2*x for x in point])


def _consumption(audit, deploy, card, number, before, after, point):
    event = audit.take("hybrid_batch")
    action = dict(action="deploy_troop", unit_id="electro_dragon", source="army",
                  before_frame=str(before.screenshot_path), after_frame=str(after.screenshot_path),
                  before_count=11-number, after_count=10-number, consumed=1, card_bbox=card["bbox"],
                  attempted_placements=1, issued_placements=1, points=[point], issued_points=[point])
    require(deploy["actions"][number-1] == action and event["batch"] == number
            and all(event[k] == v for k, v in action.items()))


def _active(audit, name, scout, edge, session, card, count):
    frame = audit.snapshot(name, "battle")
    hud = frame.observations["battle"]
    require(hud["phase"] == "active")
    confidence = (hud.get("countdown_evidence") or {}).get("confidence", 0)
    if hud.get("countdown_seconds") is None or not .9 <= confidence <= 1:
        event = audit.take("hybrid_timer_verified")
        battle._verify_active_clock(session, frame)
        proof = hud.get("countdown_evidence")
        require(proof and proof.get("source") == "active_clock_pair" and proof.get("frame") == name
                and all(k in event and event[k] == v for k, v in proof.items()))
    require(type(hud["countdown_seconds"]) is int and 1 <= hud["countdown_seconds"] <= 180
            and .9 <= hud["countdown_evidence"]["confidence"] <= 1)
    battle._same_opponent(scout, frame, active=True)
    require(battle._motion(edge, frame))
    battle._confirm_card(session, frame, card, count, selected=True)
    return frame


def ground_sequence(root, run, metrics, views, controls):
    """Replay one search, one zoom, two placements and a timeout with obscured grass."""
    deploy = metrics["deployment"]
    names = deploy["evidence"]
    search, = metrics["searches"]
    flanks = deploy["flank_observations"]
    require(metrics["deployment_error"] == GROUND_VETO and not metrics["preflight_rejections"]
            and search["candidate"] == 1 and search["search_cost_gold"] == PRICE and search["frame"] == names[1]
            and not search.get("preflight_rejection") and deploy["verified"] is False
            and deploy["completed"] is False and len(deploy["actions"]) == 2
            and all(type(deploy[k]) is int and deploy[k] == 2 for k in
                    ("attempted_placements", "issued_placements", "deployed_units", "offensive_actions"))
            and deploy["funnel"] == "timeout" and flanks and len(names) == 7+len(flanks)
            and [row["frame"] for row in flanks] == names[7:]
            and 0 <= deploy["decision_sec"] < deploy["decision_window_sec"] <= 25
            and deploy["first_input_remaining_sec"] > 1.5)
    audit = Evidence(frame_directory(root/run), views, controls)
    audit.tap("village", "attack")
    audit.tap("search", "find_match_regular")
    audit.reserve(1)
    audit.tap("training", "attack")
    first, scout = map(audit.scout, names[:2])
    battle._same_opponent(scout, first)
    require(30 >= battle._remaining_seconds(first) > battle._remaining_seconds(scout) > 0
            and battle._motion(first, scout, zoom=True))
    audit.pair("zoom_out")
    zoom = audit.scout(names[2])
    battle._same_opponent(scout, zoom)
    observed, minimum = audit.take("zoom_observed"), audit.take("line_minimum_zoom")
    require(battle._motion(scout, zoom, zoom=True) and observed["frame"] == minimum["frame"] == names[2]
            and observed["converged"] is True and minimum["gesture_count"] == 1 and minimum["verified"] is True
            and deploy["zoom_probes"] == [dict(frame=names[2], converged=True)]
            and deploy["minimum_zoom"] == dict(frame=names[2], verified=True, gesture_count=1))
    card = battle._roster(zoom)[0]
    audit.tap("enemy_village", "Reveal hybrid troop boundary", frame=names[2], card=card)
    edge = audit.scout(names[3])
    battle._same_opponent(scout, edge)
    require(battle._motion(zoom, edge))
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    reader.battle_observer.remember(zoom)
    session = SimpleNamespace(recognizer=reader, client_version=reader.client_version, event=lambda *a, **k: None)
    selected = audit.take("selection_verified")
    require(selected["unit"] == card["unit_id"] == "electro_dragon" and selected["frame"] == names[3])
    battle._confirm_card(session, edge, card, 10, selected=True)
    reference = battle.image_at(edge.screenshot_path)
    entry = deploy["advice"]["entry"]
    options = battle.boundary_options(reference, edge.screenshot_path, entry, deploy.get("boundary_scan"))
    require(type(entry) is list and 1 <= len(entry) <= 2 and len(set(entry)) == len(entry)
            and set(entry) <= {"A", "B"} and list(options) == deploy["boundary_candidates"])
    direction = next((d for d in entry if d in options and battle._valid_line(d, options[d])), None)
    require(direction and direction == deploy["direction"] and deploy["line"] == options[direction])
    line = options[direction]
    boxes = battle.flank_boxes(line, direction)
    require(deploy["flank_boxes"] == boxes)
    battle.validate_ground(reference, line)
    _placement(audit, edge, line[0])
    after = _active(audit, names[4], scout, edge, session, card, 9)
    _consumption(audit, deploy, card, 1, edge, after, line[0])
    before = _active(audit, names[5], scout, edge, session, card, 9)
    battle.validate_ground(battle.image_at(before.screenshot_path), [line[-1]])
    _placement(audit, before, line[-1])
    after = _active(audit, names[6], scout, edge, session, card, 8)
    _consumption(audit, deploy, card, 2, before, after, line[-1])
    start = audit.last
    elapsed, cleared = 0, False
    for row in flanks:
        shot = _active(audit, row["frame"], scout, edge, session, card, 8)
        image = battle.image_at(shot.screenshot_path)
        states = [battle.flank_state(reference, image, box) for box in boxes]
        require(elapsed < battle.OBSERVE_SEC and elapsed < row["elapsed_sec"]
                and states == row["states"] and abs(audit.last-start-row["elapsed_sec"]) < 1)
        elapsed = row["elapsed_sec"]
        both = states == ["cleared", "cleared"]
        require(not (cleared and both and elapsed < battle.OBSERVE_SEC))
        cleared = both
    require(elapsed >= battle.OBSERVE_SEC)
    try:
        battle.validate_ground(image, line[1:-1])
    except battle.ObscuredGrass:
        audit.tap("settlement", "return_home")
        require(not audit.controls)
        return audit.hashes
    require(False)
