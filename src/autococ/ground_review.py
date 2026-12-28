"""Reconcile interrupted attacks against the original observations and input ledger."""
from copy import deepcopy
from types import SimpleNamespace

from . import hybrid_battle as battle
from .campaign_frames import frame_directory
from .config import OCRConfig
from .scout_review import GROUND_VETO, Evidence, ground_opening, require
from .single_round import PRICE
from .vision import ScreenshotRecognizer


def _placement(audit, frame, point, unit="electro_dragon"):
    tap = audit.take("tap")
    require(tap["scene"] == frame.scene and tap["frame"] == str(frame.screenshot_path)
            and tap["reason"] == "Place hybrid "+unit and tap["point"] == point)
    audit.pair("tap", [2*x for x in point])


def _consumption(audit, deploy, card, number, before, after):
    event = audit.take("hybrid_batch")
    index, old, new, positions = battle.BATCHES[number-1]
    points = [deploy["line"][i] for i in positions]
    require(battle.ROSTER[index][0] == card["unit_id"])
    action = dict(action="deploy_troop", unit_id=card["unit_id"], source="army",
                  before_frame=str(before.screenshot_path), after_frame=str(after.screenshot_path),
                  before_count=old, after_count=new, consumed=old-new, card_bbox=card["bbox"],
                  attempted_placements=old-new, issued_placements=old-new, points=points, issued_points=points)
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
    battle._confirm_card(session, frame, card, count, selected=count > 0)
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
    _through_flanks(audit, deploy, scout, zoom, edge)
    audit.tap("settlement", "return_home")
    require(not audit.controls)
    return audit.hashes


def _through_flanks(audit, deploy, scout, zoom, edge, *, continued=False):
    names = deploy["evidence"][deploy["evidence"].index(str(edge.screenshot_path)):]
    flanks = deploy["flank_observations"]
    cards = battle._roster(zoom)
    card = cards[0]
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    reader.battle_observer.remember(zoom)
    session = SimpleNamespace(recognizer=reader, client_version=reader.client_version, event=lambda *a, **k: None)
    selected = audit.take("selection_verified")
    require(selected["unit"] == card["unit_id"] == "electro_dragon" and selected["frame"] == names[0])
    battle._confirm_card(session, edge, card, 10, selected=True)
    if continued:
        for other in cards[1:]:
            battle._confirm_card(session, edge, other, other["count"])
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
    after = _active(audit, names[1], scout, edge, session, card, 9)
    _consumption(audit, deploy, card, 1, edge, after)
    before = _active(audit, names[2], scout, edge, session, card, 9)
    battle.validate_ground(battle.image_at(before.screenshot_path), [line[-1]])
    _placement(audit, before, line[-1])
    after = _active(audit, names[3], scout, edge, session, card, 8)
    _consumption(audit, deploy, card, 2, before, after)
    require(flanks and [row["frame"] for row in flanks] == names[4:4+len(flanks)])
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
    if continued:
        battle.validate_ground(image, line[1:-1])
        return session, shot, cards, iter(names[4+len(flanks):])
    _obscured(image, line[1:-1])


def _obscured(image, points):
    try:
        battle.validate_ground(image, points)
    except battle.ObscuredGrass:
        return
    require(False)


def support_sequence(root, run, metrics, views, controls):
    """Prove the spent batches and two vetoes on the next card. Never grant a pass."""
    audit = support_prefix(root, run, metrics, views, controls)
    audit.tap("settlement", "return_home")
    require(not audit.controls)
    return audit.hashes


def support_prefix(root, run, metrics, views, controls, *, deployed=False):
    """Verify only the attack prefix. The caller must check the remaining controls."""
    deploy = metrics["deployment"]
    spent = len(deploy["actions"])
    require((spent == 6 if deployed else spent in (4, 5))
            and deploy["verified"] is deployed and deploy["completed"] is deployed
            and (not deployed or battle._verified_observations(deploy))
            and "support_ground" not in deploy and "wizard_ground" not in deploy
            and battle._batch_receipts(deploy, battle.BATCHES[:spent]) and deploy["funnel"] == "timeout"
            and 0 <= deploy["decision_sec"] < deploy["decision_window_sec"] <= 25
            and deploy["first_input_remaining_sec"] > 1.5)
    audit, scout, zoom, edge = ground_opening(root, run, metrics, deepcopy(views), controls, deployed=deployed)
    session, before, cards, names = _through_flanks(audit, deploy, scout, zoom, edge, continued=True)
    history = []
    for number in range(3, spent+1 if deployed else spent+2):
        index, old, new, positions = battle.BATCHES[number-1]
        card = cards[index]
        points = [deploy["line"][i] for i in positions]
        if index:
            battle._confirm_card(session, before, card, old)
            audit.tap("battle", "Select hybrid "+card["unit_id"], frame=str(before.screenshot_path), card=card)
            before = _active(audit, next(names), scout, edge, session, card, old)
            selected = audit.take("selection_verified")
            require(selected["unit"] == card["unit_id"] and selected["frame"] == str(before.screenshot_path))
            if audit.controls[0]["kind"] == "hybrid_ground_reread":
                _obscured(battle.image_at(before.screenshot_path), points)
                reread = audit.take("hybrid_ground_reread")
                require(reread["batch"] == number and reread["frame"] == str(before.screenshot_path))
                first = before
                before = _active(audit, next(names), scout, edge, session, card, old)
                require(before.observations["battle"]["countdown_seconds"] <= first.observations["battle"]["countdown_seconds"])
                if number == spent+1:
                    _obscured(battle.image_at(before.screenshot_path), points)
                    require(next(names, None) is None)
                    if number == 5:
                        battle.verify_wizard_ground([history[-1], first, before], points,
                                                    deploy["direction"], boundary=edge)
                    else:
                        battle.verify_support_ground(history+[first, before], points, deploy["direction"], boundary=edge)
                    return audit
            battle.validate_ground(battle.image_at(before.screenshot_path), points)
        require(number <= spent)
        for point in points:
            _placement(audit, before, point, card["unit_id"])
        after = _active(audit, next(names), scout, edge, session, card, new)
        _consumption(audit, deploy, card, number, before, after)
        history = [before, after]
        before = after
    require(deployed and next(names, None) is None)
    return audit


def check_support(root, run, deploy, events):
    """Recompute both support exceptions before crediting a complete deployment."""
    for number, key in ((5, "wizard_ground"), (6, "support_ground")):
        _check_pair(root, run, deploy, events, number, key)


def _check_pair(root, run, deploy, events, number, key):
    marker = "hybrid_"+key+"_verified"
    witnesses = [e for e in events if e["kind"] == marker]
    proof = deploy.get(key)
    if not witnesses and proof is None:
        if any(e["kind"] == "hybrid_ground_reread" and e["batch"] == number for e in events):
            last = deploy["actions"][number-1]
            battle.validate_ground(battle.image_at(last["before_frame"]), last["issued_points"])
        return
    require(len(witnesses) == 1 and isinstance(proof, dict) and battle._verified_batches(deploy))
    previous, current = deploy["actions"][number-2:number]
    index, old, _, _ = battle.BATCHES[number-1]
    prior_index, prior_count, _, _ = battle.BATCHES[number-2]
    steps = deploy["evidence"]
    start = steps.index(previous["before_frame"])
    paths = steps[start:start+4]
    require(len(paths) == 4 and paths[:2] == [previous["before_frame"], previous["after_frame"]]
            and paths[-1] == current["before_frame"])
    views = [e for e in events if e["kind"] == "observation"]
    audit = Evidence(frame_directory(root/run), deepcopy(views), [])
    zoom = audit.scout(deploy["minimum_zoom"]["frame"])
    edge = audit.scout(deploy["actions"][0]["before_frame"])
    battle._same_opponent(zoom, edge)
    require(battle._motion(zoom, edge))
    if "boundary" in proof:
        options = battle.boundary_options(battle.image_at(edge.screenshot_path), edge.screenshot_path,
                                          deploy["advice"]["entry"], deploy.get("boundary_scan"))
        require(options.get(deploy["direction"]) == deploy["line"])
    cards = battle._roster(zoom)
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    reader.battle_observer.remember(zoom)
    session = SimpleNamespace(recognizer=reader, client_version=reader.client_version, event=lambda *a, **k: None)
    frames = [audit.snapshot(path, "battle") for path in paths]
    for f, slot, count in zip(frames, (prior_index, prior_index, index, index), (prior_count, 0, old, old)):
        hud = f.observations["battle"]
        if hud.get("countdown_seconds") is None or not .9 <= (hud.get("countdown_evidence") or {}).get("confidence", 0) <= 1:
            battle._verify_active_clock(session, f)
            clock = hud.get("countdown_evidence") or {}
            require(clock.get("source") == "active_clock_pair" and any(
                e["kind"] == "hybrid_timer_verified" and all(e.get(k) == v for k, v in clock.items()) for e in events))
        battle._same_opponent(zoom, f, active=True)
        battle._confirm_card(session, f, cards[slot], count, selected=count > 0)
    for f in frames[2:]:
        _obscured(battle.image_at(f.screenshot_path), current["issued_points"])
    if number == 5:
        expected = battle.verify_wizard_ground(frames[1:], current["issued_points"], deploy["direction"], boundary=edge)
    else:
        expected = battle.verify_support_ground(frames, current["issued_points"], deploy["direction"], boundary=edge)
    require(proof == expected and all(witnesses[0][k] == v for k, v in expected.items()))
    # Card and timer verification can enrich the replay copy. Locate the
    # original events by their unique frame keys, never by mutable value.
    positions = {e["frame"]: i for i, e in enumerate(events) if e["kind"] == "observation"}
    begin = positions[paths[0]]
    end = positions[current["after_frame"]]
    span = events[begin:end]
    require([e["frame"] for e in span if e["kind"] == "observation"] == paths
            and [(e["frame"], e["batch"]) for e in span if e["kind"] == "hybrid_ground_reread"] == [(paths[2], number)]
            and [e["kind"] for e in span if e["kind"] in {"input_returned", marker}]
            == ["input_returned"]*(prior_count+1)+[marker]+["input_returned"]*old
            and [(e["frame"], e["point"]) for e in span if e["kind"] == "tap"] ==
            [(paths[0], p) for p in previous["issued_points"]]+[(paths[1], cards[index]["point"])]
            +[(paths[3], p) for p in current["issued_points"]])
