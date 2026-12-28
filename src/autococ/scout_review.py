"""Replay scout-only attempts using the recorded controls and local images."""
from __future__ import annotations

import hashlib
from collections import deque
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from . import hybrid_battle as battle
from .battle import BattleTarget, score_target
from .battle_vision import selected_card_bbox
from .campaign_frames import frame_directory
from .combat import _candidate_changed, _unverified_scout_amount
from .config import BattleConfig, OCRConfig
from .hybrid_acceptance import Refused
from .images import read_frame
from .ocr import OCRText
from .prepared_battle import _remaining_seconds
from .routine_config import ResourceFilter
from .scene import SceneSnapshot
from .single_round import PRICE
from .vision import ScreenshotRecognizer

MISSING_CLOCK = "Current preparation countdown is unavailable"
NO_LINE = "No continuous hybrid sweep on a recommended flank"
SEARCH_LIMIT = "No eligible target within the search limit"
MODEL_SKIP = "Hybrid scout skipped by model"
HEADER_CHANGED = "Opponent changed"
AMOUNT_DISPUTE = "Unconfirmed scout resource reading"
GROUND_VETO = "Planned deployment ground no longer clear"
BAD_REPLY = "DeepSeek invalid response"
ZOOM_DEADLINE = "Session or task deadline exceeded"


def require(condition):
    if not condition:
        raise Refused("侦察序列、原始画面或动作回执不匹配")


class Evidence:
    def __init__(self, folder, views, controls):
        self.folder = folder
        self.views = {v["frame"]: v for v in views}
        require(len(views) == len(self.views))
        self.controls = deque(controls)
        self.last = 0
        self.input_id = 0
        self.hashes = []

    def take(self, kind):
        require(self.controls and self.controls[0]["kind"] == kind)
        item = self.controls.popleft()
        require(item["time"] >= self.last)
        self.last = item["time"]
        return item

    def pair(self, op, point=None):
        self.input_id += 1
        for kind in ("input_prepared", "input_returned"):
            e = self.take(kind)
            require((e["input_id"], e["operation"], e["point"]) == (self.input_id, op, point))
        require(e["simulated"] is False)

    def tap(self, scene, reason, *, frame=None, card=None):
        tap = self.take("tap")
        require(tap.get("frame") in self.views)
        view = self.views[tap["frame"]]
        require(tap["scene"] == view["scene"] == scene and view["time"] <= tap["time"])
        require(frame is None or frame == tap["frame"])
        if card is None:
            require(tap["reason"].split(":")[0] == "Recognized " + reason)
            buttons = [b for b in view["observations"]["buttons"] if b["name"] == reason]
            require(len(buttons) == 1 and buttons[0]["point"] == tap["point"])
        else:
            require(tap["reason"] == reason and tap["point"] == card["point"])
        self.pair("tap", [2*n for n in tap["point"]])

    def reserve(self, index):
        row = self.take("search_reserved")
        require((row["cost"], row["total"], row["remaining"]) == (PRICE, index*PRICE, 2-index))

    def finish(self, metrics):
        """Replay an optional verified exit and the real destination in input order."""
        if "early_exit" in metrics:
            from .campaign_exit import confirmation, deadline, exit_button

            proof = metrics["early_exit"]
            require(set(proof) == {"frame", "confirmation", "result", "scene"}
                    and metrics.get("deployment_error") and not metrics["deployment"].get("completed")
                    and not metrics.get("deployment_recovery_error"))
            for name, action in (("frame", "end_battle"), ("confirmation", "confirm")):
                path = proof[name]
                if name == "confirmation" and path is None:
                    continue
                view = self.views[path]
                frame = self._recorded(path, view["scene"])
                if name == "frame":
                    require(path.endswith(("-continuous-line-failure-check.png", "-trial-exit-active.png")))
                    button = exit_button(frame)
                else:
                    require(path.endswith("-trial-exit-result.png"))
                    button = confirmation(frame)
                tap = self.controls[0]
                require(tap["reason"] == f"Recognized {action}: {button['text']}"
                        and frame.observations["observed_at_monotonic"] <= view["monotonic"]
                        <= tap["monotonic"] <= self.controls[1]["monotonic"] < deadline(frame))
                self.tap(frame.scene, action, frame=path)
            dest = proof["result"]
            suffix = "-trial-exit-confirmed.png" if proof["confirmation"] else "-trial-exit-result.png"
            require(dest.endswith(suffix) and proof["scene"] in ("village", "settlement"))
            target = self._recorded(dest, proof["scene"])
            if target.scene == "village":
                from .single_round import inventory
                require(inventory(target) == metrics["resources_after"] and not self.controls)
                return
            require(metrics["settlement_reads"][0]["frame"] == dest)
        self.tap("settlement", "return_home")
        require(not self.controls)

    def _recorded(self, name, scene):
        view = self.views[name]
        path = Path(name)
        require(view["time"] >= self.last and view["scene"] == scene and .8 <= view["confidence"] <= 1)
        require(path.parent == self.folder and path.resolve() == path and path.is_file())
        self.last = view["time"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest not in self.hashes)
        self.hashes.append(digest)
        # Clock corroboration annotates its working frame. Keep the original
        # event unchanged so another replay must verify the same missing clock.
        snap = SceneSnapshot(view["scene"], view["confidence"], path, deepcopy(view["observations"]))
        require(not snap.observations.get("repeated_pixels"))
        return snap

    def snapshot(self, name, scene):
        snap = self._recorded(name, scene)
        battle._clear_view(snap)
        return snap

    def scout(self, name):
        snap = self.snapshot(name, "enemy_village")
        require(snap.observations["battle"]["phase"] == "scout")
        battle._roster(snap)
        return snap


def _check_clock(previous, scout, zoom):
    """Verify the same weak frame, leaving the original log intact."""
    def at(f):
        return f.observations["observed_at_monotonic"]

    frames = [previous, scout]+zoom
    require(zoom and all(at(a) < at(b) for a, b in zip(frames, frames[1:])))
    end = min(at(f)+_remaining_seconds(f) for f in frames[:-1])
    before = frames[-2]
    window = battle.Window(end, end-5, at(before), _remaining_seconds(before))
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    session = SimpleNamespace(recognizer=reader, client_version=reader.client_version, event=lambda *a, **k: None)
    shot = zoom[-1]
    require("countdown_seconds" not in shot.observations["battle"])
    battle._verify_scout_clock(session, shot, window)
    require(1 <= _remaining_seconds(shot) <= 30)
    return shot.observations["battle"]["countdown_evidence"]


def _paired_read(audit, first, scout, frames):
    """A late clock receipt must independently replay against this exact frame."""
    if not audit.controls or audit.controls[0]["kind"] != "hybrid_scout_clock_verified":
        return
    proof = audit.take("hybrid_scout_clock_verified")
    require(proof["frame"] == str(frames[-1].screenshot_path))
    checked = _check_clock(first, scout, frames)
    require(proof["seconds"] == _remaining_seconds(frames[-1]) and proof["scores"] == checked["scores"])


def _expired_switch(audit, metrics, veto, first, scout, zoom, edge):
    """Verify a missed five-second reserve using the original monotonic timeline."""
    import math

    frames = [first, scout, *zoom]
    if frames[-1] is not edge:
        frames.append(edge)
    times = [f.observations["observed_at_monotonic"] for f in frames]
    seconds = [_remaining_seconds(f) for f in frames]
    require(all(math.isfinite(t) for t in times) and all(a < b for a, b in zip(times, times[1:])))
    require(all(1 <= t <= 30 for t in seconds) and all(a >= b for a, b in zip(seconds, seconds[1:])))
    end = min(at+sec for at, sec in zip(times, seconds))
    require(end == metrics["deployment"]["expires"] and times[-1] <= veto["monotonic"] < end)
    next_frames = [p for p in audit.views if Path(p).name.endswith("-hybrid-retry-check.png")]
    reason = metrics["preflight_retry_error"]
    if reason == "Cannot safely replace this hybrid preview":
        require(not next_frames and veto["monotonic"]+5 >= end)
        return
    require(reason in (MISSING_CLOCK, "Insufficient preview time to search again") and len(next_frames) == 1)
    retry = audit.scout(next_frames[0])
    battle._same_opponent(scout, retry)
    require(battle._motion(edge, retry))
    captured = retry.observations["observed_at_monotonic"]
    finished = audit.views[next_frames[0]]["monotonic"]
    require(veto["monotonic"] <= captured <= finished)
    if reason == MISSING_CLOCK:
        require(not any(k in retry.observations["battle"] for k in ("countdown_seconds", "countdown_evidence")))
    if end > finished+5:
        require(reason == MISSING_CLOCK and veto.get("reason") == MODEL_SKIP
                and "skipped" not in veto and len(zoom) == 1)
        follow, = [n for n in audit.views if Path(n).name.endswith("-continuous-line-failure-check.png")]
        later = audit.scout(follow)
        battle._same_opponent(scout, later)
        at = later.observations["observed_at_monotonic"]
        require(battle._motion(retry, later) and finished <= at < end
                and 5 < _remaining_seconds(later) <= seconds[-1]
                and abs(at+_remaining_seconds(later)-end) <= 2)


def _review_flanks(options, rejected, final):
    """Only a valid line on a recommended flank would contradict this veto."""
    recorded = "recommended" in rejected or "detected" in rejected
    if not recorded and final is None:
        # Legacy non-final candidates did not record their advice. Never infer
        # it from the other opponent or credit a veto if a line was available.
        require(not options)
        return
    recommended = rejected.get("recommended")
    detected = rejected.get("detected")
    if final is not None:
        prior = (final.get("advice") or {}).get("entry")
        found = final.get("boundary_candidates")
        require(rejected.get("boundary_scan") == final.get("boundary_scan"))
        require(not recorded or (recommended == prior and detected == found))
        recommended, detected = prior, found
    require(type(recommended) is list and 1 <= len(recommended) <= 2
            and all(side in ("A", "B") for side in recommended) and len(set(recommended)) == len(recommended))
    require(detected == list(options))
    require(not any(side in options and battle._valid_line(side, options[side]) for side in recommended))


def _check_skip(rejected, deployment, legacy):
    require("recommended" not in rejected and "detected" not in rejected)
    if legacy:
        # Earlier builds raised before recording the validated skip. Only the
        # proven missing-clock failure may use the separate historical trace.
        require("skipped" not in rejected and "decision_sec" not in rejected
                and not any(k in deployment for k in ("advice", "decision_sec", "zoom_probes", "minimum_zoom")))
        return
    require(rejected.get("skipped") is True
            and 0 <= rejected["decision_sec"] < rejected["decision_window_sec"] <= 25)
    if deployment is not None:
        require(deployment["advice"] == dict(entry=[], reason="skip", threat=[])
                and all(deployment[k] == rejected[k] for k in ("decision_sec", "decision_window_sec"))
                and not any(k in deployment for k in ("direction", "line", "boundary_candidates")))


def _skipped_view(audit, first, scout, names):
    """A validated skip may arrive before a pinch or during its observation."""
    before, zoom = scout, []
    converged = False
    for name in names[2:]:
        if not converged:
            require(len(zoom) < 4)
            audit.pair("zoom_out")
        shot = audit.scout(name)
        battle._same_opponent(scout, shot)
        zoom.append(shot)
        _paired_read(audit, first, scout, zoom)
        stable = battle._motion(before, shot, zoom=not converged)
        before = shot
        if converged:
            require(stable)
        elif audit.controls and audit.controls[0]["kind"] == "zoom_observed":
            observed = audit.take("zoom_observed")
            require(observed["frame"] == name and observed["converged"] is stable)
            if stable:
                minimum = audit.take("line_minimum_zoom")
                require(minimum["frame"] == name and minimum["verified"] is True
                        and minimum["gesture_count"] == len(zoom))
                converged = True
        else:
            require(name == names[-1])
    return before, zoom


def _retry_frame(audit, first, scout, previous, frames):
    missing = None
    if audit.controls and audit.controls[0]["kind"] == "hybrid_switch_reread":
        missing = audit.scout(audit.controls[0]["frame"])
        require(not any(k in missing.observations["battle"] for k in ("countdown_seconds", "countdown_evidence")))
        battle._same_opponent(scout, missing)
        require(battle._motion(previous, missing))
        reread = audit.take("hybrid_switch_reread")
    require(len(audit.controls) >= 2 and audit.controls[1]["kind"] == "tap")
    retry = audit.scout(audit.controls[1]["frame"])
    battle._same_opponent(scout, retry)
    require(battle._motion(previous, retry) and _remaining_seconds(retry) > 5)
    if missing is not None:
        end = min(f.observations["observed_at_monotonic"] + _remaining_seconds(f) for f in [first, scout, *frames])
        captured = retry.observations["observed_at_monotonic"]
        require(battle._motion(missing, retry) and missing.observations["observed_at_monotonic"] < captured
                and reread["monotonic"]+8 < end and abs(captured + _remaining_seconds(retry)-end) <= 2
                and audit.controls[0]["monotonic"]+5 < min(end, captured + _remaining_seconds(retry)))
    return retry


def _dark_prefix(reader, weak, confirmed, scout, rejected):
    """Corroborate an unused four-digit row with trailing punctuation in the binary view only."""
    raw = weak.observations["resource_evidence"]["dark_elixir"]
    original = raw["original"]
    value = confirmed.observations["resources"]["dark_elixir"]
    digits = str(value)
    box = tuple(original["bbox"])
    l, t, r, b = box
    require(type(value) is int and 1000 <= value <= 9999
            and weak.observations["resources"]["dark_elixir"] is None
            and raw["source"] == rejected["source"] == "unverified_scout_amount"
            and original["source"] == rejected["original"]["source"] == "adjacent_row"
            and original["text"] == rejected["original"]["text"] == digits
            and .98 <= original["confidence"] == rejected["original"]["confidence"] <= 1
            and box == tuple(rejected["original"]["bbox"])
            and 60 <= l <= 66 and 168 <= t <= 173 and 120 <= r <= 144 and 194 <= b <= 200)
    frames = (weak, confirmed, scout)
    require(len({f.screenshot_path for f in frames}) == 3
            and _remaining_seconds(weak) > _remaining_seconds(confirmed) > _remaining_seconds(scout) > 0
            and tuple(rejected["resource_icon"]["bbox_at_1280x720"]) == (35, 170, 58, 195)
            and .9 <= rejected["resource_icon"]["confidence"] <= 1)
    mask, reads = None, []
    for frame in frames:
        info = frame.observations
        proof = info["resource_evidence"]["dark_elixir"]
        icon = proof["resource_icon"]
        require(icon["bbox_at_1280x720"] == [35, 170, 58, 195] and .9 <= icon["confidence"] <= 1
                and info["resource_source"] == "enemy_available")
        image = read_frame(frame.screenshot_path)
        require(image is not None and image.shape == (1440, 2560, 3))
        patch = image[2*t:2*b, 2*l:2*r]
        ink = (patch.min(axis=2) > 195).astype("uint8") * 255
        if frame is weak:
            # Never strip a character to form a number. Verify the defect, then require
            # two fixed, tighter crops to independently read all four intact glyphs.
            colour, binary = [reader.provider.recognize_line_image(x) for x in (patch, ink)]
            require(len(colour) == len(binary) == 1 and colour[0].text == digits
                    and binary[0].text in (digits+".", digits+",")
                    and all(.98 <= row.confidence <= 1 for row in (colour[0], binary[0])))
            mask = ink
            insets = (1, 2)
        else:
            require(proof["source"] == "native_scout_amount" and proof["text"] == digits
                    and tuple(proof["original"]["bbox"]) == box and proof["original"]["text"] == digits
                    and info["resources"]["dark_elixir"] == value and not _unverified_scout_amount(frame)
                    and len(proof["native_reads"]) == 2
                    and all(row["digits"] == digits and .98 <= row["confidence"] <= 1 for row in proof["native_reads"])
                    and (mask != ink).sum() <= 20)
            insets = (0,)
        for n in insets:
            result = reader._confirm_scout_amount(image, (l+n, t+n, r-n, b-n),
                                                  OCRText(digits, original["confidence"], box))
            require(result is not None and result[0].text == digits and len(result[1]) == 2
                    and all(row["digits"] == digits and .98 <= row["confidence"] <= 1 for row in result[1]))
            if frame is weak:
                reads.extend(result[1])
    return value, dict(source="reviewed_dark_prefix", original=original, native_reads=reads)


def _check_amount(weak, confirmed, *, later=None):
    """Re-read a rejected resource locally. Do not substitute it in the original observation."""
    from .terrain import measure_cloud_cover

    info = weak.observations
    require(_unverified_scout_amount(weak) and not _unverified_scout_amount(confirmed)
            and info.get("resource_source") == confirmed.observations.get("resource_source") == "enemy_available"
            and info.get("source_resolution") == [2560, 1440] and info.get("baseline_resolution") == [1280, 720]
            and not measure_cloud_cover(weak.screenshot_path)["obscured"])
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    texts = [OCRText(item["text"], item["confidence"], tuple(item["bbox"])) for item in info["ocr"]]
    amounts, evidence = reader._enemy_resources(weak.screenshot_path, texts, (2560, 1440), scout=True)
    for key in ("gold", "elixir", "dark_elixir"):
        if key == "dark_elixir" and later is not None and amounts[key] is None:
            amounts[key], evidence[key] = _dark_prefix(reader, weak, confirmed, later, evidence[key])
            continue
        require(type(amounts[key]) is int and amounts[key] >= 0
                and amounts[key] == confirmed.observations["resources"][key])
        old = info["resource_evidence"][key]
        if old["source"] == "unverified_scout_amount":
            row = evidence[key]
            require(info["resources"].get(key) is None and row["source"] == "native_scout_amount"
                    and row["confidence"] >= .98 and row["original"]["text"] == old["original"]["text"])
            if old["original"]["source"] == "full_ocr":
                reads = row["native_reads"]
                require(key == "gold" and row["original"]["source"] == "full_ocr"
                        and list(row["original"]["bbox"]) == list(old["original"]["bbox"])
                        and row["original"]["confidence"] == old["original"]["confidence"]
                        and len(reads) == 10 and all(x["confidence"] >= .98 for x in reads[2:])
                        and [x["crop"] for x in reads[2:]] == ["group"]*6+["glyphs"]*2)
            else:
                require(old["original"]["source"] == "line_with_suffix" and len(row["native_reads"]) == 4)
        else:
            require(info["resources"][key] == amounts[key])
    fresh = SceneSnapshot(weak.scene, weak.confidence, weak.screenshot_path,
                          dict(info, resources=amounts, resource_evidence=evidence))
    battle._same_opponent(confirmed, fresh)
    return fresh


def _amount_prefix(audit):
    frames = []
    while audit.controls and audit.controls[0]["kind"] == "scout_amount_reread":
        marker = audit.controls[0]
        require(len(frames) < 2 and marker["attempt"] == len(frames)+1)
        frames.append(audit.scout(marker["frame"]))
        audit.take("scout_amount_reread")
    return frames


def _discarded_zoom(audit, deploy, frames, probes):
    """Reject a model result during a pinch, before a boundary or card action."""
    require(deploy.get("zoom_probes", []) == probes
            and not any(k in deploy for k in ("line", "direction", "boundary_candidates", "advice", "decision_sec")))
    follow = [p for p in audit.views if Path(p).name.endswith("-continuous-line-failure-check.png")]
    require(len(follow) == 1)
    later = audit.scout(follow[0])
    battle._same_opponent(frames[1], later)
    require(battle._motion(frames[-1], later))
    snapshots = frames+[later]
    captured = [f.observations["observed_at_monotonic"] for f in snapshots]
    remaining = [_remaining_seconds(f) for f in snapshots]
    ends = [t+seconds for t, seconds in zip(captured, remaining)]
    require(min(ends[:-1]) == deploy["expires"] and all(abs(end-deploy["expires"]) <= 2 for end in ends)
            and all(a < b for a, b in zip(captured, captured[1:]))
            and all(a > b for a, b in zip(remaining, remaining[1:])) and 30 >= remaining[0] > remaining[-1] > 0)


def _late_zoom(audit, deploy, frames, probes, minimum):
    """The last zoom exhausted the five-second reserve before any card tap."""
    require(deploy["zoom_probes"] == probes and deploy["minimum_zoom"] == dict(
        frame=str(frames[-1].screenshot_path), gesture_count=len(probes), verified=True)
        and not any(k in deploy for k in ("boundary_candidates", "boundary_scan", "line", "direction", "retryable"))
        and not deploy["actions"] and deploy["completed"] is False and deploy["verified"] is False
        and deploy["advice"]["entry"] and set(deploy["advice"]["entry"]) <= {"A", "B"}
        and 0 <= deploy["request_sec"] <= deploy["decision_sec"] < deploy["decision_window_sec"] <= 25)
    follow = [name for name in audit.views if Path(name).name.endswith("-continuous-line-failure-check.png")]
    require(len(follow) == 1)
    later = audit.scout(follow[0])
    battle._same_opponent(frames[1], later)
    require(battle._motion(frames[-1], later))
    captured = [f.observations["observed_at_monotonic"] for f in frames+[later]]
    remaining = [_remaining_seconds(f) for f in frames+[later]]
    ends = [t+sec for t, sec in zip(captured, remaining)]
    end = min(ends[:-1])
    done = audit.views[str(frames[-1].screenshot_path)]["monotonic"]
    require(deploy["expires"] == end and all(abs(t-end) <= 2 for t in ends)
            and all(a < b for a, b in zip(captured, captured[1:]))
            and all(a > b for a, b in zip(remaining, remaining[1:])) and 30 >= remaining[0] > remaining[-1] > 0
            and captured[-2] < end-5 <= done <= minimum["monotonic"] <= captured[-1] < end)


def filtered_first(metrics):
    """Only the final opponent was eligible for inference on this two-search path."""
    searches = metrics.get("searches", [])
    return (len(searches) == 2 and metrics.get("deployment_error") in (BAD_REPLY, NO_LINE, MODEL_SKIP)
            and searches[0].get("decision", {}).get("should_attack") is False)


def check_filtered_events(metrics, events):
    """Both decisions must follow the corresponding ready frame, before any more input."""
    positions = [i for i, e in enumerate(events) if e["kind"] == "battle_candidate"]
    last = metrics["deployment_error"] == SEARCH_LIMIT
    require((filtered_first(metrics) or last) and metrics["search_count"] == len(metrics["searches"]) == 2
            and len(positions) == 2 and 2 <= positions[0] < positions[1] < len(events)-1)
    for number, (index, search) in enumerate(zip(positions, metrics["searches"]), 1):
        view, ready, candidate = events[index-2:index+1]
        require(view["kind"] == "observation" and ready["kind"] == "scout_camera_readiness"
                and ready["ready"] is True and search["candidate"] == number
                and view["frame_number"] == ready["frame_number"] == candidate["frame_number"]
                and view["frame"] == ready["frame"] == candidate["frame"] == search["frame"]
                and ready["battle_id"] == candidate["battle_id"] == metrics["battle_id"]
                and all(candidate[k] == search[k] for k in ("candidate", "search_cost_gold", "decision")))
        if last:
            require(index >= 4 and events[index-4]["kind"] == "observation"
                    and events[index-3]["kind"] == "scout_camera_readiness"
                    and events[index-3]["ready"] is False and events[index-3]["previous_frame"] is None
                    and events[index-4]["frame"] == events[index-3]["frame"] == ready["previous_frame"]
                    and events[index-3]["battle_id"] == metrics["battle_id"])
    if last:
        require(events[positions[0]+1]["kind"] == "input_prepared"
                and events[positions[0]+1]["operation"] == "zoom_out"
                and events[positions[1]+1]["kind"] == "observation"
                and Path(events[positions[1]+1]["frame"]).name.endswith("-continuous-line-failure-check.png"))
    else:
        require(events[positions[0]+1]["kind"] == "search_reserved")


def _screened(search, frame, index, *, last=False):
    """Recompute the campaign's fixed screen from this opponent's observed amounts."""
    obs = frame.observations
    require(obs.get("resource_source") == "enemy_available" and not _unverified_scout_amount(frame))
    values = [obs["resources"].get(key) for key in ("gold", "elixir", "dark_elixir")]
    missing_gold = last and index == 2
    require((not missing_gold or values[0] is None)
            and all(type(v) is int and v >= 0 for v in values[int(missing_gold):]))
    config = BattleConfig(max_searches=2, resource_filter=ResourceFilter(min_total=300000))
    decision = asdict(score_target(BattleTarget(*values), config, searches=index))
    decision["reasons"] = list(decision["reasons"])
    require(search["decision"] == decision and search["decision"]["should_attack"] is (index == (1 if last else 2))
            and search["decision"]["can_search_next"] is (index == 1 and not last)
            and search["frame"] == str(frame.screenshot_path))


def _split_gold_return(audit, retry, search, deployment):
    """Reproduce the missing amount before independently corroborating the rejected opponent."""
    require("preflight_rejection" not in search
            and deployment == dict(attempted_placements=0, issued_placements=0, deployed_units=0,
                                   offensive_actions=0, verified=False, completed=False, evidence=[search["frame"]])
            and deployment["verified"] is deployment["completed"] is False
            and all(type(deployment[k]) is int for k in ("attempted_placements", "issued_placements",
                                                         "deployed_units", "offensive_actions")))
    frames = list(audit.views)
    index = frames.index(search["frame"])
    require(0 < index < len(frames)-1 and frames[index-1].endswith("-battle-candidate.png")
            and frames[index+1].endswith("-continuous-line-failure-check.png"))
    first, scout, after = [audit.scout(n) for n in frames[index-1:index+2]]
    _screened(search, scout, 2, last=True)
    require(30 >= _remaining_seconds(first) > _remaining_seconds(scout) > _remaining_seconds(after) > 0
            and battle._motion(first, scout) and battle._motion(scout, after))
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    for frame in (first, scout, after):
        info = frame.observations
        require(info["resources"]["gold"] is None and "gold" not in info["resource_evidence"]
                and info["resource_source"] == "enemy_available" and not _unverified_scout_amount(frame)
                and info["source_resolution"] == [2560, 1440] and info["baseline_resolution"] == [1280, 720]
                and _candidate_changed(retry, frame))
        texts = [OCRText(t["text"], t["confidence"], tuple(t["bbox"])) for t in info["ocr"]]
        values, proof = reader._enemy_resources(frame.screenshot_path, texts, (2560, 1440), scout=True)
        row = proof.get("gold", {})
        require(type(values["gold"]) is int and 100000 <= values["gold"] <= 999999
                and row.get("source") == "native_scout_amount" and len(row["fragments"]) == 2
                and len(row["group_reads"]) == 4 and len(row["native_reads"]) == 2
                and values == dict(info["resources"], gold=values["gold"]))
        # Evidence.snapshot made a copy. Never replace the original decision.
        info["resources"] = values
    battle._same_opponent(scout, first)
    battle._same_opponent(scout, after)


def scout_sequence(root, run, metrics, views, controls):
    """Consume every control once, including any resource-only switch before inference."""
    return _sequence(root, run, metrics, views, controls, opening=False)


def ground_opening(root, run, metrics, views, controls, *, deployed=False):
    """Leave the remaining receipts to the ground reviewer after the last selection."""
    if deployed:
        require("deployment_error" not in metrics and metrics["deployment"]["completed"] is True
                and metrics["deployment"]["verified"] is True and battle._verified_batches(metrics["deployment"]))
    else:
        require(metrics["deployment_error"] == GROUND_VETO)
    return _sequence(root, run, metrics, views, controls, opening=True)


def _sequence(root, run, metrics, views, controls, *, opening):
    searches = metrics["searches"]
    deployment = metrics["deployment"]
    error = metrics.get("deployment_error")
    clock = error == MISSING_CLOCK
    heading = error == HEADER_CHANGED
    disputed = error == AMOUNT_DISPUTE
    invalid = error == BAD_REPLY
    late = error == ZOOM_DEADLINE
    screened_last = error == SEARCH_LIMIT
    if screened_last:
        require(not opening and len(searches) == 2 and "selected_target" not in metrics
                and metrics["next_search_cost_unconfirmed"] is False)
    terminal = clock or heading or disputed or opening or invalid or late or screened_last
    expired = not terminal and len(searches) == 1
    require((terminal or error in {NO_LINE, MODEL_SKIP})
            and len(searches) in (1, 2))
    require(bool(metrics.get("preflight_retry_error")) == expired)
    filtered = int(filtered_first(metrics))
    require(len(metrics["preflight_rejections"]) == len(searches)-int(terminal)-filtered)
    audit = Evidence(frame_directory(root/run), views, controls)
    audit.tap("village", "attack")
    audit.tap("search", "find_match_regular")
    audit.reserve(1)
    audit.tap("training", "attack")
    retry = None
    for i, search in enumerate(searches, 1):
        failed_timer = i == len(searches) and clock
        failed_amount = i == len(searches) and disputed
        failed_heading = i == len(searches) and heading
        failed_reply = i == len(searches) and invalid
        failed_zoom = i == len(searches) and late
        unfinished = failed_timer or failed_amount or failed_reply
        rejected = search.get("preflight_rejection")
        skipped = (rejected or {}).get("reason") == MODEL_SKIP
        require(search["candidate"] == i and search["search_cost_gold"] == PRICE)
        attacking = opening and i == len(searches)
        if screened_last and i == 2:
            _split_gold_return(audit, retry, search, deployment)
            continue
        if filtered and i == 1:
            require("preflight_rejection" not in search)
            retry = audit.scout(search["frame"])
            _screened(search, retry, 1)
            require(0 < _remaining_seconds(retry) <= 30)
            audit.reserve(2)
            audit.tap("enemy_village", "next", frame=search["frame"])
            continue
        if attacking:
            require(not rejected and not deployment.get("retryable"))
            names = deployment["evidence"][:3+len(deployment["zoom_probes"])]
        elif failed_zoom:
            require(not rejected and len(searches) == 1)
            names = deployment["evidence"]
        elif failed_heading:
            require(not rejected and not deployment.get("retryable") and "boundary_candidates" not in deployment
                    and "line" not in deployment and "direction" not in deployment)
            names = deployment["evidence"]
        elif unfinished:
            require(not rejected and "minimum_zoom" not in deployment and not deployment.get("retryable"))
            names = deployment["evidence"]
        else:
            require(rejected == metrics["preflight_rejections"][i-1-filtered] and rejected["reason"] in (MODEL_SKIP, NO_LINE)
                    and rejected["candidate"] == i and rejected["search_cost_gold"] == PRICE
                    and rejected["frame"] == search["frame"] and rejected["phase"] == "hybrid_scout")
            if i == len(searches):
                require(rejected["reason"] == metrics["deployment_error"])
            names = rejected["evidence"]
        zoom_names = names[2:] if unfinished or failed_zoom else names[2:-1]
        require((skipped or 1 <= len(zoom_names) <= 4) and names[1] == search["frame"])
        prefix = _amount_prefix(audit)
        first, scout = [audit.scout(n) for n in names[:2]]
        for weak, after in zip(prefix, prefix[1:]+[first]):
            dark = weak.observations.get("resource_evidence", {}).get("dark_elixir", {})
            if (len(prefix) == 1 and not opening and metrics["deployment_error"] == NO_LINE
                    and dark.get("source") == "unverified_scout_amount"):
                _check_amount(weak, first, later=scout)
            else:
                _check_amount(weak, first)
            require(_remaining_seconds(weak) > _remaining_seconds(after) and battle._motion(weak, after))
        battle._same_opponent(scout, first)
        require(_remaining_seconds(first) > _remaining_seconds(scout) and battle._motion(first, scout, zoom=True))
        if screened_last:
            require(rejected["reason"] == NO_LINE and rejected.get("recommended")
                    and rejected.get("boundary_scan") == battle.BOUNDARY_SCAN)
            _screened(search, scout, 1, last=True)
        if retry is not None:
            require(_candidate_changed(retry, scout))
        if filtered:
            require(_candidate_changed(retry, first) and metrics["selected_target"] == search["decision"]["target"])
            _screened(search, scout, 2)
        if skipped:
            legacy = expired and metrics["preflight_retry_error"] == MISSING_CLOCK and "skipped" not in rejected
            _check_skip(rejected, deployment if i == len(searches) else None, legacy)
            before, zoom = _skipped_view(audit, first, scout, names)
            veto = audit.take("battle_preflight_rejected")
            require(all(veto[k] == v for k, v in rejected.items())
                    and all((k in veto) == (k in rejected) for k in ("skipped", "decision_sec", "decision_window_sec")))
            if i < len(searches):
                retry = _retry_frame(audit, first, scout, before, zoom)
                audit.reserve(i+1)
                audit.tap("enemy_village", "next")
            else:
                require(deployment["retryable"] is True and deployment["evidence"] == names)
                if expired:
                    _expired_switch(audit, metrics, veto, first, scout, zoom, before)
            continue
        before, zoom, probes = scout, [], []
        for j, name in enumerate(zoom_names, 1):
            audit.pair("zoom_out")
            shot = audit.scout(name)
            if failed_amount and j == len(zoom_names):
                require(deployment.get("zoom_probes", []) == probes
                        and not any(k in deployment for k in ("line", "direction", "boundary_candidates")))
                recovered = _check_amount(shot, scout)
                battle._motion(before, recovered, zoom=True)
                _paired_read(audit, first, scout, zoom+[shot])
                follow = [p for p in audit.views if Path(p).name.endswith("-continuous-line-failure-check.png")]
                require(len(follow) == 1)
                later = audit.scout(follow[0])
                if _unverified_scout_amount(later):
                    for view in (shot, later):
                        row = view.observations["resource_evidence"]["gold"]
                        require(row["source"] == "unverified_scout_amount" and row["original"]["source"] == "full_ocr")
                    later = _check_amount(later, scout)
                battle._same_opponent(scout, later)
                require(battle._motion(shot, later)
                        and _remaining_seconds(before) > _remaining_seconds(shot) > _remaining_seconds(later))
                break
            zoom.append(shot)
            battle._same_opponent(scout, shot)
            stable = battle._motion(before, shot, zoom=True)
            before = shot
            if failed_timer and j == len(zoom_names):
                require(deployment.get("zoom_probes", []) == probes)
                _check_clock(first, scout, zoom)
                break
            _paired_read(audit, first, scout, zoom)
            if failed_reply and j == len(zoom_names):
                _discarded_zoom(audit, deployment, [first, scout, *zoom], probes)
                break
            observed = audit.take("zoom_observed")
            require(observed["frame"] == name and observed["converged"] is stable
                    and stable == (j == len(zoom_names)))
            probes.append(dict(frame=name, converged=stable))
        if unfinished:
            continue
        minimum = audit.take("line_minimum_zoom")
        require(minimum["frame"] == zoom_names[-1] and minimum["gesture_count"] == len(zoom_names)
                and minimum["verified"] is True)
        if failed_zoom:
            _late_zoom(audit, deployment, [first, scout, *zoom], probes, minimum)
            continue
        card = battle._roster(before)[0]
        audit.tap("enemy_village", "Reveal hybrid troop boundary", frame=zoom_names[-1], card=card)
        edge = audit.scout(names[-1])
        _paired_read(audit, first, scout, zoom+[edge])
        battle._same_opponent(scout, edge)
        require(battle._motion(before, edge) and selected_card_bbox(edge.screenshot_path, card["bbox"]) is not None)
        if attacking:
            require(deployment["zoom_probes"] == probes and deployment["minimum_zoom"] == dict(
                frame=zoom_names[-1], gesture_count=len(zoom_names), verified=True))
            return audit, scout, before, edge
        if failed_heading:
            from .combat import _candidate_identity
            # The post-selection comparison already succeeded above. Ensure
            # this was really a disputed heading, not an unrelated refusal.
            resources, initial = _candidate_identity(scout)
            current, changed = _candidate_identity(edge)
            require(initial and changed and initial != changed and resources == current
                    and all(type(value) is int and value >= 0 for value in current)
                    and deployment["minimum_zoom"] == dict(frame=zoom_names[-1], verified=True,
                                                           gesture_count=len(zoom_names))
                    and deployment["zoom_probes"] == probes)
            continue
        require("boundary_scan" not in rejected or rejected["boundary_scan"] == battle.BOUNDARY_SCAN)
        options = battle.boundary_options(battle.image_at(edge.screenshot_path), edge.screenshot_path,
                                          rejected.get("recommended"), rejected.get("boundary_scan"))
        _review_flanks(options, rejected, deployment if i == len(searches) else None)
        veto = audit.take("battle_preflight_rejected")
        require(all(k in veto and veto[k] == v for k, v in rejected.items()))
        require(all((k in veto) == (k in rejected) for k in ("recommended", "detected", "boundary_scan")))
        if i < len(searches):
            retry = _retry_frame(audit, first, scout, before, zoom+[edge])
            audit.reserve(i+1)
            audit.tap("enemy_village", "next")
        else:
            require(deployment["retryable"] is True and deployment["evidence"] == names)
            if expired:
                _expired_switch(audit, metrics, veto, first, scout, zoom, edge)
    require(not opening)
    audit.finish(metrics)
    return audit.hashes
