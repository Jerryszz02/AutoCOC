"""Inspect offline losses after a verified interrupted settlement. No matchmaking."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import time

import cv2

from . import campaign_chest as chest, campaign_recovery as recovery, tool_campaign as campaign
from .campaign_recovery import _need
from .hybrid_acceptance import _save
from .hybrid_battle_map import image_at
from .hybrid_samples_capture import _check_home
from .scene import SceneSnapshot
from .single_round import inventory

IDLE, LATER, MENU, LOG = "defense-idle", "defense-later-idle", "defense-menu", "defense-log"
LOG_IDLE = "defense-log-idle"
SPECTATOR = "defense-spectator"
STAGES = (IDLE, LATER, MENU, LOG, LOG_IDLE, SPECTATOR)
RELOAD_ONLY = (LATER, LOG_IDLE, SPECTATOR)
REASONS = {IDLE: "Reload verified idle interruption over home", MENU: "Open battle menu for defense history",
           LATER: "Reload new idle interruption following independent village verification",
           LOG: "Open verified battle log scroll", LOG_IDLE: "Reload verified idle interruption over defense history",
           SPECTATOR: "Leave verified spectator settlement or its idle prompt"}
SCENES = {IDLE: "disconnected", LATER: "disconnected", MENU: "village", LOG: "search", LOG_IDLE: "disconnected"}


def events_for(directory, evidence, start):
    path = directory/"events.jsonl"
    _need(path.resolve() == path)
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    conn = events[0]
    _need(conn["kind"] == "session_connected" and conn["time"] > start
          and conn["transport"] == "mumu_native" and not conn["launch_requested"] and not conn["launch_issued"]
          and (conn["client_version"], conn["client_version_code"]) == ("19.32.21", 190032022)
          and [conn["logical_display_id"], str(conn["physical_display_id"])] == evidence["display"]
          and all(e["run"] == directory.name for e in events)
          and all(a["time"] <= b["time"] for a, b in zip(events, events[1:])))
    return events


def native(directory, view, index, label):
    path = directory/"frames"/f"{index:05}-{label}.png"
    obs = view["observations"]
    _need(view["kind"] == "observation" and view["frame_number"] == index and view["frame"] == str(path)
          and path.resolve() == path and obs["capture_method"] == "mumu_native"
          and obs["source_resolution"] == [2560, 1440] and not obs.get("repeated_pixels"))
    return SceneSnapshot(view["scene"], view["confidence"], path, obs)


def safe(frame):
    obs = frame.observations
    _need(.8 <= frame.confidence <= 1 and tuple(obs["source_resolution"]) == (2560, 1440)
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("account_in_use", "battle_reward", "battle_reward_claim",
                                                      "settlement", "star_bonus", "surrender_dialog",
                                                      "event_panel", "event_reward_track"))
          and not re.search(recovery.UNSAFE, "".join("".join(r["text"].split()) for r in obs["ocr"])))


def home(frame, reference, balances):
    safe(frame)
    _need(frame.scene == "village" and inventory(frame) == balances)
    _check_home(reference, frame.screenshot_path.read_bytes())
    attack, = [b for b in frame.observations["buttons"] if b["name"] == "attack"]
    x, y = attack["point"]
    _need(.93 <= attack["confidence"] <= 1 and 80 <= x <= 84 and 625 <= y <= 631)
    return [x, y]


def sample(folder, evidence, start, reference, *, recheck=None):
    """Bind both native captures and both independent ADB reads to the same account and inventory."""
    prefix = "recheck" if recheck else "home"
    path, = folder.glob(f"{prefix}-*/sample.json")
    data = campaign.read(path)
    directory = path.parent
    events = events_for(directory, evidence, start)
    pairs, balances = data["readings"], data["inventory"]
    if recheck:
        intent, log = recheck
        _need(data["related_intent"] == campaign.digest(intent) and data["related_events"] == campaign.digest(log)
              and balances == evidence["balances"])
    _need(re.fullmatch(prefix+"-[0-9a-f]{32}", directory.name)
          and directory.name == data["session"] and data["run"] == evidence["run"]
          and data["pending"] == evidence["pending"] and campaign.digest(directory/"events.jsonl") == data["events"]
          and len(events) == 3 and len(pairs) == 2 and balances["gems"] == evidence["initial"]["gems"]
          and all(0 <= balances[k] < evidence["result"]["balances"][k] for k in recovery.HUD)
          and pairs[0]["at"] < pairs[1]["at"] and pairs[0]["native"] != pairs[1]["native"]
          and pairs[0]["adb"] != pairs[1]["adb"])
    rec = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
    rec.client_version = "19.32.21"
    for i, pair in enumerate(pairs):
        frame = native(directory, events[i+1], i+1, "home")
        adb = directory/f"adb-{i}.png"
        _need(adb.resolve() == adb and campaign.digest(adb) == pair["adb"]
              and campaign.digest(frame.screenshot_path) == pair["native"]
              and events[i]["time"] <= datetime.fromisoformat(pair["at"]).timestamp() <= events[i+1]["time"])
        safe(frame)
        _need(frame.scene == "village" and frame.observations["village_type"] == "home"
              and frame.observations["resources"] == balances)
        for image in (adb, frame.screenshot_path):
            home(rec.recognize(image), reference, balances)
    if recheck:
        evidence["idle_recheck"] = campaign.digest(path)
    else:
        evidence.update(home=campaign.digest(path), balances=balances)
    return image_at(frame.screenshot_path), events[-1]["time"]


def match(image, template, boxes, *, dim=False):
    for x, y, r, b in boxes:
        old, now = template[y:b, x:r], image[y:b, x:r]
        if dim:
            _need(.375*old.mean() < now.mean() < .425*old.mean())
        _need(old.std() > 8 and cv2.matchTemplate(now, old, cv2.TM_CCOEFF_NORMED)[0, 0] >= .98)


def scroll(frame, balances, reference=None):
    """Require the regular battle menu, HUD and the distinct upper-left log button."""
    safe(frame)
    obs = frame.observations
    _need(frame.scene == "search" and obs["mode"] == "regular" and obs["search_cost_gold"] == recovery.PRICE
          and sorted(b["name"] for b in obs["buttons"]) == ["edit_army", "find_match_regular"]
          and all(b["point"][1] > 450 and b["confidence"] >= .9 for b in obs["buttons"]))
    for key, area in recovery.HUD.items():
        row = recovery._one([r for r in obs["ocr"] if recovery._box_in(r["bbox"], area)], "[0-9]{1,9}", area)
        _need(int("".join(row["text"].split())) == balances[key])
    image = image_at(frame.screenshot_path)
    paper = image[135:182, 80:120]
    _need(800 <= cv2.countNonZero(cv2.inRange(paper, (185, 190, 190), (255, 255, 255))) <= 1100)
    if reference is not None:
        # Avoid the status badge to the right of the parchment. Never use a match or revenge control.
        match(image, reference, ((8, 22, 495, 100), (44, 122, 114, 200), (80, 135, 113, 181)))
    return [108, 160]


def point(frame, stage, evidence, refs):
    if stage == SPECTATOR:
        from .spectator_review import exit_point
        return exit_point(frame, evidence, refs)
    _need(stage in STAGES and frame.scene == SCENES[stage])
    if stage == LOG_IDLE:
        from .defense_review import LOG_AREAS
        retry = recovery.reload_point(frame, log_dialog=refs["dialog"])
        image = image_at(frame.screenshot_path)
        match(image, refs["log"], LOG_AREAS, dim=True)
        match(image, refs["dialog"], ((315, 280, 453, 326), (315, 327, 670, 365), (315, 390, 450, 450)))
        return retry
    if stage in (IDLE, LATER):
        retry = recovery.reload_point(frame)
        image = image_at(frame.screenshot_path)
        match(image, refs["village"], ((120, 51, 240, 84), (1090, 17, 1225, 154), (1090, 164, 1225, 201),
                                       (44, 585, 121, 667)), dim=True)
        match(image, refs["dialog"], ((315, 280, 453, 326), (315, 327, 670, 365), (315, 390, 450, 450)))
        return retry
    if stage == MENU:
        return home(frame, refs["account"], evidence["balances"])
    return scroll(frame, evidence["balances"], refs["menu"])


def item(frame, stage, evidence, refs):
    return dict(sha256=campaign.digest(frame.screenshot_path), point=point(frame, stage, evidence, refs),
                captured=frame.observations["observed_at_monotonic"])


def pair(items):
    first, second = items
    _need(first["sha256"] != second["sha256"] and first["point"] == second["point"]
          and 0 < second["captured"]-first["captured"] < 15)
    return second["point"]


def verify(folder, name, evidence, refs, start):
    intent = folder/f"{name}-intent.json"
    ack = folder/f"{name}-returned.json"
    saved = campaign.read(intent)
    source = saved["evidence"]["recovery_source"]
    _need(re.fullmatch("[a-f0-9]{64}", source) and saved["evidence"] == dict(evidence, recovery_source=source)
          and re.fullmatch(name+"-[a-f0-9]{32}", saved["session"]))
    directory = folder/saved["session"]
    events = events_for(directory, evidence, start)
    _need([e["kind"] for e in events[1:]] == ["observation", "observation", "tap", "input_prepared",
                                              "input_returned"])
    frames = [native(directory, events[i], i, name) for i in (1, 2)]
    if name == MENU:
        # Re-run HOME on the originals so the template path is local to the reviewing checkout.
        rec = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
        rec.client_version = "19.32.21"
        for i, frame in enumerate(frames):
            safe(frame)
            fresh = rec.recognize(frame.screenshot_path)
            _need(frame.scene == fresh.scene and all(frame.observations[k] == fresh.observations[k]
                                                     for k in ("buttons", "resources", "village_type")))
            fresh.observations["observed_at_monotonic"] = frame.observations["observed_at_monotonic"]
            frames[i] = fresh
    items = [item(f, name, evidence, refs) for f in frames]
    target = pair(items)
    tap, prepared, result = events[-3:]
    _need(saved["frames"] == items and tap["frame"] == str(frames[1].screenshot_path)
          and tap["point"] == target and tap["scene"] == frames[0].scene == frames[1].scene
          and tap["reason"] == REASONS[name]
          and result["simulated"] is False and all(
              (e["input_id"], e["operation"], e["display"], e["point"]) ==
              (1, "tap", evidence["display"][0], [v*2 for v in target]) for e in (prepared, result)))
    if name == IDLE and not ack.exists() and not ack.is_symlink():
        # A reload can replace the process before follow-up capture. Never invent an ack.
        _need(not any(directory.glob("*.png")))
        refs["village"], ended = sample(folder, evidence, result["time"], refs["account"],
                                        recheck=(intent, directory/"events.jsonl"))
        return ended
    _need(campaign.read(ack) == returned(directory, intent, reload_only=name in RELOAD_ONLY))
    evidence[name] = campaign.digest(ack)
    return result["time"]


def history(folder, evidence, reference, stage, *, completed=False):
    _need(not completed or stage in (LOG_IDLE, SPECTATOR))
    start = chest.completed_result(folder, evidence, reference)
    account = campaign.reference_home().read_bytes()
    village, start = sample(folder, evidence, start, account)
    prior = campaign.read(folder/"idle-intent.json")
    views = [json.loads(line) for line in (folder.parent/evidence["run"]/"events.jsonl").read_bytes().splitlines()]
    menu = [e for e in views if e["kind"] == "observation" and e["scene"] == "search"]
    _need(len(menu) >= 2)
    baseline = image_at(Path(menu[0]["frame"]))
    for e in menu[:2]:
        scroll(SceneSnapshot(e["scene"], e["confidence"], Path(e["frame"]), e["observations"]),
               evidence["initial"], baseline)
    refs = dict(account=account, village=village, menu=baseline,
                dialog=image_at(folder/prior["session"]/"frames"/"00002-idle.png"))
    for name in STAGES:
        if name == LOG_IDLE and stage in (LOG_IDLE, SPECTATOR):
            from .defense_review import defense_log
            refs["log"], start = defense_log(folder, evidence, start)
        if name == stage == SPECTATOR:
            from .spectator_review import sample as spectator_sample
            start = spectator_sample(folder, evidence, refs, start)
        present = [(folder/f"{name}-{k}.json").exists() for k in ("intent", "returned")]
        if STAGES.index(name) >= STAGES.index(stage)+int(completed):
            _need(not any(present))
        elif name not in (IDLE, LATER) or any(present):
            _need(name != LATER or "idle_recheck" in evidence)
            start = verify(folder, name, evidence, refs, start)
    _need(stage != LATER or "idle_recheck" in evidence)
    refs["last_input"] = start
    return refs


class DefenseSession(recovery.ReconnectSession):
    def tap(self, snapshot, point, *, reason):
        scenes = ("disconnected", "settlement") if self.stage == SPECTATOR else (SCENES[self.stage],)
        _need(snapshot is self.last_snapshot and snapshot.scene in scenes
              and reason == REASONS[self.stage] and self.target == point)
        recovery.GameSession.tap(self, snapshot, point, reason=reason)


def returned(directory, intent, *, reload_only=False):
    after = []
    for i in range(0 if reload_only else 2):
        for method in ("native", "adb"):
            path = directory/f"{method}-{i}.png"
            _need(path.resolve() == path and path.is_file())
            after.append(campaign.digest(path))
    return dict(intent=campaign.digest(intent), events=campaign.digest(directory/"events.jsonl"), after=after)


def inspect(session, root, evidence, stage, refs):
    run = evidence["run"]
    folder = root/f"review-{run}"
    session.stage = stage
    items = []
    for _ in range(2):
        session.check_device()
        frame = session.observe(stage)
        session._validate_snapshot(frame)
        items.append(item(frame, stage, evidence, refs))
    target = pair(items)
    _need(recovery.pending(root, run) == evidence["pending"])
    path = folder/f"{stage}-intent.json"
    _save(path, dict(evidence=evidence, session=session.directory.name, frames=items))
    session.target = target.copy()
    session.tap(frame, target, reason=REASONS[stage])
    _need(session.action_count == 1 and not session._uncertain_input)
    # On an independently verified subsequent idle, stop at transport return.
    # A new connection must independently identify the home before any further input.
    for i in range(0 if stage in RELOAD_ONLY else 2):
        time.sleep(1)
        session.check_device()
        session.capture.capture_screenshot_artifact(session.directory/f"native-{i}.png")
        _, raw = session.reader.read()
        with (session.directory/f"adb-{i}.png").open("xb") as stream:
            stream.write(raw)
        session.check_device()
    _need(recovery.pending(root, run) == evidence["pending"])
    _save(folder/f"{stage}-returned.json", returned(session.directory, path, reload_only=stage in RELOAD_ONLY))
    return dict(stage=stage, run=run, inputs=1, requests=0, pending=True)
