"""Current-client chest observations scoped to the interrupted campaign only."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

from . import battle_rewards as rewards, campaign_recovery as recovery, tool_campaign as campaign
from .campaign_recovery import _need
from .hybrid_acceptance import _save
from .hybrid_battle_map import image_at
from .scene import SceneSnapshot
from .vision import ScreenshotRecognizer

STAGES = tuple(f"chest-{n}" for n in range(4, 0, -1))
RELOAD = "Reload verified idle interruption over settlement"
STRIKE = "Strike verified free battle chest"


def chest(frame):
    """Reject all offers, transitions, extra controls and uncalibrated rarities."""
    obs = frame.observations
    rows = obs["ocr"]
    _need(frame.scene == "unknown" and not obs["buttons"]
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement")))
    return closed_proof(frame.screenshot_path, rows)


def closed_proof(path, rows):
    _need(len(rows) in (2, 3))
    if len(rows) == 3:
        # This passive label appears after a delay. It never supplies the input point.
        recovery._one(rows, "跳过", (1150, 620, 1230, 685))
    recovery._one(rows, "点击！", (550, 120, 750, 240))
    label = recovery._one(rows, "普通|稀有", (575, 490, 690, 565))
    rarity = "ordinary" if "".join(label["text"].split()) == "普通" else "rare"
    image = image_at(path)
    backdrop = rewards._score(image, "battle_chest_background", rewards._BACKGROUND_ROI)
    score = rewards._score(image, "battle_chest_"+rarity, rewards._CHEST_ROI)
    hammers = rewards._hammers(image)
    _need(backdrop >= .99 and score >= .98 and hammers and 1 <= hammers[0] <= 4
          and (rarity == "ordinary" or hammers[0] < 4))
    button = rewards._button("strike_battle_chest", "已验证免费宝箱", (600, 345, 680, 435), min(score, backdrop))
    return dict(button=button, rarity=rarity, remaining=hammers[0], fractions=hammers[1],
                background=backdrop, score=score, sha256=campaign.digest(path))


class ChestRecognizer(ScreenshotRecognizer):
    def recognize(self, path, **options):
        _need(self.client_version == "19.32.21")
        frame = super().recognize(path, **options)
        proof = chest(frame)
        return SceneSnapshot("battle_reward", proof["button"]["confidence"], frame.screenshot_path,
                             dict(frame.observations, buttons=[proof["button"]], battle_reward=proof))


class ChestSession(recovery.ReconnectSession):
    def tap(self, snapshot, point, *, reason):
        proof = snapshot.observations["battle_reward"]
        _need(snapshot is self.last_snapshot and snapshot.scene == "battle_reward" and reason == STRIKE
              and proof["sha256"] == campaign.digest(snapshot.screenshot_path)
              and point == proof["button"]["point"] == [640, 390] and proof["remaining"] == self.remaining)
        recovery.GameSession.tap(self, snapshot, point, reason=reason)


def verify_input(folder, stage, evidence):
    """Re-read each unique intent, its two source frames and the exact native input pair."""
    path = folder/f"{stage}-intent.json"
    intent = campaign.read(path)
    _need(re.fullmatch(stage+r"-[a-f0-9]{32}", intent["session"]) and intent["evidence"] == evidence)
    directory = folder/intent["session"]
    log = directory/"events.jsonl"
    _need(log.resolve() == log and campaign.read(folder/f"{stage}-returned.json") ==
          dict(intent=campaign.digest(path), events=campaign.digest(log)))
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    _need([e["kind"] for e in events] == ["session_connected", "observation", "observation",
                                         "tap", "input_prepared", "input_returned"]
          and all(e["run"] == directory.name for e in events)
          and all(a["time"] <= b["time"] for a, b in zip(events, events[1:])))
    conn, first, second, tap, prepared, returned = events
    _need([conn["logical_display_id"], str(conn["physical_display_id"])] == evidence["display"]
          and conn["transport"] == "mumu_native" and conn["client_version"] == "19.32.21"
          and conn["client_version_code"] == 190032022 and not conn["launch_requested"] and not conn["launch_issued"])
    frames = intent["frames"]
    _need(len(frames) == 2 and frames[0]["sha256"] != frames[1]["sha256"]
          and 0 < frames[1]["captured"]-frames[0]["captured"] < 15)
    point = frames[1]["point"]
    scene = "disconnected" if stage == "idle" else "battle_reward"
    for number, (item, event) in enumerate(zip(frames, (first, second)), 1):
        image = directory/"frames"/f"{number:05}-{stage}.png"
        obs = event["observations"]
        _need(image.resolve() == image and event["frame"] == str(image) and event["scene"] == scene
              and event["frame_number"] == number and obs["capture_method"] == "mumu_native"
              and not obs.get("repeated_pixels") and obs["source_resolution"] == [2560, 1440]
              and obs["observed_at_monotonic"] == item["captured"] and campaign.digest(image) == item["sha256"]
              and item["point"] == point and len(obs["buttons"]) == 1 and obs["buttons"][0]["point"] == point)
        if stage == "idle":
            _need(obs["buttons"][0]["name"] == "retry" and 315 <= point[0] <= 460 and 390 <= point[1] <= 450)
        else:
            proof = obs["battle_reward"]
            _need(proof["remaining"] == int(stage[-1]) and proof["rarity"] == item["rarity"]
                  and proof["sha256"] == item["sha256"] and proof["button"] == obs["buttons"][0]
                  and proof["button"]["name"] == "strike_battle_chest" and point == [640, 390])
    _need(tap["frame"] == second["frame"] and tap["scene"] == scene and tap["point"] == point
          and tap["reason"] == (RELOAD if stage == "idle" else STRIKE) and returned["simulated"] is False
          and all((e["input_id"], e["operation"], e["display"], e["point"]) ==
                  (1, "tap", evidence["display"][0], [v*2 for v in point]) for e in (prepared, returned)))
    return events, frames


def previous(folder, evidence, stage, reference):
    """Only the next observed hammer count may be armed, never replay a previous input."""
    intent = campaign.read(folder/"idle-intent.json")
    source = intent["evidence"]["recovery_source"]
    _need(re.fullmatch("[0-9a-f]{64}", source))
    original = dict(evidence, recovery_source=source)
    events, frames = verify_input(folder, "idle", original)
    for event, item in zip(events[1:3], frames):
        frame = SceneSnapshot(event["scene"], event["confidence"], Path(event["frame"]), event["observations"])
        _need(recovery.idle_point(frame, evidence["result"], reference) == item["point"])
    prior = "ordinary"
    for name in STAGES[:STAGES.index(stage)]:
        data = campaign.read(folder/f"{name}-intent.json")["evidence"]
        _need(re.fullmatch("[0-9a-f]{64}", data["recovery_source"])
              and data == dict(evidence, recovery_source=data["recovery_source"]))
        events, frames = verify_input(folder, name, data)
        for event, item in zip(events[1:3], frames):
            obs = event["observations"]
            _need(closed_proof(Path(event["frame"]), obs["ocr"]) == obs["battle_reward"]
                  and item["rarity"] == frames[0]["rarity"]
                  and (prior == "ordinary" or item["rarity"] == prior))
        prior = frames[0]["rarity"]
    for name in STAGES[STAGES.index(stage):]:
        _need(not any((folder/f"{name}-{suffix}.json").exists() for suffix in ("intent", "returned")))
    return prior


def strike(session, root, evidence, stage, prior):
    run = evidence["run"]
    folder = root/f"review-{run}"
    session.remaining = int(stage[-1])
    session.recognizer = ChestRecognizer(session.config.ocr)
    session.recognizer.client_version = session.client_version
    frames = []
    for _ in range(2):
        session.check_device()
        frame = session.observe(stage)
        session._validate_snapshot(frame)
        proof = frame.observations["battle_reward"]
        _need(proof["remaining"] == session.remaining and (prior == "ordinary" or proof["rarity"] == prior))
        frames.append(dict(sha256=proof["sha256"], point=proof["button"]["point"], rarity=proof["rarity"],
                           captured=frame.observations["observed_at_monotonic"]))
    _need(frames[0]["sha256"] != frames[1]["sha256"] and frames[0]["rarity"] == frames[1]["rarity"]
          and 0 < frames[1]["captured"]-frames[0]["captured"] < 15
          and recovery.pending(root, run) == evidence["pending"])
    path = folder/f"{stage}-intent.json"
    _save(path, dict(evidence=evidence, session=session.directory.name, frames=frames))
    session.tap(frame, frames[1]["point"], reason=STRIKE)
    _need(session.action_count == 1 and not session._uncertain_input and recovery.pending(root, run) == evidence["pending"])
    _save(folder/f"{stage}-returned.json", dict(intent=campaign.digest(path), events=campaign.digest(session.events_path)))
    # Preserve the result before a short-lived reward banner disappears. Observation only.
    for i in range(2):
        time.sleep(.8)
        session.check_device()
        target = session.directory/f"after-{i}.png"
        session.capture.capture_screenshot_artifact(target)
        session.check_device()
    return dict(stage=stage, run=run, inputs=1, pending=True)
