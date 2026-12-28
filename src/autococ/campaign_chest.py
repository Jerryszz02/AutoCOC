"""Current-client chest observations scoped to the interrupted campaign only."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

import cv2

from . import battle_rewards as rewards, campaign_recovery as recovery, tool_campaign as campaign
from .campaign_recovery import _need
from .hybrid_acceptance import _save
from .hybrid_battle_map import image_at
from .scene import SceneSnapshot
from .vision import ScreenshotRecognizer

STAGES = tuple(f"chest-{n}" for n in range(4, 0, -1))
RELOAD = "Reload verified idle interruption over settlement"
STRIKE = "Strike verified free battle chest"
CONTINUE = "Continue verified free ore result"
POTION = "research_potion"
CONTINUE_POTION = "Continue verified free research potion result"
RESULT = "chest-continue"
MAX_VIEWS = 8


def chest(frame, *, allow_fade=False):
    """Reject all offers, transitions, extra controls and uncalibrated rarities."""
    obs = frame.observations
    rows = obs["ocr"]
    _need(frame.scene == "unknown" and not obs["buttons"]
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement")))
    return closed_proof(frame.screenshot_path, rows, allow_fade=allow_fade)


def closed_proof(path, rows, *, allow_fade=False):
    # The "tap" animation disappears periodically. Only a paired live
    # observation with both strong template matches may use the faded phase.
    queue_size = None
    if allow_fade:
        badges = [r for r in rows if rewards._box_in(r.get("bbox"), (21, 639, 51, 677))]
        if badges:
            _need(len(badges) == 1 and badges[0]["text"] in ("1", "2", "3")
                  and badges[0]["confidence"] >= .98)
            badge = image_at(path)[614:647, 19:53]
            _need(420 <= (badge.min(axis=2) > 100).sum() <= 540
                  and 100 <= (badge.min(axis=2) > 140).sum() <= 190)
            queue_size = int(badges[0]["text"])
            rows = [r for r in rows if r not in badges]
    faded = allow_fade and not any("点击" in row["text"] for row in rows)
    _need(len(rows) in ((1, 2) if faded else (2, 3)))
    if len(rows) == (2 if faded else 3):
        # This passive label appears after a delay. It never supplies the input point.
        recovery._one(rows, "跳过", (1150, 620, 1230, 685))
    if not faded:
        recovery._one(rows, "点击！", (550, 120, 750, 240))
    label = recovery._one(rows, "普通|稀有", (575, 490, 690, 565))
    rarity = "ordinary" if "".join(label["text"].split()) == "普通" else "rare"
    image = image_at(path)
    backdrop = rewards._score(image, "battle_chest_background", rewards._BACKGROUND_ROI)
    score = rewards._score(image, "battle_chest_"+rarity, rewards._CHEST_ROI)
    hammers = rewards._hammers(image)
    _need(backdrop >= .99 and score >= (.99 if faded else .98) and hammers and 1 <= hammers[0] <= 4
          and (rarity == "ordinary" or hammers[0] < 4))
    button = rewards._button("strike_battle_chest", "已验证免费宝箱", (600, 345, 680, 435), min(score, backdrop))
    result = dict(button=button, rarity=rarity, remaining=hammers[0], fractions=hammers[1],
                  background=backdrop, score=score, sha256=campaign.digest(path))
    if queue_size is not None:
        result["queue_size"] = queue_size
    return result


def _rising(image, rarity):
    """Measure a short upward bounce only. Never return a target or adjust the strike."""
    template = cv2.imread(str(rewards._TEMPLATES/f"battle_chest_{rarity}_18_647_2.png"))
    if template is None or template.shape[:2] != (230, 240):
        return False
    x, y, right, bottom = rewards._CHEST_ROI
    patch = image[y-24:bottom, x-2:right+2]
    _, peak, _, (_, top) = cv2.minMaxLoc(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED))
    return .68 <= peak <= 1 and 0 < top <= 16


def _expanded(image, rarity):
    """Check center and scale during the downward part of a bounce, for waiting only."""
    template = cv2.imread(str(rewards._TEMPLATES/f"battle_chest_{rarity}_18_647_2.png"))
    if template is None or template.shape[:2] != (230, 240):
        return False
    area = image[240:530, 490:790]
    for scale in (1.04, 1.08):
        enlarged = cv2.resize(template, None, fx=scale, fy=scale)
        _, peak, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, enlarged, cv2.TM_CCOEFF_NORMED))
        if (.68 <= peak <= 1 and abs(x+enlarged.shape[1]/2-150) <= 4
                and 142 <= y+enlarged.shape[0]/2 <= 155):
            return True
    return False


def animation(frame):
    """A bouncing chest or flashing prompt can only authorize another observation."""
    obs = frame.observations
    rows = obs["ocr"]
    _need(frame.scene == "unknown" and not obs["buttons"] and 1 <= len(rows) <= 3
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement")))
    labels = ["".join(r["text"].split()) for r in rows]
    if "跳过" in labels:
        recovery._one(rows, "跳过", (1150, 620, 1230, 685))
    if "点击！" in labels:
        recovery._one(rows, "点击！", (550, 120, 750, 240))
    # OCR can outline the tall right-hand trim as two weak digits while
    # the chest expands. Never accept this on a stationary or actionable view.
    trim = [r for r in rows if re.fullmatch("[0-9]{2}", "".join(r["text"].split()))
            and .5 <= r["confidence"] < .8 and rewards._box_in(r["bbox"], (690, 265, 780, 420))
            and r["bbox"][3]-r["bbox"][1] >= 90]
    _need(len(trim) <= 1 and len(labels) == 1+int("跳过" in labels)+int("点击！" in labels)+len(trim))
    label = recovery._one(rows, "普通|稀有", (575, 490, 690, 565))
    rarity = "ordinary" if "".join(label["text"].split()) == "普通" else "rare"
    image = image_at(frame.screenshot_path)
    hammers = rewards._hammers(image)
    score = rewards._score(image, "battle_chest_"+rarity, rewards._CHEST_ROI)
    if trim:
        _need("点击！" not in labels and score < .6 and _expanded(image, rarity))
    _need(rewards._score(image, "battle_chest_background", rewards._BACKGROUND_ROI) >= .99
          and hammers and 1 <= hammers[0] <= 4 and (rarity == "ordinary" or hammers[0] < 4)
          and ("点击！" not in labels or score < .98)
          and (score >= .6 or score >= .35 and (trim or _rising(image, rarity) or _expanded(image, rarity))))
    return dict(rarity=rarity, remaining=hammers[0], sha256=campaign.digest(frame.screenshot_path))


class ChestRecognizer(ScreenshotRecognizer):
    def recognize(self, path, **options):
        _need(self.client_version == "19.32.21")
        frame = super().recognize(path, **options)
        try:
            proof = chest(frame)
        except recovery.Refused:
            frame.observations["chest_animation"] = animation(frame)
            return frame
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
    views = events[1:-3]
    reload = stage in ("idle", "chest-idle")
    _need(2 <= len(views) <= (2 if reload or stage == RESULT else MAX_VIEWS)
          and [e["kind"] for e in events] == ["session_connected", *(["observation"]*len(views)),
                                             "tap", "input_prepared", "input_returned"]
          and all(e["run"] == directory.name for e in events)
          and all(a["time"] <= b["time"] for a, b in zip(events, events[1:])))
    conn = events[0]
    first, second, tap, prepared, returned = events[-5:]
    _need([conn["logical_display_id"], str(conn["physical_display_id"])] == evidence["display"]
          and conn["transport"] == "mumu_native" and conn["client_version"] == "19.32.21"
          and conn["client_version_code"] == 190032022 and not conn["launch_requested"] and not conn["launch_issued"])
    frames = intent["frames"]
    _need(len(frames) == 2 and frames[0]["sha256"] != frames[1]["sha256"]
          and 0 < frames[1]["captured"]-frames[0]["captured"] < 15)
    point = frames[1]["point"]
    scene = "disconnected" if reload else "battle_reward"
    for number, event in enumerate(views, 1):
        image = directory/"frames"/f"{number:05}-{stage}.png"
        obs = event["observations"]
        _need(image.resolve() == image and event["frame"] == str(image)
              and event["frame_number"] == number and obs["capture_method"] == "mumu_native"
              and not obs.get("repeated_pixels") and obs["source_resolution"] == [2560, 1440])
        if number <= len(views)-2:
            if event["scene"] == "unknown":
                prior = animation(SceneSnapshot(event["scene"], event["confidence"], image, obs))
                _need(prior == obs["chest_animation"])
            else:
                prior = closed_proof(image, obs["ocr"])
                _need(event["scene"] == scene and prior == obs["battle_reward"])
            _need(prior["remaining"] == int(stage[-1]) and prior["rarity"] == frames[0]["rarity"])
            continue
        item = frames[number-len(views)+1]
        _need(event["scene"] == scene and obs["observed_at_monotonic"] == item["captured"]
              and campaign.digest(image) == item["sha256"]
              and item["point"] == point and len(obs["buttons"]) == 1 and obs["buttons"][0]["point"] == point)
        if reload:
            _need(obs["buttons"][0]["name"] == "retry" and 315 <= point[0] <= 460 and 390 <= point[1] <= 450)
        elif stage == RESULT:
            _need(obs["buttons"][0]["name"] == "continue_battle_reward" and point == [650, 634]
                  and obs["battle_reward"]["sha256"] == item["sha256"])
        else:
            proof = obs["battle_reward"]
            _need(proof["remaining"] == int(stage[-1]) and proof["rarity"] == item["rarity"]
                  and proof["sha256"] == item["sha256"] and proof["button"] == obs["buttons"][0]
                  and proof["button"]["name"] == "strike_battle_chest" and point == [640, 390])
    reason = CONTINUE_POTION if evidence.get("prize", {}).get("item") == POTION else CONTINUE
    _need(tap["frame"] == second["frame"] and tap["scene"] == scene and tap["point"] == point
          and tap["reason"] == (RELOAD if reload else reason if stage == RESULT else STRIKE)
          and returned["simulated"] is False
          and all((e["input_id"], e["operation"], e["display"], e["point"]) ==
                  (1, "tap", evidence["display"][0], [v*2 for v in point]) for e in (prepared, returned)))
    return events, frames


def _unstruck(folder, evidence, started, *, before_reload):
    """A full current chest seen before interruption, without even an input intent."""
    sources = []
    for directory in folder.glob("chest-4-*"):
        if not directory.is_dir():
            continue
        log = directory/"events.jsonl"
        _need(log.resolve() == log)
        events = [json.loads(line) for line in log.read_bytes().splitlines()]
        if before_reload:
            _need(all(e["kind"] in ("session_connected", "observation") for e in events))
        if [e["kind"] for e in events] != ["session_connected", "observation"]:
            continue
        if not before_reload and campaign.digest(log) != campaign.read(
                folder/"chest-idle-intent.json")["evidence"]["unstruck_events"]:
            continue
        conn, view = events
        obs = view["observations"]
        image = directory/"frames"/"00001-chest-4.png"
        _need(re.fullmatch("chest-4-[0-9a-f]{32}", directory.name) and image.resolve() == image
              and conn["run"] == view["run"] == directory.name and started < conn["time"] <= view["time"]
              and [conn["logical_display_id"], str(conn["physical_display_id"])] == evidence["display"]
              and conn["transport"] == "mumu_native" and conn["client_version"] == "19.32.21"
              and conn["client_version_code"] == 190032022 and view["frame"] == str(image)
              and view["scene"] == "battle_reward" and obs["capture_method"] == "mumu_native"
              and obs["battle_reward"] == closed_proof(image, obs["ocr"])
              and obs["battle_reward"]["remaining"] == 4 and obs["battle_reward"]["rarity"] == "ordinary")
        sources.append((image, log))
    _need(len(sources) == 1)
    return sources[0]


def chest_idle_point(frame, reference):
    point = recovery.reload_point(frame)
    chest_image, dialog = reference
    rows = frame.observations["ocr"]
    _need(len(rows) in (5, 6))
    recovery._one(rows, "普通", (575, 490, 690, 565))
    recovery._one(rows, "跳过", (1150, 620, 1230, 685))
    if len(rows) == 6:
        recovery._one(rows, "点击！", (550, 120, 750, 240))
    image = image_at(frame.screenshot_path)
    for x, y, right, bottom in ((0, 0, 255, 715), (500, 485, 780, 565), (510, 570, 770, 635), (1100, 600, 1275, 705)):
        old, now = chest_image[y:bottom, x:right], image[y:bottom, x:right]
        _need(.38*old.mean() < now.mean() < .42*old.mean()
              and cv2.matchTemplate(now, old, cv2.TM_CCOEFF_NORMED)[0, 0] >= .99)
    for x, y, right, bottom in ((313, 279, 460, 327), (315, 327, 670, 365), (315, 390, 450, 450)):
        old, now = dialog[y:bottom, x:right], image[y:bottom, x:right]
        _need(cv2.matchTemplate(now, old, cv2.TM_CCOEFF_NORMED)[0, 0] >= .99)
    hammers = rewards._hammers(cv2.convertScaleAbs(image, alpha=2.5))
    _need(hammers and hammers[0] == 4)
    return point


def previous(folder, evidence, stage, reference, *, completed=False):
    """Only the next observed hammer count may be armed, never replay a previous input."""
    _need(not completed or stage == RESULT)
    intent = campaign.read(folder/"idle-intent.json")
    source = intent["evidence"]["recovery_source"]
    _need(re.fullmatch("[0-9a-f]{64}", source))
    original = dict(evidence, recovery_source=source)
    events, frames = verify_input(folder, "idle", original)
    for event, item in zip(events[1:3], frames):
        frame = SceneSnapshot(event["scene"], event["confidence"], Path(event["frame"]), event["observations"])
        _need(recovery.idle_point(frame, evidence["result"], reference) == item["point"])
    second = folder/"chest-idle-intent.json"
    ack = folder/"chest-idle-returned.json"
    if stage == "chest-idle" or second.exists() or ack.exists():
        image, log = _unstruck(folder, evidence, events[-1]["time"], before_reload=stage == "chest-idle")
        pair = image_at(image), image_at(Path(events[2]["frame"]))
        bound = dict(evidence, unstruck=campaign.digest(image), unstruck_events=campaign.digest(log))
        if stage == "chest-idle":
            _need(not second.exists() and not ack.exists() and not any(
                (folder/f"{name}-{suffix}.json").exists() for name in STAGES for suffix in ("intent", "returned")))
            evidence.update(bound)
            return pair
        source = campaign.read(second)["evidence"]["recovery_source"]
        _need(re.fullmatch("[0-9a-f]{64}", source))
        events, frames = verify_input(folder, "chest-idle", dict(bound, recovery_source=source))
        for event, item in zip(events[1:3], frames):
            frame = SceneSnapshot(event["scene"], event["confidence"], Path(event["frame"]), event["observations"])
            _need(chest_idle_point(frame, pair) == item["point"])
    prior = "ordinary"
    steps = (*STAGES, RESULT)
    for name in steps[:steps.index(stage)]:
        data = campaign.read(folder/f"{name}-intent.json")["evidence"]
        _need(re.fullmatch("[0-9a-f]{64}", data["recovery_source"])
              and data == dict(evidence, recovery_source=data["recovery_source"]))
        events, frames = verify_input(folder, name, data)
        for event, item in zip(events[-5:-3], frames):
            obs = event["observations"]
            _need(closed_proof(Path(event["frame"]), obs["ocr"]) == obs["battle_reward"]
                  and item["rarity"] == frames[0]["rarity"]
                  and (prior == "ordinary" or item["rarity"] == prior))
        prior = frames[0]["rarity"]
    for name in steps[steps.index(stage)+int(completed):]:
        _need(not any((folder/f"{name}-{suffix}.json").exists() for suffix in ("intent", "returned")))
    if stage == RESULT:
        _need(prior == "rare")
        return result_reference(folder, evidence)
    return prior


def completed_result(folder, evidence, reference):
    """Replay the original recovery and verify the two result frames independently."""
    prize = previous(folder, evidence, RESULT, reference, completed=True)
    source = campaign.read(folder/f"{RESULT}-intent.json")["evidence"]["recovery_source"]
    _need(re.fullmatch("[0-9a-f]{64}", source))
    events, frames = verify_input(folder, RESULT, dict(evidence, recovery_source=source))
    rec = ResultRecognizer(recovery.OCRConfig(max_side_len=1280))
    rec.client_version = "19.32.21"
    rec.reference = prize
    for view, item in zip(events[1:3], frames):
        proof = rec.recognize(Path(view["frame"])).observations["battle_reward"]
        _need(proof == view["observations"]["battle_reward"] and item["sha256"] == proof["sha256"])
    return events[-1]["time"]


def _result_surface(frame):
    obs = frame.observations
    rows = obs["ocr"]
    _need(frame.scene == "unknown" and not obs["buttons"] and len(rows) in (3, 4)
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement")))
    if len(rows) == 4:
        # The same delayed chest footer can appear after the item reveal.
        # Its position and label are checked but it is never an input target.
        recovery._one(rows, "跳过", (1150, 620, 1230, 685))
    label = recovery._one(rows, "继续", (610, 610, 690, 655))
    _need(label["confidence"] >= .99)
    image = image_at(frame.screenshot_path)
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (30, 100, 100), (78, 255, 255))
    areas = [row for row in cv2.connectedComponentsWithStats(mask)[2][1:] if row[4] > 3500]
    _need(len(areas) == 1)
    x, y, w, h, area = areas[0]
    _need(557 <= x <= 561 and 603 <= y <= 608 and 180 <= w <= 185 and 56 <= h <= 60 and 9500 <= area <= 10200)
    shape = max(rewards._score(image, "battle_chest_continue", (555, top, 745, top+65))
                for top in range(600, 605))
    _need(shape >= .90)
    return image, rewards._button("continue_battle_reward", "继续", (610, 612, 690, 656), label["confidence"])


def _ore_result(frame, reference=None):
    """Classify the observed ore result only. The item is separate from battle loot."""
    image, button = _result_surface(frame)
    rows = frame.observations["ocr"]
    title = recovery._one(rows, "璀璨矿石", (580, 180, 715, 250))
    amount = recovery._one(rows, "[1-9][0-9]?", (600, 450, 700, 530))
    quantity = int("".join(amount["text"].split()))
    _need(all(r["confidence"] >= .99 for r in (title, amount)))
    if reference is not None:
        original, expected = reference
        _need(quantity == expected)
        for x, y, right, bottom, threshold in ((555, 603, 745, 668, .97), (512, 250, 770, 470, .95),
                                              (580, 457, 720, 519, .95)):
            scores = cv2.matchTemplate(image[y-3:bottom+3, x-3:right+3], original[y:bottom, x:right],
                                       cv2.TM_CCOEFF_NORMED)
            _need(cv2.minMaxLoc(scores)[1] >= threshold)
    return dict(item="glowy", amount=quantity, inventory_verified=False, sha256=campaign.digest(frame.screenshot_path),
                button=button)


def _potion_result(frame, reference=None):
    """The blue information icon can read as a digit. It is never a quantity or a target."""
    image, button = _result_surface(frame)
    rows = frame.observations["ocr"]
    title = recovery._one(rows, "研究药水", (580, 180, 715, 250))
    info = [r for r in rows if rewards._box_in(r["bbox"], (703, 282, 740, 330))]
    _need(.99 <= title["confidence"] <= 1 and len(info) == 1
          and re.fullmatch("[1iI!l丨！]", info[0]["text"].strip()) and .8 <= info[0]["confidence"] <= 1)
    icon = image[292:317, 710:735]
    blue = cv2.inRange(cv2.cvtColor(icon, cv2.COLOR_BGR2HSV), (91, 110, 120), (128, 255, 255))
    components = [tuple(row) for row in cv2.connectedComponentsWithStats(blue)[2][1:] if row[4] > 10]
    strokes = sorted(tuple(row) for row in cv2.connectedComponentsWithStats(
        (icon.min(axis=2) > 200).astype("uint8"))[2][1:] if row[4] >= 4)
    _need(len(components) == 1 and components[0][:4] == (0, 0, 25, 25) and 455 <= components[0][4] <= 480
          and len(strokes) == 2 and strokes[0][:4] == (10, 4, 5, 5) and strokes[1][:4] == (10, 11, 5, 9)
          and 18 <= strokes[0][4] <= 24 and 38 <= strokes[1][4] <= 45)
    bottle = cv2.cvtColor(image[282:438, 568:734], cv2.COLOR_BGR2HSV)
    _need(3600 <= cv2.countNonZero(cv2.inRange(bottle, (15, 111, 111), (29, 255, 255))) <= 4500
          and 3050 <= cv2.countNonZero(cv2.inRange(bottle, (150, 111, 111), (164, 255, 255))) <= 3700)
    if reference is not None:
        original, expected = reference
        _need(expected == POTION)
        for x, y, right, bottom, threshold in ((555, 603, 745, 668, .99), (560, 275, 709, 460, .95),
                                              (700, 280, 743, 329, .97), (475, 170, 810, 255, .95)):
            scores = cv2.matchTemplate(image[y-3:bottom+3, x-3:right+3], original[y:bottom, x:right],
                                       cv2.TM_CCOEFF_NORMED)
            _need(cv2.minMaxLoc(scores)[1] >= threshold)
    return dict(item=POTION, amount=None, inventory_verified=False, sha256=campaign.digest(frame.screenshot_path),
                button=button)


def result_reference(folder, evidence):
    intent = campaign.read(folder/"chest-1-intent.json")
    path = folder/intent["session"]/"after-1.png"
    _need(path.resolve() == path and path.is_file() and intent["evidence"]["run"] == evidence["run"])
    reader = ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    frame = reader.recognize(path)
    if (evidence.get("deployments") == 17 and any(r["text"].strip() == "研究药水" for r in frame.observations["ocr"])):
        item = _potion_result(frame)
    else:
        item = _ore_result(frame)
    evidence["prize"] = item
    return image_at(path), POTION if item["item"] == POTION else item["amount"]


class ResultRecognizer(ScreenshotRecognizer):
    def recognize(self, path, **options):
        _need(self.client_version == "19.32.21")
        frame = super().recognize(path, **options)
        check = _potion_result if self.reference[1] == POTION else _ore_result
        proof = check(frame, self.reference)
        return SceneSnapshot("battle_reward", proof["button"]["confidence"], frame.screenshot_path,
                             dict(frame.observations, buttons=[proof["button"]], battle_reward=proof))


class ResultSession(recovery.ReconnectSession):
    def tap(self, snapshot, point, *, reason):
        proof = snapshot.observations["battle_reward"]
        expected = self.recognizer.reference[1]
        _need(snapshot is self.last_snapshot and snapshot.scene == "battle_reward"
              and proof["sha256"] == campaign.digest(snapshot.screenshot_path)
              and point == proof["button"]["point"] == [650, 634]
              and ((expected == POTION and proof["item"] == POTION and proof["amount"] is None
                    and reason == CONTINUE_POTION)
                   or (type(expected) is int and proof["item"] == "glowy" and proof["amount"] == expected
                       and reason == CONTINUE)))
        recovery.GameSession.tap(self, snapshot, point, reason=reason)


def continue_result(session, root, evidence, reference):
    run = evidence["run"]
    folder = root/f"review-{run}"
    session.recognizer = ResultRecognizer(session.config.ocr)
    session.recognizer.client_version = session.client_version
    session.recognizer.reference = reference
    frames = []
    for _ in range(2):
        session.check_device()
        frame = session.observe(RESULT)
        session._validate_snapshot(frame)
        proof = frame.observations["battle_reward"]
        frames.append(dict(sha256=proof["sha256"], point=proof["button"]["point"],
                           captured=frame.observations["observed_at_monotonic"]))
    _need(frames[0]["sha256"] != frames[1]["sha256"] and 0 < frames[1]["captured"]-frames[0]["captured"] < 15
          and recovery.pending(root, run) == evidence["pending"])
    path = folder/f"{RESULT}-intent.json"
    _save(path, dict(evidence=evidence, session=session.directory.name, frames=frames))
    session.tap(frame, frames[1]["point"], reason=CONTINUE_POTION if reference[1] == POTION else CONTINUE)
    _need(session.action_count == 1 and not session._uncertain_input and recovery.pending(root, run) == evidence["pending"])
    _save(folder/f"{RESULT}-returned.json", dict(intent=campaign.digest(path), events=campaign.digest(session.events_path)))
    for i in range(2):
        time.sleep(1)
        session.check_device()
        session.capture.capture_screenshot_artifact(session.directory/f"after-{i}.png")
        session.check_device()
    return dict(stage=RESULT, run=run, inputs=1, pending=True)


def strike(session, root, evidence, stage, prior):
    run = evidence["run"]
    folder = root/f"review-{run}"
    session.remaining = int(stage[-1])
    session.recognizer = ChestRecognizer(session.config.ocr)
    session.recognizer.client_version = session.client_version
    frames = []
    rarity = None
    for _ in range(MAX_VIEWS):
        session.check_device()
        frame = session.observe(stage)
        obs = frame.observations
        proof = obs.get("chest_animation") or obs["battle_reward"]
        _need(not obs.get("repeated_pixels") and proof["remaining"] == session.remaining
              and (prior == "ordinary" or proof["rarity"] == prior) and rarity in (None, proof["rarity"]))
        rarity = proof["rarity"]
        if obs.get("chest_animation"):
            frames.clear()
            continue
        session._validate_snapshot(frame)
        frames.append(dict(sha256=proof["sha256"], point=proof["button"]["point"], rarity=proof["rarity"],
                           captured=frame.observations["observed_at_monotonic"]))
        if len(frames) == 2:
            break
    _need(len(frames) == 2 and frames[0]["sha256"] != frames[1]["sha256"] and frames[0]["rarity"] == frames[1]["rarity"]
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
