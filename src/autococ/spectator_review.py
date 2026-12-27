"""A second defense witnessed during reload, separately from the older history entry."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re

import cv2

from . import campaign_defense as defense, campaign_recovery as recovery, tool_campaign as campaign
from .campaign_recovery import _need
from .defense_review import KEYS, RATES, storage_debit
from .hybrid_battle_map import image_at

AREAS = ((19, 595, 152, 703), (60, 652, 116, 688), (355, 58, 524, 167), (737, 61, 925, 249))


def defender(folder, evidence):
    """Do not write or return a player name in any receipt."""
    log = folder.parent/evidence["run"]/"events.jsonl"
    _need(campaign.digest(log) == evidence["events"])
    frames = [e for e in map(json.loads, log.read_bytes().splitlines())
              if e["kind"] == "observation" and e["scene"] == "village"]
    _need(len(frames) >= 2)
    names = set()
    for event in frames[:2]:
        recovery._check_home(campaign.reference_home().read_bytes(), Path(event["frame"]).read_bytes())
        row, = [r for r in event["observations"]["ocr"] if recovery._box_in(r["bbox"], (115, 45, 249, 88))]
        _need(.84 <= row["confidence"] <= 1)
        names.add("".join(row["text"].split()))
    _need(len(names) == 1 and len(next(iter(names))) >= 4)
    return names.pop()


def outcome(frame, player):
    obs = frame.observations
    rows = obs["ocr"]
    _need(frame.scene == "settlement" and .9 <= frame.confidence <= 1 and not obs["buttons"]
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("account_in_use", "battle_reward", "battle_reward_claim",
                                                      "star_bonus", "event_panel", "event_reward_track",
                                                      "surrender_dialog"))
          and not re.search(recovery.UNSAFE+"|领取|复仇|奖励|宝箱", "".join("".join(r["text"].split()) for r in rows)))
    recovery._one(rows, "防守|防御", (428, 55, 510, 96))
    recovery._one(rows, "进攻|攻击", (775, 55, 850, 96))
    recovery._one(rows, re.escape(player), (340, 80, 505, 126))
    recovery._one(rows, "可获得的战利品", (360, 130, 530, 172))
    recovery._one(rows, "已获得的战利品", (730, 130, 900, 172))
    recovery._one(rows, "100[%％]", (580, 194, 701, 250))
    recovery._one(rows, "[损消]耗的[军部]队[：:]?", (560, 425, 715, 481))
    home = recovery._one(rows, "回营", (45, 640, 126, 702))
    _need(home["confidence"] >= .99 and [r for r in rows if r["bbox"][1] >= 590] == [home])
    image = image_at(frame.screenshot_path)
    values = {}
    for key, top, lower, upper in zip(KEYS, (160, 203, 246),
                                      ((0, 155, 180), (165, 0, 150), (20, 10, 20)),
                                      ((148, 255, 255), (255, 134, 255), (127, 98, 128))):
        box = (780, top, 930, top+41)
        row = recovery._one([r for r in rows if recovery._box_in(r["bbox"], box)], "[1-9][0-9]{3,7}", box)
        _need(.98 <= row["confidence"] <= 1
              and cv2.countNonZero(cv2.inRange(image[top+7:top+31, 756:781], lower, upper)) > 100)
        values[key] = int("".join(row["text"].split()))
    _need(all(133 <= image[y, x, 0] <= 163 and 172 <= image[y, x, 1] <= 201 and 190 <= image[y, x, 2] <= 221
              for x, y in ((33, 667), (130, 675))))
    return values


def sample(folder, evidence, refs, start):
    path, = folder.glob("siege-*/sample.json")
    directory = path.parent
    data = campaign.read(path)
    events = defense.events_for(directory, evidence, start)
    pairs = data["readings"]
    _need(re.fullmatch("siege-[0-9a-f]{32}", directory.name) and data["session"] == directory.name
          and len(events) == 3 and events[-1]["time"]-start < 300 and data["run"] == evidence["run"]
          and data["events"] == campaign.digest(directory/"events.jsonl")
          and data["pending"] == evidence["pending"] and data["reload"] == evidence[defense.LOG_IDLE]
          and len(pairs) == 2 and pairs[0]["native"] != pairs[1]["native"] and pairs[0]["adb"] != pairs[1]["adb"])
    player = defender(folder, evidence)
    rec = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
    rec.client_version = "19.32.21"
    values = None
    for i in (1, 2):
        pair = pairs[i-1]
        frame = defense.native(directory, events[i], i, "siege")
        adb = directory/f"adb-{i}.png"
        _need(adb.resolve() == adb and campaign.digest(adb) == pair["adb"]
              and campaign.digest(frame.screenshot_path) == pair["native"]
              and events[i-1]["time"] <= datetime.fromisoformat(pair["at"]).timestamp() <= events[i]["time"])
        for observation in (frame, rec.recognize(adb), rec.recognize(frame.screenshot_path)):
            reading = outcome(observation, player)
            _need(values is None or values == reading)
            values = reading
    evidence["spectator"] = dict(sample=campaign.digest(path), defense_total=values, percentage=100)
    refs.update(player=player, spectator=image_at(frame.screenshot_path))
    return events[-1]["time"]


def exit_point(frame, evidence, refs):
    if frame.scene == "disconnected":
        retry = recovery.reload_point(frame, log_dialog=refs["dialog"])
        defense.match(image_at(frame.screenshot_path), refs["spectator"], AREAS, dim=True)
        return retry
    _need(outcome(frame, refs["player"]) == evidence["spectator"]["defense_total"])
    defense.match(image_at(frame.screenshot_path), refs["spectator"], AREAS)
    return [86, 673]


def account_loss(before, after, totals):
    _need(set(before) == set(after) == {*KEYS, "gems"} and set(totals) == set(KEYS)
          and all(type(v) is int and v >= 0 for data in (before, after, totals) for v in data.values())
          and before["gems"] == after["gems"])
    delta = {k: before[k]-after[k] for k in KEYS}
    _need(all(0 < delta[k] <= totals[k] for k in KEYS))
    rates = [m for m in RATES if storage_debit(before, m) == delta]
    _need(len(rates) == 1)
    return dict(warehouse_debit=delta, multiplier_percent=rates[0], outside_hud={k: totals[k]-delta[k] for k in KEYS})
