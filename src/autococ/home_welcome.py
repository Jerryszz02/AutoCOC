"""Dismiss a single defense summary after an independently verified village reload."""
from __future__ import annotations

from dataclasses import replace
import re
from uuid import uuid4

import cv2

from . import campaign_home_idle as idle, campaign_defense as defense, campaign_recovery as recovery
from . import tool_campaign as campaign
from .campaign_recovery import _need
from .defense_review import storage_debit
from .hybrid_acceptance import _save
from .hybrid_battle_map import image_at
from .hybrid_samples_capture import _Reader
from .queue_lock import live_guard, run_lock
from .recovery import welcome_back_point

STAGE = "home-welcome"
REASON = "Dismiss verified offline defense summary after home reload"
# Stable portions of the village level, name, gem balance and shop label.
BACKGROUND = ((8, 20, 63, 62), (109, 52, 164, 76), (1145, 166, 1226, 208), (1169, 672, 1225, 709))


def target(frame, reference, balances):
    defense.safe(frame)
    point = welcome_back_point(frame)
    _need(point and 651 <= point[0] <= 659 and 598 <= point[1] <= 605)
    button, = frame.observations["buttons"]
    _need(button["name"] == "confirm" and button["point"] == point and .95 <= button["confidence"] <= 1)
    rows = frame.observations["ocr"]
    recovery._one(rows, "您的村庄被袭击了", (562, 244, 718, 286))
    for key, area in (("gold", recovery.HUD["gold"]), ("gems", (1130, 164, 1240, 208))):
        row = recovery._one([r for r in rows if recovery._box_in(r["bbox"], area)], "[0-9]{1,9}", area)
        debit = 0 if key == "gems" else storage_debit(balances, 100)[key]
        _need(int("".join(row["text"].split())) == balances[key]-debit)
    image = image_at(frame.screenshot_path)
    defense.match(image, reference, BACKGROUND)
    for x, y, r, b in BACKGROUND:
        _need(.47 < image[y:b, x:r].mean()/reference[y:b, x:r].mean() < .54)
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (31, 95, 110), (81, 255, 255))
    boxes = [cv2.boundingRect(c) for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
    controls = [(x, y, w, h) for x, y, w, h in boxes if 200 < x < 1080 and 56 < y < 650 and w > 36 and h > 22]
    _need(len(controls) == 1 and all(abs(a-b) <= 3 for a, b in zip(controls[0], (582, 570, 146, 61))))
    return point


def item(frame, point):
    return dict(point=point, sha256=campaign.digest(frame.screenshot_path),
                captured=frame.observations["observed_at_monotonic"])


def verify_action(root, info, reference, start, *, stage=idle.STAGE):
    """Rebuild the original receipt from the two bound frames and the one actual input."""
    _need(stage in (idle.STAGE, STAGE))
    intent = root/f"{stage}-{info['reviewed']}-intent.json"
    ack = root/f"{stage}-{info['reviewed']}-returned.json"
    saved = campaign.read(intent)
    _need(saved["evidence"] == info and re.fullmatch(stage+"-[a-f0-9]{32}", saved["session"]))
    folder = root/saved["session"]
    events = defense.events_for(folder, info, start)
    _need(not events[0]["reused_foreground"] and [e["kind"] for e in events[1:]] == [
        "observation", "observation", "tap", "input_prepared", "input_returned"])
    frames = [defense.native(folder, events[i], i, stage) for i in (1, 2)]
    check = (lambda frame: idle.target(frame, reference)) if stage == idle.STAGE else (
        lambda frame: target(frame, reference, info["balances"]))
    items = [item(frame, check(frame)) for frame in frames]
    point = defense.pair(items)
    tap, prep, result = events[-3:]
    _need(items == saved["frames"] and tap["reason"] == (idle.REASON if stage == idle.STAGE else REASON)
          and tap["frame"] == str(frames[1].screenshot_path) and tap["point"] == point
          and tap["scene"] == frames[0].scene == frames[1].scene and result["simulated"] is False
          and all((e["input_id"], e["operation"], e["display"], e["point"])
                  == (1, "tap", info["display"][0], [v*2 for v in point]) for e in (prep, result))
          and campaign.read(ack) == dict(intent=campaign.digest(intent), events=campaign.digest(folder/"events.jsonl")))
    return campaign.digest(ack), result["time"]


def available(root, reviewed):
    _need(re.fullmatch(campaign.RUN, reviewed))
    idle.available(root, reviewed, after_reload=True)
    for suffix in ("intent", "returned"):
        path = root/f"{STAGE}-{reviewed}-{suffix}.json"
        _need(not path.exists() and not path.is_symlink())


class WelcomeSession(recovery.ReconnectSession):
    def tap(self, snapshot, point, *, reason):
        _need(reason == REASON and snapshot is self.last_snapshot and snapshot.scene == "popup"
              and point == self.authorized_point)
        recovery.GameSession.tap(self, snapshot, point, reason=reason)


def dismiss(session, root, info, reference):
    reviewed = info["reviewed"]
    frames = []
    for _ in range(2):
        session.check_device()
        frame = session.observe(STAGE)
        session._validate_snapshot(frame)
        frames.append(item(frame, target(frame, reference, info["balances"])))
    selected = defense.pair(frames)
    available(root, reviewed)
    _need(info["reload"] == campaign.digest(root/f"{idle.STAGE}-{reviewed}-returned.json"))
    intent = root/f"{STAGE}-{reviewed}-intent.json"
    _save(intent, dict(evidence=info, session=session.directory.name, frames=frames))
    session.authorized_point = selected.copy()
    session.tap(frame, selected, reason=REASON)
    _need(session.action_count == 1 and not session._uncertain_input)
    _save(root/f"{STAGE}-{reviewed}-returned.json",
          dict(intent=campaign.digest(intent), events=campaign.digest(session.events_path)))
    return dict(stage=STAGE, run=reviewed, inputs=1, requests=0, needs_new_readonly=True)


def run(path, reviewed, *, live, check_ledger):
    _need(reviewed and re.fullmatch(campaign.RUN, reviewed) and live != check_ledger)
    root = campaign.directory()
    config, _ = campaign.prior._config(path, "board", live=live, allow_redacted=False)
    config = replace(config, runtime=replace(config.runtime, report_dir=root, screenshot_dir=root/"frames"))
    checks = recovery.offline(config)
    _need(not checks["blockers"] and checks["fingerprint"])
    campaign.historical(campaign.prior._campaign_directory())
    with live_guard(config) if live else run_lock():
        available(root, reviewed)
        info, reference = idle.proof(root, reviewed, after_reload=True)
        record = campaign.read(root/f"review-{reviewed}/receipt.json")
        reload_hash, _ = verify_action(root, info, reference, record["closing"]["ended"])
        info.update(reload=reload_hash)
        if not live:
            return dict(stage=STAGE, run=reviewed, device=False, inputs=0, requests=0, checks=dict(blockers=[]))
        reader = _Reader(config)
        session = WelcomeSession.connect(config, reader.adb, reader.serial, root/f"{STAGE}-{uuid4().hex}", launch=False)
        try:
            session.reader = reader
            session.expected = info["display"]
            return dismiss(session, root, info, reference)
        finally:
            session.close()
