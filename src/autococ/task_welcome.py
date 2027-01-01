"""Startup only: acknowledge a verified offline summary once.

A partly dimmed village is never authorization for a task. After acknowledging
the summary the startup controller still needs two independent, complete HUDs.
"""
import hashlib
import json
from pathlib import Path
import re
import time

import cv2

from . import campaign_defense as defense
from .campaign_recovery import _one
from .errors import FlowError
from .home_welcome import BACKGROUND, item
from .hybrid_battle_map import image_at
from .device_reader import _check_home
from .recovery import welcome_back_point
from .account_guard import digest


def _reference(session):
    """Use a previous verified full HUD, never enroll the partly covered name."""
    if getattr(session, "agent_daily", False) is True:
        return session.agent_home()
    folder = session.directory.parent.resolve()
    for report in sorted(folder.glob("run-*.json"), reverse=True)[:20]:
        if (report.is_symlink() or not re.fullmatch(r"run-\d{8}-\d{6}-\d{6}-[0-9a-f]{8}\.json", report.name)
                or not 0 <= time.time() - report.stat().st_mtime < 86400):
            continue
        data = json.loads(report.read_bytes())
        provenance = data.get("provenance") or {}
        desktop = provenance.get("desktop") or {}
        if (data.get("mode") != "live" or data.get("failures") != 0 or data.get("cancelled")
                or not (desktop.get("startup") or {}).get("verified") or desktop.get("pending") is not False):
            continue
        uid = report.stem[4:]
        root = folder / uid
        log = root / "events.jsonl"
        if (data.get("run_id") != uid or data.get("device_serial") != session.capture.serial
                or log.resolve() != log or data.get("events_path") != str(log)):
            break
        last = None
        with log.open("rb") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("kind") in ("observation", "input_prepared", "input_unknown", "input_returned"):
                    last = event
        balance = (provenance.get("single_round") or {}).get("final")
        if (not last or last.get("run") != uid or last.get("scene") != "village"
                or not isinstance(balance, dict) or type(balance.get("gems")) is not int
                or last["observations"].get("resources") != balance
                or last["observations"].get("village_type") != "home"):
            break
        path = Path(last["frame"])
        if path.resolve() != path or path.parent != root / "frames":
            break
        _check_home(session.reference.read_bytes(), path.read_bytes())
        return image_at(path), balance["gems"], uid
    raise FlowError("没有近期同一账号的已核验主村，未关闭战报")


def _completed_mine(rows, image):
    """The read-only offline summary, never a village upgrade confirmation."""
    inside = [r for r in rows if 207 <= r["bbox"][0] <= 1073 and 189 <= r["bbox"][1] <= 554]
    if len(inside) != 3:
        raise FlowError("离线升级报告包含未核实的内容")
    _one(inside, "完成的升级", (580, 244, 706, 295))
    _one(inside, "地雷", (605, 428, 677, 467))
    _one(inside, "9级", (605, 465, 677, 500))
    if (hashlib.sha256(image[238:496, 548:732].tobytes()).hexdigest()
            != "4ddfb4c22ab370c8bd95bed589da595a313be1edf70bc52793450296c5f19d21"):
        raise FlowError("离线报告的完成标记未通过校验")


def _target(frame, reference, gems, *, agent=False):
    defense.safe(frame)
    point = welcome_back_point(frame)
    if not point or not (651 <= point[0] <= 659 and 598 <= point[1] <= 605):
        raise FlowError("离线防守战报标题或按钮未核实")
    rows = frame.observations["ocr"]
    image = image_at(frame.screenshot_path)
    if agent and any(r["text"] == "完成的升级" for r in rows):
        _completed_mine(rows, image)
    else:
        _one(rows, "您的村庄被袭击了", (562, 244, 718, 286))
    _one(rows, str(gems), (1130, 164, 1240, 208))
    # Shop may still be recognized underneath the dimmed overlay on 19.32.21.
    buttons = frame.observations["buttons"]
    if (sorted(b["name"] for b in buttons) not in (["confirm"], ["confirm", "shop"])
            or not any(b["name"] == "confirm" and b["point"] == point and .95 <= b["confidence"] <= 1
                       for b in buttons)
            or any(b["name"] == "shop" and not (1180 <= b["point"][0] <= 1240
                                                  and 360 <= b["point"][1] <= 410) for b in buttons)):
        raise FlowError("防守战报出现其他操作，未点击")
    defense.match(image, reference, BACKGROUND)
    for x, y, r, b in BACKGROUND:
        if not .47 < image[y:b, x:r].mean() / reference[y:b, x:r].mean() < .54:
            raise FlowError("战报背景与近期主村不一致")
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (31, 95, 110), (81, 255, 255))
    boxes = [cv2.boundingRect(c) for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
    controls = [(x, y, w, h) for x, y, w, h in boxes if 200 < x < 1080 and 56 < y < 650 and w > 36 and h > 22]
    if len(controls) != 1 or any(abs(a - b) > 3 for a, b in zip(controls[0], (582, 570, 146, 61))):
        raise FlowError("战报确认控件不唯一或位置不符")
    return item(frame, point)


def dismiss(session):
    session.pending.check()
    reference, gems, uid = _reference(session)
    proofs = []
    for _ in range(2):
        session.check_device()
        frame = session.observe("desktop-defense")
        if getattr(session, "agent_daily", False) is True and session.client_version == "19.32.21":
            proofs.append(_target(frame, reference, gems, agent=True))
        else:
            proofs.append(_target(frame, reference, gems))
        proofs[-1]["completed_upgrade"] = any(r["text"] == "完成的升级" for r in frame.observations["ocr"])
    if proofs[0]["completed_upgrade"] != proofs[1]["completed_upgrade"]:
        raise FlowError("离线摘要内容发生变化")
    point = defense.pair(proofs)
    session.check_device()
    session.pending.check()
    if (frame is not session.last_snapshot or digest(frame.screenshot_path) != proofs[-1]["sha256"]
            or not 0 <= time.monotonic() - proofs[-1]["captured"] < 8):
        raise FlowError("战报确认依据已过期")
    session.event("desktop_defense", reference_run=uid, frames=proofs)
    reason = ("Dismiss verified completed upgrade report" if proofs[0]["completed_upgrade"]
              else "Dismiss verified idle defense summary")
    session.tap(frame, point, reason=reason)
    return dict(reference_run=uid, frames=proofs, confirm_actions=1)
