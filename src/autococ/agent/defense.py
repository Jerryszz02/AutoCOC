"""Recognize a live home defense and its own replay summary after reloading."""
import hashlib
import re
import time

from ..errors import FlowError
from ..images import read_frame
from ..overlay import DENY

_BUTTON = "3344e050e0ff0977d9ead6de5a33f5e52e41cf443e6440a3a1a13094a0ce5360"
_LIVE = {
    "防守": (50, 5, 114, 43),
    "进攻": (1165, 5, 1228, 43),
    "正在进攻您的村庄！": (1090, 240, 1268, 285),
    "离战斗结束还有：": (550, 500, 730, 558),
}
_RESULT = {
    "防守": (436, 56, 501, 101),
    "进攻": (782, 56, 844, 101),
    "可获得的战利品": (368, 126, 523, 175),
    "已获得的战利品": (735, 126, 894, 175),
    "损耗的部队": (570, 434, 697, 478),
    "回营": (53, 644, 120, 699),
}


def _inside(box, area):
    left, top, right, bottom = area
    return len(box) == 4 and left <= box[0] < box[2] <= right and top <= box[1] < box[3] <= bottom


def defender(frame, *, live=False):
    o = frame.observations
    rows = o.get("ocr", [])
    if (frame.scene not in (("battle",) if live else ("unknown", "popup"))
            or tuple(o.get("source_resolution", ())) != (2560, 1440)
            or tuple(o.get("baseline_resolution", ())) != (1280, 720)
            or o.get("buttons") != [] or o.get("account_in_use") or o.get("surrender_dialog")
            or o.get("battle_reward_claim") or o.get("repeated_pixels")
            or DENY.search("".join("".join(r["text"].split()) for r in rows
                                   if not live or r["text"] != "离战斗结束还有："))):
        return None
    for text, area in (_LIVE if live else _RESULT).items():
        hits = [r for r in rows if r["text"] == text]
        if (len(hits) != 1 or not _inside(hits[0]["bbox"], area)
                or not .95 <= hits[0]["confidence"] <= 1):
            return None
    region = (54, 28, 305, 69) if live else (225, 81, 496, 126)
    names = [r for r in rows if _inside(r["bbox"], region)]
    if (len(names) != 1 or not (.75 if live else .90) <= names[0]["confidence"] <= 1
            or not 3 <= len(names[0]["text"].strip()) <= 24):
        return None
    if not live:
        if len([r for r in rows if re.fullmatch(r"(?:100|[1-9]?[0-9])%", r["text"])
                and _inside(r["bbox"], (575, 190, 705, 248)) and .95 <= r["confidence"] <= 1]) != 1:
            return None
        if any(r["bbox"][0] < 160 and r["bbox"][3] > 550 and r["text"] != "回营" for r in rows):
            return None
        image = read_frame(frame.screenshot_path)
        if (image is None or image.shape != (1440, 2560, 3)
                or hashlib.sha256(image[1158:1406, 44:296].tobytes()).hexdigest() != _BUTTON):
            return None
    return hashlib.sha256(names[0]["text"].strip().casefold().encode()).hexdigest()


def review(device, first, *, live):
    session = device.session
    s = device.store.load(device.task)
    reload_at = s.get("last_reload") or 0
    if (not 0 < (s.get("observed") or 0) < reload_at or s.get("gems") is None
            or not 0 <= time.time() - reload_at <= 600
            or session.pending.action or (s.get("action") or {}).get("sent")
            or (session.client_version, session.client_version_code) != ("19.32.21", 190032022)):
        raise FlowError("防守画面缺少本次重连或主村核验，等待复核")
    key = defender(first, live=live)
    if not key or first.scene != ("battle" if live else "popup"):
        raise FlowError("防守画面无法核实")
    proof = dict(reload=reload_at, defender=key)
    prior = s.get("defense")
    if (prior and prior.get("reload") == reload_at and prior != proof) or (not live and prior != proof):
        raise FlowError("缺少对应的实时防守记录，未点回营")
    session.pending.check()
    session.check_device()
    second = session.observe("agent-defense-check")
    a, b = first.observations, second.observations
    if (second.scene != first.scene or first.screenshot_path == second.screenshot_path
            or not a.get("frame_id") or not b.get("frame_id") or a["frame_id"] == b["frame_id"]
            or not 0 < b["observed_at_monotonic"] - a["observed_at_monotonic"] <= 10
            or not 0 <= time.monotonic() - b["observed_at_monotonic"] <= 8
            or defender(second, live=live) != key):
        raise FlowError("实时防守或回营画面发生变化")
    session.check_device()
    session.pending.check()
    with device.store.change(device.task, version=s["version"]) as current:
        if (current["status"] != "running" or device.stop.is_set() or session.pending.action
                or current.get("action") != s.get("action") or current.get("last_reload") != reload_at
                or current.get("defense") != prior or session.last_snapshot is not second):
            raise FlowError("防守复核期间任务或画面发生变化")
        current["defense"] = proof if live else {**proof, "attempted": True}
    if live:
        device.log("重连后核实实时防守，等待战报")
        return
    session.tap(second, (85, 669), reason="Return from verified live defense")
    device.log("已从实时防守战报回营，不计入自己的战斗")
    device.stop.wait(1)
