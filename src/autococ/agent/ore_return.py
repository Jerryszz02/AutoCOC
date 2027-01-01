"""Recover a read-only ore page opened by this task, never a manual equipment visit."""
import json
from pathlib import Path
import re
import time

from ..current_ore import _read_pair
from ..errors import FlowError, Refused
from ..ore_inventory import close_ore_inventory, read_ore_inventory_snapshot
from ..scene import SceneSnapshot
from ..task_startup import check_maa


def previous_reading(folder, run):
    if not re.fullmatch("[0-9a-f]{32}", run):
        return None
    root = folder / run
    journal = root / "events.jsonl"
    if not journal.is_file() or journal.resolve() != journal or journal.stat().st_size > 8_000_000:
        return None
    events = [json.loads(line) for line in journal.read_bytes().splitlines()]
    if any(e.get("run") != run for e in events):
        return None
    inputs = [e for e in events if e["kind"].startswith("input_") or e["kind"] == "tap"]
    if [e["kind"] for e in inputs[-3:]] != ["tap", "input_prepared", "input_returned"]:
        return None
    tap, sent, result = inputs[-3:]
    if (tap.get("reason") != "ore-equipment" or tap.get("scene") != "village"
            or not sent.get("input_id") or sent.get("operation") != "tap"
            or result.get("simulated") is not False
            or any(sent.get(k) != result.get(k) for k in ("input_id", "point", "operation", "display"))
            or result["point"] != [2 * x for x in tap["point"]]
            or not any(e["kind"] == "desktop_ready" and e.get("verified") is True
                       and e["time"] < tap["time"] for e in events)
            or not any(e["kind"] == "ore_navigation" and e.get("target") == "ore-equipment"
                       and e["frame_number"] == tap["frame_number"] and e["time"] < tap["time"]
                       and e["current"]["point"] == tap["point"] for e in events)):
        return None
    readings = []
    for e in events:
        if e["kind"] != "observation" or e["time"] <= result["time"] or e["scene"] != "popup":
            continue
        path = Path(e["frame"])
        if not path.is_file() or path.resolve().parent != root / "frames" or path.is_symlink():
            continue
        snapshot = SceneSnapshot("popup", e["confidence"], path, e["observations"])
        reading = read_ore_inventory_snapshot(snapshot, client_version="19.32.21")
        if (not reading or not 0 <= time.time() - e["time"] < 900
                or reading["frame_sha256"] != (e["observations"].get("ore_inventory") or {}).get("frame_sha256")):
            return None
        readings.append(reading["balances"])
    return readings[0] if readings and all(v == readings[0] for v in readings) else None


def resume(device, action):
    session = device.session
    state = device.store.load(device.task)
    if (session.pending.action or not state.get("last_home") or not state.get("sealed")
            or state.get("ore_return") or action.get("kind") != "ore_inventory"
            or state.get("action") != action or state["status"] != "running"):
        raise Refused("不能确认英雄装备页面归属，不重复关闭")
    earlier = previous_reading(device.folder, action["run"])
    if not earlier:
        raise FlowError("等待核实原任务英雄装备页面")
    session.pending.check()
    session.recognizer.read_current_ores = True
    try:
        frame, proof = _read_pair(session, time.monotonic() + 35)
        amounts = {k: v["amount"] for k, v in proof["ores"].items()}
        if amounts != earlier:
            raise Refused("恢复后矿石读数变化，未关闭")
        check_maa()
        session.pending.check()
        session.check_device()
        with device.store.change(device.task, version=state["version"]) as current:
            if (current.get("ore_return") or current["status"] != "running" or device.stop.is_set()
                    or current["action"] != action or session.pending.action or frame is not session.last_snapshot):
                raise FlowError("盘点任务或画面已变化")
            current["ore_return"] = dict(token=action["id"], amounts=amounts, frames=proof["frames"])
        close_ore_inventory(session, frame, timeout_sec=25)
        device.log("复核原任务矿石并关闭装备页")
    finally:
        session.recognizer.read_current_ores = False
