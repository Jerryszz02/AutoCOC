"""Read-only review of a positive balance change across one guarded battle.

No claim is made about the source of an increase. A spend, an unrelated
home action or missing evidence must still suspend the task.
"""
from itertools import groupby
import json
import re

from ..errors import Refused


def _require(ok):
    if not ok:
        raise Refused("宝石读数变化，未能核实战斗输入与回村库存")


def _audit(rows, action, before, after):
    # Accept only the known normal battle path, without popups, reloads,
    # collection, reward taps or any input after returning to the village.
    frames = {}
    taps = []
    pending = None
    inputs = searches = 0
    placed = False
    for e in rows:
        kind = e["kind"]
        n = e["frame_number"]
        _require(e["run"] == action["run"] and e["battle_id"] in (None, action["id"]))
        if kind == "observation":
            _require(n == len(frames) + 1 and not e["observations"].get("account_in_use"))
            frames[n] = e
        if kind == "search_reserved":
            _require(e["cost"] == 1800 and e["battle_id"] == action["id"])
            searches += 1
        if kind == "timeline_effect" and e["command"]["kind"] in ("deploy_troop", "deploy_hero"):
            placed |= e["command"]["status"] == "confirmed"
        if kind not in ("input_prepared", "input_returned"):
            continue
        _require(n == len(frames) and e["battle_id"] == action["id"])
        key = (n, e["operation"], e["input_id"], e["point"], e["display"])
        if kind == "input_prepared":
            _require(pending is None and e["input_id"] == inputs + 1)
            pending = key
            continue
        _require(pending == key and e["simulated"] is False)
        pending = None
        inputs += 1
        scene = frames[n]["scene"]
        if e["operation"] == "tap":
            taps.append((scene, e["point"]))
        else:
            _require(e["operation"] in ("frozen_tap", "zoom_out") and scene in ("enemy_village", "battle"))

    groups = [(scene, list(group)) for scene, group in groupby(frames.values(), lambda f: f["scene"])]
    _require([scene for scene, _ in groups] ==
             ["village", "search", "training", "enemy_village", "battle", "settlement", "village"])
    _require(searches == 1 and placed and not pending and inputs > 4)
    _require(taps == [("village", [164, 1256]), ("search", [388, 1034]),
                      ("training", [2296, 1286]), ("settlement", [1282, 1238])])
    ids = set()
    for batch, expected in ((groups[0][1], before), (groups[-1][1], after)):
        _require(len(batch) >= 3)
        for row in batch:
            obs = row["observations"]
            _require(obs["resources"] == expected and obs["village_type"] == "home"
                     and obs["frame_id"] and obs["frame_id"] not in ids and not obs.get("repeated_pixels"))
            ids.add(obs["frame_id"])
    return inputs


def verify(folder, state, after, receipt):
    action = state["action"] or {}
    before = state["last_home"]
    _require(action.get("kind") == "regular" and action.get("deployed") and action.get("sent")
             and action.get("reserved") and action.get("scouted") and not action.get("bonus_step")
             and re.fullmatch("[a-f0-9]{32}", action.get("run", ""))
             and before and before.get("gems") == state["gems"]
             and type(after.get("gems")) is int and type(state["gems"]) is int
             and after["gems"] > state["gems"])
    _require(receipt and receipt.get("token") == action["id"] and receipt.get("run") == action["run"]
             and receipt.get("event") == "工具回执" and receipt.get("tool") == "regular"
             and receipt.get("deployed") and receipt.get("ended")
             and receipt.get("reason") == "Gem balance changed during battle or could not be reverified")
    path = folder / action["run"] / "events.jsonl"
    try:
        _require(path.resolve() == path and path.stat().st_size <= 8 * 1024 * 1024)
        with path.open("rb") as stream:
            return _audit(map(json.loads, stream), action, before, after)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise Refused("宝石读数变化，战斗记录不完整") from exc
