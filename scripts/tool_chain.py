"""Offline cross-frame checks. Never issue input, consult a model or sign a receipt."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autococ import hybrid_battle as battle
from autococ.config import OCRConfig
from autococ.errors import AutoCOCError
from autococ.hybrid_samples import _key
from autococ.vision import ScreenshotRecognizer


def frame_path(data, session, name):
    if not isinstance(name, str) or _key(session, name) != name:
        raise ValueError("Missing or unrelated sample")
    root = Path(data["root"]).resolve()
    path = root / name
    record = data["frames"][name]
    if (not path.is_relative_to(root) or path.resolve() != path or not path.is_file()
            or record["status"] != "present" or record["path"] != name
            or record["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Invalid sample")
    return path


def inspect(data, case, reader, active):
    """Report independent observations even when a live run would have stopped."""
    checks = {}
    frames = {}
    session = SimpleNamespace(recognizer=reader, client_version=reader.client_version)

    def check(key, fn, *args, **kwargs):
        if any(arg is None for arg in args):
            checks[key] = "missing"
            return None
        try:
            value = fn(*args, **kwargs)
        except (AutoCOCError, KeyError, TypeError, ValueError, OSError, cv2.error) as error:
            checks[key] = type(error).__name__
            return None
        checks[key] = "rejected" if value is False else "ok"
        return value

    def load(name):
        if name not in frames:
            frames[name] = reader.recognize(frame_path(data, case["session"], name))
        return frames[name]

    def scout(frame):
        return (frame.scene == "enemy_village" and .8 <= frame.confidence <= 1
                and (frame.observations.get("battle") or {}).get("phase") == "scout"
                and battle._remaining_seconds(frame) <= 30)

    def playing(frame):
        hud = frame.observations.get("battle") or {}
        seconds = hud.get("countdown_seconds")
        return (frame.scene == "battle" and .8 <= frame.confidence <= 1
                and hud.get("phase") == "active" and type(seconds) is int and 1 <= seconds <= 180
                and .9 <= (hud.get("countdown_evidence") or {}).get("confidence", 0) <= 1)

    reader.battle_observer.cards.clear()
    reader.battle_observer.anchors.clear()
    roles = case["roles"]
    zoom = check("zoom.frame", load, roles.get("zoom"))
    check("zoom.scout", scout, zoom)
    cards = check("zoom.roster", battle._roster, zoom)
    check("zoom.remember", reader.battle_observer.remember, zoom)
    boundary = check("boundary.frame", load, roles.get("boundary"))
    check("boundary.scout", scout, boundary)
    check("boundary.roster", battle._roster, boundary)
    check("boundary.identity", battle._same_opponent, zoom, boundary)
    check("boundary.motion", battle._motion, zoom, boundary)
    image = check("boundary.visible", battle._clear_view, boundary)
    options = check("boundary.lines", battle.line_options, image)
    if options == {}:
        checks["boundary.lines"] = "no_line"
    for direction, points in (options or {}).items():
        check(f"line.{direction}.spacing", battle._valid_line, direction, points)
        check(f"line.{direction}.ground", battle.validate_ground, image, points)
    for index, (unit, count) in enumerate(battle.ROSTER):
        card = cards[index] if cards else None
        check(f"boundary.{unit}", battle._confirm_card, session, boundary, card, count, selected=index == 0)

    # A historical four-stack attack has no 9/8 intermediate dragon counts.
    # Only check the quantities actually recorded on its selected and spent cards.
    if active:
        actions = case.get("actions", [])
        for index, (unit, count) in enumerate(battle.ROSTER):
            action = actions[index] if index < len(actions) else {}
            if ((action.get("unit_id"), action.get("before_count"), action.get("after_count")) != (unit, count, 0)
                    or not action.get("before") or action["before"] == action.get("after")):
                checks[f"active.{unit}"] = "missing"
                continue
            for side in ("before", "after"):
                if side == "before" and index == 0:
                    continue
                prefix = f"{unit}.{side}"
                frame = check(prefix + ".frame", load, action.get(side))
                check(prefix + ".clock", playing, frame)
                check(prefix + ".identity", battle._same_opponent, zoom, frame, active=True)
                check(prefix + ".motion", battle._motion, boundary, frame)
                check(prefix + ".visible", battle._clear_view, frame)
                check(prefix + ".card", battle._confirm_card, session, frame,
                      cards[index] if cards else None, action[side + "_count"], selected=side == "before")
    return checks


def replay(manifest, out, cases=None, active=False):
    raw = manifest.read_bytes()
    data = json.loads(raw)
    battles = data["battles"]
    chosen = list(range(1, len(battles)+1)) if cases is None else list(cases)
    if (data["schema"] != 1 or not chosen or len(set(chosen)) != len(chosen)
            or any(not 1 <= i <= len(battles) for i in chosen)):
        raise ValueError("Invalid manifest or case selection")
    out.mkdir(parents=True, exist_ok=False)
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    counts = Counter()
    with (out / "checks.jsonl").open("x", encoding="utf-8") as stream:
        for number in chosen:
            checks = inspect(data, battles[number-1], reader, active)
            counts.update(checks.values())
            print(json.dumps(dict(case=number, checks=checks)), file=stream, flush=True)
    summary = dict(mode="offline", manifest_sha256=hashlib.sha256(raw).hexdigest(),
                   cases=chosen, active=active, checks=dict(counts))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只读回放缩放、选卡和消耗画面，不操作设备")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", type=int, help="清单中从 1 开始的场次编号，省略时全部重放")
    parser.add_argument("--active", action="store_true", help="同时复查旧四批打法的选卡和投放后画面")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(replay(args.manifest, args.out, args.cases, args.active)["checks"])
