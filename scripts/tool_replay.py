"""Offline replay. Write only new local reports, never modify source runs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time

import cv2
from autococ.errors import FlowError
from autococ.config import OCRConfig
from autococ.deepseek_images import render
from autococ.hybrid_battle import DIRECTIONS, ZONES, _roster
from autococ.hybrid_battle_map import image_at, line_options
from autococ.vision import ScreenshotRecognizer


def sources(manifest, history):
    if manifest:
        data = json.loads(manifest.read_bytes())
        seen = set()
        for i, battle in enumerate(data["battles"], 1):
            for role in ("stable", "zoom", "boundary"):
                name = battle["roles"][role]
                path = Path(data["root"]) / name
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in seen or data["frames"][name]["sha256"] != digest:
                    raise ValueError("Duplicate or changed source frame")
                seen.add(digest)
                yield f"{i:02}-{role}", path, {}
    if history:
        for stage in ("first", "replacement-first"):
            result = json.loads((history / f"{stage}.result.json").read_bytes())
            run = result["run_id"]
            receipt = json.loads((history / f"review-{run}" / "receipt.json").read_bytes())
            report = (history / f"run-{run}.json").read_bytes()
            if (result["passed"] is not False or receipt["run"] != run
                    or receipt["report_sha256"] != hashlib.sha256(report).hexdigest()):
                raise ValueError("Historical review mismatch")
            folder = history / run
            events = [json.loads(line) for line in (folder / "events.jsonl").read_bytes().splitlines()]
            candidate, = [e for e in events if e["kind"] == "battle_candidate" and e["decision"]["should_attack"]]
            path = folder / "frames" / Path(candidate["frame"]).name
            yield stage, path, dict(searches=receipt["paid_searches"], gold=receipt["game_gold"],
                                    deployed=receipt["deployment_attempts"], passed=False,
                                    effects="reviewed_home", calls="unknown_legacy",
                                    inputs=[dict(point=e["point"], frame=Path(e["frame"]).name)
                                            for e in events if e["kind"] == "tap"])


def summarize(rows):
    values = sorted(r["ms"] for r in rows)
    return dict(n=len(rows), outcomes=dict(Counter(r["outcome"] for r in rows)),
                median_ms=statistics.median(values), p95_ms=values[int(.95*len(values)-.00001)],
                max_ms=max(values), cold_ms=rows[0]["ms"])


def wire(frame, digest):
    """Intercept the final request. No service, credentials or real transport."""
    import base64
    import numpy as np
    from types import SimpleNamespace
    from autococ.deepseek_client import DeepSeekClient, HybridAIConfig
    result = {}
    frame.observations["scout_sha256"] = digest
    for strict in (True, False):
        mode = "wire_strict" if strict else "wire_public"
        ai = HybridAIConfig(battle_enabled=True, strict_scout_names=strict)
        session = SimpleNamespace(capture=object(), config=SimpleNamespace(hybrid_ai=ai),
                                  battle_id="offline", searches_left=1, last_snapshot=frame)
        sent = []
        def intercept(payload, *_):
            encoded = payload["messages"][0]["content"][1]["image_url"]["url"].split(",")[1]
            image = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), 1)
            sent.append(image.shape == (418, 1080, 3) and not image[-26:].any())
            return b"{}"  # stop after checking the actual outgoing bytes
        client = DeepSeekClient(ai, transport=intercept, session=session)
        try:
            client.start_battle(image_path=frame.screenshot_path, request_id="test",
                                directions=DIRECTIONS, zones=ZONES, deadline=time.monotonic()+30).result()
        except FlowError:
            pass
        result[mode] = "crop" if sent == [True] else "invalid" if sent else "blocked"
    return result


def originals(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    started = time.perf_counter()
    reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    reader.client_version = "19.32.21"
    rows = []
    for key, path, review in sources(args.manifest, args.history):
        at = time.perf_counter()
        frame = reader.recognize(path)
        slots = (frame.observations.get("battle") or {}).get("slots", [])
        row = dict(id=key, source=str(path), digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                   scene=frame.scene, review=review, cards=[
                       {k: s.get(k) for k in ("unit_id", "count", "point", "bbox", "confidence")}
                       for s in slots if s["kind"] == "troop"])
        try:
            _roster(frame)
            row["outcome"] = "read" if frame.scene == "enemy_village" else "wrong_page"
        except (ValueError, KeyError, FlowError) as exc:
            row["outcome"] = type(exc).__name__
            from autococ.hybrid_battle import ROSTER
            missing = set(dict(ROSTER)) - {c["unit_id"] for c in row["cards"]}
            row["reason"] = ("missing " + ",".join(sorted(missing))) if missing else "toolbar conflict"
        row["ms"] = round((time.perf_counter()-at)*1000)
        image = image_at(path)
        row["options"] = list(line_options(image))
        if review:
            row["privacy"] = {}
            for policy in args.policy:
                try:
                    extra = {} if policy == "strict" else {"public_names": True}
                    render("battle", path, DIRECTIONS, ZONES, **extra)
                    status = "crop"
                except ValueError:
                    status = "blocked"
                row["privacy"][policy] = status
            if args.wire:
                row["privacy"].update(wire(frame, row["digest"]))
            previous = sorted(path.parent.glob("*.png"))
            before = image_at(previous[previous.index(path)-1])
            delta = cv2.absdiff(image, before)
            for card in row["cards"]:
                x, y, r, b = card["bbox"]
                cv2.rectangle(image, (x, y), (r, b), (0, 255, 0), 2)
                cv2.circle(image, tuple(card["point"]), 5, (0, 0, 255), -1)
            cv2.imencode(".png", cv2.vconcat([before, image, delta]))[1].tofile(out / f"{key}.png")
        rows.append(row)
        with (out / "frames.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(row), file=log)
    stats = summarize(rows)
    stats.update(boundary_candidates=sum(bool(r["options"]) for r in rows if r["id"].endswith("boundary")),
                 elapsed_sec=round(time.perf_counter()-started, 2))
    (out / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--policy", choices=["strict", "public"], nargs="+", default=["strict"])
    parser.add_argument("--wire", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    originals(parser.parse_args())
