"""Offline only. Inspect historical single-edge events without launching a session."""
from datetime import datetime
import json
from pathlib import Path
from statistics import median
import sys
import time

import cv2
import numpy as np

from .hybrid_battle_map import _grass, _ridge, flank_boxes, image_at, line_options


def _panel(image, options, title):
    # Draw only masks, no source pixels, HUD, OCR, names or file identifiers.
    panel = np.full_like(image, (37, 30, 27))
    panel[_grass(image) > 0] = (71, 84, 53)
    panel[_ridge(image) > 0] = (50, 65, 246)
    for side, points in options.items():
        for i, point in enumerate(points):
            end = i in (0, 9)
            cv2.circle(panel, point, 5 if end else 3, (0, 205, 255) if end else (240, 210, 25), -1)
        for x, y, r, b in flank_boxes(points, side):
            cv2.rectangle(panel, (x, y), (r, b), (180, 180, 180), 1)
        x, y = points[0]
        cv2.putText(panel, side, (x-23, y+4), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    result = panel[70:520, 100:560].copy()
    cv2.putText(result, title + ("  /  no sweep" if not options else ""), (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1)
    return result


def replay(source):
    output = Path(__file__).resolve().parents[2] / "reports" / "hybrid-battle"
    output.mkdir(parents=True, exist_ok=True)
    with (source / "events.jsonl").open(encoding="utf8") as stream:
        events = [json.loads(line) for line in stream]
    frames = {e["frame"]: e for e in events if e["kind"] == "observation"}
    rows = []
    for i, candidate in enumerate(events):
        if candidate["kind"] != "battle_candidate" or not candidate["decision"]["should_attack"]:
            continue
        taps, zoom = [], []
        for e in events[i+1:]:
            if e["kind"] in ("battle_candidate", "task_result"):
                break
            if e["kind"] == "line_minimum_zoom":
                zoom.append(e)
            if e["kind"] == "tap" and e["point"][1] < 500:
                taps.append(e)
                if len(taps) == 10:
                    break
        if len(taps) != 10 or len(zoom) != 1:
            raise ValueError("Requires complete historical single-edge ten-dragon batches")
        scout = candidate["frame"]
        previous = next(e["previous_frame"] for e in reversed(events[:i])
                        if e["kind"] == "scout_camera_readiness" and e["frame"] == scout and e["ready"])
        deadlines = []
        for name in (previous, scout):
            obs = frames[name]["observations"]
            deadlines.append(datetime.fromisoformat(obs["captured_at_utc"]).timestamp()
                             + obs["battle"]["countdown_seconds"])
        number = len(rows)+1
        row = {"index": number, "old_single_point": len({tuple(t["point"]) for t in taps}) == 1,
               "window_sec": round(min(25, min(deadlines)-candidate["time"]-5), 3),
               "old_first_input_sec": round(taps[0]["time"]-candidate["time"], 3)}
        panels = []
        for stage, name in (("scout", scout), ("zoom", zoom[0]["frame"]), ("boundary", taps[0]["frame"])):
            start = time.perf_counter()
            image = image_at(source / "frames" / Path(name).name)
            options = line_options(image)
            elapsed = time.perf_counter()-start
            row[stage] = {"seconds": round(elapsed, 4), "options": options}
            panels.append(_panel(image, options, f"{number:02}  /  {stage}"))
        cv2.imencode(".png", np.hstack(panels))[1].tofile(output / f"preview-{number:02}.png")
        rows.append(row)
    if not rows:
        raise ValueError("No historical battles")
    stats = {"total": len(rows), "single_point_recovered_candidates": sum(
        r["old_single_point"] and bool(r["boundary"]["options"]) for r in rows),
        "old_single_point": sum(r["old_single_point"] for r in rows),
        "initial_window_median": median(r["window_sec"] for r in rows),
        "old_first_input_median": median(r["old_first_input_sec"] for r in rows)}
    for stage in ("scout", "zoom", "boundary"):
        stats[stage] = {"candidates": sum(bool(r[stage]["options"]) for r in rows),
                        "median_seconds": median(r[stage]["seconds"] for r in rows)}
    (output / "preview.json").write_text(json.dumps({"stats": stats, "rows": rows}, indent=2), encoding="utf8")
    print(json.dumps(stats))


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
