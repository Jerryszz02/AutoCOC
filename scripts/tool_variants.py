"""Deterministic, offline troop-strip component test, not a scout authorization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from autococ.errors import FlowError
from autococ.hybrid_battle import _roster
from autococ.hybrid_battle_map import image_at
from autococ.ocr import OCRText
from autococ.vision import ScreenshotRecognizer
from tool_replay import sources, summarize

GROUPS = ("position", "size", "quality", "local", "combined")


def variation(original, index):
    image = original.copy()
    bar = image[565:]
    group, i = divmod(index, 20)
    dx = dy = 0
    scale = 1.
    expected = "read"
    change = GROUPS[group]
    if group == 0:
        x, y = [(1, 0), (-1, 0), (0, 1), (0, -1)][i//5]
        dx, dy = x*(i%5+1), y*(i%5+1)
    elif group == 1:
        if i >= 10:
            # A synthetic miniature, independent of the troop toolbar.
            factor = .405 + .021*(i-10)
            patch_ = cv2.resize(image[38:63, 65:165], None, fx=factor, fy=factor)
            h, w = patch_.shape[:2]
            image[300:300+h, 600:600+w] = patch_
            return image, dict(change="miniature", scale=factor, expected="unlabelled")
        scale = .90 + i*.02 + (.02 if i >= 5 else 0)
    elif group == 2:
        v = i%4+1
        if i < 4:
            bar[:] = cv2.convertScaleAbs(bar, beta=(v-2.5)*10)
        elif i < 8:
            bar[:] = cv2.convertScaleAbs(bar, alpha=1+(v-2.5)*.05)
        elif i < 12:
            bar[:] = cv2.GaussianBlur(bar, (3, 3), .25+.12*v)
        elif i < 16:
            bar[:] = cv2.imdecode(cv2.imencode(".jpg", bar, [cv2.IMWRITE_JPEG_QUALITY, 98-6*v])[1], 1)
        else:
            bar[:] = cv2.resize(cv2.resize(bar, (1280-v*50, 155-v*4)), (1280, 155))
    elif group == 3:
        x = [93, 190, 287, 383][i%4]
        if i < 4:
            cv2.rectangle(image, (x-2, 590), (x+90, 712), (255,)*3, 2)
            change, expected = "selection", "unlabelled"
        elif i < 8:
            cv2.circle(image, (x+10, 688), 4, (255,)*3, -1)
        elif i < 12:
            region = image[590:713, x:x+89]
            region[:] = cv2.cvtColor(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            expected = "reject"
        elif i < 16:
            image[583:630, x:x+89] = 0
            expected = "reject"
        else:
            cv2.rectangle(image, (x-4, 590), (x+98, 712), (255,)*3, 3)
            change, expected = "overlap", "unlabelled"
    else:
        if i < 10:
            dx, dy, scale = i-5, i%5-2, .96+.01*i
        elif i < 16:
            a, b = [(93, 190), (190, 287), (287, 383), (93, 383), (93, 287), (190, 383)][i-10]
            image[630:701, a+4:a+84] = image[630:701, b+4:b+84]
            expected = "reject"
        else:
            x = [93, 190, 287, 383][i-16]
            image[590:712, 500:589] = image[590:712, x:x+89]
            expected = "reject"
    if dx or dy or scale != 1:
        # Pivot at the bottom to retain the controls on screen.
        matrix = np.float32([[scale, 0, dx], [0, scale, 147*(1-scale)+dy]])
        bar[:] = cv2.warpAffine(bar, matrix, (1280, 155))
    return image, dict(change=change, dx=dx, dy=dy, scale=scale, expected=expected)


@lru_cache
def reader():
    cv2.setNumThreads(1)
    r = ScreenshotRecognizer()
    r.client_version = "19.32.21"
    return r


@lru_cache(maxsize=512)
def line(shape, data):
    return reader().provider.recognize_line_image(np.frombuffer(data, np.uint8).reshape(shape).copy())


def headers(image):
    # Localize white quantities independently of the test's transformation.
    mask = cv2.inRange(image[575:636, :600], (185, 185, 185), (255, 255, 255))
    components = cv2.connectedComponentsWithStats(mask)[2][1:]
    glyphs = [(int(x), int(y), int(x+w), int(y+h)) for x, y, w, h, area in components
              if 4 <= w <= 39 and 7 <= h <= 24 and 21 <= area < 450]
    groups = []
    for x, y, b, t in sorted(glyphs):
        if groups and x-groups[-1][2] <= 6:
            l, top, r, bot = groups.pop()
            groups.append((l, min(top, y), max(r, b), max(bot, t)))
        else:
            groups.append((x, y, b, t))
    for x, y, b, t in groups:
        if not 15 <= b-x <= 52:
            continue
        roi = image[575+y-5:575+t+5, max(0, x-5):b+5]
        for item in line(roi.shape, roi.tobytes()):
            yield OCRText(item.text, item.confidence, (x-4, 575+y-4, b+4, 575+t+4))


def run(pair):
    key, path = pair
    image = image_at(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    # Isolate the troop detector. No hero, pet or event template pass.
    with patch("autococ.hero_state._match", lambda *a, **kw: None):
        for i in range(100):
            frame, params = variation(image, i)
            started = time.perf_counter()
            texts = list(headers(frame))
            with patch("autococ.vision.read_frame", lambda *a: frame):
                battle = reader()._battle_observation(path, texts, "enemy_village")
            slots = [s for s in battle["slots"] if s["kind"] == "troop"]
            try:
                cards = _roster(SimpleNamespace(observations={"battle": battle}))
                safe = all(abs(c["point"][0]-(x*params["scale"]+params.get("dx", 0))) < 25
                           for c, x in zip(cards, (137, 234, 331, 427)))
                verdict = "read" if safe else "unsafe"
            except FlowError:
                verdict = "reject"
            expected = params["expected"]
            outcome = ("unlabelled" if expected == "unlabelled" else "false_accept" if verdict == "unsafe"
                       else verdict if verdict == expected else "false_reject" if verdict == "reject" else "false_accept")
            rows.append(dict(id=key, digest=digest, index=i, group=GROUPS[i//20], **params, outcome=outcome, verdict=verdict,
                             cards=[(s.get("unit_id"), s.get("count")) for s in slots],
                             ms=round((time.perf_counter()-started)*1000)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = [(key, path) for key, path, _ in sources(args.manifest, None)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool, (args.out / "rows.jsonl").open("x") as stream:
        for batch in pool.map(run, inputs):
            rows.extend(batch)
            for row in batch:
                print(json.dumps(row), file=stream)
            stream.flush()
    stats = {g: summarize([r for r in rows if r["group"] == g]) for g in GROUPS}
    stats["all"] = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats["all"])


if __name__ == "__main__":
    main()
