"""Independent public-label controls, never encode or transmit a frame."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from autococ.hybrid_battle_map import image_at
from autococ.hybrid_redaction import PublicLabelUncertain, private_battle_crop
from tool_replay import sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    counts = Counter()
    with (args.out/"labels.jsonl").open("x") as log:
        for seed, (key, path, _) in enumerate(sources(args.manifest, None), 1):
            frame = image_at(path)
            rng = np.random.default_rng(seed)
            heading = np.full((25, 100, 3), 18, np.uint8)
            strokes = rng.integers(0, 2, (5, 32), dtype=np.uint8).repeat(3, 0).repeat(3, 1)
            heading[4:19, 2:98][strokes != 0] = (218, 247, 255)
            for i in range(10):
                factor = .405 + .021*i
                patch = cv2.resize(heading, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
                h, w = patch.shape[:2]
                x, y = int(rng.integers(340, 910)), int(rng.integers(175, 460))
                image = frame.copy()
                image[38:63, 65:165] = heading
                image[y:y+h, x:x+w] = patch
                cx = x+w//2
                image[y-20:y, cx-9:cx+9] = (195, 20, 226)
                row = dict(id=key, seed=seed, scale=factor, box=[x, y, x+w, y+h])
                for mode in ("public", "strict"):
                    try:
                        crop = private_battle_crop(image, [((62, 38, 168, 63), "")],
                                                   (100, 110, 1180, 528), public_names=mode == "public")
                        hidden = (not crop[y-110:y+h-110, x-100:x+w-100].any()
                                  and not crop[y-130:y-110, cx-109:cx-91].any())
                        row[mode] = "masked" if hidden else "visible"
                    except PublicLabelUncertain:
                        row[mode] = "blocked"
                    counts[mode+"_"+row[mode]] += 1
                print(json.dumps(row), file=log)
    (args.out/"summary.json").write_text(json.dumps(counts, indent=2))
    print(dict(counts))


if __name__ == "__main__":
    main()
