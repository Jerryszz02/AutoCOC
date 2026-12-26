"""Repeat changed safety decisions with full-frame OCR, not the component harness."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from autococ.config import OCRConfig
from autococ.errors import FlowError
from autococ.hybrid_battle import _roster
from autococ.hybrid_battle_map import image_at
from autococ.images import read_frame
from autococ.vision import ScreenshotRecognizer
from tool_compare import load
from tool_variants import sources, variation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    old, new = (load(p, "rows.jsonl") for p in (args.baseline, args.current))
    paths = {k:p for k,p,_ in sources(args.manifest, None)}
    if set(old) != set(new) or len(new) != len(paths)*100:
        raise ValueError("Unmatched cases")
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    recognizer = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    recognizer.client_version = "19.32.21"
    counts = Counter()
    with TemporaryDirectory(dir=args.out) as temp, (args.out/"checks.jsonl").open("x") as stream:
        for key, row in new.items():
            if not (old[key]["outcome"] == "false_accept" or
                    (old[key]["outcome"], row["outcome"]) == ("read", "false_reject")):
                continue
            source = paths[key[0]]
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["digest"]:
                raise ValueError("Source mismatch")
            frame, params = variation(image_at(source), key[1])
            if params["expected"] != row["expected"]:
                raise ValueError("Invalid transformation")
            native = read_frame(source).copy()
            if native.shape != (1440, 2560, 3):
                raise ValueError("Unexpected native resolution")
            native[1130:] = cv2.resize(frame[565:], (2560, 310), interpolation=cv2.INTER_NEAREST)
            path = Path(temp)/f"{key[0]}-{key[1]}.png"
            cv2.imencode(".png", native)[1].tofile(path)
            result = recognizer.recognize(path)
            try:
                _roster(result)
                verdict = "read"
            except FlowError:
                verdict = "reject"
            counts[row["expected"]+"_"+verdict] += 1
            print(json.dumps(dict(id=key[0], index=key[1], scene=result.scene,
                                  expected=row["expected"], verdict=verdict)), file=stream, flush=True)
    (args.out/"summary.json").write_text(json.dumps(counts, indent=2))
    print(dict(counts))


if __name__ == "__main__":
    main()
