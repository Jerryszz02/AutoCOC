"""Offline only. Print sanitized steps, never write into the original run."""
import argparse
import json
from pathlib import Path
import sys

from autococ.single_round import ROOT
from autococ.config import OCRConfig
from autococ.daily_replay import Recording, replay
from autococ.errors import AutoCOCError
from autococ.history_resources import history_resources
from autococ.local_navigation import ROUTES
from autococ.vision import ScreenshotRecognizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing events.jsonl")
    parser.add_argument("--archive", type=Path, default=ROOT / "reports", help="Original project frame archive")
    parser.add_argument("--route", choices=sorted(ROUTES.keys() - {"chest"}))
    parser.add_argument("--at", type=int, help="Replay from the input preceding this frame")
    parser.add_argument("--delay-ms", type=int, default=0, help="Inject a change in input timing")
    parser.add_argument("--pixels", action="store_true", help="Also recompute OCR from local originals")
    parser.add_argument("--index", action="store_true", help="List steps without decoding screenshots")
    args = parser.parse_args()
    if not args.index and not args.route:
        parser.error("Specify --index or --route")
    try:
        recording = Recording(args.directory, args.archive)
        if args.index:
            for number, label, scene, controls in recording.steps():
                print(number, label, scene, *controls)
            return 0
        with history_resources():
            reader = None
            if args.pixels:
                reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
                reader.client_version = recording.layout.client_version
            result = replay(recording, args.route, at=args.at, delay_ms=args.delay_ms, reader=reader)
        print(json.dumps(result, indent=2))
        return {"observed": 0, "acknowledged": 0, "diverged": 2, "incomplete": 3}[result["outcome"]]
    except (AutoCOCError, OSError, LookupError, TypeError, ValueError) as exc:
        print("Replay blocked:", str(exc) if isinstance(exc, AutoCOCError) else type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
