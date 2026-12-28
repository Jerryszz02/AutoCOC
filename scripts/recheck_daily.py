"""Offline comparison of archived return pairs. No campaign admission or ledger writes."""
import argparse
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import re
import sys
import time

from autococ import tool_campaign as campaign
from autococ.campaign_frames import RUN
from autococ.config import OCRConfig
from autococ.errors import AutoCOCError, FlowError
from autococ.history_resources import history_resources
from autococ.single_round import inventory, PRICE, ROOT
from autococ.vision import ScreenshotRecognizer


def require(condition):
    if not condition:
        raise FlowError("Missing or inconsistent archived return evidence")


def fingerprint(reference):
    paths = {reference, Path(__file__), ROOT / "pyproject.toml"}
    for folder in (ROOT / "src/autococ", ROOT / "assets", Path(util.find_spec("rapidocr").origin).parent / "models"):
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    digest = hashlib.sha256()
    digest.update(sys.version.encode())
    digest.update(repr(sorted((d.name, d.version) for d in metadata.distributions())).encode())
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(campaign.digest(path).encode())
    return digest.hexdigest()


def recheck(directories, *, reference, rules, cache, reader, full=False):
    """Always rebuild amounts from originals. Only OCR of previously agreed pairs is reusable."""
    previous, chain = "", rules
    rows = []
    for directory in directories:
        root, run = directory.parent, directory.name
        require(re.fullmatch(RUN, run) and run > previous)
        previous = run
        folder = root / f"review-{run}"
        receipt, pending = folder / "receipt.json", folder / "single-pending.json"
        report, events = root / f"run-{run}.json", directory / "events.jsonl"
        require(all(p.is_file() and p.resolve() == p for p in (receipt, pending, report, events, reference)))
        review = json.loads(receipt.read_bytes())
        record = json.loads(report.read_bytes())
        provenance = record["provenance"]
        single = provenance["single_round"]
        require(review["run"] == record["run_id"] == run and provenance["client_version"] == "19.32.21"
                and provenance["effective_config_sha256"] and provenance["source_fingerprint_sha256"]
                and review["initial"] == single["initial"] and review["final"] == single["final"]
                and review["gems_spent"] == 0 and review["report_sha256"] == campaign.digest(report)
                and review["events_sha256"] == campaign.digest(events)
                and review["pending_sha256"] == campaign.digest(pending)
                and json.loads(pending.read_bytes()) == dict(run=run, action="battle"))
        metrics, = [r["metrics"] for r in record["task_results"] if r["metrics"].get("receipt_kind") == "battle"]
        require(review["paid_searches"] == metrics["search_count"]
                and review["game_gold"] == metrics["search_cost_gold"] == review["paid_searches"] * PRICE)
        campaign.verify_ledger(metrics, single)
        home = review["home"]
        require(len(home) == 2 and home[0]["sha256"] != home[1]["sha256"])
        pair = []
        for i, item in enumerate(home, 1):
            image = folder / item["file"]
            require(re.fullmatch(rf"return-{i}-[0-9]+\.png", item["file"])
                    and image.resolve() == image and image.is_file() and campaign.digest(image) == item["sha256"])
            pair.append(image)
        # Any change to this run (including its verified source digests) also
        # invalidates the dependent suffix. No user data is stored in a marker.
        chain = hashlib.sha256((chain + campaign.digest(receipt)).encode()).hexdigest()
        marker = cache / chain
        reuse = not full and marker.is_file() and marker.read_bytes() == chain.encode()
        if not reuse:
            for image in pair:
                snapshot = reader.recognize(image)
                campaign.account(snapshot, reference)
                require(inventory(snapshot) == single["final"])
            cache.mkdir(exist_ok=True, parents=True)
            marker.write_bytes(chain.encode())
        rows.append(dict(reused=reuse, paid_searches=review["paid_searches"], gold=review["game_gold"],
                         archived_pass=review["passed"], gems=0, balances_agree=True))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="Ordered runs with a reviewed return pair")
    parser.add_argument("--full", action="store_true", help="Force re-recognition of both return frames")
    args = parser.parse_args()
    start = time.monotonic()
    try:
        with history_resources():
            ref = campaign.reference_home()
            reader = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
            reader.client_version = "19.32.21"
            rows = recheck([d.absolute() for d in args.directories], reference=ref, rules=fingerprint(ref),
                           cache=ROOT / "reports" / "return-checks", reader=reader, full=args.full)
        print(json.dumps(dict(rows=rows, elapsed=round(time.monotonic()-start, 3), formal_acceptance=False,
                              scope="archived return inventory only"), indent=2))
    except (AutoCOCError, OSError, LookupError, ValueError, TypeError) as exc:
        print("Archived return check blocked:", type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
