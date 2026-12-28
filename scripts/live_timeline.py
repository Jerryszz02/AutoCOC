"""Invoke one live acceptance step. Default is an offline check."""
import argparse
import json
from pathlib import Path
import sys

from autococ.campaign_cpu import performance_cores
from autococ.live_acceptance import free, run
from autococ.tool_campaign import STEPS


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("menu", "games", "daily", *STEPS))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--reconcile", metavar="NNN", help="Review saved evidence only. Never repeat an input.")
    parser.add_argument("--allow-diagram", action="store_true")
    args = parser.parse_args()
    config, output = args.config.resolve(), args.output.resolve()
    if args.reconcile:
        from autococ.timeline_ledger import reconcile
        if args.stage not in STEPS or args.live or args.allow_diagram:
            parser.error("Reconciliation is offline, for a single battle stage only")
        result = reconcile(output, args.reconcile, stage=args.stage)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.stage == "daily":
        from autococ.live_daily import advance
        if args.allow_diagram:
            parser.error("Daily checkpoints forbid model access")
        with performance_cores():
            result = advance(config, output, live=args.live)
    elif args.stage in ("menu", "games"):
        if not args.live or args.allow_diagram:
            parser.error("Free walk requires --live and forbids model access")
        result = free(config, output, args.stage)
    else:
        if args.live and (args.allow_diagram == args.stage.startswith("old-")):
            parser.error("Only the new planner requires --allow-diagram")
        with performance_cores():
            result = run(config, output, args.stage, live=args.live)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("passed", True) else 2


if __name__ == "__main__":
    sys.exit(main())
