"""JSON demo using the daily preview queue or one frozen local scout recording."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tomllib

from autococ.battle_timeline import Planner, archived_scout, example_reply, example_scout, inspect_visual_input, VERSION
from autococ.campaign_frames import PROJECT
from autococ.daily_replay import Recording
from autococ.errors import AutoCOCError
from autococ.offline_round import simulate, SCENARIOS
from autococ.routine_config import routine_from_dict
from autococ.timeline_execution import SimClock, SimDevice, execute


def timeline(args):
    scout, elapsed = example_scout(), 1100
    if args.recording:
        recording = Recording(args.recording, args.archive)
        scout, elapsed = archived_scout(recording, args.first, args.at, searches_left=1, round_end=900)
    clock = SimClock(elapsed)
    raw = args.reply.read_bytes() if args.reply else example_reply(scout.request(), scout.deadline)

    def reply(request, deadline):
        clock.ms += args.latency_ms
        return raw

    plan = Planner().decide(scout, reply=reply, current=lambda: scout, now=clock.now, allowed=True)
    report = dict(mode="simulated", protocol=VERSION, formal_acceptance=False, real_requests=0, real_inputs=0,
                  roster_source="archived_troops" if args.recording else "synthetic", projection="example",
                  request=scout.request(), reply=json.loads(raw), decision=plan.kind,
                  preparation_ms=elapsed, latency_ms=args.latency_ms, deadline_ms=round(scout.deadline*1000))
    if args.check_visual:
        frame, _ = recording.snapshot(args.at)
        report["visual_check"] = inspect_visual_input(scout, frame)
    if plan.kind == "attack":
        outcome = execute(plan, SimDevice.for_scout(clock, scout), started=set())
        report.update(status=outcome.status, counts=outcome.counts(), zero_ms=outcome.zero_ms,
                      events=[asdict(event) for event in outcome.events])
    else:
        report.update(status="no_attack", events=[])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="normal")
    parser.add_argument("--routine", type=Path, help="Local TOML routine to preview")
    parser.add_argument("--timeline", action="store_true", help="Show the request, fixed reply and each receipt")
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--archive", type=Path, default=PROJECT)
    parser.add_argument("--first", type=int, help="First sighting of this opponent")
    parser.add_argument("--at", type=int, help="End of a stable pair of scout frames")
    parser.add_argument("--check-visual", action="store_true", help="Check strict local redaction, save no images")
    parser.add_argument("--reply", type=Path, help="Fixed JSON model double")
    parser.add_argument("--latency-ms", type=int, default=1900)
    args = parser.parse_args()
    if args.timeline and (args.routine or args.scenario != "normal"):
        parser.error("--timeline cannot be mixed with a daily scenario")
    if (args.check_visual or args.first or args.at) and not args.recording:
        parser.error("Scout frame options require a recording")
    if args.recording and (not args.first or not args.at):
        parser.error("--recording requires --first and --at")
    if args.latency_ms < 0 or not args.timeline and (args.reply or args.recording or args.latency_ms != 1900):
        parser.error("Use --timeline with nonnegative simulated latency")
    try:
        if args.timeline:
            result = timeline(args)
        else:
            routine = None
            if args.routine:
                routine = routine_from_dict(tomllib.loads(args.routine.read_text("utf8"))["routine"])
            result = simulate(routine, scenario=args.scenario)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] in ("complete", "no_attack") else 2
    except (AutoCOCError, OSError, LookupError, TypeError, ValueError) as exc:
        print("Simulation blocked:", str(exc) if isinstance(exc, AutoCOCError) else type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
