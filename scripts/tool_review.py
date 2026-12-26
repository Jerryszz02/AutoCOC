"""Read a saved daily report and its event log without controlling a device."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def times(values):
    valid = [v for v in values if type(v) in (int, float) and math.isfinite(v) and v >= 0]
    if not valid:
        return None
    return dict(n=len(valid), cold=valid[0], median=statistics.median(valid),
                p95=sorted(valid)[math.ceil(.95*len(valid))-1], worst=max(valid))


def timeline(report, events):
    """Intent and transport completion are not inferred from later observations."""
    provenance = report["provenance"]
    counts = Counter()
    pending = {}
    returned = set()
    unknown = set()
    frames = []
    rows = []
    latest = None
    start = first_input = None
    for e in events:
        kind = e["kind"]
        counts[kind] += 1
        if e.get("run", report["run_id"]) != report["run_id"]:
            raise ValueError("Unrelated run")
        if kind == "observation":
            frames.append(e["observations"])
            latest = Path(e["frame"]).name
        if kind == "battle_candidate":
            counts["eligible"] += e["decision"]["should_attack"] is True
            if e["decision"]["should_attack"]:
                start = e.get("monotonic")
                first_input = None
        if kind in {"input_prepared", "input_returned", "input_unknown"}:
            index = e["input_id"]
            signature = (e["operation"], e["point"])
            if kind == "input_prepared":
                if index in pending or index in returned or index in unknown:
                    raise ValueError("Duplicate input")
                pending[index] = signature
            elif pending.get(index) != signature:
                raise ValueError("Mismatched input")
            else:
                pending.pop(index)
                if kind == "input_unknown":
                    unknown.add(index)
                else:
                    returned.add(index)
        if kind == "tap" and str(e.get("reason", "")).startswith(("Place hybrid ", "Place selected troop")):
            counts["placement_intents"] += 1
            if start is not None and first_input is None and e.get("monotonic") is not None:
                first_input = e["monotonic"] - start
        rows.append(dict(kind=kind, frame=latest, **{k: e[k] for k in (
            "monotonic", "input_id", "point", "operation", "battle_id", "candidate", "scene",
            "cost", "batch", "before_count", "after_count", "converged", "missing") if k in e}))
    calls = provenance.get("hybrid_ai", {}).get("records", [])
    summary = provenance.get("single_round", {})
    battles = [t["metrics"] for t in report["task_results"] if t["metrics"].get("receipt_kind") == "battle"]
    receipts = []
    for m in battles:
        d = m.get("deployment") or {}
        receipts.append(dict(strategy=m.get("strategy"), searches=m.get("search_count"),
            cost=m.get("search_cost_gold"), inventory=m.get("inventory_reconciled"), home=m.get("returned_home"),
            confirmed=d.get("deployed_units"), attempts=d.get("attempted_placements"),
            issued=d.get("issued_placements"), complete=d.get("completed"),
            direction=d.get("direction"), funnel=d.get("funnel"),
            decision_sec=d.get("decision_sec"), ready_sec=d.get("opening_ready_sec"),
            net=m.get("inventory_delta"), overflow={k: v for k, v in m.items() if k.startswith("overflow_")}))
    info = dict(run=report["run_id"], mode=report["mode"], failures=report["failures"],
                first_failure=next((i for i,t in enumerate(report["task_results"]) if t["status"] == "failed"), None),
                counts=counts, unpaired=list(pending), unknown_inputs=sorted(unknown),
                returned_inputs=sorted(returned),
                transport="recorded" if returned and not (pending or unknown) else "unknown",
                calls=[{k:r[k] for k in ("kind", "outcome", "phase", "transport_started", "battle_id",
                    "opponent", "window_ms", "prepared_ms", "first_body_ms", "elapsed_ms", "reserved_cny") if k in r}
                    for r in calls], model_ms=times([r.get("elapsed_ms") for r in calls]),
                timing_sec={k: times([f.get(k) for f in frames]) for k in (
                    "capture_elapsed_sec", "recognition_elapsed_sec", "observation_elapsed_sec")},
                last_candidate_first_placement_intent_sec=first_input, battles=receipts, net=summary.get("net"))
    return info, rows


def review(path, out):
    raw = path.read_bytes()
    report = json.loads(raw)
    run = report["run_id"]
    if not re.fullmatch(r"\d{8}-\d{6}-\d{6}-[0-9a-f]{8}", run) or path.name != f"run-{run}.json":
        raise ValueError("Invalid run identifier")
    events = path.parent/run/"events.jsonl"
    if events.resolve() != Path(report["events_path"]).resolve():
        raise ValueError("Unrelated event log")
    log = events.read_bytes()
    info, rows = timeline(report, (json.loads(line) for line in log.splitlines()))
    info.update(report_sha256=hashlib.sha256(raw).hexdigest(), events_sha256=hashlib.sha256(log).hexdigest())
    out.mkdir(parents=True, exist_ok=False)
    (out/"summary.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf8")
    with (out/"timeline.jsonl").open("x", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.report, args.out)
