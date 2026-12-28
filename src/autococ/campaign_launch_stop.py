"""Prove a connection failure before launch and bind its one safe HOME recovery."""
import json
from pathlib import Path
import re

from . import campaign_defense as defense, campaign_recovery as recovery, tool_campaign as c
from .campaign_recovery import _need
from .hybrid_battle_map import image_at
from .scene import SceneSnapshot


def _evidence(root, run, report, events, summary):
    """No task, input, model call or search could precede this first observation."""
    data = report["provenance"]
    single = data["single_round"]
    tasks = report["task_results"]
    kinds = ["session_connected", "observation", "acceptance_stop", "task_result"]
    _need(report["run_id"] == run and report["events_path"] == str(root/run/"events.jsonl")
          and report["mode"] == "live" and report["profile"] == "daily" and report["failures"] == 1
          and report["battles_completed"] == report["goals_completed"] == 0
          and not data["errors"] and data["hybrid_ai"]["records"] == []
          and re.fullmatch("[0-9a-f]{64}", data["source_fingerprint_sha256"])
          and single["core_complete"] is False and not single["recovery"]
          and single["recovery_stats"]["requests"] == 0
          and not any(k in single for k in ("initial", "final", "net", "completed"))
          and len(tasks) == 1 and [e["kind"] for e in events] == kinds
          and [e["frame_number"] for e in events] == [0, 1, 1, 1]
          and all(e["run"] == run and e["battle_id"] is None for e in events)
          and all(a["time"] <= b["time"] and a["monotonic"] <= b["monotonic"]
                  for a, b in zip(events, events[1:])))
    conn, view, stop, end = events
    task = tasks[0]
    _need(conn["transport"] == "mumu_native" and conn["client_version"] == "19.32.21"
          and not conn["launch_issued"] and not conn["launch_requested"] and not conn["reused_foreground"]
          and task["task"] == end["task"] == "initialization" and task["status"] == end["status"] == "failed"
          and task["metrics"] == end["metrics"] == {} and task["evidence"] == end["evidence"] == [view["frame"]]
          and task["reason"] == end["reason"] == stop["reason"] == recovery.STOP
          and view["scene"] == "disconnected" and summary["run"] == run and summary["failures"] == 1
          and summary["counts"] == dict.fromkeys(kinds, 1)
          and all(summary[k] == [] for k in ("unpaired", "unknown_inputs", "returned_inputs", "calls", "battles")))
    return [conn["logical_display_id"], str(conn["physical_display_id"])]


def review(root, run, *, recognize=False):
    from .campaign_home_idle import _network_target, target
    from .returned_ground import _origin

    _need(re.fullmatch(c.RUN, run))
    folder = root/f"review-{run}"
    path, log, audit = root/f"run-{run}.json", root/run/"events.jsonl", folder/"summary.json"
    _need(all(p.resolve() == p and p.is_file() for p in (path, log, audit))
          and not any(p.exists() or p.is_symlink() for p in (folder/"receipt.json", folder/"single-pending.json")))
    report = c.read(path)
    summary = c.read(audit)
    _need(summary["events_sha256"] == c.digest(log) and summary["report_sha256"] == c.digest(path))
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    display = _evidence(root, run, report, events, summary)
    source = report["provenance"]["source_fingerprint_sha256"]
    stage, origin = _origin(root, run, source, short_retest=True)
    plan = c.slice_for(stage)
    _need(not plan["games"] and plan["strategy"] == "edrag_hybrid")
    claim_path = root/f"replacement-{origin['previous']}.json"
    claim = c.read(claim_path)
    uid = claim["reviewed"]
    c._check_sample(root, uid, source)
    home = root/f"readonly-{uid}"
    home_log = home/"events.jsonl"
    readonly = root/f"readonly-{uid}.json"
    _need(home_log.resolve() == home_log and claim["home"] == c.digest(home_log)
          and claim["sample"] == c.digest(readonly))
    rows = defense.events_for(home, dict(display=display), claim["prior"]["ended"])
    _need(len(rows) == 3 and not rows[0]["reused_foreground"]
          and rows[-1]["time"] <= readonly.stat().st_mtime <= claim_path.stat().st_mtime <= events[0]["time"])
    account = c.reference_home().read_bytes()
    if recognize:
        rec = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
        rec.client_version = "19.32.21"
    balances = rows[1]["observations"]["resources"]
    for i in (1, 2):
        frame = defense.native(home, rows[i], i, "readonly")
        defense.home(frame, account, balances)
        if recognize:
            for image in (frame.screenshot_path, root/f"readonly-{uid}-{i-1}.png"):
                defense.home(rec.recognize(image), account, balances)
    reference = image_at(frame.screenshot_path)
    view = events[1]
    image = Path(view["frame"])
    c.verify_frames(root/run, events)
    _need(image.name == "00001-launch-home-check.png")
    first = SceneSnapshot(view["scene"], view["confidence"], image, view["observations"])
    network = any(b.get("text") == "重试" for b in first.observations["buttons"])
    check = _network_target if network else target
    point = check(first, reference)
    if recognize:
        _need(check(rec.recognize(image), reference) == point)
    proof = dict(origin=origin, sample=uid, frame=c.digest(image), network=network)
    failed = dict(failed=run, source=source, receipt=c.digest(audit), ended=events[-1]["time"], searches=0,
                  gold=0, retained_cny=plan["cny"], launch_stop=proof, display=display, closing_home=balances)
    return stage, failed, reference


def home_info(failed):
    return dict(reviewed=failed["failed"], display=failed["display"], balances=failed["closing_home"],
                receipt=failed["receipt"], launch_stop=failed["launch_stop"], closed=failed["ended"])
