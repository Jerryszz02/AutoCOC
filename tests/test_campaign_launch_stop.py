"""A launch failure is only recoverable when its sole view and the preceding HOME agree."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from autococ import campaign_home_idle as idle, campaign_launch_stop as launch, tool_campaign as c
from autococ.errors import FlowError


RUN = "20260507-232122-123456-abcdefff"
PREV = "20260507-222122-123456-abcdefff"
UID = "a"*32
SOURCE = "f"*64


def transcript(root):
    image = str(root/RUN/"frames"/"00001-launch-home-check.png")
    kinds = ["session_connected", "observation", "acceptance_stop", "task_result"]
    rows = [dict(run=RUN, time=i+50, monotonic=i, frame_number=int(i>0), kind=kind, battle_id=None)
            for i, kind in enumerate(kinds)]
    rows[0].update(transport="mumu_native", client_version="19.32.21", launch_issued=False,
                   launch_requested=False, reused_foreground=False, logical_display_id=3, physical_display_id="display")
    rows[1].update(scene="disconnected", frame=image, confidence=.99, observations={"buttons": [{"text": "重试"}]})
    rows[2].update(reason=launch.recovery.STOP)
    task = dict(task="initialization", status="failed", reason=launch.recovery.STOP, metrics={}, evidence=[image])
    rows[3].update(task)
    single = dict(core_complete=False, recovery=[], recovery_stats=dict(requests=0))
    proof = dict(single_round=single, source_fingerprint_sha256=SOURCE, errors=[], hybrid_ai=dict(records=[]))
    report = dict(run_id=RUN, events_path=str(root/RUN/"events.jsonl"), mode="live", profile="daily",
                  failures=1, battles_completed=0, goals_completed=0, provenance=proof, task_results=[task])
    review = dict(run=RUN, failures=1, counts=dict.fromkeys(kinds, 1), unpaired=[], unknown_inputs=[],
                  returned_inputs=[], calls=[], battles=[])
    return report, rows, review


@pytest.mark.parametrize("fault", [
    "", "tap", "call", "stage", "actions", "initial", "other", "failed", "record", "elapsed", "dup", "account",
    "battle", "probe", "unknown", "completed", "clock", "more", "request", "switched", "cost", "reused", "version",
    "start", "not_view", "evidence", "code", "intent", "order", "terminal",
])
def test_only_one_connection_one_view_and_no_inputs_or_calls(tmp_path, fault):
    report, rows, review = transcript(tmp_path)
    p = report["provenance"]
    if fault == "tap":
        rows.insert(2, dict(rows[1], kind="tap"))
    if fault == "call":
        p["hybrid_ai"]["records"].append({"outcome": "ok"})
    if fault == "stage":
        report["task_results"][0]["task"] = "trial"
    if fault == "actions":
        review["returned_inputs"].append(1)
    if fault == "initial":
        p["single_round"]["initial"] = {"gold": 7}
    if fault == "other":
        rows[-1]["run"] = PREV
    if fault == "failed":
        report["failures"] = 0
    if fault == "record":
        review["counts"].update(search_reserved=1)
    if fault == "elapsed":
        rows[1]["time"] = 1
    if fault == "dup":
        rows.append(rows[1])
    if fault == "account":
        rows[1]["scene"] = "account_in_use"
    if fault == "battle":
        rows[3]["battle_id"] = UID
    if fault == "probe":
        report["mode"] = "dry-run"
    if fault == "unknown":
        review["unknown_inputs"].append(2)
    if fault == "completed":
        p["single_round"]["core_complete"] = True
    if fault == "clock":
        rows[3]["monotonic"] = 0
    if fault == "more":
        report["task_results"].append({})
    if fault == "request":
        p["single_round"]["recovery_stats"]["requests"] += 1
    if fault == "switched":
        p["source_fingerprint_sha256"] = "?"
    if fault == "cost":
        rows[-1]["metrics"] = {"search_cost_gold": 1800}
    if fault == "reused":
        rows[0]["reused_foreground"] = True
    if fault == "version":
        rows[0]["client_version"] = "18.647.2"
    if fault == "start":
        rows[0]["launch_requested"] = True
    if fault == "not_view":
        rows[1]["scene"] = "village"
    if fault == "evidence":
        rows[3]["evidence"] = ["other"]
    if fault == "code":
        rows[2]["reason"] = "different"
    if fault == "intent":
        review["unpaired"].append(3)
    if fault == "order":
        rows[1]["frame_number"] = 2
    if fault == "terminal":
        rows[3]["status"] = "succeeded"
    if fault:
        with pytest.raises(FlowError):
            launch._evidence(tmp_path, RUN, report, rows, review)
    else:
        assert launch._evidence(tmp_path, RUN, report, rows, review) == [3, "display"]


@pytest.mark.parametrize("fault", ["", "sample", "review", "later", "pending", "intent", "reserved", "events",
                                   "plan", "receipt", "previous", "time", "newer", "image", "source", "idle"])
def test_review_binds_latest_result_launch_and_preceding_home(tmp_path, monkeypatch, fault):
    root = tmp_path/"ledger"
    root.mkdir()
    report, events, summary = transcript(root)
    def write(path, value, stamp):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        os.utime(path, (stamp, stamp))
        return c.digest(path)
    stage = "short-3"
    plan = c.slice_for(stage)
    home = root/f"readonly-{UID}"
    image = Path(events[1]["frame"])
    write(image, {}, 51)
    write(root/f"{stage}.reserved.json", {} if fault == "reserved" else plan, 5)
    sample = write(root/f"readonly-{UID}.json", {}, 15)
    home_log = write(home/"events.jsonl", {}, 14)
    old = write(root/f"review-{PREV}/receipt.json", {}, 3)
    claim = dict(reviewed=UID, plan=plan, home=home_log, sample=sample, source=SOURCE,
                 prior=dict(failed=PREV, receipt=old, ended=7))
    if fault == "source":
        claim["source"] = "b"*64
    if fault == "previous":
        claim["prior"]["failed"] = RUN
    if fault == "plan":
        claim["plan"] = c.slice_for("short-2")
    if fault == "sample":
        claim["sample"] = "changed"
    write(root/f"replacement-{PREV}.json", claim, 65 if fault == "time" else 19)
    log = root/RUN/"events.jsonl"
    log.write_text("\n".join(map(json.dumps, events)))
    summary["events_sha256"] = "changed" if fault == "events" else c.digest(log)
    sha = write(root/f"run-{RUN}.json", report, 53)
    summary["report_sha256"] = "changed" if fault == "review" else sha
    write(root/f"retested-{PREV}.json", dict(run=RUN, stage=stage, passed=False), 54)
    folder = root/f"review-{RUN}"
    write(folder/"summary.json", summary, 55)
    unexpected = {"later": root/f"replacement-{RUN}.json", "pending": tmp_path/"single-pending.json",
                  "intent": root/f"home-idle-{RUN}-intent.json", "newer": root/"readonly-later.json",
                  "receipt": folder/"single-pending.json"}.get(fault)
    if unexpected:
        unexpected.touch()
    monkeypatch.setattr(c, "_check_sample", lambda *a: None)
    monkeypatch.setattr(c, "reference_home", lambda: image)
    readings = [{}, dict(observations=dict(resources={"gold": 17})), dict(time=13.)]
    readings[0]["reused_foreground"] = False
    monkeypatch.setattr(launch.defense, "events_for", lambda *a: readings)
    monkeypatch.setattr(launch.defense, "native", lambda *a: SimpleNamespace(screenshot_path=image))
    monkeypatch.setattr(launch.defense, "home", lambda *a: None)
    monkeypatch.setattr(launch, "image_at", lambda p: p)
    def network(view, reference):
        if fault == "image":
            raise FlowError("wrong village")
        assert reference == image
        return [375, 420]
    monkeypatch.setattr(idle, "_network_target", network)
    if fault == "idle":
        def reject(*args):
            raise FlowError("wrong prompt")
        monkeypatch.setattr(idle, "target", reject)
    if fault not in ("", "idle"):
        with pytest.raises(FlowError):
            idle.available(root, RUN)
        return
    idle.available(root, RUN)
    failed = c._failed_scout(root, plan, RUN)
    assert failed["gold"] == failed["searches"] == 0 and failed["retained_cny"] == plan["cny"]
    assert failed["closing_home"] == {"gold": 17} and failed["launch_stop"]["sample"] == UID
    assert failed["receipt"] == c.digest(folder/"summary.json")
    if fault == "idle":
        with pytest.raises(FlowError):
            idle.home_action(SimpleNamespace(), image, dict(launch_stop={"network": False}))
