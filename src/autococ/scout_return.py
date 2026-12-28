"""One explicit return from a settled, undeployed first scout with disputed loot."""
from dataclasses import replace
from pathlib import Path
import json
import re
from uuid import uuid4

from . import campaign_defense as defense, campaign_recovery as recovery, tool_campaign as campaign
from .campaign_frames import RUN, frame_directory, verify_frames
from .campaign_recovery import _need
from .combat import _unverified_scout_amount
from .hybrid_acceptance import _save
from .queue_lock import run_lock
from .returned_ground import _origin
from .scene import SceneSnapshot
from .scout_review import AMOUNT_DISPUTE, Evidence
from .single_round import PRICE

STAGE = "scout-return"
REASON = "Leave zero-loot defeat after disputed first scout"


def proof(root, run, marker):
    _need(re.fullmatch(RUN, run))
    folder = root/f"review-{run}"
    report, log = root/f"run-{run}.json", root/run/"events.jsonl"
    data = campaign.read(report)
    review = campaign.read(folder/"summary.json")
    provenance = data["provenance"]
    source, summary = provenance["source_fingerprint_sha256"], provenance["single_round"]
    launch, trial = data["task_results"]
    m = trial["metrics"]
    initial = summary["initial"]
    _need(review["run"] == data["run_id"] == run and data["events_path"] == str(log)
          and review["report_sha256"] == campaign.digest(report) and review["events_sha256"] == campaign.digest(log)
          and review["returned_inputs"] == [1, 2, 3] and not review["unknown_inputs"] and not review["unpaired"]
          and data["mode"] == "live" and data["profile"] == "daily" and data["failures"] == 1
          and data["battles_completed"] == data["goals_completed"] == 0
          and not provenance["errors"] and provenance["hybrid_ai"]["records"] == []
          and re.fullmatch("[a-f0-9]{64}", source) and summary["completed"] == ["launch"]
          and summary["core_complete"] is False and summary["final"] is None
          and (launch["task"], launch["status"]) == ("launch", "succeeded")
          and (trial["task"], trial["status"], trial["reason"]) == ("trial", "failed", AMOUNT_DISPUTE)
          and m["strategy"] == "edrag_hybrid" and m["receipt_kind"] == "battle" and m["battle_id"]
          and m["resources_before"] == initial and m["inventory_reconciled"] is False
          and m["deployment"] is None and not m.get("returned_home") and not m.get("battle_reward")
          and m["searches"] == [] and m["search_count"] == 0 and m["search_cost_gold"] is None
          and m["confirmed_search_cost_gold"] == m["search_cost_elixir"] == m["search_cost_dark_elixir"] == 0
          and m["settlement_observed"] is None and initial["gold"] >= PRICE)
    _, origin = _origin(root, run, source)
    first = json.loads(log.read_bytes().splitlines()[0])
    display = [first["logical_display_id"], str(first["physical_display_id"])]
    events = defense.events_for(root/run, dict(display=display), 0)
    verify_frames(root/run, events)
    _need(not first["reused_foreground"] and events[-1]["kind"] == "task_result"
          and events[-2]["kind"] == "observation" and sum(e["kind"] == "session_connected" for e in events) == 1)
    views = [e for e in events if e["kind"] == "observation"]
    controls = [e for e in events if e["kind"] not in {
        "observation", "single_checkpoint", "task_result", "session_connected"}]
    _need(all(e["battle_id"] == m["battle_id"] for e in controls)
          and all(a["frame_number"] == i for i, a in enumerate(views, 1)))
    audit = Evidence(frame_directory(root/run), views, controls)
    _need([v["scene"] for v in views[-4:]] == ["enemy_village"]*4
          and not any(v["scene"] in ("battle", "enemy_village", "settlement") for v in views[:-4]))
    for scene, name in (("village", "attack"), ("search", "find_match_regular"), ("training", "attack")):
        if scene == "training":
            audit.reserve(1)
        view = audit.views[audit.controls[0]["frame"]]
        _need(view["battle_id"] == m["battle_id"])
        if scene == "village":
            snap = SceneSnapshot(scene, view["confidence"], Path(view["frame"]), view["observations"])
            defense.home(snap, campaign.reference_home().read_bytes(), initial)
        if scene == "search":
            _need(view["observations"]["search_cost_gold"] == PRICE and view["observations"]["mode"] == "regular")
        audit.tap(scene, name)
    for i, v in enumerate(views[-4:]):
        frame = audit.snapshot(v["frame"], "enemy_village")
        _need(frame.observations["battle"]["phase"] == "scout"
              and frame.observations["search_cost_gold"] == PRICE
              and v["battle_id"] == m["battle_id"] and _unverified_scout_amount(frame) is (i != 2))
        if i < 2:
            reread = audit.take("scout_amount_reread")
            _need(reread["frame"] == v["frame"] and reread["attempt"] == i+1)
        if i < 3:
            camera = audit.take("scout_camera_readiness")
            _need(camera["frame"] == v["frame"] and not camera["ready"] and not camera["cloud"]["obscured"])
    _need(not audit.controls and audit.input_id == 3)
    return dict(run=run, source=source, origin=origin, display=display, initial=initial,
                final=dict(initial, gold=initial["gold"]-PRICE), report=review["report_sha256"],
                events=review["events_sha256"], pending=marker, scout_frames=audit.hashes, ended=events[-1]["time"])


def point(frame, final):
    obs = frame.observations
    data = obs["settlement"]
    _need(frame.scene == "settlement" and .9 <= frame.confidence <= 1
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus"))
          and not re.search(recovery.UNSAFE + "|领取|宝箱|奖励", "".join("".join(r["text"].split()) for r in obs["ocr"]))
          and data["evidence"]["layout"] == "regular_defeat_gold_elixir_only_v1"
          and data["percentage"] == data["stars"] == 0 and not data["event_reward"]
          and data["loot"] == data["bonus"] == dict.fromkeys(recovery.HUD, 0)
          and [b["name"] for b in obs["buttons"]] == ["return_home"])
    rows = obs["ocr"]
    recovery._one(rows, "失败", (545, 175, 745, 260))
    recovery._one(rows, "0[%％]", (570, 95, 715, 145))
    for key, box in recovery.HUD.items():
        amount = recovery._one([r for r in rows if recovery._box_in(r["bbox"], box)], "[0-9]{1,9}", box)
        _need(int("".join(amount["text"].split())) == final[key])
    button = obs["buttons"][0]
    row = recovery._one(rows, "回营|回村|返回", (570, 580, 708, 660))
    x, y, r, b = row["bbox"]
    center = [(x+r)//2, (y+b)//2]
    _need(button["text"] == row["text"] and tuple(button["bbox"]) == tuple(row["bbox"])
          and .95 <= button["confidence"] <= 1 and list(button["point"]) == center)
    return center


class ReturnSession(recovery.ReconnectSession):
    def tap(self, snapshot, target, *, reason):
        _need(reason == REASON and snapshot is self.last_snapshot and snapshot.scene == "settlement"
              and target == self.authorized_point)
        recovery.GameSession.tap(self, snapshot, target, reason=reason)


def available(root, run):
    folder = root/f"review-{run}"
    _need(not any((folder/f"{STAGE}-{suffix}.json").exists() for suffix in ("intent", "returned")))
    return recovery.pending(root, run)


def verify_return(folder, evidence, *, recognize):
    """Bind both zero-loot screens and the single acknowledged input to this interruption."""
    path = folder/f"{STAGE}-intent.json"
    saved = campaign.read(path)
    source = saved["evidence"]["recovery_source"]
    _need(re.fullmatch("[a-f0-9]{64}", source)
          and saved["evidence"] == dict(evidence, recovery_source=source)
          and re.fullmatch(STAGE+"-[a-f0-9]{32}", saved["session"]))
    directory = folder/saved["session"]
    ack = folder/f"{STAGE}-returned.json"
    events = defense.events_for(directory, evidence, evidence["ended"])
    log = directory/"events.jsonl"
    _need(campaign.read(ack) == dict(intent=campaign.digest(path), events=campaign.digest(log))
          and not events[0]["reused_foreground"]
          and [e["kind"] for e in events] == ["session_connected", "observation", "observation",
                                              "tap", "input_prepared", "input_returned"])
    if recognize:
        reader = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
        reader.client_version = "19.32.21"
    items = []
    for index in (1, 2):
        frame = defense.native(directory, events[index], index, STAGE)
        target = point(frame, evidence["final"])
        if recognize:
            _need(point(reader.recognize(frame.screenshot_path), evidence["final"]) == target)
        items.append(dict(sha256=campaign.digest(frame.screenshot_path), point=target,
                          captured=frame.observations["observed_at_monotonic"]))
    center = defense.pair(items)
    tap, prepared, returned = events[3:]
    _need(saved["frames"] == items and tap["reason"] == REASON and tap["scene"] == "settlement"
          and tap["frame"] == events[2]["frame"] and tap["point"] == center
          and returned["simulated"] is False
          and all((e["input_id"], e["operation"], e["point"]) == (1, "tap", [2*n for n in center])
                  for e in (prepared, returned)))
    return dict(session=saved["session"], source=source, intent=campaign.digest(path),
                returned=campaign.digest(ack), events=campaign.digest(log),
                frames=[item["sha256"] for item in items], ended=returned["time"])


def leave(session, root, evidence):
    run = evidence["run"]
    folder = root/f"review-{run}"
    frames = []
    for _ in range(2):
        session.check_device()
        frame = session.observe(STAGE)
        session._validate_snapshot(frame)
        frames.append(dict(sha256=campaign.digest(frame.screenshot_path), point=point(frame, evidence["final"]),
                           captured=frame.observations["observed_at_monotonic"]))
    target = defense.pair(frames)
    _need(available(root, run) == evidence["pending"])
    path = folder/f"{STAGE}-intent.json"
    _save(path, dict(evidence=evidence, session=session.directory.name, frames=frames))
    session.authorized_point = target.copy()
    session.tap(frame, target, reason=REASON)
    _need(session.action_count == 1 and not session._uncertain_input and recovery.pending(root, run) == evidence["pending"])
    _save(folder/f"{STAGE}-returned.json", dict(intent=campaign.digest(path), events=campaign.digest(session.events_path)))
    return dict(stage=STAGE, run=run, pending=True, inputs=1, requests=0)


def run(path, reviewed, *, live, check_ledger):
    _need(reviewed and re.fullmatch(RUN, reviewed) and live != check_ledger)
    root = campaign.directory()
    cfg, _ = campaign.prior._config(path, "board", live=live, allow_redacted=False)
    cfg = replace(cfg, runtime=replace(cfg.runtime, report_dir=root, screenshot_dir=root/"frames"))
    checks = recovery.offline(cfg)
    _need(checks["blockers"] == ["存在未核清的操作"] and checks["fingerprint"])
    campaign.historical(campaign.prior._campaign_directory())
    with run_lock():
        evidence = proof(root, reviewed, available(root, reviewed))
        if not live:
            return dict(stage=STAGE, device=False, pending=True, inputs=0, requests=0, checks=dict(blockers=[]))
        evidence["recovery_source"] = checks["fingerprint"]
        reader = recovery._Reader(cfg)
        folder = root/f"review-{reviewed}"
        session = ReturnSession.connect(cfg, reader.adb, reader.serial, folder/f"{STAGE}-{uuid4().hex}", launch=False)
        try:
            session.reader = reader
            session.expected = evidence["display"]
            return leave(session, root, evidence)
        finally:
            session.close()
