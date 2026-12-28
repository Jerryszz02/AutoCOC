"""One free exit from a league recap that replaced the regular battle menu."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np

from . import campaign_defense as defense, campaign_recovery as recovery, tool_campaign as c
from .campaign_recovery import _need
from .home_evidence import home_navigation_verified
from .home_welcome import item, verify_action
from .hybrid_acceptance import _save
from .hybrid_battle_map import image_at
from .hybrid_samples_capture import _Reader
from .queue_lock import live_guard, run_lock
from .scene import SceneSnapshot
from .single_round import inventory

STAGE = "league-return"
CLOSE = "Close verified league recap over battle menu"
RELOAD = "Reload verified idle interruption over league recap"
TIMEOUT = "Expected ['search'] before deadline; frame="
# All text is confined to these regions. The only actionable region is the X.
WORD = r"[一-鿿]"
FIELDS = (
    ("X", (1208, 44, 1266, 100)),
    ("联赛"+WORD+"{2}", (251, 54, 369, 104)),
    (WORD+"{3}", (575, 54, 685, 104)),
    (WORD+"{2}部落", (893, 54, 1029, 104)),
    (WORD+"{2}联赛"+WORD+"{6}", (485, 148, 787, 203)),
    (WORD+"{2}联赛奖励"+WORD+"{5}[！!。.]", (485, 180, 787, 239)),
    (r"[0-9]{2}", (635, 400, 794, 516)),
    (WORD+"{2}", (600, 518, 699, 570)),
    ("返回", (140, 570, 255, 645)),
    ("下一页", (1016, 570, 1161, 645)),
)
ANCHORS = ((1210, 45, 1267, 98), (260, 50, 366, 97), (570, 52, 675, 99), (895, 48, 1025, 97),
           (143, 580, 245, 625), (1030, 580, 1140, 632))


def panel(frame, *, entering=False):
    """Recognize the static recap and measure its red button and white cross."""
    obs = frame.observations
    _need(frame.scene in ("unknown", "league_recap") and not obs["buttons"]
          and tuple(obs["source_resolution"]) == (2560, 1440) and tuple(obs["baseline_resolution"]) == (1280, 720)
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement", "request_dialog")))
    rows = obs["ocr"]
    fields = FIELDS[:7]+FIELDS[8:] if entering and len(rows) == 9 else FIELDS
    _need(len(rows) == len(fields))
    text = []
    for pattern, box in fields:
        row, = [r for r in rows if recovery._box_in(r["bbox"], box)]
        word = "".join(row["text"].split())
        _need(.95 <= row["confidence"] <= 1 and re.fullmatch(pattern, word))
        text.append(word)
    _need(not re.search(recovery.UNSAFE+"|花费|领取|消耗|聊天|重连|续期|商店|升级|折扣", "".join(text)))
    crop = image_at(frame.screenshot_path)[50:95, 1215:1260]
    red = cv2.inRange(crop, (0, 0, 168), (100, 102, 255))
    boxes = [cv2.boundingRect(contour) for contour in
             cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
    x, y, w, h = next((box for box in boxes if box[2] > 40 and box[3] > 39), (0, 0, 0, 0))
    yy, xx = np.where(crop.min(axis=2) > 200)
    _need(41 <= w <= 45 and 40 <= h <= 45 and 710 <= cv2.countNonZero(red) <= 855
          and 290 <= len(yy) <= 361 and ((abs(yy-xx) <= 4) | (abs(yy+xx-44) <= 4)).mean() >= .70)
    return [1215+x+w//2, 50+y+h//2], text


def target(frame, reference):
    old, text = reference
    image = image_at(frame.screenshot_path)
    if frame.scene == "disconnected":
        point = recovery.reload_point(frame)
        defense.match(image, old, ANCHORS, dim=True)
        return point, RELOAD
    _need(frame.scene == "league_recap" and .95 <= frame.confidence <= 1)
    point, labels = panel(frame)
    _need(labels == text)
    defense.match(image, old, ANCHORS)
    return point, CLOSE


class LeagueRecognizer(recovery.ScreenshotRecognizer):
    def recognize(self, path, **options):
        _need(self.client_version == "19.32.21")
        frame = super().recognize(path, **options)
        if frame.scene == "unknown":
            panel(frame)
            return replace(frame, scene="league_recap", confidence=min(r["confidence"] for r in frame.observations["ocr"]))
        return frame


def _timeline(report, events, summary, run):
    """Admit exactly one acknowledged attack-menu input and no paid operation."""
    launch, trial = report["task_results"]
    data = report["provenance"]
    single, metrics = data["single_round"], trial["metrics"]
    control = [e for e in events if e["kind"] != "observation"]
    views = [e for e in events if e["kind"] == "observation"]
    _need([e["kind"] for e in control] == ["session_connected", "single_checkpoint", "task_result",
          "single_checkpoint", "tap", "input_prepared", "input_returned", "task_result"])
    conn, checkpoint, first, start, tap, prep, ack, last = control
    _need(events[0] == conn and events[-2:] == [views[-1], last] and first["status"] == launch["status"] == "succeeded"
          and first["task"] == launch["task"] == checkpoint["task"] == "launch"
          and checkpoint["state"] == "confirmed" and checkpoint["balances"] == single["initial"]
          and start["task"] == "battle" and start["state"] == "started" and start["completed"] == ["launch"]
          and trial["task"] == "trial" and trial["status"] == "failed" and trial["reason"] == TIMEOUT+views[-1]["frame"]
          and all(last[k] == trial[k] for k in ("task", "status", "reason", "metrics", "evidence"))
          and report["run_id"] == run and report["failures"] == 1 and report["mode"] == "live"
          and report["profile"] == "daily" and report["battles_completed"] == report["goals_completed"] == 0
          and single["core_complete"] is False and single["completed"] == ["launch"] and single["final"] is None
          and not single["recovery"] and single["recovery_stats"]["requests"] == 0
          and not data["errors"] and data["hybrid_ai"]["records"] == []
          and metrics["receipt_kind"] == "battle" and metrics["strategy"] == "edrag_hybrid"
          and metrics["resources_before"] == single["initial"] and metrics["searches"] == []
          and metrics["settlement_observed"] is None and metrics.get("deployment") is None
          and all(metrics[k] == 0 for k in ("search_count", "search_cost_gold", "confirmed_search_cost_gold",
                                          "search_cost_elixir", "search_cost_dark_elixir")))
    _need(summary["run"] == run and summary["failures"] == 1 and summary["calls"] == []
          and summary["counts"] == dict(Counter(e["kind"] for e in events))
          and summary["unknown_inputs"] == summary["unpaired"] == [] and summary["returned_inputs"] == [1]
          and (conn["client_version"], conn["client_version_code"]) == ("19.32.21", 190032022)
          and conn["transport"] == "mumu_native" and not conn["reused_foreground"]
          and not conn["launch_requested"] and not conn["launch_issued"]
          and all(e["run"] == run for e in events)
          and all(a["time"] <= b["time"] and a["monotonic"] <= b["monotonic"] for a, b in zip(events, events[1:])))
    index = tap["frame_number"]
    _need(2 <= index <= len(views)-2 and events[events.index(tap)-1:events.index(tap)+4]
          == [views[index-1], tap, prep, ack, views[index]]
          and 0 < checkpoint["frame_number"] <= start["frame_number"] < index
          and all(e["frame_number"] == index for e in (prep, ack)) and last["frame_number"] == len(views)
          and [v["frame_number"] for v in views] == list(range(1, len(views)+1))
          and start["battle_id"] and all(e["battle_id"] == start["battle_id"] for e in events[events.index(start):]))
    source = views[index-1]
    attack, = [b for b in source["observations"]["buttons"] if b["name"] == "attack"]
    point = attack["point"]
    _need(tap["reason"] == "Recognized attack: "+attack["text"] and tap["point"] == point
          and tap["scene"] == source["scene"] == "village" and tap["frame"] == source["frame"]
          and .93 <= attack["confidence"] <= 1 and 80 <= point[0] <= 84 and 625 <= point[1] <= 631
          and all((e["input_id"], e["operation"], e["display"], e["point"])
                  == (1, "tap", conn["logical_display_id"], [v*2 for v in point]) for e in (prep, ack))
          and ack["simulated"] is False)
    return views, index, [conn["logical_display_id"], str(conn["physical_display_id"])]


def _frames(root, run, views, index, balances, *, recognize):
    ref = c.reference_home()
    folder = c.frame_directory(root/run)
    reader = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280)) if recognize else None
    if reader:
        reader.client_version = "19.32.21"
    panels = []
    for n, view in enumerate(views, 1):
        path, obs = Path(view["frame"]), view["observations"]
        _need(view["frame_number"] == n and obs["capture_method"] == "mumu_native"
              and path.parent == folder and path.name.startswith(f"{n:05}-")
              and (n <= index or path.name == f"{n:05}-battle-menu.png"))
        frame = SceneSnapshot(view["scene"], view["confidence"], path, obs)
        if n <= index or (n == index+1 and frame.scene == "village"):
            defense.safe(frame)
            c.account(frame, ref)
            _need(home_navigation_verified(frame) and obs["village_type"] == "home")
            if path.name == "00002-initial-balance.png" and obs["resources"] == dict(balances, gems=None):
                # The pre-input reread must have restored all four values before the checkpoint.
                _need(index >= 4 and Path(views[2]["frame"]).name == "00003-single-balance-reread.png"
                      and views[2]["observations"]["resources"] == balances)
            else:
                _need(inventory(frame) == balances)
            continue
        _need(frame.scene == "unknown")
        point, text = panel(frame, entering=not panels)
        panels.append((point, text, path))
    _need(len(panels) >= 2 and panels[-2][:2] == panels[-1][:2] and len(panels[-1][1]) == len(FIELDS))
    if reader:
        for view in views[index-2:index]:
            defense.home(reader.recognize(Path(view["frame"])), ref.read_bytes(), balances)
        for point, labels, path in panels[-2:]:
            _need(panel(reader.recognize(path)) == (point, labels))
    return [c.digest(Path(view["frame"])) for view in views], (image_at(panels[-1][2]), panels[-1][1])


def proof(root, run, *, recognize=False):
    from .returned_ground import _origin

    _need(re.fullmatch(c.RUN, run))
    folder = root/f"review-{run}"
    audit, report, log = folder/"summary.json", root/f"run-{run}.json", root/run/"events.jsonl"
    _need(all(p.is_file() and p.resolve() == p for p in (audit, report, log))
          and not any(p.exists() or p.is_symlink() for p in (folder/"receipt.json", folder/"single-pending.json")))
    summary, data = c.read(audit), c.read(report)
    _need(data["events_path"] == str(log) and summary["events_sha256"] == c.digest(log)
          and summary["report_sha256"] == c.digest(report))
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    c.verify_frames(root/run, events)
    views, index, display = _timeline(data, events, summary, run)
    source = data["provenance"]["source_fingerprint_sha256"]
    stage, origin = _origin(root, run, source, short_retest=True)
    claim = c.read(root/f"replacement-{origin['previous']}.json")
    _need(re.fullmatch("[a-f0-9]{64}", source) and not claim["plan"]["games"]
          and claim["plan"]["strategy"] == "edrag_hybrid")
    uid = claim["reviewed"]
    c._check_sample(root, uid, source)
    home, sample = root/f"readonly-{uid}", root/f"readonly-{uid}.json"
    claimed = (root/f"replacement-{origin['previous']}.json").stat().st_mtime
    _need(claim["sample"] == c.digest(sample) and claim["home"] == c.digest(home/"events.jsonl")
          and sample.stat().st_mtime <= claimed <= events[0]["time"])
    initial = data["provenance"]["single_round"]["initial"]
    rows = defense.events_for(home, dict(display=display), claim["prior"]["ended"])
    _need(len(rows) == 3 and not rows[0]["reused_foreground"] and rows[-1]["time"] <= sample.stat().st_mtime)
    ref = c.reference_home().read_bytes()
    for i in (1, 2):
        defense.home(defense.native(home, rows[i], i, "readonly"), ref, initial)
        recovery._check_home(ref, (root/f"readonly-{uid}-{i-1}.png").read_bytes())
    hashes, reference = _frames(root, run, views, index, initial, recognize=recognize)
    _need(len(set(hashes[-2:])) == 2)
    info = dict(reviewed=run, source=source, origin=origin, receipt=c.digest(audit), display=display,
                balances=initial, ended=events[-1]["time"], images=hashes)
    return stage, info, reference


def available(root, info):
    run = info["reviewed"]
    result = root/f"retested-{info['origin']['previous']}.json"
    _need(result.resolve() == result and c.digest(result) == info["origin"]["result"]
          and c.digest(root/f"review-{run}/summary.json") == info["receipt"])
    for path in (root/"active.lock", root.parent/"single-pending.json", root/f"replacement-{run}.json",
                 root/f"{STAGE}-{run}-intent.json", root/f"{STAGE}-{run}-returned.json"):
        _need(not path.exists() and not path.is_symlink())
    cutoff = result.stat().st_mtime_ns
    for pattern in ("readonly-*.json", "run-*.json", "replacement-*.json", "retested-*.json"):
        for other in root.glob(pattern):
            _need(other == result or other.stat().st_mtime_ns < cutoff or
                  (other == root/f"run-{run}.json" and other.stat().st_mtime_ns == cutoff))


def archived(root, step, run):
    stage, info, reference = proof(root, run)
    _need(step == c.slice_for(stage))
    ack, ended = verify_action(root, info, reference, info["ended"], stage=STAGE)
    return dict(failed=run, source=info["source"], receipt=info["receipt"], ended=ended, searches=0, gold=0,
                retained_cny=step["cny"], league_stop=dict(origin=info["origin"], returned=ack),
                display=info["display"], closing_home=info["balances"])


class LeagueSession(recovery.ReconnectSession):
    def tap(self, snapshot, point, *, reason):
        _need(snapshot is self.last_snapshot and (snapshot.scene, reason) in (
            ("league_recap", CLOSE), ("disconnected", RELOAD))
            and (point, reason) == self.authorized and target(snapshot, self.reference) == self.authorized)
        recovery.GameSession.tap(self, snapshot, point, reason=reason)


def dismiss(session, root, info, reference):
    reviewed = info["reviewed"]
    items, reasons = [], []
    for _ in range(2):
        session.check_device()
        frame = session.observe(STAGE)
        session._validate_snapshot(frame)
        point, reason = target(frame, reference)
        reasons.append(reason)
        items.append(item(frame, point))
    chosen = defense.pair(items)
    _need(reasons[0] == reasons[1])
    available(root, info)
    _need(proof(root, reviewed)[1] == info)
    intent = root/f"{STAGE}-{reviewed}-intent.json"
    _save(intent, dict(evidence=info, session=session.directory.name, frames=items))
    session.authorized, session.reference = (chosen.copy(), reason), reference
    session.tap(frame, chosen, reason=reason)
    _need(session.action_count == 1 and not session._uncertain_input)
    _save(root/f"{STAGE}-{reviewed}-returned.json", dict(intent=c.digest(intent), events=c.digest(session.events_path)))
    return dict(stage=STAGE, run=reviewed, inputs=1, requests=0, reloaded_once=reason == RELOAD, needs_new_readonly=True)


def run(path, reviewed, *, live, check_ledger):
    _need(reviewed and re.fullmatch(c.RUN, reviewed) and live != check_ledger)
    root = c.directory()
    config, _ = c.prior._config(path, "board", live=live, allow_redacted=False)
    config = replace(config, runtime=replace(config.runtime, report_dir=root, screenshot_dir=root/"frames"))
    checks = recovery.offline(config)
    _need(not checks["blockers"] and checks["fingerprint"])
    c.historical(c.prior._campaign_directory())
    with live_guard(config) if live else run_lock():
        _, info, reference = proof(root, reviewed, recognize=True)
        available(root, info)
        if not live:
            return dict(stage=STAGE, run=reviewed, device=False, inputs=0, requests=0, checks=dict(blockers=[]))
        reader = _Reader(config)
        session = LeagueSession.connect(config, reader.adb, reader.serial, root/f"{STAGE}-{uuid4().hex}", launch=False)
        try:
            session.reader = reader
            session.expected = info["display"]
            session.recognizer = LeagueRecognizer(session.config.ocr)
            session.recognizer.client_version = session.client_version
            return dismiss(session, root, info, reference)
        finally:
            session.close()
