"""Reconcile a failed zoom or support deployment after an independently confirmed natural return."""
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import re

from . import campaign_defense as defense, campaign_recovery as recovery, tool_campaign as campaign
from .campaign_frames import RUN, verify_frames
from .campaign_recovery import _need
from .ground_review import GROUND_VETO, support_sequence
from .hybrid_acceptance import _save
from .queue_lock import run_lock
from .scene import SceneSnapshot
from .scout_review import AMOUNT_DISPUTE, SEARCH_LIMIT, ZOOM_DEADLINE, check_filtered_events, scout_sequence
from .single_round import PRICE

STAGE = "ground-reconcile"
KIND = "returned_wizard_veto"
ZOOM_KIND = "returned_zoom_deadline"
SUPPORT_KIND = "returned_support_veto"
SCOUT_STAGE = "scout-reconcile"
SCOUT_KIND = "returned_unconfirmed_scout"
SPLIT_KIND = "returned_split_gold"
CHEST_STAGE = "chest-reconcile"
CHEST_KIND = "returned_free_chest"
SHORT_RETURNS = (SPLIT_KIND, CHEST_KIND)
KINDS = (KIND, ZOOM_KIND, SUPPORT_KIND, SCOUT_KIND, *SHORT_RETURNS)


def _transition(view, reference, balances, *, bright=False):
    """Corroborate an unclassified return frame without making it actionable."""
    from .home_evidence import RESOURCE_ROIS
    from .vision import parse_resource_number

    data = view["observations"]
    _need(view["scene"] == "unknown" and view["confidence"] == 0 and data["buttons"] == []
          and data["source_resolution"] == [2560, 1440] and data["baseline_resolution"] == [1280, 720]
          and not any(data.get(k) for k in ("repeated_pixels", "star_bonus", "event_panel", "account_in_use",
                                            "battle", "battle_reward", "battle_reward_claim", "surrender_dialog"))
          and not re.search("验证|登录|维护|奖励|充值|购买|领取|宝箱|确认|放弃|重连|重试|其他设备",
                            "".join("".join(t["text"].split()) for t in data["ocr"])))
    for name, (left, top, right, bottom) in RESOURCE_ROIS.items():
        rows = [t for t in data["ocr"] if t.get("bbox") and .9 <= t["confidence"] <= 1
                and left <= t["bbox"][0] < t["bbox"][2] <= right and top <= t["bbox"][1] < t["bbox"][3] <= bottom]
        _need(len(rows) == 1 and parse_resource_number(rows[0]["text"]) == balances[name])
    image = Path(view["frame"]).read_bytes()
    if bright:
        # A bright return fade lifts the background of the HUD. Check its
        # high-contrast strokes only here, never on an actionable home frame.
        from .hybrid_samples_capture import _decode, _home_mask
        expected = _home_mask(reference)
        region = _decode(image)[110:154, 246:470].min(axis=-1)
        actual = region > 225
        _need(.08 < expected.mean() < .65 and (region > 200).sum() > expected.sum()
              and 2*(expected & actual).sum() >= .98*(expected.sum()+actual.sum()))
    else:
        recovery._check_home(reference, image)


def _split_ticket(m, calls, events):
    """The first opponent alone had a ticket. The second was never sent."""
    from .deepseek_protocol import RULE_VERSION
    check_filtered_events(m, events)
    call = campaign._validated_call(calls, m)
    first, second = [e for e in events if e["kind"] == "battle_candidate"]
    veto, = [e for e in events if e["kind"] == "battle_preflight_rejected"]
    _need(all(type(call[k]) is int for k in ("prompt_tokens", "completion_tokens", "prepared_ms", "first_body_ms",
                                             "elapsed_ms", "window_ms", "sequence", "opponent"))
          and call["sequence"] == call["opponent"] == 1 and call["rules"] == RULE_VERSION
          and 0 < call["prompt_tokens"] <= 16384 and 0 < call["completion_tokens"] <= 160
          and call["prepared_ms"] <= call["first_body_ms"] <= call["elapsed_ms"] < call["window_ms"] <= 25000
          and first["monotonic"]+call["elapsed_ms"]/1000 <= veto["monotonic"] < second["monotonic"]
          and veto["monotonic"]-first["monotonic"] < 25
          and "rejected_part" not in call and "schema_rejection" not in call)
    estimate = Decimal(2*call["prompt_tokens"]+8*call["completion_tokens"])/1_000_000
    _need(0 < estimate == Decimal(str(call["estimated_cny"])) <= campaign.RESERVE_CNY)


def _zoom_return(m, initial, final):
    deploy = m["deployment"]
    _need(m["search_count"] == 1 and m["percentage"] == m["stars"] == 0
          and final == dict(initial, gold=initial["gold"] - PRICE)
          and deploy["actions"] == [] and deploy["completed"] is False and deploy["verified"] is False
          and all(deploy[k] == 0 for k in ("attempted_placements", "issued_placements",
                                           "deployed_units", "offensive_actions")))


def _settled(metrics, views, tap):
    """Require the same result before the only return input and while returning."""
    expected = metrics["settlement_observed"]
    stars, percent = expected["stars"], expected["percentage"]
    _need(type(stars) is int and type(percent) is int and not expected["event_reward"]
          and ((stars == 1 and 50 <= percent < 100) or (stars == 0 and 0 <= percent < 50))
          and metrics["stars"] == stars and metrics["percentage"] == percent
          and metrics["victory"] is (stars == 1)
          and tap["frame"] == views[1]["frame"] and views[1]["time"] <= tap["time"] <= views[2]["time"]
          and views[1]["observations"]["settlement"] == expected)
    for v in views:
        obs = v["observations"]
        _need(v["scene"] == "settlement" and .9 <= v["confidence"] <= 1 and not obs.get("repeated_pixels")
              and [b["name"] for b in obs["buttons"]] == ["return_home"]
              and all(obs["settlement"][k] == expected[k] for k in ("stars", "percentage", "loot", "bonus", "event_reward"))
              and not any(obs.get(k) for k in ("battle_reward", "battle_reward_claim", "account_in_use",
                                               "star_bonus", "event_panel", "surrender_dialog")))


def _closing(folder, display, end, reference, balances, *, recognize):
    """Bind the latest zero-input inspection to the two intervening display captures."""
    log = max(folder.glob("closing-*/events.jsonl"), key=lambda p: p.stat().st_mtime_ns)
    directory = log.parent
    _need(re.fullmatch("closing-[a-f0-9]{32}", directory.name) and directory.resolve() == directory)
    events = defense.events_for(directory, dict(display=display), end)
    _need(len(events) == 3 and not events[0]["reused_foreground"])
    if recognize:
        reader = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
        reader.client_version = "19.32.21"
    home, native = [], []
    for i in (1, 2):
        frame = defense.native(directory, events[i], i, "home")
        defense.home(frame, reference, balances)
        adb, = [p for p in folder.glob(f"return-{i}-*.png")
                if events[i-1]["time"] < p.stat().st_mtime < events[i]["time"]]
        _need(re.fullmatch(rf"return-{i}-[0-9]+\.png", adb.name) and adb.resolve() == adb)
        recovery._check_home(reference, adb.read_bytes())
        if recognize:
            for image in (frame.screenshot_path, adb):
                defense.home(reader.recognize(image), reference, balances)
        home.append(dict(file=adb.name, sha256=campaign.digest(adb)))
        native.append(campaign.digest(frame.screenshot_path))
    _need(native[0] != native[1] and home[0]["sha256"] != home[1]["sha256"])
    return dict(session=directory.name, native=native, home=home, events=campaign.digest(log), ended=events[-1]["time"])


def _origin(root, run, source, *, short_retest=False):
    path, = [p for p in root.glob("retested-*.json") if campaign.read(p).get("run") == run]
    previous = path.stem.removeprefix("retested-")
    result = campaign.read(path)
    stage = result["stage"] if short_retest else "short-1"
    _need(re.fullmatch(RUN, previous) and previous != run and re.fullmatch("short-[1-4]", stage)
          and result == dict(run=run, stage=stage, passed=False))
    prior = root/f"replacement-{previous}.json"
    claim = campaign.read(prior)
    folder = root/f"review-{previous}"
    proof = folder/"receipt.json"
    if short_retest and (claim["prior"].get("launch_stop") or claim["prior"].get("league_stop")):
        _need(not proof.exists() and not proof.is_symlink()
              and claim["prior"]["gold"] == claim["prior"]["searches"] == 0)
        if "league_stop" in claim["prior"]:
            _need("launch_stop" not in claim["prior"] and claim["prior"]["league_stop"]["returned"]
                  == campaign.digest(root/f"league-return-{previous}-returned.json"))
        proof = folder/"summary.json"
    _need(claim["prior"]["failed"] == previous and claim["source"] == source
          and claim["plan"] == campaign.slice_for(stage)
          and claim["prior"]["receipt"] == campaign.digest(proof))
    if short_retest:
        _need(campaign.read(root/f"{stage}.reserved.json") == claim["plan"])
    return stage, dict(previous=previous, result=campaign.digest(path), claim=campaign.digest(prior))


def _chest_timeline(folder, evidence, start):
    """Account for every recovery input after the original battle in strict time order."""
    from . import campaign_chest as chest
    stages = ["idle", *chest.STAGES, chest.RESULT]
    if (folder/"chest-idle-intent.json").exists():
        stages.insert(1, "chest-idle")
    for suffix in ("intent", "returned"):
        _need({p.name for p in folder.glob(f"*-{suffix}.json")} == {f"{s}-{suffix}.json" for s in stages})
    steps = []
    for stage in stages:
        intent = folder/f"{stage}-intent.json"
        proof = campaign.read(intent)
        _need(re.fullmatch(stage+"-[a-f0-9]{32}", proof["session"]))
        directory = folder/proof["session"]
        events = defense.events_for(directory, evidence, start)
        returned = folder/f"{stage}-returned.json"
        _need(not events[0]["reused_foreground"] and events[-1]["kind"] == "input_returned"
              and events[-1]["simulated"] is False and campaign.read(returned) == dict(
                  intent=campaign.digest(intent), events=campaign.digest(directory/"events.jsonl")))
        steps.append(dict(stage=stage, returned=campaign.digest(returned)))
        start = events[-1]["time"]
    return steps, start


def _reward_balance(evidence):
    """Item rewards are not loot. A defense or any currency difference needs a separate review."""
    from .campaign_chest import POTION
    initial, result, prize = evidence["initial"], evidence["result"], evidence["prize"]
    _need(evidence["deployments"] == 17 and prize["inventory_verified"] is False
          and ((prize["item"] == POTION and prize["amount"] is None)
               or (prize["item"] == "glowy" and type(prize["amount"]) is int and 0 < prize["amount"] < 100)))
    keys = set(recovery.HUD)
    _need(set(initial) == keys | {"gems"} and set(result["balances"]) == set(result["loot"]) == keys
          and all(type(v) is int and v >= 0 for source in (initial, result["balances"], result["loot"])
                  for v in source.values())
          and all(result["balances"][k] == initial[k]+result["loot"][k]-(PRICE if k == "gold" else 0)
                  for k in keys))
    return dict(result["balances"], gems=initial["gems"])


def _chest_return(root, run, folder, marker, pending):
    from . import campaign_chest as chest
    from .hybrid_battle_map import image_at
    evidence, last = recovery.battle_proof(root, run)
    _need(evidence.get("deployments") == 17)
    stage, origin = _origin(root, run, evidence["source"], short_retest=True)
    _need(stage == evidence["stage"] and origin["claim"] == evidence["claim"] and origin["result"] == evidence["retest"])
    saved = campaign.read(folder/f"{chest.RESULT}-intent.json")["evidence"]
    evidence.update(pending=marker, recovery_source=saved["recovery_source"])
    ended = chest.completed_result(folder, evidence, image_at(last))
    _need(evidence == saved)
    events = (root/run/"events.jsonl").read_bytes().splitlines()
    steps, end = _chest_timeline(folder, evidence, json.loads(events[-1])["time"])
    _need(end == ended)
    final = _reward_balance(evidence)
    closing = _closing(folder, evidence["display"], end, campaign.reference_home().read_bytes(), final, recognize=pending)
    _need(campaign.digest(root/f"run-{run}.json") == evidence["report"]
          and campaign.digest(root/run/"events.jsonl") == evidence["events"])
    return dict(kind=CHEST_KIND, run=run, stage=stage, passed=False, completed=False, source=evidence["source"],
                origin=origin, paid_searches=1, game_gold=PRICE, deployments=17, calls=1, gems_spent=0,
                initial=evidence["initial"], final=final, display=evidence["display"], closing=closing,
                pending_sha256=marker, report_sha256=evidence["report"], events_sha256=evidence["events"],
                ground_frames=evidence["ground_frames"], reward=evidence["prize"], recovery=steps)


def replay(root, run, *, pending):
    _need(re.fullmatch(RUN, run))
    folder = root/f"review-{run}"
    report, log = root/f"run-{run}.json", root/run/"events.jsonl"
    marker = recovery.pending(root, run) if pending else campaign.digest(folder/"single-pending.json")
    if not pending:
        _need(campaign.read(folder/"single-pending.json") == dict(run=run, action="battle"))
    report_digest, events_digest = campaign.digest(report), campaign.digest(log)
    data = campaign.read(report)
    proof = data["provenance"]
    source, summary = proof["source_fingerprint_sha256"], proof["single_round"]
    launch, trial = data["task_results"]
    m = trial["metrics"]
    if trial["reason"] == recovery.STOP and (m.get("deployment") or {}).get("completed") is True:
        return _chest_return(root, run, folder, marker, pending)
    if trial["reason"] == AMOUNT_DISPUTE and m.get("deployment") is None:
        from . import scout_return
        # No candidate was accepted, so the original report has zero completed
        # searches. A separate paid reservation, HUD and closing inventory prove
        # the single charge without modifying that original incomplete report.
        evidence = scout_return.proof(root, run, marker)
        action = scout_return.verify_return(folder, evidence, recognize=pending)
        closing = _closing(folder, evidence["display"], action["ended"], campaign.reference_home().read_bytes(),
                           evidence["final"], recognize=pending)
        _need(campaign.digest(report) == evidence["report"] == report_digest
              and campaign.digest(log) == evidence["events"] == events_digest)
        return dict(kind=SCOUT_KIND, run=run, stage="short-1", passed=False, completed=False,
                    source=evidence["source"], origin=evidence["origin"], paid_searches=1, game_gold=PRICE,
                    deployments=0, calls=0, gems_spent=0, initial=evidence["initial"], final=evidence["final"],
                    display=evidence["display"], closing=closing, pending_sha256=marker,
                    report_sha256=report_digest, events_sha256=events_digest,
                    scout_frames=evidence["scout_frames"], separate_return=action)
    deploy = m["deployment"]
    initial, final = summary["initial"], summary["final"]
    calls = proof["hybrid_ai"]["records"]
    zoom = trial["reason"] == ZOOM_DEADLINE
    split = trial["reason"] == SEARCH_LIMIT
    support = trial["reason"] == GROUND_VETO and len(deploy["actions"]) == 5
    _need(data["run_id"] == run and data["events_path"] == str(log) and data["mode"] == "live"
          and data["profile"] == "daily" and data["failures"] == 1 and not proof["errors"]
          and data["battles_completed"] == data["goals_completed"] == 0 and re.fullmatch("[a-f0-9]{64}", source)
          and summary["completed"] == ["launch"] and summary["core_complete"] is False
          and (launch["task"], launch["status"]) == ("launch", "succeeded")
          and (trial["task"], trial["status"]) == ("trial", "failed")
          and trial["reason"] == m["deployment_error"]
          and (zoom or split or support or trial["reason"] == GROUND_VETO and len(deploy["actions"]) == 4)
          and m["receipt_kind"] == "battle" and m["strategy"] == "edrag_hybrid"
          and m["resources_before"] == initial and m["resources_after"] == final
          and m["returned_home"] is True and m["inventory_reconciled"] is True and m["rounds_completed"] == 1
          and not m.get("battle_reward") and not m.get("star_bonus")
          and m["search_cost_dark_elixir"] == m["search_cost_elixir"] == 0)
    stage, origin = _origin(root, run, source, short_retest=split)
    count = m["search_count"]
    _need(type(count) is int and count in (1, 2) and count == len(calls)+int(split)
          and [s["search_cost_gold"] for s in m["searches"]] == [PRICE]*count
          and m["search_cost_gold"] == m["confirmed_search_cost_gold"] == count*PRICE)
    campaign.verify_ledger(m, summary)
    if zoom:
        _zoom_return(m, initial, final)
    placements = 0 if zoom or split else 15 if support else 13
    _need(all(deploy[k] == placements for k in ("attempted_placements", "issued_placements", "deployed_units")))
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    if split:
        stats = campaign.read(folder/"summary.json")
        _need(count == 2 and m["stars"] == m["percentage"] == 0
              and final == dict(initial, gold=initial["gold"]-2*PRICE)
              and stats["run"] == run and stats["report_sha256"] == report_digest
              and stats["events_sha256"] == events_digest and not stats["unknown_inputs"] and not stats["unpaired"]
              and stats["returned_inputs"] == list(range(1, 1+sum(e["kind"] == "input_returned" for e in events))))
        _split_ticket(m, calls, events)
    else:
        for i, call in enumerate(calls, 1):
            campaign._scout_call([call], deploy, m, offensive_actions=placements)
            _need(call["sequence"] == i and type(call["opponent"]) is int and call["opponent"] == 2-i)
    verify_frames(root/run, events)
    views = [e for e in events if e["kind"] == "observation"]
    controls = [e for e in events if e["kind"] not in {"observation", "session_connected", "single_checkpoint",
                                                        "task_result", "battle_candidate", "scout_camera_readiness"}]
    first = events[0]
    display = [first["logical_display_id"], str(first["physical_display_id"])]
    _need(first["kind"] == "session_connected" and first["transport"] == "mumu_native"
          and (first["client_version"], first["client_version_code"]) == ("19.32.21", 190032022)
          and not first["launch_requested"] and not first["launch_issued"] and not first["reused_foreground"]
          and events[-1]["kind"] == "task_result" and all(e["run"] == run for e in events)
          and all(a["time"] <= b["time"] for a, b in zip(events, events[1:]))
          and all(e["battle_id"] == m["battle_id"] for e in controls))
    # A transition is never a verified village. Both independent closing
    # pairs remain mandatory even when there is only one in-run home.
    tail = 1 if zoom and views[-2]["scene"] == "settlement" else 2
    _settled(m, views[-(3+tail):-tail], controls[-3])
    reference = campaign.reference_home().read_bytes()
    homes = views[-tail:]
    if (support or split) and homes[0]["scene"] == "unknown":
        _transition(homes[0], reference, final, bright=split)
        homes = homes[1:]
    for v in (views[0], *homes):
        frame = SceneSnapshot(v["scene"], v["confidence"], Path(v["frame"]), v["observations"])
        defense.home(frame, reference, initial if v is views[0] else final)
    replay_sequence = scout_sequence if zoom or split else support_sequence
    hashes = replay_sequence(root, run, m, views, controls)
    closing = _closing(folder, display, events[-1]["time"], reference, final, recognize=pending)
    _need(campaign.digest(report) == report_digest and campaign.digest(log) == events_digest)
    kind = SPLIT_KIND if split else ZOOM_KIND if zoom else SUPPORT_KIND if support else KIND
    return dict(kind=kind, run=run, stage=stage, passed=False, completed=False,
                source=source, origin=origin, paid_searches=count, game_gold=PRICE*count, deployments=placements,
                calls=len(calls), gems_spent=0, initial=initial, final=final, display=display, closing=closing,
                pending_sha256=marker, report_sha256=report_digest, events_sha256=events_digest,
                return_frames=[campaign.digest(Path(v["frame"])) for v in views[-(3+tail):]],
                **{"scout_frames" if zoom or split else "ground_frames": hashes})


def archived(root, step, run):
    path = root/f"review-{run}/receipt.json"
    record = campaign.read(path)
    _need(step == campaign.slice_for(record["stage"]) and record == replay(root, run, pending=False))
    return dict(failed=run, source=record["source"], receipt=campaign.digest(path), ended=record["closing"]["ended"],
                searches=record["paid_searches"], gold=record["game_gold"], retained_cny=step["cny"],
                closing_home=record["final"], display=record["display"])


def archive(root, record):
    run = record["run"]
    folder = root/f"review-{run}"
    source, target = root.parent/"single-pending.json", folder/"single-pending.json"
    _need(record["pending_sha256"] == recovery.pending(root, run) and not target.is_symlink()
          and record["report_sha256"] == campaign.digest(root/f"run-{run}.json")
          and record["events_sha256"] == campaign.digest(root/run/"events.jsonl"))
    path = folder/"receipt.json"
    _save(path, record)
    _need(campaign.read(path) == record and not target.exists() and not target.is_symlink()
          and record["pending_sha256"] == campaign.digest(source))
    source.rename(target)
    _need(not source.exists() and campaign.digest(target) == record["pending_sha256"])


def run(path, reviewed, *, live, check_ledger, stage=STAGE):
    _need(stage in (STAGE, SCOUT_STAGE, CHEST_STAGE))
    _need(reviewed and re.fullmatch(RUN, reviewed) and live != check_ledger)
    root = campaign.directory()
    config, _ = campaign.prior._config(path, "board", live=live, allow_redacted=False)
    checks = recovery.offline(replace(config, runtime=replace(config.runtime, report_dir=root, screenshot_dir=root/"frames")))
    _need(checks["blockers"] == ["存在未核清的操作"] and checks["fingerprint"])
    campaign.historical(campaign.prior._campaign_directory())
    with run_lock():
        record = replay(root, reviewed, pending=True)
        _need((stage == CHEST_STAGE) == (record["kind"] == CHEST_KIND)
              and (stage == SCOUT_STAGE) == (record["kind"] in (SCOUT_KIND, SPLIT_KIND)))
        if live:
            archive(root, record)
    return dict(stage=stage, run=reviewed, archived=live, device=False, inputs=0, requests=0, checks=dict(blockers=[]))
