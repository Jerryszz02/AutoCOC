"""A returned victory with missing placements is still a failed operation."""
from copy import deepcopy
import os

import pytest

from autococ import campaign_home_idle as home, returned_ground as review, tool_campaign as campaign
from autococ.errors import FlowError

RUN = "20260508-112244-123456-11223344"
PREVIOUS = "20260507-222122-321123-11223355"


@pytest.mark.parametrize("fault", ["", "ore", "quantity", "used", "unknown", "wrong", "partial", "currency",
                                   "extra", "negative", "missing", "fraction", "defense", "cost", "bool"])
def test_item_reward_never_offsets_currency_or_claims_inventory(fault):
    from autococ.campaign_chest import POTION
    initial = dict(gold=2000, elixir=1100, dark_elixir=100, gems=30)
    loot = dict(gold=100, elixir=210, dark_elixir=30)
    balances = dict(gold=300, elixir=1310, dark_elixir=130)
    prize = dict(item=POTION, amount=None, inventory_verified=False)
    evidence = dict(initial=initial, result=dict(loot=loot, balances=balances), deployments=17, prize=prize)
    if fault == "ore":
        prize.update(item="glowy", amount=30)
    if fault == "quantity":
        prize["amount"] = 1
    if fault == "used":
        prize["inventory_verified"] = True
    if fault == "unknown":
        prize["item"] = "unknown"
    if fault == "wrong":
        prize.update(item="glowy", amount=0)
    if fault == "partial":
        evidence["deployments"] = 15
    if fault == "currency":
        loot["gems"] = 1
    if fault == "extra":
        balances["gems"] = 29
    if fault == "negative":
        initial["gems"] = -1
    if fault == "missing":
        del loot["elixir"]
    if fault == "fraction":
        loot["elixir"] = 210.0
    if fault == "defense":
        balances["dark_elixir"] -= 1
    if fault == "cost":
        balances["gold"] += 1800
    if fault == "bool":
        initial["gems"] = False
    if fault in ("", "ore"):
        assert review._reward_balance(evidence) == dict(balances, gems=30)
    else:
        with pytest.raises(FlowError):
            review._reward_balance(evidence)


@pytest.mark.parametrize("fault", ["", "reload", "extra", "out_of_order", "missing", "binding", "reused",
                                   "changed", "simulated", "wrong_stage", "unconfirmed", "bad_hash"])
def test_recovery_timeline_checks_all_and_only_the_confirmed_inputs(tmp_path, fault):
    import json
    from autococ import campaign_chest as chest
    evidence = dict(display=[3, "test"])
    stages = ["idle", *chest.STAGES, chest.RESULT]
    if fault == "reload":
        stages.insert(1, "chest-idle")
    for i, stage in enumerate(stages, 1):
        name = f"{stage}-"+"a"*32
        directory = tmp_path/name
        directory.mkdir()
        log = directory/"events.jsonl"
        start = i*3
        conn = dict(kind="session_connected", transport="mumu_native", run=name, time=start,
                    client_version="19.32.21", client_version_code=190032022, logical_display_id=3,
                    physical_display_id="test", launch_requested=False, launch_issued=False, reused_foreground=False)
        ack = dict(kind="input_returned", run=name, simulated=False, time=start+1)
        if i == 3:
            if fault == "out_of_order":
                conn["time"] = 6
            if fault == "binding":
                conn["logical_display_id"] = 4
            if fault == "reused":
                conn["reused_foreground"] = True
            if fault == "simulated":
                ack["simulated"] = True
            if fault == "unconfirmed":
                ack["kind"] = "input_prepared"
        log.write_bytes(("\n".join(map(json.dumps, (conn, ack)))+"\n").encode())
        intent = tmp_path/f"{stage}-intent.json"
        campaign.prior._save(intent, dict(session="other" if fault == "wrong_stage" and i == 3 else name))
        if fault == "missing" and i == 4:
            continue
        campaign.prior._save(tmp_path/f"{stage}-returned.json", dict(
            intent=campaign.digest(intent), events="stale" if fault == "bad_hash" and i == 2 else campaign.digest(log)))
        if fault == "changed" and i == 5:
            intent.write_bytes(intent.read_bytes()+b"\n")
    if fault == "extra":
        (tmp_path/"defense-menu-intent.json").touch()
    if fault in ("", "reload"):
        steps, ended = review._chest_timeline(tmp_path, evidence, 1)
        assert ended == 3*len(stages)+1 and [s["stage"] for s in steps] == stages
    else:
        with pytest.raises(FlowError):
            review._chest_timeline(tmp_path, evidence, 1)


@pytest.mark.parametrize("fault", ["", "extra", "absent", "late", "reserve", "cost", "second", "order", "veto",
                                   "window", "start", "schema", "rules", "status", "ready", "previous", "frame",
                                   "decision", "battle", "next", "after", "boolean"])
def test_split_ticket_belongs_to_the_first_opponent_only(fault):
    from autococ.deepseek_protocol import RULE_VERSION
    from autococ.scout_review import SEARCH_LIMIT

    call = dict(battle_id="test", kind="battle", sequence=1, opponent=1, rules=RULE_VERSION,
                outcome="ok", phase="validated", http_status=200, transport_started=True,
                prompt_tokens=600, completion_tokens=25, estimated_cny=.0014, reserved_cny=.05,
                prepared_ms=2000, first_body_ms=3800, elapsed_ms=4000, window_ms=7200)
    m = dict(battle_id="test", deployment_error=SEARCH_LIMIT, search_count=2, searches=[])
    events = []
    for i in (1, 2):
        search = dict(frame=f"{i}.png", candidate=i, decision=dict(should_attack=i == 1), search_cost_gold=1800)
        m["searches"].append(deepcopy(search))
        events.extend([dict(kind="observation", frame=f"before{i}.png"),
                       dict(kind="scout_camera_readiness", ready=False, frame=f"before{i}.png",
                            previous_frame=None, battle_id="test"),
                       dict(kind="observation", frame_number=i, frame=search["frame"]),
                       dict(kind="scout_camera_readiness", ready=True, frame=search["frame"],
                            previous_frame=f"before{i}.png", battle_id="test", frame_number=i),
                       dict(kind="battle_candidate", battle_id="test", monotonic=10*i, frame_number=i, **search)])
        if i == 1:
            events.extend([dict(kind="input_prepared", operation="zoom_out"),
                           dict(kind="battle_preflight_rejected", monotonic=16)])
    events.append(dict(kind="observation", frame="last-continuous-line-failure-check.png"))
    calls = [call]*({"extra": 2, "absent": 0}.get(fault, 1))
    changes = dict(late=("elapsed_ms", 7200), reserve=("reserved_cny", 0), cost=("estimated_cny", .001),
                   second=("opponent", 0), order=("sequence", 2), window=("window_ms", 26000),
                   start=("first_body_ms", 1500), schema=("schema_rejection", "bad"), rules=("rules", "old"),
                   status=("http_status", 500), boolean=("opponent", True))
    if fault in changes:
        key, value = changes[fault]
        call[key] = value
    if fault == "veto":
        events[6]["monotonic"] = 12
    if fault == "ready":
        events[-3]["ready"] = False
    if fault == "previous":
        events[-3]["previous_frame"] = "before1.png"
    if fault == "frame":
        events[-2]["frame_number"] = 0
    if fault == "decision":
        events[-2]["decision"]["should_attack"] = True
    if fault == "battle":
        events[-2]["battle_id"] = "stale"
    if fault == "next":
        events[5]["operation"] = "tap"
    if fault == "after":
        events[-1]["kind"] = "input_prepared"
    if fault:
        with pytest.raises(FlowError):
            review._split_ticket(m, calls, events)
    else:
        review._split_ticket(m, calls, events)


@pytest.mark.parametrize("fault", ["", "chest", "legacy", "different", "old", "other", "claim", "reserved", "stage"])
def test_split_return_binds_the_real_failed_stage(tmp_path, fault):
    root, folder, marker, record = prepared(tmp_path)
    stage = "short-3" if fault != "old" else "old-01"
    path = root/f"retested-{PREVIOUS}.json"
    path.write_text('{"run":"'+RUN+'","stage":"'+stage+'","passed":false}')
    receipt = root/f"review-{PREVIOUS}/receipt.json"
    receipt.parent.mkdir()
    receipt.write_bytes(b"receipt")
    plan = campaign.slice_for(stage)
    campaign.prior._save(root/f"{stage}.reserved.json", {} if fault == "reserved" else plan)
    claim = dict(source="version", plan=campaign.slice_for("short-2") if fault == "different" else plan,
                 prior=dict(failed=PREVIOUS, receipt=campaign.digest(receipt)))
    previous = root/f"replacement-{PREVIOUS}.json"
    campaign.prior._save(previous, claim)
    os.utime(previous, (5, 5))  # The claim necessarily precedes its result.
    if fault == "claim":
        receipt.write_bytes(b"changed")
    if fault in ("legacy", "different", "old", "claim", "reserved"):
        with pytest.raises(FlowError):
            review._origin(root, RUN, "version", short_retest=fault != "legacy")
        return
    result, origin = review._origin(root, RUN, "version", short_retest=True)
    assert result == stage and origin["result"] == campaign.digest(path)
    record.update(stage="short-2" if fault == "stage" else stage, origin=origin,
                  kind={"other": review.ZOOM_KIND, "chest": review.CHEST_KIND}.get(fault, review.SPLIT_KIND))
    review.archive(root, record)
    if fault not in ("", "chest"):
        with pytest.raises(FlowError):
            home.available(root, RUN)
    else:
        home.available(root, RUN)


@pytest.mark.parametrize("fault", ["", "different", "dark", "blank", "wrong_balance"])
def test_bright_transition_needs_the_same_strokes_and_all_balances(tmp_path, monkeypatch, fault):
    import numpy as np
    from autococ import hybrid_samples_capture as capture
    from autococ.home_evidence import RESOURCE_ROIS
    rows = [dict(text=str(i+100), confidence=.96, bbox=roi) for i, roi in enumerate(RESOURCE_ROIS.values())]
    balances = dict(zip(RESOURCE_ROIS, range(100, 104)))
    obs = dict(ocr=rows, source_resolution=[2560, 1440], baseline_resolution=[1280, 720], buttons=[])
    path = tmp_path/"fade.png"
    path.write_bytes(b"fade")
    view = dict(frame=str(path), scene="unknown", confidence=0, observations=obs)
    ref = np.zeros((154, 470, 3), dtype=np.uint8)
    ref[110:154, 246:300] = 250
    frame = ref.copy()
    if fault != "dark":
        frame[110:154, 300:310] = 210
    if fault == "different":
        frame[110:154, 255:280] = 0
    if fault == "blank":
        ref[:] = 0
    if fault == "wrong_balance":
        balances["gold"] += 1
    monkeypatch.setattr(capture, "_decode", lambda raw: ref if raw == b"ref" else frame)
    if fault:
        with pytest.raises(FlowError):
            review._transition(view, b"ref", balances, bright=True)
    else:
        review._transition(view, b"ref", balances, bright=True)
        with pytest.raises(FlowError):
            review._transition(view, b"ref", balances)


@pytest.mark.parametrize("fault", ["", "claim", "login", "button", "duplicate", "missing", "cost",
                                   "repeat", "scene", "weak", "display", "account"])
def test_transition_is_only_a_noninteractive_cross_check(tmp_path, monkeypatch, fault):
    from autococ.home_evidence import RESOURCE_ROIS
    rows = [dict(text=str(i+100), confidence=.94, bbox=roi) for i, roi in enumerate(RESOURCE_ROIS.values())]
    balances = dict(zip(RESOURCE_ROIS, range(100, 104)))
    obs = dict(ocr=rows, source_resolution=[2560, 1440], baseline_resolution=[1280, 720], buttons=[])
    path = tmp_path/"transit.png"
    path.write_bytes(b"wrong" if fault == "account" else b"home")
    view = dict(frame=str(path), scene="village" if fault == "scene" else "unknown", confidence=0, observations=obs)
    if fault == "claim":
        obs["battle_reward_claim"] = True
    if fault == "login":
        rows.append(dict(text="登录 验证"))
    if fault == "button":
        obs["buttons"].append(dict(name="attack"))
    if fault == "duplicate":
        rows.append(rows[0])
    if fault == "missing":
        rows.pop()
    if fault == "cost":
        balances["gems"] -= 1
    if fault == "repeat":
        obs["repeated_pixels"] = True
    if fault == "weak":
        rows[0]["confidence"] = .89
    if fault == "display":
        obs["source_resolution"] = [1280, 720]
    monkeypatch.setattr(review.recovery, "_check_home", lambda expected, got: review._need(expected == got))
    if fault:
        with pytest.raises(FlowError):
            review._transition(view, b"home", balances)
    else:
        assert review._transition(view, b"home", balances) is None
        assert view["scene"] == "unknown" and obs["buttons"] == []


@pytest.mark.parametrize("fault", ["", "search", "gold", "gems", "percentage", "stars", "actions",
                                   "attempted_placements", "issued_placements", "deployed_units",
                                   "offensive_actions", "completed", "verified"])
def test_zoom_must_return_empty_after_one_search(fault):
    initial = dict(gold=3100, gems=10)
    final = dict(gold=1300, gems=10)
    deploy = dict(actions=[], completed=False, verified=False, attempted_placements=0, issued_placements=0,
                  deployed_units=0, offensive_actions=0)
    m = dict(deployment=deploy, search_count=1, percentage=0, stars=0)
    if fault in final:
        final[fault] -= 1
    elif fault == "search":
        m["search_count"] = 2
    elif fault in m:
        m[fault] = 1
    elif fault:
        deploy[fault] = [{}] if fault == "actions" else 1
    if fault:
        with pytest.raises(FlowError):
            review._zoom_return(m, initial, final)
    else:
        review._zoom_return(m, initial, final)


@pytest.mark.parametrize("fault", ["", "loss", "changed", "reward", "stars", "victory", "loot", "percent",
                                   "input", "time", "button", "repeat", "other"])
def test_return_is_bound_to_the_verified_settlement(fault):
    result = dict(stars=1, percentage=55, loot=dict(gold=12), bonus=dict(gold=3), event_reward=None,
                  evidence=dict(source="read"))
    if fault == "loss":
        result.update(stars=0, percentage=41)
    m = dict(stars=result["stars"], percentage=result["percentage"], victory=fault != "loss",
             settlement_observed=result)
    views = [dict(frame=str(i), time=i, scene="settlement", confidence=.95, observations=dict(
        settlement=deepcopy(result), buttons=[dict(name="return_home")])) for i in range(3)]
    first = views[0]["observations"]
    if fault == "changed":
        views[1]["observations"]["settlement"]["evidence"] = {}
    if fault == "reward":
        first["battle_reward"] = {"item": "unknown"}
    if fault == "stars":
        m["stars"] = 2
    if fault == "victory":
        m["victory"] = False
    if fault == "percent":
        m["percentage"] = 49
    if fault == "loot":
        first["settlement"]["loot"]["gold"] += 1
    if fault == "button":
        first["buttons"].append(dict(name="claim"))
    if fault == "repeat":
        first["repeated_pixels"] = True
    if fault == "other":
        views[2]["scene"] = "unknown"
    tap = dict(frame="0" if fault == "input" else "1", time=3 if fault == "time" else 1.5)
    if fault in ("", "loss"):
        review._settled(m, views, tap)
    else:
        with pytest.raises(FlowError):
            review._settled(m, views, tap)


def prepared(tmp_path):
    root = tmp_path/"ledger"
    folder = root/f"review-{RUN}"
    folder.mkdir(parents=True)
    (root/RUN).mkdir()
    source = tmp_path/"single-pending.json"
    source.write_bytes(('{"action": "battle", "run": "'+RUN+'"}\n').encode())
    report, log = root/f"run-{RUN}.json", root/RUN/"events.jsonl"
    report.write_bytes(b"report")
    log.write_bytes(b"events")
    mark = root/f"retested-{PREVIOUS}.json"
    campaign.prior._save(mark, dict(run=RUN, stage="short-1", passed=False))
    os.utime(report, (10, 10))
    os.utime(mark, (20, 20))
    result = dict(run=RUN, kind=review.KIND, pending_sha256=campaign.digest(source), passed=False, completed=False,
                  report_sha256=campaign.digest(report), events_sha256=campaign.digest(log),
                  origin=dict(previous=PREVIOUS, result=campaign.digest(mark)))
    return root, folder, source, result


@pytest.mark.parametrize("fault", ["", "changed", "wrong", "active", "paid", "placed", "receipt", "log", "report"])
def test_archive_never_replaces_a_marker_or_releases_unrelated_work(tmp_path, fault):
    root, folder, marker, record = prepared(tmp_path)
    if fault == "wrong":
        marker.write_bytes(b"{}")
        record["pending_sha256"] = campaign.digest(marker)
    if fault == "changed":
        marker.write_bytes(marker.read_bytes()+b"\n")
    if fault in ("active", "paid", "placed", "receipt", "log", "report"):
        {"active": root/"active.lock", "paid": root/f"replacement-{RUN}.json",
         "placed": folder/marker.name, "receipt": folder/"receipt.json",
         "log": root/RUN/"events.jsonl", "report": root/f"run-{RUN}.json"}[fault].write_bytes(b"unexpected")
    before = marker.read_bytes()
    if fault:
        with pytest.raises(FlowError):
            review.archive(root, record)
        assert marker.read_bytes() == before
    else:
        review.archive(root, record)
        assert (folder/marker.name).read_bytes() == before and not marker.exists()
        assert campaign.read(folder/"receipt.json") == record
        with pytest.raises(FlowError):
            review.archive(root, record)


@pytest.mark.parametrize("fault", ["", "zoom", "support", "wrong_type", "previous", "newer", "consumed", "claimed", "touch", "changed"])
def test_archived_home_reload_requires_the_last_unconsumed_result(tmp_path, fault):
    root, folder, marker, record = prepared(tmp_path)
    if fault == "support":
        record["kind"] = review.SUPPORT_KIND
    if fault in ("zoom", "wrong_type"):
        record["kind"] = review.ZOOM_KIND if fault == "zoom" else "other"
    if fault == "previous":
        record["origin"]["previous"] = "../unrelated"
    if fault == "changed":
        record["origin"]["result"] = "0"*64
    review.archive(root, record)
    if fault in ("newer", "claimed", "consumed", "touch"):
        {"newer": root/"readonly-new.json", "claimed": root/f"replacement-{RUN}.json",
         "consumed": root/f"home-idle-{RUN}-intent.json", "touch": root/f"run-{RUN}.json"}[fault].touch()
    if fault not in ("", "zoom", "support"):
        with pytest.raises(FlowError):
            home.available(root, RUN)
    else:
        home.available(root, RUN)


@pytest.mark.parametrize("fault", ["", "changed", "different_run", "sample", "other_result", "claim", "later"])
def test_equal_timestamp_only_for_the_archived_report(tmp_path, fault):
    root, folder, marker, record = prepared(tmp_path)
    review.archive(root, record)
    report = root/f"run-{RUN}.json"
    result = root/f"retested-{PREVIOUS}.json"
    if fault == "changed":
        report.write_bytes(b"modified")
    tied = {"different_run": root/f"run-{PREVIOUS}.json", "sample": root/"readonly-other.json",
            "other_result": root/f"retested-{RUN}.json", "claim": root/f"replacement-{PREVIOUS}.json"}.get(fault)
    if tied:
        tied.write_bytes(report.read_bytes())
        os.utime(tied, (20, 20))
    os.utime(report, (20, 21 if fault == "later" else 20))
    assert result.stat().st_mtime_ns == 20_000_000_000
    if fault:
        with pytest.raises(FlowError):
            home.available(root, RUN)
    else:
        home.available(root, RUN)


@pytest.mark.parametrize("option", ["allow_scout", "allow_games", "games", "unpaid", "replace_failed",
                                    "project_frames", "close_detail"])
@pytest.mark.parametrize("stage", [review.STAGE, review.SCOUT_STAGE, review.CHEST_STAGE])
def test_review_has_no_game_or_network_options(tmp_path, monkeypatch, option, stage):
    monkeypatch.setattr(campaign, "directory", lambda: tmp_path)
    with pytest.raises(FlowError):
        campaign.run(stage, tmp_path/"unused", reviewed=RUN, check_ledger=True, **{option: True})
