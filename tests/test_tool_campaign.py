"""Offline campaign gates, no emulators or model credentials."""
from dataclasses import replace
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from autococ import tool_campaign as c, preflight, desktop
from autococ.config import load_config
from autococ.deepseek_client import HybridAIConfig
from autococ.errors import FlowError
from autococ.locator import scale_point
from autococ.queue_lock import run_lock, live_guard
from autococ.single_round import prepare_queue, PendingAction

AI = HybridAIConfig(True, True, 100, 20)
SOURCE = "a"*64


@pytest.mark.parametrize("key,bad", [
    ("", None), ("rejected_part", "usage"), ("rejected_part", "legacy"), ("kind", "activity"),
    ("opponent", 1), ("sequence", 1), ("http_status", 400), ("transport_started", False),
    ("battle_id", "other"), ("outcome", "ok"), ("phase", "transport_unknown"), ("elapsed_ms", 7000),
    ("window_ms", 4000), ("prepared_ms", 4001), ("first_body_ms", None), ("estimated_cny", .003),
    ("prompt_tokens", True), ("completion_tokens", 0), ("reserved_cny", 0), ("rules", "other"),
    ("advice", {}), ("decision_sec", 1.), ("retryable", True), ("minimum_zoom", {}), ("actions", [{}]),
    ("issued_placements", 1), ("offensive_actions", 1), ("verified", True), ("search_count", 1),
    ("deployment_error", "other"), ("request_sec", 3.1),
])
def test_unusable_reply_requires_a_fully_accounted_unused_ticket(key, bad):
    from autococ.deepseek_protocol import RULE_VERSION
    metrics = dict(battle_id="test", deployment_error=c.AMOUNT_DISPUTE, search_count=2)
    call = dict(battle_id="test", kind="battle", sequence=2, opponent=0, rules=RULE_VERSION,
                outcome="invalid response", phase="parse", http_status=200, transport_started=True,
                prompt_tokens=600, completion_tokens=25, estimated_cny=.0014, reserved_cny=.05,
                prepared_ms=2000, first_body_ms=3800, elapsed_ms=4000, window_ms=7200)
    deploy = dict(strategy="edrag_hybrid", request_sec=.2, decision_window_sec=7., actions=[],
                  completed=False, verified=False, offensive_actions=0, attempted_placements=0,
                  issued_placements=0, deployed_units=0, spells_used=0, hero_abilities=0, siege_deployed=0)
    if not key:
        for record in (call, dict(call, rejected_part="schema"), dict(call, rejected_part="message")):
            c._unused_amount_response(record, deploy, metrics)
        return
    target = metrics if key in ("search_count", "deployment_error") else (
        call if key in call or key == "rejected_part" else deploy)
    target[key] = bad
    with pytest.raises(c.REFUSED):
        c._unused_amount_response(call, deploy, metrics)


@pytest.mark.parametrize("key,bad", [
    ("", None), ("outcome", "invalid response"), ("rejected_part", "schema"), ("schema_rejection", "entry_unknown"),
    ("phase", "parse"), ("opponent", 0), ("sequence", 2), ("battle_id", "other"), ("estimated_cny", .003),
    ("verified", True), ("advice", {}), ("decision_sec", 2), ("minimum_zoom", {}), ("zoom_probes", []),
    ("evidence", ["one", "two"]), ("search_count", 2), ("deployment_error", "other"), ("request_sec", 3.1),
    ("actions", [{}]), ("issued_placements", 1), ("offensive_actions", 1), ("completion_tokens", 0),
])
def test_valid_ticket_stopped_during_first_zoom_cannot_supply_advice(key, bad):
    from autococ.deepseek_protocol import RULE_VERSION
    metrics = dict(battle_id="test", deployment_error=c.AMOUNT_DISPUTE, search_count=1)
    call = dict(battle_id="test", kind="battle", sequence=1, opponent=1, rules=RULE_VERSION,
                outcome="ok", phase="validated", http_status=200, transport_started=True,
                prompt_tokens=600, completion_tokens=25, estimated_cny=.0014, reserved_cny=.05,
                prepared_ms=2000, first_body_ms=3800, elapsed_ms=4000, window_ms=7200)
    deploy = dict(strategy="edrag_hybrid", request_sec=.2, decision_window_sec=7., actions=[],
                  evidence=["first", "ready", "zoom"], completed=False, verified=False, offensive_actions=0,
                  attempted_placements=0, issued_placements=0, deployed_units=0, spells_used=0,
                  hero_abilities=0, siege_deployed=0)
    if not key:
        c._unconsumed_reply(call, deploy, metrics, validated=True)
        with pytest.raises(c.REFUSED):
            c._discarded_reply(call, deploy, metrics)
        return
    target = metrics if key in ("search_count", "deployment_error") else (
        call if key in call or key in ("schema_rejection", "rejected_part") else deploy)
    target[key] = bad
    with pytest.raises(c.REFUSED):
        c._unconsumed_reply(call, deploy, metrics, validated=True)


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("fault", ["", "old", "message", "missing", "wrong_part", "wrong_code", "response",
                                   "filtered", "wrong_request", "wrong_opponent",
                                   "sequence", "unpriced", "spent", "cancelled", "late", "advice", "skip"])
def test_direct_rejection_charges_the_last_call_without_advice(count, fault):
    from autococ.deepseek_protocol import RULE_VERSION
    metrics = dict(battle_id="test", deployment_error=c.BAD_REPLY, search_count=count)
    call = dict(battle_id="test", kind="battle", sequence=count, opponent=2-count, rules=RULE_VERSION,
                outcome="invalid response", phase="parse", http_status=200, transport_started=True,
                prompt_tokens=600, completion_tokens=25, estimated_cny=.0014, reserved_cny=.05,
                prepared_ms=2000, first_body_ms=3800, elapsed_ms=4000, window_ms=7200,
                rejected_part="schema", schema_rejection="entry_unknown")
    deploy = dict(strategy="edrag_hybrid", request_sec=.2, decision_window_sec=7., actions=[],
                  completed=False, verified=False, offensive_actions=0, attempted_placements=0,
                  issued_placements=0, deployed_units=0, spells_used=0, hero_abilities=0, siege_deployed=0)
    if fault in ("old", "message", "missing"):
        del call["schema_rejection"]
    if fault == "missing":
        del call["rejected_part"]
    if fault in ("wrong_part", "message"):
        call["rejected_part"] = "message"
    if fault == "wrong_code":
        call["schema_rejection"] = "external"
    if fault == "response":
        call["phase"] = "transport_unknown"
    if fault == "sequence":
        call["sequence"] = 3-count
    if fault == "unpriced":
        call["estimated_cny"] = 0
    if fault == "cancelled":
        call["outcome"] = "cancelled"
    if fault == "spent":
        deploy["attempted_placements"] = 1
    if fault == "late":
        call["elapsed_ms"] = 6900
    if fault == "advice":
        deploy["advice"] = {}
    if fault == "skip":
        metrics["deployment_error"] = c.MODEL_SKIP
    if fault in ("filtered", "wrong_request", "wrong_opponent"):
        metrics.update(searches=[dict(decision=dict(should_attack=False)),
                                 dict(decision=dict(should_attack=True))][:count])
        call.update(sequence=2 if fault == "wrong_request" else 1, opponent=int(fault == "wrong_opponent"))
        if count == 1:
            call.update(sequence=0)
    if fault in ("", "old", "message") or fault == "filtered" and count == 2:
        c._discarded_reply(call, deploy, metrics)
    else:
        with pytest.raises(c.REFUSED):
            c._discarded_reply(call, deploy, metrics)


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(c.prior, "REPORTS", tmp_path/c.prior.CAMPAIGN_PATH)
    p = tmp_path/"app.toml"
    p.write_text(f"""
[adb]
manual_serial = "127.0.0.1:16416"
[mumu]
install_dir = "{tmp_path.as_posix()}"
instance_index = 1
[runtime]
report_dir = "{tmp_path.as_posix()}/reports"
[hybrid_ai]
battle_enabled = true
activity_enabled = true
max_cost_cny = 20
max_requests = 100
""")
    return p


@pytest.mark.parametrize("step", ("readonly", "board", *c.STEPS))
def test_preview_never_contacts_device_or_reserves(config, step, monkeypatch):
    monkeypatch.setattr(c, "historical", lambda *_: pytest.fail("history read"))
    monkeypatch.setattr(c.TrialRunner, "_connect", lambda *_: pytest.fail("device"))
    plan = c.run(step, config)
    assert plan["mode"] == "dry-run" and plan["checks"]["device_checked"] is False
    assert not list(c.directory().glob("*.reserved.json"))
    paid = step in c.STEPS
    assert plan["plan"]["searches"] == 2*paid
    assert bool(plan["checks"]["blockers"]) == (paid and not step.startswith("old"))
    if paid:
        cfg, _ = c.prepare(config, step, "", True)
        assert prepare_queue(cfg) == cfg
        assert cfg.stop.max_runs == 1 and cfg.routine.max_gold == 3600
        assert cfg.routine.tasks[0].resource_filter.min_total == 300000


def write_readonly(root, token, source=SOURCE):
    folder = root/f"readonly-{token}/frames"
    folder.mkdir(parents=True)
    samples = []
    for i in range(2):
        adb = root/f"readonly-{token}-{i}.png"
        native = folder/f"{i+1:05}-readonly.png"
        adb.write_bytes(bytes([i]))
        native.write_bytes(bytes([i+2]))
        samples.append(dict(adb=c.digest(adb), native=c.digest(native)))
    sample = root/f"sample-{token}.json"
    c.prior._save(sample, dict(version="19.32.21", samples=samples))
    c.prior._save(root/f"readonly-{token}.json", dict(run=token, passed=True, source=source,
                                                    evidence=c.digest(sample)))


FAILED = "20261225-010101-000000-12345678"
FRESH = "f" * 32


def unpaid_menu(root, fault=""):
    write_readonly(root, FRESH)
    old = root/FAILED
    (old/"frames").mkdir(parents=True)
    start, end = old/"frames/home.png", old/"frames/menu.png"
    start.write_bytes(b"home")
    if fault != "missing":
        end.write_bytes(b"menu")
    inventory = dict(gold=70000, elixir=500, dark_elixir=70, gems=3)
    reason = "奖励、弹窗或异常画面，停止验收"
    metrics = dict(receipt_kind="battle", search_count=0, searches=[], search_cost_gold=0, search_cost_elixir=0,
                   confirmed_search_cost_gold=0, search_cost_dark_elixir=0, resources_before=inventory,
                   strategy="edrag_hybrid", deployment=None, settlement_observed=None)
    if fault == "paid":
        metrics["confirmed_search_cost_gold"] = 1800
    if fault == "receipt":
        metrics["searches"].append({"search": 1})
    origin = SOURCE if fault == "same" else "b"*64
    summary = dict(core_complete=False, completed=["launch"], initial=inventory, final=None)
    p = dict(errors=[], hybrid_ai=dict(records=[{}] if fault == "model" else []),
             source_fingerprint_sha256=origin, single_round=summary)
    tasks = [dict(task="launch", status="succeeded"), dict(task="trial", status="failed", reason=reason, metrics=metrics)]
    c.prior._save(root/f"run-{FAILED}.json", dict(run_id=FAILED, events_path=str(old/"events.jsonl"),
                  mode="live", profile="daily", failures=1, goals_completed=0, battles_completed=0,
                  provenance=p, task_results=tasks))
    c.prior._save(root/"short-1.reserved.json", c.slice_for("short-1"))
    c.prior._save(root/"short-1.result.json", dict(stage="short-1", passed=False, run=FAILED))
    point = [82, 628]
    button = dict(name="attack", point=point)
    village = dict(resources=inventory, buttons=[button], village_type="home")
    menu = dict(mode="regular", search_cost_gold=1900 if fault == "price" else 1800,
                buttons=[dict(name="find_match_regular"), dict(name="edit_army")],
                ocr=[dict(text="12小时10分钟后刷新2个新宝箱", bbox=[800, 570, 1100, 603], confidence=.99),
                     dict(text="胜利之星奖励")])
    if fault == "extra":
        menu["buttons"].append(dict(name="claim"))
    if fault == "popup":
        menu["ocr"].append(dict(text="领取奖励"))
    transport = dict(operation="tap", input_id=1, point=[164, 1256])
    events = [dict(kind="session_connected", client_version="19.32.22" if fault == "version" else "19.32.21",
                   transport="mumu_native"), dict(kind="single_checkpoint"), dict(kind="task_result"),
              dict(kind="single_checkpoint"),
              dict(kind="observation", frame=str(start), scene="village", observations=village),
              dict(kind="tap", scene="village", frame=str(start), point=point, reason="Recognized attack: 图标"),
              dict(kind="input_prepared", **transport), dict(kind="input_returned", simulated=False, **transport),
              dict(kind="observation", frame=str(end), scene="search", confidence=.9, observations=menu),
              dict(kind="acceptance_stop", reason=reason), dict(kind="task_result")]
    if fault == "input":
        events.insert(8, dict(kind="swipe"))
    if fault == "unknown":
        events[7]["kind"] = "input_unknown"
    if fault == "point":
        events[7]["point"] = [500, 700]
    def log(folder, start_time, rows):
        (folder/"events.jsonl").write_text("".join(json.dumps(dict(e, time=i+start_time, run=folder.name))+"\n"
                                                  for i, e in enumerate(rows)), encoding="utf-8")
    log(old, 1, events)
    folder = root/f"readonly-{FRESH}"
    current = [dict(kind="session_connected", client_version="19.32.21")]
    for i in range(1, 3):
        values = inventory if i == 1 or fault != "balance" else dict(inventory, gold=68200)
        current.append(dict(kind="observation", frame=str(folder/f"frames/{i:05}-readonly.png"), scene="village",
                            observations=dict(village_type="home", resources=values)))
    log(folder, 0 if fault == "stale" else 30, current)
    return root


@pytest.mark.parametrize("fault", ["balance", "paid", "receipt", "input", "unknown", "point", "popup", "model",
                                   "price", "version", "same", "stale", "extra", "missing"])
def test_reject_uncertain_or_spent_menu(config, fault):
    root = unpaid_menu(c.directory(), fault)
    with pytest.raises(c.REFUSED):
        c.check_history(root, c.slice_for("short-1"), FRESH, AI, SOURCE, Decimal(".80"), FAILED)
    assert not (root/"short-1.continuation.json").exists()


@pytest.mark.parametrize("fault", ["", "paid", "model", "input", "popup", "same", "balance", "stale",
                                   "position", "other", "hash", "calls", "pending", "display", "uncertain",
                                   "hourly", "bonus", "wrong_timer", "account", "recovery", "launch"])
def test_later_free_menu_stop_needs_receipt_and_new_matching_home(config, monkeypatch, fault):
    root = unpaid_menu(c.directory(), fault)
    report = root/f"run-{FAILED}.json"
    data = c.read(report)
    data["provenance"]["single_round"]["recovery_stats"] = dict(requests=int(fault == "recovery"))
    report.write_text(json.dumps(data))
    log = root/FAILED/"events.jsonl"
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    events[0].update(logical_display_id=3, physical_display_id=5, launch_issued=fault == "launch",
                     launch_requested=False, reused_foreground=False)
    village = events[4]
    village.update(confidence=.99)
    extra = Path(village["frame"]).with_name("prior.png")
    extra.write_bytes(b"village")
    events.insert(4, dict(village, frame=str(extra), observations=dict(village["observations"],
                          account_in_use=fault == "account")))
    menu = events[-3]["observations"]
    if fault != "hourly":
        menu["ocr"][0]["text"] = ("51分钟60秒" if fault == "wrong_timer" else "51分钟5秒")+"后刷新1个新宝箱"
    menu["ocr"][1]["bbox"] = [22 if fault == "position" else 230, 659, 344, 681]
    if fault == "other":
        menu["ocr"].append(dict(text="点击这里"))
    if fault == "bonus":
        menu["star_bonus"] = {}
    log.write_text("".join(json.dumps(e)+"\n" for e in events))
    folder = root/f"review-{FAILED}"
    folder.mkdir()
    c.prior._save(folder/"summary.json", dict(run=FAILED, returned_inputs=[1],
                  calls=[{}] if fault == "calls" else [], unpaired=[], unknown_inputs=[2] if fault == "uncertain" else [],
                  report_sha256=c.digest(report), events_sha256="invalid" if fault == "hash" else c.digest(log)))
    if fault == "pending":
        c.prior._save(folder/"single-pending.json", {})
    fresh = root/f"readonly-{FRESH}"/"events.jsonl"
    rows = [json.loads(line) for line in fresh.read_bytes().splitlines()]
    rows[0].update(logical_display_id=7 if fault == "display" else 3, physical_display_id=5, transport="mumu_native")
    for row in rows[1:]:
        row["confidence"] = .99
    fresh.write_text("".join(json.dumps(e)+"\n" for e in rows))
    monkeypatch.setattr(c, "inventory", lambda snap: snap.observations["resources"])
    monkeypatch.setattr(c, "reference_home", lambda: None)
    monkeypatch.setattr(c, "account", lambda *a: None)
    args = root, c.slice_for("short-1"), FAILED, FRESH, SOURCE
    if fault:
        with pytest.raises(c.REFUSED):
            c._replacement(*args)
    else:
        prior = c._replacement(*args)["prior"]
        assert prior["searches"] == prior["gold"] == 0 and prior["retained_cny"] == "0.10"
        assert len(prior["menu_only"]) == 2


@pytest.mark.parametrize("fault", ["", "fast", "missing", "paid", "charge", "input", "order", "wrong_button",
                                   "other", "account", "login", "network", "maintenance", "weak", "repeated",
                                   "reward", "changed", "display", "stale", "retained", "unpaired", "bad_point"])
def test_presearch_network_interruption_requires_two_free_inputs_and_identical_home(config, monkeypatch, fault):
    root = unpaid_menu(c.directory(), "paid" if fault == "charge" else "")
    report = root/f"run-{FAILED}.json"
    data = c.read(report)
    summary = data["provenance"]["single_round"]
    summary["recovery_stats"] = dict(requests=0)
    report.write_text(json.dumps(data))
    path = root/FAILED/"events.jsonl"
    old = [json.loads(line) for line in path.read_bytes().splitlines()]
    old[0].update(logical_display_id=3, physical_display_id=5, launch_issued=False,
                  launch_requested=False, reused_foreground=False)
    old[1].update(task="launch", state="confirmed", balances=summary["initial"])
    old[3].update(task="battle", state="started", completed=["launch"])
    def view(n, scene, info):
        target = path.parent/"frames"/f"proof-{n}.png"
        if fault != "missing" or n != 12:
            target.write_bytes(str(n).encode())
        return dict(kind="observation", scene=scene, frame=str(target), confidence=.95, observations=info)
    home = [view(i, "village", old[4]["observations"]) for i in range(8)]
    old[5]["frame"] = home[6]["frame"]
    menu = old[8]["observations"]
    menu["buttons"][0]["point"] = [195, 518]
    first = view(8, "search", menu)
    point = [195, 518] if fault != "bad_point" else [900, 518]
    tap = dict(kind="tap", frame=first["frame"], scene="search", reason="Recognized find_match_regular", point=point)
    transport = dict(operation="tap", point=[390, 1036], input_id=2)
    army = dict(army=dict(troops=dict(capacity=352)), buttons=[dict(name="attack")])
    retry = dict(name="retry", confidence=.99, point=[355, 420], bbox=[330, 405, 380, 433])
    rows = [dict(text="连接中断", confidence=.99, bbox=[330, 285, 430, 325]),
            dict(text="网络连接丢失，无法连接到服务器。", confidence=.99, bbox=[330, 335, 705, 358]),
            dict(text="重试", confidence=.99, bbox=retry["bbox"])]
    end = view(12, "disconnected", dict(ocr=rows, buttons=[retry]))
    events = [old[0], *home[:2], old[1], old[2], *home[2:6], old[3], home[6], *old[5:8]]
    if fault != "fast":
        events.append(home[7])
    events += [first, tap, dict(kind="input_prepared", **transport),
               dict(kind="input_returned", simulated=False, **transport)]
    if fault != "fast":
        events.extend([view(9, "search", menu), view(10, "training", army)])
    events.extend([view(11, "training", army), end, *old[-2:]])
    if fault == "paid":
        events.insert(-3, dict(kind="search_reserved"))
    if fault == "input":
        events.insert(-3, dict(kind="input_unknown"))
    if fault == "order":
        events[-4], events[-3] = events[-3], events[-4]
    if fault == "wrong_button":
        retry["point"] = [1148, 643]
    if fault == "other":
        tap["reason"] = "Recognized edit_army"
    if fault in ("account", "login", "maintenance"):
        rows.append(dict(text={"account": "另一台设备", "login": "登录验证", "maintenance": "维护"}[fault],
                         confidence=.99, bbox=[330, 365, 480, 388]))
    if fault == "network":
        rows[1]["text"] = "普通弹窗"
    if fault == "weak":
        rows[1]["confidence"] = .7
    if fault == "repeated":
        end["observations"]["repeated_pixels"] = True
    if fault == "reward":
        army["battle_reward"] = {}
    path.write_text("".join(json.dumps(dict(e, run=FAILED, time=i))+"\n" for i, e in enumerate(events)))
    folder = root/f"review-{FAILED}"
    folder.mkdir()
    c.prior._save(folder/"summary.json", dict(run=FAILED, returned_inputs=[1, 2], calls=[],
                  unpaired=[1] if fault == "unpaired" else [], unknown_inputs=[],
                  report_sha256=c.digest(report), events_sha256=c.digest(path)))
    if fault == "retained":
        c.prior._save(folder/"single-pending.json", {})
    fresh = root/f"readonly-{FRESH}"/"events.jsonl"
    after = [json.loads(line) for line in fresh.read_bytes().splitlines()]
    after[0].update(logical_display_id=5 if fault == "display" else 3, physical_display_id=5, transport="mumu_native")
    for row in after[1:]:
        row["confidence"] = .95
    if fault == "stale":
        after[0]["time"] = 1
    if fault == "changed":
        after[-1]["observations"]["resources"]["gold"] -= 1800
    fresh.write_text("".join(json.dumps(e)+"\n" for e in after))
    monkeypatch.setattr(c, "inventory", lambda snap: snap.observations["resources"])
    monkeypatch.setattr(c, "reference_home", lambda: None)
    monkeypatch.setattr(c, "account", lambda *a: None)
    args = root, c.slice_for("short-1"), FAILED, FRESH, SOURCE
    if fault in ("", "fast"):
        result = c._replacement(*args)["prior"]
        assert result["searches"] == result["gold"] == 0 and result["retained_cny"] == "0.10"
        assert len(result["network_only"]) == (10 if fault else 13)
    else:
        with pytest.raises(c.REFUSED):
            c._replacement(*args)


def test_one_explicit_continuation_without_refund(config, monkeypatch):
    root = unpaid_menu(c.directory())
    first, second = c.slice_for("short-1"), c.slice_for("short-2")
    before = [c.digest(path) for path in sorted(root.glob("short-1.*"))]

    def check(plan=first, reviewed=FRESH, unpaid=FAILED, ai=AI):
        return c.check_history(root, plan, reviewed, ai, SOURCE, Decimal(".80"), unpaid)

    assert check() == Decimal("1.00")
    for opts in [dict(unpaid=None), dict(unpaid="bad"), dict(plan=second), dict(ai=replace(AI, max_cost_cny=.95))]:
        with pytest.raises(c.REFUSED):
            check(**opts)
    c.prior._save(root/"short-1.continuation.json", c._unpaid_proof(root, FAILED, FRESH, SOURCE))
    with pytest.raises(c.REFUSED):
        check()
    with pytest.raises(c.REFUSED):
        check(second, "ok", None)
    receipt = dict(passed=True, source=SOURCE, run="ok", stage="short-1")
    c.prior._save(root/"short-1.continued.json", receipt)
    monkeypatch.setattr(c, "audit", lambda *args: receipt)
    assert check(second, "ok", None) == Decimal("1.10")
    assert before == [c.digest(root/f"short-1.{kind}.json") for kind in ("reserved", "result")]
    (root/FAILED/"frames/home.png").write_bytes(b"changed")
    with pytest.raises(c.REFUSED):
        check(second, "ok", None)


@pytest.mark.parametrize("stage", ["readonly", "board", "short-2", "old-01"])
def test_continuation_is_never_another_stage(config, stage):
    with pytest.raises(c.REFUSED):
        c.run(stage, config, check_ledger=True, unpaid=FAILED)


def test_order_history_and_total_cost_are_rechecked(config, monkeypatch):
    root = c.directory()
    root.mkdir(parents=True)
    token = "a"*32
    write_readonly(root, token)
    def audit(root, plan, run):
        return dict(run=run, passed=True, stage=plan["stage"], source=SOURCE)

    monkeypatch.setattr(c, "audit", audit)
    pages = []
    for index, stage in enumerate(c.STEPS):
        plan = c.slice_for(stage)
        with pytest.raises(c.REFUSED):
            c.check_history(root, plan, "wrong", AI, SOURCE, Decimal(".8"))
        total = c.check_history(root, plan, token, AI, SOURCE, Decimal(".8"))
        if index == 2:
            with pytest.raises(c.REFUSED):
                c.check_history(root, plan, token, replace(AI, max_cost_cny=1), SOURCE, Decimal(".8"))
        c.prior._save(root/f"{stage}.reserved.json", plan)
        with pytest.raises(c.REFUSED):
            c.check_history(root, plan, token, AI, SOURCE, Decimal(".8"))
        token = f"run-{stage}"
        c.prior._save(root/f"{stage}.result.json", audit(root, plan, token))
        pages.append(plan)
    assert total == Decimal("2.20")
    assert sum(p["searches"] for p in pages[:4]) == 8
    assert sum(p["gold"] for p in pages) == 86400
    assert sum(p["searches"] for p in pages) == 48
    assert [p["strategy"] for p in pages[4:]] == ["single_edge", "edrag_hybrid"]*10
    with pytest.raises(c.REFUSED):
        c.slice_for("new-11")
    with pytest.raises(c.REFUSED):
        c.slice_for("short-1", "current")


@pytest.mark.parametrize("stage", ["old-01", "new-01"])
@pytest.mark.parametrize("games", ["current", "accept_one"])
def test_games_share_battle_and_transport_limits(config, stage, games):
    cfg, _ = c.prepare(config, stage, games, True)
    assert cfg.routine.tasks[0].games_mode == games
    assert len(cfg.routine.tasks) == cfg.stop.max_runs == 1
    assert cfg.hybrid_ai.max_requests == (2 if stage.startswith("old") else 4)
    assert cfg.routine.max_searches == 2 and cfg.routine.max_gold == 3600


def test_desktop_unsaved_and_restored_same_preflight(config):
    base = load_config(config)
    prepared, _ = c.prepare(config, "short-1", "", False)
    options = replace(desktop.RunOptions.from_config(base), routine=prepared.routine, dry_run=False)
    settings = desktop.settings_path(config)
    desktop.save_options(settings, options)
    restored = desktop.load_options(settings, base)
    assert restored.dry_run
    edited = replace(restored, routine=replace(restored.routine, max_gold=1800))
    def plan(opts):
        return preflight.offline(prepare_queue(desktop.desktop_config(config, opts)))["plan"]
    assert plan(options) == plan(restored) == preflight.offline(prepared)["plan"]
    assert plan(edited) != plan(restored) and desktop.load_options(settings, base) == restored


def test_real_second_process_lock_and_pending(config):
    code = ("from autococ.queue_lock import run_lock\nfrom autococ.errors import FlowError\n"
            "try:\n with run_lock(): pass\nexcept FlowError: raise SystemExit(7)")
    def child():
        return subprocess.run([sys.executable, "-B", "-c", code], timeout=15, env=os.environ.copy()).returncode
    with run_lock():
        assert child() == 7
    assert child() == 0
    mark = PendingAction(Path.home()/".autococ/single-pending.json", "test")
    mark.begin("battle")
    with pytest.raises(FlowError), live_guard(load_config(config)):
        pytest.fail("unresolved action admitted")


def test_storage_interrupt_and_low_space(config, monkeypatch):
    cfg = load_config(config)
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda _: SimpleNamespace(free=2))
    with pytest.raises(FlowError), live_guard(cfg):
        pytest.fail("insufficient space")
    pending = PendingAction(Path.home()/".autococ/single-pending.json", "test")
    def broken(_):
        raise OSError
    monkeypatch.setattr(os, "fsync", broken)
    with pytest.raises(OSError):
        pending.begin("request")
    with pytest.raises(FlowError):
        PendingAction(pending.path, "another").check()


@pytest.mark.parametrize("point", [(0, 0), (1279, 719), (640, 360), (1, 718), (639, 359)])
def test_coordinates_round_trip(point):
    small, large = (1280, 720), (2560, 1440)
    actual = scale_point(point, from_resolution=small, to_resolution=large)
    assert actual == tuple(2*v for v in point)
    assert scale_point(actual, from_resolution=large, to_resolution=small) == point


def test_account_history_integrity_and_partial_write(config):
    old = c.prior.REPORTS
    old.mkdir(parents=True)
    for i, name in enumerate(("latency", "first", "replacement-first")):
        count = 12 if not i else 2
        mark = dict(stage="first" if i else "latency", requests=count, cny=str(c.RESERVE_CNY*count),
                    searches=2 if i else 0, gold=3600 if i else 0)
        if i == 2:
            mark["replacement_for"] = run
        c.prior._save(old/f"{name}.reserved.json", mark)
        if i:
            run = f"20261226-000000-000000-0000000{i}"
            c.prior._save(old/f"{name}.result.json", dict(stage="first", passed=False, run_id=run))
            path = old/f"run-{run}.json"
            c.prior._save(path, dict(mode="live", run_id=run, battles_completed=0,
                                    provenance=dict(single_round=dict(initial=dict(gold=5000, gems=100)))))
            folder = old/f"review-{run}"
            folder.mkdir()
            c.prior._save(folder/"receipt.json", dict(run=run, complete=False, game_gold=1800,
                deployment_attempts=0, paid_searches=1, report_sha256=c.digest(path),
                initial=dict(gold=5000, gems=100), final=dict(gold=3200, gems=100)))
    assert c.historical(old) == Decimal(".8")
    path.write_text("{}")
    with pytest.raises((KeyError, c.REFUSED)):
        c.historical(old)
    (old/"active.lock").touch()
    with pytest.raises(c.REFUSED):
        c.historical(old)


def test_cli_preflight_uses_saved_plan_without_connecting(config, monkeypatch, capsys):
    from autococ import cli
    from autococ.routine_config import routine_to_dict
    cfg, _ = c.prepare(config, "short-1", "", False)
    path = config.parent/"plan.json"
    path.write_text(json.dumps(routine_to_dict(cfg.routine)))
    monkeypatch.setattr(cli, "DeviceManager", lambda *_a, **_kw: pytest.fail("device discovered"))
    code = cli.main(["run", "--preflight", "--config", str(config), "--routine", str(path)])
    result = json.loads(capsys.readouterr().out)
    assert code == 2 and result["key_present"] is False
    assert result["plan"] == preflight.offline(cfg)["plan"]
    assert result["first_paid_task"] == "trial" and result["device_checked"] is False


@pytest.mark.parametrize("fault", ["ok", "frozen", "time", "other", "input", "scene", "native"])
def test_two_independent_native_and_adb_checks(config, fault, monkeypatch):
    root = c.directory()
    root.mkdir(parents=True)
    monkeypatch.setattr(c, "reference_home", lambda: config)
    monkeypatch.setattr(c, "inventory", lambda f: f.balance)
    calls = iter([("01", b"A"), ("01" if fault == "time" else "02", b"A" if fault == "frozen" else b"B")])
    frame = SimpleNamespace(scene="village", balance=4, observations=dict(village_type="home"),
                            screenshot_path=config)
    native = SimpleNamespace(scene="unknown" if fault == "scene" else "village", screenshot_path=config,
                             balance=5 if fault == "other" else 4,
                             observations=dict(village_type="home", repeated_pixels=fault == "native"))
    session = SimpleNamespace(reader=SimpleNamespace(read=lambda: next(calls)), check_device=lambda: None,
                              recognizer=SimpleNamespace(recognize=lambda _: frame), action_count=int(fault == "input"),
                              observe=lambda _: native)
    if fault == "ok":
        assert len(c.read_samples(session, root, "test", lambda *_: None)) == 2
    else:
        with pytest.raises(c.REFUSED):
            c.read_samples(session, root, "test", lambda *_: None)


def test_crash_marker_is_not_a_stale_os_lock(config):
    root = c.directory()
    root.mkdir(parents=True)
    with run_lock():
        assert any("锁" in msg for msg in preflight.offline(load_config(config))["blockers"])
    assert not any("锁" in msg for msg in preflight.offline(load_config(config))["blockers"])
    (root/"active.lock").touch()
    with pytest.raises(FlowError), live_guard(load_config(config)):
        pytest.fail("interrupted trial bypassed")


@pytest.mark.parametrize("continued", [False, True])
def test_synthetic_failed_stage_cannot_be_run_again(config, monkeypatch, continued):
    root = c.directory()
    root.mkdir(parents=True)
    cfg, _ = c.prepare(config, "short-1", "", True)
    monkeypatch.setattr(c, "historical", lambda _: Decimal(".80"))
    monkeypatch.setattr(c.prior, "_key", lambda *_a, **_kw: None)
    monkeypatch.setattr(c, "offline", lambda cfg: dict(fingerprint=SOURCE, blockers=[]))
    if continued:
        unpaid_menu(root)
        original = c.digest(root/"short-1.result.json")
    else:
        write_readonly(root, FRESH)
    runs = []
    def failed(self, routine):
        runs.append(routine)
        return SimpleNamespace(run_id="failed", failures=1)
    monkeypatch.setattr(c.TrialRunner, "run_routine", failed)
    def invoke():
        return c.run("short-1", config, reviewed=FRESH, live=True, allow_scout=True,
                     unpaid=FAILED if continued else None)
    assert invoke()["passed"] is False
    with pytest.raises(c.REFUSED):
        invoke()
    assert len(runs) == 1 and c.read(root/"short-1.reserved.json") == c.slice_for("short-1")
    assert not (root/"active.lock").exists()
    if continued:
        assert c.digest(root/"short-1.result.json") == original
        assert c.read(root/"short-1.continuation.json")["unpaid"] == FAILED
        assert c.read(root/"short-1.continued.json") == dict(stage="short-1", passed=False, run="failed")


PAID = "20261225-030303-000000-12345678"
NEXT = "d"*32
FIXED = "c"*64


def paid_scout(root, fault="", *, selected=False):
    unpaid_menu(root)
    step = c.slice_for("short-1")
    save = c.prior._save
    save(root/"short-1.continuation.json", c._unpaid_proof(root, FAILED, FRESH, SOURCE))
    save(root/"short-1.continued.json", dict(stage="short-1", passed=False, run=PAID))
    folder = root/PAID
    folder.mkdir()
    frames = folder/"frames"
    frames.mkdir()

    def frame_path(name):
        return str(frames/f"{name}.png")

    report, log = root/f"run-{PAID}.json", folder/"events.jsonl"
    review = root/f"review-{PAID}"
    review.mkdir()
    pending = review/"single-pending.json"
    save(pending, dict(run=PAID, action="battle"))
    before = dict(gold=70000, elixir=500, dark_elixir=70, gems=3)
    after = dict(before, gold=68200, gems=2 if fault == "gems" else 3)
    net = {k: after[k]-v for k, v in before.items()}
    summary = dict(core_complete=False, completed=["launch"], initial=before, final=after, net=net)
    deploy = dict(completed=False, attempted_placements=int(fault == "placed"), issued_placements=0,
                  deployed_units=0, actions=[])
    amounts = dict(gold=0, elixir=0, dark_elixir=0)
    reason = "Scout identity changed" if fault != "reason" else "Unknown"
    if fault.startswith("disputed"):
        reason = "Unconfirmed scout resource reading"
        deploy["evidence"] = [frame_path(k) for k in ("candidate", "scout", "zoom", "boundary")]
    metrics = dict(receipt_kind="battle", rounds_completed=1, returned_home=True, inventory_reconciled=True,
                   battle_id="one", search_count=1, searches=[dict(search_cost_gold=1800)], search_cost_gold=1800,
                   confirmed_search_cost_gold=1800, search_cost_elixir=0, search_cost_dark_elixir=0, stars=0,
                   percentage=0, deployment=deploy, deployment_error=reason, strategy=step["strategy"],
                   resources_before=before, resources_after=after, inventory_delta=net,
                   settlement_observed=dict(loot=amounts, bonus=amounts))
    for prefix in ("battle_credited_", "chest_credited_", "overflow_"):
        metrics.update({prefix+k: 0 for k in amounts})
    proof = dict(errors={}, source_fingerprint_sha256=SOURCE, single_round=summary,
                 hybrid_ai=dict(records=[{}] if fault == "model" else []))
    if selected:
        proof["hybrid_ai"]["records"] = [dict(
            kind="battle", outcome="ok", phase="validated", http_status=200,
            transport_started=True, battle_id="one", reserved_cny=.05, prepared_ms=30,
            elapsed_ms=300 if fault == "late" else 120, window_ms=250)]
        deploy.update(strategy="edrag_hybrid", offensive_actions=0, spells_used=0, hero_abilities=0,
                      siege_deployed=0, advice=dict(entry=["B", "A"]), decision_sec=1, decision_window_sec=12,
                      minimum_zoom=dict(verified=True, gesture_count=1, frame=frame_path("zoom")),
                      zoom_probes=[dict(frame=frame_path("zoom"), converged=True)])
    tasks = [dict(task="launch", status="succeeded"), dict(task="trial", status="failed", reason=reason, metrics=metrics)]
    save(report, dict(run_id=PAID, events_path=str(log), mode="live", profile="daily", failures=1,
                      goals_completed=0, battles_completed=0, provenance=proof, task_results=tasks))
    connected = dict(kind="session_connected", client_version="19.32.21", transport="mumu_native")
    rows = [connected]
    for i, (scene, reason) in enumerate([("village", "attack"), ("search", "find_match_regular"),
                                        ("training", "attack"), ("settlement", "return_home")], 1):
        if i == 3:
            rows.append(dict(kind="search_reserved", cost=1800))
        if i == 4:
            rows.append(dict(kind="observation", scene="enemy_village", frame="scout"))
            if selected:
                gesture = dict(input_id=4, operation="zoom_out", point=None)
                slots = [dict(kind="troop", unit_id=k, count=n, point=[60+100*j, 650])
                         for j, (k, n) in enumerate(c.ROSTER)]
                selection = dict(input_id=5, operation="tap", point=[120, 1300])
                if fault == "wrong_card":
                    slots[0]["point"] = [45, 650]
                rows.extend([dict(kind="input_prepared", **gesture),
                             dict(kind="input_returned", simulated=fault == "simulated", **gesture),
                             dict(kind="observation", scene="enemy_village", frame="zoom",
                                  observations=dict(battle=dict(slots=slots))),
                             dict(kind="zoom_observed", frame="zoom", converged=fault != "unstable"),
                             dict(kind="line_minimum_zoom", frame="zoom", verified=True, gesture_count=1),
                             dict(kind="tap", scene="enemy_village", frame="zoom",
                                  reason="Reveal hybrid troop boundary", point=[60, 650]),
                             dict(kind="input_prepared", **selection),
                             dict(kind="input_returned", simulated=False, **selection)])
                if fault in {"disputed", "disputed_clean"}:
                    tag = "unverified_scout_amount" if fault == "disputed" else "full_ocr"
                    rows.append(dict(kind="observation", scene="enemy_village", frame="boundary", confidence=.95,
                                     observations=dict(resource_evidence=dict(elixir=dict(source=tag)))))
                i = 6
        sig = dict(input_id=i, operation="tap", point=[20, 40])
        rows.extend([dict(kind="observation", scene=scene, frame=str(i)),
                     dict(kind="tap", scene=scene, frame=str(i), reason="Recognized "+reason+": x", point=[10, 20]),
                     dict(kind="input_prepared", **sig), dict(kind="input_returned", simulated=False, **sig)])
    if fault == "unknown":
        rows[-1]["kind"] = "input_unknown"
    if fault == "mismatch":
        rows[-1]["point"] = [20, 41]
    rows.extend([dict(kind="observation", scene="village", frame="home", observations=dict(village_type="home")),
                 dict(kind="task_result")])

    def events(path, start, items):
        path.write_text("".join(json.dumps(dict(row, run=path.parent.name, time=start+i, battle_id="one"))+"\n"
                                for i, row in enumerate(items)))

    for row in rows:
        if "frame" in row:
            row["frame"] = frame_path(row["frame"])
        if row["kind"] == "observation":
            Path(row["frame"]).write_bytes(row["scene"].encode())
    events(log, 50, rows)
    home = []
    for i in (1, 2):
        image = review/f"return-{i}-123.png"
        image.write_bytes(bytes([i]))
        home.append(dict(file=image.name, sha256=c.digest(image)))
    save(review/"receipt.json", dict(run=PAID, stage="short-1", passed=False, completed=False,
         paid_searches=1, game_gold=1800, gems_spent=0, deployments=0, calls=int(selected), report_sha256=c.digest(report),
         events_sha256=c.digest(log), pending_sha256=c.digest(pending), initial=before, final=after, home=home))
    if fault == "changed":
        image.write_bytes(b"changed")
    if fault == "pending":
        pending.write_bytes(b"{}")
    write_readonly(root, NEXT, source=FIXED)
    fresh = root/f"readonly-{NEXT}"
    events(fresh/"events.jsonl", 42 if fault == "stale" else 100, [connected]+[
        dict(kind="observation", frame=str(fresh/f"frames/{i:05}-readonly.png"), scene="village",
             observations=dict(village_type="home")) for i in (1, 2)])
    return step


def test_history_releases_reference_scope_before_returning_to_live_code(config, monkeypatch):
    from autococ import hybrid_samples_capture as capture
    root = c.directory()
    plan = paid_scout(root, "", selected=True)
    original = c._replacement
    scopes = []

    def replay(*args):
        scope = capture._replay_reference.get()
        assert scope is not None
        scopes.append(scope)
        return original(*args)

    monkeypatch.setattr(c, "_replacement", replay)
    for _ in range(2):
        assert c.check_history(root, plan, NEXT, AI, FIXED, Decimal(".80"), replace_failed=PAID) == Decimal("1.10")
        assert capture._replay_reference.get() is None
    assert len(scopes) == 2 and scopes[0] is not scopes[1]


@pytest.mark.parametrize("fault", ["gems", "placed", "model", "reason", "unknown", "mismatch", "changed",
                                   "pending", "stale", "disputed"])
def test_reject_incomplete_paid_review(config, fault):
    root = c.directory()
    plan = paid_scout(root, fault)
    with pytest.raises(c.REFUSED):
        c.check_history(root, plan, NEXT, AI, FIXED, Decimal(".80"), replace_failed=PAID)


@pytest.mark.parametrize("fault", ["", "late", "wrong_card", "simulated", "unstable", "placed", "unknown",
                                   "disputed", "disputed_missing", "disputed_clean"])
def test_only_confirmed_zoom_and_card_selection_can_precede_scout_failure(config, fault):
    root = c.directory()
    plan = paid_scout(root, fault, selected=True)
    if fault in {"", "disputed"}:
        assert c.check_history(root, plan, NEXT, AI, FIXED, Decimal(".80"), replace_failed=PAID) == Decimal("1.10")
    else:
        with pytest.raises(c.REFUSED):
            c.check_history(root, plan, NEXT, AI, FIXED, Decimal(".80"), replace_failed=PAID)


@pytest.mark.parametrize("fault", ["", "input", "search", "model", "recovery", "launch", "user_stop",
                                   "pending", "account", "inventory", "repeated", "hash", "display", "new_gold"])
def test_home_guard_needs_proof_of_no_control_and_new_matching_sample(config, monkeypatch, fault):
    root = c.directory()
    frames = root/PAID/"frames"
    folder = root/f"review-{PAID}"
    frames.mkdir(parents=True)
    folder.mkdir()
    step = c.slice_for("short-1")
    initial = dict(gold=7700, elixir=70, dark_elixir=5, gems=6)
    reason = "游戏进程或前台显示绑定变化" if fault != "user_stop" else "stop"
    connected = dict(kind="session_connected", transport="mumu_native", client_version="19.32.21",
                     logical_display_id=3, physical_display_id=8, launch_issued=fault == "launch",
                     launch_requested=False, reused_foreground=False)
    views = []
    for i in range(1, 8):
        p = frames/f"{i:05}-home.png"
        p.write_bytes(bytes([1 if fault == "repeated" else i]))
        state = dict(initial, gold=1) if fault == "inventory" and i == 4 else initial
        views.append(dict(kind="observation", frame=str(p), scene="village", confidence=.99, observations=dict(
            village_type="home", resources=state, account_in_use=fault == "account")))
    launch = dict(kind="single_checkpoint", task="launch", state="confirmed", balances=initial)
    battle = dict(kind="single_checkpoint", task="battle", state="started", completed=["launch"])
    rows = [connected, *views[:2], launch, dict(kind="task_result"), *views[2:6], battle, views[-1],
            dict(kind="acceptance_stop", reason=reason), dict(kind="task_result")]
    if fault == "input":
        rows.insert(-2, dict(kind="input_prepared"))
    log = root/PAID/"events.jsonl"
    log.write_text("".join(json.dumps(dict(e, time=i, run=PAID))+"\n" for i, e in enumerate(rows)))
    metrics = dict(search_count=int(fault == "search"), searches=[], search_cost_gold=0, confirmed_search_cost_gold=0,
                   search_cost_elixir=0, search_cost_dark_elixir=0, deployment=None, settlement_observed=None,
                   inventory_reconciled=False, preflight_rejections=[], resources_before=initial, receipt_kind="battle",
                   strategy=step["strategy"])
    summary = dict(core_complete=False, completed=["launch"], initial=initial, final=None, net=None,
                   recovery_stats=dict(requests=int(fault == "recovery")))
    proof = dict(single_round=summary, hybrid_ai=dict(records=[{}] if fault == "model" else []),
                 errors={}, source_fingerprint_sha256=SOURCE)
    report = root/f"run-{PAID}.json"
    c.prior._save(report, dict(run_id=PAID, events_path=str(log), mode="live", profile="daily", failures=1,
        battles_completed=0, goals_completed=0, provenance=proof, task_results=[
            dict(task="launch", status="succeeded"), dict(task="trial", status="failed", reason=reason, metrics=metrics)]))
    c.prior._save(folder/"summary.json", dict(run=PAID, calls=[], returned_inputs=[], unknown_inputs=[], unpaired=[],
                  report_sha256=c.digest(report), events_sha256="x" if fault == "hash" else c.digest(log)))
    if fault == "pending":
        c.prior._save(folder/"single-pending.json", {})
    monkeypatch.setattr(c, "inventory", lambda snap: snap.observations["resources"])
    monkeypatch.setattr(c, "reference_home", lambda: None)
    monkeypatch.setattr(c, "account", lambda *a: None)
    write_readonly(root, NEXT, SOURCE)
    fresh = root/f"readonly-{NEXT}"
    current = [dict(connected, logical_display_id=7 if fault == "display" else 3)]
    for i in (1, 2):
        balance = dict(initial, gold=1) if fault == "new_gold" and i == 2 else initial
        current.append(dict(kind="observation", scene="village", confidence=.99,
                            frame=str(fresh/f"frames/{i:05}-readonly.png"),
                            observations=dict(village_type="home", resources=balance)))
    (fresh/"events.jsonl").write_text("".join(json.dumps(dict(e, time=90+i, run=fresh.name))+"\n"
                                             for i, e in enumerate(current)))
    if not fault:
        prior = c._replacement(root, step, PAID, NEXT, SOURCE)["prior"]
        assert prior["gold"] == prior["searches"] == 0 and prior["retained_cny"] == step["cny"]
    else:
        with pytest.raises(c.REFUSED):
            c._replacement(root, step, PAID, NEXT, SOURCE)


@pytest.mark.parametrize("exhausted", [True, False])
def test_verified_unusable_lines_allow_same_build_review(config, monkeypatch, exhausted):
    root = c.directory()
    plan = paid_scout(root)
    proof = dict(source=FIXED, ended=90, no_lines=exhausted)
    monkeypatch.setattr(c, "_failed_scout", lambda *a: proof)
    if exhausted:
        assert c._replacement(root, plan, PAID, NEXT, FIXED)["prior"] == proof
    else:
        with pytest.raises(c.REFUSED):
            c._replacement(root, plan, PAID, NEXT, FIXED)


@pytest.mark.parametrize("fault", ["", "duplicate", "late", "extra", "missing", "stale", "same", "wrong_map"])
def test_zoom_review_binds_the_disputed_header_to_its_input(config, monkeypatch, fault):
    from autococ import hybrid_battle as battle
    root = c.directory()
    folder = root/PAID/"frames"
    folder.mkdir(parents=True)
    paths = [folder/f"{i}.png" for i in range(3)]
    deploy = dict(evidence=[str(p) for p in paths])
    controls = [dict(time=i) for i in range(13)]
    views = []
    for i, path in enumerate(paths):
        path.write_bytes(path.name.encode())
        name = "casle" if i == 2 and fault != "same" else "castle"
        info = dict(resource_source="enemy_available", resources=dict(gold=10, elixir=20, dark_elixir=30),
                    ocr=[dict(text=name, confidence=.99, bbox=[80, 14, 204, 46])])
        views.append(dict(scene="enemy_village", frame=str(path), time=(8, 9, 11.5)[i],
                          confidence=.95, observations=info))
    if fault == "duplicate":
        views.append(views[2])
    if fault == "late":
        views[2]["time"] = 12.1
    if fault == "extra":
        deploy["minimum_zoom"] = {}
    if fault == "missing":
        paths[2].unlink()
    if fault == "stale":
        views[2]["time"] = 10.5
    monkeypatch.setattr(battle, "_clear_view", lambda f: None)
    monkeypatch.setattr(battle, "_roster", lambda f: None)
    monkeypatch.setattr(battle, "_same_name_pixels", lambda *args: True)
    monkeypatch.setattr(battle, "_motion", lambda *args, **kw: fault != "wrong_map")
    if not fault:
        assert c._heading_receipt(root, PAID, deploy, controls, views) == dict(
            before=c.digest(paths[1]), after=c.digest(paths[2]))
    else:
        with pytest.raises(c.REFUSED):
            c._heading_receipt(root, PAID, deploy, controls, views)


@pytest.mark.parametrize("fault", ["none", "second", "point", "missing", "wrong_clock", "before_input",
                                   "bad_line", "unchanged", "other_unit"])
def test_first_card_reconciliation_requires_actual_consumption(config, monkeypatch, fault):
    from autococ import hybrid_battle as battle, vision
    root = c.directory()
    folder = root/PAID/"frames"
    folder.mkdir(parents=True)
    evidence = [str(folder/f"{i}.png") for i in range(5)]
    _, _, zoom, before, after = evidence
    line = [[340-8*i, 170+6*i] for i in range(10)]
    card = dict(unit_id="electro_dragon", bbox=[35, 600, 100, 692])
    action = dict(unit_id=card["unit_id"], source="army", action="deploy_troop", card_bbox=card["bbox"],
                  before_count=10, before_frame=before, points=[line[0]], issued_points=[line[0]],
                  attempted_placements=1, issued_placements=1, consumed=0)
    deploy = dict(evidence=evidence, line=line, direction="A", boundary_candidates=["A"], first_input_remaining_sec=6,
                  advice=dict(entry=["A"]), actions=[action])
    controls = [{} for _ in range(22)]
    controls[17]=dict(unit=card["unit_id"], frame=before)
    controls[18]=dict(point=line[0], frame=before)
    controls[20]["time"], controls[21]["time"] = 2, 4
    hud = dict(countdown_seconds=780, phase="active", countdown_evidence={"confidence": .83})
    views = []
    for path in (zoom, before, after):
        Path(path).write_bytes(Path(path).name.encode())
        views.append(dict(scene="battle" if path==after else "enemy_village", frame=path, time=3,
                          confidence=.95, observations=dict(battle=hud)))
    if fault == "second":
        action["attempted_placements"] = 2
    elif fault == "point":
        controls[18]["point"] = line[1]
    elif fault == "missing":
        Path(after).unlink()
    elif fault == "wrong_clock":
        hud["countdown_seconds"] = 175
    elif fault == "before_input":
        views[-1]["time"] = 1
    elif fault == "other_unit":
        action["unit_id"] = "archer"
    monkeypatch.setattr(vision, "ScreenshotRecognizer", lambda cfg: SimpleNamespace(
        battle_observer=SimpleNamespace(remember=lambda f: None)))
    monkeypatch.setattr(battle, "_roster", lambda f: [card])
    monkeypatch.setattr(battle, "_motion", lambda *args: True)
    monkeypatch.setattr(battle, "_same_opponent", lambda *args, **kw: None)
    monkeypatch.setattr(battle, "_clear_view", lambda f: None)
    monkeypatch.setattr(battle, "image_at", lambda p: None)
    monkeypatch.setattr(battle, "line_options", lambda image: {} if fault == "bad_line" else {"A": line})
    def confirm(session, frame, seen, expected, *, selected):
        assert selected and seen == card
        actual = 10 if frame.scene == "enemy_village" or fault == "unchanged" else 9
        if actual != expected:
            raise FlowError("unexpected count")
    monkeypatch.setattr(battle, "_confirm_card", confirm)
    if fault == "none":
        assert c._first_card_receipt(root, PAID, deploy, controls, views, zoom) == dict(
            before=c.digest(Path(before)), after=c.digest(Path(after)), before_count=10, after_count=9)
    else:
        with pytest.raises(FlowError):
            c._first_card_receipt(root, PAID, deploy, controls, views, zoom)


def test_paid_review_retains_every_reservation_and_is_single_use(config, monkeypatch):
    root = c.directory()
    plan = paid_scout(root)
    originals = {p: c.digest(p) for p in root.glob("short-1.*.json")}
    def check(stage="short-1", reviewed=NEXT, failed=PAID, ai=AI, source=FIXED):
        return c.check_history(root, c.slice_for(stage), reviewed, ai, source, Decimal(".80"), replace_failed=failed)

    assert check() == Decimal("1.10")
    for args in (dict(failed=None), dict(failed=FAILED), dict(stage="short-2"), dict(source=SOURCE),
                 dict(reviewed=FRESH), dict(ai=replace(AI, max_cost_cny=1.09))):
        with pytest.raises(c.REFUSED):
            check(**args)
    claim = root/f"replacement-{PAID}.json"
    c.prior._save(claim, c._replacement(root, plan, PAID, NEXT, FIXED))
    with pytest.raises(c.REFUSED):
        check()
    receipt = dict(passed=True, stage="short-1", run="new", source=FIXED)
    c.prior._save(root/f"retested-{PAID}.json", receipt)
    monkeypatch.setattr(c, "audit", lambda *args: receipt)
    assert check("short-2", "new", None) == Decimal("1.20")
    assert all(c.digest(p) == sha for p, sha in originals.items())
    with pytest.raises(c.REFUSED):
        check()
    (root/f"review-{PAID}/receipt.json").write_bytes(b"{}")
    with pytest.raises((c.REFUSED, KeyError)):
        check("short-2", "new", None)


def test_paid_review_live_dispatch_once_only(config, monkeypatch):
    root = c.directory()
    paid_scout(root)
    monkeypatch.setattr(c, "historical", lambda _: Decimal(".80"))
    monkeypatch.setattr(c.prior, "_key", lambda *a, **kw: None)
    monkeypatch.setattr(c, "offline", lambda _: dict(fingerprint=FIXED, blockers=[]))
    def launch(self, routine):
        assert (root/f"replacement-{PAID}.json").exists() and (root/"active.lock").exists()
        return SimpleNamespace(run_id="new", failures=1)

    monkeypatch.setattr(c.TrialRunner, "run_routine", launch)
    opts = dict(reviewed=NEXT, replace_failed=PAID)
    assert c.run("short-1", config, check_ledger=True, **opts)["history"]["including_next_cny"] == "1.10"
    assert not list(root.glob("replacement-*.json"))
    c.run("short-1", config, live=True, allow_scout=True, **opts)
    assert c.read(root/f"retested-{PAID}.json")["passed"] is False
    with pytest.raises(c.REFUSED):
        c.run("short-1", config, live=True, allow_scout=True, **opts)


def test_thirty_yuan_limit_includes_old_reservations_and_respects_lower_config(config, monkeypatch):
    root = c.directory()
    write_readonly(root, FRESH)
    monkeypatch.setattr(c, "RESERVE_CNY", Decimal("14.60"))
    def total(limit):
        return c.check_history(root, c.slice_for("short-1"), FRESH, replace(AI, max_cost_cny=limit),
                               SOURCE, Decimal(".80"))

    assert total(30) == Decimal("30.00")
    with pytest.raises(c.REFUSED):
        total(29.99)
    monkeypatch.setattr(c, "RESERVE_CNY", Decimal("14.61"))
    with pytest.raises(c.REFUSED):
        total(100)


@pytest.mark.parametrize("stage", ["readonly", "short-1", "old-02"])
def test_detail_exit_cannot_be_combined_with_another_stage(config, stage):
    with pytest.raises(c.REFUSED):
        c.run(stage, config, check_ledger=True, close_detail=FAILED)
    with pytest.raises(c.REFUSED):
        c.run(stage, config, check_ledger=True, close_list=FAILED)
    with pytest.raises(c.REFUSED):
        c.run("board", config, check_ledger=True, close_list=FAILED, close_detail=FAILED)
    with pytest.raises(c.REFUSED):
        c.run(stage, config, check_ledger=True, close_panel=FAILED)
    for other in ("close_detail", "close_list", "allow_scout", "allow_games", "reviewed", "games"):
        with pytest.raises(c.REFUSED):
            c.run("board", config, check_ledger=True, close_panel=FAILED, **{other: FAILED})


@pytest.mark.parametrize("fault", ["", "old", "changed", "time", "backwards", "display", "pending", "unknown", "balance"])
def test_red_card_exit_only_closes_the_confirmed_panel(config, monkeypatch, fault):
    from autococ import clan_games_navigation as nav
    root = c.directory()
    root.mkdir(parents=True)
    connection = dict(logical_display_id=3, physical_display_id="43")
    def proof(root, run, listing, *, red):
        assert red and not listing and run == FAILED
        return (("red_card", 700), (0, 4), 2500), connection, {"gold": 17}

    monkeypatch.setattr(c, "_board_detail_proof", proof)
    target = SimpleNamespace(logical_id=3, physical_id=44 if fault == "display" else 43)
    actions = []
    session = SimpleNamespace(reader=SimpleNamespace(binding=[target]), action_count=0, last_snapshot=None,
                              pending=PendingAction(root/"pending", FAILED), close=lambda: actions.append("close"),
                              _uncertain_input=fault == "unknown")
    monkeypatch.setattr(c.TrialRunner, "_connect", lambda *args: session)
    if fault == "pending":
        session.pending.begin("fake")
    after = object()
    monkeypatch.setattr(nav, "home", lambda value: value is after)
    monkeypatch.setattr(c, "inventory", lambda value: {"gold": 18 if fault == "balance" else 17})
    monkeypatch.setattr(c, "account", lambda frame, ref: actions.append("home"))
    monkeypatch.setattr(c, "reference_home", lambda: None)
    monkeypatch.setattr(nav.Navigator, "observe", lambda self, label: label)

    def check(label):
        confirm = label.endswith("confirm")
        seconds = (2501 if fault == "backwards" else 1800 if confirm and fault == "time" else 2400)
        changed = fault == "old" or confirm and fault == "changed"
        return ("red_card", 700), (int(changed), 4), seconds

    def close(self, frame):
        assert frame.endswith("confirm")
        actions.append("back")
        session.last_snapshot = after

    monkeypatch.setattr(c, "_red_panel", check)
    monkeypatch.setattr(nav.Navigator, "close", close)
    cfg, _ = c.prior._config(config, "board", live=True, allow_redacted=False)
    if not fault:
        assert c.close_board_detail(cfg, FAILED, red=True)["returned_home"]
        assert actions == ["back", "home", "close"]
    else:
        with pytest.raises(FlowError):
            c.close_board_detail(cfg, FAILED, red=True)
        assert actions == (["back", "close"] if fault == "balance" else ["close"])
    with pytest.raises(FileExistsError):
        c.close_board_detail(cfg, FAILED, red=True)


@pytest.mark.parametrize("fault", ["", "old", "changed", "pending", "display", "balance", "unconfirmed"])
def test_interrupted_list_exit_has_one_back_and_no_taps(config, monkeypatch, fault):
    from autococ import clan_games_navigation as nav
    from autococ.scene import SceneSnapshot

    root = c.directory()
    root.mkdir(parents=True)
    connection = dict(logical_display_id=3, physical_display_id="43")
    point = (947, 432)
    def proof(root, run, listing):
        assert listing and run == FAILED
        return point, connection, {"gold": 17}
    monkeypatch.setattr(c, "_board_detail_proof", proof)
    target = SimpleNamespace(logical_id=3, physical_id=44 if fault == "display" else 43)
    actions = []
    session = SimpleNamespace(reader=SimpleNamespace(binding=[target]), action_count=0, last_snapshot=None,
                              pending=PendingAction(root/"pending", FAILED), close=lambda: actions.append("close"))
    session.back = lambda frame, reason: actions.append(reason)
    session._uncertain_input = fault == "unconfirmed"
    monkeypatch.setattr(c.TrialRunner, "_connect", lambda *args: session)
    if fault == "pending":
        session.pending.begin("fake")
    home = SimpleNamespace(scene="village")
    monkeypatch.setattr(nav, "home", lambda value: value is home)
    monkeypatch.setattr(nav, "event_list", lambda value: value.scene == "unknown")
    monkeypatch.setattr(c, "inventory", lambda value: {"gold": 18 if fault == "balance" else 17})
    monkeypatch.setattr(nav.time, "sleep", lambda s: None)
    def observe(self, label):
        session.last_snapshot = SceneSnapshot("unknown", 0, Path(label), {})
        return session.last_snapshot
    def check(value, initial, *, provider=None):
        if fault == "old" or fault == "changed" and value.screenshot_path.name.endswith("confirm"):
            return (900, 386)
        return point
    monkeypatch.setattr(c, "_list_exit_target", check)
    monkeypatch.setattr(nav.Navigator, "observe", observe)
    monkeypatch.setattr(nav.Navigator, "wait", lambda *args: home)
    cfg, _ = c.prior._config(config, "board", live=True, allow_redacted=False)
    if not fault:
        assert c.close_board_detail(cfg, FAILED, listing=True)["returned_home"]
    else:
        with pytest.raises(FlowError):
            c.close_board_detail(cfg, FAILED, listing=True)
    assert actions == (["Close event list", "close"] if fault in ("", "balance") else ["close"])
    with pytest.raises(FileExistsError):
        c.close_board_detail(cfg, FAILED, listing=True)


@pytest.mark.parametrize("fault", ["none", "display", "stale", "changed", "expired", "pending", "account", "repeat"])
def test_detail_exit_requires_bound_matching_pair_and_issues_only_back(config, monkeypatch, fault):
    from autococ import clan_games_navigation as nav, clan_games_scene as scene
    root = c.directory()
    root.mkdir(parents=True)
    detail = dict(objective="unsupported", progress=1, target=3, personal_score=123, countdown=600)
    connection = dict(logical_display_id=3, physical_display_id="43")
    monkeypatch.setattr(c, "_board_detail_proof", lambda *args: (detail, connection, {"gold": 17}))
    target = SimpleNamespace(logical_id=3, physical_id=44 if fault == "display" else 43)
    actions = []
    session = SimpleNamespace(reader=SimpleNamespace(binding=[target]), action_count=0, last_snapshot=None,
                              pending=PendingAction(root/"pending", FAILED), close=lambda: actions.append("close"))
    session.back = lambda frame, reason: actions.append(reason)
    monkeypatch.setattr(c.TrialRunner, "_connect", lambda *args: session)
    if fault == "pending":
        session.pending.begin("fake")
    home = SimpleNamespace(scene="village")
    monkeypatch.setattr(nav, "home", lambda value: value is home)
    monkeypatch.setattr(nav, "event_list", lambda value: False)
    monkeypatch.setattr(nav, "panel", lambda value: False)
    monkeypatch.setattr(c, "inventory", lambda value: {"gold": 17})
    monkeypatch.setattr(scene, "observed_detail", lambda f: f.observations["reading"])
    monkeypatch.setattr(nav.time, "sleep", lambda s: None)
    def observe(self, label):
        from autococ.scene import SceneSnapshot
        reading = dict(detail, countdown=500)
        if label == "resume-confirm":
            if fault == "stale":
                reading["countdown"] = 550
            if fault == "expired":
                reading["countdown"] = 0
            if fault == "changed":
                reading["progress"] = 2
            if fault == "account":
                reading["personal_score"] = 0
        session.last_snapshot = SceneSnapshot("unknown", 0, Path(label), {"reading": reading})
        if fault == "repeat":
            session.last_snapshot.observations["repeated_pixels"] = True
        return session.last_snapshot
    monkeypatch.setattr(nav.Navigator, "observe", observe)
    monkeypatch.setattr(nav.Navigator, "wait", lambda *args: home)
    cfg, _ = c.prior._config(config, "board", live=True, allow_redacted=False)
    if fault == "none":
        assert c.close_board_detail(cfg, FAILED)["returned_home"]
        assert actions == ["Close active challenge details", "close"]
        with pytest.raises(FileExistsError):
            c.close_board_detail(cfg, FAILED)
    else:
        with pytest.raises(FlowError):
            c.close_board_detail(cfg, FAILED)
        assert actions == ["close"]
