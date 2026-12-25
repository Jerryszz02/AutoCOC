"""Use a virtual clock and recorded receipts only. Never construct a device."""
from dataclasses import replace
from datetime import datetime
import json
import logging
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from autococ import cli, combo, daily, flow, reporting
from autococ.combo_evidence import audit_combo_report
from autococ.config import load_config
from autococ.errors import ConfigError, FlowError
from autococ.objectives import resource_progress
from autococ.reporting import TaskResult
from autococ.single_round import ROSTER, PendingAction, prepare_queue

EXAMPLE = Path(__file__).parents[1] / "config.example.toml"


@pytest.mark.parametrize("hour,minute,allowed", [
    (3, 55, True), (3, 56, False), (5, 50, False), (6, 29, False), (6, 30, True),
    (15, 56, False), (17, 59, False), (18, 29, False), (18, 30, True), (23, 50, True),
])
def test_shared_instance_window(hour, minute, allowed):
    now = datetime(2026, 12, 24, hour, minute)
    if allowed:
        combo.check_window(now)
    else:
        with pytest.raises(ConfigError):
            combo.check_window(now)


def test_offline_preview_and_no_device_on_conflict(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "setup_logging", lambda *a: logging.getLogger("combo-test"))
    monkeypatch.setattr(cli, "DeviceManager", lambda *a, **kw: pytest.fail("device contact"))
    args = ["run", "--config", str(EXAMPLE), "--combo-acceptance"]
    assert cli.main([*args, "--dry-run"]) == 0
    assert "43,200" in capsys.readouterr().out
    report = next(tmp_path.rglob("run-*.json"))
    assert audit_combo_report(report)["status"] == "INCOMPLETE"
    with pytest.raises(SystemExit):
        cli.main([*args, "--once"])
    monkeypatch.setattr(cli, "datetime", SimpleNamespace(now=lambda: datetime(2026, 1, 1, 17, 59)))
    config = load_config(EXAMPLE)
    monkeypatch.setattr(cli, "load_config", lambda _: replace(config, runtime=replace(config.runtime, dry_run=False)))
    assert cli.main(args) == 1


def _battle(frames, balance, *, searches=1):
    actions = [dict(unit_id=unit, before_count=count, after_count=0, consumed=count,
                    issued_placements=count, before_frame=str(frames[2*i]), after_frame=str(frames[2*i+1]))
               for i, (unit, count) in enumerate(ROSTER)]
    return dict(returned_home=True, rounds_completed=1, inventory_reconciled=True, victory=False,
                stars=0, settlement_observed={"stars": 0}, resources_before=balance, resources_after=balance,
                search_count=searches, search_cost_gold=searches * 1800,
                deployment=dict(completed=True, verified=True, deployed_units=17, issued_placements=17,
                                actions=actions))


def _run(tmp_path, monkeypatch, *, special="", duration=300):
    """Exercise the actual guarded scheduler, report writer and evidence reader."""
    now = time.monotonic()
    epoch = now
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(daily, "time", clock)
    monkeypatch.setattr(reporting, "time", clock)
    monkeypatch.setattr(combo, "check_window", lambda now: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg = load_config(EXAMPLE)
    cfg = prepare_queue(replace(cfg, routine=combo.combo_plan(), runtime=replace(cfg.runtime, dry_run=True)))
    cfg = replace(cfg, runtime=replace(cfg.runtime, dry_run=False, report_dir=tmp_path))
    runner = combo.ComboRunner(cfg, None, "fake")
    balance = dict(gold=10_000_000, elixir=1, dark_elixir=1, gems=5)
    runner.balance = runner.initial = balance
    calls = []

    def factory(config, adb, serial, directory, **kwargs):
        nonlocal now, epoch
        now = epoch = time.monotonic()
        assert not kwargs["launch"]
        (directory / "frames").mkdir(parents=True)
        log = directory / "events.jsonl"

        def event(kind, **data):
            with log.open("a", encoding="utf8") as stream:
                print(json.dumps(dict(kind=kind, time=now - epoch, **data), default=str), file=stream)

        event("session_connected")
        return SimpleNamespace(begin_task=lambda: None, deadline=now + 6600, task_deadline=now + 420,
            events_path=log, event=event, close=lambda: None, pending=PendingAction(tmp_path/"pending", directory.name),
            last_snapshot=SimpleNamespace(scene="village", confidence=1, observations={
                "resources": balance, "resource_source": "village_inventory", "village_type": "home",
                "source_resolution": [2560, 1440]}))

    runner.session_factory = factory
    monkeypatch.setattr(daily, "read_progress", lambda s, t: resource_progress(s.last_snapshot, t))
    monkeypatch.setattr(flow, "return_to_village", lambda s: s.last_snapshot)

    def handler(task):
        def run(session):
            nonlocal now
            calls.append(task)
            i = calls.count(task)
            frames = [session.events_path.parent / "frames" / f"{task}-{i}-{j}.png" for j in range(8)]
            for frame in frames:
                frame.write_bytes(b"same" if special == "duplicate" else frame.name.encode())
            session.last_snapshot.screenshot_path = frames[-1]
            metrics = {}
            status, reason = "succeeded", "verified"
            if task == "battle":
                now += duration
                if i == 12:
                    now -= 31 if special == "3599" else 30
                searches = 4 if special == "search_limit" else 1
                session.searches_left -= searches
                for _ in range(searches):
                    session.event("search_reserved", cost=1800)
                session.event("battle_round_verified")
                metrics = _battle(frames, balance, searches=searches)
                if special == "incomplete":
                    metrics["deployment"]["deployed_units"] = 16
                if special == "pending":
                    session.pending.begin(task)
            elif task == "request":
                now += 5
                status, reason = "skipped", "clan_castle_full"
                metrics.update(request_cost_gems=0, send_actions=0, request_submitted=0, full_notice=True)
                if special == "unverified":
                    metrics["full_notice"] = False
                if special == "repeat":
                    metrics["send_actions"] = 2
            elif task == "collect":
                now += 5
                status, reason = "skipped", "no_collectibles"
            session.event("single_checkpoint", task=task, state="confirmed", balances=balance)
            runner.summary.update(initial=balance, final=balance, completed=calls.copy(), net={"gems": 0})
            return TaskResult(task, status, reason, evidence=frames, metrics=metrics)
        return run

    runner._handler = handler
    stats = runner.run_routine(cfg.routine)
    return stats, calls, tmp_path / f"run-{stats.run_id}.json"


@pytest.mark.parametrize("special,expected", [("", 12), ("3599", 13)])
def test_joint_goal_before_next_charge(tmp_path, monkeypatch, special, expected):
    stats, calls, path = _run(tmp_path, monkeypatch, special=special)
    assert stats.stop_reason == combo.SUCCESS
    assert stats.battles_completed == calls.count("battle") == expected
    assert calls.count("collect") == calls.count("request") == 3
    summary = audit_combo_report(path)
    assert summary["status"] == "PASS", summary
    assert summary["progress"]["successes"] == {"collect": 0, "request": 0}
    assert summary["progress"]["elapsed_sec"] == (3600 if not special else 3899)
    assert summary["progress"]["gold"] == expected * 1800
    assert cli._print_run(stats) == 0


@pytest.mark.parametrize("special", ["incomplete", "pending", "duplicate", "unverified", "repeat", "search_limit"])
def test_invalid_progress_stops_early(tmp_path, monkeypatch, special):
    stats, calls, path = _run(tmp_path, monkeypatch, special=special)
    assert stats.stop_reason != combo.SUCCESS
    assert calls.count("battle") <= 5
    assert audit_combo_report(path)["status"] == "INCOMPLETE"
    assert cli._print_run(stats) == 1


def test_cap_is_not_success(tmp_path, monkeypatch):
    stats, calls, path = _run(tmp_path, monkeypatch, duration=230)
    assert stats.stop_reason == "combo_targets_unmet"
    assert calls.count("battle") == 14
    assert not stats.goals_completed and cli._print_run(stats) == 1
    assert audit_combo_report(path)["status"] == "INCOMPLETE"


def test_evidence_cannot_be_spliced_or_counted_twice(tmp_path):
    progress = combo.ComboProgress(tmp_path)
    frames = [tmp_path / "frames" / f"{i}.png" for i in range(8)]
    frames[0].parent.mkdir()
    for f in frames:
        f.write_bytes(b"image")
    metrics = dict(_battle(frames, {"gems": 0}), objective="resources", receipt_kind="battle", battle_id="a")
    progress.add("succeeded", "", metrics, frames, 300)
    for receipt in (metrics, dict(metrics, battle_id="b")):
        with pytest.raises(FlowError):
            progress.add("succeeded", "", receipt, frames, 601)
    foreign = tmp_path / "foreign" / "frames" / "check.png"
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes(b"other")
    with pytest.raises(FlowError):
        progress.add("skipped", "no_collectibles", {"receipt_kind": "collect"}, [foreign], 602)


def test_audit_rejects_changed_records(tmp_path, monkeypatch):
    _, _, path = _run(tmp_path, monkeypatch)
    data = json.loads(path.read_text(encoding="utf8"))
    data["task_results"][1]["status"] = "succeeded"
    path.write_text(json.dumps(data), encoding="utf8")
    assert audit_combo_report(path)["status"] == "INCOMPLETE"


@pytest.mark.parametrize("change", ["gems", "reconnect", "no_goal_frame", "time", "partial_log"])
def test_audit_rejects_inconsistent_session(tmp_path, monkeypatch, change):
    stats, _, path = _run(tmp_path, monkeypatch)
    events = [json.loads(line) for line in stats.events_path.read_text(encoding="utf8").splitlines()]
    if change == "gems":
        next(e for e in events if e["kind"] == "single_checkpoint")["balances"]["gems"] -= 1
    elif change == "reconnect":
        events.append(events[0])
    elif change == "no_goal_frame":
        stats.task_results[-1].evidence[-1].unlink()
    elif change == "time":
        next(e for e in events if e["kind"] == "combo_start")["time"] -= 100
    else:
        events.pop()
    stats.events_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf8")
    assert audit_combo_report(path)["status"] == "INCOMPLETE"


def test_real_request_and_verified_skip_count_separately(tmp_path):
    progress = combo.ComboProgress(tmp_path)
    (tmp_path / "frames").mkdir()
    before, after = [tmp_path / "frames" / name for name in ("request1.png", "request2.png")]
    before.write_bytes(b"cooldown")
    after.write_bytes(b"request record")
    metrics = dict(receipt_kind="request", request_cost_gems=0, cooldown_seconds=30,
                   send_actions=0, request_submitted=0)
    progress.add("skipped", "request_cooldown", metrics, [before], 20)
    metrics.update(send_actions=1, request_submitted=1, gems_before=123, gems_after=123, request_record=True)
    progress.add("succeeded", "request_record_and_cooldown_verified", metrics, [after], 1230)
    assert progress.checks["request"] == 2 and progress.successes["request"] == 1
