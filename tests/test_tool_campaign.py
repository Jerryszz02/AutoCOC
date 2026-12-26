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


def write_readonly(root, token):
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
    c.prior._save(root/f"readonly-{token}.json", dict(run=token, passed=True, source=SOURCE,
                                                    evidence=c.digest(sample)))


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


def test_synthetic_failed_stage_cannot_be_run_again(config, monkeypatch):
    root = c.directory()
    root.mkdir(parents=True)
    cfg, _ = c.prepare(config, "short-1", "", True)
    monkeypatch.setattr(c, "historical", lambda _: Decimal(".80"))
    monkeypatch.setattr(c.prior, "_key", lambda *_a, **_kw: None)
    monkeypatch.setattr(c, "offline", lambda cfg: dict(fingerprint=SOURCE, blockers=[]))
    token = "a"*32
    write_readonly(root, token)
    runs = []
    def failed(self, routine):
        runs.append(routine)
        return SimpleNamespace(run_id="failed", failures=1)
    monkeypatch.setattr(c.TrialRunner, "run_routine", failed)
    def invoke():
        return c.run("short-1", config, reviewed=token, live=True, allow_scout=True)
    assert invoke()["passed"] is False
    with pytest.raises(c.REFUSED):
        invoke()
    assert len(runs) == 1 and c.read(root/"short-1.reserved.json") == c.slice_for("short-1")
    assert not (root/"active.lock").exists()
