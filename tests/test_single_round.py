from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from autococ.config import load_config
from autococ.errors import FlowError
from autococ.single_round import (GOLD_LIMIT, PRICE, ROSTER, TASKS, RoundSession, SingleRunner,
                                  preset, template, verify_toolbar)


def test_fixed_offline_profile(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).parents[1] / "config.example.toml")
    config = preset(replace(cfg, runtime=replace(cfg.runtime, dry_run=True, report_dir=tmp_path)))
    assert config.stop.max_runs == 1 and config.stop.max_duration_sec == 900
    assert config.routine is None and config.battle.max_searches * PRICE <= GOLD_LIMIT
    assert config.battle.strategy == "edrag_hybrid" and not hasattr(config.battle, "strategy_file")
    assert not hasattr(config.battle, "resource_filter")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    runner = SingleRunner(config, None, "dry-run", recovery=True)
    assert not runner.recovery.enabled
    runner.session_factory = lambda *a, **k: pytest.fail("device opened during simulation")
    stats = runner.run_routine(template())
    assert tuple(row.task for row in stats.task_results) == TASKS[1:]
    assert stats.simulated == 4 and stats.battles_completed == 0
    assert not stats.provenance["single_round"]["core_complete"]


def test_budget_cannot_be_relaxed():
    session = SimpleNamespace(pending=SimpleNamespace(begin=lambda _: None), deadline=float("inf"), task_deadline=float("inf"), event=lambda *a, **kw: None)
    RoundSession.reserve_search(session, PRICE, PRICE)
    for cost, total in [(0, 0), (PRICE + 1, 0), (PRICE, GOLD_LIMIT), (None, 0)]:
        with pytest.raises(FlowError):
            RoundSession.reserve_search(session, cost, total)
    session.task_deadline = 0
    with pytest.raises(FlowError):
        RoundSession.reserve_search(session, PRICE, 0)


def test_toolbar_requires_identity_even_with_same_count():
    rows = [dict(kind="troop", unit_id=name, count=count, source="army", confidence=.99,
                 evidence={"identity": {"version_verified": True}}) for name, count in ROSTER]
    frame = SimpleNamespace(observations={"battle": {"slots": rows}})
    verify_toolbar(frame)
    frame.observations["battle"]["unmatched_troop_header"] = True
    with pytest.raises(FlowError):
        verify_toolbar(frame)
    del frame.observations["battle"]["unmatched_troop_header"]
    rows[2], rows[3] = rows[3], rows[2]
    with pytest.raises(FlowError):
        verify_toolbar(frame)


def test_exact_catalog_surfaces_and_integrity(tmp_path):
    import hashlib
    from autococ.unit_catalog import template_manifest, CATALOG_ROOT, _entry_verified
    manifest = template_manifest(client_version="19.32.21")
    assert {(r["unit_id"], r["surface"]) for r in manifest["templates"]} == {
        (unit, surface) for unit, _ in ROSTER for surface in ("army", "battle")}
    for row in manifest["templates"]:
        path = CATALOG_ROOT / row["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["template_sha256"]
        assert _entry_verified(row, path, manifest["client"])
        assert not _entry_verified({**row, "version_code": 1}, path, manifest["client"])


def test_wrong_instance_rejected():
    from autococ.config import MuMuConfig
    from autococ.errors import ConfigError
    config = load_config(Path(__file__).parents[1] / "config.example.toml")
    with pytest.raises(ConfigError):
        preset(replace(config, runtime=replace(config.runtime, dry_run=False),
                       mumu=MuMuConfig(Path("unused"), 0)))


def test_marker_survives_restart_and_cannot_clear_another_run(tmp_path):
    from autococ.single_round import PendingAction
    path = tmp_path / "pending.json"
    first = PendingAction(path, "first")
    second = PendingAction(path, "second")
    first.begin("battle")
    first.begin("battle")
    with pytest.raises(FlowError):
        second.begin("request")
    second.confirm("battle")
    assert path.exists()
    first.confirm("battle")
    second.begin("request")
    with pytest.raises(FlowError):
        second.begin("request")
    second.confirm("request")
    assert not path.exists()


def test_missing_balance_is_observed_again_without_input(monkeypatch):
    from autococ import single_round
    monkeypatch.setattr(single_round, "home_navigation_verified", lambda _: True)
    balance = dict(gold=123, elixir=456, dark_elixir=789, gems=999)
    first = SimpleNamespace(observations=dict(village_type="home", resources={**balance, "gems": None}))
    after = SimpleNamespace(observations=dict(village_type="home", resources=balance), screenshot_path=Path("new"))
    evidence = []
    assert single_round.read_inventory(SimpleNamespace(observe=lambda _: after), first, evidence) == balance
    assert evidence == [Path("new")]


def test_no_implicit_exit_from_previous_settlement():
    from autococ.flow import return_to_village
    session = SimpleNamespace(single_round=True, check_deadline=lambda: None, boundary="launch")
    with pytest.raises(FlowError, match="previous settlement"):
        return_to_village(session, initial_snapshot=SimpleNamespace(scene="settlement"))


def live_config(tmp_path):
    from autococ.config import MuMuConfig
    config = load_config(Path(__file__).parents[1] / "config.example.toml")
    return replace(config, runtime=replace(config.runtime, dry_run=False, report_dir=tmp_path),
                   adb=replace(config.adb, manual_serial="127.0.0.1:16416"),
                   mumu=MuMuConfig(tmp_path, 1))


def test_version_mismatch_blocks_launch(tmp_path, monkeypatch):
    from autococ import mumu
    cfg = preset(live_config(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(mumu, "verify_instance", lambda *a, **kw: None)
    calls = []

    def metadata(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="  versionName=19.32.21\n  versionCode=1 minSdk=24")

    with pytest.raises(FlowError, match="before launch"):
        RoundSession.connect(cfg, SimpleNamespace(run=metadata), cfg.adb.manual_serial, tmp_path, launch=True)
    assert calls == [["shell", "dumpsys", "package", cfg.game.package_name]]


@pytest.mark.parametrize("initial,reads", [(None, 2), (1, 1), (2, 1)])
def test_scout_only_rereads_missing_stack(monkeypatch, initial, reads):
    from autococ import combat, terrain
    import time

    def frame(index, archer):
        cards = [dict(kind="troop", unit_id=u, count=n if u != "archer" else archer) for u, n in ROSTER]
        return SimpleNamespace(scene="enemy_village", confidence=.95, screenshot_path=Path(str(index)),
                               observations={"battle": {"slots": cards}})

    observed = []
    def wait(*args, **kwargs):
        observed.append(1)
        return frame(len(observed), initial if len(observed) == 1 else 2)

    session = SimpleNamespace(single_round=True, check_deadline=lambda: None, wait_for=wait,
                              event=lambda *args, **kwargs: None,
                              config=SimpleNamespace(runtime=SimpleNamespace(poll_interval_sec=0)))
    monkeypatch.setattr(terrain, "measure_cloud_cover", lambda path: {"obscured": False})
    monkeypatch.setattr(terrain, "measure_camera_motion", lambda *args: {"stationary": True})
    result = combat._wait_for_clear_scout(session, frame(0, 2), time.monotonic()+20)
    assert len(observed) == reads
    if initial == 1:
        with pytest.raises(FlowError):
            verify_toolbar(result)
