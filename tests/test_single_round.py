from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from autococ.config import load_config
from autococ.errors import FlowError
from autococ.single_round import (GOLD_LIMIT, PRICE, ROSTER, TASKS, RoundSession, SingleRunner,
                                  preset, verified_battle, verify_toolbar)


def test_fixed_offline_profile(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).parents[1] / "config.example.toml")
    config = preset(replace(cfg, runtime=replace(cfg.runtime, dry_run=True, report_dir=tmp_path)))
    assert config.stop.max_runs == 1 and config.stop.max_duration_sec == 900
    assert config.routine is None and config.battle.max_searches * PRICE <= GOLD_LIMIT
    assert not config.vision_agent.enabled and not config.vision_agent.jev_enabled
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    runner = SingleRunner(config, None, "dry-run", recovery=True)
    assert not runner.recovery.enabled
    runner.session_factory = lambda *a, **k: pytest.fail("device opened during simulation")
    stats = runner.run_profile("single")
    assert tuple(row.task for row in stats.task_results) == TASKS
    assert stats.simulated == 6 and stats.battles_completed == 0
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


def test_defeat_can_complete_but_missing_receipts_cannot():
    deployment = dict(completed=True, verified=True, issued_placements=17, deployed_units=17,
                      actions=[dict(unit_id=name, before_count=n, consumed=n, issued_placements=n,
                                    after_count=0, before_frame="a", after_frame="b") for name, n in ROSTER])
    metrics = dict(deployment=deployment, victory=False, stars=0, inventory_reconciled=True,
                   rounds_completed=1, returned_home=True, search_cost_gold=PRICE)
    assert verified_battle(metrics)
    for key in metrics:
        broken = deepcopy(metrics)
        del broken[key]
        assert not verified_battle(broken)
    for key in ("consumed", "issued_placements", "after_count", "after_frame"):
        broken = deepcopy(metrics)
        broken["deployment"]["actions"][0][key] = None
        assert not verified_battle(broken)


def test_first_stack_verifies_original_outline_without_reselecting(monkeypatch):
    from autococ import strategy_execution as execution
    from autococ import battle_vision
    import time
    original, selected = [15, 595, 104, 711], [14, 590, 106, 709]
    card = dict(unit_id="electro_dragon", bbox=selected, point=[60, 649],
                evidence={"unselected_bbox": original})
    frame = SimpleNamespace(screenshot_path=Path("border"), observations={})
    after = SimpleNamespace(screenshot_path=Path("consumed"), observations={})
    issued = []
    session = SimpleNamespace(single_round=True, check_deadline=lambda: None,
                              tap=lambda f, p, **kw: issued.append(p))
    monkeypatch.setattr(battle_vision, "selected_card_bbox",
                        lambda path, box: selected if box == original else None)
    monkeypatch.setattr(execution, "_fresh", lambda *args, **kwargs: after)
    monkeypatch.setattr(execution, "_remaining", lambda f, *args, **kwargs: 0 if f is after else 10)
    monkeypatch.setattr(execution.time, "sleep", lambda _: None)
    receipt = dict(actions=[], issued_placements=0, deployed_units=0, offensive_actions=0, verified=False)
    points = [[400-i*10, 120+i*8] for i in range(10)]
    execution._consume(session, frame, card, points, receipt, time.monotonic()+20, kind="troop")
    assert issued == points and receipt["actions"][0]["consumed"] == 10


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


def test_connection_failure_has_local_report(tmp_path, monkeypatch):
    import json
    import logging
    from pathlib import Path
    from autococ import cli
    from autococ.errors import DeviceConnectionError
    # The simulated device must never consult the operator's real pending action.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(cli, "load_config", lambda _: live_config(tmp_path))
    monkeypatch.setattr(cli, "setup_logging", lambda *a: logging.getLogger("connection-test"))

    def disconnected(self):
        raise DeviceConnectionError("offline")

    monkeypatch.setattr(cli.DeviceManager, "connect", disconnected)
    assert cli.main(["run", "--daily-once"]) == 1
    report, = tmp_path.glob("run-*.json")
    stats = json.loads(report.read_text("utf8"))
    assert stats["profile"] == "single" and stats["failures"] == 1
    assert not stats["provenance"]["single_round"]["core_complete"]
    assert "offline" in stats["stop_reason"]


def test_desktop_runs_shared_offline_profile(tmp_path):
    import json
    from autococ.desktop import DesktopController
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf8")
    controller = DesktopController()
    controller.start_single(config, serial="unused", dry_run=True, recovery=True)
    controller.thread.join(timeout=10)
    assert not controller.running
    path, = (tmp_path / "reports").glob("run-*.json")
    stats = json.loads(path.read_text("utf8"))
    assert tuple(row["task"] for row in stats["task_results"]) == TASKS
    assert stats["mode"] == "dry-run" and stats["simulated"] == 6
    assert stats["provenance"]["single_round"]["recovery_stats"]["requests"] == 0


def test_cli_prints_separate_outcome_and_resource_delta(capsys):
    from autococ.cli import _print_run
    from autococ.reporting import RunStats, TaskResult
    summary = dict(core_complete=True, victory=False, stars=0,
                   core_net=dict(gold=-1800, elixir=80, dark_elixir=10, gems=0))
    stats = RunStats(profile="single", mode="live", provenance={"single_round": summary})
    stats.record_task(TaskResult("battle", "succeeded", "verified", evidence=[Path("village.png")]))
    stats.record_task(TaskResult("donate", "not_supported", "donation_interaction_not_supported"))
    assert _print_run(stats) == 1
    output = capsys.readouterr().out
    assert "主流程完成" in output and "未支持" in output and "-1,800" in output


@pytest.mark.parametrize("case", ["ok", "delayed", "stuck", "wrong", "lost", "repeat", "cancel", "partial"])
def test_single_pair_requires_first_consumption_before_second_input(monkeypatch, case):
    from autococ import strategy_execution as execution, battle_vision
    from autococ.errors import StopRequested
    import time

    card = dict(unit_id="wizard", bbox=[15, 595, 104, 711], point=[60, 649])
    frame = SimpleNamespace(screenshot_path=Path("selected"), observations={})
    points = [[321, 261], [350, 283]]
    issued, reads = [], []

    def check():
        if case == "cancel" and reads:
            raise StopRequested()

    def fresh(session, label, *args, **kwargs):
        reads.append(label)
        return SimpleNamespace(screenshot_path=Path(str(len(reads))),
                               observations={"repeated_pixels": case == "repeat"})

    def remaining(*args, **kwargs):
        if not issued:
            return 2
        if len(issued) == 2:
            return 1 if case == "partial" else 0
        if case == "delayed":
            return [None, 2, 1][len(reads) - 1]
        return {"stuck": 2, "wrong": 0}.get(case, 1)

    session = SimpleNamespace(single_round=True, recognizer=None, check_deadline=check,
                              config=SimpleNamespace(runtime=SimpleNamespace(poll_interval_sec=.1)),
                              tap=lambda f, p, **kw: issued.append(p))
    monkeypatch.setattr(battle_vision, "selected_card_bbox",
                        lambda *args: None if case == "lost" and issued else card["bbox"])
    monkeypatch.setattr(execution, "_fresh", fresh)
    monkeypatch.setattr(execution, "_remaining", remaining)
    monkeypatch.setattr(execution.time, "sleep", lambda _: None)
    receipt = dict(strategy="single_edge", actions=[], issued_placements=0, deployed_units=0,
                   offensive_actions=0, verified=False)

    def act():
        execution._consume(session, frame, card, points, receipt, time.monotonic() + 20, kind="troop")

    if case in ("ok", "delayed"):
        act()
        assert issued == points and receipt["deployed_units"] == receipt["offensive_actions"] == 2
        first = receipt["actions"][0]["first_placement"]
        assert first["point"] == points[0] and first["after_count"] == 1
        assert first["frame"] == ("3" if case == "delayed" else "1")
    else:
        with pytest.raises(StopRequested if case == "cancel" else FlowError):
            act()
        assert issued == (points if case == "partial" else points[:1])
        assert receipt["deployed_units"] == int(case == "partial")
    assert receipt["issued_placements"] == receipt["attempted_placements"] == len(issued)


@pytest.mark.parametrize("confirmed", [True, False])
def test_single_ground_probe_never_replays_uncertain_placement(monkeypatch, confirmed):
    from autococ import strategy_execution as execution, battle_vision
    import time
    card = dict(unit_id="electro_dragon", bbox=[15, 595, 104, 711], point=[60, 649])
    frame = SimpleNamespace(screenshot_path=Path("selected"), observations={})
    issued = []
    session = SimpleNamespace(single_round=True, recognizer=None, check_deadline=lambda: None,
                              tap=lambda f, p, **kw: issued.append(p))
    monkeypatch.setattr(battle_vision, "selected_card_bbox", lambda *args: card["bbox"])
    monkeypatch.setattr(execution, "_fresh", lambda s, label, *args, **kwargs:
                        SimpleNamespace(screenshot_path=Path(label), observations={}))
    monkeypatch.setattr(execution, "_remaining", lambda *args, **kwargs: 10 - len(issued) if confirmed else 10)
    delays = []
    monkeypatch.setattr(execution.time, "sleep", delays.append)
    receipt = dict(actions=[], issued_placements=0, deployed_units=0, offensive_actions=0,
                   verified=False, ground_probe={"point": [236, 170]})
    points = [[236, 170]] * 10
    if confirmed:
        execution._consume(session, frame, card, points, receipt, time.monotonic()+20, kind="troop")
        assert len(issued) == 10 and receipt["ground_probe"]["remaining"] == 9
        assert len(delays) >= 10 and min(delays[:10]) >= .35
        assert receipt["deployed_units"] == 10
    else:
        with pytest.raises(FlowError, match="unconfirmed"):
            execution._consume(session, frame, card, points, receipt, time.monotonic()+20, kind="troop")
        assert len(issued) == 1 and receipt["deployed_units"] == 0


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
