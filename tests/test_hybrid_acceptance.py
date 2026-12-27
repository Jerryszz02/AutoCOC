"""Offline tests. No DeviceManager, network transports or real account profiles."""
from dataclasses import replace
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from autococ import hybrid_acceptance as gate
from autococ.deepseek_client import HybridAIConfig, get_client
from autococ.errors import FlowError, StopRequested
from autococ.hybrid_battle import BATCHES
from autococ.reporting import RunStats, TaskResult, write_report
from autococ.scene import SceneSnapshot
from autococ.single_round import PendingAction


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(gate, "REPORTS", home / gate.CAMPAIGN_PATH)
    return home


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "config.toml"
    path.write_text(f"""
[adb]
manual_serial = "127.0.0.1:16416"
[mumu]
install_dir = "{tmp_path.as_posix()}"
instance_index = 1
[[routine.tasks]]
id = "collect"
kind = "collect"
""", encoding="utf8")
    return path


@pytest.mark.parametrize("stage,count", [("board", 0), ("first", 1), ("follow", 3)])
def test_dry_run_and_fixed_plans(config, stage, count, monkeypatch, isolated_home):
    before = config.read_bytes()
    plan = gate.run(stage, config)
    assert plan["mode"] == "dry-run" and plan["battles"] == count
    assert plan["requests"] == plan["searches"] == 2 * count
    assert plan["gold"] == count * 3600
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    live, _ = gate._config(config, stage, live=True, allow_redacted=bool(count))
    assert live == gate.prepare_queue(live)
    assert live.runtime.report_dir == gate.REPORTS == isolated_home / ".autococ/hybrid-acceptance-20261225"
    assert live.runtime.screenshot_dir == gate.REPORTS / "frames"
    assert not gate.REPORTS.exists()
    assert live.vision.template_dir == gate.ROOT / "assets/templates"
    assert not live.vision_agent.enabled and not live.hybrid_ai.activity_enabled
    task, = live.routine.tasks
    if count:
        assert task.kind == "resources" and task.strategy == "edrag_hybrid"
        assert task.goal.battles == task.max_battles == live.stop.max_runs == count
        assert live.routine.max_searches == live.hybrid_ai.max_requests == 2 * count
        assert task.max_searches == 2 and task.resource_filter.enabled
        assert live.routine.max_gold == 3600 * count
    else:
        assert task.games_mode == "read_only" and not live.hybrid_ai.battle_enabled
        assert live.routine.max_gold < gate.PRICE
    assert config.read_bytes() == before


@pytest.mark.parametrize("arg", ["collect", "request", "current", "accept_one", "continuous",
                                 "reward", "latency", "buy", "donate"])
def test_no_unauthorized_mode(config, arg):
    with pytest.raises(SystemExit):
        gate.main([arg, "--config", str(config)])
    with pytest.raises(gate.Refused):
        gate.run(arg, config)


def test_no_keys_or_implicit_opt_in(config, capsys, monkeypatch):
    with pytest.raises(gate.Refused):
        gate._config(config, "first", live=True, allow_redacted=True)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sensitive-value")
    with pytest.raises(gate.Refused):
        gate._config(config, "first", live=True, allow_redacted=False)
    with pytest.raises(gate.Refused):
        gate._config(config, "board", live=True, allow_redacted=True)
    with pytest.raises(SystemExit):
        gate.main(["first", "--config", str(config), "--liv"])
    config.write_text(config.read_text() + "\n[hybrid_ai]\nbattle_enabled=false\n")
    with pytest.raises(gate.Refused):
        gate._config(config, "first", live=True, allow_redacted=True)
    assert "sensitive-value" not in str(capsys.readouterr())


def test_board_resample_needs_explicit_untouched_zero_budget_receipts(tmp_path, config):
    reviewed = "20261225-120000-123456-deadbeef"
    original = dict(stage="board", passed=False, run_id=reviewed)
    ai = HybridAIConfig()
    with gate._reservation(tmp_path, "board", ai) as key:
        assert key == "board"
        gate._save(tmp_path / "board.result.json", original)
    with pytest.raises(gate.Refused), gate._reservation(tmp_path, "board", ai):
        pytest.fail("no automatic retry")
    for stage in ("first", "follow", "latency"):
        with pytest.raises(gate.Refused), gate._reservation(tmp_path, stage, ai, reviewed_board=reviewed):
            pytest.fail("no other slice")
    for wrong in ("", "../board", reviewed[:-1] + "a"):
        with pytest.raises(gate.Refused), gate._reservation(tmp_path, "board", ai, reviewed_board=wrong):
            pytest.fail("no unrelated run")
    with pytest.raises(gate.Refused):
        gate.run("first", config, reviewed_board=reviewed)
    report = dict(mode="live", run_id=reviewed, battles_completed=0,
                  task_results=[dict(task="launch"), dict(task="board")],
                  provenance={"hybrid_ai": {"records": []}})
    path = tmp_path / f"run-{reviewed}.json"
    for changes in (dict(mode="dry-run"), dict(battles_completed=1), dict(task_results=[dict(task="farm")]),
                    dict(provenance={"hybrid_ai": {"records": [{}]}})):
        path.write_text(json.dumps({**report, **changes}))
        with pytest.raises(gate.Refused), gate._reservation(tmp_path, "board", ai, reviewed_board=reviewed):
            pytest.fail("no budget or mismatched report")
    path.write_text(json.dumps(report))
    with gate._reservation(tmp_path, "board", ai, reviewed_board=reviewed) as key:
        assert key == "board-" + reviewed
        cap = json.loads((tmp_path / f"{key}.reserved.json").read_bytes())
        assert cap["requests"] == cap["searches"] == cap["gold"] == 0
        assert cap["reviewed"] == reviewed
        gate._save(tmp_path / f"{key}.result.json", dict(stage="board", passed=True))
    assert json.loads((tmp_path / "board.result.json").read_bytes()) == original
    with pytest.raises(gate.Refused), gate._reservation(tmp_path, "board", ai, reviewed_board=reviewed):
        pytest.fail("same failure cannot schedule twice")


def test_interruption_and_cross_process_exclusion(tmp_path, monkeypatch):
    ai = HybridAIConfig()
    source = gate.ROOT / "src"
    monkeypatch.setattr(gate, "ROOT", tmp_path / "checkout-a")
    directory = gate._campaign_directory()
    with pytest.raises(KeyboardInterrupt), gate._reservation(directory, "first", ai):
        assert (directory / "first.reserved.json").exists()
        child = subprocess.run([sys.executable, "-B", "-c", """
from autococ import hybrid_acceptance as gate
from autococ.deepseek_client import HybridAIConfig
from pathlib import Path
import sys
gate.ROOT = Path.cwd() / "checkout-b"
directory = gate._campaign_directory()
assert directory == Path(sys.argv[1])
try:
    with gate._reservation(directory, 'board', HybridAIConfig()):
        sys.exit(1)
except gate.Refused:
    sys.exit(0)
""", str(directory)], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(source)}, timeout=20, check=False)
        assert child.returncode == 0 and not (directory / "board.reserved.json").exists()
        raise KeyboardInterrupt
    assert not (directory / "active.lock").exists()
    monkeypatch.setattr(gate, "ROOT", tmp_path / "checkout-b")
    for stage in ("first", "latency", "follow"):
        with pytest.raises(gate.Refused), gate._reservation(gate._campaign_directory(), stage, ai):
            pytest.fail("no retries or follow after interruption")


@pytest.mark.parametrize("marker", ["active.lock", "first.reserved.json", "board.result.json"])
def test_legacy_campaign_blocks_new_reservations(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(gate, "ROOT", tmp_path / "checkout")
    legacy = gate.ROOT / "reports/hybrid-acceptance"
    legacy.mkdir(parents=True)
    (legacy / marker).write_bytes(b"interrupted")
    with pytest.raises(gate.Refused, match="旧验收记录"):
        gate._campaign_directory()
    assert (legacy / marker).read_bytes() == b"interrupted" and not gate.REPORTS.exists()


def test_campaign_rejects_redirection_and_preserves_stale_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "ROOT", tmp_path / "checkout")
    directory = gate._campaign_directory()
    directory.mkdir(parents=True)
    lock = directory / "active.lock"
    lock.write_bytes(b"interrupted")
    with pytest.raises(gate.Refused, match="中断锁"), gate._reservation(directory, "board", HybridAIConfig()):
        pytest.fail()
    assert lock.read_bytes() == b"interrupted" and not (directory / "board.reserved.json").exists()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", lambda self: tmp_path / "redirected")
        with pytest.raises(gate.Refused, match="重定向"):
            gate._campaign_directory()


def test_cumulative_caps_and_failed_first(tmp_path):
    ai = HybridAIConfig()
    assert sum(gate.REQUESTS.values()) == 20
    assert sum(gate.REQUESTS.values()) * gate.RESERVE_CNY == 1
    assert sum(gate.SEARCHES.values()) * gate.PRICE == 14400
    with gate._reservation(tmp_path, "latency", ai):
        assert gate._budget(ai, "latency").max_requests == 12
    with pytest.raises(gate.Refused), gate._reservation(tmp_path, "latency", ai):
        pytest.fail()
    for small in (replace(ai, max_cost_cny=.69), replace(ai, max_requests=13)):
        with pytest.raises(gate.Refused), gate._reservation(tmp_path, "first", small):
            pytest.fail()
    with gate._reservation(tmp_path, "first", ai):
        gate._save(tmp_path / "first.result.json", {"passed": False})
    with pytest.raises(gate.Refused), gate._reservation(tmp_path, "follow", ai, "fake"):
        pytest.fail()


def test_latency_requires_review_before_reserving(config, monkeypatch, isolated_home):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    digest = "1" * 64
    for invalid in ((), ("x",), (digest, digest), tuple(f"{i:064x}" for i in range(13))):
        with pytest.raises(gate.Refused), gate.latency_client(
                config, allow_redacted_battle=True, reviewed_digests=invalid):
            pytest.fail()
        assert not gate.REPORTS.exists()
    with gate.latency_client(config, allow_redacted_battle=True, reviewed_digests=(digest,)) as client:
        assert client.config.max_requests == 12 and client.config.max_cost_cny == .60
    assert json.loads((gate.REPORTS / "latency.result.json").read_bytes()) == {"records": []}


@pytest.mark.parametrize("fault", ["none", "pending", "paid_twice", "sent", "placed", "unbalanced", "extra_tap"])
def test_one_replacement_after_manual_review(tmp_path, fault):
    directory = tmp_path / "campaign"
    ai = HybridAIConfig(max_cost_cny=20)
    failed = "20261226-120000-123456-abcdef09"
    with gate._reservation(directory, "latency", ai):
        pass
    with gate._reservation(directory, "first", ai):
        gate._save(directory / "first.result.json", dict(stage="first", run_id=failed, passed=False))
    (directory / failed).mkdir()
    (directory / f"review-{failed}").mkdir()
    initial = dict(gold=7000, gems=10, elixir=500, dark_elixir=100)
    events = [dict(kind="search_reserved", cost=1800)]
    events += [dict(kind="tap", scene=s) for s in ("village", "search", "training")]
    if fault == "paid_twice":
        events.append(events[0])
    if fault == "extra_tap":
        events.append(dict(kind="tap", scene="battle"))
    (directory / failed / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    report_path = directory / f"run-{failed}.json"
    m = dict(search_count=1, search_cost_gold=1800, deployment=dict(actions=[], completed=False,
             attempted_placements=int(fault == "placed"), issued_placements=0))
    gate._save(report_path, dict(run_id=failed, mode="live", battles_completed=0, failures=1,
               provenance=dict(single_round=dict(initial=initial), hybrid_ai=dict(records=[{}] if fault == "sent" else [])),
               task_results=[dict(task="launch", status="succeeded"), dict(task="farm", status="failed", metrics=m)]))
    gate._save(tmp_path / f"reviewed-{failed}.json", dict(run=failed, action="battle"))
    gate._save(directory / f"review-{failed}" / "receipt.json",
               dict(run=failed, report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                    complete=False, paid_searches=1, deployment_attempts=0, game_gold=1800, stars=0,
                    initial=initial, final={**initial, "gold": 5200, "gems": 9 if fault == "unbalanced" else 10}))
    if fault == "pending":
        (tmp_path / "single-pending.json").touch()
    if fault != "none":
        with pytest.raises(gate.Refused), gate._reservation(directory, "first", ai, replacement_for=failed):
            pytest.fail()
        assert not (directory / "replacement-first.reserved.json").exists()
        return
    with gate._reservation(directory, "first", ai, replacement_for=failed) as key:
        assert key == "replacement-first"
        stats = write_first(directory)
        gate._save(directory / f"{key}.result.json", gate._audit(directory, "first", stats.run_id))
    with pytest.raises(gate.Refused), gate._reservation(directory, "first", ai, replacement_for=failed):
        pytest.fail()
    for limited in (replace(ai, max_cost_cny=1), replace(ai, max_requests=19)):
        with pytest.raises(gate.Refused), gate._reservation(directory, "follow", limited,
                                                           stats.run_id, replacement_for=failed):
            pytest.fail()
    with pytest.raises(gate.Refused), gate._reservation(directory, "follow", ai, stats.run_id):
        pytest.fail()
    with gate._reservation(directory, "follow", ai, stats.run_id, replacement_for=failed) as key:
        assert key == "follow"
    with pytest.raises(gate.Refused), gate._reservation(directory, "follow", ai, stats.run_id, replacement_for=failed):
        pytest.fail()
    assert json.loads((directory / "first.result.json").read_bytes())["passed"] is False


def test_latency_only_posts_approved_png_once_even_on_error(monkeypatch):
    posted = []

    def fail(payload, *_):
        posted.append(payload)
        raise FlowError("no retry")

    def request(png):
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        return {"messages": [{"content": [{"type": "text"}, {"type": "image_url", "image_url": {"url": url}}]}]}

    monkeypatch.setattr(gate, "_post", fail)
    send = gate._reviewed_transport([hashlib.sha256(b"checked").hexdigest()])
    battle = SimpleNamespace(kind="battle")
    with pytest.raises(gate.Refused):
        send(request(b"unreviewed"), battle, "offline")
    with pytest.raises(gate.Refused):
        send(request(b"checked"), SimpleNamespace(kind="activity"), "offline")
    assert not posted
    with pytest.raises(FlowError, match="no retry"):
        send(request(b"checked"), battle, "offline")
    with pytest.raises(gate.Refused):
        send(request(b"checked"), battle, "offline")
    assert posted == [request(b"checked")]


class LocalSession(gate.AcceptanceSession):
    def check_device(self):
        self.check_deadline()


def session_for(config, monkeypatch, scene, observations, board=False):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    plan, _ = gate._config(config, "board" if board else "first", live=True, allow_redacted=not board)
    if not board:
        plan = replace(plan, battle=replace(plan.battle, strategy="edrag_hybrid"))
    def capture_frame(path):
        path.write_bytes(b"synthetic")
        return SimpleNamespace(width=2560, height=1440, elapsed_sec=.01)

    capture = SimpleNamespace(capture_screenshot_artifact=capture_frame)
    recognizer = SimpleNamespace(recognize=lambda path:
        SceneSnapshot(scene, .99, path, {"source_resolution": [2560, 1440], **observations}))
    clicks = []
    session = LocalSession(plan, capture, recognizer, config.parent / "fake", stop_event=Event(),
                           native=SimpleNamespace(tap=lambda x, y: clicks.append((x, y))))
    session.pending = PendingAction(config.parent / "pending.json", "fake")
    session.searches_left = 2
    return session, clicks


@pytest.mark.parametrize("scene,observations", [
    ("settlement", {"battle_reward_claim": {}}), ("battle_reward", {}),
    ("village", {"battle_reward": {"kind": "star_bonus"}}), ("popup", {}),
    ("settlement", {"ocr": [{"text": "领 取奖励"}]}),
    ("settlement", {"buttons": [{"name": "claim_battle_reward"}]}),
    ("unknown", {"event_reward_track": {}}), ("account_in_use", {}),
])
def test_reward_stops_on_observation_before_handler(config, monkeypatch, scene, observations):
    session, clicks = session_for(config, monkeypatch, scene, observations)
    with pytest.raises(gate.Refused):
        session.wait_for({scene}, timeout_sec=3)
    assert session.stop_event.is_set() and not clicks
    with pytest.raises(StopRequested):
        session.observe()
    assert "acceptance_stop" in session.events_path.read_text("utf8")


@pytest.mark.parametrize("board,reason", [(True, "Accept verified Clan Games challenge"),
                                          (True, "Recognized attack: attack"),
                                          (False, "Recognized end_battle: end"),
                                          (False, "Claim rewards"), (False, "Collect resources")])
def test_no_other_inputs(config, monkeypatch, board, reason):
    session, clicks = session_for(config, monkeypatch, "goal_panel" if board else "enemy_village", {}, board)
    with pytest.raises(gate.Refused):
        session.tap(session.observe(), [1, 2], reason=reason)
    assert not clicks


def test_price_key_and_one_use_paid_frame(config, monkeypatch):
    session, clicks = session_for(config, monkeypatch, "training", {
        "buttons": [{"name": "attack", "text": "attack", "point": [2, 3]}]})
    frame = session.observe()
    with pytest.raises(FlowError):
        session.reserve_search(1801, 0)
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(gate.Refused):
        session.reserve_search(1800, 0)
    assert session.searches_left == 2 and not session.pending.path.exists()
    assert session.stop_event.is_set()
    session, clicks = session_for(config, monkeypatch, "training", {
        "buttons": [{"name": "attack", "text": "attack", "point": [2, 3]}]})
    frame = session.observe()
    session.reserve_search(1800, 0)
    session.click(frame, "attack")
    with pytest.raises(gate.Refused):
        session.click(frame, "attack")
    assert clicks == [(4, 6)]


def test_budget_includes_unfinished_calls(config, monkeypatch):
    session, clicks = session_for(config, monkeypatch, "training", {})
    session.observe()
    get_client(session)._seen.update({"one", "two"})
    with pytest.raises(gate.Refused):
        session.reserve_search(1800, 0)
    assert not clicks and not session.pending.path.exists()


def write_first(directory, verification_events=("battle_round_verified",)):
    """Use the production serializer and real six-batch verifier, with synthetic evidence."""
    line = [[320 - 8*i, 170 + 6*i] for i in range(10)]
    frames = [f"test-{n}.png" for n in range(12)]
    actions = []
    for i, (index, old, new, positions) in enumerate(BATCHES):
        points = [line[k] for k in positions]
        actions.append(dict(action="deploy_troop", unit_id=gate.ROSTER[index][0], source="army",
                            card_bbox=[90 + index*90, 595, 170 + index*90, 700],
                            before_count=old, after_count=new, consumed=old-new,
                            before_frame=frames[2*i], after_frame=frames[2*i+1],
                            issued_placements=old-new, attempted_placements=old-new,
                            points=points, issued_points=points))
    deploy = dict(strategy="edrag_hybrid", line=line, direction="A", actions=actions,
                  advice={"entry": ["A"], "threat": [], "reason": "chain"},
                  decision_sec=2, decision_window_sec=15,
                  flank_observations=[dict(frame=frames[4], elapsed_sec=15, states=["unknown", "unknown"])],
                  evidence=frames, funnel="timeout", attempted_placements=17, issued_placements=17,
                  deployed_units=17, offensive_actions=17, spells_used=0, hero_abilities=0,
                  siege_deployed=0, verified=True, completed=True)
    before = dict(gold=10000, gems=10, elixir=500, dark_elixir=100)
    after = {**before, "gold": 8200}
    battle = dict(strategy="edrag_hybrid", receipt_kind="battle", battle_id="test", deployment=deploy,
                  victory=False, stars=0, search_cost_gold=1800, search_count=1, returned_home=True,
                  resources_before=before, resources_after=after, inventory_reconciled=True, rounds_completed=1)
    stats = RunStats(profile="daily", mode="live", battles_completed=1, goals_completed=1,
                     provenance=dict(errors={}, source_fingerprint_sha256="synthetic",
                                     hybrid_ai={"records": [{"kind": "battle", "outcome": "ok"}]},
                                     single_round=dict(completed=["launch", "battle"], core_complete=True,
                                                       initial=before, final=after, net={"gems": 0})))
    stats.events_path = directory / stats.run_id / "events.jsonl"
    stats.events_path.parent.mkdir()
    stats.events_path.write_text('{"kind":"search_reserved","cost":1800}\n' +
                                 "".join(json.dumps({"kind": kind}) + "\n" for kind in verification_events))
    stats.record_task(TaskResult("launch", "succeeded", "home", evidence=[Path("home.png")]))
    stats.record_task(TaskResult("farm", "succeeded", "battle", evidence=[Path("after.png")], metrics=battle))
    write_report(directory, stats)
    return stats


@pytest.mark.parametrize("verification_events", [
    ("battle_verified",),
    ("battle_round_verified", "battle_verified"),
    ("battle_round_verified", "battle_round_verified"),
    (),
], ids=["legacy", "mixed", "duplicate", "missing"])
def test_audit_requires_exactly_one_hybrid_verification_for_first(tmp_path, verification_events):
    stats = write_first(tmp_path, verification_events)
    with pytest.raises(gate.Refused, match="事件日志"):
        gate._audit(tmp_path, "first", stats.run_id)


@pytest.mark.parametrize("corruption", ["none", "report", "events", "reconciliation", "gems", "reward"])
def test_follow_requires_first_report_explicit_review_and_intact_evidence(tmp_path, corruption):
    ai = HybridAIConfig()
    with gate._reservation(tmp_path, "first", ai):
        stats = write_first(tmp_path)
        receipt = gate._audit(tmp_path, "first", stats.run_id)
        gate._save(tmp_path / "first.result.json", receipt)
    for reviewed in (None, "", "wrong-id"):
        with pytest.raises(gate.Refused), gate._reservation(tmp_path, "follow", ai, reviewed):
            pytest.fail()
    if corruption == "none":
        with gate._reservation(tmp_path, "follow", ai, stats.run_id):
            reserved = json.loads((tmp_path / "follow.reserved.json").read_text())
            assert reserved["requests"] == reserved["searches"] == 6 and reserved["gold"] == 10800
        with pytest.raises(gate.Refused), gate._reservation(tmp_path, "follow", ai, stats.run_id):
            pytest.fail()
        return
    report = tmp_path / f"run-{stats.run_id}.json"
    if corruption == "events":
        stats.events_path.write_bytes(stats.events_path.read_bytes() + b'{"kind":"extra"}\n')
    elif corruption == "report":
        report.write_bytes(report.read_bytes() + b"\n")
    else:
        data = json.loads(report.read_bytes())
        battle = data["task_results"][1]["metrics"]
        if corruption == "reconciliation":
            battle["inventory_reconciled"] = False
        elif corruption == "reward":
            battle["star_bonus"] = {}
        else:
            battle["resources_after"]["gems"] -= 1
        report.write_text(json.dumps(data), encoding="utf8")
        with pytest.raises(gate.Refused):
            gate._audit(tmp_path, "first", stats.run_id)
    with pytest.raises(gate.Refused), gate._reservation(tmp_path, "follow", ai, stats.run_id):
        pytest.fail()
    assert not (tmp_path / "follow.reserved.json").exists()


def test_disappearing_key_after_reservation_blocks_tap(config, monkeypatch):
    session, clicks = session_for(config, monkeypatch, "training", {
        "buttons": [{"name": "attack", "text": "attack", "point": [2, 3]}]})
    frame = session.observe()
    session.reserve_search(1800, 0)
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(gate.Refused):
        session.click(frame, "attack")
    assert session.pending.path.exists() and not clicks


def test_real_queue_dry_path_only(config, tmp_path):
    plan, _ = gate._config(config, "first", live=False, allow_redacted=False)
    plan = replace(plan, runtime=replace(plan.runtime, report_dir=tmp_path))
    runner = gate.AcceptanceRunner(plan)
    with pytest.raises(gate.Refused):
        runner._handler("collect")
    with pytest.raises(gate.Refused):
        runner.run_routine(replace(plan.routine, max_searches=10))
    stats = runner.run_routine(plan.routine)
    assert stats.mode == "dry-run" and stats.simulated == 1 and stats.battles_completed == 0
    assert not stats.provenance["errors"] and (tmp_path / f"run-{stats.run_id}.json").exists()
    with pytest.raises(gate.Refused):
        gate._audit(tmp_path, "first", stats.run_id)


def test_board_navigation_does_not_enable_battle(config, monkeypatch):
    session, clicks = session_for(config, monkeypatch, "village", {}, True)
    session.tap(session.observe(), [300, 650], reason="Open event list")
    assert clicks == [(600, 1300)]
    with pytest.raises(gate.Refused):
        session.reserve_search(1800, 0)
    assert session.pending.action is None


@pytest.mark.parametrize("ratio,point", [(None, (548, 199)), ((0, 5), (660, 200)), ((5, 5), (548, 199))])
def test_no_inspection_for_unverified_card_or_redirected_point(config, monkeypatch, ratio, point):
    from autococ import clan_games_scene as scene
    session, clicks = session_for(config, monkeypatch, "goal_panel", {}, True)
    monkeypatch.setattr(scene, "observed_board", lambda f: scene.Reading("active"))
    monkeypatch.setattr(scene, "observed_progress", lambda f: ratio)
    with pytest.raises(gate.Refused):
        session.tap(session.observe(), point, reason="Inspect active Clan Games progress")
    assert not clicks


def test_event_scroll_requires_verified_list_and_consumes_frame(config, monkeypatch):
    from autococ import clan_games_navigation as nav
    session, taps = session_for(config, monkeypatch, "goal_panel", {"baseline_resolution": [1280, 720]}, True)
    session.client_version, session.client_version_code = "19.32.21", 190032022
    swipes = []
    session.context.swipe = lambda *args: swipes.append(args)
    frame = session.observe()
    with pytest.raises(FlowError):
        session.swipe_event_list(frame)
    assert not swipes
    monkeypatch.setattr(nav, "safe_event_list", lambda sample: sample is frame)
    session.swipe_event_list(frame)
    with pytest.raises(FlowError):
        session.swipe_event_list(frame)
    assert swipes == [(390, 526, 390, 246, 800)] and not taps
    battle, _ = session_for(config, monkeypatch, "goal_panel", {})
    with pytest.raises(gate.Refused):
        battle.swipe_event_list(battle.observe())


def test_fake_navigation_reason_cannot_redirect_a_click(config, monkeypatch):
    session, clicks = session_for(config, monkeypatch, "village", {
        "buttons": [{"name": "attack", "text": "attack", "point": [20, 30]}]})
    with pytest.raises(gate.Refused):
        session.tap(session.observe(), [1, 2], reason="Recognized attack: attack")
    assert not clicks


def test_ordinary_search_footer_never_authorizes_a_claim(config, monkeypatch):
    observations = {"mode": "regular", "buttons": [
        {"name": "find_match_regular", "point": [180, 210], "text": "find"}],
        "ocr": [{"text": "胜利之星奖励", "bbox": [226, 646, 332, 665]}]}
    session, clicks = session_for(config, monkeypatch, "search", observations)
    session.click(session.observe(), "find_match_regular")
    assert clicks == [(360, 420)]
    observations["ocr"].append({"text": "领取奖励"})
    with pytest.raises(gate.Refused):
        session.observe()
    assert len(clicks) == 1


@pytest.mark.parametrize("timer_text", ["13小时 58分钟后刷新2个新宝箱", "58分钟 9秒后刷新2个新宝箱"])
@pytest.mark.parametrize("fault", ["none", "version", "point", "duplicate", "low", "claim", "extra",
                                    "button", "payment", "received", "invalid_time", "board", "mode"])
def test_passive_chest_clock_is_local_to_regular_menu(config, monkeypatch, fault, timer_text):
    timer = dict(text=timer_text, bbox=[808, 580, 1079, 606], confidence=.999)
    data = dict(mode="regular", buttons=[{"name": "find_match_regular", "point": [180, 210], "text": "find"},
                                         {"name": "edit_army", "point": [340, 215], "text": "edit"}],
                ocr=[dict(text="胜利之星奖励", bbox=[239, 658, 340, 682]),
                     dict(text="下次奖励倒计时：15小时3分钟"), timer])
    if fault == "claim":
        timer["text"] += "领取"
    elif fault == "low":
        timer["confidence"] = .96
    elif fault == "point":
        timer["bbox"] = [305, 180, 600, 215]
    elif fault == "duplicate":
        data["ocr"].append(timer.copy())
    elif fault == "extra":
        data["buttons"].append({"name": "open", "text": "打开"})
    elif fault == "payment":
        data["ocr"].append({"text": "购买"})
    elif fault == "button":
        data["buttons"][0]["text"] = timer["text"]
    elif fault == "received":
        data["ocr"].append({"text": "已收到宝箱"})
    elif fault == "invalid_time":
        timer["text"] = "14小时60分钟后刷新2个新宝箱"
    elif fault == "mode":
        data["mode"] = "other"
    session, calls = session_for(config, monkeypatch, "search", data, board=fault == "board")
    session.client_version = "unknown" if fault == "version" else "19.32.21"
    if fault == "none":
        assert session.observe().scene == "search"
    else:
        with pytest.raises(gate.Refused):
            session.observe()
    assert not calls


@pytest.mark.parametrize("digits,ok", [
    ("1分钟0秒", True), ("59分钟59秒", True), ("2分钟09秒", True), ("0分钟5秒", False),
    ("60分钟8秒", False), ("5分钟60秒", False), ("5秒", False), ("5分5秒", False),
    ("1小时8秒", False), ("1分钟-1秒", False), ("1分钟0秒领取", False),
])
def test_chest_clock_unit_transition_requires_complete_bounded_fields(digits, ok):
    row = dict(bbox=[805, 580, 1066, 602], confidence=.99)
    assert gate._passive_chest_clock(row, digits+"后刷新3个新宝箱") is ok


@pytest.mark.parametrize("stage", ["short-1", "old-01", "new-01"])
@pytest.mark.parametrize("fault", ["none", "calls", "money", "pending", "duplicate", "strategy", "wrong_battle",
                                   "out_of_order", "wrong_point"])
def test_tool_campaign_rechecks_written_ledger_and_input_pairs(tmp_path, stage, fault):
    from autococ import tool_campaign as campaign
    stats = write_first(tmp_path)
    run = stats.run_id
    file = tmp_path/f"run-{run}.json"
    payload = json.loads(file.read_bytes())
    proof = payload["provenance"]
    metrics = payload["task_results"][-1]["metrics"]
    zero = dict(gold=0, elixir=0, dark_elixir=0)
    net = {**zero, "gems": 0, "gold": -1800}
    proof["single_round"]["net"] = net
    metrics["inventory_delta"] = net.copy()
    metrics["settlement_observed"] = {"loot": zero, "bonus": zero}
    for key in zero:
        for prefix in ("overflow_", "battle_credited_", "chest_credited_"):
            metrics[prefix + key] = 0
    plan = campaign.slice_for(stage)
    old = stage.startswith("old")
    calls = proof["hybrid_ai"]["records"]
    calls[0].update(battle_id="test", opponent=1, reserved_cny=.05, transport_started=True)
    if old:
        calls.clear()
        deploy = metrics["deployment"]
        deploy["strategy"] = "single_edge"
        deploy["actions"] = [dict(unit_id=u, before_count=n, issued_placements=n, after_count=0, points=[[2, 3]]*n,
                                  consumed=n, before_frame=f"b{i}", after_frame=f"a{i}")
                             for i, (u, n) in enumerate(gate.ROSTER)]
    events = [dict(kind="search_reserved", cost=1800)]
    points = [[2, 3]]*17 if old else [p for action in metrics["deployment"]["actions"] for p in action["issued_points"]]
    for i, point in enumerate([[120, 120]] + points):
        reason = "Place selected troop along planned line" if old else "Place hybrid troop"
        pair = dict(input_id=i+1, operation="tap", point=[2*v for v in point])
        events.extend([dict(kind="tap", scene="battle" if i else "training", point=point,
                            reason=reason if i else "Recognized attack: attack"),
                       dict(kind="input_prepared", **pair), dict(kind="input_returned", simulated=False, **pair)])
    if not old:
        events += [dict(kind="hybrid_batch", batch=i+1) for i in range(6)]
    events.append(dict(kind="battle_round_verified"))
    if fault == "money":
        metrics["overflow_gold"] = 1
    if fault == "pending":
        events.pop(2)
    if fault == "duplicate":
        events.append(events[-1])
    if fault == "strategy":
        metrics["deployment"]["strategy"] = "other"
    if fault == "calls":
        calls.append(dict(kind="battle", outcome="ok", battle_id="test", opponent=1,
                          reserved_cny=.05, transport_started=True))
    if fault == "wrong_battle":
        events[-1]["battle_id"] = "wrong"
    if fault == "out_of_order":
        events[2], events[3] = events[3], events[2]
    if fault == "wrong_point":
        events[4]["point"] = [321, 455]
        events[5]["point"] = events[6]["point"] = [642, 910]
    file.write_text(json.dumps(payload))
    stats.events_path.write_text("".join(json.dumps({"battle_id": "test", "run": run, **e})+"\n" for e in events))
    if fault == "none":
        assert campaign.audit(tmp_path, plan, run)["passed"]
    else:
        with pytest.raises(campaign.REFUSED):
            campaign.audit(tmp_path, plan, run)
