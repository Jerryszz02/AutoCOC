"""No device, files outside tmp_path, transport or real vision model are needed."""
from dataclasses import replace
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace

import pytest

from autococ import clan_games, combat, objectives, resource_capacity
from autococ.clan_games_scene import Card, Profile, Reading
from autococ.config import MuMuConfig, load_config
from autococ.deepseek_client import HybridAIConfig
from autococ.errors import ConfigError, FlowError
from autococ.flow import FlowRunner
from autococ.reporting import TaskResult, resource_metrics
from autococ.routine_config import GoalConfig, RoutineConfig, TaskSpec, routine_from_dict, routine_to_dict
from autococ.single_round import PRICE, ROSTER, PendingAction, RoundSession, SingleRunner, prepare_queue, queue_runner


def games(mode="current", **kwargs):
    return TaskSpec("battle", "clan_games", games_mode=mode, **kwargs)


def config(tmp_path, *tasks, **options):
    path = tmp_path / "app.toml"
    path.write_text("", encoding="utf8")
    app = load_config(path)
    plan = RoutineConfig(tasks, **options)
    return replace(app, runtime=replace(app.runtime, report_dir=tmp_path),
                   adb=replace(app.adb, manual_serial="127.0.0.1:16416"), mumu=MuMuConfig(tmp_path, 1),
                   hybrid_ai=HybridAIConfig(battle_enabled=True, activity_enabled=True), routine=plan)


def test_shared_config(tmp_path):
    path = tmp_path / "app.toml"
    path.write_text("", encoding="utf8")
    assert load_config(path).hybrid_ai == HybridAIConfig()
    path.write_text('[hybrid_ai]\nactivity_enabled=true\nmax_requests=5', encoding="utf8")
    assert load_config(path).hybrid_ai == HybridAIConfig(activity_enabled=True, max_requests=5)
    for text in ('hybrid_ai=1', '[hybrid_ai]\nunknown=1', '[hybrid_ai]\nmax_requests=true',
                 '[battle]\nstrategy="edrag_hybrid"'):
        path.write_text(text, encoding="utf8")
        with pytest.raises(ConfigError):
            load_config(path)
    task = games(goal=GoalConfig(target=10))
    assert task.personal_target is None
    plan = RoutineConfig((task,))
    assert routine_from_dict(routine_to_dict(plan)) == plan


@pytest.mark.parametrize("change", [dict(games_mode="auto"), dict(personal_target=False),
                                    dict(max_stalled_battles=0), dict(max_challenges=True),
                                    dict(kind="resources"), dict(games_mode="", personal_target=20)])
def test_bad_options(change):
    with pytest.raises(ConfigError):
        replace(games(), **change).validate()


def test_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    task = TaskSpec("farm", "resources", strategy="edrag_hybrid")
    for item in (task, games("continuous")):
        with pytest.raises(ConfigError):
            prepare_queue(replace(config(tmp_path, item), hybrid_ai=HybridAIConfig()))
    for old in (TaskSpec("old", "clan_games"), TaskSpec("old", "event")):
        with pytest.raises(ConfigError):
            prepare_queue(config(tmp_path, games("read_only"), old))
        legacy = config(tmp_path, old)
        assert prepare_queue(legacy) == legacy
    app = prepare_queue(config(tmp_path, task))
    with pytest.raises(ConfigError):
        FlowRunner(app, None, "offline").run_routine(app.routine)
    runner = queue_runner(app, None, "offline")
    runner.combo_acceptance = True
    with pytest.raises(ConfigError):
        runner.run_routine(app.routine)


class OfflineSession(RoundSession):
    def check_device(self):
        self.check_deadline()

    def observe(self, label):
        self.check_deadline()
        self.frame_number += 1
        self.last_snapshot = SimpleNamespace(scene="village", confidence=1,
            screenshot_path=self.directory / f"{self.frame_number}.png",
            observations=dict(village_type="home", resource_source="village_inventory",
                              resources=dict(self.stock), source_resolution=(2560, 1440),
                              buttons=[dict(name="attack"), dict(name="shop")]))
        return self.last_snapshot


def hybrid_deployment():
    from autococ.hybrid_battle import BATCHES
    line = [[384 - 12*i, 160 + 9*i] for i in range(10)]
    actions, evidence = [], []
    for i, (index, old, new, slots) in enumerate(BATCHES):
        points = [line[slot] for slot in slots]
        before, after = f"before{i}", f"after{i}"
        evidence.extend((before, after))
        actions.append(dict(action="deploy_troop", unit_id=ROSTER[index][0], source="army",
                            card_bbox=[100*index, 600, 100*index+90, 710], points=points,
                            issued_points=points, before_count=old, after_count=new, consumed=old-new,
                            issued_placements=old-new, attempted_placements=old-new,
                            before_frame=before, after_frame=after))
    return dict(verified=True, completed=True, strategy="edrag_hybrid", actions=actions, evidence=evidence,
                direction="A", line=line, funnel="both_observed", issued_placements=17, deployed_units=17,
                attempted_placements=17, offensive_actions=17, spells_used=0, hero_abilities=0, siege_deployed=0)


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    state = SimpleNamespace(calls=[], stop=Event(), invalid=False, unreserved=False, score=0, accepts=0)
    monkeypatch.setattr(objectives, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(resource_capacity, "read_resource_capacity",
                        lambda session, frame, key: ({"capacity": 10400}, frame, []))

    def connect(cfg, adb, serial, directory, **options):
        session = OfflineSession(cfg, None, None, directory, stop_event=state.stop)
        session.client_version = "19.32.21"
        session.pending = PendingAction(tmp_path / "pending.json", directory.name)
        session.pending.check()
        session.stock = dict(gold=10000, elixir=20, dark_elixir=30, gems=4)
        state.session = session
        return session

    def combat_result(session):
        battle = session.config.battle
        state.calls.append((battle.strategy, Path(battle.strategy_file).name, battle.max_searches))
        if not state.unreserved:
            session.reserve_search(PRICE, 0)
        before = dict(session.stock)
        session.stock["gold"] += 200
        after = session.observe("settled")
        actions = [dict(unit_id=name, before_count=n, consumed=n, issued_placements=n,
                        after_count=0, before_frame="before", after_frame="after") for name, n in ROSTER]
        deployment = dict(completed=True, verified=True, deployed_units=17, issued_placements=17, actions=actions)
        if battle.strategy == "edrag_hybrid":
            assert battle.resource_filter.enabled
            if not state.invalid:
                deployment = hybrid_deployment()
        metrics = dict(strategy=battle.strategy, rounds_completed=1, inventory_reconciled=True, returned_home=True, stars=1,
                       victory=True, deployment=deployment, resources_before=before,
                       resources_after=dict(session.stock), loot_gold=2000, bonus_gold=0,
                       battle_credited_gold=2000, overflow_gold=0, search_cost_gold=PRICE)
        return TaskResult("battle", "succeeded", "verified", evidence=[after.screenshot_path], metrics=metrics)

    def run(app):
        safe = prepare_queue(app)
        runner = queue_runner(safe, None, "offline", stop_event=state.stop)
        assert type(runner) is SingleRunner
        runner.session_factory = connect
        return runner.run_routine(safe.routine)

    monkeypatch.setattr(combat, "run_battle", combat_result)
    state.run = run
    return state


def simulated_board(monkeypatch, state, start):
    """Use the real Clan Games controller with synthetic board observations."""
    card = Card("loot_gold", 1000, 100, 1200)
    box = (100, 150, 400, 300)
    profile = Profile(int(time.time()) + 6000, "offline", {"model": box, "challenge": box},
                      {"C1": box}, {"loot_gold": (1000, 300)}, True)
    monkeypatch.setattr(Profile, "load", lambda session: profile)

    class Board:
        def __init__(self, session, profile, evidence):
            self.session = session

        def open(self):
            self.page = start if not state.calls else "board"
            state.score = 100 * len(state.calls)
            return self.session.observe("board")

        def read(self, frame):
            values = dict(score=state.score, cap=200, remaining=3000)
            if self.page == "board":
                return Reading("board", cards=(("C1", card),), **values)
            return Reading(self.page, challenge=card, progress=0, countdown=1100, **values)

        def reread(self):
            frame = self.session.observe("board")
            return frame, self.read(frame)

        def detail(self, frame, key, reading):
            assert key in dict(reading.cards)
            self.page = "detail"
            return self.reread()

        def accept(self, frame, detail, check_budget):
            check_budget()
            self.session.pending.begin("clan_games_accept")
            state.accepts += 1
            self.session.pending.confirm("clan_games_accept")
            self.page = "active"
            return self.reread()

        def close(self, frame):
            self.session.observe("home")

    def advice(**kwargs):
        choice = None if kwargs["context"]["read_only"] else "C1"
        return dict(page=state.board.page, choice=choice, cards=[dict(id="C1", **card.wire())],
                    reason="read_only" if choice is None else "verified")

    def board(*args):
        state.board = Board(*args)
        return state.board

    monkeypatch.setattr(clan_games, "Navigator", board)
    monkeypatch.setattr(clan_games, "_client", lambda session: SimpleNamespace(choose_activity=advice))


@pytest.mark.parametrize("mode,count", [("current", 1), ("continuous", 2)])
def test_shared_battle_to_verified_score_and_full_inventory(tmp_path, monkeypatch, offline, mode, count):
    simulated_board(monkeypatch, offline, "active" if mode == "current" else "board")
    game = games(mode, max_challenges=count, strategy="edrag_hybrid", personal_target=count * 100)
    goal = GoalConfig(full_resources=("gold",)) if count == 2 else GoalConfig(resource_targets={"gold": 10200})
    stats = offline.run(config(tmp_path, game, TaskSpec("farm", "resources", goal=goal)))
    assert not stats.failures, stats.stop_reason
    assert stats.goals_completed == 2 and stats.battles_completed == stats.battles_won == count
    assert offline.calls == [("edrag_hybrid", "single_edge.toml", 2 - i) for i in range(count)]
    assert offline.accepts == (count if mode == "continuous" else 0)
    assert stats.task_results[-1].reason == "goal_reached"
    receipt = stats.task_results[-2].metrics
    assert receipt["personal_score"] == count * 100 and receipt["challenges_completed"] == count
    assert receipt["battle_ids"] == [r["battle_id"] for r in receipt["history"] if "battle_id" in r]
    gold = resource_metrics(stats)["resources"]["gold"]
    assert gold["search_spend"] == PRICE * count and gold["battle_loot"] == 2000 * count
    offline.session.pending.check()


@pytest.mark.parametrize("failure", ["invalid", "unreserved", "pending", "stopped", "mismatch", "failed"])
def test_no_retry_or_following_task_on_uncertainty(tmp_path, monkeypatch, offline, failure):
    def run(session, task, *, battle, evidence):
        result = dict(status="succeeded", reason="ok", battles=0, personal_score=0, challenges_completed=0)
        if failure == "pending":
            session.pending.begin("clan_games_accept")
        elif failure == "stopped":
            offline.stop.set()
            battle()
        elif failure == "failed":
            result["status"] = "failed"
        elif failure == "mismatch":
            session.stock["gems"] -= 1
        else:
            setattr(offline, failure, True)
            for _ in range(2):
                with pytest.raises(FlowError):
                    battle()
        return result

    monkeypatch.setattr(clan_games, "run_clan_games", run)
    stats = offline.run(config(tmp_path, games("accept_one", strategy="edrag_hybrid"),
                               TaskSpec("farm", "resources")))
    assert len(offline.calls) == int(failure in {"invalid", "unreserved"})
    assert stats.battles_completed == 0 and all(r.task != "farm" for r in stats.task_results)
    assert stats.task_results[-1].status == ("cancelled" if failure == "stopped" else "failed")
    assert offline.session.pending.path.exists() == (failure in {"pending", "invalid"})


@pytest.mark.parametrize("limit", ["gold", "time", "task", "requests", "cost", "current", "read_only"])
def test_budget_and_acceptance_guard_before_input(tmp_path, monkeypatch, offline, limit):
    def unauthorized(session, task, *, battle, evidence):
        session.pending.begin("clan_games_accept")
        offline.accepts += 1
        raise AssertionError("Unexpected acceptance")

    monkeypatch.setattr(clan_games, "run_clan_games", unauthorized)
    mode = limit if limit in {"current", "read_only"} else "continuous"
    game = games(mode, strategy="edrag_hybrid", max_duration_sec=300 if limit == "task" else 900)
    app = config(tmp_path, game, max_duration_sec=300 if limit == "time" else 900,
                 max_gold=PRICE - 1 if limit == "gold" else PRICE * 2)
    if limit == "requests":
        def consumed(session, task, *, battle, evidence):
            from autococ.deepseek_client import get_client
            get_client(session)._seen.add("already-reserved")
            return unauthorized(session, task, battle=battle, evidence=evidence)
        monkeypatch.setattr(clan_games, "run_clan_games", consumed)
        app = replace(app, hybrid_ai=replace(app.hybrid_ai, max_requests=1))
    if limit == "cost":
        app = replace(app, hybrid_ai=replace(app.hybrid_ai, max_cost_cny=.001))
    stats = offline.run(app)
    assert stats.failures == 1 and not offline.accepts and not offline.calls
    if limit in {"requests", "cost"}:
        assert "advice budget" in stats.stop_reason
    offline.session.pending.check()


def test_round_cap_and_no_reuse_of_search_budget(tmp_path, monkeypatch, offline):
    simulated_board(monkeypatch, offline, "active")
    app = config(tmp_path, games(), TaskSpec("farm", "resources", strategy="edrag_hybrid"))
    stats = offline.run(replace(app, stop=replace(app.stop, max_runs=1)))
    assert stats.battles_completed == 1 and stats.stop_reason == "task_limit_reached"
    assert offline.calls == [("two_edge", "single_edge.toml", 2)]
    assert offline.session.searches_left == 1


def test_reached_personal_goal_before_any_action(tmp_path, monkeypatch, offline):
    simulated_board(monkeypatch, offline, "board")
    read = clan_games.Navigator
    def board(*args):
        result = read(*args)
        original = result.read
        result.read = lambda frame: replace(original(frame), score=200)
        return result
    monkeypatch.setattr(clan_games, "Navigator", board)
    stats = offline.run(config(tmp_path, games("continuous", stop_on_goal=True),
                               TaskSpec("farm", "resources")))
    assert stats.goals_completed == 1 and stats.stop_reason == "goal_reached"
    assert not offline.accepts and not offline.calls


def test_read_only_without_ai_never_accepts_or_searches(tmp_path, monkeypatch, offline):
    simulated_board(monkeypatch, offline, "board")
    monkeypatch.setattr(clan_games, "_client", lambda _: pytest.fail("unauthorized AI call"))
    app = config(tmp_path, games("read_only"), max_gold=1)
    stats = offline.run(replace(app, hybrid_ai=HybridAIConfig()))
    assert stats.task_results[-1].reason == "board_read"
    assert not stats.battles_completed and not stats.goals_completed and not offline.accepts


def test_hybrid_resource_battle_then_budget_blocks_next_task(tmp_path, offline):
    app = config(tmp_path, TaskSpec("farm", "resources", strategy="edrag_hybrid", goal=GoalConfig(battles=1)),
                 TaskSpec("another", "resources", goal=GoalConfig(battles=1)), max_gold=PRICE)
    stats = offline.run(app)
    assert stats.stop_reason == "task_limit_reached"
    assert stats.battles_completed == 1 and offline.session.searches_left == 0
    assert offline.calls == [("edrag_hybrid", "single_edge.toml", 1)]
    assert resource_metrics(stats)["resources"]["gold"]["search_spend"] == PRICE


def test_pending_owner_rechecked_before_second_search(tmp_path):
    pending = PendingAction(tmp_path / "pending.json", "first")
    pending.begin("battle")
    pending.path.write_text('{"run":"other","action":"battle"}', encoding="utf8")
    with pytest.raises(FlowError):
        pending.begin("battle")
    with pytest.raises(FlowError):
        pending.confirm("battle")
    assert pending.path.exists()


def test_missing_key_stops_before_device_verification(tmp_path, monkeypatch):
    from autococ import mumu
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(mumu, "verify_instance", lambda *a, **k: pytest.fail("device access"))
    config_value = prepare_queue(config(tmp_path, TaskSpec("farm", "resources", strategy="edrag_hybrid")))
    monkeypatch.delenv(config_value.hybrid_ai.api_key_env, raising=False)
    with pytest.raises(FlowError, match="未配置"):
        RoundSession.connect(config_value, None, "offline", tmp_path)
