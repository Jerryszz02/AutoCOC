"""Guarded daily queue tests with no emulator, network, or game account."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock

import pytest

from autococ import combat, flow
from autococ.errors import CapabilityUnavailable, ConfigError, FlowError
from autococ.flow import FlowRunner
from autococ.objectives import resource_progress
from autococ.reporting import RunStats, TaskResult, summarize_run
from autococ.routine_config import (GoalConfig, TaskSpec, RoutineConfig,
                                    routine_from_dict, routine_to_dict)
from autococ.scene import SceneSnapshot
from autococ.single_round import prepare_queue
from test_hybrid_queue import config, offline, OfflineSession


class GoalTests(unittest.TestCase):
    def frame(self, texts=(), **observations):
        return SceneSnapshot("village",.99,Path("frame.png"),{"baseline_resolution":[1280,720],
            "resource_source": "village_inventory",
            "ocr":[{"text":t,"confidence":.99,"bbox":[20,20+i*50,120,40+i*50]} for i,t in enumerate(texts)],**observations})

    def test_stock_goal_needs_every_requested_resource(self):
        task=TaskSpec("farm","resources",goal=GoalConfig(resource_targets={"gold":100,"elixir":200}))
        self.assertFalse(resource_progress(self.frame(resources={"gold":100,"elixir":199}),task).completed)
        self.assertTrue(resource_progress(self.frame(resources={"gold":101,"elixir":201}),task).completed)
        with self.assertRaises(FlowError):
            resource_progress(self.frame(resources={"gold":100}),task)

    def test_enemy_amount_never_counts_as_achieved_stock(self):
        task = TaskSpec("farm", "resources", goal=GoalConfig(resource_targets={"gold": 100}))
        with self.assertRaises(FlowError):
            resource_progress(self.frame(resources={"gold": 9999}, resource_source="enemy_available"), task)

    def test_full_storage_never_infers_capacity(self):
        task=TaskSpec("farm","resources",goal=GoalConfig(full_resources=("gold",)))
        with self.assertRaises(CapabilityUnavailable):
            resource_progress(self.frame(resources={"gold":99999999}),task)
        self.assertTrue(resource_progress(self.frame(resources={"gold":500},resource_capacities={"gold":500}),task).completed)


def farm(name="farm", **changes):
    return replace(TaskSpec(name, "resources", strategy="edrag_hybrid", goal=GoalConfig(battles=1)), **changes)


@pytest.mark.parametrize("options", [
    {}, {"strategy": "two_edge"}, {"strategy": "verified"}, {"strategy": "edrag_line"},
    {"strategy": "edrag_hybrid", "strategy_file": "custom.toml"},
    {"strategy": "edrag_hybrid", "resource_filter": {"enabled": True, "min_gold": 1}},
    {"strategy": "edrag_hybrid", "goal": {"adapter_path": "old.toml"}},
])
def test_no_silent_paid_migration(options):
    with pytest.raises(ConfigError):
        routine_from_dict({"tasks": [{"id": "battle", "kind": "resources", **options}]})


def test_new_plan_and_base_config_never_infer_model_authorization(tmp_path):
    base = replace(config(tmp_path), routine=None)
    assert prepare_queue(base).routine is None
    routine = RoutineConfig((farm(),), 600)
    assert routine_from_dict(routine_to_dict(routine)) == routine
    assert not hasattr(routine.tasks[0], "resource_filter")
    with pytest.raises(ConfigError):
        RoutineConfig((farm(), farm())).validate()
    with pytest.raises(ConfigError):
        prepare_queue(replace(base, hybrid_ai=replace(base.hybrid_ai, strict_scout_names=False), routine=routine))


def test_no_local_filter_during_treasure_and_no_paid_fallback(tmp_path, offline):
    treasure = TaskSpec("hunt", "event", event_track="battle_treasure", strategy="edrag_hybrid",
                        goal=GoalConfig(target=9))
    plan = config(tmp_path, treasure)
    assert not hasattr(prepare_queue(plan).routine.tasks[0], "resource_filter")
    with pytest.raises(ConfigError, match="桌面"):
        offline.run(plan)
    assert not offline.calls
    with pytest.raises(ConfigError, match="battle_enabled"):
        prepare_queue(replace(plan, hybrid_ai=replace(plan.hybrid_ai, battle_enabled=False)))
    free = prepare_queue(plan, free_only=True)
    assert not free.hybrid_ai.battle_enabled and not free.hybrid_ai.activity_enabled


def test_dry_run_never_connects(tmp_path):
    app = config(tmp_path, farm())
    factory = Mock(side_effect=AssertionError("device opened"))
    runner = FlowRunner(replace(app, runtime=replace(app.runtime, dry_run=True)), None, "local",
                        session_factory=factory)
    stats = runner.run_routine(app.routine)
    assert stats.simulated == 1 and stats.battles_completed == 0
    factory.assert_not_called()
    payload = summarize_run(RunStats(mode="dry-run", battles_completed=8, battles_won=3, goals_completed=2))
    assert all(payload[k] == 0 for k in ("battles_completed", "battles_won", "goals_completed"))


def test_pending_action_blocks_before_search(tmp_path, offline):
    pending = tmp_path / ".autococ" / "single-pending.json"
    pending.parent.mkdir(exist_ok=True)
    pending.write_text('{"run":"previous","action":"battle"}', encoding="utf8")
    with pytest.raises(FlowError, match="Previous action unconfirmed"):
        offline.run(config(tmp_path, farm()))
    assert pending.is_file() and not offline.calls


def test_goal_already_met_never_searches(tmp_path, offline):
    stats = offline.run(config(tmp_path, farm(goal=GoalConfig(resource_targets={"gold": 10000}))))
    assert stats.goals_completed == 1 and not offline.calls
    assert stats.task_results[-1].reason == "goal_reached"


def test_maintenance_crossing_target_does_not_start_battle(tmp_path, monkeypatch, offline):
    def collect(session):
        session.stock["gold"] += 100
        return TaskResult("collect", "succeeded", "verified", evidence=[session.observe("collect").screenshot_path],
                          metrics={"collected_gold": 100})
    monkeypatch.setattr(flow, "collect_resources", collect)
    app = config(tmp_path, TaskSpec("first", "collect"), farm(goal=GoalConfig(resource_targets={"gold": 10100})))
    stats = offline.run(app)
    assert stats.goals_completed == 1 and not offline.calls


def test_no_search_after_global_window_runs_out(tmp_path, offline):
    stats = offline.run(config(tmp_path, farm(), max_duration_sec=280))
    assert stats.task_results[-1].reason == "global_battle_budget_insufficient"
    assert not offline.calls and not offline.session.pending.path.exists()


def test_number_of_battles_independent_from_victories(tmp_path, offline):
    stats = offline.run(config(tmp_path, farm(goal=GoalConfig(battles=2))))
    assert stats.battles_completed == 2 and stats.goals_completed == 1
    receipts = [row.metrics for row in stats.task_results if row.metrics.get("receipt_kind") == "battle"]
    progress = [row.metrics for row in stats.task_results if row.metrics.get("receipt_kind") == "goal_progress"]
    assert len(receipts) == len(progress) == 2
    assert [r["battle_id"] for r in receipts] == [r["battle_id"] for r in progress]
    assert [p["after"]["current"] for p in progress] == [1, 2]


def test_stopped_before_launch_no_search(tmp_path, offline):
    offline.stop.set()
    stats = offline.run(config(tmp_path, farm()))
    assert not offline.calls and stats.task_results[-1].status == "cancelled"


def test_failed_startup_stops_even_if_last_frame_is_home(tmp_path, monkeypatch, offline):
    monkeypatch.setattr(flow, "verify_home", lambda s: TaskResult("launch", "failed", "reconnection failed"))
    stats = offline.run(config(tmp_path, farm()))
    assert stats.failures == 1 and not offline.calls
    assert stats.task_results[0].task == "launch"


@pytest.mark.parametrize("stop", ["failed", "cancelled", "unconfirmed"])
def test_incomplete_battle_does_not_start_next_task(tmp_path, monkeypatch, offline, stop):
    def play(session):
        offline.calls.append(session.battle_id)
        if stop == "cancelled":
            raise KeyboardInterrupt()
        if stop == "unconfirmed":
            return TaskResult("battle", "succeeded", "missing receipt", evidence=[session.last_snapshot.screenshot_path])
        return TaskResult("battle", "failed", "unconfirmed")

    monkeypatch.setattr(combat, "run_battle", play)
    stats = offline.run(config(tmp_path, farm("first"), farm("second")))
    assert len(offline.calls) == 1 and not stats.battles_completed
    assert all(r.task != "second" for r in stats.task_results)
    assert stats.task_results[-1].status == ("cancelled" if stop == "cancelled" else "failed")


def test_failed_event_log_preserves_report(tmp_path, monkeypatch, offline):
    monkeypatch.setattr(OfflineSession, "event", Mock(side_effect=OSError("disk full")))
    stats = offline.run(config(tmp_path, farm()))
    assert stats.failures and (tmp_path / f"run-{stats.run_id}.json").is_file()
