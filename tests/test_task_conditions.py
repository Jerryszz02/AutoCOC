"""Windows task drafts drive the real legacy scheduler on an isolated test session.
The installed 19.32.21 session separately rejects these older adapters before input.
"""
from unittest.mock import Mock, patch
import pytest

from autococ import daily, combat, event_rewards, ore_navigation
from autococ.errors import ConfigError
from autococ.objectives import GoalProgress, ProgressAdapter, parse_progress
from autococ.reporting import TaskResult
from autococ.task_plans import enabled
from test_task_ui import window, tk_host
from test_task_dispatch import only


@pytest.fixture
def legacy():
    from test_daily import DailyRunnerTests
    rig = DailyRunnerTests()
    rig.setUp()
    try:
        yield rig
    finally:
        rig.doCleanups()


def preview(w):
    draft = w.snapshot(live=False)
    plan = draft.prepare().routine
    live = w.snapshot(live=True)
    assert draft.snapshot == live.snapshot
    if [t.kind for t in enabled(plan)] == ["ore_inventory"]:
        config = live.prepare()
        assert "single" in config.profiles and config.routine == plan
        assert not config.hybrid_ai.battle_enabled and not config.hybrid_ai.activity_enabled
    else:
        with pytest.raises(ConfigError, match="整轮未启动"):
            live.prepare()
    return plan


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("active", [False, True])
def test_r20_r21_read_same_track_then_remaining_stock(window, legacy, monkeypatch, mixed, active):
    from test_daily import GoalTests
    w = window
    only(w, *(("train", "resources") if mixed else ("resources",)))
    w.controls["刷活动"].invoke()
    if mixed:
        w.add("resources")
        w.controls["打满资源"].invoke()
    plan = preview(w)
    tasks = enabled(plan)
    calls = []
    track = ProgressAdapter("event-x", "event", "活动甲", (0, 0, 300, 300), entry_text="活动",
                            active_label="进行中", unavailable_label="已结束", scoring_condition="battle")

    def progress(session, task):
        calls.append(task.kind)
        if task.kind == "resources":
            return GoalProgress(True, 100, 100, evidence=(legacy.frame.screenshot_path,))
        current = 900 if calls.count("event") == 1 else 1010
        page = GoalTests().frame(("活动甲", "进行中" if active else "已结束", f"{current} / 2000"))
        return parse_progress(page, track, task)

    runner = legacy.runner()
    train = TaskResult("train", "succeeded", "checked", evidence=[legacy.frame.screenshot_path])
    play = Mock(return_value=legacy.success())
    monkeypatch.setattr(daily, "read_progress", progress)
    monkeypatch.setattr(combat, "run_battle", play)
    with patch.object(runner, "_handler", return_value=Mock(return_value=train)):
        stats = runner.run_routine(plan)
    assert not stats.failures and stats.battles_completed == play.call_count == int(active), stats.stop_reason
    assert calls == ["event"] * (2 if active else 1) + (["resources"] if mixed else [])
    assert stats.goals_completed == int(active) + int(mixed)
    if mixed:
        assert stats.task_results[1].task == tasks[0].id and tasks[0].kind == "train"
    if not active:
        assert any(t.reason == "event_inactive" for t in stats.task_results)


@pytest.mark.parametrize("target,gain", [("shiny", 1250), ("shiny", 1249), ("glowy", 0)])
def test_r22_reward_needs_real_delta_even_on_old_adapter(window, legacy, monkeypatch, target, gain):
    w = window
    only(w, "event_reward")
    w.names[4].invoke()
    if target == "glowy":
        combo = w.controls["免费档位"]
        combo.current(1)
        combo.event_generate("<<ComboboxSelected>>")
    plan = preview(w)
    assert enabled(plan)[0].free_reward_target == target
    read = Mock(side_effect=legacy.event_ore_reader(
        legacy.event_ore_read("before"), legacy.event_ore_read("after", shiny=15662+gain)))
    monkeypatch.setattr(ore_navigation, "read_current_ore_inventory", read)
    panel = {"status": "opened", "frame": str(legacy.frame.screenshot_path)}
    monkeypatch.setattr(event_rewards, "open_reward_track", Mock(return_value=panel))
    claim = Mock(return_value=dict(status="ui_acknowledged", ui_claim_acknowledged=True, input_attempted=True,
                                   input_sent=True, reward_inventory_verified=False, frames=[]))
    monkeypatch.setattr(event_rewards, "claim_one_free_reward", claim)
    monkeypatch.setattr(event_rewards, "close_reward_track", Mock(return_value={**panel, "status": "home"}))
    result = legacy.runner().run_routine(plan).task_results[-1]
    assert claim.call_count == 1 and claim.call_args.args[1] == target and read.call_count == 2
    assert result.status == ("limited" if gain == 1250 else "failed")
    if gain == 1250:
        assert result.reason == "event_reward_delta_verified_account_unverified"


@pytest.mark.parametrize("verified", [True, False])
def test_r23_ore_read_and_no_claim(window, legacy, monkeypatch, verified):
    only(window)
    window.add("ore_inventory")
    plan = preview(window)
    home, receipt = legacy.event_ore_read("read")
    legacy.session.last_snapshot = home
    if not verified:
        receipt["status"] = "unverified"
    read = Mock(return_value=receipt)
    claim = Mock()
    monkeypatch.setattr(ore_navigation, "read_current_ore_inventory", read)
    monkeypatch.setattr(event_rewards, "claim_one_free_reward", claim)
    result = legacy.runner().run_routine(plan).task_results[-1]
    assert read.call_count == 1 and not claim.called
    assert result.status == ("succeeded" if verified else "failed")
    if verified:
        assert {k: v["amount"] for k, v in result.metrics["inventory"]["ores"].items()} == {
            "shiny": 15662, "glowy": 1225, "starry": 77}
