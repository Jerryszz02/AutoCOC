"""The desktop must route each battle goal to the same verified timeline."""
from dataclasses import replace

import pytest

from autococ.errors import ConfigError
from autococ.preflight import offline as preflight
from autococ.task_runtime import executor
from test_task_ui import window, tk_host


@pytest.mark.parametrize("goal", ["指定场数", "打满资源", "部落竞赛", "刷活动"])
def test_battle_goal_uses_only_deepseek(window, goal):
    w = window
    w.controls[goal].invoke()
    if goal == "部落竞赛":
        assert w.selected.games_mode == "read_only"
        assert w.snapshot(live=True).prepare().hybrid_ai.activity_enabled is False
        w.games_mode("current")
    task = w.selected
    assert executor(task, w.pref) == "live_battle"
    assert task.strategy == "edrag_hybrid" and not hasattr(task, "resource_filter")
    assert "进攻方式" not in w.controls
    if goal == "刷活动":
        assert task.event_track == "battle_treasure"
    job = w.snapshot(live=True)
    assert job.prepare().hybrid_ai.battle_enabled
    info = preflight(job.prepare(), "desktop")
    assert info["model_requests"] > 0 and info["first_paid_task"] == task.id
    for change in ({"strict_scout_names": False}, {"battle_enabled": False}):
        denied = replace(job.config.hybrid_ai, **change)
        with pytest.raises(ConfigError, match="DeepSeek"):
            replace(job, config=replace(job.config, hybrid_ai=denied)).prepare()
    with pytest.raises(ConfigError):
        executor(replace(task, strategy="two_edge"), w.pref)


@pytest.mark.parametrize("goal", ["打满资源", "刷活动", "部落竞赛"])
def test_free_checks_never_require_a_key_or_search(window, goal, monkeypatch):
    w = window
    w.controls[goal].invoke()
    w.controls["更多设置"].invoke()
    w.controls["只做免费检查，库存不足也不搜敌"].invoke()
    job = w.snapshot(live=True)
    monkeypatch.delenv(job.config.hybrid_ai.api_key_env, raising=False)
    config = job.prepare()
    assert not config.hybrid_ai.battle_enabled and not config.hybrid_ai.activity_enabled
    info = preflight(config, "desktop", free_only=job.pref.free_only)
    assert info["model_requests"] == 0 and info["key_present"] is None
    assert info["first_paid_task"] is None
    assert not any("模型" in reason for reason in info["blockers"])


def test_ore_only_has_no_battle_or_charge(window):
    for i, task in enumerate(window.plan.tasks):
        if task.enabled:
            window.checks[i].invoke()
    window.add("ore_inventory")
    job = window.snapshot(live=True)
    config = job.prepare()
    assert "single" in config.profiles
    assert not config.hybrid_ai.battle_enabled and not config.hybrid_ai.activity_enabled
    assert executor(window.selected, window.pref) == "ore_inventory"
