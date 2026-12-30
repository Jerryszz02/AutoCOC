"""The queue counts only verified village inventory toward resource goals."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from autococ import flow, objectives
from autococ.errors import FlowError
from autococ.routine_config import GoalConfig, TaskSpec
from autococ.scene import SceneSnapshot


def frame(index, gold, elixir=500):
    return SceneSnapshot("village", .99, Path(f"{index}.png"), dict(
        village_type="home", resource_source="village_inventory",
        buttons=[dict(name="attack"), dict(name="shop")],
        resources=dict(gold=gold, elixir=elixir, dark_elixir=8, gems=3)))


def goal():
    return TaskSpec("farm", "resources", strategy="edrag_hybrid",
                    goal=GoalConfig(resource_targets={"gold": 100, "elixir": 300}))


def test_resource_targets_all_or_any():
    task = goal()
    village = frame(1, 95)
    assert not objectives.resource_progress(village, task).completed
    match_any = replace(task, goal=replace(task.goal, match_any=True))
    assert objectives.resource_progress(village, match_any).completed


@pytest.mark.parametrize("invalid", [None, "duplicate", "enemy", "builder", "unstable"])
def test_progress_needs_three_fresh_account_balances(monkeypatch, invalid):
    session = SimpleNamespace(single_round=True, check_deadline=lambda: None)
    frames = [frame(i, 100 + i if invalid == "unstable" else 100) for i in range(8)]
    if invalid == "duplicate":
        frames[1] = frames[0]
    elif invalid == "enemy":
        frames[1].observations["resource_source"] = "enemy_available"
    elif invalid == "builder":
        frames[1].observations["village_type"] = "builder"
    queue = iter(frames)
    monkeypatch.setattr(flow, "return_to_village", lambda _: next(queue))
    monkeypatch.setattr(objectives, "time", SimpleNamespace(sleep=lambda _: None))
    if invalid is not None:
        with pytest.raises(FlowError):
            objectives.read_progress(session, goal())
    else:
        result = objectives.read_progress(session, goal())
        assert result.completed and len(result.evidence) == 3
        assert result.values["gold"] == 100
