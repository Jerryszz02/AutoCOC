"""Battle Treasure remains a menu-only observation until the guarded battle step."""
from dataclasses import replace
from types import SimpleNamespace as NS
import time
from unittest.mock import Mock

import pytest

from autococ import battle_treasure as hunt, live_acceptance
from autococ.errors import CapabilityUnavailable, ConfigError, FlowError
from autococ.routine_config import GoalConfig, RoutineConfig, TaskSpec, routine_to_dict
from autococ.task_plans import Preferences, new_task, packed, short_goal, unpacked
from test_task_dispatch import choose, device, offline, only, tk_host, window


def task(goal=9):
    return TaskSpec("hunt", "event", event_track="battle_treasure", goal=GoalConfig(target=goal), max_searches=1)


def menu(text):
    rows = [dict(text="战场寻宝", confidence=.99, bbox=[900, 320, 1000, 351]),
            dict(text="已收集：", confidence=.99, bbox=[929, 486, 1008, 515]),
            dict(text=text, confidence=.99, bbox=[922, 519, 1000, 558])]
    buttons = [dict(name=name, point=[x, 600], confidence=.99)
               for name, x in [("edit_army", 610), ("find_match_regular", 823)]]
    return dict(mode="regular", search_cost_gold=1800, buttons=buttons, ocr=rows if text else [])


def stamp(f, i):
    f.observations.update(baseline_resolution=[1280, 720], source_resolution=[2560, 1440],
                          frame_id=str(i), observed_at_monotonic=time.monotonic() - 1 + i / 1000)
    if f.scene == "village":
        f.observations.update(buttons=[dict(name="attack", point=[82, 628], confidence=.99), dict(name="shop")])
    return f


def test_roundtrip_and_old_plan_signature():
    old = new_task("event")
    plan = RoutineConfig((old, task()))
    first, second = routine_to_dict(plan)["tasks"]
    assert "event_track" not in first and second["event_track"] == "battle_treasure"
    assert unpacked(packed(plan, Preferences())) == (plan, Preferences())
    assert short_goal(task(10)) == "战场寻宝10个"


@pytest.mark.parametrize("bad", [dict(kind="resources"), dict(strategy="edrag_hybrid"),
    dict(event_track="unknown"), dict(goal=GoalConfig(target=11)), dict(goal=GoalConfig(target=0)),
    dict(goal=GoalConfig(target=1, adapter_path="old")), dict(goal=GoalConfig(battles=1)), dict(goal=GoalConfig())])
def test_reject_invalid_track(bad):
    with pytest.raises(ConfigError):
        replace(task(), **bad).validate()


@pytest.mark.parametrize("case", [
    "good", "not_released", "missing", "first_missing", "other_count", "wrong_title", "extra_title",
    "invalid_count", "too_many", "other_total", "ambiguous", "low", "price", "purchase", "extra_button",
    "wrong_version", "not_desktop", "stale", "same_id", "pixels", "wrong_home", "other_inventory",
    "attack_collision", "jump", "decrease", "no_battle", "refresh", "pending", "cloud",
])
def test_two_independent_reads_and_return(tmp_path, case):
    balance = dict(gold=8000, elixir=9300, dark_elixir=123, gems=3)
    frames = []
    for i in range(6):
        page = i in (2, 3)
        obs = menu("9/10") if page else dict(village_type="home", resources=balance.copy())
        f = NS(scene="search" if page else "village", confidence=.96, observations=obs,
               screenshot_path=tmp_path / str(i))
        frames.append(stamp(f, i))
    first, second = (frames[i].observations for i in (2, 3))
    s = Mock(desktop_allowance=object(), single_round=True, client_version="19.32.21", client_version_code=190032022)
    s.observe.side_effect = [frames[i] for i in (0, 1, 3, 5)]
    s.wait_for.side_effect = [frames[i] for i in (2, 4)]
    counts = {"other_count": "8/10", "invalid_count": "9l10", "too_many": "10/8", "other_total": "9/11"}
    if case in counts:
        second["ocr"][-1]["text"] = counts[case]
    if case == "not_released":
        first["ocr"][-1]["text"] = second["ocr"][-1]["text"] = "8/8"
    if case in ("missing", "first_missing"):
        first["ocr"].clear()
    if case == "missing":
        second["ocr"].clear()
    if case == "wrong_title":
        first["ocr"][0]["text"] = "战场寻宝预告"
    if case in ("extra_title", "ambiguous"):
        second["ocr"].append(second["ocr"][0 if case == "extra_title" else -1])
    if case == "low":
        second["ocr"][-1]["confidence"] = .94
    if case == "price":
        first["search_cost_gold"] = 1900
    if case == "purchase":
        second["ocr"].append(dict(text="购买", confidence=.999, bbox=[0, 0, 30, 30]))
    if case == "extra_button":
        second["buttons"].append(dict(name="other"))
    if case == "wrong_version":
        s.client_version_code += 1
    if case == "not_desktop":
        del s.desktop_allowance
    if case == "stale":
        second["observed_at_monotonic"] -= 100
    if case == "same_id":
        second["frame_id"] = first["frame_id"]
    if case == "pixels":
        second["repeated_pixels"] = True
    if case == "cloud":
        second["cloud_cover"] = dict(obscured=True)
    if case == "wrong_home":
        frames[0].observations["village_type"] = "builder"
    if case == "other_inventory":
        frames[5].observations["resources"]["gems"] -= 1
    if case == "attack_collision":
        frames[1].observations["buttons"].append(dict(name="attack"))
    if case == "pending":
        s.pending.check.side_effect = FlowError("pending")
    prev = dict(collected={"jump": 7, "decrease": 10}.get(case, 8), unlocked=8 if case == "refresh" else 10)
    if case == "good":
        result, info = hunt.read_treasure(s, task(), balance, prev, after_battle=True)
        assert result.completed and result.current == result.target == 9 and result.values == balance
        assert len(result.evidence) == 6 and info == dict(collected=9, target=9, unlocked=10)
        s.back.assert_called_once()
    else:
        with pytest.raises(CapabilityUnavailable if case in ("missing", "not_released") else FlowError):
            hunt.read_treasure(s, task(), balance, None if case == "not_released" else prev,
                               after_battle=case != "no_battle")
    if case in ("wrong_home", "attack_collision", "pending", "wrong_version", "not_desktop"):
        s.click.assert_not_called()
    else:
        s.click.assert_called_once_with(frames[1], "attack")
    if case in ("price", "purchase", "extra_button", "stale", "same_id", "pixels", "cloud"):
        s.back.assert_not_called()
    s.reserve_search.assert_not_called()


@pytest.fixture
def menus(device, monkeypatch):
    connect = live_acceptance.connect
    state = NS(readings=["8/10", "9/10"], inputs=[])

    def open_session(*args, **kwargs):
        s = connect(*args, **kwargs)
        s.client_version_code = 190032022
        observe = s.observe

        def view(label):
            f = observe(label)
            if label in ("treasure-menu", "treasure-menu-confirm"):
                f.scene = "search"
                f.observations = menu(state.readings[len(device.calls)])
            return stamp(f, s.frame_number)

        def click(f, name):
            assert f is s.last_snapshot and name == "attack" and f.scene == "village"
            state.inputs.append(name)

        def back(f, **kw):
            assert f is s.last_snapshot and f.scene == "search"
            state.inputs.append("back")

        s.observe, s.click, s.back = view, click, back
        return s

    monkeypatch.setattr(live_acceptance, "connect", open_session)
    return state


def set_hunt(w, goal):
    w.controls["刷活动"].invoke()
    choose(w, "活动类型", "战场寻宝")
    entry = w.controls["累计收集"]
    entry.delete(0, "end")
    entry.insert(0, str(goal))
    assert w.selected.goal == GoalConfig(target=goal)


def test_event_editor_keeps_separate_goals_and_old_adapter(window):
    w = window
    w.controls["刷活动"].invoke()
    w.set_goal(target=101, adapter_path="previous.toml")
    legacy = w.selected
    set_hunt(w, 8)
    updated = w.selected
    assert not updated.goal.adapter_path and w.controls["进攻方式"].get() == "单边投放"
    choose(w, "活动类型", "原活动适配")
    assert w.selected == legacy
    choose(w, "活动类型", "战场寻宝")
    assert w.selected == updated
    choose(w, "活动类型", "原活动适配")
    w.controls["指定场数"].invoke()
    w.controls["刷活动"].invoke()
    assert w.selected == legacy


@pytest.mark.parametrize("case", ["advance", "unchanged", "limit", "already", "unreleased", "missing", "free"])
def test_event_battle_roundtrip(window, device, menus, case):
    only(window, "resources")
    set_hunt(window, 9)
    if case == "unchanged":
        menus.readings = ["8/10", "8/10", "9/10"]
    if case == "already":
        menus.readings = ["9/10"]
    if case == "unreleased":
        menus.readings = ["8/8"]
    if case == "limit":
        menus.readings = ["8/10", "8/10"]
        window.set_task(max_battles=1)
    if case == "missing":
        menus.readings = [None]
    if case == "free":
        window.set_pref(free_only=True)
    stats = device.execute()
    n = {"advance": 1, "unchanged": 2, "limit": 1}.get(case, 0)
    assert not stats.failures and stats.battles_completed == len(device.calls) == n
    assert not device.session.pending.path.exists()
    assert menus.inputs == ["attack", "back"] * (n + 1)
    row = stats.provenance["desktop"]
    assert row["steps"][0]["executor"] == "battle_treasure_single_edge"
    if case in ("already", "advance", "unchanged"):
        assert stats.goals_completed == 1
        assert row["goals"][-1]["progress"]["battle_treasure"] == dict(collected=9, unlocked=10, target=9)
    elif case in ("missing", "unreleased"):
        assert stats.task_results[-1].status == "not_supported"
    else:
        assert stats.task_results[-1].status == "limited"
    if case == "free":
        assert row["search_cap"] == 0
    progress = [r for r in stats.task_results if r.metrics.get("receipt_kind") == "goal_progress"]
    assert len(progress) == n
    assert all(len(r.evidence) == 6 for r in progress)


@pytest.mark.parametrize("case", ["continue", "end", "missing", "already", "no_budget"])
def test_army_event_stock_share_one_round(window, device, menus, case):
    w = window
    only(w, "train", "resources")
    set_hunt(w, 9)
    w.set_task(stop_on_goal=case == "end", max_searches=1)
    if case == "missing":
        menus.readings = [None]
    if case == "already":
        menus.readings = ["9/10"]
        w.set_pref(free_only=True)
        device.stock["gold"] = 10400
    if case == "no_budget":
        w.set_plan(max_searches=1, max_gold=1800)
    w.add("resources")
    w.controls["打满资源"].invoke()
    result = device.execute()
    assert not result.failures and device.maintenance == ["train"]
    assert len(device.calls) == {"continue": 2, "end": 1, "missing": 0, "already": 0, "no_budget": 1}[case]
    assert result.goals_completed == {"continue": 2, "end": 1, "missing": 0, "already": 2, "no_budget": 1}[case]
    if case == "continue":
        assert result.provenance["single_round"]["final"]["gold"] == 10400
        assert result.provenance["desktop"]["goals"][2]["progress"]["values"]["gold"] == 10200


def test_step_notes_distinguish_targets_from_frozen_plan(window):
    from unittest.mock import Mock

    w = window
    only(w, "resources")
    set_hunt(w, 8)
    first = w.selected
    w.add("resources")
    w.controls["打满资源"].invoke()
    second = w.selected
    w.controller.start_job = Mock()
    w.primary.invoke()
    assert w.busy
    # Editing the next run must not change the labels attached to this run.
    w.names[w.plan.tasks.index(second)].invoke()
    w.controls["指定场数"].invoke()
    for t in (first, second):
        w.event(dict(kind="task_result", task=t.id, status="succeeded", reason="goal_reached"))
    assert w.step_notes[0].startswith("战场寻宝8个 · 成功")
    assert w.step_notes[1].startswith("金币、圣水满仓 · 成功")
    w.event(dict(kind="task_result", task="maintenance_return", status="failed",
                 reason="Game interruption: disconnected", metrics={"receipt_kind": "maintenance_return"}))
    assert w.step_notes[-1] == "回村复核 · 失败  游戏连接中断，未重复操作"
