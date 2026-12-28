from dataclasses import replace
import json

import pytest

from autococ.battle_timeline import (
    Grid, Planner, Timing, compile_reply, example_reply, example_scout,
)
from autococ.errors import FlowError
from autococ.timeline_execution import SimClock, SimDevice, execute


def data(scout):
    return json.loads(example_reply(scout.request(), scout.deadline))


def prepare():
    scout = example_scout()
    clock = SimClock(500)
    planner = Planner()
    plan = planner.decide(scout, reply=example_reply, current=lambda: scout, now=clock.now, allowed=True)
    return scout, clock, plan


def test_four_sides_and_all_effects_at_absolute_times():
    scout, clock, plan = prepare()
    device = SimDevice.for_scout(clock, scout, lag_ms={"0": 360, "s0": 70})
    started = set()
    result = execute(plan, device, started=started)
    assert result.status == "complete" and result.zero_ms == 820
    assert result.counts() == dict(deploy_troop=17, deploy_hero=1, cast_spell=2, activate_ability=1)
    assert device.activated == device.deployed == {"barbarian_king"}
    assert not any(device.remaining.values())
    assert [event.actual_ms for event in result.events if event.receipt.kind != "select"] == [
        item.at_ms for item in plan.actions]
    assert result.events[0].actual_ms == -320
    assert [command for command, _ in device.inputs if command.kind != "select"] == [i.command for i in plan.actions]
    with pytest.raises(FlowError):
        execute(plan, device, started=started)


@pytest.mark.parametrize("change", [
    "late", "early_skill", "repeat_hero", "repeat_skill", "cost", "sequence", "conflict", "malformed",
    "huge", "bool", "unit", "overcount", "missing", "grid", "spell", "points", "injected", "wrong_opponent",
    "wrong_view", "wrong_version", "wrong_kind", "empty", "low_loot", "trailing", "raw_xy", "wrong_source",
])
def test_entire_reply_rejected_before_first_input(change):
    scout = example_scout()
    reply = data(scout)
    rows = reply["actions"]
    if change == "late":
        rows[-1]["at_ms"] = 180000
    if change == "early_skill":
        rows[3], rows[7] = rows[7], rows[3]
        rows[3]["at_ms"], rows[7]["at_ms"] = 12000, 27000
    if change == "repeat_hero":
        rows.append(dict(rows[3], at_ms=37000))
    if change == "repeat_skill":
        rows.append(dict(rows[7], at_ms=37000))
    if change == "cost":
        rows[3]["at_ms"] = 11700
    if change == "sequence":
        rows[-1]["at_ms"] = 22000
    if change == "conflict":
        rows[-1]["at_ms"] = 27000
    if change == "malformed":
        rows[-1]["interval_ms"] = 1.1
    if change == "huge":
        rows[-1]["count"] = 10**16
    if change == "bool":
        rows[0]["at_ms"] = False
    if change == "unit":
        rows[-1]["unit"] = "unknown"
    if change == "overcount":
        rows[1].update(count=9, points=["A1"])
    if change == "missing":
        del rows[-1]["count"]
    if change == "grid":
        rows[0]["points"] = ["G32"]
    if change == "spell":
        rows[-1]["points"] = ["A2"]
    if change == "points":
        rows[1]["points"] = ["A2", "A1"]
    if change == "injected":
        rows[-1]["when"] = "low_hp"
    if change == "wrong_opponent":
        reply["opponent"] = "other"
    if change == "wrong_view":
        reply["view"] = "other"
    if change == "wrong_version":
        reply["version"] = "edrag-1.0"
    if change == "wrong_kind":
        rows[-1]["action"] = "deploy_troop"
    if change == "empty":
        reply["actions"] = []
    if change == "low_loot":
        reply["resources"] = [1, 2, 3]
    if change == "trailing":
        reply["extra"] = 0
    if change == "raw_xy":
        rows[0]["points"] = [[100, 110]]
    if change == "wrong_source":
        rows[0]["source"] = "clan_reinforcement"
    with pytest.raises(FlowError):
        compile_reply(scout, json.dumps(reply))


@pytest.mark.parametrize("change", ["timeout", "interrupted", "malformed", "changed", "tighten", "replaced"])
def test_attempt_consumed_even_on_failure(change):
    scout = example_scout()
    journal = set()
    clock = SimClock(7000)
    fresh = scout
    calls = []

    def reply(request, deadline):
        calls.append(request)
        if change == "timeout":
            clock.until(25000)
        if change == "interrupted":
            raise TimeoutError
        if change == "malformed":
            return '{"version":1,"version":2}'
        return example_reply(request, deadline)

    if change == "changed":
        fresh = replace(scout, view="new")
    if change == "tighten":
        fresh = replace(scout, expires=12)
    if change == "replaced":
        fresh = replace(scout, opponent="other")
    for view in (scout, replace(scout, view="zoomed")):
        with pytest.raises((TimeoutError, FlowError, ValueError)):
            Planner(journal).decide(view, reply=reply, current=lambda: fresh, now=clock.now, allowed=True)
    assert len(calls) == 1 and journal == {scout.opponent}


@pytest.mark.parametrize("change", [dict(stable=False), dict(complete=False), dict(phase="battle"),
                                    dict(cards=()), dict(grid=Grid((455, 310))), dict(round_end=250)])
def test_bad_scout_no_requests(change):
    scout = replace(example_scout(), **change)
    with pytest.raises(FlowError):
        Planner().decide(scout, reply=lambda *_: pytest.fail(), current=lambda: scout, now=lambda: 0, allowed=True)


def test_troop_only_shifted_grid_and_tightening():
    scout = example_scout()
    scout = replace(scout, grid=Grid((635, 312)), cards=scout.cards[:4], expires=24)
    reply = example_reply(scout.request(), scout.deadline)
    plan = Planner().decide(scout, reply=lambda *_: reply, current=lambda: replace(scout, expires=28),
                            now=lambda: 5, allowed=True)
    assert plan.scout.deadline == 19 and len(plan.actions) == 17
    with pytest.raises(FlowError):
        compile_reply(scout, reply, Timing(effect_ms=351))


@pytest.mark.parametrize("decision", ["skip", "unknown"])
def test_skip_is_not_an_attack(decision):
    scout = example_scout()
    reply = dict(data(scout), decision=decision, actions=[])
    if decision == "unknown":
        reply["resources"] = None
    plan = compile_reply(scout, json.dumps(reply))
    device = SimDevice.for_scout(SimClock(), scout)
    with pytest.raises(FlowError):
        execute(plan, device, started=set())
    assert not device.inputs


@pytest.mark.parametrize("index,fault,status", [
    ("s0", "wrong_card", "unknown_effect"), ("0", "count", "unknown_effect"), ("1", "stop", "stopped"),
    ("1", "disconnect", "disconnect"), ("1", "camera", "camera"), ("2", "missing_card", "missing_card"),
    ("1", "unknown", "unknown_effect"), ("3", "settlement", "settlement"),
    ("13", "unchanged", "unknown_effect"), ("19", "unchanged", "unknown_effect"),
])
def test_no_retry_after_fault(index, fault, status):
    scout, clock, plan = prepare()
    device = SimDevice.for_scout(clock, scout, faults={index: fault})
    result = execute(plan, device, started=set())
    assert result.status == status and result.events[-1].receipt.action_id == index
    ids = [cmd.action_id for cmd, at in device.inputs]
    assert len(ids) == len(set(ids)) and len(ids) < 28


def test_skip_unavailable_skill_without_changing_last_spell():
    scout, clock, plan = prepare()
    device = SimDevice.for_scout(clock, scout, faults={"19": "unavailable"})
    result = execute(plan, device, started=set())
    assert result.status == "skill_skipped" and not device.activated
    assert result.events[-1].actual_ms == 31500 and result.counts()["cast_spell"] == 2


def test_lag_aborts_and_old_plan_cannot_follow_new_camera():
    scout, clock, plan = prepare()
    device = SimDevice.for_scout(clock, scout, lag_ms={"0": 941})
    assert execute(plan, device, started=set()).status == "late"
    assert len(device.inputs) == 2
    device = SimDevice.for_scout(clock, scout)
    device.view = "new_view"
    assert execute(plan, device, started=set()).status == "view_changed"
    assert not device.inputs


@pytest.mark.parametrize("index", [7, 3])
def test_missing_available_skill_or_hero(index):
    scout = example_scout()
    reply = data(scout)
    reply["actions"].pop(index)
    with pytest.raises(FlowError):
        compile_reply(scout, json.dumps(reply))


def test_strict_crop_preview_refuses_stale_or_unmasked_input(tmp_path, monkeypatch):
    import hashlib
    import numpy as np
    from autococ import deepseek_images, hybrid_battle_map
    from autococ.battle_timeline import inspect_visual_input
    from autococ.scene import SceneSnapshot

    image = tmp_path / "mock"
    image.write_bytes(b"frame1")
    scout = replace(example_scout(), view=hashlib.sha256(image.read_bytes()).hexdigest())
    evidence = {name: dict(bbox=(60, top, 124, top+20), text="12 345", confidence=.98)
                for name, top in (("gold", 88), ("elixir", 125), ("dark_elixir", 165))}
    frame = SceneSnapshot("enemy_village", 1, image, dict(battle=dict(phase="scout"), resource_evidence=evidence))

    def verify(kind, path, edge, spells, *, digest):
        assert kind == "battle" and digest == scout.view and path == image
        assert len(edge) == 36 and len(spells) == 25
        raise ValueError("redaction refused")

    monkeypatch.setattr(deepseek_images, "render", verify)
    assert inspect_visual_input(scout, frame) == dict(map="blocked", resources="blocked", outbound=False)
    monkeypatch.setattr(deepseek_images, "render", lambda *args, **kwargs: b"masked")
    monkeypatch.setattr(hybrid_battle_map, "image_at", lambda _: np.zeros((720, 1280, 3), np.uint8))
    assert inspect_visual_input(scout, frame)["resources"] == "local_only"
    evidence["elixir"]["text"] = "user"
    assert inspect_visual_input(scout, frame)["resources"] == "blocked"
    image.write_bytes(b"other")
    with pytest.raises(FlowError):
        inspect_visual_input(scout, frame)
