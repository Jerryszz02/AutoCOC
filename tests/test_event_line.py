"""Synthetic battle bars. No account images, game connection or paid searches."""
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from autococ import event_line as line
from autococ.config import load_config
from autococ.errors import ConfigError, DeploymentError, FlowError
from autococ.mumu import _Renderer
from autococ.plans import read_plan
from autococ.scene import SceneSnapshot
from autococ.single_round import ROOT, ROSTER, prepare_queue, SingleRunner


def bar(extra=0, seed=5):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    slots = []
    regular = iter(ROSTER)
    for i, x in enumerate(line.CENTRES):
        if i == extra:
            image[595:618, x-40:x-8] = (237, 216, 193)
            continue
        unit, count = next(regular)
        slots.append(dict(kind="troop", source="army", point=[x, 653], count=count, unit_id=unit,
                          confidence=.98, evidence=dict(identity=dict(version_verified=True))))
    image[595:618, 520:546] = (200, 174, 40)
    slots.append(dict(kind="siege", source="army", point=[561, 653]))
    manifest = dict(complete=True, troops=[dict(unit_id=u, count=n) for u, n in ROSTER])
    return dict(slots=slots), manifest, image


@pytest.mark.parametrize("extra,quantity", [(0, 30), (1, 4), (2, 16), (3, 11), (4, 40)])
def test_extra_is_the_unique_difference_not_a_named_portrait(monkeypatch, extra, quantity):
    battle, manifest, image = bar(extra, quantity)
    x = line.CENTRES[extra]
    if extra % 2 == 0:
        battle["slots"].append(dict(kind="siege", source="army", unit_id=None,
                                    point=[x, 653], count=quantity))
    else:
        battle["slots"].append(dict(kind="troop", source="event", point=[x, 653], count=quantity))
    monkeypatch.setattr(line, "image_at", lambda path: image)
    monkeypatch.setattr(line, "read_stack", lambda *args: quantity)
    frame = SceneSnapshot("enemy_village", .99, Path("scout"), dict(battle=battle))
    assert line.identify(frame, manifest, None) == line.Stack(x, quantity)
    assert 0 < line.Stack(x, quantity).duration <= 5000


@pytest.mark.parametrize("case", ["no_extra", "two_extras", "unknown_regular", "wrong_count",
                                  "missing_regular", "missing_siege", "missing_header", "clan",
                                  "spell", "hero", "named_siege", "unassigned", "gray", "duplicate",
                                  "no_count", "zero", "conflict"])
def test_uncertain_stack_cannot_be_selected(monkeypatch, case):
    battle, manifest, image = bar()
    slots = battle["slots"]
    candidate = dict(kind="siege", source="army", point=[59, 653], count=30)
    if case == "no_extra":
        slots[-1]["point"] = [446, 653]
    elif case == "two_extras":
        slots.extend([candidate, dict(candidate, kind="troop", source="event", point=[662, 653])])
    elif case == "unknown_regular":
        slots[0]["evidence"]["identity"]["version_verified"] = False
    elif case == "wrong_count":
        slots[0]["count"] = 11
    elif case == "missing_regular":
        slots.pop(2)
    elif case == "missing_siege":
        slots.pop()
    elif case == "missing_header":
        image[595:618, 15:103] = (200, 90, 50)
    elif case == "clan":
        slots.append(dict(candidate, source="clan_reinforcement"))
    elif case in ("spell", "hero"):
        slots.append(dict(candidate, kind=case))
    elif case == "named_siege":
        slots.append(dict(candidate, unit_id="sky_wagon"))
    elif case == "unassigned":
        battle["unmatched_troop_header"] = True
    elif case == "gray":
        image[625:680, 20:100] = 100
    elif case == "duplicate":
        image[620:689, 19:99] = image[620:689, 116:196]
    elif case == "conflict":
        slots.append(dict(candidate, count=3))
    monkeypatch.setattr(line, "image_at", lambda path: image)
    monkeypatch.setattr(line, "read_stack", lambda *args: {"no_count": None, "zero": 0}.get(case, 30))
    frame = SceneSnapshot("enemy_village", .99, Path("scout"), dict(battle=battle))
    with pytest.raises(FlowError):
        line.identify(frame, manifest, None)


def test_bounded_plan_uses_the_account_checked_session():
    plan = read_plan(ROOT/"routine.event-line.toml")
    base = load_config(ROOT/"config.example.toml")
    config = prepare_queue(replace(base, runtime=replace(base.runtime, dry_run=True), routine=plan))
    assert config.routine == plan and not config.hybrid_ai.battle_enabled
    assert not config.hybrid_ai.activity_enabled and not hasattr(plan.tasks[0], "resource_filter")
    from autococ.live_session import connect
    assert SingleRunner(config, None, "dry-run").session_factory is connect
    task, = plan.tasks
    for bad in (replace(plan, max_gold=3600), replace(plan, max_searches=2),
                replace(plan, tasks=(task, replace(task, id="more"))),
                replace(plan, tasks=(replace(task, max_battles=2),)),
                replace(plan, tasks=(replace(task, max_searches=2),))):
        with pytest.raises(ConfigError):
            bad.validate()


def simulate(monkeypatch, *, remaining=0, selected=True, changed=False, offline=False):
    battle, manifest, image = bar()
    now = time.monotonic()

    def frame(label, seconds, at):
        obs = dict(battle=dict(battle, phase="scout", countdown_seconds=seconds,
                               countdown_evidence=dict(source="current_frame_ocr", frame=label, confidence=.99)),
                   frame_id=label, observed_at_monotonic=at, expected_army_manifest=manifest)
        return SceneSnapshot("battle" if label == "after" else "enemy_village", .99, Path(label), obs)

    previous = frame("previous", 27, now-3)
    scout = frame("scout", 26, now-2)
    session = Mock(pending=SimpleNamespace(action="battle"), searches_left=0, deadline=now+500,
                   task_deadline=now+420, _input_attempt_generation=4, last_snapshot=scout)
    session.config.battle.deploy_timeout_sec = 180
    session.context._scale_point.side_effect = lambda p: tuple(v*2 for v in p)
    session.device_call.return_value = nullcontext()
    session.observe.side_effect = [frame("zoom", 25, now-1), frame("selected", 24, now-.5),
                                   frame("after", 0, now-.1)]
    if offline:
        session.native.deploy_line.side_effect = FlowError("uncertain input")

    def view(current):
        if current.screenshot_path.name == "after" and not remaining:
            return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if changed and current.screenshot_path.name == "selected":
            return bar(seed=17)[2]
        return image

    def swipe_ack(*args):
        session._input_attempt_generation += 1

    if not offline:
        session.native.deploy_line.side_effect = swipe_ack
    monkeypatch.setattr(line.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(line, "_motion", lambda *args, **kwargs: True)
    monkeypatch.setattr(line, "issue_zoom", lambda session: None)
    monkeypatch.setattr(line, "_clear_view", view)
    monkeypatch.setattr(line, "image_at", lambda path: image)
    monkeypatch.setattr(line, "selected_card_bbox", lambda *args: (12, 588, 105, 712) if selected else None)
    monkeypatch.setattr(line, "read_stack", lambda f, *_: remaining if f.scene == "battle" else 30)
    # The production observer captures a new frame, validates it and records its path.
    monkeypatch.setattr("autococ.hybrid_battle._clear_view", view)
    return session, lambda: line.deploy(session, scout, previous, screened_at=now)


def test_swipe_is_one_native_action_with_independent_receipts(monkeypatch):
    session, execute = simulate(monkeypatch)
    receipt = execute().observations["deployment"]
    session.tap.assert_called_once()
    assert session.tap.call_args.args[1] == [59, 653]
    session.native.deploy_line.assert_called_once_with(816, 220, 368, 556, 4500)
    metrics = dict(deployment=receipt, search_count=1, search_cost_gold=1800, rounds_completed=1,
                   inventory_reconciled=True, returned_home=True, percentage=49, stars=0, victory=False)
    assert line.verified(metrics, 1)
    assert not line.verified(dict(metrics, inventory_reconciled=False), 1)
    for change in (dict(after_count=1), dict(after_frame="scout"), dict(issued_placements=2),
                   dict(swipe_input=17), dict(deployed_units=29), dict(duration_ms=100),
                   dict(point=[561, 653])):
        assert not line.verified(dict(metrics, deployment=dict(receipt, **change)), 1)


@pytest.mark.parametrize("options,issued", [({"selected": False}, 0), ({"changed": True}, 0),
                                             ({"remaining": 4}, 1), ({"offline": True}, 1)])
def test_no_normal_fallback_or_retry(monkeypatch, options, issued):
    session, execute = simulate(monkeypatch, **options)
    with pytest.raises(DeploymentError) as error:
        execute()
    d = error.value.partial_receipt
    assert not d["verified"] and not d["completed"]
    assert session.tap.call_count == 1 and session.native.deploy_line.call_count == issued
    if "remaining" in options:
        assert d["deployed_units"] == 26


def test_drag_holds_and_releases_on_transport_error(monkeypatch):
    renderer = Mock()
    renderer.down.side_effect = [None, FlowError("move failed")]
    sleep = Mock()
    monkeypatch.setattr("autococ.mumu.time.sleep", sleep)
    with pytest.raises(FlowError):
        _Renderer.swipe(renderer, 816, 220, 368, 556, 4500, 350)
    sleep.assert_called_once_with(.35)
    renderer.lib.nemu_input_event_finger_touch_up.assert_called_once()


@pytest.mark.parametrize("delta,uncertain,expected", [(1800, False, "limited"),
                                                      (1799, False, "failed"),
                                                      (1800, True, "failed")])
def test_absent_bonus_can_only_settle_the_exact_scout_fee(monkeypatch, delta, uncertain, expected):
    from autococ import combat, single_round
    plan = read_plan(ROOT/"routine.event-line.toml")
    base = load_config(ROOT/"config.example.toml")
    config = prepare_queue(replace(base, runtime=replace(base.runtime, dry_run=True), routine=plan))
    runner = SingleRunner(config, None, "dry-run")
    task, = plan.tasks
    runner.initial = runner.balance = dict(gold=9000, elixir=7000, dark_elixir=420, gems=20)
    s = SimpleNamespace(config=replace(config, battle=replace(config.battle, strategy=task.strategy)), single_round=True, live_timeline=True,
                        verified_home=True, client_version="19.32.21", client_version_code=190032022,
                        searches_left=1, native=Mock(), check_device=Mock(), event=Mock(), pending=Mock(),
                        click=Mock(), validate_price=Mock(), _uncertain_input=uncertain,
                        hybrid_previous_scout=None, last_snapshot=None,
                        check_deadline=Mock(), task_deadline=time.monotonic()+420)
    initial = SceneSnapshot("village", 1., Path("initial"), dict(resources=runner.initial,
                            resource_source="village_inventory"))
    final = replace(initial, screenshot_path=Path("final"), observations=dict(initial.observations,
                    resources=dict(runner.initial, gold=9000-delta)))
    scout = SceneSnapshot("enemy_village", 1., Path("scout"), dict(resources={}))
    menu = SceneSnapshot("search", 1., Path("menu"), dict(search_cost_gold=1800))
    army = SceneSnapshot("training", 1., Path("army"))
    s.wait_for = Mock(side_effect=[menu, army, final])
    s.observe = Mock(return_value=replace(scout, screenshot_path=Path("exit"), observations={
        "observed_at_monotonic": time.monotonic(),
        "battle": dict(phase="scout", countdown_seconds=22,
                       countdown_evidence=dict(source="current_frame_ocr", frame="exit", confidence=.99)),
    }))

    def reserve(amount, total):
        assert (amount, total, s.searches_left) == (1800, 0, 1)
        s.searches_left = 0
        s.pending.action = "battle"

    def home(session):
        session.last_snapshot = initial if session.searches_left else final
        return session.last_snapshot

    s.reserve_search = reserve
    monkeypatch.setattr(single_round, "inventory", lambda f: f.observations["resources"])
    monkeypatch.setattr(single_round, "return_to_village", home)
    monkeypatch.setattr(combat, "return_to_village", home)
    monkeypatch.setattr(single_round, "verify_army", lambda *_: (army, dict(troops_full=True,
                        recipe=dict(manifest={}))))
    monkeypatch.setattr(combat, "_next_candidate", lambda *_: scout)
    monkeypatch.setattr(line, "deploy", Mock(side_effect=DeploymentError("no gift", partial_receipt=dict(
        attempted_placements=0, issued_placements=0, deployed_units=0, offensive_actions=0))))
    result = runner._handler("battle")(s)
    assert result.status == expected and not runner.summary["core_complete"]
    assert s.pending.confirm.call_count == int(expected == "limited")
    assert [c.args[1] for c in s.click.call_args_list] == ["attack", "find_match_regular", "attack", "end_battle"]
    s.native.deploy_line.assert_not_called()
