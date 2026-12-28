from dataclasses import replace
from decimal import Decimal
import socket

import pytest

from autococ.errors import FlowError
from autococ.offline_round import Journal, default_routine, preview, simulate
from autococ.routine_config import GoalConfig
from autococ.single_round import PRICE


def test_queue_never_opens_device_or_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Live boundary reached")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("autococ.single_round.RoundSession.connect", forbidden)
    routine = default_routine()
    assert [t.id for t in preview(routine)] == ["collect", "request", "games", "farm"]
    journal = Journal()
    result = simulate(routine, journal=journal)
    assert result["status"] == "complete"
    assert result["queue"] == ["collect", "request", "games", "farm"]
    assert result["real_requests"] == result["real_inputs"] == result["panel_calls"] == 0
    assert result["calls"] == result["searches"] == result["settled"] == 1
    assert result["settlement"]["net"]["gold"] == 23000 - PRICE
    assert result["settlement"]["net"]["gems"] == 0
    assert result["goals"]["farm"] == dict(current=1, target=1, completed=True)
    assert result["execution"]["counts"]["activate_ability"] == 1
    assert result["trace"].count("send") == 1 and result["trace"][-1] == "home"
    again = simulate(routine, journal=journal)
    assert again["trace"] == ["home"] and again["balances"] == result["balances"]


@pytest.mark.parametrize("scenario,searches,pending", [
    ("wrong_account", 0, None), ("unknown_collect", 0, "collect"), ("unknown_send", 0, "request"),
    ("price", 0, None), ("no_budget", 0, None), ("unknown", 1, "battle"), ("changed_view", 1, "battle"),
    ("disconnect", 1, "battle"), ("stop", 1, "battle"), ("late", 1, "battle"),
    ("unknown_input", 1, "battle"), ("reward_price", 1, "battle"), ("bad_balance", 1, "battle"),
])
def test_fail_closed_and_no_new_search(scenario, searches, pending):
    journal = Journal()
    result = simulate(scenario=scenario, journal=journal)
    assert result["status"] == "stopped" and result["searches"] == searches
    assert result["pending"] == pending and not result["settled"]
    if scenario == "price":
        assert "send" not in result["trace"]
    if pending:
        again = simulate(journal=journal)
        assert again["status"] == "stopped" and again["searches"] == searches and not again["trace"]


@pytest.mark.parametrize("scenario", ["early_end", "unavailable"])
def test_incomplete_not_counted_as_pass_or_restarted(scenario):
    journal = Journal()
    result = simulate(scenario=scenario, journal=journal)
    assert result["status"] == "stopped" and result["settlement"]["home"]
    assert result["settled"] == 1 and result["pending"] is None
    assert simulate(journal=journal)["searches"] == 1


def test_skip_one_request_per_opponent_and_recheck_budget():
    skipped = simulate(scenario="skip")
    assert skipped["status"] == "complete" and skipped["calls"] == skipped["searches"] == 2
    assert skipped["settlement"]["net"]["gold"] == 23000-2*PRICE
    assert skipped["simulated_budget_left"] == "0.00"
    limited = simulate(scenario="skip", journal=Journal(remaining_cny=Decimal("0.05")))
    assert limited["status"] == "stopped" and limited["searches"] == limited["calls"] == 1
    assert "next" not in limited["trace"]
    assert simulate(replace(default_routine(), max_gold=1000))["searches"] == 0


def test_recovery_does_not_resend_and_cooldown():
    recovered = simulate(scenario="popup")
    assert recovered["status"] == "complete" and recovered["panel_calls"] == 1
    assert all(recovered["trace"].count(s) == 1 for s in ("send", "open.tap", "close_notice", "board.back"))
    assert "send" not in simulate(scenario="cooldown")["trace"]


def test_storage_and_target_reached_before_search():
    routine = default_routine()
    task = routine.tasks[-1]
    for goal in (GoalConfig(resource_targets={"gold": 100200}), GoalConfig(full_resources=("gold",))):
        journal = Journal()
        if goal.full_resources:
            journal.balances["gold"] = 1000000
        active = replace(task, goal=goal)
        report = simulate(replace(routine, tasks=(*routine.tasks[:-1], active)), journal=journal)
        assert report["status"] == "complete" and "goal_reached" in report["trace"]
        assert report["calls"] == report["searches"] == 0


def test_concurrent_start_and_unrelated_defense():
    journal = Journal()
    with journal.lock, pytest.raises(FlowError):
        simulate(journal=journal)
    report = simulate(scenario="defense", journal=journal)
    assert report["settlement"]["net"]["gold"] == 23000-PRICE
    assert report["later_defense"]["gold"] == -70


@pytest.mark.parametrize("task_id,target", [("games", None), ("farm", 100000), ("farm", 110000)])
def test_goal_stop_survives_resume(task_id, target):
    routine = default_routine()
    _, request, games, farm = routine.tasks
    first = games if task_id == "games" else replace(farm, goal=GoalConfig(resource_targets={"gold": target}))
    routine = replace(routine, tasks=(replace(first, stop_on_goal=True), request))
    journal = Journal()
    for _ in range(2):
        result = simulate(routine, journal=journal)
        assert result["status"] == "complete" and result["goal_stop"] == task_id
        assert result["searches"] == int(target == 110000)
        assert "request" not in result["trace"]
        if target:
            assert result["goals"]["farm"]["completed"]


@pytest.mark.parametrize("allow,searches,continues", [(False, 2, False), (True, 1, False), (True, 2, True)])
def test_unmet_stock_limit_is_distinct_from_goal_and_never_replays(allow, searches, continues):
    routine = default_routine()
    _, request, _, farm = routine.tasks
    task = replace(farm, goal=GoalConfig(resource_targets={"gold": 500000}),
                   stop_on_goal=True, continue_on_limit=allow)
    routine = replace(routine, tasks=(task, request), max_searches=searches)
    journal = Journal()
    result = simulate(routine, journal=journal)
    assert result["goals"]["farm"] == dict(current={"gold": 123000 - PRICE}, target={"gold": 500000},
                                          completed=False, reason="task_limit_reached")
    assert result["pending"] is None and result["goal_stop"] is None
    assert ("send" in result["trace"]) == continues
    if not continues:
        assert result["reason"] == "task_limit_reached"
    again = simulate(routine, journal=journal)
    assert again["status"] == result["status"] == ("complete" if continues else "stopped")
    assert again.get("reason") == result.get("reason")
    assert again["searches"] == again["settled"] == 1 and "send" not in again["trace"]
