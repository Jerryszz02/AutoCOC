"""Retain paid attempts even if scouting fails before a candidate is accepted."""
from types import SimpleNamespace as NS
import json

import pytest

from autococ.task_ledger import search_ledger


def sample(battle, frame, number):
    common = dict(battle_id=battle, frame_number=frame, run="run")
    click = dict(**common, operation="tap", input_id=number, point=[20, 22], display=2)
    return [dict(**common, kind="search_reserved", cost=1800),
            dict(**click, kind="input_prepared"),
            dict(**click, kind="input_returned", simulated=False)]


def bill(tmp_path, events, *receipts):
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf8")
    return search_ledger(NS(run_id="run", events_path=path, task_results=list(receipts)))


def result(battle, n=1):
    return NS(status="succeeded", metrics=dict(receipt_kind="battle", battle_id=battle,
              search_cost_gold=1800*n, confirmed_search_cost_gold=1800*n, search_count=n,
              inventory_reconciled=True, returned_home=True))


def test_paid_scout_failure_remains_unsettled(tmp_path):
    raw = sample("first", 14, 3)
    failure = NS(status="failed", metrics=dict(receipt_kind="battle", battle_id="first",
                 search_cost_gold=None, search_count=0, inventory_reconciled=False))
    saved = bill(tmp_path, raw, failure)
    assert saved == bill(tmp_path, raw, failure)
    assert saved["reserved_gold"] == saved["review_gold"] == 1800 and saved["settled_gold"] == 0
    assert saved["entries"] == [dict(battle_id="first", frame=14, input_id=3, acknowledged=True,
                                     cost=1800, settled=False)]


def test_two_searches_one_opponent_replaced_and_second_battle(tmp_path):
    raw = sample("first", 14, 3) + sample("first", 19, 4) + sample("second", 53, 18)
    saved = bill(tmp_path, raw, result("first", 2), result("second"))
    assert [e["input_id"] for e in saved["entries"]] == [3, 4, 18]
    assert saved["reserved_gold"] == saved["settled_gold"] == 5400 and not saved["review_gold"]


@pytest.mark.parametrize("fault", ["missing", "unknown", "duplicate", "other_run", "other_point",
                                   "simulated", "wrong_total", "different_battle", "reversed"])
def test_ambiguous_receipts_are_not_charged_twice_or_settled(tmp_path, fault):
    raw = sample("first", 14, 3)
    if fault == "missing":
        raw.pop()
    elif fault == "unknown":
        raw[-1]["kind"] = "input_unknown"
    elif fault == "duplicate":
        raw += raw
    elif fault == "other_run":
        raw[-1]["run"] = "other"
    elif fault == "other_point":
        raw[-1]["point"] = [22, 20]
    elif fault == "simulated":
        raw[-1]["simulated"] = True
    elif fault == "different_battle":
        raw[-1]["battle_id"] = "other"
    elif fault == "reversed":
        raw[1:] = raw[1:][::-1]
    receipt = result("first", 2 if fault == "wrong_total" else 1)
    saved = bill(tmp_path, raw, receipt)
    assert saved["reserved_gold"] == saved["review_gold"] == 1800
    assert not saved["settled_gold"] and not saved["entries"][0]["settled"]


def test_cost_summary_includes_pending_and_verified_segments(tmp_path):
    from autococ.task_ledger import cost_summary

    receipt = dict(search_ledger=bill(tmp_path, sample("last", 13, 3)),
                   holds=[dict(amount="0.05")], previous=[dict(gold=1800)])
    assert cost_summary(receipt) == "搜敌预留 3,600 金币，已核账 1,800，待核对 1,800  ·  DeepSeek 预占 0.05 元"
    assert cost_summary({}) == ""
    assert cost_summary(dict(search_ledger=bill(tmp_path, []))) == ""
    assert "复核" in cost_summary(dict(search_ledger={"error": "incomplete_input_journal"}))


def test_copied_input_id_is_not_evidence_for_a_second_charge(tmp_path):
    events = sample("a", 14, 2) + sample("b", 44, 2)
    saved = bill(tmp_path, events, result("a"), result("b"))
    assert saved["settled_gold"] == 0 and saved["review_gold"] == 3600
    assert not any(e["acknowledged"] for e in saved["entries"])


def test_unplayed_scout_requires_confirmed_home_and_search_delta(tmp_path):
    receipt = result("first")
    receipt.status, receipt.reason = "limited", "model_undecided"
    raw = sample("first", 14, 3)
    assert bill(tmp_path, raw, receipt)["settled_gold"] == 1800
    receipt.metrics["inventory_reconciled"] = False
    assert bill(tmp_path, raw, receipt)["review_gold"] == 1800


def test_partial_deployment_can_settle_the_fee_without_counting_as_success(tmp_path):
    from autococ.single_round import _settled_interruption
    from autococ.desktop import stop_summary
    before, after = {"gold": 5000, "gems": 10}, {"gold": 7400, "gems": 10}
    session = NS(live_timeline=True, _uncertain_input=False, pending=NS(action="battle"),
                 config=NS(battle=NS(max_searches=1)))
    receipt = result("first")
    receipt.status, receipt.reason = "failed", "Timeline expired at 5"
    receipt.metrics.update(deployment=dict(strategy="timeline-1", completed=False),
                           deployment_error=receipt.reason, rounds_completed=1,
                           resources_before=before, resources_after=after)
    raw = sample("first", 14, 3)
    assert bill(tmp_path, raw, receipt)["review_gold"] == 1800
    assert not _settled_interruption(session, receipt, before, after, 2)
    assert not _settled_interruption(session, receipt, before, dict(after, gold=10), 1)
    session._uncertain_input = True
    assert not _settled_interruption(session, receipt, before, after, 1)
    session._uncertain_input = False
    assert _settled_interruption(session, receipt, before, after, 1)
    receipt.metrics["interruption_reconciled"] = True
    assert bill(tmp_path, raw, receipt)["settled_gold"] == 1800
    assert "已回村并核账，未计为完成" in stop_summary(dict(task_results=[vars(receipt)]))
    assert receipt.status == "failed"
