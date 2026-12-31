from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Barrier

import pytest

from autococ.agent.goals import begin, confirm, finish, initial, pick
from autococ.agent.store import BudgetError, Store, Wallet
from autococ.errors import FlowError


@pytest.fixture
def db(tmp_path):
    return Store(tmp_path / "state.sqlite3", development=True, initialize=True)


def start(db, **plan):
    t = db.create(initial())
    confirm(db, t, 0, "start", plan)
    with db.change(t) as s:
        s.update(started=0, status="running", inventory=dict(gold=9000), capacities=dict(gold=10000))
    return t


def test_append_during_battle_and_replace(db):
    t = start(db, full=["gold"], interval=900, before=["collect"])
    with db.change(t) as s:
        s.update(count=2, due=900, queue=[])
        token = begin(s, "regular")
        s["action"]["deployed"] = True
    confirm(db, t, 1, "more", {"battles": 5}, "append")
    s = db.load(t)
    assert s["plan"]["battles"] == 8 and s["plan"]["full"] == ["gold"]
    for version, msg in ((2, "more"), (1, "late")):
        with pytest.raises(FlowError):
            confirm(db, t, version, msg, {"battles": 5}, "append")
    with db.change(t) as s:
        finish(s, token, dict(ended=True, victory=False))
        assert s["count"] == 3 and s["wins"] == 0
        with pytest.raises(FlowError):
            finish(s, token, dict(ended=True))
        s.update(count=8, inventory=dict(gold=9000))
        assert pick(s, 100) == "regular"
    confirm(db, t, 2, "instead", dict(battles=5), "replace")
    s = db.load(t)
    assert pick(s, 100) == "done" and s["due"] == 900 and not s["plan"]["full"]


def test_maintenance_rechecks_and_missing_inventory(db):
    t = start(db, full=["gold"], interval=10, before=["collect"])
    s = db.load(t)
    assert pick(s, 0) == "collect"
    finish(s, begin(s, "collect"), {})
    assert pick(s, 2) == "observe"
    s["inventory"] = dict(gold=9999)
    assert pick(s, 150) == "collect"
    finish(s, begin(s, "collect"), {})
    s["inventory"] = dict(gold=10000)
    assert pick(s, 151) == "done" and s["maintenance"] == 1


def test_previews_do_not_count_and_followup(db):
    t = start(db, full=["gold"], battles=1, after=2, ore=True, close=True)
    s = db.load(t)
    finish(s, begin(s, "regular"), dict(ended=True, deployed=False))
    assert s["count"] == 0
    for i in range(2):
        s["inventory"] = dict(gold=10000)
        assert pick(s, 100) == "regular"
        finish(s, begin(s, "regular"), dict(ended=True, deployed=True))
    for name in ("ore_inventory", "close", "done"):
        s["inventory"] = dict(gold=9000)
        assert pick(s, 120) == name
        if name != "done":
            finish(s, begin(s, name), {})


def test_atomic_wallet(db):
    t = db.create(initial(), "0.04")
    barrier = Barrier(4)

    def spend(_):
        wallet = Wallet(Store(db.path, development=True), t, available=lambda _: Decimal(80))
        barrier.wait()
        try:
            return wallet.reserve("battle")
        except BudgetError:
            return None

    with ThreadPoolExecutor(4) as pool:
        key, = filter(None, pool.map(spend, range(4)))
    assert db.bill(t)["pending"] == .039968
    w = Wallet(db, t, available=lambda _: 80)
    with pytest.raises(BudgetError):
        w.reserve("plan")
    w.settle(key, dict(prompt_tokens=-1, completion_tokens=0))
    assert db.bill(t)["pending"] > 0
    w.settle(key, dict(prompt_tokens=100, completion_tokens=20))
    w.settle(key, dict(prompt_tokens=1, completion_tokens=0))
    assert db.bill()["cost"] == .00036
    with pytest.raises(BudgetError):
        w.reserve("plan", request_id=key)
    db.adjust(t, None, 0)
    w.reserve("recovery")
    assert db.bill(t)["limit"] is None and db.bill()["limit"] == 50


def test_total_applies_to_unlimited_and_restart(db):
    t = db.create(initial(), None)
    with db.transaction() as conn:
        conn.execute("INSERT INTO charges VALUES('x','older','battle',0,49999999,NULL,NULL,NULL)")
    with pytest.raises(BudgetError):
        Wallet(Store(db.path, development=True), t, available=lambda _: 100).reserve("plan")
    with pytest.raises(FlowError):
        Store(db.path)
    with pytest.raises(FileExistsError):
        Store(db.path, development=True, initialize=True)

