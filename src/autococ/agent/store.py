"""Durable task journal and shared DeepSeek spending limits. Money is integer µCNY."""
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from ..errors import FlowError
from ..task_ledger import BalanceUnavailable, balance

MICRO = 1_000_000
DEVELOPMENT_LIMIT = 50 * MICRO
# Peak uncached Flash prices. Include the full maximum completion even on a timeout.
OUTPUT = {"battle": 900, "activity": 2048, "recovery": 100, "plan": 512, "diagnose": 128}
INPUT = 16384


class BudgetError(FlowError):
    pass


def money(value):
    if value is None:
        return None
    try:
        n = Decimal(str(value)) * MICRO
        if not n.is_finite() or not 0 <= n <= 10**12 or n != int(n):
            raise ValueError
        return int(n)
    except (ValueError, InvalidOperation):
        raise ValueError("预算须为非负金额，最多六位小数") from None


def maximum(kind):
    return INPUT * 2 + OUTPUT[kind] * 8


class Store:
    def __init__(self, path, *, development=False, initialize=False):
        self.path = Path(path).resolve()
        self.development = development
        if initialize:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch(exist_ok=False)
            with self.transaction() as db:
                db.execute("CREATE TABLE policy(cap INTEGER)")
                db.execute("INSERT INTO policy VALUES (?)", (DEVELOPMENT_LIMIT if development else None,))
                db.execute("CREATE TABLE tasks(id TEXT PRIMARY KEY, budget INTEGER, state TEXT)")
                db.execute("""CREATE TABLE charges(id TEXT PRIMARY KEY, task TEXT, kind TEXT, stamp REAL,
                              hold INTEGER, prompt INTEGER, completion INTEGER, cost INTEGER)""")
                db.execute("CREATE TABLE events(task TEXT, stamp REAL, detail TEXT)")
                db.execute("CREATE TABLE messages(task TEXT, id TEXT, PRIMARY KEY(task,id))")
        with self.transaction() as db:
            if db.execute("SELECT * FROM policy").fetchall() != [(DEVELOPMENT_LIMIT if development else None,)]:
                raise FlowError("费用库类型不匹配")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=10)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def create(self, state, budget="1"):
        task = uuid4().hex
        with self.transaction() as db:
            db.execute("INSERT INTO tasks VALUES(?,?,?)", (task, money(budget), json.dumps(state)))
        return task

    def load(self, task):
        with self.transaction() as db:
            return self.read(db, task)

    @staticmethod
    def read(db, task):
        row = db.execute("SELECT state FROM tasks WHERE id=?", (task,)).fetchone()
        if not row:
            raise FlowError("任务不存在")
        return json.loads(row[0])

    @contextmanager
    def change(self, task, *, version=None, message=None, budget=...):
        with self.transaction() as db:
            s = self.read(db, task)
            if message:
                try:
                    db.execute("INSERT INTO messages VALUES(?,?)", (task, message))
                except sqlite3.IntegrityError:
                    raise FlowError("消息已处理") from None
            if version is not None and version != s["version"]:
                raise FlowError("计划已更新，请重新预览")
            if budget is not ...:
                limit = money(budget)
                spent, held, _ = self.totals(db, task)
                if limit is not None and limit < spent + held:
                    raise BudgetError("预算低于已用和待确认金额")
                db.execute("UPDATE tasks SET budget=? WHERE id=?", (limit, task))
            yield s
            db.execute("UPDATE tasks SET state=? WHERE id=?", (json.dumps(s), task))

    def log(self, task, **detail):
        with self.transaction() as db:
            db.execute("INSERT INTO events VALUES(?,?,?)", (task, time.time(), json.dumps(detail, ensure_ascii=False)))

    def recent(self, task, count=80):
        with self.transaction() as db:
            rows = db.execute("SELECT stamp,detail FROM events WHERE task=? ORDER BY rowid DESC LIMIT ?",
                              (task, count)).fetchall()
            return [dict(at=stamp, **json.loads(detail)) for stamp, detail in rows]

    @staticmethod
    def totals(db, task=None):
        query = """SELECT COALESCE(SUM(cost),0), COALESCE(SUM(CASE WHEN cost IS NULL THEN hold END),0),
                   COUNT(*) FROM charges"""
        if task is None:
            return db.execute(query).fetchone()
        return db.execute(query + " WHERE task=?", (task,)).fetchone()

    def bill(self, task=None):
        with self.transaction() as db:
            limit, = (db.execute("SELECT budget FROM tasks WHERE id=?", (task,)).fetchone() if task
                      else db.execute("SELECT cap FROM policy").fetchone())
            cost, pending, count = self.totals(db, task)
            return dict(limit=None if limit is None else limit/MICRO, cost=cost/MICRO,
                        pending=pending/MICRO, calls=count)

    def adjust(self, task, budget, version):
        limit = money(budget)
        with self.transaction() as db:
            s = self.read(db, task)
            if version != s["version"] or s.get("status") in ("stopped", "done"):
                raise FlowError("任务版本或状态已变化")
            spent, held, _ = self.totals(db, task)
            if limit is not None and limit < spent + held:
                raise BudgetError("新预算低于已用和待确认金额")
            s["version"] += 1
            db.execute("UPDATE tasks SET budget=?,state=? WHERE id=?", (limit, json.dumps(s), task))


class Wallet:
    """Shared by planning, battle, activity and recovery, including concurrent processes."""
    def __init__(self, store, task, *, available=balance):
        self.store, self.task, self.available = store, task, available

    def _check(self, db, kind):
        limit, = db.execute("SELECT budget FROM tasks WHERE id=?", (self.task,)).fetchone()
        cap, = db.execute("SELECT cap FROM policy").fetchone()
        if self.store.development and cap != DEVELOPMENT_LIMIT:
            raise BudgetError("开发限额异常")
        for task, amount, label in [(self.task, limit, "本次任务"), (None, cap, "开发总额")]:
            spent, pending, _ = self.store.totals(db, task)
            if amount is not None and spent + pending + maximum(kind) > amount:
                raise BudgetError(label + "剩余额度不足")
        if self.store.read(db, self.task).get("status") in ("stopped", "done"):
            raise FlowError("任务已结束")

    def check(self, kind="battle"):
        with self.store.transaction() as db:
            self._check(db, kind)

    def preflight(self, kind="battle"):
        self.check(kind)
        try:
            available = money(self.available("DEEPSEEK_API_KEY"))
        except BalanceUnavailable:
            raise
        except Exception:
            raise BudgetError("无法确认服务商可用余额") from None
        if available is None or available < maximum(kind):
            raise BudgetError("服务商可用余额不足")
        return available

    def reserve(self, kind, *, request_id=None):
        available = self.preflight(kind)
        key = request_id or uuid4().hex
        with self.store.transaction() as db:
            self._check(db, kind)
            if available is None or available < maximum(kind) + self.store.totals(db)[1]:
                raise BudgetError("服务商可用余额不足")
            try:
                db.execute("INSERT INTO charges VALUES(?,?,?,?,?,NULL,NULL,NULL)",
                           (key, self.task, kind, time.time(), maximum(kind)))
            except sqlite3.IntegrityError:
                raise BudgetError("禁止重发已预占请求") from None
        return key

    def settle(self, key, usage):
        if not isinstance(usage, dict):
            return
        p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
        with self.store.transaction() as db:
            kind, = db.execute("SELECT kind FROM charges WHERE id=? AND task=?", (key, self.task)).fetchone()
            if type(p) is int and 0 < p <= INPUT and type(c) is int and 0 <= c <= OUTPUT[kind]:
                db.execute("UPDATE charges SET prompt=?,completion=?,cost=? WHERE id=? AND cost IS NULL",
                           (p, c, 2*p + 8*c, key))
