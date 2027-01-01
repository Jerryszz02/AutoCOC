"""Account-local reservations and opt-in, verified maintenance checkpoints."""
from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import re
from threading import Lock
import time

from .deepseek_client import RESERVE_CNY
from .errors import FlowError
from .task_plans import digest, save_json

TOTAL = Decimal("20")


class BalanceUnavailable(FlowError):
    """A transient failure of the read-only provider check, before any reservation."""


def balance(key_env):
    """Read only the existing service's CNY balance. Never log the response or credentials."""
    key = os.environ.get(key_env, "")
    if key_env != "DEEPSEEK_API_KEY" or not re.fullmatch(r"[!-~]{1,512}", key):
        raise FlowError("DeepSeek 未配置，禁止外发")
    connection = http.client.HTTPSConnection("api.deepseek.com", timeout=6)
    try:
        connection.request("GET", "/user/balance", headers={"Authorization": "Bearer " + key})
        response = connection.getresponse()
        if response.status in (408, 429) or 500 <= response.status < 600:
            raise BalanceUnavailable("DeepSeek 余额服务暂时不可用")
        if response.status != 200:
            raise ValueError()
        data = json.loads(response.read(8192))
        money, = [Decimal(row["total_balance"]) for row in data["balance_infos"] if row["currency"] == "CNY"]
        if data["is_available"] is not True or not money.is_finite() or money < RESERVE_CNY:
            raise ValueError()
        return money
    except (OSError, http.client.HTTPException, BalanceUnavailable):
        raise BalanceUnavailable("DeepSeek 余额查询暂时失败，未发送模型请求") from None
    except Exception:
        raise FlowError("DeepSeek 可用余额不足或无法核实，未启动任务") from None
    finally:
        connection.close()


class OfflineAllowance:
    """Fail closed if an executor unexpectedly asks to send data in a local-only run."""
    @staticmethod
    def check():
        raise FlowError("本次未启用 DeepSeek，禁止外发")

    def reserve(self, kind):
        self.check()


class Allowance:
    """No recycling, even if preparation or network failed. Access under the device lock."""
    def __init__(self, folder, run, ai, available):
        self.folder, self.run = folder, run
        self.limit = min(available, Decimal(str(ai.max_cost_cny)), RESERVE_CNY * ai.max_requests)
        self.mutex = Lock()
        self.spent = self.used = Decimal(0)
        self.entries = []
        folder.mkdir(parents=True, exist_ok=True)
        for i, file in enumerate(sorted(folder.glob("*.hold.json")), 1):
            row = json.loads(file.read_bytes())
            if (file.name != f"{i:05}.hold.json" or row["amount"] != str(RESERVE_CNY)
                    or row["number"] != i or Decimal(row["total"]) != self.spent + RESERVE_CNY):
                raise FlowError("DeepSeek 预占记录不连续")
            self.spent += RESERVE_CNY
        self.check()

    def check(self):
        if self.spent + RESERVE_CNY > TOTAL or self.used + RESERVE_CNY > self.limit:
            raise FlowError("DeepSeek 本次或累计可用额度不足")

    def reserve(self, kind):
        with self.mutex:
            self.check()
            number = int(self.spent / RESERVE_CNY) + 1
            row = dict(number=number, run=self.run, kind=kind, amount=str(RESERVE_CNY),
                       total=str(self.spent + RESERVE_CNY), time=time.time())
            save_json(self.folder / f"{number:05}.hold.json", row, exclusive=True)
            self.spent += RESERVE_CNY
            self.used += RESERVE_CNY
            self.entries.append(row)
            return number


def search_ledger(stats):
    """Keep reservations distinct from taps and balance-confirmed search fees.

    A paid search can fail before the scout becomes a candidate. Its task metrics
    then have no confirmed price. The original input journal still owns that fee.
    """
    from collections import Counter, defaultdict
    from .single_round import PRICE

    searches, calls = {}, defaultdict(list)
    duplicates = set()
    if stats.events_path:
        with Path(stats.events_path).open("rb") as stream:
            for line in stream:
                if not any(k in line for k in (b'"search_reserved"', b'"input_prepared"',
                                                 b'"input_returned"', b'"input_unknown"')):
                    continue
                row = json.loads(line)
                if row["run"] != stats.run_id:
                    continue
                key = row["battle_id"], row["frame_number"]
                if row["kind"] == "search_reserved":
                    if row["cost"] != PRICE or not key[0] or type(key[1]) is not int:
                        raise ValueError("无效的搜敌预留")
                    if key in searches:
                        duplicates.add(key)
                    else:
                        searches[key] = dict(battle_id=key[0], frame=key[1], input_id=None,
                                             cost=PRICE, acknowledged=False, settled=False)
                elif key in searches and row["kind"] in ("input_prepared", "input_returned", "input_unknown"):
                    calls[key].append(row)
    for key, entry in searches.items():
        if key in duplicates or len(calls[key]) != 2:
            continue
        a, b = calls[key]
        if (a["kind"] == "input_prepared" and b["kind"] == "input_returned"
                and a["operation"] == b["operation"] == "tap" and b["simulated"] is False
                and type(a["input_id"]) is int and a["input_id"] > 0 and a["point"]
                and all(a[k] == b[k] for k in ("input_id", "point", "display"))):
            entry.update(input_id=b["input_id"], acknowledged=True)
    entries = list(searches.values())
    ids = Counter(e["input_id"] for e in entries)
    for e in entries:
        if ids[e["input_id"]] > 1:
            e["acknowledged"] = False
    for task in stats.task_results:
        m = task.metrics
        returned_without_attack = task.status == "limited" and task.reason in (
            "model_undecided", "search_limit_reached_without_target")
        settled_failure = task.status == "failed" and m.get("interruption_reconciled") is True
        if ((task.status != "succeeded" and not returned_without_attack and not settled_failure)
                or m.get("receipt_kind") != "battle"
                or not m.get("inventory_reconciled") or not m.get("returned_home")):
            continue
        paid = [e for e in entries if e["battle_id"] == m["battle_id"]]
        if (paid and len(paid) == m.get("search_count") and all(e["acknowledged"] for e in paid)
                and len(paid) * PRICE == m.get("search_cost_gold") == m.get("confirmed_search_cost_gold")):
            for entry in paid:
                entry["settled"] = True
    settled = sum(e["cost"] for e in entries if e["settled"])
    reserved = len(entries) * PRICE
    return dict(entries=entries, reserved_gold=reserved, settled_gold=settled, review_gold=reserved-settled)


def cost_summary(receipt):
    ledger = receipt.get("search_ledger")
    if ledger is None:
        return ""
    if "error" in ledger:
        return "搜敌流水不完整，请复核原始记录"
    previous = sum(p["gold"] for p in receipt.get("previous", ()))
    amount = previous + ledger["reserved_gold"]
    held = sum((Decimal(r["amount"]) for r in receipt.get("holds", ())), Decimal(0))
    if not amount and not held:
        return ""
    text = f"搜敌预留 {amount:,} 金币，已核账 {previous+ledger['settled_gold']:,}"
    if ledger["review_gold"]:
        text += f"，待核对 {ledger['review_gold']:,}"
    if held:
        text += f"  ·  DeepSeek 预占 {held:.2f} 元"
    return text


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


class Checkpoint:
    """Pause after a confirmed prefix, never replay a started or consumed step."""
    def __init__(self, folder, key, prefix):
        self.folder, self.key, self.prefix = folder, key, list(prefix)
        self.path = folder / "desktop-resume.json"

    def write(self, state, **extra):
        row = dict(version=1, key=self.key, prefix=self.prefix, state=state, **extra)
        save_json(self.path, dict(row, digest=digest(row)), exclusive=state == "started")

    def complete(self, report, seconds):
        payload = json.loads(report.read_bytes())
        run = payload["run_id"]
        events = self.folder / run / "events.jsonl"
        receipts = payload["task_results"]
        if (payload["mode"] != "live" or payload["failures"] or payload["battles_completed"]
                or [r["task"] for r in receipts] != ["launch", *self.prefix]
                or any(r["status"] not in ("skipped", "succeeded") for r in receipts)
                or receipts[0]["status"] != "succeeded"
                or payload["stop_reason"] != "daily task queue finished"):
            raise FlowError("前段未完整核验，禁止自动续办")
        summary = payload["provenance"]["single_round"]
        if summary["net"]["gems"] != 0 or not summary["final"]:
            raise FlowError("前段余额未核实")
        paths = [Path(p) for r in receipts for p in r["evidence"]]
        self.write("ready", run=run, report=file_hash(report), events=file_hash(events),
                   frames={str(p): file_hash(p) for p in paths}, final=summary["final"], seconds=seconds)

    def resume(self):
        row = json.loads(self.path.read_bytes())
        stamp = row.pop("digest")
        if (stamp != digest(row) or row["version"] != 1 or row["key"] != self.key
                or row["prefix"] != self.prefix or row["state"] != "ready"):
            raise FlowError("账号、方案、版本或续办状态不一致，请复核")
        run = row["run"]
        if (not re.fullmatch(r"[a-z0-9-]+", run)
                or file_hash(self.folder / f"run-{run}.json") != row["report"]
                or file_hash(self.folder / run / "events.jsonl") != row["events"]
                or not row["frames"] or any(file_hash(Path(p)) != h for p, h in row["frames"].items())):
            raise FlowError("续办证据缺失或已变化")
        return row

    def archive(self, run):
        self.path.rename(self.folder / f"resumed-{run}.json")
