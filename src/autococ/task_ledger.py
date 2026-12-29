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


def balance(key_env):
    """Read only the existing service's CNY balance. Never log the response or credentials."""
    key = os.environ.get(key_env, "")
    if key_env != "DEEPSEEK_API_KEY" or not re.fullmatch(r"[!-~]{1,512}", key):
        raise FlowError("DeepSeek 未配置，禁止外发")
    connection = http.client.HTTPSConnection("api.deepseek.com", timeout=6)
    try:
        connection.request("GET", "/user/balance", headers={"Authorization": "Bearer " + key})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError()
        data = json.loads(response.read(8192))
        money, = [Decimal(row["total_balance"]) for row in data["balance_infos"] if row["currency"] == "CNY"]
        if data["is_available"] is not True or not money.is_finite() or money < RESERVE_CNY:
            raise ValueError()
        return money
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
