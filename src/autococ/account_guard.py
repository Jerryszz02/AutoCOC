"""Local account binding and verification of receipts from the desktop."""
import hashlib
import json
import re
from pathlib import Path

from .errors import Refused
from .single_round import ROOT

CAMPAIGN_PATH = Path(".autococ") / "hybrid-acceptance-20261225"


REPORTS = Path.home() / CAMPAIGN_PATH


def _campaign_directory():
    if REPORTS != Path.home() / CAMPAIGN_PATH or REPORTS.resolve() != REPORTS:
        raise Refused("验收目录已变更或重定向")
    legacy = ROOT / "reports" / "hybrid-acceptance"
    if legacy.exists() and any(legacy.iterdir()):
        raise Refused("发现旧验收记录，请先核对预算和未决锁")
    return REPORTS


RUN = r"\d{8}-\d{6}-\d{6}-[0-9a-f]{8}"


def read(path):
    if not path.is_file() or path.resolve() != path:
        raise Refused("缺少已核验的主村参考或路径被重定向")
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def account(frame, reference):
    """Compare the local player HUD to the reviewed account. Never return or log its text."""
    from .device_reader import _check_home
    _check_home(reference.read_bytes(), frame.screenshot_path.read_bytes())


def reference_home():
    old = _campaign_directory()
    run = read(old/"first.result.json")["run_id"]
    if not re.fullmatch(RUN, run):
        raise Refused("账号参考记录编号无效")
    with (old/run/"events.jsonl").open("rb") as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "observation" and event["scene"] == "village":
                return old/run/"frames"/Path(event["frame"]).name
    raise Refused("已核验的主村参考缺失")


def verify_ledger(metrics, summary):
    before, after = summary["initial"], summary["final"]
    for name in ("gold", "elixir", "dark_elixir", "gems"):
        change = after[name]-before[name]
        if (any(type(v) is not int or v < 0 for v in (before[name], after[name]))
                or change != summary["net"][name] or change != metrics["inventory_delta"][name]):
            raise Refused("库存变化无法复算")
        if name == "gems":
            if change:
                raise Refused("宝石变化")
            continue
        fee = metrics["search_cost_gold"] if name == "gold" else 0
        received = metrics[f"battle_credited_{name}"]
        overflow = metrics[f"overflow_{name}"]
        settlement = metrics["settlement_observed"]
        loot = settlement["loot"][name]
        bonus = settlement["bonus"][name]
        if (any(type(v) is not int or v < 0 for v in (received, overflow, loot, bonus))
                or change != received-fee or received+overflow != loot+bonus
                or metrics[f"chest_credited_{name}"] != 0
                or overflow and metrics["resource_capacity_evidence"][name]["capacity"] != after[name]):
            raise Refused("战利品、溢出或搜敌费用不符")
