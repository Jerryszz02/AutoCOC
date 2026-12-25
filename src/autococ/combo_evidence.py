"""Read-only replay of one stage 1.5 run. No ADB, game or screenshot upload."""
from __future__ import annotations

import json
from pathlib import Path

from .combo import ComboProgress, SUCCESS
from .errors import FlowError
from .single_round import PRICE


def _events(path):
    # Ignore OCR payloads after parsing each line. Never mix runs or trust a path
    # supplied by a report to read another run's log.
    with path.open(encoding="utf8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] in {"session_connected", "combo_start", "single_checkpoint",
                                  "search_reserved", "task_result", "battle_round_verified"}:
                yield event


def audit_combo_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf8"))
    run_id = report.get("run_id")
    if (not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id
            or run_id in {".", ".."} or (path.parent / run_id).resolve().parent != path.parent.resolve()):
        raise ValueError("Invalid run ID")
    directory = path.parent / run_id
    progress = ComboProgress(directory)
    errors = []
    checks = {}
    if report.get("mode") != "live" or report.get("profile") != "daily":
        errors.append("需要实机日常报告")
    else:
        try:
            _reconcile(report, directory, progress, checks)
        except (OSError, FlowError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            errors.append(str(exc))
    return {"scope": "custom_daily_1.5", "formal_acceptance": False, "run_id": run_id,
            "status": "PASS" if checks and all(checks.values()) and not errors else "INCOMPLETE",
            "checks": checks, "errors": errors, "progress": progress.summary(),
            "stop_reason": report.get("stop_reason"), "report_elapsed_sec": report.get("elapsed_sec")}


def _reconcile(report, directory, progress, checks):
    events = list(_events(directory / "events.jsonl"))
    rows = report["task_results"]
    provenance = report["provenance"]
    starts = [e for e in events if e["kind"] == "combo_start"]
    connected = [e for e in events if e["kind"] == "session_connected"]
    recorded = [e for e in events if e["kind"] == "task_result"]
    if len(connected) != 1 or len(rows) != len(recorded):
        raise ValueError("会话或任务记录不完整")
    searches = [e for e in events if e["kind"] == "search_reserved"]
    checks["one_combo_run"] = (
        len(starts) == 1 and starts[0]["run_id"] == report["run_id"]
        and bool(starts[0]["source"]) and starts[0]["source"] == provenance["source_fingerprint_sha256"]
        and bool(starts[0]["config"]) and starts[0]["config"] == provenance["effective_config_sha256"]
        and not provenance.get("errors") and provenance["tasks"] == ["launch", "collect", "request", "resources"])
    # Old reports are useful diagnostics but cannot retroactively pass this mode.
    origin = starts[0]["time"] if starts else connected[0]["time"]
    expected = ["launch"]
    for row, event in zip(rows, recorded):
        if any(row[k] != event[k] for k in ("task", "status", "reason", "evidence", "metrics")):
            raise ValueError("报告与本次事件不一致")
        metrics = row["metrics"]
        kind = metrics.get("receipt_kind")
        if starts and row["status"] in {"succeeded", "skipped"}:
            if not row["evidence"]:
                raise ValueError("已确认的任务缺少截图")
            if kind not in {"battle", "collect", "request"}:
                for frame in row["evidence"]:
                    progress.frame(frame)
        if kind not in {"battle", "collect", "request"} or row["status"] not in {"succeeded", "skipped"}:
            continue
        elapsed = event["time"] - origin
        if starts:
            if (metrics.get("pending_clear") is not True
                    or abs(metrics["combo_elapsed_sec"] - elapsed) > 2):
                raise ValueError("操作未确认或计时与现场记录冲突")
            elapsed = metrics["combo_elapsed_sec"]
        progress.add(row["status"], row["reason"], metrics, row["evidence"], elapsed)
        expected.append(kind)
    checked = [e for e in events if e["kind"] == "single_checkpoint" and e["state"] == "confirmed"]
    summary = provenance.get("single_round", {})
    gems = summary.get("initial", {}).get("gems")
    checks["confirmed_home_and_gems"] = (
        type(gems) is int and [e["task"] for e in checked] == expected == summary.get("completed")
        and all(e["balances"]["gems"] == gems for e in checked)
        and checked[-1]["balances"] == summary.get("final") and summary.get("net", {}).get("gems") == 0)
    checks["search_budget"] = (len(searches) == progress.searches
                               and all(e["cost"] == PRICE for e in searches))
    checks["verified_battles"] = (
        report["battles_completed"] == len(progress.battles)
        == sum(e["kind"] == "battle_round_verified" for e in events)
        and report["battles_won"] == progress.wins)
    checks["thresholds"] = progress.ready and progress.elapsed <= report["elapsed_sec"]
    checks["normal_stop"] = (
        bool(rows) and rows[0]["task"] == "launch" and rows[-1]["reason"] == report["stop_reason"] == SUCCESS
        and report["goals_completed"] == 1
        and rows[-1]["metrics"] == {"receipt_kind": "combo_goal", **progress.summary()}
        and provenance.get("combo") == progress.summary()
        and not any(report[k] for k in ("failures", "limited", "cancelled", "not_supported", "simulated"))
        and all(row["status"] == "succeeded" or row["status"] == "skipped"
                and row["metrics"].get("receipt_kind") in {"collect", "request"} for row in rows))
