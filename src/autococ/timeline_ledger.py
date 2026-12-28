"""Reconcile interrupted post-battle returns. No device access or input."""
import json
from pathlib import Path

from .battle_timeline import require
from .hybrid_samples_capture import _check_home
from .queue_lock import run_lock
from .scene import SceneSnapshot
from .single_round import PRICE, PendingAction, inventory
from .tool_campaign import directory, read, digest, reference_home, prior, verify_ledger


def inputs(rows):
    pending = None
    returned = {}
    paid = []
    for row in rows:
        kind = row["kind"]
        if kind == "input_prepared":
            require(not pending and row["input_id"]==len(returned)+1, "Ambiguous input sequence")
            pending = row
        elif kind == "input_returned":
            require(pending and row["simulated"] is False and all(row[key]==pending[key] for key in
                    ("operation","input_id","point","display","frame_number","battle_id")), "Unmatched input")
            returned[row["input_id"]] = row
            pending = None
        elif kind == "search_reserved":
            require(row["cost"]==PRICE and row["total"]==PRICE*(len(paid)+1), "Invalid search reservation")
            paid.append(row)
        elif kind=="input_unknown":
            raise ValueError("Input result unknown")
    require(not pending and 1<=len(paid)<=2, "Incomplete input or payment")
    for reservation in paid:
        matches = [r for r in returned.values() if r["operation"]=="tap" and
                   r["frame_number"]==reservation["frame_number"] and r["battle_id"]==reservation["battle_id"]]
        require(len(matches)==1 and matches[0]["monotonic"]>reservation["monotonic"],"Missing paid tap")
    return returned, len(paid)


def _balances(rows, report, searches):
    task, = [t for t in report["task_results"] if t["metrics"].get("receipt_kind") == "battle"]
    m = task["metrics"]
    first = next(r["balances"] for r in rows if r["kind"] == "single_checkpoint"
                 and r.get("task") == "launch" and r["state"] == "confirmed")
    require(m["search_cost_gold"] == searches * PRICE and m["search_count"] == searches
            and m["resources_before"] == first and m["returned_home"] is True
            and not m.get("settlement_validation_error"), "Incomplete payment or return")
    if m.get("inventory_reconciled") is True and m.get("rounds_completed") == 1:
        final = m["resources_after"]
        verify_ledger(m, dict(initial=first, final=final, net={k:v-first[k] for k,v in final.items()}))
        stable = [i for i, row in enumerate(rows) if row.get("scene") == "settlement"
                  and row["kind"] == "observation"]
        require(len(stable) >= 2, "Missing stable settlement")
        last = stable[-1]
    else:
        require(not (m.get("deployment") or {}).get("attempted_placements")
                and not any(r.get("operation") == "frozen_tap" or r.get("scene") in ("settlement", "battle")
                            for r in rows) and not m.get("settlement_observed"), "Unreconciled deployment")
        last = max(i for i, r in enumerate(rows) if r["kind"] == "input_returned")
        require(rows[last]["operation"] == "tap"
                and any(r["kind"] == "observation" and r.get("scene") == "enemy_village"
                        for r in rows[:last]), "No scout exit")
        final = dict(first, gold=first["gold"] - searches * PRICE)
    require(final == report["provenance"]["single_round"]["final"]
            and final["gems"] == first["gems"], "Unexplained final balance")
    return first, final, last


def reconcile(output: Path, mark: str, *, stage: str):
    """Accept only a recorded stable settlement followed by two matched Home frames."""
    require(len(mark)==3 and mark.isascii() and mark.isdigit(),"Invalid attempt")
    with run_lock():
        root = directory().parent
        journal = root/"timeline-1"
        result = read(journal/(mark+".result.json"))
        require(result["stage"] == stage and result == read(output/(mark+"-summary.json")),
                "Attempt does not match this stage and report")
        run = result["run"]
        report = read(output/("run-"+run+".json"))
        marker = PendingAction(root/"single-pending.json",run)
        marker.action = "battle"
        marker._check_owner("battle")
        require(not result["passed"] and not result["settled"] and report["mode"]=="live"
                and run==report["run_id"] and not (directory()/"active.lock").exists(),"Unexpected ownership")
        event_path = output/run/"events.jsonl"
        rows = [json.loads(line) for line in event_path.read_bytes().splitlines()]
        require(all(r["run"]==run for r in rows),"Mixed runs")
        _, searches = inputs(rows)
        first, final, last = _balances(rows, report, searches)
        views = [r for r in rows[last+1:] if r["kind"] == "observation"]
        ref = reference_home().read_bytes()
        homes = []
        for row in views:
            if row["scene"]!="village" or row["observations"].get("repeated_pixels"):
                continue
            path = Path(row["frame"])
            require(path.parent==output/run/"frames","Unexpected home frame")
            _check_home(ref,path.read_bytes())
            frame = SceneSnapshot("village",row["confidence"],path,row["observations"])
            if inventory(frame)==final:
                homes.append(digest(path))
            else:
                homes.clear()
        require(len(set(homes))>=2,"Missing independent final balance")
        receipt = dict(run=run,events=digest(event_path),initial=first,final=final,searches=searches,
                       fee=searches*PRICE,home=homes[-2:],passed=False,net={k:v-first[k] for k,v in final.items()})
        require(len(set(receipt["home"]))==2,"Repeated final capture")
        for path in (journal/(mark+".reconciled.json"),output/run/"reconciled.json"):
            if path.exists():
                require(read(path)==receipt,"Reconciliation mismatch")
            else:
                prior._save(path,receipt)
        marker.confirm("battle")
        return receipt
