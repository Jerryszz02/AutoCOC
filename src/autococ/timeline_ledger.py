"""Pair input intents with receipts before a follow-up action."""
from .battle_timeline import require
from .single_round import PRICE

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
