"""Explicit, observation-only reconciliation after the user stopped a battle."""
import json
from pathlib import Path
import re
from uuid import uuid4

from ..errors import FlowError
from ..live_session import connect
from ..queue_lock import run_lock
from ..single_round import inventory
from ..task_ledger import file_hash
from ..task_runtime import performance_scope
from ..task_startup import SERIAL, account_reference, awake, check_maa
from .device import profile


def stopped_battle(store):
    marker = Path.home() / ".autococ/single-pending.json"
    if not marker.is_file() or marker.is_symlink():
        return None
    try:
        owner = json.loads(marker.read_bytes())
    except (OSError, ValueError):
        return None
    run = owner.get("run") if isinstance(owner, dict) else None
    if not isinstance(run, str) or not re.fullmatch("[a-f0-9]{32}", run) or owner != dict(run=run, action="battle"):
        return None
    with store.transaction() as db:
        rows = db.execute("""SELECT id,state FROM tasks WHERE json_extract(state,'$.action.run')=?""",
                          (run,)).fetchall()
    if len(rows) == 1:
        task, row = rows[0]
        s = json.loads(row)
        if (s.get("desktop") and s["status"] == "stopped" and s["action"].get("sent")
                and s["action"]["kind"] in ("regular", "event") and type(s.get("gems")) is int):
            return task, s
    return None


def review(store, path, draft, version, expected):
    with run_lock(), awake(), performance_scope():
        current = store.load(draft)
        previous = stopped_battle(store)
        if (not previous or previous[0] != expected or current["status"] != "draft"
                or not current.get("desktop") or current["version"] != version):
            raise FlowError("待核实的战斗或草稿已变化")
        _, old = previous
        check_maa()
        reference = account_reference()
        if old.get("binding") != [SERIAL, file_hash(reference), file_hash(path)]:
            raise FlowError("指定账号参考或配置已改变")
        folder = store.path.parent / "runs" / draft / uuid4().hex
        session = connect(profile(path, folder, "train"), None, SERIAL, folder / old["action"]["run"],
                          reference=reference, recover_action="battle")
        try:
            readings = []
            for _ in range(2):
                frame = session.observe("review-stopped-battle")
                obs = frame.observations
                if (frame.scene != "village" or not session.verified_home or obs.get("account_in_use")
                        or not obs.get("frame_id") or obs.get("repeated_pixels")
                        or tuple(obs.get("source_resolution", ())) != (2560, 1440)):
                    raise FlowError("请在原账号主村稳定显示后再核实")
                readings.append((obs["frame_id"], inventory(frame)))
            (first, before), (second, after) = readings
            if first == second or before != after or after["gems"] != old["gems"]:
                raise FlowError("主村库存不稳定或宝石变化，保留未决记录")
            check_maa()
            session.check_device()
            with store.transaction() as db:
                if store.read(db, expected) != old or store.read(db, draft) != current:
                    raise FlowError("任务状态已变化，保留未决记录")
                session.pending.confirm("battle")
            store.log(draft, event="已核实停止后的主村", source=expected, inventory=after, frames=[first, second])
        finally:
            session.close()
