"""A verified scout return can authorize one HOME reload, never another paid input."""
import json
import os

import pytest

from autococ import campaign_home_idle as h, home_welcome as w, tool_campaign as c
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot


RUN = "20260507-232122-123456-aabbccdd"
PREV = "20260507-222122-123456-eebbccdd"


@pytest.mark.parametrize("fault", [
    "", "unbound", "login", "account", "second", "security", "maintenance", "payment", "text", "message",
    "network", "weak", "body", "other", "extra", "shift", "button", "point", "price", "repeat", "ctrl",
    "cloud", "size", "stale", "claim", "popup", "unknown", "header", "obscured", "weak_button",
])
def test_retry_needs_the_entire_network_dialog_and_reviewed_village(tmp_path, monkeypatch, fault):
    rows = [dict(text="连接中断", bbox=[330, 286, 428, 313], confidence=.99),
            dict(text="与服务器失去连接！请检查您的网络连接并重试！", bbox=[330, 341, 730, 366], confidence=.99),
            dict(text="重试", bbox=[359, 411, 405, 437], confidence=.99)]
    button = dict(rows[-1], name="retry", point=[382, 424])
    obs = dict(ocr=rows, buttons=[button], source_resolution=[2560, 1440], baseline_resolution=[1280, 720])
    frame = SceneSnapshot("disconnected" if fault != "unknown" else "unknown", .95, tmp_path/"retry.png", obs)
    extra = {"login": "登录", "second": "另一个设备", "security": "验证码", "maintenance": "维护中",
             "payment": "宝石", "price": "￥", "extra": "确认", "other": "账号切换"}
    if fault in extra:
        rows.append(dict(text=extra[fault], bbox=[400, 99, 440, 132], confidence=.99))
    if fault == "text":
        rows[2]["text"] = "重新载入游戏"
    if fault == "message":
        rows[1]["text"] = "无法连接服务器，请检查设备网络"
    if fault == "network":
        rows[1]["text"] = "服务器正在维护，请检查网络连接"
    if fault == "weak":
        rows[1]["confidence"] = .97
    if fault == "body":
        rows.append(dict(text="更多", bbox=[750, 343, 780, 366], confidence=.99))
    if fault == "shift":
        rows[1]["bbox"][0] = 212
    if fault == "button":
        obs["buttons"].append(dict(button))
    if fault == "point":
        button["point"][0] += 1
    if fault == "repeat":
        obs["repeated_pixels"] = True
    if fault == "ctrl":
        button["text"] = "确定"
    if fault == "cloud":
        obs["cloud_cover"] = {"obscured": True}
    if fault == "size":
        obs["source_resolution"] = [1280, 720]
    if fault == "stale":
        obs["settlement"] = {}
    if fault == "claim":
        obs["battle_reward_claim"] = {}
    if fault == "popup":
        obs["surrender_dialog"] = {}
    if fault == "header":
        rows[0]["text"] = "连接断开"
    if fault == "weak_button":
        button["confidence"] = .92
    def background(view, reference):
        if fault in ("account", "obscured"):
            raise FlowError("not a matching home")
        assert view is frame and reference == "verified"
    monkeypatch.setattr(h, "_home_background", background)
    info = {} if fault == "unbound" else {"scout_origin": {"previous": PREV}}
    if fault:
        with pytest.raises(FlowError):
            h.home_action(frame, "verified", info)
    else:
        assert h.home_action(frame, "verified", info) == ([382, 424], h.NETWORK_REASON)


def prepare(root, fault=""):
    root.mkdir()
    def write(name, doc):
        path = root/name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(doc))
        return c.digest(path)
    prev = write(f"review-{PREV}/receipt.json", {"run": PREV})
    stage = "short-3"
    plan = c.slice_for(stage)
    write(f"{stage}.reserved.json", plan)
    write(f"replacement-{PREV}.json", dict(source="a"*64, plan=plan, prior=dict(
        failed=PREV, receipt=prev if fault != "prior" else "c"*64)))
    sha = write(f"run-{RUN}.json", {"provenance": {"source_fingerprint_sha256": "a"*64}})
    result = dict(run=RUN, passed=fault == "passed", stage=stage)
    write(f"retested-{PREV}.json", result)
    proof = dict(run=RUN, stage=stage, paid_searches=2, scout_frames=["hash"], deployments=0,
                 gems_spent=0, passed=False, completed=False, report_sha256=sha)
    proof.update({"stage": {"stage": "short-1"}, "gems": {"gems_spent": 1}, "placed": {"deployments": 1},
                  "source": {"report_sha256": "0"*64}, "empty": {"scout_frames": []},
                  "wrong": {"run": PREV}, "kind": {"kind": "unknown"}}.get(fault, {}))
    write(f"review-{RUN}/receipt.json", proof)
    for item in root.glob("*.json"):
        at = 1000 if item.name.startswith("retested-") else 999
        os.utime(item, (at, at))
    return proof


@pytest.mark.parametrize("fault", ["", "stage", "passed", "prior", "gems", "placed", "source", "empty",
                                   "wrong", "kind", "later", "consumed", "pending", "intent", "ack", "active"])
def test_network_return_is_latest_bound_paid_scout_only(tmp_path, fault):
    root = tmp_path/"ledger"
    prepare(root, fault)
    path = {"later": root/"readonly-later.json", "consumed": root/f"replacement-{RUN}.json",
            "pending": tmp_path/"single-pending.json", "intent": root/f"home-idle-{RUN}-intent.json",
            "ack": root/f"home-idle-{RUN}-returned.json", "active": root/"active.lock"}.get(fault)
    if path:
        path.touch()
    if fault:
        with pytest.raises(FlowError):
            h.available(root, RUN)
    else:
        h.available(root, RUN)


@pytest.mark.parametrize("fault", ["", "underlying", "frames", "closing", "fee", "different", "missed", "wrong", "stage"])
def test_scout_proof_rebuilds_independent_frames(tmp_path, monkeypatch, fault):
    from autococ import returned_ground
    root = tmp_path/"ledger"
    proof = prepare(root)
    folder = root/f"review-{RUN}"
    path = folder/"closing-1"/"frames"/"00002-home.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"native image")
    log = root/RUN/"events.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps(dict(logical_display_id=3, physical_display_id="display")))
    proof.update(home=["first", "second"], game_gold=3600, final={"gold": 7}, events_sha256=c.digest(log))
    receipt = folder/"receipt.json"
    receipt.write_text(json.dumps(proof))
    checked = dict(failed=RUN, receipt=c.digest(receipt), ended=1005, gold=3600, searches=2, no_lines=True)
    closing = dict(home=proof["home"], session="closing-1", events="log", ended=1010, native=["first", c.digest(path)])
    if fault == "underlying":
        checked["receipt"] = "wrong"
    if fault == "frames":
        closing["home"] = ["changed"]
    if fault == "closing":
        closing["ended"] = receipt.stat().st_mtime+50
    if fault == "fee":
        checked["gold"] = 1800
    if fault == "different":
        path.write_bytes(b"other")
    if fault == "missed":
        checked["no_lines"] = False
    if fault == "wrong":
        log.write_text("{}")
    if fault == "stage":
        checked["failed"] = PREV
    monkeypatch.setattr(c, "reference_home", lambda: path)
    monkeypatch.setattr(returned_ground, "_closing", lambda *args, **kwargs: closing)
    monkeypatch.setattr(h, "image_at", lambda p: p)
    if fault:
        with pytest.raises(FlowError):
            h.scout_home(root, RUN, checked, recognize=True)
    else:
        info, ref = h.scout_home(root, RUN, checked, recognize=True)
        assert ref == path and info["closed"] == 1010 and info["scout_origin"]["previous"] == PREV


@pytest.mark.parametrize("fault", ["", "partial", "welcome", "mismatch", "none"])
def test_replacement_requires_acknowledged_reload_and_new_balances(tmp_path, monkeypatch, fault):
    failed = dict(failed=RUN, no_lines=True, ended=5)
    if fault != "none":
        (tmp_path/f"home-idle-{RUN}-intent.json").touch()
    if fault not in ("none", "partial"):
        (tmp_path/f"home-idle-{RUN}-returned.json").touch()
    if fault == "welcome":
        (tmp_path/f"{w.STAGE}-{RUN}-intent.json").touch()
    balances = dict(gold=100, elixir=200, dark_elixir=15, gems=5)
    info = dict(balances=balances, display=[3, "display"], closed=10)
    monkeypatch.setattr(h, "scout_home", lambda *a, **kw: (info, "image"))
    def verify(root, actual, reference, start):
        assert start == 10 and reference == "image" and actual == info
        if fault == "mismatch":
            raise FlowError("unconfirmed")
        return "hash", 15
    monkeypatch.setattr(w, "verify_action", verify)
    if fault in ("partial", "welcome", "mismatch"):
        with pytest.raises(FlowError):
            w.after_scout_reload(tmp_path, RUN, failed)
    elif fault == "none":
        assert w.after_scout_reload(tmp_path, RUN, failed) == failed
    else:
        assert w.after_scout_reload(tmp_path, RUN, failed) == dict(
            failed, reload="hash", ended=15, display=info["display"], closing_home=balances)
