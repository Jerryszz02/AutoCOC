import os
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import home_welcome as welcome, tool_campaign as campaign
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot

RUN = "20260501-000000-123456-12345678"


@pytest.mark.parametrize("case", ["ok", "popup", "ambiguous", "stale", "unknown", "different", "unsafe",
                                  "currency", "wrong", "amount", "gems", "button", "extra", "other",
                                  "account", "level", "undimmed", "repeated", "uncertain", "weak"])
def test_welcome_target_requires_a_matching_dimmed_village_and_single_defense(tmp_path, monkeypatch, case):
    before = np.random.default_rng(14).integers(0, 200, (720, 1280, 3), dtype=np.uint8)
    now = before//2
    now[570:631, 582:728] = (30, 220, 70)
    monkeypatch.setattr(welcome, "image_at", lambda _: now)
    balances = dict(gold=4700000, elixir=5600000, dark_elixir=117000, gems=49)
    gold = balances["gold"]-welcome.storage_debit(balances, 100)["gold"]

    def label(text, bbox):
        return dict(text=text, bbox=bbox, confidence=1)

    rows = [label("首领，欢迎回来！", (522, 72, 750, 112)), label("您离开村庄的这段时间里", (524, 138, 756, 171)),
            label("您的村庄被袭击了", (572, 254, 708, 276)), label("确定", (637, 590, 673, 613)),
            label(str(gold), (1106, 22, 1218, 52)), label("49", (1158, 172, 1221, 200))]
    buttons = [dict(name="confirm", point=[655, 601], confidence=1)]
    if case == "popup":
        rows[0]["text"] = "确认操作"
    if case == "ambiguous":
        rows.append(rows[3])
    if case == "stale":
        rows[3]["bbox"] = (623, 584, 661, 603)
    if case == "unknown":
        rows[2]["text"] = "无关消息"
    if case == "different":
        rows[2]["bbox"] = (360, 254, 496, 276)
    if case == "unsafe":
        rows.append(label("登录", (510, 420, 550, 449)))
    if case == "currency":
        rows.append(label("购买宝石", (510, 420, 590, 449)))
    if case == "wrong":
        rows[4]["text"] = str(gold+1)
    if case == "amount":
        rows.append(rows[4])
    if case == "gems":
        rows[5]["text"] = "48"
    if case == "button":
        now[570:631, 582:728] = 10
    if case == "extra":
        now[478:535, 328:420] = (30, 220, 70)
    if case == "other":
        buttons[0]["name"] = "buy"
    if case == "account":
        now[50:77, 109:165] = 0
    if case == "level":
        now[20:65, 8:63] = 0
    if case == "undimmed":
        now[20:65, 8:63] = before[20:65, 8:63]
    if case == "weak":
        rows[2]["confidence"] = .93
    frame = SceneSnapshot("popup", .75 if case == "uncertain" else .8, tmp_path/"test.png",
                          dict(ocr=rows, buttons=buttons, source_resolution=[2560, 1440],
                               repeated_pixels=case == "repeated"))
    if case == "ok":
        assert welcome.target(frame, before, balances) == [655, 601]
    else:
        with pytest.raises(FlowError):
            welcome.target(frame, before, balances)


@pytest.mark.parametrize("case", ["ok", "lost", "extra", "outcome", "changed", "twice", "mismatch", "repeated"])
def test_summary_is_consumed_once_and_never_retried(tmp_path, monkeypatch, case):
    root = tmp_path/"ledger"
    root.mkdir()
    monkeypatch.setattr(welcome.idle, "available", lambda *a, **kw: None)
    session = Mock(directory=root/"session", action_count=1, _uncertain_input=False)
    session.events_path = root/"events.jsonl"
    session.events_path.touch()
    frames = []
    for i in (1, 2):
        path = tmp_path/f"{i}.png"
        path.write_bytes(bytes([1 if case == "repeated" else i]))
        frames.append(SceneSnapshot("popup", .8, path, dict(observed_at_monotonic=i)))
    session.observe.side_effect = frames*2
    monkeypatch.setattr(welcome, "target", lambda f, *_: [655, 601+int(case == "mismatch" and f is frames[1])])
    ack = root/f"home-idle-{RUN}-returned.json"
    ack.write_bytes(b"ack")
    info = dict(reviewed=RUN, reload=campaign.digest(ack), balances={})
    if case == "changed":
        ack.write_bytes(b"other")
    if case in ("extra", "twice"):
        (root/f"home-welcome-{RUN}-{'intent' if case == 'twice' else 'returned'}.json").touch()
    if case == "lost":
        session.tap.side_effect = TimeoutError
    if case == "outcome":
        session._uncertain_input = True
    if case == "ok":
        assert welcome.dismiss(session, root, info, None)["inputs"] == 1
    else:
        with pytest.raises(TimeoutError if case == "lost" else FlowError):
            welcome.dismiss(session, root, info, None)
    with pytest.raises(FlowError):
        welcome.dismiss(session, root, info, None)
    assert session.tap.call_count == int(case in ("ok", "lost", "outcome"))


@pytest.mark.parametrize("option", ["allow_scout", "allow_games", "games", "project_frames", "close_detail",
                                    "replace_failed", "unpaid"])
def test_no_combined_actions(option, tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "directory", lambda: tmp_path)
    with pytest.raises(FlowError):
        campaign.run(welcome.STAGE, tmp_path/"unused", reviewed=RUN, check_ledger=True, **{option: True})


@pytest.mark.parametrize("receipt", ["intent", "returned", "both", "neither"])
def test_idle_followup_needs_original_intent_and_ack(tmp_path, receipt):
    uid = "e"*32
    path = tmp_path/f"readonly-{uid}.json"
    path.touch()
    for kind in ("intent", "returned"):
        if receipt in (kind, "both"):
            (tmp_path/f"home-idle-{uid}-{kind}.json").touch()
    if receipt == "both":
        welcome.idle.available(tmp_path, uid, after_reload=True)
    else:
        with pytest.raises(FlowError):
            welcome.idle.available(tmp_path, uid, after_reload=True)
    if receipt != "neither":
        with pytest.raises(FlowError):
            welcome.idle.available(tmp_path, uid)


@pytest.mark.parametrize("fault", ["", "gold", "elixir", "dark_elixir", "gems", "other", "negative",
                                   "wrong_rate", "unchanged", "boolean", "double", "partial", "fraction"])
def test_offline_defense_uses_only_exact_inventory_differences(fault):
    before = dict(gold=4700000, elixir=5600000, dark_elixir=117000, gems=49)
    debit = welcome.storage_debit(before, 110 if fault == "wrong_rate" else 100)
    after = {k: n-debit.get(k, 0) for k, n in before.items()}
    if fault in before:
        after[fault] -= 1
    if fault == "other":
        after["ore"] = 10
    if fault == "negative":
        after["gold"] = -1
    if fault == "unchanged":
        after = before.copy()
    if fault == "boolean":
        after["gems"] = before["gems"] = True
    if fault == "double":
        after["gold"] -= debit["gold"]
    if fault == "partial":
        del after["elixir"]
    if fault == "fraction":
        after["dark_elixir"] = float(after["dark_elixir"])
    if fault:
        with pytest.raises(FlowError):
            welcome.warehouse_loss(before, after)
    else:
        assert welcome.warehouse_loss(before, after) == debit


@pytest.mark.parametrize("fault", ["", "older", "absent", "same_time", "unrelated", "extra", "reused",
                                   "duplicate", "time", "late", "bad_uid", "bad_source"])
def test_earliest_confirmed_sample_after_summary(tmp_path, monkeypatch, fault):
    uid = "e"*32 if fault != "bad_uid" else "bad"
    stamp = 10 if fault == "older" else 50
    def write(name, at):
        path = tmp_path/name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"test")
        os.utime(path, (at, at))

    if fault != "absent":
        write(f"readonly-{uid}.json", stamp)
    if fault in ("", "same_time"):
        write("readonly-" + "a"*32+".json", 51 if not fault else stamp)
    if fault == "unrelated":
        write("run-extra.json", 37)
    write(f"readonly-{uid}/events.jsonl", 44)
    for i in range(2):
        write(f"readonly-{uid}-{i}.png", 42+i)
    readings = [dict(at=35, adb="a", native="b"),
                dict(at=35 if fault == "time" else 38, adb="c", native="b" if fault == "duplicate" else "d")]
    monkeypatch.setattr(campaign, "read", lambda _: dict(source="a" if fault == "bad_source" else "a"*64,
                                                        samples=readings))
    monkeypatch.setattr(campaign, "_check_sample", lambda *args: None)
    events = [dict(reused_foreground=fault == "reused"), dict(observations=dict(resources={"gems": 99})),
              dict(time=55 if fault == "late" else 44)]
    if fault == "extra":
        events.append(dict(time=45))
    monkeypatch.setattr(welcome.defense, "events_for", lambda *args: events)
    monkeypatch.setattr(campaign, "reference_home", lambda: tmp_path/f"readonly-{uid}-0.png")
    monkeypatch.setattr(welcome.defense, "native", lambda *args: None)
    native, adb = Mock(), Mock()
    monkeypatch.setattr(welcome.defense, "home", native)
    monkeypatch.setattr(welcome.recovery, "_check_home", adb)
    if fault:
        with pytest.raises(FlowError):
            welcome.first_home(tmp_path, {}, 30)
    else:
        assert welcome.first_home(tmp_path, {}, 30)["sample"] == uid
        assert native.call_count == adb.call_count == 2


@pytest.mark.parametrize("state", ["absent", "intent", "returned"])
def test_missing_summary_does_not_create_a_defense(tmp_path, state):
    failed = dict(failed=RUN)
    if state == "absent":
        assert welcome.after_defense(tmp_path, failed) is failed
    else:
        (tmp_path/f"home-welcome-{RUN}-{state}.json").touch()
        with pytest.raises(FlowError):
            welcome.after_defense(tmp_path, failed)
