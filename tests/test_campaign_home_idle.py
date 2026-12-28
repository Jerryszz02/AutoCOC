"""Home reload consumes a previously unused sample, never a battle authorization."""
import os
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import campaign_home_idle as h, tool_campaign as c
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot

ID = "e"*32


def root_with_read(tmp_path):
    root = tmp_path/"ledger"
    root.mkdir()
    path = root/f"readonly-{ID}.json"
    path.touch()
    os.utime(path, (5100, 5100))
    return root


@pytest.mark.parametrize("case", ["ok", "later", "reserved", "stage", "active", "pending", "intent", "returned"])
def test_latest_unconsumed_sample_only(tmp_path, case):
    root = root_with_read(tmp_path)
    if case == "ok":
        earlier = root/"run-earlier.json"
        earlier.touch()
        os.utime(earlier, (100, 100))
        h.available(root, ID)
        return
    path = dict(later=root/"readonly-another.json", reserved=root/"replacement-another.json",
                stage=root/"run-another.json", active=root/"active.lock", pending=tmp_path/"single-pending.json",
                intent=root/f"home-idle-{ID}-intent.json", returned=root/f"home-idle-{ID}-returned.json")[case]
    path.touch()
    with pytest.raises(FlowError):
        h.available(root, ID)


def test_readonly_has_no_matching_run_report_exception(tmp_path):
    root = root_with_read(tmp_path)
    report = root/f"run-{ID}.json"
    report.touch()
    os.utime(report, (5100, 5100))
    with pytest.raises(FlowError):
        h.available(root, ID)


@pytest.mark.parametrize("case", ["ok", "flat", "gem", "account", "attack", "number"])
def test_reload_requires_the_original_shaded_village(tmp_path, monkeypatch, case):
    old = np.random.default_rng(24).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    now = (old*.4).astype(np.uint8)
    if case == "flat":
        now = old
    elif case == "gem":
        now[164:206, 1100:1225] = 0
    elif case == "account":
        now[51:85, 120:190] = 0
    elif case == "attack":
        now[585:667, 44:120] = 0
    elif case == "number":
        now[25:55, 1100:1225] = 0
    monkeypatch.setattr(h.recovery, "reload_point", lambda _: [381, 419])
    monkeypatch.setattr(h, "image_at", lambda _: now)
    frame = SceneSnapshot("disconnected", .95, tmp_path/"idle.png", {})
    if case == "ok":
        assert h.target(frame, old) == [381, 419]
    else:
        with pytest.raises(FlowError):
            h.target(frame, old)


@pytest.mark.parametrize("fault", ["", "offset", "wrong", "other", "rim", "base", "bright", "left", "unshaded",
                                   "missing", "reference", "wrong_home", "flat", "balance", "gems", "name"])
def test_idle_over_animated_battle_icon_needs_versioned_template_and_rim(tmp_path, monkeypatch, fault):
    from autococ import images

    rng = np.random.default_rng(85)
    reference = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    template = rng.integers(80, 245, (75, 75, 3), dtype=np.uint8)
    builder = rng.integers(0, 255, (68, 74, 3), dtype=np.uint8)
    reference[591:666, 45:120] = template
    original = reference.copy()
    # Animate only the interior, retaining the calibrated center and rim.
    moved = template.copy()
    moved[14:45, 20:55] = np.flip(moved[14:45, 20:55], axis=0)
    x = 45+int(fault == "offset")
    original[591:666, x:x+75] = moved
    now = (original*.4).astype(np.uint8)
    if fault == "wrong":
        now[591:666, 45:120] = 0
    if fault == "other":
        builder = moved[:68, :74].copy()
    if fault == "rim":
        now[581:667, 121:140] = 0
    if fault == "base":
        now[677:690, 43:122] = 0
    if fault == "left":
        now[581:667, 32:43] = 0
    if fault == "bright":
        now[591:666, 45:120] = moved
    if fault == "unshaded":
        now = original
    if fault == "missing":
        template = None
    if fault == "reference":
        reference[591:666, 45:120] = 0
    if fault == "wrong_home":
        template = np.flip(template, axis=1).copy()
    if fault == "flat":
        builder[:] = 0
    if fault == "balance":
        now[18:154, 1090:1225] = 0
    if fault == "gems":
        now[164:201, 1090:1225] = 0
    if fault == "name":
        now[51:84, 120:240] = 0
    monkeypatch.setattr(images, "read_template", lambda p: builder if "builder" in p.name else template)
    monkeypatch.setattr(h.recovery, "reload_point", lambda _: [381, 419])
    monkeypatch.setattr(h, "image_at", lambda _: now)
    frame = SceneSnapshot("disconnected", .95, tmp_path/"idle.png", {})
    if fault:
        with pytest.raises(FlowError):
            h.target(frame, reference)
    else:
        with pytest.raises(FlowError):
            h.defense.match(now, reference, ((44, 585, 121, 667),), dim=True)
        assert h.target(frame, reference) == [381, 419]


@pytest.mark.parametrize("case", ["ok", "unknown", "last_mismatch", "active", "repeated"])
def test_no_second_attempt_after_any_intent(tmp_path, monkeypatch, case):
    root = root_with_read(tmp_path)
    session = Mock(directory=root/"session", action_count=1, _uncertain_input=False)
    session.events_path = root/"events.jsonl"
    session.events_path.touch()
    frames = []
    for n in (1, 2):
        p = tmp_path/f"{n}.png"
        p.write_bytes(bytes([1 if case == "repeated" else n]))
        frames.append(SceneSnapshot("disconnected", .95, p, dict(observed_at_monotonic=n)))
    session.observe.side_effect = frames*2
    if case == "active":
        (root/"active.lock").touch()
    if case == "unknown":
        session.tap.side_effect = TimeoutError
    monkeypatch.setattr(h, "target", lambda f, _: [380+int(f is frames[1] and case == "last_mismatch"), 418])
    args = session, root, dict(reviewed=ID), None
    if case in ("repeated", "last_mismatch", "active"):
        with pytest.raises(FlowError):
            h.reload_once(*args)
        session.tap.assert_not_called()
        return
    if case == "unknown":
        with pytest.raises(TimeoutError):
            h.reload_once(*args)
    else:
        assert h.reload_once(*args)["needs_new_readonly"]
        assert (root/f"home-idle-{ID}-returned.json").exists()
    with pytest.raises(FlowError):
        h.reload_once(*args)
    session.tap.assert_called_once()
    with pytest.raises(FlowError, match="重连"):
        c._check_sample(root, ID, "a"*64)


@pytest.mark.parametrize("option", ["allow_games", "games", "allow_scout", "unpaid", "replace_failed", "project_frames"])
@pytest.mark.parametrize("stage", [h.STAGE, h.LIST])
def test_cannot_mix_reconnect_with_other_actions(tmp_path, monkeypatch, option, stage):
    monkeypatch.setattr(c, "directory", lambda: tmp_path)
    with pytest.raises(FlowError):
        c.run(stage, tmp_path/"unused", reviewed=ID, check_ledger=True, **{option: True})


BOARD = "20261225-090000-000000-abcdef01"


@pytest.mark.parametrize("fault", ["ok", "missing", "weak", "moved", "changed", "split", "dialog", "repeat",
                                   "账号", "设备", "登录", "验证", "维护", "支付", "宝石", "购买", "有人",
                                   "flat", "gem", "name", "list", "copy", "account", "retry", "another"])
def test_verify_passive_description_before_ignoring_it(tmp_path, monkeypatch, fault):
    def text(label, box):
        return dict(text=label, bbox=box, confidence=.999)

    row = text("正在"+"甲"*21, [570, 526, 1032, 554])
    ref = SceneSnapshot("unknown", 0, tmp_path/"list.png", dict(ocr=[dict(row)]))
    btn = text("重新载入游戏", [330, 406, 430, 430])
    rows = [text("提示信息", [330, 292, 416, 324]),
            text("因为太久没有进行操作，您已断开连接。", [329, 333, 648, 358]), btn, row]
    obs = dict(ocr=rows, buttons=[dict(btn, point=[380, 418], name="retry")])
    frame = SceneSnapshot("disconnected", .95, tmp_path/"idle.png", obs)
    old = np.random.default_rng(9).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    now = (old*.4).astype(np.uint8)
    monkeypatch.setattr(h, "image_at", lambda path: old if path == ref.screenshot_path else now)
    if fault == "ok":
        with pytest.raises(FlowError):
            h.recovery.reload_point(frame)
        assert h.list_target(frame, ref) == [380, 418]
        assert len(rows) == 4 and frame.observations["ocr"][-1] is row
        return
    if fault == "missing":
        rows.pop()
    elif fault == "weak":
        row["confidence"] = .97
    elif fault == "moved":
        row["bbox"] = [570, 342, 1032, 375]
    elif fault == "changed":
        row["text"] = row["text"][:-1]+"乙"
    elif fault == "split":
        rows.extend([dict(row, text=t) for t in ("支", "付")])
    elif fault == "dialog":
        rows[1]["text"] = "您已断开连接。"
    elif fault == "repeat":
        obs["repeated_pixels"] = True
    elif fault == "account":
        obs["account_in_use"] = {}
    elif fault == "retry":
        obs["buttons"] *= 2
    elif fault == "another":
        rows.append(dict(btn, text="更多"))
    elif fault == "flat":
        now = old
    elif fault in ("gem", "name", "list", "copy"):
        x, y = dict(gem=(1100, 165), name=(125, 52), list=(215, 275), copy=(580, 527))[fault]
        now[y:y+27, x:x+89] = 0
    else:
        rows.append(dict(row, text=fault))
    with pytest.raises(FlowError):
        h.list_target(frame, ref)


def list_evidence(tmp_path):
    root = tmp_path/"ledger"
    original = root/BOARD/"events.jsonl"
    original.parent.mkdir(parents=True)
    original.write_bytes(b'{"time":2}')
    report = root/f"run-{BOARD}.json"
    report.write_bytes(b'{}')
    os.utime(report, (5100, 5100))
    exit_log = root/f"exit-{BOARD}/events.jsonl"
    (exit_log.parent/"frames").mkdir(parents=True)
    exit_log.touch()
    images = []
    for i, label in enumerate(("games-list-resume", "games-list-resume-confirm"), 1):
        image = exit_log.parent/f"frames/{i:05}-{label}.png"
        image.write_bytes(bytes([i]))
        images.append(image)
    info = dict(reviewed=BOARD, report=c.digest(report), events=c.digest(original),
                exit_events=c.digest(exit_log), images=list(map(c.digest, images)))
    return root, info, images


@pytest.mark.parametrize("fault", ["ok", "input", "missing", "reuse", "mismatch", "same"])
def test_list_proof_only_after_zero_input_exit(tmp_path, monkeypatch, fault):
    root, info, images = list_evidence(tmp_path)
    conn = dict(logical_display_id=3, physical_display_id="fake")
    monkeypatch.setattr(c, "_board_detail_proof", lambda *a, **k: ((1, 2), conn, {}))
    events = [dict(reused_foreground=fault == "reuse"), {}, {}]
    if fault == "input":
        events.append(dict(kind="input_prepared"))
    if fault == "missing":
        events.pop()
    if fault == "same":
        images[1].write_bytes(images[0].read_bytes())
    monkeypatch.setattr(h.defense, "events_for", lambda *a: events)
    monkeypatch.setattr(h.recovery, "ScreenshotRecognizer", Mock())
    monkeypatch.setattr(h.defense, "native", lambda d, e, i, l: SceneSnapshot("unknown", 0, images[i-1], {}))
    monkeypatch.setattr(c, "_list_exit_target", lambda *a, **k: (1, 3 if fault == "mismatch" else 2))
    if fault == "ok":
        proof, frame = h.list_proof(root, BOARD)
        assert proof == dict(info, display=[3, "fake"], balances={}) and frame.screenshot_path == images[-1]
    else:
        with pytest.raises(FlowError):
            h.list_proof(root, BOARD)


@pytest.mark.parametrize("fault", ["ok", "uncertain", "timeout", "active", "pending", "later", "other_exit",
                                   "intent", "returned", "report", "events", "exit_events", "images", "same"])
def test_list_reload_never_repeats_or_switches_evidence(tmp_path, monkeypatch, fault):
    root, info, images = list_evidence(tmp_path)
    session = Mock(directory=root/"reload", action_count=1, _uncertain_input=fault == "uncertain")
    session.events_path = root/"events.jsonl"
    session.events_path.touch()
    session.observe.side_effect = [SceneSnapshot("disconnected", .95, images[0 if fault == "same" else i],
                                                dict(observed_at_monotonic=i)) for i in (0, 1)]*2
    monkeypatch.setattr(h, "list_target", lambda *a: [380, 418])
    blocker = dict(active=root/"active.lock", pending=tmp_path/"single-pending.json",
                   later=root/"readonly-new.json", other_exit=root/"exit-other/events.jsonl",
                   intent=root/f"list-idle-{BOARD}-intent.json", returned=root/f"list-idle-{BOARD}-returned.json")
    if fault in blocker:
        blocker[fault].parent.mkdir(exist_ok=True)
        blocker[fault].touch()
    if fault in ("report", "events", "exit_events", "images"):
        info[fault] = "changed"
    if fault == "timeout":
        session.tap.side_effect = TimeoutError
    if fault == "ok":
        assert h.reload_once(session, root, info, None, stage=h.LIST)["needs_new_readonly"]
        assert (root/f"list-idle-{BOARD}-returned.json").is_file()
    else:
        with pytest.raises(TimeoutError if fault == "timeout" else FlowError):
            h.reload_once(session, root, info, None, stage=h.LIST)
    if fault in ("ok", "timeout", "uncertain"):
        with pytest.raises(FlowError):
            h.reload_once(session, root, info, None, stage=h.LIST)
        session.tap.assert_called_once()
        assert session.tap.call_args.kwargs["reason"] == h.LIST_REASON
    else:
        session.tap.assert_not_called()
