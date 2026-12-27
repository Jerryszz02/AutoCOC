"""Synthetic regular defense log, step isolation and failure accounting."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from autococ import campaign_defense as d, defense_review as dr, tool_campaign as c
from autococ.errors import FlowError


def facts():
    initial = dict(gold=1001800, elixir=1000000, dark_elixir=90000, gems=81)
    result = dict(loot=dict(gold=1000000, elixir=1000000, dark_elixir=10000),
                  balances=dict(gold=2000000, elixir=2000000, dark_elixir=100000))
    home = dict(gold=1692000, elixir=1692000, dark_elixir=94500, gems=81)
    totals = dict(gold=400000, elixir=520000, dark_elixir=7000)
    return initial, result, home, totals


@pytest.mark.parametrize("issue", ["ok", "gem", "gold", "elixir", "dark_elixir", "cap", "partial", "zero",
                                    "fee", "wrong_bonus", "extra", "negative", "boolean"])
def test_every_single_unit_matters(issue):
    initial, result, home, totals = facts()
    if issue == "ok":
        a = dr.reconcile(initial, result, home, totals)
        assert a["warehouse_debit"] == dict(gold=308000, elixir=308000, dark_elixir=5500)
        assert a["outside_hud"] == dict(gold=92000, elixir=212000, dark_elixir=1500)
        assert a["gems_spent"] == 0
        return
    if issue == "gem":
        home["gems"] -= 1
    elif issue in dr.KEYS:
        home[issue] += 1
    elif issue == "cap":
        initial["dark_elixir"] += 200000
        result["balances"]["dark_elixir"] += 200000
    elif issue == "partial":
        totals["gold"] = 307999
    elif issue == "zero":
        totals["dark_elixir"] = 0
    elif issue == "fee":
        initial["gold"] -= 1800
    elif issue == "wrong_bonus":
        home.update(gold=1720000, elixir=1720000, dark_elixir=95000)
    elif issue == "extra":
        totals["gems"] = 1
    elif issue == "negative":
        home["gold"] = -1
    else:
        home["gold"] = True
    with pytest.raises(FlowError):
        dr.reconcile(initial, result, home, totals)


@pytest.mark.parametrize("ages", [[30, 90], [30, 40], [30, 60], [60, 90], [10, 90], [90, 30], [30, 1550]])
def test_one_defense_strictly_between_battle_and_home(ages):
    if ages == [30, 90]:
        dr.window(3600, 6000, 7200, ages)
    else:
        with pytest.raises(FlowError):
            dr.window(3600, 6000, 7200, ages)


def log():
    image = np.zeros((1440, 2560, 3), np.uint8)
    image[198:250, 804:880] = 140
    image[64:122, 708:848] = 110
    image[430:444, 1758:1920] = [40, 40, 170]
    image[384:424, 1728:1756] = [40, 220, 255]
    image[442:496, 1704:1756] = [200, 60, 202]
    image[504:550, 1706:1730] = [50, 41, 55]
    image[504:550, 1730:1754] = [50, 50, 163]
    words = ["常规战", "排位战", "防守记录", "进攻日志", "回放", "3小时25分钟前", "6小时05分钟前",
             "400 000", "520000", "7 000", "72%"]
    return image, [[SimpleNamespace(text=w, confidence=.995)] for w in words]


@pytest.mark.parametrize("issue", ["ok", "attack", "rank", "icon", "background", "label", "weak", "ambiguous",
                                    "dark_missing", "amount", "time", "percent", "size"])
def test_log_requires_active_defense_tab_and_all_anchored_fields(issue):
    image, lines = log()
    if issue == "attack":
        image[198:250, 1316:1392] = 170
    elif issue == "rank":
        image[64:122, 1392:1532] = 110
    elif issue == "icon":
        image[384:424, 1728:1756] = 0
    elif issue == "dark_missing":
        image[504:550, 1706:1754] = 0
    elif issue == "background":
        image[430:444, 1758:1920] = 0
    elif issue == "label":
        lines[2][0].text = "进攻日志"
    elif issue == "weak":
        lines[8][0].confidence = .97
    elif issue == "ambiguous":
        lines[7] *= 2
    elif issue == "amount":
        lines[7][0].text = "4O0000"
    elif issue == "time":
        lines[5][0].text = "3小时77分钟前"
    elif issue == "percent":
        lines[10][0].text = "42%"
    elif issue == "size":
        image = image[:720]
    reader = Mock()
    reader.recognize_line_image.side_effect = lines
    if issue == "ok":
        assert dr.log_row(image, reader) == (facts()[-1], [205, 365], 72)
    else:
        with pytest.raises(FlowError):
            dr.log_row(image, reader)


@pytest.mark.parametrize("issue", ["ok", "different_gems", "missing_input", "uncertain", "changed_pending",
                                    "preexisting_receipt", "archived", "failed_read"])
def test_archive_preserves_original_failure_and_requires_post_log_home(tmp_path, monkeypatch, issue):
    root = tmp_path/"ledger"
    run = "20261225-090000-000000-abcdef01"
    folder = root/f"review-{run}"
    directory = folder/"observations"
    directory.mkdir(parents=True)
    marker = tmp_path/"single-pending.json"
    c.prior._save(marker, dict(run=run, action="battle"))
    original = marker.read_bytes()
    initial, result, home, totals = facts()
    evidence = dict(run=run, pending=c.digest(marker), initial=initial, result=result, balances=home,
                    defense=dr.reconcile(initial, result, home, totals), prize=dict(item="glowy", inventory_verified=False))
    session = Mock(directory=directory, action_count=0, _input_attempt_generation=0, _uncertain_input=False)
    session.reader.read.return_value = (0, b"synthetic")
    monkeypatch.setattr(d, "home", Mock())
    monkeypatch.setattr(dr, "closing_home", Mock(return_value=dict(ended=200)))
    if issue == "different_gems":
        evidence["balances"]["gems"] -= 1
    if issue == "missing_input":
        session._input_attempt_generation = 1
    if issue == "uncertain":
        session._uncertain_input = True
    if issue == "preexisting_receipt":
        c.prior._save(folder/"receipt.json", {})
    if issue == "changed_pending":
        evidence["pending"] = "unknown"
    if issue == "archived":
        c.prior._save(folder/"single-pending.json", {})
    if issue == "failed_read":
        d.home.side_effect = FlowError("Unreadable")
    if issue == "ok":
        assert not dr.archive(session, root, evidence, dict(account=b"sample"))["original_passed"]
        assert not marker.exists() and (folder/"single-pending.json").read_bytes() == original
        receipt = c.read(folder/"receipt.json")
        assert not receipt["passed"] and not receipt["completed"] and receipt["paid_searches"] == 1
        assert receipt["deployments"] == 15 and receipt["game_gold"] == 1800
    else:
        with pytest.raises(FlowError):
            dr.archive(session, root, evidence, dict(account=b"sample"))
        assert marker.read_bytes() == original
    session.tap.assert_not_called()
    session.back.assert_not_called()


@pytest.mark.parametrize("case", ["verified", "foreground", "log", "dialog", "scene"])
def test_reload_only_over_the_verified_log(tmp_path, monkeypatch, case):
    original = np.random.default_rng(14).integers(0, 250, (720, 1280, 3), dtype=np.uint8)
    dark = (original*.4).astype(np.uint8)
    dialog = dark.copy()
    if case == "foreground":
        dark = original
    if case == "log":
        dark[170:280, 840:1010] = 35
    if case == "dialog":
        dialog[390:450, 315:450] = 55
    monkeypatch.setattr(d, "image_at", lambda p: dark)
    monkeypatch.setattr(d.recovery, "reload_point", lambda f, *, log_dialog: [380, 418])
    frame = d.SceneSnapshot("unknown" if case == "scene" else "disconnected", .95, tmp_path/"idle.png", {})
    refs = dict(log=original, dialog=dialog)
    if case == "verified":
        assert d.point(frame, d.LOG_IDLE, {}, refs) == [380, 418]
    else:
        with pytest.raises(FlowError):
            d.point(frame, d.LOG_IDLE, {}, refs)


@pytest.mark.parametrize("mode", ["allow_scout", "allow_games", "games", "unpaid", "replace_failed", "project_frames"])
def test_reconciliation_does_not_authorize_another_task(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(c, "directory", lambda: tmp_path)
    with pytest.raises(FlowError):
        c.run(dr.ARCHIVE, tmp_path/"unused", check_ledger=True, **{mode: True})


def test_earlier_session_is_not_a_new_home(tmp_path):
    c.prior._save(tmp_path/"events.jsonl", dict(kind="session_connected", time=10))
    with pytest.raises(FlowError):
        d.events_for(tmp_path, {}, 20)
