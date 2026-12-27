"""Local defense-log reconciliation. A defense total is not a debit to the village HUD."""
from __future__ import annotations

import json
import re

import cv2

from . import campaign_defense as defense, campaign_recovery as recovery, tool_campaign as campaign
from .campaign_recovery import _need
from .hybrid_battle_map import image_at
from .images import read_frame
from .hybrid_acceptance import _save
from .ocr import RapidOCRProvider

KEYS = tuple(recovery.HUD)
ARCHIVE = "defense-reconcile"
RATES = (5, 25, 50, 80, 100, 110, 120, 150, 200)
LABELS = (((439, 32, 494, 61), "常规战"), ((784, 33, 843, 60), "排位战"),
          ((490, 98, 562, 128), "防[守御](记录|日志)"), ((738, 97, 817, 129), "进攻(记录|日志)"),
          ((743, 164, 791, 195), "回放"))
# Stop above the modal's shadow. The entire original resource row is read before the interruption.
LOG_AREAS = ((305, 21, 978, 139), (844, 172, 1010, 267), (705, 160, 836, 200), (1155, 20, 1204, 65))


def storage_debit(balances, multiplier):
    """Narrow full-storage model for the reviewed high-level village, never a partial-loss estimate."""
    debits = {}
    for key in KEYS:
        amount = balances[key]
        _need(type(amount) is int and amount > 0)
        count, fraction, rate, cap = (1, 4, 5, 10100) if key == "dark_elixir" else (4, 1, 14, 1750000)
        _need(amount*rate < cap*100)
        # Four equal storage units and the town hall's remaining unit. Dark has one large storage.
        each = (amount*fraction+4)//5
        shares = [each]*count + [amount-count*each]
        _need(min(shares) > 0)
        debits[key] = sum(value*rate//100*multiplier//100 for value in shares)
    return debits


def reconcile(initial, result, balances, totals):
    """All three exact debits must share one multiplier. Never adjust a balance to fit."""
    _need(set(totals) == set(KEYS) and set(balances) == set(initial) == {*KEYS, "gems"}
          and all(type(n) is int and n >= 0 for data in (initial, balances, totals, result["loot"], result["balances"])
                  for n in data.values()) and initial["gems"] == balances["gems"])
    settled = result["balances"]
    delta = {k: settled[k]-balances[k] for k in KEYS}
    _need(all(initial[k]+result["loot"][k]-(recovery.PRICE if k == "gold" else 0) == settled[k]
              and 0 < delta[k] < totals[k] for k in KEYS))
    rates = [rate for rate in RATES if storage_debit(settled, rate) == delta]
    _need(rates == [110])
    return dict(warehouse_debit=delta, defense_total=totals, multiplier_percent=rates[0],
                outside_hud={k: totals[k]-delta[k] for k in KEYS}, gems_spent=0)


def window(battle_end, home_at, captured, minutes):
    """Even with minute rounding, exactly the newest defense must lie inside the absence."""
    recent, older = minutes
    _need(0 < recent < older < 24*60 and battle_end < home_at < captured
          and battle_end < captured-60*(recent+2) < captured-60*(recent-1) < home_at
          and captured-60*(older-1) < battle_end)


def log_row(image, reader):
    _need(image.shape == (1440, 2560, 3))

    def roi(box):
        x, y, r, b = box
        return image[2*y:2*b, 2*x:2*r]

    def line(box, pattern, threshold=.98):
        rows = reader.recognize_line_image(roi(box))
        _need(len(rows) == 1 and threshold <= rows[0].confidence <= 1)
        match = re.fullmatch(pattern, "".join(rows[0].text.split()))
        _need(match)
        return match

    for box, label in LABELS:
        line(box, label)
    _need(roi((402, 99, 440, 125)).mean() > roi((658, 99, 696, 125)).mean()+20
          and roi((354, 32, 424, 61)).mean() > roi((696, 32, 766, 61)).mean()+15)
    colors = (((879, 215, 960, 222), (0, 0, 146), (103, 114, 255), 2100),
              ((864, 192, 878, 212), (0, 144, 165), (155, 255, 255), 720),
              ((852, 221, 878, 248), (160, 0, 140), (255, 115, 255), 640),
              ((853, 252, 877, 275), (25, 17, 27), (97, 78, 98), 760))
    for box, lower, upper, limit in colors:
        _need(cv2.countNonZero(cv2.inRange(roi(box), lower, upper)) >= limit)
    _need(roi((853, 252, 877, 275)).std() > 30)
    times = []
    for y in (156, 313):
        age = line((1090, y, 1194, y+22), r"([0-9]{1,2})小时([0-5]?[0-9])分钟前")
        times.append(int(age[1])*60+int(age[2]))
    values = {k: int(line((881, y-13, 994, y+13), "[1-9][0-9]{3,7}", .975)[0])
              for k, y in zip(KEYS, (204, 234, 264))}
    percent = int(line((1122, 177, 1187, 202), r"([1-9][0-9])[%％]")[1])
    _need(50 <= percent < 100)
    return values, times, percent


def defense_log(folder, evidence, opened):
    """No names or private text leave this reader. The only outputs are aggregate resource facts."""
    intent = folder/f"{defense.LOG}-intent.json"
    directory = folder/campaign.read(intent)["session"]
    _need(campaign.digest(folder/f"{defense.LOG}-returned.json") == evidence[defense.LOG]
          and campaign.read(folder/f"{defense.LOG}-returned.json") == defense.returned(directory, intent))
    log = folder.parent/evidence["run"]/"events.jsonl"
    _need(campaign.digest(log) == evidence["events"])
    end = json.loads(log.read_bytes().splitlines()[-1])["time"]
    sample, = folder.glob("home-*/sample.json")
    _need(campaign.digest(sample) == evidence["home"])
    first_home = json.loads((sample.parent/"events.jsonl").read_bytes().splitlines()[1])["time"]
    reader = RapidOCRProvider(recovery.OCRConfig(max_side_len=1280))
    latest = opened
    row = None
    for index in range(2):
        for channel in ("native", "adb"):
            path = directory/f"{channel}-{index}.png"
            captured = path.stat().st_mtime
            _need(latest < captured <= opened+30)
            latest = captured
            image = read_frame(path, cv2.IMREAD_COLOR)
            observed = log_row(image, reader)
            _need(row is None or row == observed)
            row = observed
            window(end, first_home, captured, row[1])
    totals, minutes, percentage = row
    result = reconcile(evidence["initial"], evidence["result"], evidence["balances"], totals)
    evidence["defense"] = dict(result, ages_minutes=minutes, percentage=percentage)
    return image_at(path), latest


def last_stage(folder):
    if any(folder.glob("siege-*/sample.json")) or (folder/f"{defense.SPECTATOR}-intent.json").exists():
        return defense.SPECTATOR
    return defense.LOG_IDLE


def final_balances(evidence, frame):
    if "spectator" not in evidence:
        return evidence["balances"]
    from .spectator_review import account_loss
    balances = defense.inventory(frame)
    debit = account_loss(evidence["balances"], balances, evidence["spectator"]["defense_total"])
    closing = dict(balances=balances, **debit)
    _need(evidence.get("second_defense", closing) == closing)
    evidence["second_defense"] = closing
    return balances


def closing_home(folder, directory, evidence, refs):
    """Check the new, zero-input connection and all four post-log home images."""
    events = defense.events_for(directory, evidence, refs["last_input"])
    _need(directory.parent == folder and re.fullmatch(ARCHIVE+"-[0-9a-f]{32}", directory.name)
          and [e["kind"] for e in events] == ["session_connected", "observation", "observation"])
    readings = []
    for i in (1, 2):
        frame = defense.native(directory, events[i], i, ARCHIVE)
        adb = directory/f"adb-{i}.png"
        _need(adb.resolve() == adb and events[i-1]["time"] <= adb.stat().st_mtime <= events[i]["time"])
        defense.home(frame, refs["account"], final_balances(evidence, frame))
        recovery._check_home(refs["account"], adb.read_bytes())
        readings.append(dict(native=campaign.digest(frame.screenshot_path), adb=campaign.digest(adb)))
    _need(all(readings[0][name] != readings[1][name] for name in ("native", "adb")))
    return dict(session=directory.name, events=campaign.digest(directory/"events.jsonl"),
                readings=readings, ended=events[-1]["time"])


def receipt(evidence, closing):
    _need(("spectator" in evidence) == ("second_defense" in evidence) == (defense.SPECTATOR in evidence))
    accounting = reconcile(evidence["initial"], evidence["result"], evidence["balances"],
                           evidence["defense"]["defense_total"])
    _need(all(evidence["defense"][k] == v for k, v in accounting.items())
          and evidence["prize"]["item"] == "glowy" and evidence["prize"]["inventory_verified"] is False)
    return dict(kind="interrupted_defense", run=evidence["run"], stage="short-1", passed=False,
                completed=False, paid_searches=1, game_gold=recovery.PRICE, calls=1, deployments=15,
                gems_spent=0, evidence=evidence, closing=closing)


def archive(session, root, evidence, refs):
    """Only a reviewed, new home pair may archive the original pending file, without changing its bytes."""
    run = evidence["run"]
    folder = root/f"review-{run}"
    for i in (1, 2):
        session.check_device()
        _, raw = session.reader.read()
        path = session.directory/f"adb-{i}.png"
        with path.open("xb") as stream:
            stream.write(raw)
        adb = session.recognizer.recognize(path)
        defense.home(adb, refs["account"], final_balances(evidence, adb))
        session.check_device()
        native = session.observe(ARCHIVE)
        defense.home(native, refs["account"], final_balances(evidence, native))
        session.check_device()
    closing = closing_home(folder, session.directory, evidence, refs)
    result = receipt(evidence, closing)
    source = root.parent/"single-pending.json"
    destination = folder/"single-pending.json"
    session.check_device()
    _need(session.action_count == session._input_attempt_generation == 0 and not session._uncertain_input
          and recovery.pending(root, run) == evidence["pending"] and not destination.is_symlink())
    _save(folder/"receipt.json", result)
    _need(campaign.read(folder/"receipt.json") == result and not destination.exists()
          and campaign.digest(source) == evidence["pending"])
    source.rename(destination)
    _need(not source.exists() and campaign.digest(destination) == evidence["pending"])
    return dict(stage=ARCHIVE, run=run, pending=False, original_passed=False, inputs=0, requests=0)


def archived(root, step, run):
    """Replay the immutable failure, chest, defense debit and latest home before accepting a replacement."""
    folder = root/f"review-{run}"
    path = folder/"receipt.json"
    record = campaign.read(path)
    marker = folder/"single-pending.json"
    _need(step == campaign.slice_for("short-1") and campaign.read(marker) == dict(run=run, action="battle")
          and record["kind"] == "interrupted_defense")
    evidence, last = recovery.battle_proof(root, run)
    source = record["evidence"]["recovery_source"]
    _need(re.fullmatch("[a-f0-9]{64}", source))
    evidence.update(pending=campaign.digest(marker), recovery_source=source)
    refs = defense.history(folder, evidence, image_at(last), last_stage(folder), completed=True)
    name = record["closing"]["session"]
    _need(re.fullmatch(ARCHIVE+"-[0-9a-f]{32}", name))
    closing = closing_home(folder, folder/name, evidence, refs)
    _need(record == receipt(evidence, closing))
    return dict(failed=run, source=evidence["source"], receipt=campaign.digest(path), ended=closing["ended"],
                searches=1, gold=recovery.PRICE, retained_cny=step["cny"],
                defense_home=evidence.get("second_defense", evidence)["balances"],
                display=evidence["display"])
