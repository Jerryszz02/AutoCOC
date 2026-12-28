"""One reviewed idle reload between campaigns, never a paid continuation."""
from dataclasses import replace
import json
import re
from uuid import uuid4

from . import campaign_defense as defense, campaign_recovery as recovery, tool_campaign as campaign
from .campaign_recovery import _need
from .hybrid_acceptance import _save
from .hybrid_battle_map import image_at
from .hybrid_samples_capture import _Reader
from .queue_lock import live_guard, run_lock

STAGE = "home-idle"
LIST = "list-idle"
REASON = "Reload idle over reviewed home with no outstanding action"
NETWORK_REASON = "Retry verified server disconnect over reconciled scout return"
NETWORK_BODY = r"(?:您已)?与服务器失去连接[。.！!，,]请检查您的网络连接[，,]?(?:并|后|然后)?(?:重试|再次尝试|再试一次|重新尝试|再试)[。.！!]?"
LIST_REASON = "Reload idle over reviewed event list after a zero-input exit check"


def _list_available(root, reviewed):
    _need(re.fullmatch(campaign.RUN, reviewed) and not (root/"active.lock").exists()
          and not (root.parent/"single-pending.json").exists()
          and not any((root/f"{LIST}-{reviewed}-{suffix}.json").exists() for suffix in ("intent", "returned")))
    path = root/f"run-{reviewed}.json"
    _need(path.resolve() == path and path.is_file())
    cutoff = path.stat().st_mtime_ns
    _need(all(p == root/f"exit-{reviewed}/events.jsonl" or p.stat().st_mtime_ns < cutoff
              for p in root.glob("exit-*/events.jsonl")))
    for pattern in ("readonly-*.json", "run-*.json", "replacement-*.json", "retested-*.json", "*-intent.json"):
        _need(all(p == path or p.stat().st_mtime_ns < cutoff for p in root.glob(pattern)))


def list_proof(root, reviewed):
    """A rejected exit observation is never permission to repeat an input."""
    _list_available(root, reviewed)
    point, conn, initial = campaign._board_detail_proof(root, reviewed, listing=True)
    report = root/f"run-{reviewed}.json"
    original = root/reviewed/"events.jsonl"
    last = json.loads(original.read_bytes().splitlines()[-1])
    folder = root/f"exit-{reviewed}"
    display = [conn["logical_display_id"], str(conn["physical_display_id"])]
    events = defense.events_for(folder, dict(display=display), last["time"])
    _need(len(events) == 3 and not events[0]["reused_foreground"])
    rec = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
    rec.client_version = "19.32.21"
    images = []
    for i, label in enumerate(("games-list-resume", "games-list-resume-confirm"), 1):
        frame = defense.native(folder, events[i], i, label)
        _need(campaign._list_exit_target(frame, initial, provider=rec.provider) == point)
        images.append(campaign.digest(frame.screenshot_path))
    _need(images[0] != images[1])
    return dict(display=display, reviewed=reviewed, balances=initial, report=campaign.digest(report),
                events=campaign.digest(original), exit_events=campaign.digest(folder/"events.jsonl"),
                images=images), frame


def _scout_origin(root, reviewed, record):
    """Only a reviewed, zero-placement short retest can supply this HOME proof."""
    from .returned_ground import _origin

    _need("kind" not in record and record.get("scout_frames") and record["run"] == reviewed
          and record["paid_searches"] in (1, 2) and record["deployments"] == record["gems_spent"] == 0
          and record["passed"] is record["completed"] is False)
    report = root/f"run-{reviewed}.json"
    _need(record["report_sha256"] == campaign.digest(report))
    source = campaign.read(report)["provenance"]["source_fingerprint_sha256"]
    stage, origin = _origin(root, reviewed, source, short_retest=True)
    _need(stage == record["stage"])
    return origin


def scout_home(root, reviewed, checked, *, recognize):
    """Rebuild the independent closing pairs without modifying the archived receipt."""
    from .returned_ground import _closing

    folder = root/f"review-{reviewed}"
    receipt = folder/"receipt.json"
    record = campaign.read(receipt)
    origin = _scout_origin(root, reviewed, record)
    _need(checked["failed"] == reviewed and checked["receipt"] == campaign.digest(receipt)
          and checked["searches"] == record["paid_searches"] and checked["gold"] == record["game_gold"]
          and (checked.get("no_lines") or checked.get("skipped") or checked.get("rejected_reply")))
    log = root/reviewed/"events.jsonl"
    _need(log.resolve() == log and campaign.digest(log) == record["events_sha256"])
    conn = json.loads(log.read_bytes().splitlines()[0])
    display = [conn["logical_display_id"], str(conn["physical_display_id"])]
    closing = _closing(folder, display, checked["ended"], campaign.reference_home().read_bytes(),
                       record["final"], recognize=recognize)
    path = folder/closing["session"]/"frames"/"00002-home.png"
    _need(closing["home"] == record["home"] and closing["ended"] <= receipt.stat().st_mtime
          and path.resolve() == path and campaign.digest(path) == closing["native"][-1])
    info = dict(display=display, reviewed=reviewed, receipt=checked["receipt"], balances=record["final"],
                events=closing["events"], scout_origin=origin, closed=closing["ended"], native=closing["native"])
    return info, image_at(path)


def available(root, reviewed, *, after_reload=False):
    returned = re.fullmatch(campaign.RUN, reviewed)
    _need((returned or re.fullmatch("[0-9a-f]{32}", reviewed))
          and not (root/"active.lock").exists() and not (root.parent/"single-pending.json").exists()
          and all((root/f"{STAGE}-{reviewed}-{suffix}.json").exists() == after_reload
                  for suffix in ("intent", "returned")))
    path = root/f"readonly-{reviewed}.json"
    if returned:
        from .returned_ground import KINDS, SHORT_RETURNS
        folder = root/f"review-{reviewed}"
        _need(not (root/f"replacement-{reviewed}.json").exists())
        if not (folder/"receipt.json").exists():
            from .campaign_launch_stop import review
            stage, failed, _ = review(root, reviewed)
            origin = failed["launch_stop"]["origin"]
            record = campaign.read(folder/"summary.json")
        elif "kind" in (record := campaign.read(folder/"receipt.json")):
            _need(record["kind"] in KINDS and record["run"] == reviewed)
            origin = record["origin"]
            stage = record["stage"] if record["kind"] in SHORT_RETURNS else "short-1"
        else:
            origin = _scout_origin(root, reviewed, record)
            stage = record["stage"]
        _need(re.fullmatch(campaign.RUN, origin["previous"]))
        path = root/f"retested-{origin['previous']}.json"
        _need(re.fullmatch("short-[1-4]", stage) and campaign.read(path) == dict(run=reviewed, stage=stage, passed=False)
              and campaign.digest(path) == origin["result"])
    cutoff = path.stat().st_mtime_ns
    for pattern in ("readonly-*.json", "run-*.json", "replacement-*.json", "retested-*.json"):
        for other in root.glob(pattern):
            if other == path:
                continue
            modified = other.stat().st_mtime_ns
            if modified < cutoff:
                continue
            # Windows can stamp the report and its result in the same tick.
            # Only the archived report bound to this exact result may tie.
            _need(returned and modified == cutoff and other == root/f"run-{reviewed}.json"
                  and other.resolve() == other and other.is_file()
                  and campaign.digest(other) == record.get("report_sha256"))


def proof(root, reviewed, *, after_reload=False):
    available(root, reviewed, after_reload=after_reload)
    if re.fullmatch(campaign.RUN, reviewed):
        from .returned_ground import archived
        folder = root/f"review-{reviewed}"
        if not (folder/"receipt.json").exists():
            from .campaign_launch_stop import home_info, review
            _, failed, ref = review(root, reviewed, recognize=True)
            return home_info(failed), ref
        record = campaign.read(folder/"receipt.json")
        if "kind" not in record:
            checked = campaign._failed_scout(root, campaign.slice_for(record["stage"]), reviewed)
            return scout_home(root, reviewed, checked, recognize=True)
        checked = archived(root, campaign.slice_for(record["stage"]), reviewed)
        _need(campaign.digest(folder/"receipt.json") == checked["receipt"])
        closing = record["closing"]
        path = folder/closing["session"]/"frames"/"00002-home.png"
        _need(campaign.digest(path) == closing["native"][-1])
        return dict(display=checked["display"], reviewed=reviewed, receipt=checked["receipt"],
                    balances=checked["closing_home"], events=closing["events"]), image_at(path)
    path = root/f"readonly-{reviewed}.json"
    data = campaign.read(path)
    _need(re.fullmatch("[0-9a-f]{64}", data["source"]))
    campaign._check_sample(root, reviewed, data["source"])
    directory = root/f"readonly-{reviewed}"
    log = directory/"events.jsonl"
    _need(log.resolve() == log)
    connection = json.loads(log.read_bytes().splitlines()[0])
    info = dict(display=[connection["logical_display_id"], str(connection["physical_display_id"])],
                reviewed=reviewed, readonly=campaign.digest(path), events=campaign.digest(log))
    events = defense.events_for(directory, info, 0)
    _need(len(events) == 3 and events[-1]["time"] <= path.stat().st_mtime
          and not connection["reused_foreground"])
    account = campaign.reference_home().read_bytes()
    rec = recovery.ScreenshotRecognizer(recovery.OCRConfig(max_side_len=1280))
    rec.client_version = "19.32.21"
    for i in (1, 2):
        native = defense.native(directory, events[i], i, "readonly")
        adb = root/f"readonly-{reviewed}-{i-1}.png"
        _need(adb.resolve() == adb and native.scene == "village")
        for image in (native.screenshot_path, adb):
            snap = rec.recognize(image)
            balances = recovery.inventory(snap)
            defense.home(snap, account, balances)
            _need(balances == native.observations["resources"] == info.setdefault("balances", balances))
    return info, image_at(native.screenshot_path)


def _shaded_icon(image, reference):
    """Verify the fixed rim and the versioned Home icon when its center animates."""
    import cv2
    from .home_evidence import CURRENT_ICON_FILES
    from .images import read_template

    defense.match(image, reference, ((32, 581, 43, 667), (121, 581, 140, 667), (43, 677, 122, 690)), dim=True)
    name = "village_home_battle_18_647_5.png"
    _need(name in CURRENT_ICON_FILES["19.32.21"])
    folder = campaign.ROOT/"assets"/"catalogs"
    icon = read_template(folder/name)
    other = read_template(folder/"village_builder_attack.png")
    _need(icon is not None and icon.shape == (75, 75, 3) and other is not None and other.std() > 8)
    for view, brightness in ((reference, 1.), (image, .40)):
        patch = view[570:700, 25:145].astype("float32")/brightness
        error, _, offset, _ = cv2.minMaxLoc(cv2.matchTemplate(patch, icon.astype("float32"), cv2.TM_SQDIFF_NORMED))
        competing = cv2.minMaxLoc(cv2.matchTemplate(patch, other.astype("float32"), cv2.TM_CCOEFF_NORMED))[1]
        _need(offset == (20, 21) and 0 <= error <= .07 and 1-error-competing >= .10)


def _home_background(frame, reference):
    image = image_at(frame.screenshot_path)
    defense.match(image, reference, ((120, 51, 240, 84), (1090, 17, 1225, 154), (1090, 164, 1225, 201)), dim=True)
    try:
        defense.match(image, reference, ((44, 585, 121, 667),), dim=True)
    except recovery.Refused:
        _shaded_icon(image, reference)


def target(frame, reference):
    point = recovery.reload_point(frame)
    _home_background(frame, reference)
    return point


def _network_target(frame, reference):
    campaign._network_dialog(frame)
    obs = frame.observations
    _need(not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("settlement", "star_bonus", "request_dialog"))
          and tuple(obs.get("source_resolution", ())) == (2560, 1440)
          and tuple(obs.get("baseline_resolution", ())) == (1280, 720))
    rows = obs["ocr"]
    dialog = [r for r in rows if recovery._box_in(r["bbox"], (300, 275, 980, 460))]
    _need(len(dialog) == 3)
    recovery._one(rows, "连接中断", (315, 280, 460, 330))
    body = recovery._one(rows, NETWORK_BODY, (315, 330, 975, 380))
    retry = recovery._one(rows, "重试", (315, 390, 460, 450))
    _need(body["confidence"] >= .98 and not any(
        re.search(recovery.UNSAFE, "".join(r["text"].split())) for r in rows if r is not body and r is not retry))
    button, = obs["buttons"]
    x, y, r, b = retry["bbox"]
    point = [(x+r)//2, (y+b)//2]
    _need(button["text"] == "重试" and .95 <= button["confidence"] <= 1
          and tuple(button["bbox"]) == tuple(retry["bbox"]) and list(button["point"]) == point)
    _home_background(frame, reference)
    return point


def home_action(frame, reference, info):
    if "launch_stop" in info:
        if info["launch_stop"]["network"]:
            return _network_target(frame, reference), NETWORK_REASON
        return target(frame, reference), REASON
    if "scout_origin" in info and any(b.get("text") == "重试" for b in frame.observations.get("buttons", ())):
        return _network_target(frame, reference), NETWORK_REASON
    return target(frame, reference), REASON


class IdleSession(recovery.ReconnectSession):
    reason = REASON

    def tap(self, snapshot, point, *, reason):
        _need(reason == self.reason and snapshot is self.last_snapshot and snapshot.scene == "disconnected"
              and point == self.authorized_point)
        recovery.GameSession.tap(self, snapshot, point, reason=reason)


def _list_copy(frame):
    """Identify a single already-visible noninteractive description below the dialog."""
    rows = frame.observations["ocr"]
    hits = [row for row in rows if re.search(recovery.UNSAFE, "".join(row["text"].split()))]
    _need(len(hits) == 1 and re.findall(recovery.UNSAFE, "".join("".join(row["text"].split())
                                                               for row in rows)) == ["正在"])
    row = hits[0]
    text = "".join(row["text"].split())
    l, t, r, b = row["bbox"]
    _need(len(text) == 23 and re.findall(recovery.UNSAFE, text) == ["正在"]
          and .98 <= row["confidence"] <= 1 and 568 <= l <= 572 and 524 <= t <= 528
          and 1030 <= r <= 1035 and 552 <= b <= 556)
    return row


def list_target(frame, reference):
    from .recovery import _require_retry
    _require_retry(frame)
    old, background = _list_copy(reference), _list_copy(frame)
    _need(background["text"] == old["text"])
    defense.match(image_at(frame.screenshot_path), image_at(reference.screenshot_path),
                  ((120, 51, 240, 84), (1090, 17, 1225, 154), (1090, 164, 1225, 201),
                   (590, 25, 683, 80), (205, 270, 300, 310), (570, 526, 1032, 554)), dim=True)
    # Keep the original frame intact for session validation and input. Only the
    # verified passive row is outside the dialog's text check.
    other = [row for row in frame.observations["ocr"] if row is not background]
    return recovery.reload_point(replace(frame, observations=dict(frame.observations, ocr=other)))


def reload_once(session, root, info, reference, *, stage=STAGE):
    _need(stage in (STAGE, LIST))
    reviewed = info["reviewed"]
    items = []
    reasons = []
    for _ in range(2):
        session.check_device()
        frame = session.observe(stage)
        session._validate_snapshot(frame)
        point, reason = ((list_target(frame, reference), LIST_REASON) if stage == LIST
                         else home_action(frame, reference, info))
        reasons.append(reason)
        items.append(dict(point=point, sha256=campaign.digest(frame.screenshot_path),
                          captured=frame.observations["observed_at_monotonic"]))
    point = defense.pair(items)
    _need(reasons[0] == reasons[1])
    if stage == LIST:
        _list_available(root, reviewed)
        _need(info["report"] == campaign.digest(root/f"run-{reviewed}.json")
              and info["events"] == campaign.digest(root/reviewed/"events.jsonl")
              and info["exit_events"] == campaign.digest(root/f"exit-{reviewed}/events.jsonl")
              and info["images"] == [campaign.digest(root/f"exit-{reviewed}/frames/{i:05}-{label}.png")
                                     for i, label in enumerate(("games-list-resume", "games-list-resume-confirm"), 1)])
    else:
        available(root, reviewed)
        if "launch_stop" in info:
            from .campaign_launch_stop import home_info, review
            _, failed, _ = review(root, reviewed)
            _need(home_info(failed) == info)
        if "scout_origin" in info:
            path = root/f"review-{reviewed}/receipt.json"
            _need(info["receipt"] == campaign.digest(path)
                  and info["scout_origin"] == _scout_origin(root, reviewed, campaign.read(path)))
    path = root/f"{stage}-{reviewed}-intent.json"
    _save(path, dict(evidence=info, session=session.directory.name, frames=items))
    session.authorized_point = point.copy()
    session.reason = reasons[0]
    session.tap(frame, point, reason=reasons[0])
    _need(session.action_count == 1 and not session._uncertain_input)
    _save(root/f"{stage}-{reviewed}-returned.json",
          dict(intent=campaign.digest(path), events=campaign.digest(session.events_path)))
    return dict(stage=stage, inputs=1, requests=0, reloaded_once=True, needs_new_readonly=True)


def run(path, reviewed, *, live, check_ledger, stage=STAGE):
    _need(reviewed and live != check_ledger and stage in (STAGE, LIST))
    root = campaign.directory()
    config, _ = campaign.prior._config(path, "board", live=live, allow_redacted=False)
    config = replace(config, runtime=replace(config.runtime, report_dir=root, screenshot_dir=root/"frames"))
    checks = recovery.offline(config)
    _need(not checks["blockers"] and checks["fingerprint"])
    campaign.historical(campaign.prior._campaign_directory())
    with live_guard(config) if live else run_lock():
        info, reference = list_proof(root, reviewed) if stage == LIST else proof(root, reviewed)
        if not live:
            return dict(stage=stage, device=False, inputs=0, requests=0, checks=dict(blockers=[]))
        reader = _Reader(config)
        session = IdleSession.connect(config, reader.adb, reader.serial, root/f"{stage}-{uuid4().hex}", launch=False)
        try:
            session.reader = reader
            session.expected = info["display"]
            session.reason = LIST_REASON if stage == LIST else REASON
            return reload_once(session, root, info, reference, stage=stage)
        finally:
            session.close()
