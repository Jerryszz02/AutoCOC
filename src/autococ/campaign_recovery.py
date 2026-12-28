"""Isolated, one-shot reconnect over a reviewed interrupted settlement.

No queue, battle, claim, Back, account switch or model callback is involved.
The original failure, search reservation and pending marker remain in force.
"""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import re
from uuid import uuid4

import cv2

from . import tool_campaign as campaign
from .battle_rewards import _box_in, _score
from .campaign_frames import RUN, verify_frames
from .config import OCRConfig
from .ground_review import GROUND_VETO, support_prefix
from .hybrid_acceptance import Refused, _save
from .hybrid_battle_map import image_at
from .hybrid_samples_capture import _check_home, _Reader
from .preflight import offline
from .queue_lock import run_lock
from .recovery import _require_retry
from .session import GameSession
from .single_round import PRICE, inventory
from .vision import OCRText, ScreenshotRecognizer

STOP = "奖励、弹窗或异常画面，停止验收"
IDLE = r"因为太久没有进行操作[，,]您已断开连接[。.]"
UNSAFE = ("设备|登[录陆]|[账帐][号户]|验证|安全|维护|更新|异地|其他|另一|有人|正在|支付|购买|"
          "价格|充值|封禁|宝石|切换|身份|重试|放弃|选择|确认|¥|￥|[$]|验证码|网络|服务器")
HUD = dict(gold=(1010, 10, 1240, 65), elixir=(1010, 66, 1240, 110), dark_elixir=(1010, 111, 1240, 160))


def _need(ok):
    if not ok:
        raise Refused("未决战斗、结算或重连凭据不符")


def _one(rows, pattern, area):
    matched = [r for r in rows if re.fullmatch(pattern, "".join(r["text"].split()))]
    _need(len(matched) == 1 and .95 <= matched[0]["confidence"] <= 1 and _box_in(matched[0]["bbox"], area))
    return matched[0]


def _gold_row(frame, row, reader):
    """Verify a weak seven-digit total on the dim defeat HUD, never infer it from loot."""
    from .hybrid_samples_capture import _decode

    digits = "".join(row["text"].split())
    _need(.90 <= row["confidence"] < .95 and re.fullmatch("[1-9][0-9]{6}", digits)
          and _box_in(row["bbox"], HUD["gold"]))
    left, top, right, bottom = row["bbox"]
    _need(1090 <= left <= 1120 and 1215 <= right <= 1226 and 20 <= top <= 29 and 45 <= bottom <= 58)
    patch = _decode(frame.screenshot_path.read_bytes())[2*top:2*bottom, 2*left:2*right]
    grey = patch.min(axis=2)
    peak = int(grey.max())
    _need(frame.scene == "unknown" and 124 <= peak <= 132)
    binary = (grey > peak*.8).astype("uint8")*255
    glyphs = sorted((x, y, w, h) for x, y, w, h, area in cv2.connectedComponentsWithStats(binary)[2][1:]
                    if h >= 16 and area >= 75)
    _need(len(glyphs) == 7 and all(0 < x and x+w < grey.shape[1] and 0 < y and y+h < grey.shape[0]
                                  and 7 <= w <= 34 and 24 <= h <= 36 for x, y, w, h in glyphs)
          and max(g[1] for g in glyphs)-min(g[1] for g in glyphs) <= 4)
    for i, (a, b) in enumerate(zip(glyphs, glyphs[1:])):
        gap = b[0]-a[0]-a[2]
        _need(12 <= gap <= 22 if i in (0, 3) else 1 <= gap <= 8)
    for image in (patch, binary):
        rows = reader.provider.recognize_line_image(image)
        _need(len(rows) == 1 and .98 <= rows[0].confidence <= 1 and "".join(rows[0].text.split()) == digits)
    return int(digits)


def _surface(frame, *, reader=None):
    obs = frame.observations
    rows = obs["ocr"]
    _need(not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus"))
          and not re.search(UNSAFE, "".join("".join(r["text"].split()) for r in rows)))
    _one(rows, "失败", (545, 175, 745, 260))
    _one(rows, "领取奖励", (525, 580, 760, 660))
    percent = _one(rows, r"[0-9]{1,2}[%％]", (570, 95, 715, 145))
    value = int("".join(percent["text"].split())[:-1])
    _need(0 <= value < 50)
    balances = {}
    for key, box in HUD.items():
        local = [r for r in rows if _box_in(r["bbox"], box)]
        if reader is not None and key == "gold" and len(local) == 1 and local[0]["confidence"] < .95:
            balances[key] = _gold_row(frame, local[0], reader)
            continue
        digits = _one(local, r"[0-9]{1,9}", box)
        balances[key] = int("".join(digits["text"].split()))
    image = image_at(frame.screenshot_path)
    _need(_score(image, "battle_reward_claim_button", (530, 585, 755, 655)) >= .99)
    return value, balances, image


def settlement(recognizer, path, initial, *, deployed=False):
    """Independently require the native loot digits, row icons, result and credited HUD."""
    frame = recognizer.recognize(path)
    percent, balances, _ = _surface(frame, reader=recognizer if deployed else None)
    _need(frame.scene == "unknown" and not frame.observations["buttons"])
    rows = [OCRText(r["text"], r["confidence"], r["bbox"]) for r in frame.observations["ocr"]]
    data = recognizer._settlement_observation(path, rows, (2560, 1440))
    proof = data["evidence"]
    _need(proof["layout"] == "defeat_with_claim_three_rows_v1"
          and data["stars"] == 0 and data["percentage"] == percent and not data["event_reward"]
          and data["bonus"] == dict.fromkeys(HUD, 0)
          and all(proof["loot"][k]["source"] == "native_digits" and .98 <= proof["loot"][k]["confidence"] <= 1
                  and type(data["loot"][k]) is int and data["loot"][k] >= 0
                  and balances[k] == initial[k]+data["loot"][k]-(PRICE if k == "gold" else 0) for k in HUD))
    return dict(percentage=percent, loot=data["loot"], balances=balances)


def _background(reference, current):
    # The idle dialog darkens, but does not replace, the just-settled battle.
    for x, y, right, bottom in ((1000, 0, 1280, 160), (530, 585, 755, 655), (510, 450, 760, 580),
                                (0, 30, 240, 550), (545, 160, 740, 262), (570, 95, 715, 145)):
        old, now = reference[y:bottom, x:right], current[y:bottom, x:right]
        _need(old.std() > 4 and .36*old.mean() < now.mean() < .44*old.mean()
              and cv2.matchTemplate(now, old, cv2.TM_CCOEFF_NORMED)[0, 0] >= .98)


def idle_point(frame, result, reference):
    percent, balances, image = _surface(frame)
    _need(percent == result["percentage"] and balances == result["balances"])
    _background(reference, image)
    return reload_point(frame)


def reload_point(frame, *, log_dialog=None):
    obs = frame.observations
    _need(frame.scene == "disconnected" and .9 <= frame.confidence <= 1 and len(obs["buttons"]) == 1
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement"))
          and not re.search(UNSAFE, "".join("".join(r["text"].split()) for r in obs["ocr"])))
    _require_retry(frame)
    rows = obs["ocr"]
    dialog = [r for r in rows if _box_in(r["bbox"], (300, 275, 980, 460))]
    titles = [r for r in dialog if _box_in(r["bbox"], (315, 280, 460, 330))]
    _need(len(dialog) == 3 and len(titles) == 1)
    if log_dialog is None:
        _need(.9 <= titles[0]["confidence"] <= 1)
    else:
        # Only for defense history. Compare the title byte-for-byte to the original
        # verified idle overlay, plus the entire dialog interior, not a generic popup.
        image = image_at(frame.screenshot_path)
        title = log_dialog[280:326, 315:453]
        interior = log_dialog[284:447, 321:961]
        _need(.85 <= titles[0]["confidence"] <= 1 and title.std() > 8
              and cv2.norm(title, image[280:326, 315:453], cv2.NORM_INF) == 0
              and cv2.matchTemplate(image[284:447, 321:961], interior, cv2.TM_CCOEFF_NORMED)[0, 0] >= .999)
    _one(rows, IDLE, (315, 330, 690, 380))
    reload = _one(rows, "重新载入游戏", (315, 390, 460, 450))
    button = obs["buttons"][0]
    x, y, right, bottom = reload["bbox"]
    _need(button["text"] == "重新载入游戏" and tuple(button["bbox"]) == tuple(reload["bbox"])
          and list(button["point"]) == [(x+right)//2, (y+bottom)//2])
    return list(button["point"])


def pending(root, run):
    marker = root.parent/"single-pending.json"
    folder = root/f"review-{run}"
    _need(re.fullmatch(RUN, run) and not (root/"active.lock").exists()
          and campaign.read(marker) == dict(run=run, action="battle")
          and folder.resolve() == folder and not (folder/"single-pending.json").exists()
          and not (folder/"receipt.json").exists() and not (root/f"replacement-{run}.json").exists())
    return campaign.digest(marker)


def _full_scout(metrics, call, events):
    """Bind the sole paid target to its usable model reply and full deployment."""
    from .deepseek_protocol import RULE_VERSION
    from .scene import SceneSnapshot
    from .scout_review import _screened
    deploy = metrics["deployment"]
    _need(len(metrics["searches"]) == 1 and not metrics["preflight_rejections"]
          and not metrics.get("star_bonus") and not metrics.get("preflight_retry_error")
          and call["sequence"] == call["opponent"] == 1
          and deploy["completed"] is deploy["verified"] is True)
    search = metrics["searches"][0]
    positions = [i for i, e in enumerate(events) if e["kind"] == "battle_candidate"]
    _need(len(positions) == 1 and positions[0] >= 2)
    i = positions[0]
    view, ready, candidate = events[i-2:i+1]
    _need(view["kind"] == "observation" and view["scene"] == "enemy_village"
          and ready["kind"] == "scout_camera_readiness" and ready["ready"] is True
          and view["frame"] == ready["frame"] == candidate["frame"] == search["frame"] == deploy["evidence"][1]
          and view["frame_number"] == ready["frame_number"] == candidate["frame_number"]
          and ready["battle_id"] == candidate["battle_id"] == metrics["battle_id"]
          and search["candidate"] == 1 and search["search_cost_gold"] == PRICE
          and all(candidate[k] == search[k] for k in ("candidate", "decision", "search_cost_gold"))
          and metrics["selected_target"] == search["decision"]["target"])
    _screened(search, SceneSnapshot(view["scene"], view["confidence"], Path(view["frame"]), view["observations"]),
              1, last=True)
    _need(call["rules"] == RULE_VERSION and "rejected_part" not in call and "schema_rejection" not in call
          and all(type(call[k]) is int for k in ("prompt_tokens", "completion_tokens", "prepared_ms", "first_body_ms",
                                                 "elapsed_ms", "window_ms", "sequence", "opponent"))
          and 0 < call["prompt_tokens"] <= 16384 and 0 < call["completion_tokens"] <= 160
          and call["prepared_ms"] <= call["first_body_ms"] <= call["elapsed_ms"] < call["window_ms"] <= 25000
          and 0 <= deploy["request_sec"] <= deploy["decision_sec"] < deploy["decision_window_sec"] <= 25
          and deploy["request_sec"]+call["elapsed_ms"]/1000 <= deploy["decision_sec"]+.001)
    estimate = Decimal(2*call["prompt_tokens"]+8*call["completion_tokens"])/1_000_000
    _need(0 < estimate == Decimal(str(call["estimated_cny"])) <= campaign.RESERVE_CNY)


def battle_proof(root, run):
    """Reconstruct an interrupted retest. Never infer an input from a balance."""
    _need(re.fullmatch(RUN, run))
    report_path, log = root/f"run-{run}.json", root/run/"events.jsonl"
    review = root/f"review-{run}"
    report = campaign.read(report_path)
    summary = campaign.read(review/"summary.json")
    proof = report["provenance"]
    launch, trial = report["task_results"]
    m = trial["metrics"]
    deployed = trial["reason"] == STOP and "deployment_error" not in m
    matches = [p for p in root.glob("retested-*.json") if campaign.read(p).get("run") == run]
    _need(len(matches) == 1)
    stage = campaign.read(matches[0])["stage"] if deployed else "short-1"
    _need(re.fullmatch("short-[1-4]", stage) and campaign.read(matches[0]) == dict(stage=stage, run=run, passed=False))
    previous = matches[0].stem.removeprefix("retested-")
    _need(re.fullmatch(RUN, previous) and previous != run
          and campaign.read(root/f"{stage}.reserved.json") == campaign.slice_for(stage))
    claim = campaign.read(root/f"replacement-{previous}.json")
    inputs = 24
    if deployed:
        gestures = m["deployment"]["minimum_zoom"]["gesture_count"]
        _need(type(gestures) is int and 1 <= gestures <= 4)
        inputs += gestures
    _need(claim == campaign._replacement(root, campaign.slice_for(stage), previous,
                                         claim["reviewed"], claim["source"])
          and claim["source"] == proof["source_fingerprint_sha256"] and not proof["errors"]
          and summary["run"] == report["run_id"] == run and report["events_path"] == str(log)
          and summary["events_sha256"] == campaign.digest(log) and summary["report_sha256"] == campaign.digest(report_path)
          and not summary["unknown_inputs"] and not summary["unpaired"]
          and summary["returned_inputs"] == list(range(1, inputs+1)) and report["mode"] == "live"
          and report["profile"] == "daily" and report["failures"] == 1
          and report["battles_completed"] == report["goals_completed"] == 0)
    summary_round = proof["single_round"]
    initial = summary_round["initial"]
    _need(summary_round["completed"] == ["launch"] and summary_round["core_complete"] is False
          and summary_round["final"] is None and launch["task"] == "launch" and launch["status"] == "succeeded"
          and (trial["task"], trial["status"]) == ("trial", "failed")
          and (deployed or trial["reason"] == m["deployment_error"] == GROUND_VETO)
          and m["strategy"] == "edrag_hybrid" and m["receipt_kind"] == "battle"
          and m["resources_before"] == initial and m["inventory_reconciled"] is False
          and m["settlement_observed"] is None and not m.get("returned_home") and not m.get("battle_reward")
          and m["search_count"] == 1 and m["search_cost_gold"] == m["confirmed_search_cost_gold"] == PRICE
          and m["search_cost_elixir"] == m["search_cost_dark_elixir"] == 0)
    records = proof["hybrid_ai"]["records"]
    campaign._scout_call(records, m["deployment"], m, offensive_actions=17 if deployed else 15)
    _need(records[0]["sequence"] == records[0]["opponent"] == 1)
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    verify_frames(root/run, events)
    views = [e for e in events if e["kind"] == "observation"]
    controls = [e for e in events if e["kind"] not in {"observation", "session_connected", "single_checkpoint",
                                                      "task_result", "battle_candidate", "scout_camera_readiness"}]
    first = events[0]
    _need(first["kind"] == "session_connected" and first["transport"] == "mumu_native"
          and (first["client_version"], first["client_version_code"]) == ("19.32.21", 190032022)
          and not first["launch_requested"] and not first["launch_issued"]
          and all(e["run"] == run for e in events) and all(e["battle_id"] == m["battle_id"] for e in controls)
          and all(a["time"] <= b["time"] for a, b in zip(events, events[1:]))
          and [e["kind"] for e in events[-3:]] == ["observation", "acceptance_stop", "task_result"]
          and views[-1]["scene"] == "unknown" and views[0]["scene"] == "village")
    home = Path(views[0]["frame"])
    _check_home(campaign.reference_home().read_bytes(), home.read_bytes())
    rec = ScreenshotRecognizer(OCRConfig(max_side_len=1280))
    rec.client_version = "19.32.21"
    _need(inventory(rec.recognize(home)) == initial)
    if deployed:
        _need(not first["reused_foreground"] and len([e for e in events if e["kind"] == "session_connected"]) == 1)
        _full_scout(m, records[0], events)
    audit = support_prefix(root, run, m, views, controls, deployed=deployed)
    _need(audit.input_id == inputs and len(audit.controls) == 1 and audit.take("acceptance_stop")["reason"] == STOP)
    last = Path(views[-1]["frame"])
    result = settlement(rec, last, initial, deployed=deployed)
    evidence = dict(run=run, source=claim["source"], report=summary["report_sha256"], events=summary["events_sha256"],
                    display=[first["logical_display_id"], str(first["physical_display_id"])], initial=initial,
                    ground_frames=audit.hashes, settlement=campaign.digest(last), result=result)
    if deployed:
        evidence.update(stage=stage, deployments=17, claim=campaign.digest(root/f"replacement-{previous}.json"),
                        retest=campaign.digest(matches[0]))
    return evidence, last


class ReconnectSession(GameSession):
    single_round = True

    def check_device(self):
        self.check_deadline()
        target = self.reader.binding[0]
        _need(self.native is not None and not self.native.closed and self.capture.adb is self.reader.adb
              and self.capture.serial == self.reader.serial and self.reader.binding == self.reader._binding()
              and (self.client_version, self.client_version_code) == ("19.32.21", 190032022)
              and (self.capture.input_display_id, self.capture.screenshot_display_id)
              == (target.logical_id, target.physical_id)
              and self.expected == [target.logical_id, str(target.physical_id)])

    def _validate_snapshot(self, snapshot):
        self.check_device()
        _need(self.action_count == self._input_attempt_generation == 0
              and tuple(snapshot.observations["source_resolution"]) == (2560, 1440))
        super()._validate_snapshot(snapshot)

    def tap(self, snapshot, point, *, reason):
        _need(reason == "Reload verified idle interruption over settlement"
              and snapshot is self.last_snapshot and point == self.authorized_point)
        super().tap(snapshot, point, reason=reason)


def reconnect(session, root, evidence, reference, *, stage="idle"):
    from .campaign_chest import chest_idle_point
    _need(stage in ("idle", "chest-idle"))
    run = evidence["run"]
    folder = root/f"review-{run}"
    frames = []
    for _ in range(2):
        session.check_device()
        frame = session.observe(stage)
        point = (idle_point(frame, evidence["result"], reference) if stage == "idle"
                 else chest_idle_point(frame, reference))
        session._validate_snapshot(frame)
        frames.append(dict(sha256=campaign.digest(frame.screenshot_path), point=point,
                           captured=frame.observations["observed_at_monotonic"]))
    _need(frames[0]["sha256"] != frames[1]["sha256"] and frames[0]["point"] == frames[1]["point"]
          and 0 < frames[1]["captured"]-frames[0]["captured"] < 15
          and pending(root, run) == evidence["pending"])
    intent = dict(evidence=evidence, session=session.directory.name, frames=frames)
    # Exclusive and durable before transport. The marker also blocks a retry after an unknown outcome.
    _save(folder/f"{stage}-intent.json", intent)
    session.authorized_point = point.copy()
    session.tap(frame, point, reason="Reload verified idle interruption over settlement")
    _need(session.action_count == 1 and not session._uncertain_input and pending(root, run) == evidence["pending"])
    _save(folder/f"{stage}-returned.json", dict(intent=campaign.digest(folder/f"{stage}-intent.json"),
                                               events=campaign.digest(session.events_path)))
    return dict(stage="recover-idle" if stage == "idle" else stage, run=run, reloaded_once=True, pending=True, inputs=1)


def run(path, reviewed, *, live, check_ledger, stage="recover-idle"):
    from . import campaign_chest, campaign_defense, defense_review
    archive = stage == defense_review.ARCHIVE
    defense = archive or stage in campaign_defense.STAGES
    _need(defense or stage in ("recover-idle", "chest-idle", campaign_chest.RESULT, *campaign_chest.STAGES))
    _need(reviewed and re.fullmatch(RUN, reviewed) and live != check_ledger)
    root = campaign.directory()
    config, _ = campaign.prior._config(path, "board", live=live, allow_redacted=False)
    config = replace(config, runtime=replace(config.runtime, report_dir=root, screenshot_dir=root/"frames"))
    checks = offline(config)
    _need(checks["blockers"] == ["存在未核清的操作"] and checks["fingerprint"])
    campaign.historical(campaign.prior._campaign_directory())
    with run_lock():
        marker = pending(root, reviewed)
        folder = root/f"review-{reviewed}"
        if stage == "recover-idle":
            _need(not any((folder/name).exists() for name in ("idle-intent.json", "idle-returned.json")))
        evidence, last = battle_proof(root, reviewed)
        _need(not defense or "deployments" not in evidence)
        evidence.update(pending=marker, recovery_source=checks["fingerprint"])
        reference = image_at(last)
        if defense:
            previous = campaign_defense.history(folder, evidence, reference,
                                               defense_review.last_stage(folder) if archive else stage,
                                               completed=archive)
        elif stage != "recover-idle":
            previous = campaign_chest.previous(folder, evidence, stage, reference)
        if not live:
            return dict(stage=stage, mode="dry-run", pending=True, device=False,
                        inputs=0, requests=0, checks=dict(blockers=[]))
        reader = _Reader(config)
        kind = ReconnectSession if stage in ("recover-idle", "chest-idle") else campaign_chest.ChestSession
        if stage == campaign_chest.RESULT:
            kind = campaign_chest.ResultSession
        if defense:
            kind = campaign_defense.DefenseSession
        label = "idle" if stage == "recover-idle" else stage
        session = kind.connect(config, reader.adb, reader.serial, folder/f"{label}-{uuid4().hex}", launch=False)
        try:
            session.reader = reader
            session.expected = evidence["display"]
            if archive:
                return defense_review.archive(session, root, evidence, previous)
            if defense:
                return campaign_defense.inspect(session, root, evidence, stage, previous)
            if stage == "recover-idle":
                return reconnect(session, root, evidence, reference)
            if stage == "chest-idle":
                return reconnect(session, root, evidence, previous, stage=stage)
            if stage == campaign_chest.RESULT:
                return campaign_chest.continue_result(session, root, evidence, previous)
            return campaign_chest.strike(session, root, evidence, stage, previous)
        finally:
            session.close()
