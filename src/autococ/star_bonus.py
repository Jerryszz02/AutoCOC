"""Post-battle Star Bonus on the Chinese 19.32.21 client."""
from __future__ import annotations

from pathlib import Path
import re
import time

import cv2
import numpy as np

from .battle_rewards import _blocked, _button, _exact, _sha256, record_chest_home
from .errors import FlowError
from .home_evidence import home_navigation_verified
from .images import read_frame

VERSION = "19.32.21"
PINS = (549, 604, 662, 718)


def _pin_states(hue, saturation, value):
    gold = ((hue >= 18) & (hue <= 26) & (saturation >= 155) & (value >= 135))
    states = []
    for x in PINS:
        patch = gold[576:630, x-21:x+21].astype(np.uint8)
        components = cv2.connectedComponentsWithStats(patch)[2][1:]
        pins = [(w, h) for _, _, w, h, area in components
                if 24 <= w <= 32 and 29 <= h <= 38 and 370 <= area <= 510]
        if len(pins) == 1:
            states.append(True)
        elif patch.mean() < .045:
            states.append(False)
        else:
            return None
    n = sum(states)
    if states not in ([False]*(4-n) + [True]*n, [True]*n + [False]*(4-n)):
        return None
    return n


def observe_star_bonus(path, ocr, version, baseline):
    """Only recognize the sampled free chest and a single reward continuation."""
    if (version != VERSION or tuple(baseline) != (1280, 720) or not isinstance(ocr, list)
            or any(not isinstance(row, dict) for row in ocr) or _blocked(ocr)):
        return None
    labels = [re.sub(r"\s+", "", str(row.get("text", ""))) for row in ocr]
    if any(re.search(r"宝石|选择|确认|确定|使用|兑换|花费|购买|断开|维护|重试|gem|buy|pay", t, re.I)
           for t in labels):
        return None
    path = Path(path)
    image = read_frame(path)
    if image is None or image.shape[:2] != (1440, 2560):
        return None
    image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    if "跳过开箱动画" in labels:
        from .battle_rewards import free_skip_confirmation
        prompt = free_skip_confirmation(image, ocr, path, _sha256(path), version)
        if prompt is None:
            return None
        return dict(prompt, surface="star_bonus", stage="confirm", remaining=None)
    purple = (h > 125) & (h < 178) & (s > 55)
    if (purple[378:475, :245].mean() < .32 or purple[270:370, 1080:1270].mean() < .12
            or ((s > 145) & (h < 30) & (v > 115))[439:509, 450:825].mean() < .38):
        return None
    pins = _pin_states(h, s, v)
    if pins is None:
        return None
    if pins:
        if (any(t.strip("！!") not in {"点击", "轻点", "普通", "稀有", "史诗", "传奇", "跳过", ""} for t in labels)
                or ((s >= 145) & (h <= 16) & (v > 100))[248:426, 531:735].mean() < .5):
            return None
        stage = "strike"
        button = _button("star_bonus_strike", "胜利之星奖励", (600, 315, 680, 395), .96)
        skip = _exact(ocr, "跳过", (1150, 620, 1230, 685))
        if len(skip) == 1 and pins == 4:
            stage = "skip"
            button = _button("star_bonus_skip", "跳过开箱动画", tuple(skip[0]["bbox"]), skip[0]["confidence"])
    else:
        buttons = _exact(ocr, "继续", (530, 570, 750, 710))
        if len(buttons) != 1 or not any(t and t != "继续" for t in labels):
            return None
        stage = "continue"
        button = _button("star_bonus_continue", "继续", tuple(buttons[0]["bbox"]), buttons[0]["confidence"])
    return {"surface": "star_bonus", "stage": stage, "remaining": pins, "button": button,
            "frame": str(path), "frame_sha256": _sha256(path)}


def _current(session, frame):
    session._validate_snapshot(frame)
    proof = frame.observations.get("battle_reward")
    if (frame.scene != "battle_reward" or not isinstance(proof, dict)
            or proof.get("surface") != "star_bonus" or frame.observations.get("buttons") != [proof.get("button")]
            or proof != observe_star_bonus(
                frame.screenshot_path, frame.observations.get("ocr"), session.client_version,
                session.config.game.baseline_resolution)):
        raise FlowError("胜利之星奖励画面无法复核")
    return proof


def finish_star_bonus(session, frame, evidence, receipt):
    """Each unique stage authorizes one tap. A stalled animation never authorizes another."""
    start = time.monotonic()
    end = start + 75
    receipt.update(kind="battle_chest_ui", source="star_bonus", actions=[], status="pending",
                   returned_home=False, currency_reward_observed=False, reward_inventory_verified=False)
    previous = candidate = None
    for _ in range(24):
        session.check_deadline()
        if time.monotonic() >= end:
            break
        evidence.append(frame.screenshot_path)
        if frame.scene == "village" and home_navigation_verified(frame):
            if previous not in (1, "continue", "confirm"):
                raise FlowError("胜利之星开箱过程尚未确认")
            from .single_round import inventory
            values = inventory(frame)
            confirmed = session.observe("star-bonus-home-confirm")
            evidence.append(confirmed.screenshot_path)
            if (confirmed.screenshot_path == frame.screenshot_path or inventory(confirmed) != values):
                raise FlowError("胜利之星奖励回村余额不稳定")
            record_chest_home(session, [frame, confirmed], receipt, require_currency=False)
            receipt["resources_after"] = values
            session.event("star_bonus_complete", receipt=receipt)
            return confirmed
        if frame.scene == "battle_reward":
            proof = _current(session, frame)
            stage = proof["remaining"] if proof["stage"] == "strike" else proof["stage"]
            frame_id = frame.observations.get("frame_id")
            if not frame_id:
                raise FlowError("胜利之星缺少当前帧标识")
            # The free skip control may fade in several seconds after the chest.
            # Give it a chance to appear before committing to the strike path.
            waiting_for_skip = previous is None and stage == 4 and time.monotonic() - start < 5
            if not waiting_for_skip and stage != previous and candidate and stage == candidate[0]:
                if frame_id == candidate[1] or frame.screenshot_path == candidate[2]:
                    raise FlowError("胜利之星重复使用同一帧")
                if ((previous is None and stage not in (4, "skip"))
                        or (previous == "skip" and stage != "confirm")
                        or (previous == "confirm" and stage != "continue")
                        or (previous == 1 and stage != "continue")
                        or previous == "continue"
                        or (isinstance(previous, int) and previous > 1 and stage != previous - 1)):
                    raise FlowError("胜利之星奖励步骤变化异常")
                if session.pending.action != "battle":
                    raise FlowError("缺少已确认的战斗上下文")
                receipt["actions"].append(proof)
                session.event("star_bonus_action", proof=proof)
                session.tap(frame, proof["button"]["point"], reason=proof["button"]["text"])
                previous = stage
                candidate = None
            else:
                candidate = (stage, frame_id, frame.screenshot_path)
        else:
            candidate = None
            if frame.scene != "unknown":
                raise FlowError("胜利之星奖励遇到非预期页面")
        time.sleep(.6)
        frame = session.observe("star-bonus-next")
    raise FlowError("胜利之星奖励未确认，停止且不重复点击")
