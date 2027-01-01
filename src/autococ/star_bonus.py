"""Post-battle Star Bonus on the Chinese 19.32.21 client."""
from __future__ import annotations

from pathlib import Path
import re
import time

import cv2
import numpy as np

from .battle_rewards import _blocked, _box_in, _button, _exact, _sha256, record_chest_home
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
    if states not in ([False] * (4 - n) + [True] * n, [True] * n + [False] * (4 - n)):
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
    if any(label.rstrip("!！") == "已收到胜利之星奖励" for label in labels):
        # Resources on this receipt go to the Treasury and the Blacksmith,
        # never to the main-village loot ledger.
        titles = [row for text in ("已收到胜利之星奖励", "已收到胜利之星奖励！", "已收到胜利之星奖励!")
                  for row in _exact(ocr, text, (455, 120, 815, 188))]
        treasury = _exact(ocr, "胜利之星奖励会运送到您的宝库中。", (465, 325, 810, 375))
        smith = _exact(ocr, "矿石会运送到铁匠铺", (535, 410, 745, 465))
        claim = _exact(ocr, "领取", (605, 533, 720, 596))
        if (not all(len(group) == 1 for group in (titles, treasury, smith, claim))
                or labels.count("领取") != 1 or any(
                    _box_in(row.get("bbox"), (535, 526, 744, 609)) and row != claim[0] for row in ocr)):
            return None
        stars = cv2.connectedComponentsWithStats(((s < 50) & (v >= 215)).astype(np.uint8))[2][1:]
        centers = sorted(x + width // 2 for x, y, width, height, area in stars
                         if 172 <= y <= 190 and 96 <= width <= 116 and 88 <= height <= 108
                         and 4100 <= area <= 5200)
        green = (h > 30) & (h < 60) & (s > 90) & (v > 170)
        red = (h < 15) & (s > 150) & (v > 150)
        if (len(centers) != 5 or any(abs(a - b) > 12 for a, b in zip(centers, (397, 522, 644, 760, 883)))
                or green[538:592, 553:724].mean() < .55 or red[543:587, 555:602].mean() < .25):
            return None
        return {"surface": "star_bonus", "stage": "claim", "remaining": None,
                "button": _button("star_bonus_claim", "领取胜利之星奖励", tuple(claim[0]["bbox"]),
                                  claim[0]["confidence"]),
                "frame": str(path), "frame_sha256": _sha256(path)}
    if "跳过开箱动画" in labels:
        from .battle_rewards import free_skip_confirmation
        prompt = free_skip_confirmation(image, ocr, path, _sha256(path), version)
        if prompt is None:
            return None
        return dict(prompt, surface="star_bonus", stage="confirm", remaining=None)
    if "物品已运送到临时仓库。" in labels:
        message = _exact(ocr, "物品已运送到临时仓库。", (425, 505, 850, 578))
        buttons = _exact(ocr, "继续", (560, 580, 710, 650))
        titles = [text for text, row in zip(labels, ocr)
                  if (text == "2倍战斗糕点" or re.fullmatch(r"[一-龥]{2,12}", text))
                  and _exact([row], text, (425, 98, 850, 175))]
        green = (h > 30) & (h < 60) & (s > 90) & (v > 170)
        wood = (h >= 9) & (h <= 27) & (s >= 120) & (v > 100)
        skip = _exact(ocr, "跳过", (1150, 620, 1230, 685))
        if (len(skip) > 1 or len(labels) != 3 + len(skip)
                or len(titles) != 1 or len(buttons) != 1 or len(message) != 1
                or green[588:646, 530:726].mean() < .6 or wood[440:488, 405:854].mean() < .55):
            return None
        return {"surface": "star_bonus", "stage": "continue", "remaining": 0,
                "item": titles[0], "storage": "temporary",
                "button": _button("star_bonus_continue", "继续", tuple(buttons[0]["bbox"]), buttons[0]["confidence"]),
                "frame": str(path), "frame_sha256": _sha256(path)}
    purple = (h > 125) & (h < 178) & (s > 55)
    if (purple[378:475, :245].mean() < .32 or purple[270:370, 1080:1270].mean() < .12
            or ((s > 145) & (h < 30) & (v > 115))[439:509, 450:825].mean() < .38):
        return None
    pins = _pin_states(h, s, v)
    if pins is None:
        return None
    if pins:
        # The first empty rolling-pin icon sometimes reads as 小.
        captions = [t for t, row in zip(labels, ocr) if not (
            pins in (1, 2) and t == "小" and _box_in(row.get("bbox"), (510, 555, 585, 650))
            and type(row.get("confidence")) in (float, int) and 0 <= row["confidence"] < .9)]
        if (any(t.strip("！!") not in {"点击", "轻点", "普通", "稀有", "史诗", "传奇", "跳过", ""} for t in captions)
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
        if (len(buttons) != 1 or labels.count("继续") != 1
                or not any(t and t != "继续" for t in labels)):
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


def bonus_step(proof):
    stage = proof["stage"]
    if stage == "strike":
        remaining = proof["remaining"]
        if type(remaining) is int and 1 <= remaining <= 4:
            return remaining
    elif stage in ("claim", "skip", "confirm", "continue"):
        return stage
    raise FlowError("无法核实胜利之星步骤")


def follows(previous, stage):
    if previous in (None, "claim"):
        return stage in (4, "skip") or previous is None and stage == "claim"
    if type(previous) is int and 2 <= previous <= 4:
        return stage == previous - 1
    if previous == "skip":
        return stage == "confirm"
    return (previous == "confirm" or type(previous) is int and previous == 1) and stage == "continue"


def finish_star_bonus(session, frame, evidence, receipt, *, previous=None):
    """Each unique stage authorizes one tap. A stalled animation never authorizes another."""
    end = time.monotonic() + 75
    receipt.update(kind="battle_chest_ui", source="star_bonus", actions=[], status="pending",
                   returned_home=False, currency_reward_observed=False, reward_inventory_verified=False)
    candidate = chest_seen = None
    for _ in range(32):
        session.check_deadline()
        if time.monotonic() >= end:
            break
        evidence.append(frame.screenshot_path)
        if frame.scene == "village" and home_navigation_verified(frame):
            # A transient HOME can precede the star chest. Do not credit it
            # as a finished return and never reissue the claim.
            if previous == "claim" and getattr(session, "live_timeline", False) is True:
                candidate = None
                time.sleep(.6)
                frame = session.observe("star-bonus-transition")
                continue
            if previous not in (1, "continue", "confirm"):
                raise FlowError("胜利之星开箱过程尚未确认")
            from .single_round import inventory
            # The first Home after Continue can have counters still sliding
            # in from the right. Only retry observations, never the reward tap.
            if getattr(session, "live_timeline", False) is True:
                for _ in range(2):
                    try:
                        inventory(frame)
                        break
                    except FlowError:
                        if not home_navigation_verified(frame):
                            raise
                        time.sleep(.5)
                        frame = session.observe("star-home-counters")
                        evidence.append(frame.screenshot_path)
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
            stage = bonus_step(proof)
            frame_id = frame.observations.get("frame_id")
            if not frame_id:
                raise FlowError("胜利之星缺少当前帧标识")
            # The free skip control may fade in several seconds after the chest.
            # Give it a chance to appear before committing to the strike path.
            if stage == 4 and chest_seen is None:
                chest_seen = time.monotonic()
            waiting_for_skip = (previous in (None, "claim") and stage == 4
                                and time.monotonic() - chest_seen < 5)
            identity = (stage, proof.get("item"), proof.get("storage"))
            if not waiting_for_skip and stage != previous and candidate and identity == candidate[0]:
                if frame_id == candidate[1] or frame.screenshot_path == candidate[2]:
                    raise FlowError("胜利之星重复使用同一帧")
                if not follows(previous, stage):
                    raise FlowError("胜利之星奖励步骤变化异常")
                if session.pending.action != "battle":
                    raise FlowError("缺少已确认的战斗上下文")
                if stage == "continue" and "item" in proof:
                    receipt.update(reward_item=proof["item"], storage=proof["storage"])
                receipt["actions"].append(proof)
                session.event("star_bonus_action", proof=proof)
                session.tap(frame, proof["button"]["point"], reason=proof["button"]["text"])
                previous = stage
                candidate = None
            else:
                candidate = (identity, frame_id, frame.screenshot_path)
        else:
            candidate = None
            if frame.scene != "unknown":
                raise FlowError("胜利之星奖励遇到非预期页面")
        time.sleep(.6)
        frame = session.observe("star-bonus-next")
    raise FlowError("胜利之星奖励未确认，停止且不重复点击")
