"""Recognize the current free battle chest and supported results."""
import re
import cv2
from . import battle_rewards as rewards, campaign_recovery as recovery, account_guard as campaign
from .campaign_recovery import _need
from .hybrid_battle_map import image_at

POTION = "research_potion"


def chest(frame, *, allow_fade=False):
    """Reject all offers, transitions, extra controls and uncalibrated rarities."""
    obs = frame.observations
    rows = obs["ocr"]
    _need(frame.scene == "unknown" and not obs["buttons"]
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement")))
    return closed_proof(frame.screenshot_path, rows, allow_fade=allow_fade)


def closed_proof(path, rows, *, allow_fade=False):
    # The "tap" animation disappears periodically. Only a paired live
    # observation with both strong template matches may use the faded phase.
    queue_size = None
    if allow_fade:
        badges = [r for r in rows if rewards._box_in(r.get("bbox"), (21, 639, 51, 677))]
        if badges:
            _need(len(badges) == 1 and badges[0]["text"] in ("1", "2", "3")
                  and badges[0]["confidence"] >= .98)
            badge = image_at(path)[614:647, 19:53]
            _need(420 <= (badge.min(axis=2) > 100).sum() <= 540
                  and 100 <= (badge.min(axis=2) > 140).sum() <= 190)
            queue_size = int(badges[0]["text"])
            rows = [r for r in rows if r not in badges]
    faded = allow_fade and not any("点击" in row["text"] for row in rows)
    _need(len(rows) in ((1, 2) if faded else (2, 3)))
    if len(rows) == (2 if faded else 3):
        # This passive label appears after a delay. It never supplies the input point.
        recovery._one(rows, "跳过", (1150, 620, 1230, 685))
    if not faded:
        recovery._one(rows, "点击！", (550, 120, 750, 240))
    label = recovery._one(rows, "普通|稀有", (575, 490, 690, 565))
    rarity = "ordinary" if "".join(label["text"].split()) == "普通" else "rare"
    image = image_at(path)
    backdrop = rewards._score(image, "battle_chest_background", rewards._BACKGROUND_ROI)
    score = rewards._score(image, "battle_chest_"+rarity, rewards._CHEST_ROI)
    hammers = rewards._hammers(image)
    _need(backdrop >= .99 and score >= (.99 if faded else .98) and hammers and 1 <= hammers[0] <= 4
          and (rarity == "ordinary" or hammers[0] < 4))
    button = rewards._button("strike_battle_chest", "已验证免费宝箱", (600, 345, 680, 435), min(score, backdrop))
    result = dict(button=button, rarity=rarity, remaining=hammers[0], fractions=hammers[1],
                  background=backdrop, score=score, sha256=campaign.digest(path))
    if queue_size is not None:
        result["queue_size"] = queue_size
    return result


def _rising(image, rarity):
    """Measure a short upward bounce only. Never return a target or adjust the strike."""
    template = cv2.imread(str(rewards._TEMPLATES/f"battle_chest_{rarity}_18_647_2.png"))
    if template is None or template.shape[:2] != (230, 240):
        return False
    x, y, right, bottom = rewards._CHEST_ROI
    patch = image[y-24:bottom, x-2:right+2]
    _, peak, _, (_, top) = cv2.minMaxLoc(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED))
    return .68 <= peak <= 1 and 0 < top <= 16


def _expanded(image, rarity):
    """Check center and scale during the downward part of a bounce, for waiting only."""
    template = cv2.imread(str(rewards._TEMPLATES/f"battle_chest_{rarity}_18_647_2.png"))
    if template is None or template.shape[:2] != (230, 240):
        return False
    area = image[240:530, 490:790]
    for scale in (1.04, 1.08):
        enlarged = cv2.resize(template, None, fx=scale, fy=scale)
        _, peak, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, enlarged, cv2.TM_CCOEFF_NORMED))
        if (.68 <= peak <= 1 and abs(x+enlarged.shape[1]/2-150) <= 4
                and 142 <= y+enlarged.shape[0]/2 <= 155):
            return True
    return False


def animation(frame):
    """A bouncing chest or flashing prompt can only authorize another observation."""
    obs = frame.observations
    rows = obs["ocr"]
    _need(frame.scene == "unknown" and not obs["buttons"] and 1 <= len(rows) <= 3
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement")))
    labels = ["".join(r["text"].split()) for r in rows]
    if "跳过" in labels:
        recovery._one(rows, "跳过", (1150, 620, 1230, 685))
    if "点击！" in labels:
        recovery._one(rows, "点击！", (550, 120, 750, 240))
    # OCR can outline the tall right-hand trim as two weak digits while
    # the chest expands. Never accept this on a stationary or actionable view.
    trim = [r for r in rows if re.fullmatch("[0-9]{2}", "".join(r["text"].split()))
            and .5 <= r["confidence"] < .8 and rewards._box_in(r["bbox"], (690, 265, 780, 420))
            and r["bbox"][3]-r["bbox"][1] >= 90]
    _need(len(trim) <= 1 and len(labels) == 1+int("跳过" in labels)+int("点击！" in labels)+len(trim))
    label = recovery._one(rows, "普通|稀有", (575, 490, 690, 565))
    rarity = "ordinary" if "".join(label["text"].split()) == "普通" else "rare"
    image = image_at(frame.screenshot_path)
    hammers = rewards._hammers(image)
    score = rewards._score(image, "battle_chest_"+rarity, rewards._CHEST_ROI)
    if trim:
        _need("点击！" not in labels and score < .6 and _expanded(image, rarity))
    _need(rewards._score(image, "battle_chest_background", rewards._BACKGROUND_ROI) >= .99
          and hammers and 1 <= hammers[0] <= 4 and (rarity == "ordinary" or hammers[0] < 4)
          and ("点击！" not in labels or score < .98)
          and (score >= .6 or score >= .35 and (trim or _rising(image, rarity) or _expanded(image, rarity))))
    return dict(rarity=rarity, remaining=hammers[0], sha256=campaign.digest(frame.screenshot_path))


def _result_surface(frame):
    obs = frame.observations
    rows = obs["ocr"]
    _need(frame.scene == "unknown" and not obs["buttons"] and len(rows) in (3, 4)
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and tuple(obs["source_resolution"]) == (2560, 1440)
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement")))
    if len(rows) == 4:
        # The same delayed chest footer can appear after the item reveal.
        # Its position and label are checked but it is never an input target.
        recovery._one(rows, "跳过", (1150, 620, 1230, 685))
    label = recovery._one(rows, "继续", (610, 610, 690, 655))
    _need(label["confidence"] >= .99)
    image = image_at(frame.screenshot_path)
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (30, 100, 100), (78, 255, 255))
    areas = [row for row in cv2.connectedComponentsWithStats(mask)[2][1:] if row[4] > 3500]
    _need(len(areas) == 1)
    x, y, w, h, area = areas[0]
    _need(557 <= x <= 561 and 603 <= y <= 608 and 180 <= w <= 185 and 56 <= h <= 60 and 9500 <= area <= 10200)
    shape = max(rewards._score(image, "battle_chest_continue", (555, top, 745, top+65))
                for top in range(600, 605))
    _need(shape >= .90)
    return image, rewards._button("continue_battle_reward", "继续", (610, 612, 690, 656), label["confidence"])


def _ore_result(frame, reference=None):
    """Classify the observed ore result only. The item is separate from battle loot."""
    image, button = _result_surface(frame)
    rows = frame.observations["ocr"]
    title = recovery._one(rows, "璀璨矿石", (580, 180, 715, 250))
    amount = recovery._one(rows, "[1-9][0-9]?", (600, 450, 700, 530))
    quantity = int("".join(amount["text"].split()))
    _need(all(r["confidence"] >= .99 for r in (title, amount)))
    if reference is not None:
        original, expected = reference
        _need(quantity == expected)
        for x, y, right, bottom, threshold in ((555, 603, 745, 668, .97), (512, 250, 770, 470, .95),
                                              (580, 457, 720, 519, .95)):
            scores = cv2.matchTemplate(image[y-3:bottom+3, x-3:right+3], original[y:bottom, x:right],
                                       cv2.TM_CCOEFF_NORMED)
            _need(cv2.minMaxLoc(scores)[1] >= threshold)
    return dict(item="glowy", amount=quantity, inventory_verified=False, sha256=campaign.digest(frame.screenshot_path),
                button=button)


def _potion_result(frame, reference=None):
    """The blue information icon can read as a digit. It is never a quantity or a target."""
    image, button = _result_surface(frame)
    rows = frame.observations["ocr"]
    title = recovery._one(rows, "研究药水", (580, 180, 715, 250))
    info = [r for r in rows if rewards._box_in(r["bbox"], (703, 282, 740, 330))]
    _need(.99 <= title["confidence"] <= 1 and len(info) == 1
          and re.fullmatch("[1iI!l丨！]", info[0]["text"].strip()) and .8 <= info[0]["confidence"] <= 1)
    icon = image[292:317, 710:735]
    blue = cv2.inRange(cv2.cvtColor(icon, cv2.COLOR_BGR2HSV), (91, 110, 120), (128, 255, 255))
    components = [tuple(row) for row in cv2.connectedComponentsWithStats(blue)[2][1:] if row[4] > 10]
    strokes = sorted(tuple(row) for row in cv2.connectedComponentsWithStats(
        (icon.min(axis=2) > 200).astype("uint8"))[2][1:] if row[4] >= 4)
    _need(len(components) == 1 and components[0][:4] == (0, 0, 25, 25) and 455 <= components[0][4] <= 480
          and len(strokes) == 2 and strokes[0][:4] == (10, 4, 5, 5) and strokes[1][:4] == (10, 11, 5, 9)
          and 18 <= strokes[0][4] <= 24 and 38 <= strokes[1][4] <= 45)
    bottle = cv2.cvtColor(image[282:438, 568:734], cv2.COLOR_BGR2HSV)
    _need(3600 <= cv2.countNonZero(cv2.inRange(bottle, (15, 111, 111), (29, 255, 255))) <= 4500
          and 3050 <= cv2.countNonZero(cv2.inRange(bottle, (150, 111, 111), (164, 255, 255))) <= 3700)
    if reference is not None:
        original, expected = reference
        _need(expected == POTION)
        for x, y, right, bottom, threshold in ((555, 603, 745, 668, .99), (560, 275, 709, 460, .95),
                                              (700, 280, 743, 329, .97), (475, 170, 810, 255, .95)):
            scores = cv2.matchTemplate(image[y-3:bottom+3, x-3:right+3], original[y:bottom, x:right],
                                       cv2.TM_CCOEFF_NORMED)
            _need(cv2.minMaxLoc(scores)[1] >= threshold)
    return dict(item=POTION, amount=None, inventory_verified=False, sha256=campaign.digest(frame.screenshot_path),
                button=button)
