"""Identify free rewards and reconcile the two home frames after a battle."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re

import cv2
import numpy as np

from .errors import FlowError


CLIENT_VERSION = "19.32.21"
BASELINE = (1280, 720)
_TEMPLATES = Path(__file__).resolve().parents[2] / "assets" / "templates"
_CHEST_ROI = (520, 260, 760, 490)
_BACKGROUND_ROI = (30, 220, 180, 360)
_HAMMER_ROIS = ((526, 584, 570, 619), (584, 584, 628, 619),
                (640, 584, 684, 619), (695, 584, 741, 619))
_SKIP_CONFIRM_ROI = (350, 185, 930, 530)
_CURRENCY_NAMES = {"金币": "gold", "圣水": "elixir", "黑油": "dark_elixir"}


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _box_in(box: object, roi: tuple[int, int, int, int]) -> bool:
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(value) in (int, float) and math.isfinite(value) for value in box)
            and roi[0] <= box[0] < box[2] <= roi[2]
            and roi[1] <= box[1] < box[3] <= roi[3])


def _exact(ocr: list[dict], label: str, roi: tuple[int, int, int, int]) -> list[dict]:
    normalized = re.sub(r"\s+", "", label)
    return [item for item in ocr if isinstance(item, dict)
            and re.sub(r"\s+", "", str(item.get("text", ""))) == normalized
            and type(item.get("confidence")) in (int, float)
            and math.isfinite(item["confidence"]) and .95 <= item["confidence"] <= 1
            and _box_in(item.get("bbox"), roi)]


def _blocked(ocr: list[dict]) -> bool:
    return any(any(word in re.sub(r"\s+", "", str(item.get("text", "")))
                   for word in ("另一个设备正在连接这个村庄", "购买", "支付", "价格", "充值", "£", "¥", "$"))
               for item in ocr if isinstance(item, dict))


def _confident_texts(ocr: list[dict]) -> set[str]:
    return {re.sub(r"\s+", "", str(item.get("text", ""))) for item in ocr
            if isinstance(item, dict) and type(item.get("confidence")) in (int, float)
            and math.isfinite(item["confidence"]) and item["confidence"] >= .95}


def _image(path: str | Path, version: str, baseline: tuple[int, int], ocr: object):
    if (version != CLIENT_VERSION or tuple(baseline) != BASELINE
            or not isinstance(ocr, list) or any(not isinstance(item, dict) for item in ocr)
            or _blocked(ocr)):
        return None
    image = cv2.imread(str(path))
    if image is None or (image.shape[1], image.shape[0]) not in {BASELINE, (2560, 1440)}:
        return None
    return cv2.resize(image, BASELINE, interpolation=cv2.INTER_AREA)


def _score(image: np.ndarray, name: str, roi: tuple[int, int, int, int]) -> float:
    template = cv2.imread(str(_TEMPLATES / f"{name}_18_647_2.png"))
    x1, y1, x2, y2 = roi
    crop = image[y1:y2, x1:x2]
    if template is None or crop.shape != template.shape:
        return 0.0
    score = float(cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)[0, 0])
    return score if math.isfinite(score) and 0 <= score <= 1 else 0.0


def _button(name: str, text: str, bbox: tuple[int, int, int, int], confidence: float) -> dict:
    x1, y1, x2, y2 = bbox
    return {"name": name, "text": text, "bbox": list(bbox),
            "point": [(x1 + x2) // 2, (y1 + y2) // 2], "confidence": confidence}


def observe_battle_reward_claim(frame_path: str | Path, ocr: list[dict], *,
                                client_version: str, baseline_resolution: tuple[int, int] = BASELINE) -> dict | None:
    """Require full real result anchors and the single green chest claim control."""
    image = _image(frame_path, client_version, baseline_resolution, ocr)
    if image is None:
        return None
    results = {name: _exact(ocr, text, (545, 175, 745, 260))
               for name, text in (("victory", "胜利"), ("defeat", "失败"))}
    if sum(len(matches) for matches in results.values()) != 1:
        return None
    result = "victory" if results["victory"] else "defeat"
    anchors = {result: results[result][0]}
    for name, text, roi in (
        ("received", "您得到了", (555, 275, 730, 330)),
        ("losses", "损耗的部队", (550, 450, 735, 495)),
        ("claim", "领取奖励", (525, 580, 760, 660)),
    ):
        matches = _exact(ocr, text, roi)
        if len(matches) != 1:
            return None
        anchors[name] = matches[0]
    percentages = [item for item in ocr if isinstance(item, dict)
                   and type(item.get("confidence")) in (int, float)
                   and .95 <= item["confidence"] <= 1
                   and _box_in(item.get("bbox"), (570, 95, 715, 145))
                   and re.fullmatch(r"\s*\d{1,3}\s*[%％]\s*", str(item.get("text", "")))]
    if len(percentages) != 1 or not 0 <= int(re.sub(r"\D", "", percentages[0]["text"])) <= 100:
        return None
    if (_exact(ocr, "回营", (520, 570, 760, 675)) or
            (result == "defeat" and int(re.sub(r"\D", "", percentages[0]["text"])) >= 50)):
        return None
    score = _score(image, "battle_reward_claim_button", (530, 585, 755, 655))
    if score < .99:
        return None
    from .campaign_recovery import UNSAFE
    if re.search(UNSAFE, "".join("".join(row["text"].split()) for row in ocr)):
        return None
    claim = anchors["claim"]
    bbox = tuple(claim["bbox"])
    return {"surface": "battle_reward_claim_settlement", "result": result,
            "client_version": client_version,
            "frame": str(frame_path), "frame_sha256": _sha256(Path(frame_path)),
            "anchors": anchors, "percentage": percentages[0], "button_template_score": score,
            "button": _button("claim_battle_reward", "领取奖励", bbox,
                              min(claim["confidence"], score))}


def _hammers(image: np.ndarray) -> tuple[int, list[float]] | None:
    bright = []
    for x1, y1, x2, y2 in _HAMMER_ROIS:
        hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        bright.append(float(np.mean(hsv[:, :, 2] > 180)))
    states = [value >= .18 if value >= .18 or value <= .03 else None for value in bright]
    if any(state is None for state in states):
        return None
    count = sum(states)
    return (count, bright) if states == [False] * (4 - count) + [True] * count else None


def free_skip_confirmation(image, ocr, frame, frame_hash, client_version):
    """Require the complete no-loss animation prompt and the matching dialog."""
    if client_version != CLIENT_VERSION:
        return None
    title = _exact(ocr, "跳过开箱动画", (545, 200, 735, 255))
    message = _exact(ocr, "您将获得奖励，但会跳过开箱动画。仍要跳过", (370, 280, 910, 335))
    question = _exact(ocr, "吗？", (600, 320, 680, 370))
    yes = _exact(ocr, "是", (750, 440, 810, 495))
    if title or message or question or yes:
        expected = {"跳过开箱动画", "您将获得奖励，但会跳过开箱动画。仍要跳过", "吗？", "是", "跳过"}
        score = _score(image, "battle_chest_skip_confirm", _SKIP_CONFIRM_ROI)
        if client_version == "19.32.21" and score >= .995 and _exact(ocr, "否", (460, 435, 535, 500)):
            # Both choice labels are now visible. Require an exact full copy
            # of the no-loss text; the optional tap hint is outside the dialog.
            expected.add("否")
            if _exact(ocr, "点击！", (540, 110, 750, 195)):
                expected.add("点击！")
            if not question:
                question = [r for r in ocr if r.get("text") == "吗？"
                            and .90 <= r.get("confidence", 0) <= 1
                            and _box_in(r.get("bbox"), (600, 320, 680, 370))]
            if (len(ocr) != len(expected) or {r.get("text") for r in ocr} != expected
                    or not _exact(ocr, "跳过", (1150, 620, 1230, 685))):
                return None
        elif _confident_texts(ocr) != expected:
            return None
        if not all(len(matches) == 1 for matches in (title, message, question, yes)):
            return None
        if score < .97:
            return None
        return {"surface": "battle_chest", "stage": "skip_confirmation",
                "client_version": client_version, "frame": str(frame), "frame_sha256": frame_hash,
                "anchors": {"title": title[0], "message": message[0], "question": question[0],
                            "yes": yes[0]},
                "visual": {"dialog_template_score": score, "roi_at_1280x720": list(_SKIP_CONFIRM_ROI)},
                "button": _button("confirm_free_battle_chest_skip", "是", tuple(yes[0]["bbox"]),
                                  min(yes[0]["confidence"], score))}
    return None


def observe_battle_chest_currency_banner(frame_path: str | Path, ocr: list[dict], *,
                                         client_version: str,
                                         baseline_resolution: tuple[int, int] = BASELINE) -> dict | None:
    """Read one current HOME banner; its currency is separate from battle loot."""
    image = _image(frame_path, client_version, baseline_resolution, ocr)
    if image is None:
        return None
    candidates = []
    signals = []
    for item in ocr:
        if not _box_in(item.get("bbox"), (495, 170, 900, 235)):
            continue
        normalized = re.sub(r"\s+", "", str(item.get("text", "")))
        if "宝箱" in normalized or "获得了" in normalized:
            signals.append(item)
        if (type(item.get("confidence")) not in (int, float) or
                not math.isfinite(item["confidence"]) or not .95 <= item["confidence"] <= 1):
            continue
        match = re.fullmatch(r"一个宝箱并获得了([1-9][0-9]{0,8})[Xx×](金币|圣水|黑油)", normalized)
        if match:
            candidates.append((item, match))
    if len(candidates) != 1 or len(signals) != 1 or candidates[0][0] is not signals[0]:
        return None
    item, match = candidates[0]
    # Require current bright text pixels inside the recognized line as well as
    # the OCR box, so text borrowed from a different frame cannot authorize a
    # reward. The line is against the map rather than a fixed backdrop.
    x1, y1, x2, y2 = map(int, item["bbox"])
    hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    bright_fraction = float(np.mean((hsv[:, :, 1] <= 90) & (hsv[:, :, 2] >= 185)))
    if bright_fraction < .08:
        return None
    return {"resource": _CURRENCY_NAMES[match.group(2)], "amount": int(match.group(1)),
            "ocr": item, "bright_text_fraction": bright_fraction,
            "frame": str(frame_path), "frame_sha256": _sha256(Path(frame_path))}


def record_chest_home(session, homes, receipt: dict, *, require_currency: bool) -> None:
    """Bind a currency banner to the same two HOME captures used by the ledger."""
    home = homes[-1]
    if not homes[0].observations.get("frame_id") or not home.observations.get("frame_id") or (
            homes[0].observations["frame_id"] == home.observations["frame_id"]):
        raise FlowError("Battle chest HOME captures require distinct frame IDs")
    if homes[0].screenshot_path == homes[1].screenshot_path:
        raise FlowError("Battle chest HOME captures reused one frame path")
    receipt["home_frames"] = [
        {"frame": str(snapshot.screenshot_path), "frame_sha256": _sha256(snapshot.screenshot_path),
         "frame_id": snapshot.observations["frame_id"],
         "resources": snapshot.observations["resources"]} for snapshot in homes]
    receipt.update(returned_home=True, home_frame=str(home.screenshot_path),
                   home_frame_sha256=_sha256(home.screenshot_path))
    banners = [observe_battle_chest_currency_banner(
        snapshot.screenshot_path, snapshot.observations.get("ocr", []),
        client_version=session.client_version,
        baseline_resolution=session.config.game.baseline_resolution) for snapshot in homes]
    observed = [banner for banner in banners if banner is not None]
    if not observed and not require_currency:
        receipt.update(status="ui_complete_home_verified")
        return
    if (not observed or any((banner["resource"], banner["amount"]) !=
                            (observed[0]["resource"], observed[0]["amount"])
                            for banner in observed)):
        raise FlowError("Battle chest currency reward is missing or conflicting")
    reward = observed[0]
    receipt.update(status="ui_complete_home_currency_observed",
                   reward_item=reward["resource"], reward_amount=reward["amount"],
                   currency_reward_observed=True, currency_reward_evidence=reward)
