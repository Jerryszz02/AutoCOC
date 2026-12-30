"""Detect the regular battle menu's league recap."""
import re
import cv2
import numpy as np

from . import campaign_recovery as recovery
from .campaign_recovery import _need
from .hybrid_battle_map import image_at

WORD = r"[一-鿿]"


FIELDS = (
    ("X", (1208, 44, 1266, 100)),
    ("联赛"+WORD+"{2}", (251, 54, 369, 104)),
    (WORD+"{3}", (575, 54, 685, 104)),
    (WORD+"{2}部落", (893, 54, 1029, 104)),
    (WORD+"{2}联赛"+WORD+"{6}", (485, 148, 787, 203)),
    (WORD+"{2}联赛奖励"+WORD+"{5}[！!。.]", (485, 180, 787, 239)),
    (r"[0-9]{2}", (635, 400, 794, 516)),
    (WORD+"{2}", (600, 518, 699, 570)),
    ("返回", (140, 570, 255, 645)),
    ("下一页", (1016, 570, 1161, 645)),
)


def panel(frame, *, entering=False):
    """Recognize the static recap and measure its red button and white cross."""
    obs = frame.observations
    _need(frame.scene in ("unknown", "league_recap") and not obs["buttons"]
          and tuple(obs["source_resolution"]) == (2560, 1440) and tuple(obs["baseline_resolution"]) == (1280, 720)
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("account_in_use", "event_panel", "event_reward_track",
                                                      "battle_reward", "battle_reward_claim", "surrender_dialog",
                                                      "star_bonus", "settlement", "request_dialog")))
    rows = obs["ocr"]
    fields = FIELDS[:7]+FIELDS[8:] if entering and len(rows) == 9 else FIELDS
    _need(len(rows) == len(fields))
    text = []
    for pattern, box in fields:
        row, = [r for r in rows if recovery._box_in(r["bbox"], box)]
        word = "".join(row["text"].split())
        _need(.95 <= row["confidence"] <= 1 and re.fullmatch(pattern, word))
        text.append(word)
    _need(not re.search(recovery.UNSAFE+"|花费|领取|消耗|聊天|重连|续期|商店|升级|折扣", "".join(text)))
    crop = image_at(frame.screenshot_path)[50:95, 1215:1260]
    red = cv2.inRange(crop, (0, 0, 168), (100, 102, 255))
    boxes = [cv2.boundingRect(contour) for contour in
             cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
    x, y, w, h = next((box for box in boxes if box[2] > 40 and box[3] > 39), (0, 0, 0, 0))
    yy, xx = np.where(crop.min(axis=2) > 200)
    _need(41 <= w <= 45 and 40 <= h <= 45 and 710 <= cv2.countNonZero(red) <= 855
          and 290 <= len(yy) <= 361 and ((abs(yy-xx) <= 4) | (abs(yy+xx-44) <= 4)).mean() >= .70)
    return [1215+x+w//2, 50+y+h//2], text
