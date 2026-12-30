"""Recognize a verified idle disconnect and reject other account dialogs."""
import re
import cv2

from .battle_rewards import _box_in
from .errors import Refused
from .hybrid_battle_map import image_at
from .recovery import _require_retry

IDLE = r"因为太久没有进行操作[，,]您已断开连接[。.]"


UNSAFE = ("设备|登[录陆]|[账帐][号户]|验证|安全|维护|更新|异地|其他|另一|有人|正在|支付|购买|"
          "价格|充值|封禁|宝石|切换|身份|重试|放弃|选择|确认|¥|￥|[$]|验证码|网络|服务器")


def _need(ok):
    if not ok:
        raise Refused("未决战斗、结算或重连凭据不符")


def _one(rows, pattern, area):
    matched = [r for r in rows if re.fullmatch(pattern, "".join(r["text"].split()))]
    _need(len(matched) == 1 and .95 <= matched[0]["confidence"] <= 1 and _box_in(matched[0]["bbox"], area))
    return matched[0]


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
