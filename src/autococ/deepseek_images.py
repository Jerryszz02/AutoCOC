"""Build in-memory, bounded vision inputs. Raw frames are never encoded for upload."""
from __future__ import annotations

from functools import lru_cache
import re
from threading import Lock

import cv2
import numpy as np

from .images import read_frame

# The local recognizer uses a mutable engine. Keep this one separate from gameplay.
_OCR_LOCK = Lock()
_STATE = re.compile(
    r"部落竞赛|可接取挑战|挑战详情|挑战进行中|挑战已完成|竞赛尚未开始|无法参加|竞赛已结束|奖励领取期"
)
_TERMS = re.compile(
    r"(?:在|主村|的|多人对战|中|累计|单场|掠夺|金币|圣水|摧毁率|时限|奖励|积分|胜利|赢得|"
    r"挑战|进度|个人|剩余时间|时间|天|小时|分钟?|秒|[0-9%:：，,。./])+"
)
_YELLOW = (0, 240, 255)
_RED = (70, 70, 255)


@lru_cache(maxsize=1)
def _engine():
    from .ocr import RapidOCRProvider
    return RapidOCRProvider()._engine


def _text_boxes(image, *, recognize):
    with _OCR_LOCK:
        output = _engine()(image, use_det=True, use_cls=False, use_rec=recognize)
    if output.boxes is None or not len(output.boxes):
        raise ValueError("Missing local redaction evidence")
    rows = []
    for i, box in enumerate(output.boxes):
        x, y, w, h = cv2.boundingRect(np.asarray(box, np.float32))
        text = ""
        if recognize and output.scores[i] >= .90:
            text = "".join(output.txts[i].split())
        rows.append(((x, y, x+w, y+h), text))
    return rows


def _coords(values, length):
    if (not isinstance(values, (tuple, list)) or len(values) != length
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in values)):
        raise ValueError("Invalid relative geometry")
    return tuple(round(v * size) for v, size in zip(values, (1280, 720, 1280, 720)))


def _rect(values):
    l, t, r, b = _coords(values, 4)
    if r-l < 24 or b-t < 16:
        raise ValueError("Empty or small region")
    return l, t, r, b


def _label(canvas, key, x, y, color, occupied):
    width = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, .56, 2)[0][0] + 8
    h, w = canvas.shape[:2]
    left = max(0, min(x - width//2, w - width))
    top = max(0, min(y - 11, h - 23))
    right, bottom = left+width, top+22
    if width > w or h < 23 or any(left < r and right > l and top < b and bottom > t
                                  for l, t, r, b in occupied):
        raise ValueError("Ambiguous labels")
    occupied.append((left, top, right, bottom))
    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 0, 0), -1)
    cv2.putText(canvas, key, (left+4, top+17), cv2.FONT_HERSHEY_SIMPLEX, .56, color, 2, cv2.LINE_AA)


class ScoutRedactionError(ValueError):
    """Local privacy check refused the frame before encoding."""


_SENSITIVE = re.compile(
    r"[#＃@＠]|(?:玩家|账号|帐号|用户|游戏)(?:标签|编号|ID)|supercell|验证码|登录|登入|密码|"
    r"支付|付款|购买|充值|银行卡|交易|聊天|消息|通知|邮件|私信|密钥|口令|"
    r"(?:player|user|account|api)[_-]?(?:id|key|tag)|chat|login|password|payment|"
    r"verification|notification|sk-[\w-]{6,}|[0-9]{11,}", re.I)


def check_scout(rows):
    if not rows or any(_SENSITIVE.search("".join(text.split())) for _, text in rows):
        raise ScoutRedactionError("Missing or sensitive scout evidence")


def _battle(frame, directions, zones, *, public_names=False, audit=None, guarded=False):
    from .hybrid_redaction import private_battle_crop

    bounds = left, top, right, bottom = 100, 110, 1180, 528
    try:
        boxes = _text_boxes(frame, recognize=public_names or guarded)
        if public_names or guarded:
            from .battle_vision import BattleObserver
            check_scout(boxes)
            if (BattleObserver.modal_visible(frame)
                    or not any(970 <= l and 465 <= t and text in {"下一个", "下个对手"}
                               for (l, t, _, _), text in boxes)
                    or not any(l < 230 and 480 <= t and text in {"结束战斗", "投降", "放弃"}
                               for (l, t, _, _), text in boxes)):
                raise ScoutRedactionError("Unverified scout HUD")
        crop = private_battle_crop(frame, boxes, bounds, public_names=public_names, audit=audit)
    except ValueError:
        raise ScoutRedactionError("Local scout redaction refused") from None
    occupied = []
    for markers, color in ((directions, _YELLOW), (zones, _RED)):
        for key, point in markers.items():
            x, y = _coords(point, 2)
            if not (left <= x < right and top <= y < bottom):
                raise ValueError("Battle marker outside private crop")
            _label(crop, key, x-left, y-top, color, occupied)
    return crop


def _activity(frame, roi, candidates, context):
    l, t, r, b = _rect(roi)
    if (r-l)*(b-t) > .8*1280*720:
        raise ValueError("Oversized activity region")
    source = frame[t:b, l:r]
    # Start fully masked. Only exact, recognized public page labels and task terms
    # within the calibrated regions can contribute pixels. No OCR transcript is sent.
    output = np.zeros_like(source)
    regions = {}
    for key, card in candidates.items():
        x1, y1, x2, y2 = _rect(card["bbox"])
        if not l <= x1 < x2 <= r or not t <= y1 < y2 <= b:
            raise ValueError("Activity marker outside crop")
        if any(x1-l < right and x2-l > left and y1-t < bottom and y2-t > top
               for left, top, right, bottom in regions.values()):
            raise ValueError("Ambiguous activity regions")
        regions[key] = (x1-l, y1-t, x2-l, y2-t)
    found = set()
    state = False
    for (x, y, right, bottom), text in _text_boxes(source, recognize=True):
        if not (0 <= x < right <= r-l and 0 <= y < bottom <= b-t):
            continue
        if _STATE.fullmatch(text):
            state = True
        elif _TERMS.fullmatch(text):
            matches = [key for key, (x1, y1, x2, y2) in regions.items()
                       if x1 <= x < right <= x2 and y1 <= y < bottom <= y2]
            if len(matches) != 1:
                continue
            found.add(matches[0])
        else:
            continue
        output[y:bottom, x:right] = source[y:bottom, x:right]
    if not state or found != set(candidates):
        raise ValueError("Missing private activity crop evidence")
    occupied = []
    if not regions:
        output = cv2.copyMakeBorder(output, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
        _label(output, "P1", 20, 12, _YELLOW, occupied)
    for key, (x1, y1, x2, y2) in regions.items():
        cv2.rectangle(output, (x1, y1), (x2-1, y2-1), _YELLOW)
        _label(output, key, x1+15, y1-12 if y1 >= 24 else y1+11, _YELLOW, occupied)
    return output


def render(kind, path, *args, public_names=False, digest=None, audit=None):
    if kind not in ("activity", "battle") or public_names and kind != "battle":
        raise ValueError("Invalid crop policy")
    if digest is not None:
        import hashlib
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ScoutRedactionError("Scout changed after recognition")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    else:
        image = read_frame(path)
    if image is None or image.shape[:2] not in ((1440, 2560), (720, 1280)):
        raise ValueError("Unsupported source resolution")
    frame = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
    crop = (_battle(frame, *args, public_names=public_names, audit=audit, guarded=digest is not None)
            if kind == "battle" else _activity(frame, *args))
    ok, png = cv2.imencode(".png", crop)
    if not ok or png.nbytes > 2_000_000:
        raise ValueError("Image encoding failed")
    return png.tobytes()
