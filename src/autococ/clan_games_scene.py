"""Local Clan Games OCR. Only calibrated, complete card text can authorize play."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from .errors import FlowError
from .objectives import _roi_contains, _texts

Box = tuple[int, int, int, int]
SCREEN = (0, 0, 1280, 720)
TITLE = (180, 0, 1100, 155)
STATES = {"可接取挑战": "board", "挑战详情": "detail", "挑战进行中": "active",
          "挑战已完成": "completed", "竞赛尚未开始": "closed", "无法参加": "ineligible",
          "竞赛已结束": "expired", "奖励领取期": "rewards"}
OBJECTIVES = {"掠夺金币": "loot_gold", "掠夺圣水": "loot_elixir", "摧毁率": "destruction"}
NUMBER = r"(?:0|[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,9})"
CONDITIONS = re.compile(
    rf"(?:在)?主村(?:的)?多人对战(?:中)?累计(掠夺金币|掠夺圣水|摧毁率)({NUMBER})(%?)"
    rf"(?:[，,。])?(?:积分|奖励积分)[:：]?({NUMBER})时限[:：]?(.+)"
)


def number(value):
    return int(value.replace(",", ""))


def seconds(value):
    clock = re.fullmatch(r"(\d{1,3}):([0-5]\d):([0-5]\d)", value)
    if clock:
        h, m, s = map(int, clock.groups())
        return h * 3600 + m * 60 + s
    match = re.fullmatch(r"(?:(\d{1,2})天)?(?:(\d{1,3})小时)?(?:(\d{1,3})分(?:钟)?)?(?:(\d{1,3})秒)?", value)
    if not match or not value:
        raise FlowError("Unverified games clock")
    d, h, m, s = map(int, match.groups("0"))
    if (d and h >= 24) or ((d or h) and m >= 60) or ((d or h or m) and s >= 60):
        raise FlowError("Ambiguous games clock")
    return d * 86400 + h * 3600 + m * 60 + s


def norm(text):
    return re.sub(r"\s+", "", text)


def center(box):
    return round((box[0] + box[2]) / 2), round((box[1] + box[3]) / 2)


def relative(box):
    return tuple(v / scale for v, scale in zip(box, SCREEN[2:] * 2))


def intersects(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def rows(frame, roi=SCREEN):
    return [(norm(item["text"]), tuple(item["bbox"])) for item in _texts(frame)
            if item["confidence"] >= .95 and _roi_contains(roi, item["bbox"])]


def exact(frame, label, roi=SCREEN):
    hits = [box for text, box in rows(frame, roi) if text == label]
    return hits[0] if len(hits) == 1 else None


def field(frame, roi):
    # A partial line, an extra qualifier or a low-confidence OCR row inside a
    # calibrated field must invalidate it, even if the other rows look valid.
    data = rows(frame, roi)
    if not data or len(data) != sum(intersects(r["bbox"], roi) for r in frame.observations["ocr"]):
        raise FlowError("Incomplete games OCR field")
    return "".join(text for text, _ in sorted(data, key=lambda row: (round(center(row[1])[1] / 10), row[1][0])))


def ratio(text, label):
    result = re.fullmatch(rf"{label}[:：]?({NUMBER})/({NUMBER})", text)
    if not result:
        raise FlowError("Ambiguous personal score or challenge progress")
    current, target = map(number, result.groups())
    if not 0 <= current <= target or target == 0:
        raise FlowError("Invalid games ratio")
    return current, target


def timer(text, label):
    match = re.fullmatch(label + r"[:：]?(.+)", text)
    if not match:
        raise FlowError("Missing labelled games clock")
    return seconds(match[1])


@dataclass(frozen=True)
class Card:
    objective: str
    target: int
    points: int
    duration_sec: int

    def wire(self):
        return dict(village="home", mode="multiplayer", objective=self.objective,
                    cumulative=True, target=self.target, points=self.points,
                    duration_sec=self.duration_sec, requires_win=False)


def read_card(frame, box):
    match = CONDITIONS.fullmatch(field(frame, box))
    if not match or bool(match[3]) != (match[1] == "摧毁率"):
        raise FlowError("Unsupported or incomplete challenge conditions")
    card = Card(OBJECTIVES[match[1]], number(match[2]), number(match[4]), seconds(match[5]))
    if min(card.target, card.points, card.duration_sec) <= 0:
        raise FlowError("Invalid challenge quantities")
    return card


@dataclass(frozen=True)
class Profile:
    ends_at: int
    scope: str
    boxes: dict[str, Box]
    slots: dict[str, Box]
    estimates: dict[str, tuple[int, int]]
    actions: bool

    @classmethod
    def load(cls, session):
        path = Path(session.config.source_path).resolve().parent / "reports" / "clan-games.local.json"
        if not path.is_file():
            return None

        def roi(values):
            if (not isinstance(values, list) or len(values) != 4 or any(type(v) is not int for v in values)
                    or not _roi_contains(SCREEN, values)):
                raise ValueError
            return tuple(values)

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (data["client_version"] != session.client_version
                    or type(data["ends_at"]) is not int or type(data["starts_at"]) is not int
                    or not data["starts_at"] <= time.time() < data["ends_at"]
                    or not re.fullmatch("[a-f0-9]{64}", data["scope_sha256"])):
                raise ValueError
            boxes = {name: roi(data[name]) for name in (
                "scope", "state", "score", "remaining", "model", "challenge", "accept",
                "progress", "countdown")}
            slots = {f"C{i}": roi(box) for i, box in enumerate(data["slots"], 1)}
            if not 1 <= len(slots) <= 24:
                raise ValueError
            for group in [list(slots.values()), [boxes["challenge"], boxes["accept"]],
                          [boxes["challenge"], boxes["progress"], boxes["countdown"]]]:
                regions = group + [boxes[k] for k in ("score", "scope", "state", "remaining")]
                if any(intersects(a, b) for i, a in enumerate(regions) for b in regions[:i]):
                    raise ValueError
            l, t, r, b = boxes["model"]
            if ((r - l) * (b - t) > .8 * 1280 * 720 or intersects(boxes["scope"], boxes["model"])
                    or not all(_roi_contains(boxes["model"], box)
                               for box in [*slots.values(), boxes["challenge"], boxes["state"]])):
                raise ValueError
            estimates = {}
            for key, value in data.get("estimates", {}).items():
                if (key not in OBJECTIVES.values() or len(value) != 2
                        or any(type(x) is not int or x <= 0 for x in value)):
                    raise ValueError
                estimates[key] = tuple(value)
            return cls(data["ends_at"], data["scope_sha256"], boxes, slots, estimates,
                       data.get("actions_verified") is True)
        except (ValueError, TypeError, KeyError, AttributeError, OSError):
            raise FlowError("Invalid or out-of-period local games calibration") from None


@dataclass(frozen=True)
class Reading:
    page: str
    score: int | None = None
    cap: int | None = None
    remaining: int | None = None
    cards: tuple[tuple[str, Card], ...] = ()
    challenge: Card | None = None
    progress: int | None = None
    countdown: int | None = None

    def signature(self):
        return self.page, self.score, self.cap, self.cards, self.challenge, self.progress


# Observed 19.32.21 icon board. These anchors never produce a Card or
# authorize actions. Coordinates below use the recognizer's 1280x720 grid.
_BOARD_LABELS = (
    ("部落竞赛", (135, 15, 360, 122)),
    ("挑战", (460, 20, 535, 75)),
    ("部落", (630, 20, 705, 75)),
    ("奖励", (800, 20, 875, 75)),
)


def _board_values(frame, roi, count):
    values = rows(frame, roi)
    if (len(values) != count or
            sum(intersects(row["bbox"], roi) for row in frame.observations["ocr"]) != count):
        raise FlowError("Missing or conflicting board anchor")
    return sorted(values, key=lambda item: item[1][1])


def _observed(frame, *, detail=False):
    import cv2
    import numpy as np
    from .images import read_frame

    data = frame.observations
    if (frame.scene not in {"unknown", "goal_panel"}
            or tuple(data.get("baseline_resolution", ())) != (1280, 720)
            or tuple(data.get("source_resolution", ())) != (2560, 1440)):
        return None
    try:
        for expected, box in _BOARD_LABELS:
            if _board_values(frame, box, 1)[0][0] != expected:
                return None
        if any(re.search(r"宝石|支付|购买|续时|确认|取消|放弃|接受挑战|开始挑战|挑战详情|连接断开|重新载入",
                         norm(row["text"])) for row in data["ocr"]
               if not (detail and norm(row["text"]) == "放弃")):
            return None

        # Clock and personal score have separate label/value stacks. OCR boxes
        # can overlap by a few pixels, so bind them by order and label.
        (label, _), (clock, _) = _board_values(frame, (135, 530, 365, 607), 2)
        if label not in {"剩余时间：", "剩余时间:"}:
            return None
        remaining = seconds(clock)
        (label, _), (personal, _) = _board_values(frame, (135, 607, 365, 680), 2)
        if label != "您的积分" or remaining <= 0:
            return None
        score, cap = ratio(personal, "")

        # Bind the two rows of four cards. A numeric award is not progress.
        slots = []
        for y in (276, 471):
            for x in (546, 701, 856, 1011):
                if detail and y == 276 and x != 546:  # Covered by the active challenge.
                    continue
                text, _ = _board_values(frame, (x - 62, y - 20, x + 62, y + 20), 1)[0]
                slots.append(text)
        if not all(re.fullmatch(r"[1-9]\d{0,4}", text) for text in slots[1:]):
            return None

        source = read_frame(frame.screenshot_path)
        if source is None or source.shape != (1440, 2560, 3):
            return None
        image = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Both sides of the selected tab are pale. Clan and Rewards stay dark.
        for x in (435, 532, 603, 700, 774, 873):
            patch = hsv[38:70, x:x + 24]
            if x < 600:
                mask = cv2.inRange(patch, (0, 0, 210), (179, 28, 255))
            else:
                mask = cv2.inRange(patch, (0, 0, 95), (179, 65, 150))
            if np.mean(mask > 0) < .90:
                return None

        gold = cv2.inRange(hsv, (19, 85, 195), (30, 255, 255))
        edges = ((482, 156, 489, 250), (602, 156, 609, 250), (500, 257, 591, 266))
        coverage = [float(np.mean(gold[t:b, l:r] > 0)) for l, t, r, b in edges]
        # The expired first slot keeps its ratio on a red card. No actionable
        # challenge or active progress may be inferred from that counter.
        red = cv2.inRange(hsv, (0, 110, 145), (8, 255, 255)) | cv2.inRange(hsv, (172, 110, 145), (179, 255, 255))
        border = [float(np.mean(red[t:b, l:r] > 0)) for l, t, r, b in edges]
        if min(border) >= .60 and border[2] >= .85:
            if detail or max(coverage) >= .10:
                return None
            current, target = ratio(slots[0], "")
            if current >= target:
                return None
            return Reading("red_card", score, cap, remaining), (current, target)
        if not detail and max(coverage) < .20 and re.fullmatch(r"[1-9]\d{0,4}", slots[0]):
            return Reading("board", score, cap, remaining), None
        if min(coverage) < .60 or coverage[2] < .85:
            return None
        current, target = ratio(slots[0], "")
        if current >= target:
            return None
        if detail:
            # The red button identifies an already active challenge. Its
            # position is never returned to an input caller.
            if ([norm(r["text"]) for r in data["ocr"] if "放弃" in norm(r["text"])] != ["放弃"]
                    or field(frame, (835, 300, 1000, 391)) != "放弃"):
                return None
            red = hsv[303:385, 840:995]
            if np.mean(((red[:, :, 0] <= 8) | (red[:, :, 0] >= 172))
                       & (red[:, :, 1] > 110) & (red[:, :, 2] > 145)) < .48:
                return None
            points = field(frame, (678, 288, 803, 334))
            duration = seconds(field(frame, (670, 337, 829, 390)))
            if not re.fullmatch(r"[1-9]\d{0,4}", points) or not 0 < duration <= remaining + 3600:
                return None
            heading = field(frame, (652, 115, 1015, 168))
            body = field(frame, (660, 177, 1015, 285))
            wins = re.fullmatch(r"在联机模式中连胜([1-9]\d*)场[。.]?", body)
            kind = "unsupported"
            if wins and heading == "连战连捷":
                if int(wins[1]) != target:
                    return None
                kind = "win_streak"
            return dict(objective=kind, progress=current, target=target, points=int(points),
                        countdown=duration, personal_score=score, personal_cap=cap)
        return Reading("active", score, cap, remaining, progress=current), (current, target)
    except (FlowError, OSError, cv2.error, KeyError, TypeError, ValueError, IndexError):
        return None


def observed_board(frame) -> Reading | None:
    """Read the observed icon board only. Never synthesize actionable conditions."""
    result = _observed(frame)
    return result[0] if result else None


def observed_progress(frame) -> tuple[int, int] | None:
    """Return only the ratio on the gold first card of a verified Challenge tab."""
    result = _observed(frame)
    return result[1] if result and result[0].page == "active" else None


def red_counter(frame):
    """A red card supports passive comparison and Back only."""
    result = _observed(frame)
    return result[1] if result and result[0].page == "red_card" else None


def observed_detail(frame) -> dict | None:
    """Local inspection only. No OCR text, coordinates or playable Card escape."""
    return _observed(frame, detail=True)


def sample(frame):
    """Non-actionable, anchored summary for first local sampling."""
    labels = [STATES[t] for t, _ in rows(frame) if t in STATES]
    page = labels[0] if len(labels) == 1 else "unknown"
    scores = [t for t, _ in rows(frame) if t.startswith("个人积分")]
    times = [t for t, _ in rows(frame) if t.startswith("竞赛剩余时间")]
    score = cap = remaining = None
    if len(scores) == 1:
        try:
            score, cap = ratio(scores[0], "个人积分")
        except FlowError:
            pass  # Sampling never promotes a partial reading into actionable data.
    if len(times) == 1:
        try:
            remaining = timer(times[0], "竞赛剩余时间")
        except FlowError:
            pass
    return Reading(page, score, cap, remaining)


def read_panel(frame, profile):
    if profile is None and (observed := observed_board(frame)) is not None:
        return observed
    if not exact(frame, "部落竞赛", TITLE):
        raise FlowError("Unconfirmed games title")
    if not profile:
        return sample(frame)
    boxes = profile.boxes
    if sha256(field(frame, boxes["scope"]).encode()).hexdigest() != profile.scope:
        raise FlowError("Games account or clan changed")
    page = STATES.get(field(frame, boxes["state"]))
    if not page or [STATES[t] for t, _ in rows(frame) if t in STATES] != [page]:
        raise FlowError("Unknown or conflicting games state")
    if page in {"closed", "expired", "ineligible", "rewards"}:
        return Reading(page)
    remaining = timer(field(frame, boxes["remaining"]), "竞赛剩余时间")
    left = profile.ends_at - time.time()
    if remaining <= 0 or left <= 0 or abs(left - remaining) > 65:
        raise FlowError("Games expired or period changed")
    score, cap = ratio(field(frame, boxes["score"]), "个人积分")
    if page == "board":
        cards = []
        for key, box in profile.slots.items():
            try:
                cards.append((key, read_card(frame, box)))
            except FlowError:
                continue  # Excluded from recommendations and all inputs.
        return Reading(page, score, cap, remaining, tuple(cards))
    try:
        challenge = read_card(frame, boxes["challenge"])
    except FlowError:
        if page == "active":
            return Reading("unsupported", score, cap, remaining)
        raise
    progress = countdown = None
    if page == "active":
        progress, target = ratio(field(frame, boxes["progress"]), "挑战进度")
        countdown = timer(field(frame, boxes["countdown"]), "挑战剩余时间")
        if target != challenge.target or progress >= target or not 0 < countdown <= challenge.duration_sec:
            raise FlowError("Contradictory or expired challenge")
    return Reading(page, score, cap, remaining, challenge=challenge,
                   progress=progress, countdown=countdown)
