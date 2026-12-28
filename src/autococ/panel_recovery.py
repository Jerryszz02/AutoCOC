"""Offline unknown-panel protocol. Never send account pixels or execute a reply."""
from dataclasses import dataclass, field
import hashlib
import re

import cv2

from .deepseek_protocol import decode
from .errors import FlowError
from .hybrid_battle_map import image_at
from .images import read_template
from .local_navigation import Intent
from .overlay import CLOSE, DENY

STEPS = {"launch", "home", "collect", "request", "menu", "army", "events", "board", "returning", "reward"}
UNSAFE = re.compile(r"聊天|登陆|验证码|切换|付款|重连|维护|密码|接取|接受挑战|商店|通知权限|绑定|隐私|[＃#@]")


@dataclass(frozen=True)
class Context:
    step: str
    expected: str
    device: str
    pending: bool = False
    in_battle: bool = False
    stopped: bool = False

    def safe(self):
        return (self.step in STEPS and self.expected in STEPS and bool(self.device)
                and not (self.pending or self.in_battle or self.stopped))


@dataclass(frozen=True)
class Panel:
    frame_id: str
    time: float
    digest: str
    close: tuple[int, int]

    def signature(self):
        return self.digest, self.close


def inspect(frame, *, known, safe_crop):
    """Only consider one independently located X on a stable rectangular panel."""
    obs = frame.observations
    if (known or safe_crop is not True or frame.scene not in ("popup", "unknown")
            or obs.get("source_resolution") != [2560, 1440] or obs.get("baseline_resolution") != [1280, 720]
            or obs.get("repeated_pixels") or (obs.get("cloud_cover") or {}).get("obscured")
            or any(obs.get(k) for k in ("buttons", "startup_logo", "battle", "event_panel", "account_in_use",
                                         "settlement", "surrender_dialog", "request_dialog", "battle_reward",
                                         "battle_reward_claim", "event_reward_track"))):
        return None
    rows = obs.get("ocr") or []
    text = "".join("".join(row["text"].split()) for row in rows)
    if not text or DENY.search(text) or UNSAFE.search(text):
        return None
    image = image_at(frame.screenshot_path)
    template = read_template(CLOSE)
    if template is None:
        return None
    h, w = template.shape[:2]
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 45, 115)
    contours = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    matches = {}
    for x, y, width, height in map(cv2.boundingRect, contours):
        if not (130 < x < 360 and abs(2*x + width - 1280) < 35 and 10 < y < 185
                and height > 280 and 490 < y + height < 710):
            continue
        panel = image[y:y+height, x:x+width]
        area = panel[:100, -108:]
        scores = cv2.matchTemplate(area, template, cv2.TM_SQDIFF_NORMED)
        score, _, (a, b), _ = cv2.minMaxLoc(scores)
        if 0 <= score <= .035:
            point = x + width - 108 + a + w//2, y + b + h//2
            if any(abs(px-point[0]) > 4 or abs(py-point[1]) > 4 for px, py in matches):
                return None
            matches[point] = hashlib.sha256(panel.tobytes()).hexdigest()
    if len(matches) != 1:
        return None
    point, digest = next(iter(matches.items()))
    return Panel(obs["frame_id"], obs["observed_at_monotonic"], digest, point)


@dataclass
class Recovery:
    attempted: set = field(default_factory=set)

    def suggest(self, context, observations, *, budget, reply, refresh, deadline, now):
        """The caller must verify the expected successor before resuming the original step."""
        if not context.safe() or budget is not True or len(observations) != 3 or not all(observations):
            return None
        first, second, third = observations
        key = context.step, first.digest
        if (key in self.attempted or len({p.frame_id for p in observations}) != 3
                or len({p.signature() for p in observations}) != 1
                or not first.time < second.time < third.time <= now() < min(deadline, first.time+8)
                or third.time-first.time < .4):
            return None
        self.attempted.add(key)
        # A local double receives only a numbered stock icon and known step IDs.
        # No panel text, personal pixels, filename, device ID or coordinates.
        payload = dict(step=context.step, expected=context.expected, controls={"A": CLOSE.read_bytes()})
        limit = min(deadline, now()+8)
        data = decode(reply(payload, limit))
        if data not in (dict(page="notice", action="close", control="A"),
                        dict(page="unknown", action="wait", control=None),
                        dict(page="unknown", action="stop", control=None)):
            raise FlowError("Unsupported panel suggestion")
        if data["action"] == "stop":
            raise FlowError("Panel recovery stopped")
        if data["action"] == "wait" or now() >= limit:
            return None
        current, panel = refresh()
        if (not panel or current != context or panel.frame_id in {p.frame_id for p in observations}
                or not third.time < panel.time <= now() < limit or panel.signature() != first.signature()):
            return None
        return Intent("tap", panel.close)
