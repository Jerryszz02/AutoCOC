"""Read-only event navigation and a single guarded challenge acceptance."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import re
import time

from .clan_games_scene import (
    TITLE, SCREEN, STATES, center, exact, field, intersects, norm, ratio, read_panel, rows, seconds,
)
from .errors import FlowError, OCRError
from .home_evidence import home_navigation_verified
from .images import read_frame

TEMPLATE = Path(__file__).resolve().parents[2] / "assets/templates/daily_event_calendar_18_647_2.png"
BLOCKED = re.compile(r"连接断开|重新载入|另一个设备|支付|购买|宝石|续时|使用钻石|确定要|确认|取消|选择一项奖励|切换账号|断线|重新连接|维护中|确定|稍后再试")


def calendar_point(session, frame):
    """Match the complete 2x icon and its stable interior at the same offset."""
    import cv2

    if (session.client_version, getattr(session, "client_version_code", None)) != ("19.32.21", 190032022):
        raise FlowError("Calendar icon version not verified")
    try:
        pixels = read_frame(frame.screenshot_path)
        template = read_frame(TEMPLATE)
    except (OSError, cv2.error) as exc:
        raise FlowError("Calendar icon evidence unavailable") from exc
    if (pixels is None or pixels.shape != (1440, 2560, 3)
            or template is None or template.shape != (35, 42, 3)):
        raise FlowError("Calendar icon resolution not verified")
    icon = cv2.resize(template, (84, 70), interpolation=cv2.INTER_LINEAR)
    search = pixels[1220:1420, 540:730]
    scores = cv2.matchTemplate(search, icon, cv2.TM_CCOEFF_NORMED)
    _, full, _, (x, y) = cv2.minMaxLoc(scores)
    point = (540 + x + 42, 1220 + y + 35)
    # The earlier high-scoring Home captures are one pixel higher. Only the
    # exact observed new position may use the lower whole-icon floor.
    if point not in {(627, 1347), (627, 1348)} or not full >= (.92 if point == (627, 1348) else .94):
        raise FlowError("Calendar icon position or whole icon not verified")
    # Exclude the variable top strip only for this second comparison. Never
    # search again for a different interior or derive a tap from the crop.
    core = search[y + 10:y + 70, x:x + 84]
    score = cv2.matchTemplate(core, icon[10:], cv2.TM_CCOEFF_NORMED)[0, 0]
    if not score >= .965:
        raise FlowError("Calendar icon interior not verified")
    return tuple(round(v / 2) for v in point)


def _event_rows(frame):
    """Visible event headers paired with a right-aligned countdown."""
    lines = rows(frame, (185, 85, 1080, 640))
    found = []
    for title, box in lines:
        if not (box[0] < 245 and box[2] <= 815 and title != "今日活动"):
            continue
        y = center(box)[1]
        near = [(t, b) for t, b in lines if abs(center(b)[1] - y) <= 15]
        # On the last day the label and timer can share a single OCR box.
        # This remains a passive row anchor. open_control checks the button separately.
        clocks = [(t, b) for t, b in near if b[0] >= 800]
        if title in ("部落竞赛", "突袭周末") and len(clocks) == 1:
            text, bounds = clocks[0]
            if title == "突袭周末" and not (210 <= box[0] < box[2] <= 300
                                              and 20 <= box[3]-box[1] <= 36
                                              and abs(center(bounds)[1]-y) <= 5):
                continue
            merged = re.fullmatch(r"剩余时间[:：]([0-9]{1,2}小时[0-9]{1,2}分(?:钟)?)", text)
            if merged and 820 <= bounds[0] <= 845 and 1025 <= bounds[2] <= 1065:
                try:
                    if 0 < seconds(merged[1]) < 86400:
                        found.append((title, y))
                except FlowError:
                    pass
                continue
        if not any(t in ("剩余时间：", "剩余时间:") and 800 <= b[0] < 870 for t, b in near):
            continue
        for t, b in near:
            if b[0] < 915:
                continue
            try:
                if seconds(t) > 0:
                    found.append((title, y))
                    break
            except FlowError:
                continue
    return found


def _list_header(frame):
    if not exact(frame, "活动", (540, 10, 740, 90)):
        return False
    # This X is a passive anchor, never a tap target. When it is less
    # certain, require two independently timed rows at different heights.
    hits = [r for r in frame.observations.get("ocr", []) if r["text"] == "X"
            and 995 <= r["bbox"][0] < r["bbox"][2] <= 1090
            and 15 <= r["bbox"][1] < r["bbox"][3] <= 86]
    if len(hits) != 1:
        return False
    score = hits[0]["confidence"]
    if .95 <= score <= 1:
        return True
    ys = [y for _, y in _event_rows(frame)]
    return bool(.90 <= score < .95 and ys and max(ys) - min(ys) >= 190)


def event_list(frame):
    # Today's heading may scroll out of sight. The fixed bar alone also
    # appears on other pages, so require a timed event in that case.
    return bool(exact(frame, "活动", (540, 10, 740, 90)) and (
        exact(frame, "今日活动", (150, 75, 445, 175)) or _list_header(frame) and _event_rows(frame)))


def _passive_banner(frame, text, box):
    """Only the observed header/body copy, never a price or a payment control."""
    if not _list_header(frame) or not _event_rows(frame):
        return False
    return (95 <= box[1] < box[3] <= 640 and (
        text == "1宝石哥布林研究工人" and 200 <= box[0] < box[2] <= 450
        or text == "Clash圣诞节到啦！1宝石哥布林研究工人也来为" and 545 <= box[0] < box[2] <= 1055))


def safe_event_list(frame):
    return bool(_list_header(frame) and _event_rows(frame)
                and all(not BLOCKED.search(norm(r["text"])) or _passive_banner(frame, norm(r["text"]), r["bbox"])
                        for r in frame.observations["ocr"]))


def open_control(frame):
    """Bind the Open control and the live clock to this heading, never the next event."""
    heading = exact(frame, "部落竞赛", (185, 85, 820, 560))
    if not event_list(frame) or not heading:
        raise FlowError("No unique Clan Games section")
    y = heading[1]
    box = exact(frame, "打开", (835, y, 1080, min(695, y + 205)))
    if not box or not 40 <= center(box)[1] - y <= 195:
        raise FlowError("No unique Open control in Clan Games section")
    clocks = []
    for text, timer_box in rows(frame, (185, y - 10, 1080, center(box)[1] + 25)):
        try:
            value = seconds(re.sub(r"^(?:剩余时间|剩余|结束倒计时)[:：]?", "", text))
            clocks.append((value, timer_box))
        except FlowError:
            pass
    if (len(clocks) != 1 or clocks[0][0] <= 0 or clocks[0][1][0] < 820
            or abs(center(clocks[0][1])[1] - center(heading)[1]) > 18):
        raise FlowError("Clan Games section clock unconfirmed")
    return center(box)


def panel(frame):
    from .clan_games_scene import observed_board
    if exact(frame, "您的积分", (150, 590, 340, 645)) and observed_board(frame) is not None:
        return True
    return (exact(frame, "部落竞赛", TITLE) and not event_list(frame)
            and any(t in STATES or t.startswith(("个人积分", "竞赛剩余时间", "我的积分"))
                    for t, _ in rows(frame)))


def confirm_display_timer(frame, provider):
    """Recheck just one low-confidence display timer using the native-resolution line."""
    if (not exact(frame, "放弃", (835, 300, 1000, 391)) or not exact(frame, "您的积分", (135, 607, 365, 680))
            or not exact(frame, "部落竞赛", (135, 15, 360, 122)) or not hasattr(provider, "recognize_line")):
        return frame
    entries = frame.observations["ocr"]
    candidates = [item for item in entries if 670 <= item["bbox"][0] < item["bbox"][2] <= 829
                  and 337 <= item["bbox"][1] < item["bbox"][3] <= 390]
    if len(candidates) != 1 or not .9 <= candidates[0]["confidence"] < .95:
        return frame
    timer = candidates[0]
    try:
        if seconds(norm(timer["text"])) <= 0:
            return frame
    except FlowError:
        return frame
    result = provider.recognize_line(frame.screenshot_path, tuple(round(2 * n) for n in timer["bbox"]))
    if (len(result) != 1 or not .95 <= result[0].confidence <= 1
            or norm(result[0].text) != norm(timer["text"])):
        return frame
    corrected = {**timer, "confidence": result[0].confidence, "text": result[0].text}
    data = {**frame.observations, "ocr": [corrected if r is timer else r for r in entries]}
    return replace(frame, observations=data)


def confirm_board_counters(frame, provider):
    """Re-read weak counters on the non-actionable, uncalibrated icon board only."""
    from .clan_games_scene import observed_board
    import cv2
    import numpy as np

    data = frame.observations
    if (frame.scene not in {"unknown", "goal_panel"}
            or tuple(data.get("baseline_resolution", ())) != SCREEN[2:]
            or tuple(data.get("source_resolution", ())) != (2560, 1440)
            or not callable(getattr(provider, "recognize_line_image", None))
            or not exact(frame, "部落竞赛", (135, 15, 360, 122))
            or not exact(frame, "您的积分", (135, 607, 365, 680))):
        return frame
    entries = data["ocr"]
    updates = {}
    source = None
    for roi, labels in [((135, 530, 365, 607), {"剩余时间：", "剩余时间:"}),
                        ((135, 607, 365, 680), {"您的积分"})]:
        hits = [(i, row) for i, row in enumerate(entries) if intersects(row["bbox"], roi)]
        if len(hits) != 2:
            return frame
        (_, label), (i, value) = sorted(hits, key=lambda pair: pair[1]["bbox"][1])
        if norm(label["text"]) not in labels or not .95 <= label["confidence"] <= 1:
            return frame
        if .95 <= value["confidence"] <= 1:
            continue
        l, t, r, b = value["bbox"]
        old = norm(value["text"])
        personal = "您的积分" in labels
        if (not .85 <= value["confidence"] < .95
                or not (roi[0] <= l < r <= roi[2] and roi[1] <= t < b <= roi[3])
                or not (50 <= r-l <= 215 and 15 <= b-t <= 54)
                or (personal and not re.fullmatch(r"[0-9,]+/[0-9,]+", old))):
            return frame
        if source is None:
            source = read_frame(frame.screenshot_path)
            if source is None or source.shape != (1440, 2560, 3):
                return frame
        patch = source[round(2*t):round(2*b), round(2*l):round(2*r)]
        white = np.where(patch.min(axis=2) > 195, 255, 0).astype(np.uint8)
        if not .04 <= np.mean(white > 0) <= .75:
            return frame
        try:
            color = provider.recognize_line_image(patch)
            binary = provider.recognize_line_image(white)
            if (len(color) != 1 or len(binary) != 1
                    or not all(.98 <= item.confidence <= 1 for item in (color[0], binary[0]))):
                return frame
            text = norm(color[0].text)
            if text != norm(binary[0].text):
                return frame
            if personal:
                parsed = ratio(text, "")
                try:
                    previous = ratio(old, "")
                except FlowError:
                    previous = None
                # Never break a tie between two plausible numeric readings.
                if previous is not None and parsed != previous:
                    return frame
            elif text != old or seconds(text) <= 0:
                return frame
        except (OCRError, FlowError, cv2.error, OSError, ValueError):
            return frame
        updates[i] = dict(value, text=text, confidence=min(color[0].confidence, binary[0].confidence))
    if not updates:
        return frame
    candidate = replace(frame, observations=dict(data, ocr=[updates.get(i, original)
                                                            for i, original in enumerate(entries)]))
    # This fallback must never create a challenge or enable an action.
    reading = observed_board(candidate)
    return candidate if reading and reading.page == "board" and not reading.cards and not reading.challenge else frame


def home(frame):
    return home_navigation_verified(frame) and frame.observations.get("village_type") == "home"


def accept_button(frame, roi):
    box = exact(frame, "接受挑战", roi)
    if not box or field(frame, roi) != "接受挑战":
        raise FlowError("No unique free challenge acceptance control")
    import cv2
    import numpy as np
    pixels = cv2.imread(str(frame.screenshot_path))
    if pixels is None or pixels.shape[:2] != (1440, 2560):
        raise FlowError("Games button frame unreadable")
    l, t, r, b = (2 * v for v in roi)
    hsv = cv2.cvtColor(pixels[t:b, l:r], cv2.COLOR_BGR2HSV)
    if np.mean(cv2.inRange(hsv, (35, 90, 90), (85, 255, 255)) > 0) < .35:
        raise FlowError("Challenge acceptance control inactive")
    return center(box)


class Navigator:
    def __init__(self, session, profile, evidence):
        self.session, self.profile, self.evidence = session, profile, evidence
        self.seen = set()

    def observe(self, label):
        self.session.check_device()
        frame = self.session.observe("games-" + label)
        self.evidence.append(frame.screenshot_path)
        data = frame.observations
        now = time.monotonic()
        stamp = data.get("observed_at_monotonic")
        if (frame.screenshot_path in self.seen or frame is not self.session.last_snapshot
                or type(stamp) not in (int, float) or not 0 <= now - stamp <= 15
                or tuple(data.get("baseline_resolution", ())) != SCREEN[2:]
                or tuple(data.get("source_resolution", ())) != (2560, 1440)
                or frame.scene not in {"unknown", "goal_panel", "popup", "village"}):
            raise FlowError("Unexpected or stale games observation")
        self.seen.add(frame.screenshot_path)
        for row in data.get("ocr", []):
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise FlowError("Malformed games OCR")
            box = row.get("bbox")
            if (not isinstance(box, (tuple, list)) or len(box) != 4
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in box)
                    or BLOCKED.search(norm(row["text"])) and not _passive_banner(frame, norm(row["text"]), box)):
                raise FlowError("Unsafe games screen")
        provider = getattr(getattr(self.session, "recognizer", None), "provider", None)
        checked = confirm_display_timer(frame, provider)
        if checked is not frame:
            self.session.event("games_timer_verified", frame=str(frame.screenshot_path))
            self.session.last_snapshot = checked
        elif self.profile is None and getattr(self.session, "client_version", None) == "19.32.21":
            checked = confirm_board_counters(frame, provider)
            if checked is not frame:
                self.session.event("games_counters_verified", frame=str(frame.screenshot_path))
                self.session.last_snapshot = checked
        return checked

    def wait(self, label, predicate):
        for _ in range(3):
            frame = self.observe(label)
            if predicate(frame):
                return frame
        raise FlowError(f"Unconfirmed games transition: {label}")

    def anchored(self, frame):
        if frame is not self.session.last_snapshot or not (event_list(frame) or panel(frame)):
            raise FlowError("Stale or unanchored games panel")
        anchored = replace(frame, scene="goal_panel", confidence=.95)
        self.session.last_snapshot = anchored
        return anchored

    def leave_exhausted(self, prior, listing):
        """A verified bottom-of-list is enough to leave, never to claim a board read."""
        for f in (prior, listing):
            obs = f.observations
            if (f.scene != "unknown" or not obs.get("event_panel") or obs.get("buttons")
                    or not obs.get("frame_id") or obs.get("repeated_pixels")
                    or any(obs.get(k) for k in ("account_in_use", "battle_reward", "surrender_dialog",
                                               "star_bonus", "cloud_cover", "request_dialog"))
                    or not safe_event_list(f) or exact(f, "部落竞赛", (185, 85, 820, 640))):
                raise FlowError("Unverified event list exit")
        if (prior.screenshot_path == listing.screenshot_path
                or prior.observations["frame_id"] == listing.observations["frame_id"]
                or _event_rows(prior) != _event_rows(listing)):
            raise FlowError("Unstable event list exit")
        self.session.check_device()
        self.session.pending.check()
        self.session.back(self.anchored(listing), reason="Close event list")
        time.sleep(.65)
        self.wait("empty-list-home", home)

    def find_games(self, listing):
        previous = prior = None
        for step in range(5):
            heading = exact(listing, "部落竞赛", (185, 85, 820, 640))
            if heading and (heading[1] < 455 or exact(listing, "打开", (835, heading[1], 1080, 640))):
                point = open_control(listing)
                # After a swipe the dialog can still be moving. Re-read the
                # complete section before using a button on the right.
                for _ in range(3):
                    fresh = self.wait("list-confirm", event_list)
                    checked = open_control(fresh)
                    if math.dist(point, checked) <= 3:
                        self.session.tap(self.anchored(fresh), checked, reason="View Clan Games")
                        time.sleep(.65)
                        return self.wait("panel", panel)
                    point = checked
                raise FlowError("Clan Games section moved during verification")
            signature = _event_rows(listing)
            if (signature == previous and not heading
                    and getattr(self.session, "client_version", None) == "19.32.21"
                    and getattr(self.session, "desktop_allowance", None) is not None):
                self.leave_exhausted(prior, listing)
                raise FlowError("本期活动列表未找到部落竞赛，已回村，未接取")
            if (step == 4 or signature == previous or not safe_event_list(listing)
                    or any(t == "部落竞赛" and y < 455 for t, y in signature)):
                raise FlowError("No verified Clan Games section in visible events")
            previous, prior = signature, listing
            self.session.swipe_event_list(self.anchored(listing))
            time.sleep(.8)  # Let the scroll coast before checking the fixed bar and card positions.
            listing = self.wait("scroll", event_list)
        raise FlowError("Clan Games list exhausted")

    def open(self):
        current = self.observe("home")
        if not home(current):
            raise FlowError("Unconfirmed main village before games")
        self.session.tap(current, calendar_point(self.session, current), reason="Open event list")
        # The initial zoom moves the passive gem banner outside its verified
        # bounds. Let the panel settle before checking it, never relax BLOCKED.
        time.sleep(.65)
        return self.find_games(self.wait("list", event_list))

    def read(self, frame):
        return read_panel(frame, self.profile)

    def reread(self):
        frame = self.wait("reread", panel)
        return frame, self.read(frame)

    def inspect_current(self, frame):
        """Inspect only a twice-confirmed gold card with a progress counter."""
        from .clan_games_scene import observed_board, observed_progress
        first = observed_board(frame)
        ratio = observed_progress(frame)
        if (self.profile is not None or frame is not self.session.last_snapshot
                or not first or first.page != "active" or not ratio or ratio[0] >= ratio[1]):
            raise FlowError("No verified active challenge")
        fresh, current = self.reread()
        if (current.signature() != first.signature() or observed_progress(fresh) != ratio
                or current.remaining is None or current.remaining > first.remaining):
            raise FlowError("Active challenge changed before inspection")
        self.session.pending.check()
        self.session.tap(self.anchored(fresh), (548, 199), reason="Inspect active Clan Games progress")

    def close_detail(self, frame):
        from .clan_games_scene import observed_detail
        if frame is not self.session.last_snapshot or not observed_detail(frame):
            raise FlowError("Unconfirmed active challenge overlay")
        anchored = replace(frame, scene="goal_panel", confidence=.95)
        self.session.last_snapshot = anchored
        self.session.back(anchored, reason="Close active challenge details")
        time.sleep(.65)  # The closing animation can retain the old card over Home.
        return self.wait("after-detail", lambda f: panel(f) or event_list(f) or home(f))

    def read_current(self, frame, board, progress):
        """Read the existing task twice, then leave through verified navigation only."""
        from .clan_games_scene import observed_detail
        self.inspect_current(frame)
        time.sleep(.65)
        first = observed_detail(self.wait("current", observed_detail))
        fresh = self.wait("current-confirm", observed_detail)
        detail = observed_detail(fresh)
        if (not first or not detail or first != {**detail, "countdown": first["countdown"]}
                or not 0 <= first["countdown"] - detail["countdown"] <= 60
                or (detail["progress"], detail["target"]) != progress
                or (detail["personal_score"], detail["personal_cap"]) != (board.score, board.cap)):
            raise FlowError("Active challenge readings conflict")
        self.return_from_detail(fresh)
        return detail

    def return_from_detail(self, fresh):
        after = self.close_detail(fresh)
        if panel(after):
            self.close(after)
        elif event_list(after):
            self.session.back(self.anchored(after), reason="Close event list")
            return self.wait("home-after-detail", home)
        elif home(after):
            return after
        else:
            raise FlowError("Unverified return after active challenge")
        return self.session.last_snapshot

    def close(self, frame):
        self.session.back(self.anchored(frame), reason="Close Clan Games")
        time.sleep(.5)
        previous = self.wait("return", lambda f: event_list(f) or home(f))
        if event_list(previous):
            self.session.back(self.anchored(previous), reason="Close event list")
            self.wait("home-after", home)

    def detail(self, frame, key, board):
        # Only a calibrated, fully read card body, never model coordinates.
        point = center(self.profile.slots[key])
        self.session.tap(self.anchored(frame), point, reason="Inspect Clan Games " + key)
        for _ in range(3):
            frame, reading = self.reread()
            if reading.page != "board" or board.signature() != reading.signature():
                return frame, reading
        raise FlowError("Challenge detail did not open")

    def accept(self, frame, before, check_budget):
        point = accept_button(frame, self.profile.boxes["accept"])
        pending = self.session.pending
        self.session.check_device()
        check_budget()
        started = time.monotonic()
        pending.begin("clan_games_accept")
        self.session.tap(self.anchored(frame), point, reason="Accept verified Clan Games challenge")
        for _ in range(3):
            frame, after = self.reread()
            if (after.score, after.cap, after.challenge) != (before.score, before.cap, before.challenge):
                break
            if after.page == "active" and after.progress == 0:
                again, confirmed = self.reread()
                elapsed = time.monotonic() - started
                if (after.signature() != confirmed.signature() or confirmed.countdown > after.countdown
                        or before.challenge.duration_sec - confirmed.countdown > elapsed + 65):
                    break
                pending.confirm("clan_games_accept")
                pending.check()
                return again, confirmed
            if after.page != "detail":
                break
        raise FlowError("Games acceptance unconfirmed; pending marker retained")
