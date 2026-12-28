"""Local daily decisions. An intent is never a device or effect receipt."""
from dataclasses import dataclass, replace
import math
import re

import cv2

from . import campaign_chest, campaign_recovery, clan_games_navigation as games, league_menu
from .clan_games_scene import observed_board, observed_detail, observed_progress
from .errors import FlowError
from .home_evidence import home_navigation_verified
from .hybrid_acceptance import Refused
from .hybrid_battle_map import image_at
from .recovery import welcome_back_point
from .scene import SceneSnapshot
from .vision import recognize_village_type


@dataclass(frozen=True)
class Layout:
    client_version: str = "19.32.21"
    client_version_code: int = 190032022


@dataclass(frozen=True)
class Intent:
    operation: str
    point: tuple[int, int] | None = None
    end: tuple[int, int] | None = None
    duration_ms: int = 0


@dataclass(frozen=True)
class Page:
    name: str
    action: Intent | None = None
    signature: tuple = ()


WAIT = Page("wait")
DANGER = Page("blocked")
BLOCK = re.compile(r"另一个设备|登录|登陆|验证码|切换账号|确认购买|支付|充值|强制更新|维护中|花费.*宝石|[¥￥]")
ROUTES = {"games": "home", "menu": "home", "return": "settlement", "checkpoint": "checkpoint", "chest": "chest"}


def _button(obs, name, x, y):
    hits = [b for b in obs["buttons"] if b["name"] == name]
    if len(hits) == 1 and .93 <= hits[0]["confidence"] <= 1:
        point = tuple(hits[0]["point"])
        if all(type(n) is int for n in point) and math.dist(point, (x, y)) <= 4:
            return Intent("tap", point)
    raise FlowError("Control missing, ambiguous or outside its safe region")


def _color(frame, x, y, green=False):
    patch = image_at(frame.screenshot_path)[y-25:y+25, x-32:x+32]
    limits = ((0, 161, 0), (99, 255, 199)) if green else ((0, 91, 181), (89, 214, 255))
    return cv2.countNonZero(cv2.inRange(patch, *limits)) / 3200


def _events(frame):
    if games.event_list(frame):
        if not games.safe_event_list(frame):
            return DANGER
        rows = tuple(games._event_rows(frame))
        if any(title == "部落竞赛" and y < 455 for title, y in rows):
            point = games.open_control(frame)
            if _color(frame, *point, True) < .25:
                return DANGER
            return Page("open", Intent("tap", point))
        return Page("list", Intent("swipe", (390, 526), (390, 246), 800), rows)
    if any(games.BLOCKED.search(games.norm(r["text"])) for r in frame.observations["ocr"]):
        return DANGER
    board = observed_board(frame)
    if board:
        progress = observed_progress(frame)
        if board.page == "active" and progress and progress[0] < progress[1]:
            return Page("active", Intent("tap", (548, 199)), (board.signature(), progress))
        return Page("board", Intent("back"), board.signature())
    detail = observed_detail(frame)
    if detail:
        return Page("detail", Intent("back"), (detail["progress"], detail["target"], detail["personal_score"]))
    return WAIT


def _checkpoint(frame):
    """Only standalone historical inputs. A matched return does not prove the UI effect."""
    obs = frame.observations
    if frame.scene == "disconnected":
        return Page("reload", Intent("tap", tuple(campaign_recovery.reload_point(frame))))
    if frame.scene == "popup":
        point = welcome_back_point(frame)
        if (point and len(obs["buttons"]) == 1 and _color(frame, 655, 601, True) > .25
                and list(_button(obs, "confirm", 655, 601).point) == point):
            return Page("defense", Intent("tap", tuple(point)))
        return DANGER
    if frame.scene not in ("unknown", "battle_reward"):
        return DANGER
    raw = frame
    if frame.scene == "battle_reward":
        proof = obs.get("battle_reward")
        if not proof or obs["buttons"] != [proof["button"]]:
            return DANGER
        raw = replace(frame, scene="unknown", observations=dict(obs, buttons=[], battle_reward=None))
    for read in (campaign_chest.chest, campaign_chest._ore_result, campaign_chest._potion_result):
        try:
            proof = read(raw)
        except (Refused, ValueError):
            continue
        if raw is not frame and proof != obs["battle_reward"]:
            return DANGER
        action = Intent("tap", tuple(proof["button"]["point"]))
        if "remaining" in proof:
            return Page("chest", action, (proof["rarity"], proof["remaining"]))
        return Page("reward", action, (proof["item"], proof["amount"]))
    campaign_chest.animation(raw)
    return WAIT


def recognize(frame: SceneSnapshot, layout: Layout, route: str) -> Page:
    """Re-evaluate local pixels and anchors. OCR rows can come from the archive."""
    obs = frame.observations
    if (layout != Layout() or tuple(obs["baseline_resolution"]) != (1280, 720)
            or tuple(obs["source_resolution"]) != (2560, 1440)
            or any(obs.get(key) is not None for key in ("account_in_use", "surrender_dialog", "request_dialog",
                                                        "battle_reward_claim", "event_reward_track"))
            or frame.scene in {"account_in_use", "maintenance"}
            or BLOCK.search("".join("".join(r["text"].split()) for r in obs["ocr"]))):
        return DANGER
    if obs.get("repeated_pixels") or (obs.get("cloud_cover") or {}).get("obscured"):
        return WAIT
    if route == "checkpoint" or route == "chest" and frame.scene != "village":
        return _checkpoint(frame)
    if (obs.get("battle_reward") is not None or any(button.get("name") in {
            "send", "confirm", "cancel", "buy", "purchase", "retry", "accept_challenge", "claim_battle_reward"
    } for button in obs.get("buttons", []))):
        return DANGER
    if frame.scene == "village":
        if (not home_navigation_verified(frame) or obs.get("village_type") != "home"
                or obs.get("event_panel") or obs.get("settlement")
                or recognize_village_type(frame.screenshot_path, client_version=layout.client_version)["type"] != "home"):
            return DANGER
        if not any(b["name"] == "attack" and b["confidence"] >= .93 for b in obs["buttons"]):
            return WAIT
        action = Intent("tap", games.calendar_point(layout, frame)) if route == "games" else _button(obs, "attack", 82, 628)
        return Page("home", action)
    if frame.scene == "search":
        if (obs.get("mode") != "regular"
                or not any(b["name"] == "edit_army" for b in obs["buttons"])):
            return DANGER
        if _color(frame, 195, 518) < .40:
            return WAIT
        return Page("menu", _button(obs, "find_match_regular", 195, 518))
    if frame.scene == "training":
        army = obs.get("army") or {}
        if not army.get("troops") or _color(frame, 1148, 643, True) < .22:
            return DANGER
        _button(obs, "attack", 1148, 643)  # Stop before paid search.
        return Page("army", signature=tuple((army[k]["used"], army[k]["capacity"])
                                           for k in ("troops", "spells", "heroes")))
    if frame.scene == "settlement":
        if not obs.get("settlement") or _color(frame, 641, 620, True) < .30:
            return DANGER
        return Page("settlement", _button(obs, "return_home", 641, 620))
    if frame.scene not in ("unknown", "goal_panel", "league_recap"):
        return DANGER
    if route == "games":
        return _events(frame)
    if route == "menu" and frame.scene in {"unknown", "league_recap"}:
        try:
            point, text = league_menu.panel(frame)
        except (ValueError, Refused):
            return WAIT
        return Page("league", Intent("tap", tuple(point)), tuple(text))
    return WAIT


class Navigation:
    """One task. Old frames and animations consume time, never another tap."""

    def __init__(self, route: str):
        self.route = route
        self.phase = ROUTES[route]
        self.previous = self.started = self.last_at = None
        self.repeats = 0
        self.rows = set()
        self.progress = None
        self.hammers = 4
        self.rarity = "ordinary"

    def _advance(self, phase, action=None):
        self.phase, self.previous, self.started = phase, None, self.last_at
        return action

    def step(self, page: Page, at: float) -> Intent | None:
        if self.phase in ("done", "stopped"):
            raise FlowError("Navigation already ended")
        if self.started is None:
            self.started = at
        if (not math.isfinite(at) or self.last_at is not None and at <= self.last_at
                or at - self.started >= 30 or page == DANGER):
            self.phase = "stopped"
            raise FlowError("Unsafe, expired or out-of-order navigation frame")
        self.last_at = at
        prior, self.previous = self.previous, page
        self.repeats = self.repeats + 1 if page == prior else 1
        if page == WAIT:
            return None
        name, phase = page.name, self.phase
        if phase == "chest" and name == "chest":
            rarity, remaining = page.signature
            if remaining == self.hammers+1:
                return None  # Previous strike is still visible.
            if (remaining == self.hammers and rarity in {"ordinary", "rare"}
                    and (self.rarity == "ordinary" or rarity == "rare")
                    and page.action == Intent("tap", (640, 390))):
                if prior != page:
                    return None
                self.hammers -= 1
                self.rarity = rarity
                return self._advance("chest" if self.hammers else "reward", page.action)
        if phase == "reward":
            if name == "chest" and page.signature[1] == 1:
                return None
            if name == "reward" and page.signature[0] in {"glowy", campaign_chest.POTION}:
                return self._advance("returning", page.action) if prior == page else None
        if phase == "checkpoint" and name in {"reload", "defense", "chest", "reward"}:
            if prior == page:
                return self._advance("acknowledgment", page.action)
            return None
        if phase == "home" and name == "home":
            return self._advance("events" if self.route == "games" else "menu", page.action)
        if phase in ("menu", "dismissed"):
            if name == "home":
                return self._advance("done") if phase == "dismissed" else None
            if name == "menu":
                return self._advance("army", page.action)
            if name == "league":
                if phase == "menu" and prior == page:
                    return self._advance("dismissed", page.action)
                return None
        if phase == "army" and name in ("menu", "army"):
            return self._advance("done") if name == "army" and prior == page else None
        if phase == "events":
            if name == "home":
                return None
            if name == "list" and len(self.rows) < 4:
                # Coasting by a few pixels cannot justify another swipe.
                if any(len(rows) == len(page.signature)
                       and all(a == b and abs(y-z) < 30 for (a, y), (b, z) in zip(rows, page.signature))
                       for rows in self.rows):
                    return None
                self.rows.add(page.signature)
                return self._advance("events", page.action)
            if name == "open":
                if prior and prior.name == "open" and math.dist(prior.action.point, page.action.point) <= 3:
                    return self._advance("board", page.action)
                return None
        if phase == "board":
            if name in ("open", "list"):
                return None
            if name in ("board", "active"):
                if self.repeats < 3:
                    return None
                if name == "active":
                    self.progress = page.signature[1]
                    return self._advance("detail", page.action)
                return self._advance("returning", page.action)
        if phase == "detail":
            if name == "active":
                return None
            if name == "detail" and page.signature[:2] == self.progress:
                return self._advance("leave_detail", page.action) if page == prior else None
        if phase == "leave_detail":
            if name == "detail":
                return None
            if name in ("board", "active"):
                return self._advance("returning", Intent("back"))
        if phase == "settlement" and name == "settlement":
            return self._advance("returning", page.action)
        if phase in ("returning", "leave_detail", "close_list"):
            if name == "home":
                return self._advance("done")
            if self.route == "games" and name in ("list", "open") and phase != "close_list":
                return self._advance("close_list", Intent("back"))
            if name in ("settlement", "board", "active", "list", "open", "reward"):
                return None
        self.phase = "stopped"
        raise FlowError("Unexpected page for this task")
