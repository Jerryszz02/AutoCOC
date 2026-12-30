"""Read the regular battle menu's collected treasure count without starting a search."""
from __future__ import annotations

import re
import time

from .errors import CapabilityUnavailable, FlowError
from .objectives import GoalProgress
from .single_round import PRICE, inventory


def _unique(rows, pattern, roi):
    left, top, right, bottom = roi
    matches = []
    for row in rows:
        x, y, r, b = row["bbox"]
        if not (left <= (x + r) / 2 <= right and top <= (y + b) / 2 <= bottom):
            continue
        match = re.fullmatch(pattern, "".join(row["text"].split()))
        if (not match or not .95 <= row["confidence"] <= 1
                or not (left <= x < r <= right and top <= y < b <= bottom)):
            raise FlowError("战场寻宝进度文字、位置或置信度不符")
        matches.append(match)
    if len(matches) != 1:
        raise FlowError("战场寻宝进度缺失或重复")
    return matches[0]


def _menu(frame):
    o = frame.observations
    if (frame.scene != "search" or not .9 <= frame.confidence <= 1 or o.get("mode") != "regular"
            or o.get("search_cost_gold") != PRICE
            or sorted(b["name"] for b in o.get("buttons", ())) != ["edit_army", "find_match_regular"]
            or not all(b["point"][1] > 450 and .90 <= b["confidence"] <= 1 for b in o["buttons"])
            or any(re.search("账号|登录|更新|连接|支付|购买|宝石|领取|确认|确定|继续|重试|放弃", row["text"])
                   for row in o.get("ocr", ()))):
        raise FlowError("未确认常规战菜单，未搜敌")


def _counter(frame):
    rows = frame.observations["ocr"]
    titles = [r for r in rows if "战场寻宝" in r["text"]]
    if not titles:
        raise CapabilityUnavailable("常规战菜单未见战场寻宝，未搜敌")
    if len(titles) != 1:
        raise FlowError("战场寻宝页面存在重复标题")
    _unique(rows, "战场寻宝", (853, 316, 1038, 375))
    _unique(rows, "已收集[：:]", (921, 478, 1042, 522))
    count = _unique(rows, r"(10|[0-9])/(10|[2468])", (907, 509, 1055, 568))
    current, unlocked = map(int, count.groups())
    if current > unlocked:
        raise FlowError("战场寻宝数量超过可收集数量")
    return current, unlocked


def _fresh(frame, frames):
    obs = frame.observations
    if (not obs.get("frame_id") or obs.get("repeated_pixels")
            or tuple(obs.get("source_resolution", ())) != (2560, 1440)
            or tuple(obs.get("baseline_resolution", ())) != (1280, 720)
            or any(obs.get(k) for k in ("account_in_use", "surrender_dialog", "request_dialog",
                                        "battle_reward", "battle_reward_claim", "star_bonus",
                                        "event_reward_track", "event_panel"))
            or (obs.get("cloud_cover") or {}).get("obscured")
            or any(f.screenshot_path == frame.screenshot_path or
                   f.observations["frame_id"] == obs["frame_id"] for f in frames)):
        raise FlowError("战场寻宝需要清晰的独立新画面")
    stamp = obs.get("observed_at_monotonic")
    if (type(stamp) not in (int, float) or not 0 <= time.monotonic() - stamp <= 20
            or frames and not frames[-1].observations["observed_at_monotonic"] < stamp):
        raise FlowError("战场寻宝画面已过期")
    frames.append(frame)
    return frame


def read_treasure(session, task, balance, previous, *, after_battle):
    """Verify both sides of a menu round-trip. Only the battle runner can pay for a search."""
    if (not hasattr(session, "desktop_allowance") or not getattr(session, "single_round", False)
            or (session.client_version, session.client_version_code) != ("19.32.21", 190032022)
            or task.kind != "event" or task.event_track != "battle_treasure" or task.strategy != "edrag_hybrid"):
        raise FlowError("战场寻宝版本或执行器不匹配")
    task.validate()
    session.pending.check()
    session.check_device()
    frames = []

    def home(frame):
        if inventory(_fresh(frame, frames)) != balance:
            raise FlowError("检查战场寻宝时主村库存发生变化")
        return frame

    home(session.observe("treasure-home"))
    current = home(session.observe("treasure-home-confirm"))
    attack = [b for b in current.observations.get("buttons", ()) if b["name"] == "attack"]
    if (len(attack) != 1 or not .93 <= attack[0]["confidence"] <= 1
            or not 80 <= attack[0]["point"][0] <= 84 or not 625 <= attack[0]["point"][1] <= 631):
        raise FlowError("战场寻宝入口不明确")
    session.pending.check()
    session.click(current, "attack")
    first = _fresh(session.wait_for({"search"}, timeout_sec=25, label="treasure-menu"), frames)
    _menu(first)
    second = _fresh(session.observe("treasure-menu-confirm"), frames)
    _menu(second)
    session.pending.check()
    session.back(second, reason="Close verified regular battle menu without searching")
    home(session.wait_for({"village"}, timeout_sec=25, label="treasure-return"))
    home(session.observe("treasure-return-confirm"))
    session.check_device()
    session.pending.check()

    def read(frame):
        try:
            return _counter(frame)
        except CapabilityUnavailable:
            return None

    counters = read(first), read(second)
    if counters == (None, None):
        raise CapabilityUnavailable("常规战菜单未见战场寻宝，未搜敌")
    if counters[0] != counters[1]:
        raise FlowError("两帧战场寻宝进度不一致，未继续")
    current, unlocked = counters[0]
    if previous is not None and (unlocked != previous["unlocked"] or
                                 current - previous["collected"] not in ((0, 1) if after_battle else (0,))):
        raise FlowError("战场寻宝期次或进度与上一场不符")
    goal = task.goal.target
    evidence = tuple(f.screenshot_path for f in frames)
    details = dict(collected=current, unlocked=unlocked, target=goal)
    session.event("desktop_battle_treasure", task=task.id, **details,
                  menus=[str(first.screenshot_path), str(second.screenshot_path)])
    if goal > unlocked:
        raise CapabilityUnavailable(f"战场寻宝已收集 {current}/{unlocked}，目标 {goal} 尚未开放，未搜敌")
    return (GoalProgress(current >= goal, current, goal, "battle_treasure", evidence, balance.copy()),
            details)
