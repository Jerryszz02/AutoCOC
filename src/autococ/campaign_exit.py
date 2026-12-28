"""One evidence-bound exit after a tool trial has irreversibly stopped deploying."""
import math
import re
import time

from .errors import FlowError
from .hybrid_battle import _clear_view, _input_window
from .scene import surrender_dialog_evidence
from .single_round import PRICE, RoundSession


def _require(condition):
    if not condition:
        raise FlowError("Unverified interrupted battle exit")


def _surface(frame):
    obs = frame.observations
    _require(.8 <= frame.confidence <= 1
             and tuple(obs.get("source_resolution", ())) == (2560, 1440)
             and tuple(obs.get("baseline_resolution", ())) == (1280, 720)
             and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
             and not any(obs.get(k) for k in (
                 "account_in_use", "battle_reward", "battle_reward_claim", "event_panel", "request_dialog",
                 "settlement", "star_bonus", "event_reward_track")))
    text = "".join("".join(row["text"].split()) for row in obs["ocr"])
    _require(not re.search("宝石|购买|支付|充值|领取|开宝箱|选择一项奖励|部落竞赛|另一个设备|断开连接|维护", text))
    return obs


def _button(obs, name, allowed, area):
    options = [v for v in obs["buttons"] if v["name"] == name]
    _require(len(options) == 1)
    item = options[0]
    x, y, r, b = item["bbox"]
    _require(all(type(n) is int for n in (x, y, r, b))
             and area[0] <= x < r <= area[2] and area[1] <= y < b <= area[3]
             and item["text"] in allowed and .95 <= item["confidence"] <= 1
             and list(item["point"]) == [(x+r)//2, (y+b)//2])
    rows = [v for v in obs["ocr"] if v.get("bbox") and v["text"] in allowed
            and area[0] <= v["bbox"][0] and area[1] <= v["bbox"][1]
            and v["bbox"][2] <= area[2] and v["bbox"][3] <= area[3]]
    _require(len(rows) == 1 and rows[0]["text"] == item["text"] and .95 <= rows[0]["confidence"] <= 1
             and tuple(rows[0]["bbox"]) == (x, y, r, b))
    return item


def exit_button(frame):
    obs = _surface(frame)
    scout = frame.scene == "enemy_village"
    hud = obs.get("battle") or {}
    _require((scout or frame.scene == "battle") and not obs.get("surrender_dialog")
             and hud.get("phase") == ("scout" if scout else "active")
             and sorted(v["name"] for v in obs["buttons"]) == (["end_battle", "next"] if scout else ["end_battle"]))
    _clear_view(frame)
    item = _button(obs, "end_battle", {"结束战斗"} if scout else {"结束战斗", "放弃"}, (45, 515, 140, 566))
    _require(86 <= item["point"][0] <= 98 and 535 <= item["point"][1] <= 545)
    return item


def confirmation(frame):
    obs = _surface(frame)
    dialog = surrender_dialog_evidence(obs["ocr"])
    _require(frame.scene == "popup" and dialog and obs.get("surrender_dialog") == dialog
             and sorted(v["name"] for v in obs["buttons"]) == ["cancel", "confirm"])
    cancel = _button(obs, "cancel", {"取消"}, (420, 400, 590, 520))
    item = _button(obs, "confirm", {"确定"}, (690, 400, 870, 520))
    _require(tuple(cancel["bbox"]) == tuple(dialog["cancel"]["bbox"])
             and tuple(item["bbox"]) == tuple(dialog["confirm"]["bbox"]))
    return item


def deadline(frame):
    obs = frame.observations
    at = obs.get("observed_at_monotonic")
    _require(type(at) in (int, float) and math.isfinite(at))
    if frame.scene == "popup":
        return at+8
    if frame.scene == "enemy_village":
        from .prepared_battle import _remaining_seconds
        seconds = _remaining_seconds(frame)
        _require(0 < seconds <= 30)
    else:
        seconds = (obs.get("battle") or {}).get("countdown_seconds")
        _require(type(seconds) is int and 0 < seconds <= 180)
    return min(at+8, at+seconds-1.5)


def _tap(session, frame, item, generation):
    _require(session.last_snapshot is frame and session.pending.action == "battle"
             and not session.board and session._input_attempt_generation == generation
             and not session._uncertain_input and 0 <= time.monotonic()-frame.observations["observed_at_monotonic"] < 8)
    with _input_window(session, deadline(frame)):
        # This scoped call still runs the trial's device, snapshot, display,
        # stop and input-receipt guards. No navigation permission is added.
        RoundSession.tap(session, frame, item["point"], reason=f"Recognized {item['name']}: {item['text']}")
    _require(session._input_attempt_generation == generation+1 and not session._uncertain_input)


def finish(session, metrics, evidence):
    """Use fresh full observations. Never reuse the frame or replay either tap."""
    session.check_device()
    partial = metrics["deployment"]
    count = metrics["search_count"]
    _require(not session.board and session.pending.action == "battle" and session.paid_frame is None
             and not session._uncertain_input and not getattr(session, "_exit_started", False)
             and (session.client_version, session.client_version_code) == ("19.32.21", 190032022)
             and metrics.get("deployment_error") and not partial.get("completed")
             and not partial.get("interruption") and not metrics.get("next_search_cost_unconfirmed")
             and type(count) is int and count in (1, 2)
             and metrics["search_cost_gold"] == metrics["confirmed_search_cost_gold"] == count*PRICE
             and len(metrics["searches"]) == count
             and all(s["search_cost_gold"] == PRICE for s in metrics["searches"]))
    session._exit_started = True
    generation = session._input_attempt_generation
    current = session.observe("continuous-line-failure-check")
    evidence.append(current.screenshot_path)
    if current.scene == "settlement":
        return current
    item = exit_button(current)
    _require(0 <= time.monotonic()-current.observations["observed_at_monotonic"] < 8)
    if current.scene == "enemy_village" and time.monotonic()+1 >= deadline(current):
        # At the phase boundary, get the new active HUD rather than tapping
        # a stale control or waiting through a full unplayed battle.
        current = session.wait_for({"battle", "settlement"}, timeout_sec=12, label="trial-exit-active")
        evidence.append(current.screenshot_path)
        if current.scene == "settlement":
            return current
        item = exit_button(current)
    if current.scene == "battle" and time.monotonic()+.5 >= deadline(current):
        # The last seconds cannot authorize a tap on the upcoming result.
        settled = session.wait_for({"settlement"}, timeout_sec=8, label="trial-exit-settled")
        evidence.append(settled.screenshot_path)
        return settled
    _require(time.monotonic()+.5 < deadline(current))
    receipt = metrics["early_exit"] = dict(frame=str(current.screenshot_path), confirmation=None)
    _tap(session, current, item, generation)
    session._exit_prompt_generation = generation+1
    try:
        after = session.wait_for({"popup", "village", "settlement"}, timeout_sec=35, label="trial-exit-result")
        evidence.append(after.screenshot_path)
        if after.scene == "popup":
            receipt["confirmation"] = str(after.screenshot_path)
            _tap(session, after, confirmation(after), generation+1)
    finally:
        session._exit_prompt_generation = None
    if after.scene == "popup":
        after = session.wait_for({"village", "settlement"}, timeout_sec=35, label="trial-exit-confirmed")
        evidence.append(after.screenshot_path)
    _require(after.scene in ("village", "settlement") and after.screenshot_path != current.screenshot_path)
    receipt.update(result=str(after.screenshot_path), scene=after.scene)
    return after
