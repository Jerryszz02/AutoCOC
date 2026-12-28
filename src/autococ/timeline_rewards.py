"""Version-pinned free chest chain. No purchases, spending gems or choosing prizes."""
from dataclasses import replace
import re
import time

from .battle_timeline import require
from .battle_rewards import observe_battle_reward_claim, record_chest_home
from .campaign_chest import chest, _ore_result, _potion_result
from .campaign_recovery import UNSAFE
from .hybrid_acceptance import Refused
from .tool_campaign import digest


def resource_potion(frame):
    import cv2
    from .campaign_chest import _result_surface
    from .campaign_recovery import _one, _need
    image, button = _result_surface(frame)
    rows = frame.observations["ocr"]
    title = _one(rows, "资源药水", (575, 180, 717, 250))
    notice = _one(rows, "仓库已满！存放不下的部分已运送到临时仓库。", (400, 542, 885, 596))
    _need(title["confidence"] >= .99 and notice["confidence"] >= .99)
    bottle = cv2.cvtColor(image[282:470, 568:734], cv2.COLOR_BGR2HSV)
    purple = cv2.inRange(bottle, (130, 110, 100), (160, 255, 255))
    _need(4550 <= cv2.countNonZero(purple) <= 4950)
    return dict(button=button, item="resource_potion", amount=None, temporary_storage=True,
                inventory_verified=False, sha256=digest(frame.screenshot_path))


def battle_cake(frame):
    from .campaign_chest import _result_surface
    from .campaign_recovery import _one, _need
    image, button = _result_surface(frame)
    rows = frame.observations["ocr"]
    title = _one(rows, "2倍战斗糕点", (570, 180, 735, 250))
    notice = _one(rows, "物品已运送到临时仓库。", (500, 542, 780, 596))
    _need(title["confidence"] >= .99 and notice["confidence"] >= .99)
    frosting = image[355:395, 590:675]
    _need((frosting.min(axis=2) > 185).mean() >= .75)
    return dict(button=button, item="double_battle_cake", amount=None, temporary_storage=True,
                inventory_verified=False, sha256=digest(frame.screenshot_path))


def identify(frame):
    if frame.scene != "unknown" or frame.observations.get("buttons"):
        return None
    for inspect in (chest, _ore_result, _potion_result, resource_potion, battle_cake):
        try:
            return inspect(frame, allow_fade=True) if inspect is chest else inspect(frame)
        except (Refused, ValueError):
            pass
    return None


def claim(frame):
    info = frame.observations.get("battle_reward_claim")
    require(frame.scene == "settlement" and info and frame.observations["buttons"] == [info["button"]]
            and info == observe_battle_reward_claim(frame.screenshot_path, frame.observations["ocr"],
                                                    client_version="19.32.21"), "Invalid free claim")
    return info


def finish(session, settlement, evidence, *, reserve=None):
    return _chain(session, settlement, evidence, reserve=reserve)


def _chain(session, settlement, evidence, *, reserve, remaining_start=4):
    require(session.client_version == "19.32.21" and session.client_version_code == 190032022
            and settlement is session.last_snapshot and not getattr(session, "_battle_reward_chain_incomplete", False),
            "Unsupported or repeated chest claim")
    session.pending._check_owner("battle")
    receipt = dict(kind="battle_chest_ui", client_version=session.client_version, status="incomplete",
                   input_attempts=[], stages=[], reward_item=None, reward_amount=None,
                   reward_inventory_verified=False, currency_reward_observed=False, returned_home=False,
                   formal_acceptance=False)
    session.battle_reward_receipt = receipt
    session._battle_reward_chain_incomplete = True
    expiry = time.monotonic() + 155

    def send(frame, proof, step):
        session.check_device()
        session.pending._check_owner("battle")
        signature = proof.get("sha256") or proof.get("frame_sha256")
        require(frame is session.last_snapshot and signature == digest(frame.screenshot_path)
                and not frame.observations.get("repeated_pixels") and not session._uncertain_input
                and time.monotonic() - frame.observations["observed_at_monotonic"] < 9
                and time.monotonic() < expiry, "Stale chest frame")
        button = proof["button"]
        point = tuple(button["point"])
        if step != "claim":
            require(identify(frame) == proof and point in ((640, 390), (650, 634)), "Unbound chest input")
            frame = replace(frame, scene="battle_reward", confidence=button["confidence"],
                            observations=dict(frame.observations, buttons=[button], battle_reward=proof))
            session.last_snapshot = frame
        action = dict(action=button["name"], frame=str(frame.screenshot_path), frame_sha256=signature,
                      frame_id=frame.observations["frame_id"], point=list(point),
                      input_attempted=True, input_returned=False)
        if reserve:
            reserve(step, action)
        session.event("battle_reward_input_reserved", step=step, action=button["name"], frame_sha256=signature)
        receipt["input_attempts"].append(action)
        session.tap(frame, point, reason="Verified free reward " + step)
        action["input_returned"] = True
        time.sleep(3.5 if step == "1" else 1.6)

    if settlement is not None:
        send(settlement, claim(settlement), "claim")
    else:
        require(reserve is not None, "Recovery requires persistent stage guards")
    for remaining in range(remaining_start, -2, -1):
        previous = None
        for _ in range(8):
            session.check_device()
            frame = session.observe("timeline-chest")
            evidence.append(frame.screenshot_path)
            require(time.monotonic() < expiry and not frame.observations.get("account_in_use")
                    and not frame.observations.get("repeated_pixels"), "Unsafe chest continuation")
            if (remaining == -1 and frame.scene == "battle_reward"
                    and (frame.observations.get("battle_reward") or {}).get("surface") == "star_bonus"
                    and (frame.observations.get("battle_reward") or {}).get("stage") == "claim"):
                from .star_bonus import finish_star_bonus
                bonus = {}
                home = finish_star_bonus(session, frame, evidence, bonus)
                require(bonus.get("returned_home") and not bonus.get("currency_reward_observed"),
                        "Combined chest currency needs separate reconciliation")
                receipt.update(star_bonus=bonus, returned_home=True, status=bonus["status"],
                               home_frame=bonus["home_frame"], home_frame_sha256=bonus["home_frame_sha256"])
                session._battle_reward_chain_incomplete = False
                return home, receipt
            if frame.scene not in ("village", "settlement"):
                text = "".join("".join(r["text"].split()) for r in frame.observations.get("ocr", ()))
                require(frame.scene == "unknown" and not re.search(UNSAFE, text), "Unrecognized chest overlay")
            if frame.scene == "village" and remaining <= 0:
                current = ("home",)
                proof = None
            else:
                proof = identify(frame)
                if not proof:
                    previous = None
                    continue
                current = (proof.get("remaining"), proof.get("rarity"), proof.get("item"),
                           proof.get("amount"), proof["button"]["name"], proof.get("queue_size"))
            if previous and previous[0] == current and previous[1].screenshot_path != frame.screenshot_path:
                break
            previous = current, frame
        else:
            require(False, "No stable free chest successor")
        if current == ("home",):
            record_chest_home(session, [previous[1], frame], receipt, require_currency=remaining == 0)
            session._battle_reward_chain_incomplete = False
            return frame, receipt
        if remaining > 0:
            require(proof.get("remaining") == remaining, "Unexpected hammer count")
            receipt["stages"].append(dict(rarity=proof["rarity"], hammers_remaining=remaining,
                                          frame=str(frame.screenshot_path), frame_sha256=proof["sha256"]))
        else:
            require(remaining == 0 and proof.get("item"), "Unverified reward")
            receipt.update(reward_item=proof["item"], item_quantity=proof["amount"],
                           temporary_storage=proof.get("temporary_storage", False))
        send(frame, proof, str(remaining))
    require(False, "Unconfirmed chest return")
