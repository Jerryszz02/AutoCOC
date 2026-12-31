"""Daily Star Bonus. Synthetic geometry and existing anonymized dialog fixtures."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from autococ.combat import _reconcile_return_inventory
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot
from autococ.star_bonus import VERSION, PINS, observe_star_bonus, finish_star_bonus

BASE = (1280, 720)
FIXTURES = Path(__file__).parent / "fixtures/battle_rewards"
BALANCE = {"gold": 1_000_000, "elixir": 2_000_000, "dark_elixir": 1000, "gems": 50}
SKIP = {"text": "跳过", "confidence": .99, "bbox": (1173, 641, 1212, 664)}


def draw(path, pins=4):
    hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
    hsv[378:475, :245] = hsv[270:370, 1080:1270] = (145, 180, 140)
    hsv[439:509, 450:825] = (17, 180, 150)
    hsv[248:426, 531:735] = (11, 180, 150)
    for x in PINS[:pins]:
        cv2.ellipse(hsv, (x, 600), (7, 18), 40, 0, 360, (22, 220, 190), -1)
    save(path, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


def save(path, image):
    image = cv2.resize(image, (2560, 1440), interpolation=cv2.INTER_NEAREST)
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())


def fixture(path, name):
    rows = json.loads((FIXTURES / "083520-provenance.json").read_text("utf8"))["fixtures"][name]
    save(path, cv2.imread(str(FIXTURES / rows["fixture"])))
    return rows["recorded_ocr"]


def make_claim(path, stars=5):
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    for x in (397, 522, 644, 760, 883)[:stars]:
        cv2.fillConvexPoly(image, np.array([(x, 181), (x + 50, 227), (x, 273), (x - 50, 227)]),
                           (255, 255, 255))
    image[538:592, 553:724] = (30, 222, 153)
    image[546:585, 558:600] = (20, 20, 210)
    save(path, image)
    return [dict(SKIP, text="已收到胜利之星奖励！", bbox=(488, 136, 764, 172)),
            dict(SKIP, text="胜利之星奖励会运送到您的宝库中。", bbox=(494, 340, 774, 362)),
            dict(SKIP, text="矿石会运送到铁匠铺", bbox=(556, 432, 724, 454)),
            dict(SKIP, text="领取", bbox=(640, 552, 685, 582))]


def snapshot(path, state):
    if state in {"home", "banner"}:
        ocr = fixture(path, "home_banner" if state == "banner" else "home_stable")
        return SceneSnapshot("village", .98, path, {
            "ocr": ocr, "frame_id": path.name, "village_type": "home", "resources": BALANCE.copy(),
            "buttons": [{"name": "attack"}, {"name": "shop"}]})
    if state == "claim":
        ocr = make_claim(path)
    elif state == "stored":
        hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
        hsv[440:488, 405:854] = (16, 210, 180)
        hsv[588:646, 530:726] = (44, 170, 230)
        save(path, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        ocr = [dict(SKIP, text="资源车棒棒糖", bbox=(554, 122, 702, 152)),
               dict(SKIP, text="物品已运送到临时仓库。", bbox=(486, 528, 744, 564)),
               dict(SKIP, text="继续", bbox=(601, 601, 653, 634)), SKIP]
    elif state == "confirm":
        ocr = fixture(path, "skip_confirmation")
    elif state == "continue":
        draw(path, 0)
        ocr = [dict(SKIP, text="继续", bbox=(606, 621, 670, 653)), dict(SKIP, text="英雄药水")]
    else:
        draw(path, 4 if state == "skip" else state)
        ocr = [SKIP] if state == "skip" else []
    proof = observe_star_bonus(path, ocr, VERSION, BASE)
    assert proof, state
    return SceneSnapshot("battle_reward", .96, path, {
        "frame_id": path.name, "battle_reward": proof, "buttons": [proof["button"]], "ocr": ocr})


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr("autococ.star_bonus.time.sleep", lambda _: None)
    clock = iter(range(0, 500, 3))
    monkeypatch.setattr("autococ.star_bonus.time.monotonic", lambda: next(clock))
    active = Mock(client_version=VERSION, pending=SimpleNamespace(action="battle"))
    active.config.game.baseline_resolution = BASE
    return active


def flow(tmp_path, session, *states):
    frames = [snapshot(tmp_path / f"{i}.png", state) for i, state in enumerate(states)]
    session.observe.side_effect = frames[1:]
    receipt = {}
    home = finish_star_bonus(session, frames[0], [], receipt)
    assert home is frames[-1]
    return receipt


@pytest.mark.parametrize("steps", [[4, 3, 2, 1], [4, 3, 2], [4, 3, 2, 1, "continue"],
                                  [4, 2, 1], [4, 3, 2, 1, 1], []])
def test_interrupted_bonus_checks_original_order_and_never_repeats(tmp_path, session, steps):
    from contextlib import nullcontext
    from autococ.agent.device import Device

    device = Mock(folder=tmp_path, session=session)
    action = dict(run="a"*32, id="one", deployed=True, sent=True, kind="regular")
    state = dict(status="running", action=action.copy())
    device.store.change.side_effect = lambda *args: nullcontext(state)
    device.stop.is_set.return_value = False
    session.pending._check_owner = Mock()
    session.directory = tmp_path/"recovery"/action["run"]
    session.event = Device._trace(device, Mock())
    folder = tmp_path/action["run"]
    folder.mkdir()
    events = [dict(kind="star_bonus_action", run=action["run"], battle_id="one",
                   proof=dict(stage="strike", remaining=i) if type(i) is int else dict(stage=i))
              for i in steps]
    (folder/"events.jsonl").write_text("".join(json.dumps(row)+"\n" for row in events))
    frames = [snapshot(tmp_path / f"{i}.png", scene)
              for i, scene in enumerate(("stored", "stored", "home", "home"))]
    session.observe.side_effect = frames[1:]
    if steps == [4, 3, 2, 1]:
        Device.resume_bonus(device, frames[0], action)
        session.tap.assert_called_once()
        assert state["action"]["bonus_step"] == "continue"
        with pytest.raises(FlowError):
            Device.resume_bonus(device, frames[0], state["action"])
        session.tap.assert_called_once()
    else:
        with pytest.raises(FlowError):
            Device.resume_bonus(device, frames[0], action)
        session.tap.assert_not_called()


def test_claim_needs_five_stars_and_all_free_receipt_anchors(tmp_path):
    path = tmp_path / "receipt.png"
    rows = make_claim(path, 4)
    assert observe_star_bonus(path, rows, VERSION, BASE) is None
    rows = make_claim(path)
    assert observe_star_bonus(path, rows, VERSION, BASE)["stage"] == "claim"
    for i in range(len(rows)):
        assert observe_star_bonus(path, rows[:i] + rows[i+1:], VERSION, BASE) is None
    for other in (rows[-1], dict(rows[-1], text="100"), dict(SKIP, text="支付"), dict(SKIP, text="选择")):
        assert observe_star_bonus(path, rows + [other], VERSION, BASE) is None


def test_five_stars_to_temporary_storage_then_home(tmp_path, session):
    receipt = flow(tmp_path, session, "claim", "claim", "claim", 4, 4, 3, 3, 2, 2, 1, 1,
                   "stored", "stored", "home", "home")
    assert [a["stage"] for a in receipt["actions"]] == ["claim"] + ["strike"] * 4 + ["continue"]
    assert receipt["reward_item"] == "资源车棒棒糖"
    assert receipt["storage"] == "temporary" and not receipt["currency_reward_observed"]
    assert receipt["returned_home"] and session.tap.call_count == 6


def test_second_strike_ignores_only_weak_icon_in_left_pin(tmp_path):
    path = tmp_path / "pins.png"
    draw(path, 2)
    icon = dict(SKIP, text="小", bbox=(519, 566, 579, 640), confidence=.876)
    assert observe_star_bonus(path, [icon], VERSION, BASE)["remaining"] == 2
    for other in (dict(icon, confidence=.98), dict(icon, bbox=(619, 566, 679, 640)), dict(icon, text="买")):
        assert observe_star_bonus(path, [other], VERSION, BASE) is None


def test_stored_battle_snack_requires_known_title_and_no_other_action(tmp_path):
    path = tmp_path / "snack.png"
    rows = snapshot(path, "stored").observations["ocr"][:3]
    rows[0] = dict(rows[0], text="2倍战斗糕点", bbox=(553, 114, 700, 154))
    proof = observe_star_bonus(path, rows, VERSION, BASE)
    assert proof["item"] == "2倍战斗糕点" and proof["stage"] == "continue"
    for title in ("2倍战斗糕点100", "2宝石", "使用2倍战斗糕点", "2倍"):
        assert observe_star_bonus(path, [dict(rows[0], text=title), *rows[1:]], VERSION, BASE) is None
    for extra in ("使用", "购买", "继续", "10"):
        assert observe_star_bonus(path, rows + [dict(SKIP, text=extra)], VERSION, BASE) is None


def test_only_observed_closed_surface(tmp_path):
    path = tmp_path / "first.png"
    draw(path)
    assert observe_star_bonus(path, [], VERSION, BASE)["stage"] == "strike"
    assert observe_star_bonus(path, [SKIP], VERSION, BASE)["stage"] == "skip"
    for text in ("购买", "宝石", "选择一项奖励", "支付", "另一个设备正在连接这个村庄", "使用", "继续"):
        assert observe_star_bonus(path, [SKIP, dict(SKIP, text=text)], VERSION, BASE) is None
    assert observe_star_bonus(path, [], "18.647.2", BASE) is None
    assert observe_star_bonus(path, [], VERSION, (640, 360)) is None
    draw(path, 0)
    assert observe_star_bonus(path, [SKIP], VERSION, BASE) is None


def test_strikes_require_stepwise_progress_and_ignore_animation(tmp_path, session):
    receipt = flow(tmp_path, session, 4, 4, 4, 3, 3, 2, 2, 1, 1, "continue", "continue", "home", "home")
    assert [p["remaining"] for p in receipt["actions"]] == [4, 3, 2, 1, 0]
    assert session.tap.call_count == 5
    assert receipt["returned_home"] and not receipt["currency_reward_observed"]


def test_late_skip_appears_before_any_strike(tmp_path, session, monkeypatch):
    monkeypatch.setattr("autococ.star_bonus.time.monotonic", lambda: 1)
    receipt = flow(tmp_path, session, 4, 4, "skip", "skip", "confirm", "confirm", "home", "home")
    assert [p["stage"] for p in receipt["actions"]] == ["skip", "confirm"]


def test_free_skip_currency_is_bound_to_home_evidence(tmp_path, session):
    receipt = flow(tmp_path, session, "skip", "skip", "skip", "confirm", "confirm", "banner", "home")
    assert [p["stage"] for p in receipt["actions"]] == ["skip", "confirm"]
    assert session.tap.call_count == 2
    assert receipt["reward_item"] == "elixir" and receipt["reward_amount"] == 962000
    before = dict(BALANCE, gold=BALANCE["gold"] + 1800, elixir=BALANCE["elixir"] - 962000)
    zero = dict(gold=0, elixir=0, dark_elixir=0)

    def ledger():
        return _reconcile_return_inventory(session, None, before, BALANCE, {"loot": zero, "bonus": zero},
                                           1800, [], allow_capacity=True, chest_reward=receipt)[0]
    assert ledger()["chest_credited_elixir"] == 962000 and ledger()["battle_credited_elixir"] == 0
    before["gems"] += 1
    assert not ledger()["inventory_reconciled"]
    before["gems"] -= 1
    Path(receipt["home_frame"]).write_bytes(b"changed")
    assert ledger()["chest_reward_rejected"]


@pytest.mark.parametrize("states,attempts", [
    (("confirm", "confirm"), 0), ((4, 4, 2, 2), 1), (("skip", "skip", "home"), 1),
    ((4, 4, 3, 3, "home"), 2), (("skip", "skip", 4, 4), 1)])
def test_unexpected_transition_stops(tmp_path, session, states, attempts):
    with pytest.raises(FlowError):
        flow(tmp_path, session, *states)
    assert session.tap.call_count == attempts


def test_no_replay_and_no_other_context(tmp_path, session):
    first = snapshot(tmp_path / "1.png", 4)
    second = snapshot(tmp_path / "2.png", 4)
    session.observe.return_value = first
    with pytest.raises(FlowError, match="同一帧"):
        finish_star_bonus(session, first, [], {})
    session.observe.return_value = second
    session.pending.action = None
    with pytest.raises(FlowError, match="战斗上下文"):
        finish_star_bonus(session, first, [], {})
    session.tap.assert_not_called()
    session.pending.action = "battle"
    with pytest.raises(FlowError, match="不重复点击"):
        finish_star_bonus(session, first, [], {})
    session.tap.assert_called_once()


def test_counters_sliding_in_after_continue_need_two_fresh_home_reads(tmp_path, session):
    session.live_timeline = True
    states = (4, 4, 4, 4, 3, 3, 2, 2, 1, 1, "stored", "stored", "home", "home", "home")
    frames = [snapshot(tmp_path / f"{i}.png", state) for i, state in enumerate(states)]
    frames[-3].observations["resources"].update(gems=None, gold=453, elixir=53)
    session.observe.side_effect = frames[1:]
    receipt = {}
    assert finish_star_bonus(session, frames[0], [], receipt) is frames[-1]
    assert session.tap.call_count == 5 and receipt["resources_after"] == BALANCE
