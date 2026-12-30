from dataclasses import replace

import pytest

from autococ.battle_timeline import Scout, Card
from autococ.errors import FlowError
from autococ.timeline_protocol import LiveGrid, expand
from autococ.live_battle import verified


def demo():
    scout=Scout("local","view",(Card("electro_dragon","troop",3,(60,653)),
          Card("grand_warden","hero",1,(662,653),skill=True),
          Card("totem_spell","spell",2,(964,653))),0,30,900,1,grid=LiveGrid())
    return scout,dict(d="attack",a=[
        [1,0,"A1"],[1,6,"B2 C4"],[6,12,"D4"],[9,16,"G32 G33"],[16,22,""]])


def test_expansion_and_fixed_boundaries():
    scout,data=demo()
    plan=expand(scout,data)
    assert [a.at_ms for a in plan.actions]==[0,6000,7300,12000,16000,17300,22000]
    assert plan.actions[-1].command.point==(662,653)
    assert len(set(scout.grid.points()[0].values()))==36
    assert expand(scout,dict(d="skip",a=[])).kind=="skip"
    assert not verified(dict(deployment={"completed":True}),2)


@pytest.mark.parametrize("change",[[1,3,"B2 B3"],[1,7,"A5"],[1,7,"G13 A2"],
                                 [1,7,"A5 B2 C4"],[5,6,"D2"],[1,6,"D0 D1"],[True,6,"C1 C2"]])
def test_bad_timeline_stops_before_input(change):
    scout,data=demo()
    data["a"][1]=change
    with pytest.raises(FlowError):
        expand(scout,data)


def test_live_options_are_fully_timed():
    from autococ.timeline_protocol import decode_choices, UNITS
    cards=tuple(Card(name,kind,n,(100+i*100,653),skill=kind=="hero")
                for i,(name,kind,n) in enumerate(zip(UNITS,["troop"]*4+["hero"]*4+["spell"],
                                                      [10,3,2,2,1,1,1,1,9])) if name!="barbarian_king")
    scout=replace(demo()[0],cards=cards)
    data=dict(d="attack",flanks="AD",support="D4",heroes="A5",
              spells=["G32","G33","G23"],timing=1)
    for timing in (1,2):
        plan=decode_choices(scout,dict(data,timing=timing))
        assert len(plan.actions)==32
        assert len({e.at_ms for e in plan.actions})==32
        for i, item in enumerate(plan.actions):
            if item.command.kind == "deploy_hero":
                skill = plan.actions[i+1]
                assert skill.at_ms - item.at_ms == 2000
                assert skill.command.kind == "activate_ability"
                assert skill.command.unit_id == item.command.unit_id
    for bad in (dict(timing=True),dict(flanks="X"),dict(heroes="Z7"),dict(spells=["G66"]*3)):
        with pytest.raises(FlowError):
            decode_choices(scout,{**data,**bad})


def test_payment_inputs_need_one_matched_acknowledgment():
    from autococ.timeline_ledger import inputs
    event=dict(operation="tap",input_id=1,point=[2296,1286],display=2,frame_number=12,battle_id="one")
    rows=[dict(kind="search_reserved",cost=1800,total=1800,frame_number=12,battle_id="one",monotonic=1),
          dict(event,kind="input_prepared",monotonic=2),
          dict(event,kind="input_returned",monotonic=3,simulated=False)]
    assert inputs(rows)[1]==1
    for bad in (rows[:2], rows+[rows[-1]], rows[:2]+[dict(rows[-1],display=5)],
                rows[:2]+[dict(rows[-1],simulated=True)]):
        with pytest.raises(FlowError):
            inputs(bad)


def test_display_monitor_keeps_checking_between_commands():
    from autococ.live_battle import Battle
    from unittest.mock import Mock
    session=Mock()
    done=Mock()
    done.is_set.side_effect=[False,False,False,True]
    battle=Battle(session,None,{},0)
    battle.verify_display(done)
    assert session.check_device.call_count==3
    assert done.wait.call_count==3
    battle.watch=Mock()
    battle.watch.done.return_value=False
    battle.guard()
    battle.bound_at-=5
    with pytest.raises(FlowError):
        battle.guard()


def test_opening_can_read_one_transition_without_repeating_input(monkeypatch):
    from unittest.mock import Mock
    from types import SimpleNamespace
    from autococ import live_battle as mod
    import time
    session = Mock()
    before = SimpleNamespace(scene="enemy_village", confidence=.98, screenshot_path="a",
                             observations={"recognition_scope": "battle_hud"})
    after = SimpleNamespace(scene="battle", confidence=.99, screenshot_path="b", observations={})
    session.observe.side_effect = [before, after, before, before, before]
    battle = mod.Battle(session, None, {"evidence": []}, 0)
    battle.base = before
    battle.zero = time.monotonic()
    monkeypatch.setattr(mod, "_clear_view", lambda f: None)
    monkeypatch.setattr(mod, "_motion", lambda a,b,**kw: True)
    assert battle.observe(True, opening=True) is after
    with pytest.raises(FlowError):
        battle.observe(True)
    with pytest.raises(FlowError):
        battle.observe(True, opening=True)
    session.frozen_battle_tap.assert_not_called()


def test_hero_state_needs_enclosed_health_bar_and_portrait():
    import numpy as np
    from autococ.live_battle import hero_status
    im = np.zeros((720, 1280, 3), dtype=np.uint8)
    im[625:690, 510:570] = [105, 20, 230]
    assert hero_status(im, 540) == "unknown"
    im[569:578, 505:575] = [20, 245, 95]
    assert hero_status(im, 540) == "ready"
    im[569:578, 505:575] = 0
    im[576:584, 505:575] = [20, 245, 95]
    assert hero_status(im, 540) == "ready"
    im[625:690, 510:570] = [150, 150, 150]
    assert hero_status(im, 540) == "used"
    im[574:585, 505:575] = 255
    assert hero_status(im, 540) == "unknown"


def test_live_timer_ignores_background_but_rejects_dimming_and_missing_exit():
    import numpy as np
    from autococ.battle_vision import BattleObserver
    from unittest.mock import Mock
    observer = BattleObserver(Mock())
    timer = np.zeros((32, 144, 3), np.uint8)
    timer[8:24, 7:137:3] = [212, 213, 254]
    end = np.arange(32*32*3, dtype=np.uint8).reshape(32, 32, 3)
    observer.anchors["battle"] = [((553, 9, 697, 41), timer), ((25, 500, 57, 532), end)]
    image = np.zeros((720, 1280, 3), np.uint8)
    image[9:41, 553:697] = timer
    image[500:532, 25:57] = end
    image[9:14, 553:697] = 250
    assert observer.guard(image) is None
    assert observer.guard(image, timer_text=True)[0] == "battle"
    dim = image.copy()
    dim[9:41, 553:697] //= 2
    assert observer.guard(dim, timer_text=True) is None
    image[500:532, 25:57] = 0
    assert observer.guard(image, timer_text=True) is None


def test_chest_gate_rejects_other_versions_and_unbound_claim():
    from types import SimpleNamespace
    from autococ.timeline_rewards import claim, finish, identify
    unbound = SimpleNamespace(scene="unknown", observations={"buttons": [{"name": "pay"}]})
    assert identify(unbound) is None
    with pytest.raises(FlowError):
        claim(unbound)
    with pytest.raises(FlowError):
        finish(SimpleNamespace(client_version="18.647.2"), unbound, [])


def test_claim_offer_rejected_before_button_match(tmp_path):
    from autococ.battle_rewards import observe_battle_reward_claim
    for text in ("购买", "充值", "支付", "另一个设备正在连接这个村庄"):
        assert observe_battle_reward_claim(
            tmp_path / "offer.png", [dict(text=text)], client_version="19.32.21") is None


def test_exclude_header_before_ticket_keep_vetoes():
    from autococ.timeline_protocol import private_rows
    anchor = ((990, 480, 1110, 524), "下一个")
    assert private_rows([((63, 38, 198, 62), "#private"), anchor]) == [anchor]
    for box, text in [((63, 38, 198, 62), "支付"), ((63, 38, 198, 62), "验证码"),
                      ((63, 38, 198, 101), "#private"), ((67, 102, 198, 125), "@name"),
                      ((0, 0, 1900, 900), "large"), (None, "unbounded")]:
        with pytest.raises(ValueError):
            private_rows([(box, text), anchor])


def test_border_jitter_cannot_change_card_identity_or_stack():
    from autococ.live_battle import same_card
    slot = Card("archer", "troop", 2, (447, 653))
    assert same_card(slot, replace(slot, point=(443, 653)))
    assert not same_card(slot, replace(slot, point=(440, 653)))
    assert not same_card(slot, replace(slot, unit="wizard"))
    assert not same_card(slot, replace(slot, count=1))
    assert not same_card(slot, replace(slot, source="clan"))


def test_transient_shift_requires_acknowledged_effect_and_stationary_reread(monkeypatch):
    from unittest.mock import Mock
    from autococ import live_battle as mod
    session = Mock()
    frame = Mock(scene="battle", confidence=.97, observations={}, screenshot_path="a")
    session.observe.return_value = frame
    battle = mod.Battle(session, None, {"evidence": []}, 0)
    battle.base = Mock()
    battle.check = Mock(return_value=True)
    monkeypatch.setattr(mod, "_clear_view", lambda f: None)
    shake = mod._TransientShift("shake")
    monkeypatch.setattr(mod, "_motion", Mock(side_effect=[shake, shake, True, shake, shake, shake, shake]))
    assert battle.observe(True, effect=Mock()) == frame
    assert session.observe.call_count == 3
    assert battle.check.call_count == 2
    with pytest.raises(FlowError):
        battle.observe(True, effect=Mock())
    battle.check.return_value = False
    with pytest.raises(FlowError):
        battle.observe(True, effect=Mock())
    session.frozen_battle_tap.assert_not_called()


def test_skip_confirmation_needs_exact_no_loss_prompt(monkeypatch, tmp_path):
    from autococ import battle_rewards as rewards
    def line(text, bbox, confidence=.99):
        return dict(text=text, bbox=bbox, confidence=confidence)
    rows = [
        line("跳过开箱动画", [550, 202, 730, 248]),
        line("您将获得奖励，但会跳过开箱动画。仍要跳过", [382, 292, 899, 322]),
        line("吗？", [610, 327, 665, 362], .911),
        line("否", [482, 448, 514, 484]),
        line("是", [761, 448, 795, 485]),
        line("跳过", [1173, 641, 1212, 664]),
    ]
    monkeypatch.setattr(rewards, "_score", lambda *args: .9999)

    def match(items):
        return rewards.free_skip_confirmation(None, items, tmp_path / "local", "hash", "19.32.21")

    assert match(rows)["button"]["point"] == [778, 466]
    for offer in ("1宝石", "支付", "否", "确定"):
        assert match(rows + [line(offer, [500, 100, 550, 120])]) is None
    assert match(rows[1:]) is None
    monkeypatch.setattr(rewards, "_score", lambda *args: .98)
    assert match(rows) is None


def test_first_star_button_still_needs_both_exact_same_session_anchors():
    import numpy as np
    from autococ.battle_vision import BattleObserver
    from unittest.mock import Mock
    observer = BattleObserver(Mock())
    rng = np.random.default_rng(44)
    image = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    timer = ((553, 9, 697, 41), image[9:41, 553:697].copy())
    original = ((74, 528, 110, 552), image[528:552, 74:110].copy())
    observer.anchors["battle"] = [timer, original]
    image[528:552, 59:125] = rng.integers(0, 256, size=(24, 66, 3), dtype=np.uint8)
    assert observer.guard(image, timer_text=True) is None
    observer.anchors["enemy_village"] = [
        (timer[0], 255 - timer[1]), ((59, 528, 125, 552), image[528:552, 59:125].copy())]
    assert observer.guard(image) is None
    assert observer.guard(image, timer_text=True)[0] == "battle"
    image[528:552, 59:125] //= 2
    assert observer.guard(image, timer_text=True) is None

def test_ground_is_calibrated_before_locking_the_plan():
    import numpy as np
    a = np.full((720, 1280, 3), (50, 140, 50), np.uint8)
    b = a.copy()
    b[110:130, 340:381] = 0
    grid = LiveGrid.calibrated(a, b)
    edge, inside = grid.points()
    assert edge["A2"][0] >= 385 and edge["A2"][1] == 121
    assert edge["B2"] == LiveGrid().points()[0]["B2"]
    assert len(set(edge.values())) == 36 and inside == LiveGrid().points()[1]
    with pytest.raises(FlowError):
        replace(grid, shifts=(99,)*36).points()
    with pytest.raises(FlowError):
        LiveGrid.calibrated(a, b[:600])


def test_before_action_rechecks_only_small_transient_shift(monkeypatch):
    from unittest.mock import Mock
    from autococ import live_battle as mod
    session = Mock()
    battle = mod.Battle(session, None, {"evidence": []}, 0)
    battle.zero = 123
    command, stable = Mock(), Mock()
    shake = mod._TransientShift("shake")
    battle.observe = Mock(side_effect=[shake, shake, stable, shake, shake, shake, FlowError("moved"), shake])
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    assert battle.before_action(command) is stable
    with pytest.raises(mod._TransientShift):
        battle.before_action(command)
    with pytest.raises(FlowError, match="moved"):
        battle.before_action(command)
    battle.zero = None
    with pytest.raises(mod._TransientShift):
        battle.before_action(command)
    assert session.event.call_count == 4
    session.frozen_battle_tap.assert_not_called()

@pytest.mark.parametrize("delta,ratio,recheck", [(4.01, 93, True), (7.9, 97, True),
                                               (8., 97, False), (4.2, 85, False)])
def test_timeline_shake_cannot_authorize_input(monkeypatch, delta, ratio, recheck):
    from unittest.mock import Mock
    from autococ import hybrid_battle as mod
    fit = dict(matched_points=100, inliers=ratio, stationary=True,
               affine=[[1., 0., delta], [0., 1., 0.]])
    monkeypatch.setattr(mod, "measure_camera_motion", Mock(return_value=fit))
    for active in (True, False):
        with pytest.raises(FlowError) as caught:
            mod._motion(Mock(), Mock(scene="battle" if active else "enemy_village"), timeline=True)
        assert type(caught.value) is (mod._TransientShift if active and recheck else FlowError)


def test_adjacent_match_never_replaces_original_scout(monkeypatch):
    from unittest.mock import Mock
    from autococ import live_battle as mod
    base = Mock(scene="enemy_village")
    previous, current = Mock(scene="battle"), Mock(scene="battle")
    bad = FlowError("uncertain")
    motion = Mock(side_effect=[bad, True, bad, bad, bad])
    monkeypatch.setattr(mod, "_motion", motion)
    with pytest.raises(mod._TransientShift):
        mod.verify_alignment(base, previous, current)
    with pytest.raises(FlowError) as failure:
        mod.verify_alignment(base, previous, current)
    assert failure.value is bad
    with pytest.raises(FlowError) as failure:
        mod.verify_alignment(base, base, current)
    assert failure.value is bad and motion.call_count == 5


@pytest.mark.parametrize("case", ["empty", "conflict", "weak", "selected", "occupied", "version", "clan"])
def test_header_reread_requires_clear_idle_card_and_matching_native_digits(case):
    import numpy as np
    from autococ.ocr import OCRText
    from autococ.toolbar import missing_stack
    slot = dict(unit_id="wizard", kind="troop", point=[350, 653], count=None, confidence=.98,
                source="clan" if case == "clan" else "army", bbox=[306, 595, 394, 711],
                evidence=dict(identity=dict(version_verified=case != "version"),
                              selection_outline=case == "selected"))
    texts = [OCRText("x1", .98, (352, 596, 387, 621))] if case == "occupied" else []
    lines = iter([OCRText("x2", .98, None), OCRText("x2", .87 if case == "weak" else .99, None),
                  OCRText("x1" if case == "conflict" else "x2", .83 if case == "weak" else .96, None)])
    reading = missing_stack(np.zeros((1440, 2560, 3), np.uint8), slot, texts, lambda _: [next(lines)], .9)
    if case == "empty":
        assert reading["count"] == 2
    else:
        assert reading is None


@pytest.mark.parametrize("delay,expected", [(1544, "complete"), (2500, "late")])
def test_camera_reread_lag_keeps_original_clock_and_never_replays(delay, expected):
    from autococ.timeline_execution import SimClock, SimDevice, execute
    scout, data = demo()
    plan = expand(scout, data)
    # After a confirmed placement, the next input was 1.544 s late on MuMu.
    lag = 1300 - plan.timing.effect_ms + delay
    device = SimDevice.for_scout(SimClock(), scout, lag_ms={"1": lag})
    result = execute(plan, device, started=set())
    assert result.status == expected
    ids = [command.action_id for command, _ in device.inputs]
    assert len(ids) == len(set(ids))
    if expected == "complete":
        assert result.events[-1].actual_ms == plan.actions[-1].at_ms
    else:
        assert "2" not in ids
