from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from autococ.combat import (_next_candidate, _read_army, _reconcile_return_inventory, _settlement,
                            _wait_for_clear_scout, run_battle)
from autococ.config import BattleConfig
from autococ.errors import DeploymentError, FlowError, StopRequested
from autococ.reporting import RunStats, resource_metrics
from autococ.scene import SceneSnapshot
from autococ.session import GameSession


def frame(index: int, scene: str, *, resources: dict | None = None, army: dict | None = None,
          price: int | None = 10, deployment: dict | None = None, settlement: dict | None = None) -> SceneSnapshot:
    if army is not None:
        army.setdefault("manifest", {"frame": f"combat-{index}.png", "complete": True,
                                     "supported_layout": True, "troops": [{"count": 10}], "spells": [{"count": 2}]})
    names = {"village": ["attack", "shop"], "search": ["find_match_regular"], "training": ["attack"],
             "enemy_village": ["next", "end_battle"], "settlement": ["return_home"]}.get(scene, [])
    buttons = [{"name": name, "point": [100 + number * 100, 500], "text": name} for number, name in enumerate(names)]
    return SceneSnapshot(scene, 0.95, Path(f"combat-{index}.png"), {
        "resources": resources or {}, "resource_source": "village_inventory" if scene == "village" else "enemy_available",
        "buttons": buttons, "village_type": "home", "army": army, "search_cost_gold": price, "deployment": deployment,
        "settlement": settlement, "ocr": [],
    })


BEFORE = {"gold": 1000, "elixir": 2000, "dark_elixir": 300, "gems": 50}
AFTER = {"gold": 1110, "elixir": 2055, "dark_elixir": 310, "gems": 50}
ARMY = {"troops": {"used": 100, "capacity": 100}, "spells": {"used": 2, "capacity": 2},
        "clan_troops": {"used": 0, "capacity": 50}, "heroes_available": None, "clan_received_unknown": True}
DEPLOYMENT = {"completed": True, "verified": True, "deployed_units": 10, "offensive_actions": 10,
              "evidence": ["units-before.png", "units-after.png"]}
SETTLEMENT = {"loot": {"gold": 100, "elixir": 50, "dark_elixir": 10},
              "bonus": {"gold": 20, "elixir": 5, "dark_elixir": 0},
              "percentage": 67, "stars": 2, "evidence": {"source": "settlement_fixture",
                  "stars": {"source": "explicit_victory_star_shapes", "result": {"confidence": .99},
                            "shapes": [{"verified": True}, {"verified": True}]}}}


def complete_frames() -> list[SceneSnapshot]:
    return [
        frame(0, "village", resources=deepcopy(BEFORE)), frame(1, "search"),
        frame(2, "training", army=deepcopy(ARMY)),
        frame(3, "enemy_village", resources={"gold": 150, "elixir": 100, "dark_elixir": 10}),
        frame(4, "battle", deployment=deepcopy(DEPLOYMENT)),
        frame(5, "settlement", settlement=deepcopy(SETTLEMENT)), frame(6, "village", resources=deepcopy(AFTER)),
    ]


def regular_defeat_settlement() -> dict:
    """Three independently read loot rows plus the verified no-bonus layout."""
    loot = {"gold": 120, "elixir": 55, "dark_elixir": 10}
    loot_evidence = {}
    resource_icons = {}
    for index, (name, amount) in enumerate(loot.items()):
        icon = {"confidence": .99,
                "bbox_at_1280x720": [700, 320 + index * 45, 730, 350 + index * 45],
                "template": f"assets/templates/settlement_{name}.png",
                "comparison": "opaque_drop_body" if name == "dark_elixir" else "full_template"}
        resource_icons[name] = icon
        loot_evidence[name] = {
            "source": "full_ocr", "text": str(amount), "confidence": .99,
            "bbox": [400, 320 + index * 45, 500, 340 + index * 45],
            "resource_icon": icon,
        }
    return {
        "loot": loot, "bonus": {name: 0 for name in loot},
        "percentage": 44, "stars": 0, "event_reward": None,
        "evidence": {
            "layout": "regular_defeat_three_rows_v1",
            "stars": {"source": "explicit_defeat_result", "result": {"confidence": .99}},
            "loot": loot_evidence,
            "resource_icons": resource_icons,
            "bonus": {"source": "verified_no_bonus_layout",
                      "layout": "regular_defeat_three_rows_v1",
                      "requires_inventory_reconciliation": True},
        },
    }


class FakeSession:
    buttons = staticmethod(GameSession.buttons)
    click = GameSession.click

    def __init__(self, frames: list[SceneSnapshot], *, max_searches: int = 2) -> None:
        self.frames = frames
        self.frame_index = 0
        self.synthetic_settlement_read = False
        self.single_round = True
        self.live_timeline = True
        self.client_version = "19.32.21"
        self.expected_balance = BEFORE
        self.validate_price = Mock()
        self.reserve_search = Mock()
        self.hybrid_previous_scout = None
        self.searches_left = max_searches
        self.config = SimpleNamespace(battle=BattleConfig(strategy="edrag_hybrid", max_searches=max_searches),
                                      hybrid_ai=SimpleNamespace(battle_enabled=True, strict_scout_names=True),
                                      game=SimpleNamespace(startup_timeout_sec=10),
                                      runtime=SimpleNamespace(poll_interval_sec=0))
        self.last_snapshot = None
        self.evidence_budget = None
        self.native = object()
        self.taps, self.back_actions, self.templates, self.events = [], [], [], []
        self.observe_labels = []
        self.deploy_calls = 0

    def check_deadline(self):
        pass

    def observe(self, label: str = "observe", **options) -> SceneSnapshot:
        self.observe_labels.append(label)
        if (label == "battle-settlement-reread" and not self.synthetic_settlement_read
                and self.last_snapshot is not None and self.last_snapshot.scene == "settlement"
                and self.frame_index < len(self.frames)
                and self.frames[self.frame_index].scene in {"village", "popup"}):
            self.synthetic_settlement_read = True
            self.last_snapshot = replace(deepcopy(self.last_snapshot),
                                         screenshot_path=Path("combat-stable-settlement.png"))
            return self.last_snapshot
        if (label == "star-bonus-check" and self.last_snapshot.scene == "village"
                and (self.frame_index == len(self.frames) or self.frames[self.frame_index].scene == "village")):
            self.last_snapshot = replace(self.last_snapshot, screenshot_path=Path("checked-home.png"))
            return self.last_snapshot
        if self.frame_index >= len(self.frames):
            raise FlowError("Observation deadline exceeded")
        self.last_snapshot = self.frames[self.frame_index]
        self.frame_index += 1
        return self.last_snapshot

    def wait_for(self, scenes: set[str], *, timeout_sec: float = 30, label: str = "wait", **options) -> SceneSnapshot:
        for _ in range(20):
            snapshot = self.observe(label)
            if snapshot.scene in scenes:
                return snapshot
        raise FlowError("Scene deadline exceeded")

    def tap(self, snapshot: SceneSnapshot, point: list[int], *, reason: str) -> None:
        if snapshot is not self.last_snapshot:
            raise AssertionError("Action uses stale screenshot")
        self.taps.append((snapshot.screenshot_path, reason))

    def back(self, snapshot: SceneSnapshot, *, reason: str) -> None:
        self.back_actions.append(snapshot.scene)

    def click_template(self, snapshot: SceneSnapshot, name: str, *, roi: tuple) -> None:
        self.templates.append((name, roi))

    def event(self, kind: str, **data: object) -> None:
        self.events.append((kind, data))

    def deploy(self, session: "FakeSession", scout: SceneSnapshot) -> SceneSnapshot:
        self.deploy_calls += 1
        return self.observe("deployment-confirmed")


def battle(session: FakeSession):
    with (patch("autococ.live_battle.deploy", side_effect=lambda current, scout, previous, **kw:
                session.deploy(current, scout)),
          patch("autococ.single_round.verify_army", side_effect=lambda active, current, evidence:
                (current, _read_army(current))),
          patch("autococ.combat.time.sleep")):
        return run_battle(session)


class CombatTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("autococ.combat._wait_for_clear_scout", side_effect=lambda session, snapshot, deadline: snapshot)
        self.scout_ready = patcher.start()
        self.addCleanup(patcher.stop)

    def test_claim_requires_current_button_and_strong_native_loot(self):
        result = regular_defeat_settlement()
        result["evidence"]["layout"] = "defeat_with_claim_three_rows_v1"
        for proof in result["evidence"]["loot"].values():
            proof["source"] = "native_digits"
        snapshot = frame(40, "settlement", settlement=result)
        with self.assertRaisesRegex(FlowError, "Missing current"):
            _settlement(snapshot)
        claim = {"client_version": "19.32.21", "button": {"name": "claim_free"}}
        snapshot.observations["battle_reward_claim"] = claim
        with patch("autococ.timeline_rewards.observe_battle_reward_claim", return_value=claim):
            with self.assertRaisesRegex(FlowError, "Invalid free claim"):
                _settlement(snapshot)
            snapshot.observations["buttons"] = [claim["button"]]
            self.assertIs(_settlement(snapshot), result)
            for value in (.97, float("nan"), None):
                result["evidence"]["loot"]["gold"]["confidence"] = value
                with self.assertRaisesRegex(FlowError, "verified native loot"):
                    _settlement(snapshot)

    def test_conflicting_enemy_amounts_do_not_block_the_plan(self):
        frames = complete_frames()
        frames[3].observations.update(resources={}, resource_evidence={
            "dark_elixir": {"source": "unverified_scout_amount"}})
        session = FakeSession(frames)
        result = battle(session)
        self.assertEqual(result.status, "succeeded", result.reason)
        self.assertTrue(result.metrics["inventory_reconciled"])
        self.assertEqual(session.deploy_calls, 1)
        self.assertNotIn("selected_target", result.metrics)
        self.assertEqual(session.reserve_search.call_count, 1)

    def test_uncertain_or_late_decisions_cannot_authorize_another_search(self):
        for decision, retryable in (("unknown", True), ("skip", False), (None, False)):
            with self.subTest(decision=decision):
                session = FakeSession(complete_frames()[:4])
                partial = dict(decision=decision, retryable=retryable, attempted_placements=0)
                session.deploy = Mock(side_effect=DeploymentError("No plan", partial_receipt=partial))
                with patch("autococ.hybrid_battle.preview_input") as replace_target:
                    result = battle(session)
                self.assertEqual(result.status, "failed")
                self.assertEqual(session.reserve_search.call_count, 1)
                replace_target.assert_not_called()

    def test_unknown_without_any_deployment_returns_home_without_a_second_search(self):
        frames = complete_frames()
        session = FakeSession(frames[:4] + [frames[3], frames[0]])
        session._uncertain_input = False
        partial = dict(decision="unknown", attempted_placements=0, issued_placements=0,
                       deployed_units=0, offensive_actions=0)
        session.deploy = Mock(side_effect=DeploymentError("No plan", partial_receipt=partial))
        with (patch("autococ.hybrid_battle.cleanup_view", return_value=frames[3]),
              patch("autococ.combat._leave_scout")):
            result = battle(session)
        self.assertEqual(result.reason, "model_undecided")
        self.assertEqual(result.status, "limited")
        self.assertTrue(result.metrics["returned_home"])
        self.assertEqual(session.reserve_search.call_count, 1)

    def test_explicit_skip_charges_for_one_replacement_then_reconciles(self):
        frames = complete_frames()
        first = frames[3]
        second = frame(9, "enemy_village")
        frames[-1].observations["resources"]["gold"] -= 10
        session = FakeSession(frames[:4] + [second] + frames[4:])
        partial = dict(decision="skip", retryable=True, attempted_placements=0,
                       decision_sec=1, decision_window_sec=20, expires=30, evidence=[str(first.screenshot_path)])

        def deploy(active, scout):
            if scout is first:
                raise DeploymentError("Skip", partial_receipt=partial)
            self.assertIs(scout, second)
            return active.observe("deployment-confirmed")

        session.deploy = deploy
        with (patch("autococ.hybrid_battle.retry_preview", return_value=first),
              patch("autococ.hybrid_battle.preview_input") as replace_target,
              patch("autococ.combat._next_candidate", side_effect=lambda active, **kw: active.observe())):
            result = battle(session)
        self.assertEqual(result.status, "succeeded", result.reason)
        self.assertEqual(result.metrics["search_cost_gold"], 20)
        self.assertEqual(session.reserve_search.call_count, 2)
        replace_target.assert_called_once_with(session, first, "next", 30)

    def test_no_local_fallback_or_search_when_model_disabled(self):
        for flag in ("battle_enabled", "strict_scout_names"):
            session = FakeSession(complete_frames())
            setattr(session.config.hybrid_ai, flag, False)
            result = battle(session)
            self.assertEqual(result.status, "failed")
            self.assertEqual(session.taps, [])
            session.reserve_search.assert_not_called()

    def test_plan_architecture_required_before_search(self):
        session = FakeSession(complete_frames())
        session.live_timeline = False
        self.assertEqual(battle(session).status, "failed")
        session.reserve_search.assert_not_called()
        self.assertEqual(session.taps, [])

    def test_plan_result_waits_for_two_distinct_stable_frames_after_count_up(self):
        frames = complete_frames()
        frames[5].observations["settlement"]["bonus"]["gold"] = None
        final = frame(50, "settlement", settlement=deepcopy(SETTLEMENT))
        repeated = frame(51, "settlement", settlement=deepcopy(SETTLEMENT))
        session = FakeSession(frames[:6] + [final, repeated] + frames[6:])
        result = battle(session)
        self.assertEqual(result.status, "succeeded", result.reason)
        self.assertEqual([read["valid"] for read in result.metrics["settlement_reads"]], [False, True, True])
        self.assertEqual([read["frame"] for read in result.metrics["settlement_reads"]],
                         ["combat-5.png", "combat-50.png", "combat-51.png"])
        self.assertEqual([path for path, reason in session.taps if "return_home" in reason],
                         [repeated.screenshot_path])
        self.assertTrue(all(path in result.evidence for path in
                            (frames[5].screenshot_path, final.screenshot_path, repeated.screenshot_path)))

    def test_plan_result_can_use_remaining_window_after_six_intermittent_star_reads(self):
        frames = complete_frames()
        readings = []
        for index, valid in enumerate((False, True, False, False, False, True, True)):
            observed = deepcopy(SETTLEMENT)
            if not valid:
                observed["stars"] = None
            readings.append(frame(50 + index, "settlement", settlement=observed))
        session = FakeSession(frames[:5] + readings + frames[6:])
        result = battle(session)
        self.assertEqual(result.status, "succeeded", result.reason)
        self.assertEqual([read["valid"] for read in result.metrics["settlement_reads"]],
                         [False, True, False, False, False, True, True])
        self.assertTrue(result.metrics["inventory_reconciled"])
        self.assertEqual([path for path, reason in session.taps if "return_home" in reason],
                         [readings[-1].screenshot_path])

    def test_plan_result_conflicting_valid_value_resets_adjacent_confirmation(self):
        frames = complete_frames()
        readings = []
        for index, gold in enumerate((100, 101, 100, 100)):
            observed = deepcopy(SETTLEMENT)
            observed["loot"]["gold"] = gold
            readings.append(frame(50 + index, "settlement", settlement=observed))
        session = FakeSession(frames[:5] + readings + frames[6:])
        result = battle(session)
        self.assertEqual(result.status, "succeeded", result.reason)
        self.assertEqual(len(result.metrics["settlement_reads"]), 4)
        self.assertEqual(result.metrics["settlement_observed"]["loot"]["gold"], 100)
        self.assertEqual([path for path, reason in session.taps if "return_home" in reason],
                         [readings[-1].screenshot_path])

    def test_plan_result_still_obeys_thirty_five_second_reread_deadline(self):
        frames = complete_frames()
        invalid = deepcopy(SETTLEMENT)
        invalid["stars"] = None
        readings = [frame(50 + index, "settlement", settlement=deepcopy(invalid)) for index in range(12)]
        session = FakeSession(frames[:5] + readings + frames[6:])
        clock = [100.0]
        observe = session.observe

        def slow_observe(label="observe", **options):
            if label == "battle-settlement-reread":
                clock[0] += 10
            return observe(label, **options)

        session.observe = slow_observe
        with patch("autococ.combat.time.monotonic", side_effect=lambda: clock[0]):
            result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.metrics["settlement_reads"][-1]["error"], "Settlement reread window exceeded")
        self.assertLess(len(result.metrics["settlement_reads"]), 12)
        self.assertTrue(result.metrics["returned_home"])

    def test_plan_extra_reread_still_stops_on_user_interrupt(self):
        frames = complete_frames()
        invalid = deepcopy(SETTLEMENT)
        invalid["stars"] = None
        readings = [frame(50 + index, "settlement", settlement=deepcopy(invalid)) for index in range(12)]
        session = FakeSession(frames[:5] + readings + frames[6:])
        observe = session.observe

        def stop_at_seventh(label="observe", **options):
            if label == "battle-settlement-reread" and session.observe_labels.count(label) == 6:
                raise StopRequested("stop during extra reread")
            return observe(label, **options)

        session.observe = stop_at_seventh
        with self.assertRaises(StopRequested):
            battle(session)
        self.assertFalse(any("return_home" in reason for _, reason in session.taps))

    def test_plan_extra_reread_account_conflict_never_uses_old_return_control(self):
        frames = complete_frames()
        invalid = deepcopy(SETTLEMENT)
        invalid["stars"] = None
        readings = [frame(50 + index, "settlement", settlement=deepcopy(invalid)) for index in range(6)]
        conflict = frame(56, "account_in_use")
        session = FakeSession(frames[:5] + readings + [conflict])
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertIs(session.last_snapshot, conflict)
        self.assertFalse(any("return_home" in reason for _, reason in session.taps))

    def test_plan_result_does_not_click_while_valid_values_keep_changing(self):
        frames = complete_frames()
        changing = []
        for index in range(12):
            result = deepcopy(SETTLEMENT)
            result["loot"]["gold"] += index
            changing.append(frame(50 + index, "settlement", settlement=result))
        session = FakeSession(frames[:5] + changing + frames[6:])
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertIn("not stabilized", result.reason)
        self.assertEqual(len(result.metrics["settlement_reads"]), 12)
        self.assertTrue(result.metrics["returned_home"])
        self.assertNotIn("loot_gold", result.metrics)
        self.assertEqual([path for path, reason in session.taps if "return_home" in reason],
                         [changing[-1].screenshot_path])

    def test_plan_result_same_frame_replay_cannot_prove_stability(self):
        frames = complete_frames()
        repeated = [frame(50, "settlement", settlement=deepcopy(SETTLEMENT)) for _ in range(12)]
        session = FakeSession(frames[:5] + repeated + frames[6:])
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertIn("not stabilized", result.reason)
        self.assertTrue(result.metrics["returned_home"])
        self.assertNotIn("loot_gold", result.metrics)

    def test_plan_incomplete_result_can_exit_only_from_latest_settlement(self):
        frames = complete_frames()
        partial = deepcopy(SETTLEMENT)
        partial["loot"]["dark_elixir"] = None
        readings = [frame(50 + index, "settlement", settlement=deepcopy(partial)) for index in range(12)]
        session = FakeSession(frames[:5] + readings + frames[6:])
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.metrics["returned_home"])
        self.assertEqual(len(result.metrics["settlement_reads"]), 12)
        self.assertIsNone(result.metrics.get("victory"))
        self.assertNotIn("loot_gold", result.metrics)
        self.assertFalse(result.metrics["inventory_reconciled"])
        self.assertEqual([path for path, reason in session.taps if "return_home" in reason],
                         [readings[-1].screenshot_path])

    def test_plan_unknown_latest_frame_never_uses_older_return_button(self):
        frames = complete_frames()
        partial = deepcopy(SETTLEMENT)
        partial["loot"]["dark_elixir"] = None
        readings = [frame(50 + index, "settlement", settlement=deepcopy(partial)) for index in range(5)]
        session = FakeSession(frames[:5] + readings + [frame(55, "unknown")])
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.metrics.get("returned_home", False))
        self.assertFalse(any("return_home" in reason for _, reason in session.taps))

    def test_failed_plan_reconciles_exact_settlement_and_home_without_claiming_success(self):
        frames = complete_frames()
        session = FakeSession(frames)
        def fail_deployment(session, scout):
            session.observe("partially-deployed")
            raise DeploymentError("Troop quantity unverified", partial_receipt={
                "completed": False, "verified": True, "deployed_units": 1,
                "offensive_actions": 1, "issued_placements": 1, "evidence": ["combat-4.png"]})
        session.deploy = fail_deployment
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.reason, "Troop quantity unverified")
        self.assertTrue(result.metrics["returned_home"])
        self.assertTrue(result.metrics["inventory_reconciled"])
        self.assertEqual(result.metrics["inventory_delta"],
                         {"gold": 110, "elixir": 55, "dark_elixir": 10, "gems": 0})

    def test_account_conflict_partial_receipt_stops_without_recovery_observation(self):
        session = FakeSession(complete_frames()[:4])
        def fail_deployment(active, scout):
            active.last_snapshot = None
            raise DeploymentError("Game interruption: account_in_use", partial_receipt={
                "interruption": "account_in_use", "attempted_placements": 1,
                "issued_placements": 1, "evidence": ["probe-before.png"]})
        session.deploy = fail_deployment
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.metrics["deployment"]["interruption"], "account_in_use")
        self.assertNotIn("partial-deployment-recovery", session.observe_labels)
        self.assertFalse(result.metrics.get("returned_home", False))

    def test_plan_mismatched_return_inventory_does_not_publish_win_or_rewards(self):
        frames = complete_frames()
        frames[6].observations["resources"]["gold"] += 1
        session = FakeSession(frames)
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.metrics["returned_home"])
        self.assertEqual(result.metrics["rounds_completed"], 1)
        self.assertEqual(result.metrics["settlement_observed"]["stars"], 2)
        self.assertFalse(result.metrics["inventory_reconciled"])
        self.assertIsNone(result.metrics.get("victory"))
        self.assertIsNone(result.metrics.get("stars"))
        self.assertNotIn("loot_gold", result.metrics)
        self.assertNotIn("bonus_gold", result.metrics)
        self.assertFalse(any(name == "battle_round_verified" for name, _ in session.events))
        ledger = resource_metrics(RunStats(task_results=[result]), elapsed_sec=60)
        self.assertIsNone(ledger["resources"]["gold"]["battle_loot"])

    def test_settlement_wait_can_be_longer_without_relaxing_deployment_deadline(self):
        for configured, expected in ((None, 180), (1200, 1200)):
            with self.subTest(configured=configured):
                session = FakeSession(complete_frames())
                session.config.battle = replace(session.config.battle, settlement_timeout_sec=configured)
                with patch.object(session, "wait_for", wraps=session.wait_for) as wait:
                    result = battle(session)
                self.assertEqual(result.status, "succeeded")
                settlement = [call for call in wait.call_args_list if call.kwargs.get("label") == "battle-settlement"]
                self.assertEqual(settlement[0].kwargs["timeout_sec"], expected)
                self.assertEqual(session.config.battle.deploy_timeout_sec, 180)

    def test_completion_event_write_failure_retains_settled_battle_receipt(self):
        for strategy, event_name in (("edrag_hybrid", "battle_round_verified"),):
            with self.subTest(strategy=strategy):
                session = FakeSession(complete_frames())
                session.config.battle = replace(session.config.battle, strategy=strategy)
                original = session.event

                def event(kind, **data):
                    if kind == event_name:
                        raise OSError("event storage unavailable")
                    return original(kind, **data)

                session.event = event
                result = battle(session)
                self.assertEqual(result.status, "failed")
                self.assertIn("event storage unavailable", result.reason)
                self.assertIs(result.metrics["returned_home"], True)
                self.assertEqual(result.metrics["rounds_completed"], 1)
                self.assertIs(result.metrics["victory"], True)
                self.assertEqual(session.last_snapshot.scene, "village")

    def test_plan_home_counter_animation_is_reobserved_without_input(self):
        frames = complete_frames()
        frames[6].observations["resources"]["gems"] = 38
        frames.append(frame(7, "village", resources=deepcopy(AFTER)))
        session = FakeSession(frames)
        result = battle(session)
        self.assertEqual(result.status, "succeeded")
        self.assertEqual(result.metrics["resources_after"]["gems"], 50)
        self.assertEqual(len(result.metrics["home_resource_reads"]), 2)
        self.assertEqual(session.taps[-1][1], "Recognized return_home: return_home")

    def test_plan_ledger_uses_fresh_home_after_navigation_controls_settle(self):
        frames = complete_frames()
        frames[5].observations["settlement"]["evidence"]["bonus"] = {
            "requires_inventory_reconciliation": True}
        frames[6].observations["buttons"] = [
            button for button in frames[6].observations["buttons"] if button["name"] == "shop"]
        frames[6].observations["resources"]["gold"] = 0
        fresh = frame(7, "village", resources=deepcopy(AFTER))
        session = FakeSession(frames + [fresh])
        result = battle(session)
        self.assertEqual(result.status, "succeeded", result.reason)
        self.assertTrue(result.metrics["inventory_reconciled"])
        self.assertEqual(result.metrics["resources_after"], AFTER)
        self.assertIn(fresh.screenshot_path, result.evidence)
        self.assertIn("home-controls-reread", session.observe_labels)

    def test_plan_persistent_or_unreadable_gem_change_is_not_accepted(self):
        for gems in (49, None):
            with self.subTest(gems=gems):
                frames = complete_frames()
                frames[6].observations["resources"]["gems"] = 38
                frames.extend(frame(i, "village", resources={**AFTER, "gems": gems}) for i in range(7, 10))
                session = FakeSession(frames)
                result = battle(session)
                self.assertEqual(result.status, "failed")
                self.assertIn("Gem balance", result.reason)
                self.assertEqual(len(result.metrics["home_resource_reads"]), 4)

    def test_failed_plan_with_zero_consumption_still_waits_and_returns_without_replay(self):
        session = FakeSession(complete_frames())
        def fail_deployment(session, scout):
            session.observe("failed-deployment")
            raise DeploymentError("No troop was consumed", partial_receipt={
                "completed": False, "verified": False, "deployed_units": 0,
                "offensive_actions": 0, "issued_placements": 10, "evidence": ["combat-4.png"]})
        session.deploy = fail_deployment
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.metrics["deployment"]["deployed_units"], 0)
        self.assertTrue(result.metrics["returned_home"])
        self.assertEqual(session.last_snapshot.scene, "village")

    def test_plan_does_not_claim_provisional_zero_rewards_as_verified(self):
        frames = complete_frames()
        frames[5].observations["settlement"]["evidence"]["bonus"] = {"requires_inventory_reconciliation": True}
        session = FakeSession(frames)
        result = battle(session)
        self.assertEqual(result.status, "succeeded")
        self.assertTrue(result.metrics["inventory_reconciled"])
        self.assertEqual(result.metrics["bonus_gold"], 20)
        self.assertTrue(result.metrics["victory"])
        self.assertEqual(result.metrics["stars"], 2)

    def _provisional_defeat_session(self, *, evidence_change=None, dark_after=None):
        frames = complete_frames()
        settlement = regular_defeat_settlement()
        if evidence_change is not None:
            evidence_change(settlement["evidence"])
        frames[5].observations["settlement"] = settlement
        after = deepcopy(AFTER)
        after["dark_elixir"] = BEFORE["dark_elixir"] if dark_after is None else dark_after
        frames[6].observations["resources"] = after
        session = FakeSession(frames)
        session.client_version = "19.32.21"
        return session, frames

    def test_verified_regular_defeat_uses_strict_capacity_proof_without_crediting_overflow(self):
        session, frames = self._provisional_defeat_session()
        proof = {"capacity": BEFORE["dark_elixir"], "resource": "dark_elixir",
                 "frame": "dark-capacity-detail.png"}
        with patch("autococ.combat.read_resource_capacity",
                   return_value=(proof, frames[6], [Path("dark-capacity-detail.png")])) as reader:
            result = battle(session)

        reader.assert_called_once_with(session, frames[6], "dark_elixir")
        self.assertEqual(result.status, "succeeded", result.reason)
        self.assertTrue(result.metrics["inventory_reconciled"])
        self.assertEqual(result.metrics["inventory_reconciliation_method"], "capacity_capped")
        self.assertEqual(result.metrics["stars"], 0)
        self.assertIs(result.metrics["victory"], False)
        self.assertEqual(result.metrics["battle_credited_dark_elixir"], 0)
        self.assertEqual(result.metrics["overflow_dark_elixir"], 10)
        ledger = resource_metrics(RunStats(task_results=[result]), elapsed_sec=60)
        self.assertEqual(ledger["resources"]["dark_elixir"]["battle_credited"], 0)
        self.assertEqual(ledger["resources"]["dark_elixir"]["battle_overflow"], 10)

    def test_defeat_with_current_free_claim_reconciles_capacity_only_after_verified_return(self):
        for case, room in (("full", 0), ("partial", 20), ("no_consent", 0), ("stale_receipt", 0),
                           ("conflicting_loot", 0), ("missing_capacity", 0)):
            with self.subTest(case=case):
                session, frames = self._provisional_defeat_session(dark_after=BEFORE["dark_elixir"] + room)
                session.allow_free_overflow = case != "no_consent"
                claim = {"client_version": "19.32.21", "button": {"name": "claim_free"}}
                frames[5].observations.update(battle_reward_claim=claim, buttons=[claim["button"]])
                evidence = frames[5].observations["settlement"]["evidence"]
                evidence["layout"] = evidence["bonus"]["layout"] = "defeat_with_claim_three_rows_v1"
                for row in evidence["loot"].values():
                    row.update(source="native_digits", digit_count=len(row["text"]), native_reads=[
                        {"text": row["text"], "confidence": .99, "bbox": [x, 640, 1000, 680]}
                        for x in (800, 804)])
                if case == "conflicting_loot":
                    evidence["loot"]["gold"]["native_reads"][1]["text"] = "121"

                def finish(active, settlement, evidence):
                    receipt = dict(kind="battle_chest_ui", client_version="19.32.21",
                                   status="ui_complete_home_verified", returned_home=True,
                                   overflow_authorized=True, reward_item="dark_elixir", item_quantity=11900,
                                   overflow_result=dict(item="dark_elixir", amount=11900,
                                                        overflow_warning=True, sha256="current"),
                                   input_attempts=[dict(input_returned=True) for _ in range(5)] + [
                                       dict(input_returned=True, frame_sha256="current", point=[650, 634])])
                    active.battle_reward_receipt = deepcopy(receipt) if case == "stale_receipt" else receipt
                    return active.observe("battle-chest-home"), receipt

                proof = {"capacity": BEFORE["dark_elixir"] + room, "resource": "dark_elixir"}
                with (patch("autococ.timeline_rewards.observe_battle_reward_claim", return_value=claim),
                      patch("autococ.timeline_rewards.finish", side_effect=finish),
                      patch("autococ.combat.read_resource_capacity", return_value=(proof, frames[6], [])) as reader):
                    if case == "missing_capacity":
                        reader.side_effect = FlowError("No current capacity proof")
                    result = battle(session)
                if case not in ("full", "partial"):
                    self.assertEqual(result.status, "failed")
                    self.assertFalse(result.metrics["inventory_reconciled"])
                    if case != "missing_capacity":
                        reader.assert_not_called()
                    continue
                reader.assert_called_once_with(session, frames[6], "dark_elixir")
                self.assertEqual(result.status, "succeeded", result.reason)
                self.assertEqual(result.metrics["inventory_reconciliation_method"], "capacity_capped")
                self.assertEqual(result.metrics["battle_credited_dark_elixir"], min(room, 10))
                self.assertEqual(result.metrics["overflow_dark_elixir"], max(0, 10-room))
                self.assertEqual(result.metrics["chest_credited_dark_elixir"], max(0, room-10))
                self.assertEqual(result.metrics["chest_overflow_dark_elixir"], 11900-max(0, room-10))
                self.assertEqual(result.metrics["stars"], 0)

    def test_current_defeat_capacity_requires_matching_native_reads(self):
        from autococ.combat import _verified_regular_defeat_allows_capacity as allows
        result = regular_defeat_settlement()
        row = result["evidence"]["loot"]["gold"]
        row.update(source="native_digits", digit_count=3, native_reads=[
            {"text": "120", "confidence": .99, "bbox": [x, 640, 1000, 680]} for x in (800, 804)])
        self.assertTrue(allows(result, "19.32.21"))
        self.assertFalse(allows(result, "18.647.2"))
        row["native_reads"][1]["text"] = "121"
        self.assertFalse(allows(result, "19.32.21"))

    def test_provisional_capacity_stays_disabled_for_missing_rows_or_untrusted_layout(self):
        changes = (
            lambda evidence: evidence["loot"].pop("dark_elixir"),
            lambda evidence: evidence.update(layout="regular_defeat_gold_elixir_only_v1"),
            lambda evidence: evidence["loot"]["dark_elixir"].update(
                source="verified_absent_resource_row_layout", requires_inventory_reconciliation=True),
            lambda evidence: evidence["bonus"].update(source="unknown_bonus_layout"),
            lambda evidence: evidence["loot"]["dark_elixir"].update(confidence=.89),
        )
        for change in changes:
            with self.subTest(change=change):
                session, _ = self._provisional_defeat_session(evidence_change=change)
                with patch("autococ.combat.read_resource_capacity") as reader:
                    result = battle(session)
                reader.assert_not_called()
                self.assertEqual(result.status, "failed")
                self.assertFalse(result.metrics["inventory_reconciled"])
                self.assertIsNone(result.metrics.get("victory"))

    def test_provisional_capacity_preserves_version_gem_and_positive_shortfall_gates(self):
        session, _ = self._provisional_defeat_session()
        session.client_version = "18.600.7"
        with patch("autococ.combat.read_resource_capacity") as reader:
            result = battle(session)
        reader.assert_not_called()
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.metrics["inventory_reconciled"])

        session, _ = self._provisional_defeat_session(dark_after=BEFORE["dark_elixir"] - 1)
        with patch("autococ.combat.read_resource_capacity") as reader:
            result = battle(session)
        reader.assert_not_called()
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.metrics["inventory_reconciled"])

        session, frames = self._provisional_defeat_session()
        for home_frame in frames[6:]:
            home_frame.observations["resources"]["gems"] = BEFORE["gems"] + 1
        frames.extend(frame(index, "village", resources={**AFTER,
                                                          "dark_elixir": BEFORE["dark_elixir"],
                                                          "gems": BEFORE["gems"] + 1})
                      for index in range(7, 10))
        with patch("autococ.combat.read_resource_capacity") as reader:
            result = battle(session)
        reader.assert_not_called()
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.metrics["inventory_reconciled"])
        self.assertIn("Gem balance", result.reason)

    def test_provisional_defeat_rejects_missing_or_mismatched_capacity_proof(self):
        session, frames = self._provisional_defeat_session()
        with patch("autococ.combat.read_resource_capacity", side_effect=FlowError("capacity unreadable")) as reader:
            result = battle(session)
        reader.assert_called_once()
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.metrics["inventory_reconciled"])
        self.assertIsNone(result.metrics.get("victory"))

        session, frames = self._provisional_defeat_session()
        wrong = {"capacity": BEFORE["dark_elixir"] + 1, "resource": "dark_elixir",
                 "frame": "dark-capacity-detail.png"}
        with patch("autococ.combat.read_resource_capacity",
                   return_value=(wrong, frames[6], [Path("dark-capacity-detail.png")])) as reader:
            result = battle(session)
        reader.assert_called_once()
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.metrics["inventory_reconciled"])
        self.assertIsNone(result.metrics.get("victory"))

    def test_deployment_keyboard_interrupt_propagates_without_return_home_action(self) -> None:
        session = FakeSession(complete_frames())

        def interrupt(session: FakeSession, scout: SceneSnapshot) -> SceneSnapshot:
            raise KeyboardInterrupt()

        session.deploy = interrupt
        with self.assertRaises(KeyboardInterrupt):
            battle(session)
        self.assertFalse(any("return_home" in reason for _, reason in session.taps))

    def test_missing_spell_recipe_is_failure(self) -> None:
        frames = complete_frames()
        frames[2].observations["army"]["spells"] = None
        self.assertEqual(battle(FakeSession(frames)).status, "failed")

    def test_unknown_search_price_does_not_start_paid_search(self) -> None:
        frames = complete_frames()
        frames[1].observations["search_cost_gold"] = None
        session = FakeSession(frames)
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.metrics["search_cost_gold"], 0)
        self.assertFalse(any("find_match_regular" in reason for _, reason in session.taps))

    def test_failed_search_transition_keeps_potential_cost_unknown(self) -> None:
        session = FakeSession(complete_frames()[:3])
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.metrics["search_cost_gold"])
        self.assertEqual(result.metrics["search_count"], 0)

    def test_reading_enemy_resources_cannot_substitute_for_home_inventory(self) -> None:
        frames = complete_frames()
        frames[0].observations["resource_source"] = "enemy_available"
        session = FakeSession(frames)
        self.assertEqual(battle(session).status, "failed")
        self.assertEqual(session.taps, [])


class ScoutReadinessTests(unittest.TestCase):
    def test_battle_selects_only_the_latest_clear_stable_candidate(self):
        frames = complete_frames()
        clear = frame(30, "enemy_village", resources={"gold": 500, "elixir": 250, "dark_elixir": 10})
        stable = replace(deepcopy(clear), screenshot_path=Path("stable-target.png"))
        session = FakeSession(frames[:4] + [clear, stable] + frames[4:])
        with patch("autococ.terrain.measure_cloud_cover", side_effect=[
                {"obscured": True}, {"obscured": False}, {"obscured": False}]), \
                patch("autococ.terrain.measure_camera_motion", return_value={"stationary": True}):
            result = battle(session)
        self.assertEqual(result.status, "succeeded")
        self.assertNotIn("selected_target", result.metrics)
        candidates = [data for kind, data in session.events if kind == "battle_candidate"]
        self.assertEqual([data["frame"] for data in candidates], [str(stable.screenshot_path)])
        self.assertEqual(result.metrics["search_count"], 1)

    def test_clouds_and_initial_zoom_are_observed_without_any_input(self):
        initial = frame(0, "enemy_village")
        frames = [frame(i, "enemy_village") for i in range(1, 4)]
        session = FakeSession(frames)
        with patch("autococ.terrain.measure_cloud_cover", side_effect=[
                {"obscured": True}, {"obscured": False}, {"obscured": False}, {"obscured": False}]), \
                patch("autococ.terrain.measure_camera_motion", side_effect=[{"stationary": False}, {"stationary": True}]) as motion:
            result = _wait_for_clear_scout(session, initial, float("inf"))
        self.assertIs(result, frames[-1])
        self.assertEqual(motion.call_args_list[0].args, (frames[0].screenshot_path, frames[1].screenshot_path))
        self.assertEqual([data["ready"] for kind, data in session.events], [False, False, False, True])
        self.assertEqual(session.taps, [])
        self.assertEqual(session.deploy_calls, 0)

    def test_new_search_requires_two_new_timer_expirations(self):
        for old_seconds, expected in ((17, True), (30, False)):
            previous, current, stable = [frame(i, "enemy_village") for i in range(3)]
            session = FakeSession([current, stable])
            with patch("autococ.hybrid_battle._preview", side_effect=[(1,old_seconds),(4,26),(5,25)]), \
                    patch("autococ.terrain.measure_cloud_cover", return_value={"obscured": False}), \
                    patch("autococ.terrain.measure_camera_motion", return_value={"stationary": True}):
                if expected:
                    self.assertIs(_next_candidate(session, previous=previous), stable)
                else:
                    with self.assertRaisesRegex(FlowError, "countdown"):
                        _next_candidate(session, previous=previous)
            session.reserve_search.assert_not_called()

    def test_another_cloud_frame_discards_the_previous_clear_reference(self):
        frames = [frame(i, "enemy_village") for i in range(4)]
        session = FakeSession(frames[1:])
        with patch("autococ.terrain.measure_cloud_cover", side_effect=[
                {"obscured": False}, {"obscured": True}, {"obscured": False}, {"obscured": False}]), \
                patch("autococ.terrain.measure_camera_motion", return_value={"stationary": True}) as motion:
            self.assertIs(_wait_for_clear_scout(session, frames[0], float("inf")), frames[3])
        motion.assert_called_once_with(frames[2].screenshot_path, frames[3].screenshot_path)
        self.assertEqual(session.taps, [])

    def test_stable_result_arriving_after_deadline_cannot_be_accepted(self):
        clock = [0.0]
        frames = [frame(i, "enemy_village") for i in range(3)]
        session = FakeSession(frames[1:])
        observe = session.wait_for

        def delayed(*args, **kwargs):
            clock[0] += 2
            return observe(*args, **kwargs)

        session.wait_for = delayed
        with patch("autococ.combat.time.monotonic", side_effect=lambda: clock[0]), \
                patch("autococ.terrain.measure_cloud_cover", return_value={"obscured": False}), \
                patch("autococ.terrain.measure_camera_motion", side_effect=[{"stationary": None}, {"stationary": True}]):
            with self.assertRaisesRegex(FlowError, "camera deadline"):
                _wait_for_clear_scout(session, frames[0], 3)
        self.assertEqual(session.taps, [])
        self.assertFalse(any(data["ready"] for _, data in session.events))


class BattleRewardIntegrationTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("autococ.combat._wait_for_clear_scout",
                        side_effect=lambda session, snapshot, deadline: snapshot)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_daily_win_handles_direct_delayed_or_absent_star_bonus(self):
        for arrival in ("direct", "delayed", "absent"):
            with self.subTest(arrival=arrival):
                frames = complete_frames()
                frames[0].observations["village_type"] = frames[-1].observations["village_type"] = "home"
                frames.insert(6, frame(50, "settlement", settlement=deepcopy(SETTLEMENT)))
                if arrival != "absent":
                    frames.insert(7, frame(51, "battle_reward"))
                if arrival != "direct":
                    frames.insert(7, frame(52, "village", resources=deepcopy(AFTER)))
                session = FakeSession(frames)
                session.single_round = True
                session.client_version = "19.32.21"
                session.expected_balance = BEFORE
                session.validate_price = Mock()
                session.reserve_search = Mock()

                def finish(active, chest, evidence, receipt):
                    self.assertEqual(chest.scene, "battle_reward")
                    receipt.update(returned_home=True)
                    return active.observe("star-bonus-home-confirm")

                with (
                    patch("autococ.single_round.verify_army", return_value=(frames[2], _read_army(frames[2]))),
                    patch("autococ.star_bonus.finish_star_bonus", side_effect=finish) as handler,
                    patch("autococ.combat.time.sleep"),
                ):
                    result = battle(session)
                self.assertEqual(result.status, "succeeded", result.reason)
                self.assertEqual(handler.call_count, int(arrival != "absent"))
                self.assertEqual("star_bonus" in result.metrics, arrival != "absent")
                self.assertTrue(result.metrics["inventory_reconciled"])

    def test_claim_branch_keeps_battle_ledger_and_separate_potion_receipt(self):
        for completed in (True, False):
            with self.subTest(completed=completed):
                frames = complete_frames()
                frames[4].observations["deployment"]["completed"] = completed
                frames[5].observations["buttons"] = [{"name": "claim_battle_reward", "point": [613, 621],
                                                       "text": "领取奖励"}]
                frames[5].observations["battle_reward_claim"] = {"surface": "battle_reward_claim_settlement"}
                session = FakeSession(frames)
                potion = {"kind": "battle_chest_ui", "status": "ui_complete_home_verified",
                          "reward_item": "hero_potion", "reward_amount": None,
                          "reward_inventory_verified": False, "returned_home": True}

                def finish(active, settlement, evidence):
                    self.assertIs(settlement, active.last_snapshot)
                    self.assertEqual(settlement.observations, frames[5].observations)
                    return active.observe("battle-chest-home"), potion

                with patch("autococ.timeline_rewards.finish", side_effect=finish) as handler:
                    result = battle(session)
                handler.assert_called_once()
                self.assertEqual(result.metrics["battle_reward"], potion)
                self.assertEqual(result.metrics["inventory_delta"], {"gold": 110, "elixir": 55,
                                                                      "dark_elixir": 10, "gems": 0})
                self.assertTrue(result.metrics["inventory_reconciled"])
                self.assertTrue(result.metrics["returned_home"])
                self.assertFalse(any("return_home" in reason for _, reason in session.taps))
                self.assertEqual(result.status, "succeeded" if completed else "failed")

    def test_old_chest_receipt_does_not_leak_into_later_non_chest_failure(self):
        session = FakeSession([])
        old = {"kind": "battle_chest_ui", "status": "ui_complete_home_verified", "returned_home": True}
        session.battle_reward_receipt = old
        result = battle(session)
        self.assertEqual(result.status, "failed")
        self.assertNotIn("battle_reward", result.metrics)
        self.assertIs(session.battle_reward_receipt, old)

    def test_chest_currency_is_separate_and_requires_exact_home_delta(self):
        before = {"gold": 23622890, "elixir": 10028825, "dark_elixir": 441952, "gems": 231}
        after = {"gold": 23692114, "elixir": 11228617, "dark_elixir": 442729, "gems": 231}
        settlement = {"loot": {"gold": 70924, "elixir": 237792, "dark_elixir": 777},
                      "bonus": {"gold": 0, "elixir": 0, "dark_elixir": 0}}
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        first = Path(temp.name) / "home-1.png"
        second = Path(temp.name) / "home-2.png"
        first.write_bytes(b"first current HOME capture")
        second.write_bytes(b"second current HOME capture")
        first_hash = hashlib.sha256(first.read_bytes()).hexdigest()
        second_hash = hashlib.sha256(second.read_bytes()).hexdigest()
        reward = {"kind": "battle_chest_ui", "status": "ui_complete_home_currency_observed",
                  "returned_home": True, "currency_reward_observed": True,
                  "reward_item": "elixir", "reward_amount": 962000,
                  "currency_reward_evidence": {"resource": "elixir", "amount": 962000,
                                               "frame": str(first), "frame_sha256": first_hash},
                  "home_frame": str(second), "home_frame_sha256": second_hash,
                  "home_frames": [{"frame": str(first), "frame_id": "first",
                                   "frame_sha256": first_hash, "resources": after},
                                  {"frame": str(second), "frame_id": "second",
                                   "frame_sha256": second_hash, "resources": after}]}
        session = SimpleNamespace(client_version="19.32.21")
        home = frame(7, "village", resources=after)
        ledger, _ = _reconcile_return_inventory(
            session, home, before, after, settlement, 1700, [], allow_capacity=False,
            chest_reward=reward)
        self.assertTrue(ledger["inventory_reconciled"])
        self.assertEqual(ledger["inventory_reconciliation_method"], "exact")
        self.assertEqual(ledger["battle_credited_elixir"], 237792)
        self.assertEqual(ledger["chest_credited_elixir"], 962000)
        self.assertEqual(ledger["expected_chest_reward"], {
            "gold": 0, "elixir": 962000, "dark_elixir": 0})
        self.assertEqual(ledger["overflow_elixir"], 0)
        wrong_frame = deepcopy(reward)
        wrong_frame["currency_reward_evidence"]["frame"] = str(Path(temp.name) / "stale.png")
        repeated_id = deepcopy(reward)
        repeated_id["home_frames"][1]["frame_id"] = "first"
        repeated_path = deepcopy(reward)
        repeated_path["home_frames"][1]["frame"] = str(first)
        repeated_path["home_frame"] = str(first)
        for changed in (
            dict(reward, reward_amount=962001),
            dict(reward, currency_reward_evidence={"resource": "gold", "amount": 962000,
                                                   "frame": str(first), "frame_sha256": first_hash}),
            dict(reward, currency_reward_observed=False),
            wrong_frame, repeated_id, repeated_path,
        ):
            with self.subTest(reward=changed):
                rejected, _ = _reconcile_return_inventory(
                    session, home, before, after, settlement, 1700, [], allow_capacity=False,
                    chest_reward=changed)
                self.assertFalse(rejected["inventory_reconciled"])
        capped = dict(after, elixir=after["elixir"] - 1)
        rejected, _ = _reconcile_return_inventory(
            session, frame(8, "village", resources=capped), before, capped,
            settlement, 1700, [], allow_capacity=False, chest_reward=reward)
        self.assertFalse(rejected["inventory_reconciled"])
        first.write_bytes(b"changed after receipt")
        rejected, _ = _reconcile_return_inventory(
            session, home, before, after, settlement, 1700, [], allow_capacity=False,
            chest_reward=reward)
        self.assertFalse(rejected["inventory_reconciled"])
        self.assertTrue(rejected["chest_reward_rejected"])


if __name__ == "__main__":
    unittest.main()
