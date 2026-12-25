"""Synthetic first-stage queue. No real captures, device, model, or account files."""
from dataclasses import replace
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from autococ import combat, daily, hybrid_acceptance as gate, hybrid_battle, objectives
from autococ import session as sessions, single_round, strategies, terrain
from autococ.battle import BattleTarget, score_target
from autococ.scene import SceneSnapshot
from test_hybrid_battle import frame as scout_frame, game  # Offline clock, HUD, cards and ticket.


@pytest.fixture
def first(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    monkeypatch.setattr(gate, "REPORTS", tmp_path / "reports")
    path = tmp_path / "synthetic.toml"
    path.write_text(f"""
[adb]
manual_serial = "127.0.0.1:16416"
[mumu]
install_dir = "{tmp_path.as_posix()}"
instance_index = 1
[[routine.tasks]]
id = "collect"
kind = "collect"
""", encoding="utf8")
    config, _ = gate._config(path, "first", live=True, allow_redacted=True)
    return config


def buttons(*names):
    return [dict(name=name, point=[190, 515], text=name) for name in names]


def menu(path):
    return dict(mode="regular", search_cost_gold=1800,
                search_cost_evidence=dict(frame=str(path), text="1800", candidate_count=1, confidence=.99),
                buttons=buttons("find_match_regular", "edit_army"),
                ocr=[dict(text="胜利之星奖励", bbox=[240, 655, 340, 680]),
                     dict(text="下次奖励倒计时：10小时")])


def test_passive_search_footer_does_not_authorize_an_extra_action(first, tmp_path):
    session = gate.AcceptanceSession(first, None, None, tmp_path, stop_event=Event())
    path = tmp_path / "search.png"
    session.pending = single_round.PendingAction(tmp_path / "pending.json", "offline")
    frame = SceneSnapshot("search", .9, path, menu(path))
    session._guard(frame)
    assert not session.stop_event.is_set()
    with pytest.raises(gate.Refused):
        session.click(frame, "edit_army")
    assert session.stop_event.is_set() and session.action_count == 0


@pytest.mark.parametrize("change", [
    {"mode": None}, {"mode": "ranked"}, {"buttons": []}, {"buttons": buttons("edit_army")},
    {"buttons": buttons("find_match_regular", "claim_reward")},
    {"buttons": buttons("find_match_regular", "confirm")},
    {"buttons": [dict(name="find_match_regular", text="领取")]},
    {"battle_reward": {}}, {"battle_reward_claim": {}}, {"star_bonus": {}},
    {"account_in_use": {}}, {"event_reward_track": {}}, {"event_panel": {}}, {"surrender_dialog": {}},
    {"ocr": [dict(text="胜利之星奖励", bbox=[530, 200, 700, 250])]},
    {"ocr": [dict(text="胜利之星奖励")]},
    {"ocr": [dict(text="已收到胜利之星奖励", bbox=[240, 655, 340, 680])]},
    "可 领取", "领取", "领 奖", "打开宝箱", "选择一项奖励", "支付", "购买", "确认放弃",
    "胜利之星奖励", "已收到", "奖励已就绪",
])
def test_passive_footer_never_overrides_danger(first, tmp_path, change):
    session = gate.AcceptanceSession(first, None, None, tmp_path, stop_event=Event())
    path = tmp_path / "search.png"
    obs = menu(path)
    if isinstance(change, str):
        obs["ocr"].append(dict(text=change))
    else:
        obs.update(change)
    with pytest.raises(gate.Refused):
        session._guard(SceneSnapshot("search", .9, path, obs))
    assert session.stop_event.is_set() and session.action_count == 0


@pytest.mark.parametrize("scene", ["village", "popup", "settlement", "battle_reward", "unknown", "search"])
def test_star_label_only_on_confirmed_search(first, tmp_path, scene):
    session = gate.AcceptanceSession(first, None, None, tmp_path, stop_event=Event())
    path = tmp_path / "other.png"
    with pytest.raises(gate.Refused):
        session._guard(SceneSnapshot(scene, .79 if scene == "search" else .9, path, menu(path)))


def test_paid_candidate_uses_independent_filter(first, monkeypatch):
    task, = first.routine.tasks
    battle = replace(first.battle, strategy=task.strategy, strategy_file=task.strategy_file,
                     resource_filter=task.resource_filter, max_searches=task.max_searches)
    assert battle.strategy == "edrag_hybrid" and battle.strategy not in strategies.STRATEGIES
    frames = iter(SceneSnapshot("enemy_village", .95, Path(f"{i}.png"),
                                {"resources": {"gold": gold, "elixir": 100000}})
                  for i, gold in enumerate((199999, 199999, 199999, 200000, 200000)))
    session = SimpleNamespace(config=replace(first, battle=battle), wait_for=lambda *a, **kw: next(frames),
                              event=lambda *a, **kw: None, check_deadline=lambda: None)
    monkeypatch.setattr(combat, "time", SimpleNamespace(monotonic=lambda: 100, sleep=lambda _: None))
    monkeypatch.setattr(terrain, "measure_cloud_cover", lambda _: {"obscured": False})
    monkeypatch.setattr(terrain, "measure_camera_motion", lambda *a: {"stationary": True})
    scout = combat._next_candidate(session)
    assert session.hybrid_previous_scout.screenshot_path == Path("0.png")
    target = BattleTarget(**scout.observations["resources"])
    assert not score_target(target, battle).should_attack and score_target(target, battle).can_search_next
    assert not score_target(target, battle, searches=2).can_search_next
    second = combat._next_candidate(session, scout)
    assert session.hybrid_previous_scout.screenshot_path == Path("3.png")
    assert score_target(BattleTarget(**second.observations["resources"]), battle, searches=2).should_attack


class OfflineSession(gate.AcceptanceSession):
    def check_device(self):
        self.check_deadline()

    def observe(self, label, **kwargs):
        self.frame_number += 1
        path = self.directory / f"{self.frame_number}.png"
        if label in ("launch-home-check", "initial-balance", "home-check", "battle-return-home"):
            gold = 13000 - 1800 * self.paid_searches if self.game.placements else 10000
            frame = SceneSnapshot("village", .99, path, dict(
                buttons=buttons("attack", "shop"), village_type="home", resource_source="village_inventory",
                resources=dict(gold=gold, elixir=500, dark_elixir=50, gems=5)))
        elif label == "battle-menu":
            frame = SceneSnapshot("search", .9, path, menu(path))
        elif label in ("battle-army-confirmation", "single-army-confirm"):
            troops = [dict(unit_id=u, count=n, kind="troop", source="army", evidence=dict(identity=dict(
                unit_id=u, version_verified=True, template_client_version=self.client_version, confidence=.99)))
                for u, n in single_round.ROSTER]
            army = dict(troops=dict(used=352, capacity=352), spells=dict(used=0, capacity=0),
                        manifest=dict(complete=True, supported_layout=True, frame=str(path), troops=troops))
            frame = SceneSnapshot("training", .99, path, dict(buttons=buttons("attack"), army=army))
        elif label in ("battle-candidate", "scout-camera-ready"):
            frame = next(self.scouts)
        elif label.startswith("hybrid-"):
            frame = self.game.observe(label)
        elif label in ("battle-settlement", "battle-settlement-reread"):
            loot = dict(gold=3000, elixir=0, dark_elixir=0)
            proof = dict(stars=dict(source="explicit_defeat_result", result=dict(confidence=.99)),
                         loot=dict(source="full_ocr"), bonus=dict(source="full_ocr"))
            result = dict(percentage=37, stars=0, loot=loot, bonus=dict.fromkeys(loot, 0), evidence=proof)
            frame = SceneSnapshot("settlement", .99, path, dict(buttons=buttons("return_home"), settlement=result))
        else:
            pytest.fail(f"Unexpected observation {label}")
        frame.observations.update(source_resolution=[2560, 1440])
        frame.observations.setdefault("observed_at_monotonic", hybrid_battle.time.monotonic())
        self.last_snapshot = frame
        self._guard(frame)
        return frame


@pytest.mark.parametrize("searches", [1, 2])
def test_first_queue_through_settlement(first, game, monkeypatch, searches):
    clock = hybrid_battle.time
    clock.time = clock.monotonic
    for module in (combat, daily, sessions, single_round):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(objectives, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(terrain, "measure_cloud_cover", lambda _: {"obscured": False})
    monkeypatch.setattr(terrain, "measure_camera_motion", lambda *a: {"stationary": True})
    monkeypatch.setattr(daily, "capture_run_provenance",
                        lambda *a: dict(errors={}, source_fingerprint_sha256="synthetic"))

    def connect(config, adb, serial, directory, **options):
        session = OfflineSession(config, None, game.recognizer, directory, stop_event=options["stop_event"],
                                 native=SimpleNamespace(zoom_out=game.zoom_out, close=lambda: None))
        session.game = game
        session.paid_searches = 0
        scouts = []
        if searches == 2:
            for i in range(2):
                low = scout_frame(f"under-limit-{i}", 90 + i, 28 - i)
                low.observations.update(resources=dict(gold=1, elixir=1), buttons=buttons("next"),
                                        search_cost_gold=1800,
                                        search_cost_evidence=menu(low.screenshot_path)["search_cost_evidence"])
                scouts.append(low)
        session.scouts = iter([*scouts, game.previous, game.scout])
        session.client_version = "19.32.21"
        session.pending = single_round.PendingAction(directory / "pending.json", directory.name)
        client = gate.DeepSeekClient(config.hybrid_ai, transport=lambda *a, **kw: pytest.fail("network"))

        def start_battle(**kwargs):
            ticket = game.ticket.start_battle(**kwargs)
            client.records.append({"kind": "battle", "outcome": "ok"})
            return ticket

        def tap(x, y, *, reason):
            if session.last_snapshot.scene == "training" or reason.startswith("Recognized next: "):
                session.paid_searches += 1
            if "hybrid" in reason:
                game.tap(session.last_snapshot, [x, y], reason=reason)

        session._hybrid_client = client
        client.start_battle = start_battle
        session.context.tap_xy = tap
        return session

    runner = gate.AcceptanceRunner(first)
    runner.session_factory = connect
    stats = daily.run_routine(runner, first.routine)
    assert not stats.failures and stats.battles_completed == stats.goals_completed == 1, stats.stop_reason
    assert len(game.placements) == 17 and game.ticket.requests == 1
    battle, = [row.metrics for row in stats.task_results if row.metrics.get("receipt_kind") == "battle"]
    assert hybrid_battle.verified_hybrid_battle(battle)
    assert battle["search_count"] == searches and battle["search_cost_gold"] == 1800 * searches
    assert battle["resources_after"]["gold"] - battle["resources_before"]["gold"] == 3000 - 1800 * searches
    assert len(battle["settlement_reads"]) == 2 and not (stats.events_path.parent / "pending.json").exists()
    events = [json.loads(line)["kind"] for line in stats.events_path.read_text("utf8").splitlines()]
    assert events.count("search_reserved") == searches and events.count("battle_round_verified") == 1
    assert gate._audit(first.runtime.report_dir, "first", stats.run_id)["passed"]
