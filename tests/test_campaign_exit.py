"""Real trial permissions and ordered evidence, with no device inputs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from autococ import campaign_exit as ex, tool_campaign as c
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot, surrender_dialog_evidence
from autococ.scout_review import Evidence


def frame(label="continuous-line-failure-check", scene="enemy_village", *, at=100., clock=19):
    path = Path("test-"+label+".png")
    scout = scene == "enemy_village"
    obs = dict(source_resolution=[2560, 1440], baseline_resolution=[1280, 720], observed_at_monotonic=at,
               buttons=[], ocr=[])
    if scene == "popup":
        obs["ocr"] = [
            dict(text="放弃？", bbox=[570, 203, 667, 234], confidence=.99),
            dict(text="确定要结束战斗吗？你会失去奖杯并下达撤退命令", bbox=[370, 305, 918, 335], confidence=.98),
            dict(text="取消", bbox=[480, 440, 528, 464], confidence=.99),
            dict(text="确定", bbox=[741, 440, 789, 464], confidence=.99)]
        obs["surrender_dialog"] = surrender_dialog_evidence(obs["ocr"])
        obs["buttons"] = [dict(obs["ocr"][i], name=name, point=[x, 452])
                          for i, name, x in ((2, "cancel", 504), (3, "confirm", 765))]
    elif scene in ("enemy_village", "battle"):
        row = dict(text="结束战斗" if scout else "放弃", bbox=[59, 528, 125, 552], confidence=.998)
        obs["ocr"].append(row)
        obs["buttons"].append(dict(row, name="end_battle", point=[92, 540]))
        if scout:
            obs["buttons"].append(dict(name="next", point=[1110, 530]))
        obs["battle"] = dict(phase="scout" if scout else "active", countdown_seconds=clock,
                             countdown_evidence=dict(source="current_frame_ocr", frame=str(path), confidence=.98))
    return SceneSnapshot(scene, .99, path, obs)


class Trial:
    _guard = c.TrialSession._guard
    client_version, client_version_code = "19.32.21", 190032022
    _uncertain_input = board = False
    paid_frame = None
    _input_attempt_generation = 4
    task_deadline = 500.

    def __init__(self, *shots):
        self.shots = iter(shots)
        self.pending = SimpleNamespace(action="battle")
        self.taps = []
        self.metrics = dict(deployment_error="stopped", deployment=dict(completed=False), searches=[dict(search_cost_gold=1800)],
                            search_count=1, search_cost_gold=1800, confirmed_search_cost_gold=1800)

    def check_device(self):
        self.check_deadline()

    def check_deadline(self):
        if self.task_deadline <= ex.time.monotonic():
            raise FlowError("deadline")

    def observe(self, label):
        self.last_snapshot = next(self.shots)
        return self.last_snapshot

    def wait_for(self, scenes, *, timeout_sec, label):
        result = self.observe(label)
        assert result.scene in scenes
        if result.scene == "popup":
            self._guard(result)
        return result

    def tap(self, shot, point, *, reason):
        assert shot is self.last_snapshot and ex.time.monotonic() < self.task_deadline
        if shot.scene == "popup":
            self._guard(shot)
        self.taps.append((shot.scene, reason.split(":")[0]))
        self._input_attempt_generation += 1

    def _deny(self, reason):
        raise FlowError(reason)

    def finish(self):
        return ex.finish(self, self.metrics, [])


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(ex, "time", SimpleNamespace(monotonic=lambda: 103.))
    monkeypatch.setattr(ex, "_clear_view", lambda f: None)
    monkeypatch.setattr(ex.RoundSession, "tap", Trial.tap)


@pytest.mark.parametrize("variant", ["direct", "result", "active", "prompt", "boundary", "settled", "already", "last"])
def test_only_one_exit_after_stopping(variant):
    source = frame(scene="battle" if variant in ("active", "prompt") else "enemy_village",
                   clock=3 if variant == "boundary" else 19)
    result = frame("trial-exit-result", "village" if variant == "direct" else "settlement")
    frames = [source]
    if variant == "last":
        frames = [frame(scene="battle", clock=4), result]
    elif variant in ("settled", "already"):
        frames = [result] if variant == "already" else [frame(clock=3), result]
    else:
        if variant == "boundary":
            frames.append(frame("trial-exit-active", "battle", clock=179))
        if variant == "prompt":
            frames.append(frame("trial-exit-result", "popup"))
            result = frame("trial-exit-confirmed", "settlement")
        frames.append(result)
    trial = Trial(*frames)
    assert trial.finish() is result
    if variant in ("settled", "already", "last"):
        assert not trial.taps and "early_exit" not in trial.metrics
    else:
        expected = [("battle" if variant == "boundary" else source.scene, "Recognized end_battle")]
        if variant == "prompt":
            expected.append(("popup", "Recognized confirm"))
        assert trial.taps == expected and trial.metrics["early_exit"]["scene"] == result.scene
        assert trial._exit_prompt_generation is None
    assert trial.task_deadline == 500.
    with pytest.raises(FlowError):
        trial.finish()


@pytest.mark.parametrize("fault", [
    "point", "wrong_button", "duplicate", "confidence", "ocr", "bounds", "repeat", "cloud", "clock", "size",
    "account", "gems", "price", "stars", "phase", "contest", "unknown", "chosen", "used", "pending", "board",
    "completed", "interruption", "free", "version", "charge", "false_switch", "reserved", "healthy", "stale",
])
def test_never_tap_on_ambiguous_or_unpaid_match(fault):
    source = frame(scene="unknown" if fault == "unknown" else "enemy_village")
    trial = Trial(source)
    obs, m = source.observations, trial.metrics
    if fault == "point":
        obs["buttons"][0]["point"][0] += 1
    if fault == "wrong_button":
        obs["buttons"][0]["text"] = "放弃"
    if fault == "duplicate":
        obs["buttons"] += obs["buttons"]
    if fault == "confidence":
        obs["buttons"][0]["confidence"] = .93
    if fault == "ocr":
        obs["ocr"] = []
    if fault == "bounds":
        obs["buttons"][0]["bbox"][1] = 514
    if fault == "repeat":
        obs["repeated_pixels"] = True
    if fault == "cloud":
        obs["cloud_cover"] = dict(obscured=True)
    if fault == "clock":
        obs["battle"]["countdown_evidence"]["frame"] = "other.png"
    if fault == "size":
        obs["source_resolution"] = [1280, 720]
    if fault == "account":
        obs["account_in_use"] = True
    if fault in ("gems", "price", "contest"):
        obs["ocr"].append(dict(text={"gems": "宝 石", "price": "购买", "contest": "部落竞赛"}[fault]))
    if fault == "stars":
        obs["star_bonus"] = {"visible": True}
    if fault == "phase":
        obs["battle"]["phase"] = "active"
    if fault == "chosen":
        trial.paid_frame = source
    if fault == "used":
        trial._uncertain_input = True
    if fault == "pending":
        trial.pending.action = "clan_games_accept"
    if fault == "board":
        trial.board = True
    if fault == "completed":
        m["deployment"]["completed"] = True
    if fault == "interruption":
        m["deployment"]["interruption"] = "account_in_use"
    if fault == "free":
        m["search_count"] = 0
    if fault == "version":
        trial.client_version = "other"
    if fault == "charge":
        m["confirmed_search_cost_gold"] = 3600
    if fault == "false_switch":
        m["next_search_cost_unconfirmed"] = True
    if fault == "reserved":
        m["searches"].append({})
    if fault == "healthy":
        del m["deployment_error"]
    if fault == "stale":
        obs["observed_at_monotonic"] = 12
    with pytest.raises(FlowError):
        trial.finish()
    assert not trial.taps


@pytest.mark.parametrize("fault", ["price", "missing", "purchase", "point", "unknown", "extra", "intervening"])
def test_no_unrelated_confirmation(fault):
    prompt = frame("trial-exit-result", "popup")
    obs = prompt.observations
    trial = Trial(frame(scene="battle"), prompt)
    if fault == "price":
        obs["ocr"][1]["text"] += "宝石"
    if fault == "missing":
        obs["ocr"].pop(1)
    if fault == "purchase":
        obs["ocr"].append(dict(text="充值"))
    if fault == "point":
        obs["buttons"][-1]["point"][0] += 7
    if fault == "unknown":
        obs["surrender_dialog"] = None
    if fault == "extra":
        obs["buttons"].append(dict(name="claim"))
    if fault == "intervening":
        def changed(*args, **kwargs):
            trial._input_attempt_generation += 1
            trial._guard(prompt)
            return prompt
        trial.wait_for = changed
    with pytest.raises(FlowError):
        trial.finish()
    assert trial.taps == [("battle", "Recognized end_battle")]
    assert trial._exit_prompt_generation is None


@pytest.mark.parametrize("fault", [
    "", "extra", "bad_pair", "late", "missing_prompt", "reordered", "wrong_frame", "mismatch", "wrong_result",
    "claimed_success", "scene", "different_menu", "partial", "repeat", "fake", "wrong_reason", "direct",
])
def test_exit_replay_binds_input_pairs_and_real_destination(tmp_path, monkeypatch, fault):
    shots = [frame(), frame("trial-exit-result", "popup", at=104.), frame("trial-exit-confirmed", "settlement", at=108.)]
    if fault == "direct":
        shots = [shots[0], frame("trial-exit-result", "village", at=104.)]
        monkeypatch.setattr("autococ.single_round.inventory", lambda shot: {"gold": 100})
    controls, views = [], []
    for i, shot in enumerate(shots):
        path = tmp_path / shot.screenshot_path
        path.write_bytes(bytes([i]))
        shot.observations["battle"] = deepcopy(shot.observations.get("battle", {}))
        if i == 0:
            shot.observations["battle"]["countdown_evidence"]["frame"] = str(path)
        view = dict(frame=str(path), time=102.+4*i, scene=shot.scene, confidence=.99,
                    observations=shot.observations, monotonic=102.+4*i)
        views.append(view)
        if shot.scene == "village":
            continue
        if shot.scene == "settlement":
            shot.observations["buttons"].append(dict(name="return_home", text="回村", point=[621, 611]))
        btn = shot.observations["buttons"][1 if shot.scene == "popup" else 0]
        stamp = 103.+4*i
        controls.append(dict(kind="tap", scene=shot.scene, frame=str(path), reason=f"Recognized {btn['name']}: {btn['text']}",
                             point=btn["point"], time=stamp, monotonic=stamp))
        for kind in ("input_prepared", "input_returned"):
            controls.append(dict(kind=kind, operation="tap", point=[v*2 for v in btn["point"]], input_id=i+1,
                                 time=stamp, monotonic=stamp, simulated=False))
    proof = dict(frame=views[0]["frame"], result=views[-1]["frame"], scene=views[-1]["scene"],
                 confirmation=None if fault == "direct" else views[1]["frame"])
    metrics = dict(early_exit=proof, deployment_error="stopped", deployment={"completed": False},
                   settlement_reads=[dict(frame=views[-1]["frame"])], resources_after={"gold": 100})
    if fault == "extra":
        controls += controls[-3:]
    if fault == "bad_pair":
        controls[4]["point"][0] += 1
    if fault == "late":
        controls[1]["monotonic"] += 8
    if fault == "missing_prompt":
        proof["confirmation"] = None
    if fault == "reordered":
        controls[:6] = controls[3:6]+controls[:3]
    if fault == "wrong_frame":
        controls[0]["frame"] = views[1]["frame"]
    if fault == "mismatch":
        metrics["settlement_reads"][0]["frame"] = views[1]["frame"]
    if fault == "wrong_result":
        proof["result"] = views[1]["frame"]
    if fault == "claimed_success":
        metrics["deployment"]["completed"] = True
    if fault == "scene":
        views[1]["scene"] = "village"
    if fault == "different_menu":
        views[1]["observations"]["ocr"].append(dict(text="购买"))
    if fault == "partial":
        del controls[2]
    if fault == "repeat":
        views[0]["observations"]["repeated_pixels"] = True
    if fault == "fake":
        controls[5]["simulated"] = True
    if fault == "wrong_reason":
        controls[3]["reason"] = "Recognized confirm: 购买"
    audit = Evidence(tmp_path, views, controls)
    if fault in ("", "direct"):
        audit.finish(metrics)
        assert not audit.controls and len(audit.hashes) == len(views)
    else:
        with pytest.raises(FlowError):
            audit.finish(metrics)


@pytest.mark.parametrize("fault", ["", "two", "gems", "gold", "elixir", "fake", "deployed", "stars",
                                   "percent", "won", "paid", "unknown", "delta", "round", "missing", "chest"])
def test_direct_return_has_no_invented_settlement(fault):
    count = 2 if fault == "two" else 1
    start = dict(gold=9200, elixir=2100, dark_elixir=33, gems=20)
    end = dict(start, gold=start["gold"]-count*1800)
    if fault in ("gems", "gold", "elixir"):
        end[fault] -= 1
    data = dict(initial=start, final=end, net={k: end[k]-v for k, v in start.items()})
    deploy = dict(completed=False, actions=[], attempted_placements=0, issued_placements=0,
                  deployed_units=0, offensive_actions=0)
    m = dict(early_exit={"scene": "village"}, deployment_error="stopped", deployment=deploy,
             search_count=count, search_cost_gold=count*1800, confirmed_search_cost_gold=count*1800,
             returned_home=True, inventory_reconciled=True, resources_before=start,
             resources_after=end, inventory_delta=dict(data["net"]))
    if fault == "fake":
        m["settlement_observed"] = {}
    if fault == "deployed":
        deploy["attempted_placements"] += 1
    if fault == "stars":
        m["stars"] = 0
    if fault == "percent":
        m["percentage"] = 0
    if fault == "won":
        m["victory"] = False
    if fault == "paid":
        m["confirmed_search_cost_gold"] = 0
    if fault == "unknown":
        m["inventory_reconciled"] = False
    if fault == "delta":
        m["inventory_delta"]["gold"] = 0
    if fault == "round":
        m["rounds_completed"] = 1
    if fault == "missing":
        del m["deployment_error"]
    if fault == "chest":
        m["battle_reward"] = {"seen": True}
    if fault in ("", "two"):
        assert c.verify_scout_return(m, data)
    else:
        with pytest.raises(c.REFUSED):
            c.verify_scout_return(m, data)
