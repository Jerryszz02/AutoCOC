"""End-to-end task window → frozen plan → daily/SingleRunner, with an isolated Android boundary."""
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import time
from types import SimpleNamespace as NS
import pytest

from autococ import combat, event_line, flow, live_acceptance, social, task_runtime
from autococ.errors import ConfigError, FlowError
from autococ.reporting import TaskResult
from autococ.routine_config import GoalConfig, RoutineConfig
from autococ.single_round import PendingAction, PRICE, ROSTER
from autococ.task_plans import Preferences, new_task
from autococ.task_runtime import DesktopRun, executor
from test_hybrid_queue import OfflineSession, offline, simulated_board
from test_task_ui import tk_host, window


@pytest.fixture
def device(offline, window, tmp_path, monkeypatch):
    stock = dict(gold=10000, elixir=10400, dark_elixir=10400, gems=4)
    offline.stock = stock
    offline.maintenance = []
    ref = tmp_path / "account"
    ref.write_bytes(b"test")
    monkeypatch.setattr(task_runtime, "account_reference", lambda: ref)
    monkeypatch.setattr(task_runtime, "available", lambda *a: None)
    monkeypatch.setattr(task_runtime, "check_maa", lambda: None)
    monkeypatch.setattr(task_runtime, "balance", lambda key: Decimal(10))
    monkeypatch.setattr(task_runtime.Startup, "connect", lambda self: self.log.update(emulator_sec=0))
    monkeypatch.setattr(task_runtime.Startup, "wait", lambda _: None)
    simulated_board(monkeypatch, offline, "board")

    class Session(OfflineSession):
        def observe(self, label):
            frame = super().observe(label)
            frame.screenshot_path.write_bytes(str(self.frame_number).encode())
            return frame

    def connect(cfg, adb, serial, directory, **kwargs):
        s = Session(cfg, None, NS(), directory, stop_event=offline.stop)
        s.client_version = "19.32.21"
        s.pending = PendingAction(tmp_path / ".autococ/single-pending.json", directory.name)
        s.stock = stock
        offline.session = s
        return s
    monkeypatch.setattr(live_acceptance, "connect", connect)

    def maintenance(kind):
        def call(s):
            offline.maintenance.append(kind)
            delta = 0
            if kind == "collect":
                delta = min(100, 10400-stock["gold"])
                stock["gold"] += delta
            return TaskResult(kind, "succeeded", "verified", metrics=dict(collected_gold=delta),
                              evidence=[s.last_snapshot.screenshot_path])
        return call
    monkeypatch.setattr(flow, "collect_resources", maintenance("collect"))
    monkeypatch.setattr(social, "request_reinforcements", maintenance("request"))
    monkeypatch.setattr(combat, "inspect_army", maintenance("train"))

    def play(s):
        battle = s.config.battle
        offline.calls.append((battle.strategy, s.live_timeline, battle.max_searches))
        s.reserve_search(PRICE, 0)
        with s.device_call("tap"):
            pass
        first = stock.copy()
        stock["gold"] += 200
        s.observe("scout")
        if battle.strategy == "edrag_hybrid":
            command = dict(card="test")
            deploy = dict(strategy="timeline-1", completed=True, verified=True,
                          plan=[dict(select=None, command=command)],
                          actions=[dict(**command, status="confirmed", before_frame="a", after_frame="b")])
        elif battle.strategy == "event_line":
            with s.device_call("tap"):
                pass
            with s.device_call("event_line"):
                pass
            deploy = dict(strategy="event_line", completed=True, verified=True, minimum_zoom=True,
                          line=[list(p) for p in event_line.LINE], attempted_placements=1,
                          issued_placements=1, select_input=2, swipe_input=3, before_count=30,
                          deployed_units=30, after_count=0, point=[59, 653], duration_ms=4500,
                          before_frame="a", zoom_frame="b", selected_frame="c", after_frame="d",
                          evidence=list("abcd"))
        else:
            actions = [dict(unit_id=k, before_count=n, consumed=n, issued_placements=n, after_count=0,
                            before_frame="before", after_frame="after") for k, n in ROSTER]
            deploy = dict(completed=True, verified=True, deployed_units=17, issued_placements=17, actions=actions)
        after = s.observe("settled")
        metrics = dict(deployment=deploy, resources_before=first, resources_after=stock.copy(),
                       victory=False, stars=0, percentage=30, search_count=1, search_cost_gold=PRICE,
                       inventory_reconciled=True, returned_home=True, rounds_completed=1,
                       loot_gold=2000, battle_credited_gold=2000, overflow_gold=0)
        if offline.invalid:
            deploy["completed"] = False
        return TaskResult("battle", "succeeded", "verified", metrics=metrics, evidence=[after.screenshot_path])
    monkeypatch.setattr(combat, "run_battle", play)

    def execute(**kwargs):
        job = window.snapshot(live=True, **kwargs)
        dry = window.snapshot(live=False)
        assert job.snapshot == dry.snapshot
        check = dict(fingerprint="source", revision="revision",
                     model_requests=int(any(t.strategy == "edrag_hybrid" or t.games_mode not in ("", "read_only")
                                            for t in job.config.routine.tasks if t.enabled)))
        run = DesktopRun(job, check, offline.stop, lambda _: None, time.monotonic())
        return run.run(job.prepare(), None)

    offline.execute = execute
    return offline


def only(w, *kinds):
    for i, task in enumerate(w.plan.tasks):
        if task.enabled != (task.kind in kinds):
            w.checks[i].invoke()


def choose(w, key, value):
    field = w.controls[key]
    field.set(value)
    assert field.current() >= 0
    field.event_generate("<<ComboboxSelected>>")


@pytest.mark.parametrize("kinds", [("collect",), ("request",), ("train",), ("collect", "request")])
def test_r01_to_r04(window, device, kinds):
    only(window, *kinds)
    stats = device.execute()
    assert not stats.failures and device.maintenance == list(kinds) and not device.calls


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("invalid", [False, True])
def test_r05_r06_r07_r26_stop_even_zero_stars(window, device, count, invalid):
    w = window
    if count == 1:
        w.select("打一场")
    elif count == 2:
        w.controls["-"].invoke()
    else:
        w.select("晚间刷资源")
    device.invalid = invalid
    stats = device.execute()
    assert len(device.calls) == (1 if invalid else count)
    assert stats.battles_completed == (0 if invalid else count) and not stats.battles_won
    assert bool(stats.failures) == invalid
    assert device.maintenance == {1: ["collect", "request", "train"], 2: ["collect", "request"], 3: ["train"]}[count]


@pytest.mark.parametrize("condition,expected", [("full", 2), ("any", 0), ("dark", 0), ("target", 1)])
def test_r08_r09_r10(window, device, condition, expected):
    w = window
    only(w, "resources")
    w.controls["打满资源"].invoke()
    if condition == "any":
        choose(w, "停止条件", "任一满仓")
    if condition in ("dark", "target"):
        w.controls["金币"].invoke()
        w.controls["圣水"].invoke()
        if condition == "dark":
            w.controls["黑油"].invoke()
        else:
            w.controls["更多设置"].invoke()
            w.controls["金币库存"].insert(0, "10100")
    stats = device.execute()
    assert stats.goals_completed == 1 and stats.battles_completed == expected and not stats.failures


@pytest.mark.parametrize("target,expected", [(10200, 1), (10400, 2)])
def test_r11_distinct_budgets(window, device, target, expected):
    w = window
    only(w, "resources")
    for _ in range(2):
        w.controls["-"].invoke()
    w.row_action("复制")
    w.controls["打满资源"].invoke()
    w.controls["金币"].invoke()
    w.controls["圣水"].invoke()
    w.controls["更多设置"].invoke()
    w.controls["金币库存"].insert(0, str(target))
    stats = device.execute()
    assert stats.battles_completed == expected and stats.goals_completed == 2
    assert [r["searches"] for r in stats.provenance["desktop"]["steps"]] == [6, 5]


@pytest.mark.parametrize("count", [1, 3])
def test_r13_fixed_plan_is_explicit(window, device, count):
    only(window, "resources")
    if count == 1:
        for _ in range(2):
            window.controls["-"].invoke()
    choose(window, "进攻方式", "战前固定计划")
    stats = device.execute()
    assert stats.battles_completed == count and device.calls == [("edrag_hybrid", True, 2)] * count
    choose(window, "进攻方式", "雷龙清边")
    assert executor(window.selected, window.pref) == "hybrid_battle"


@pytest.mark.parametrize("changed", [False, True])
def test_r14_resume_from_verified_checkpoint(window, device, changed):
    w = window
    only(w, "collect", "resources")
    w.controls["打满资源"].invoke()
    choose(w, "停止条件", "任一满仓")
    w.controls["更多设置"].invoke()
    w.controls["达标后结束整轮"].invoke()
    w.controls["只做免费检查，库存不足也不搜敌"].invoke()
    w.names[0].invoke()
    w.controls["完成此项后暂停，重开后续办"].invoke()
    w.save()
    assert not device.execute().failures
    w.open(w.path)
    if changed:
        device.stock["gold"] += 1
    stats = device.execute(resume=True)
    assert bool(stats.failures) == changed
    assert device.maintenance == ["collect"] and not device.calls
    if not changed:
        assert stats.stop_reason == "goal_reached" and not w.pending()


@pytest.mark.parametrize("mode,count", [("只读任务板", 0), ("最多接一条", 1), ("连续接取至目标", 2)])
def test_r15_r17_r18(window, device, mode, count):
    only(window, "resources")
    window.controls["部落竞赛"].invoke()
    if count:
        choose(window, "竞赛方式", mode)
        with pytest.raises(ConfigError):
            device.execute()
    stats = device.execute(consent=True)
    assert not stats.failures and len(device.calls) == device.accepts == count, stats.stop_reason


@pytest.mark.parametrize("farm,invalid", [(False, False), (True, False), (True, True)])
def test_r24_r25_gift_child_receipts(window, device, farm, invalid):
    w = window
    w.select("活动赠兵一字划")
    if farm:
        choose(w, "执行方式", "限额连续补库")
        entry = w.controls["子轮上限"]
        entry.delete(0, "end")
        entry.insert(0, "3")
    device.invalid = invalid
    stats = device.execute()
    assert bool(stats.failures) == invalid
    assert device.calls == [("event_line", True, 1)] * (2 if farm and not invalid else 1)
    if farm and not invalid:
        assert stats.provenance["desktop"]["goals"][-1]["progress"]["completed"]
        previous, = stats.provenance["desktop"]["previous"]
        assert previous["run"] != stats.run_id and previous["gold"] == PRICE
        assert previous["net"]["gold"] == 200 and len(previous["events"]) == 64
        assert task_runtime.progress_totals([previous], 1, 1, 3, {"gold": 200}) == dict(
            battles=2, wins=1, stars=3, net={"gold": 400})


@pytest.mark.parametrize("kind", ["event", "event_reward", "ore_inventory"])
def test_r20_to_r23_incompatible_adapter_blocks_before_maintenance(window, device, kind):
    window.add(kind)
    with pytest.raises(ConfigError, match="整轮未启动"):
        device.execute()
    assert not device.calls and not device.maintenance


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_open_stock_goal_honors_desktop_battle_limit(window, device, cap):
    w = window
    only(w, "resources")
    w.controls["打满资源"].invoke()
    w.library.options = replace(w.library.options, max_runs=cap)
    w.summary()
    result = device.execute()
    assert len(device.calls) == min(2, cap)
    assert result.battles_completed == min(2, cap)
    assert result.goals_completed == int(cap >= 2)
    assert ("task_limit_reached" == result.stop_reason) == (cap == 1)
    assert result.provenance["desktop"]["battle_cap"] == cap
    assert f"最多搜敌 {2 * cap} 次" in w.cost["text"]


def test_preview_uses_actual_executor_and_free_budget(window, monkeypatch):
    w = window
    only(w, "resources")
    shown = []
    monkeypatch.setattr(w, "text_window", lambda title, text: shown.append(text))
    choose(w, "进攻方式", "战前固定计划")
    w.route.invoke()
    assert "战前固定计划" in shown[-1] and "雷龙清边" not in shown[-1]
    choose(w, "进攻方式", "单边投放")
    w.controls["打满资源"].invoke()
    w.controls["更多设置"].invoke()
    w.controls["只做免费检查，库存不足也不搜敌"].invoke()
    w.route.invoke()
    assert "最多搜敌 0 次" in shown[-1] and "最多 2 次搜敌" not in shown[-1]
    assert "DeepSeek 关闭" in shown[-1]


def test_target_count_above_round_cap_is_visible_before_start(window):
    w = window
    w.library.options = replace(w.library.options, max_runs=2)
    w.mode.set("实机执行")
    w.summary()
    assert w.primary["state"] == "disabled" and "整轮场数" in w.cost["text"]
    w.controls["-"].invoke()
    assert w.primary["state"] == "normal"
    assert w.snapshot(live=True).prepare().stop.max_runs == 2
