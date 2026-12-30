"""Windows Tk controls and immutable plans. No emulator, live input or network."""
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import tkinter as tk
from unittest.mock import Mock
import pytest

from autococ.config import load_config
from autococ.desktop import RunOptions, save_options, settings_path
from autococ.errors import ConfigError, FlowError
from autococ.plans import read_plan, save_library
from autococ.routine_config import GoalConfig, RoutineConfig, TaskSpec
from autococ.task_ledger import Allowance
from autococ.task_plans import Library, Preferences, defaults, enabled, packed, searches
from autococ.task_window import TaskWindow

ROOT = Path(__file__).resolve().parents[1]


def base(tmp_path):
    path = tmp_path / "base.toml"
    path.write_text(f'[adb]\nmanual_serial="127.0.0.1:16416"\n[mumu]\ninstall_dir="{tmp_path.as_posix()}"\ninstance_index=1\n'
                    '[stop]\nmax_runs=10\n[hybrid_ai]\nstrict_scout_names=true\nbattle_enabled=true\n'
                    'activity_enabled=true\n', "utf8")
    return load_config(path)


_TK = pytest.StashKey[tk.Tk]()


@pytest.fixture(scope="session")
def tk_host(request):
    # Importing this fixture into multiple modules creates separate fixture definitions.
    # Keep one interpreter per session and still give each test its own Toplevel.
    stash = request.config.stash
    if _TK not in stash:
        host = tk.Tk()
        host.withdraw()
        stash[_TK] = host
        request.session.addfinalizer(host.destroy)
    return stash[_TK]


@pytest.fixture
def window(tmp_path, monkeypatch, tk_host):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg = base(tmp_path)
    root = tk.Toplevel(tk_host)
    errors = []
    tk_host.report_callback_exception = lambda kind, exc, tb: errors.append(exc)
    app = TaskWindow(root, cfg.source_path)
    root.geometry("1024x640")
    root.update()
    try:
        yield app
    finally:
        if root.winfo_exists():
            root.destroy()
        assert not errors


def test_editor_operations_and_snapshot(window, monkeypatch):
    w = window
    w.controls["-"].invoke()
    assert "打 2 场" in w.route["text"] and w.badges[3]["text"] == "打 2 场" and w.count.get() == "2"
    w.checks[3].invoke()
    assert "0 次" in w.cost["text"] and [t.kind for t in enabled(w.plan)] == ["collect", "request"]
    w.checks[3].invoke()
    w.controls["打满资源"].invoke()
    assert w.selected.goal.full_resources == ("gold", "elixir")
    for name in ("金币", "圣水", "黑油"):
        w.controls[name].invoke()
    assert w.selected.goal.full_resources == ("dark_elixir",)
    w.controls["部落竞赛"].invoke()
    combo = w.controls["竞赛方式"]
    combo.set("连续接取至目标")
    combo.event_generate("<<ComboboxSelected>>")
    assert w.selected.games_mode == "continuous" and w.selected.personal_target is None
    with pytest.raises(ConfigError, match="同意"):
        w.snapshot(live=True).prepare()
    w.controls["指定场数"].invoke()
    assert w.count.get() == "2" and w.selected.games_mode == ""
    w.startup_btn.invoke()
    w.switches["game"].invoke()
    assert not w.pref.game and w.pref.emulator
    w.root.update()
    source, dest = w.grips[:2]
    source.event_generate("<ButtonPress-1>", x=5, y=5)
    source.event_generate("<ButtonRelease-1>", x=5, y=dest.winfo_rooty()-source.winfo_rooty()+5)
    assert w.plan.tasks[0].kind == "request"
    w.names[0].invoke()
    assert w.plan.tasks[0].enabled
    w.names[3].invoke()
    w.save()
    monkeypatch.setattr("tkinter.simpledialog.askstring", lambda *a, **k: "独立副本")
    w.save_as.invoke()
    w.controls["+"].invoke()
    assert w.library.plans["独立副本"][0].tasks[3].goal.battles == 2
    frozen = w.snapshot()
    w.controls["-"].invoke()
    assert frozen.config.routine.tasks[3].goal.battles == 3
    assert frozen.snapshot == packed(frozen.config.routine, frozen.pref)
    assert w.library.plans["日常方案"][0].tasks[3].goal.battles == 2


def test_control_paths_and_guarded_reopen(window):
    w = window
    w.controls["更多设置"].invoke()
    w.controls["本项时长"].delete(0, "end")
    assert w.primary["state"] == "disabled"
    w.controls["本项时长"].insert(0, "10.5")
    assert w.selected.max_duration_sec == 630
    w.row_action("复制")
    assert len({t.id for t in w.plan.tasks}) == 6
    w.controls["-"].invoke()
    assert w.plan.tasks[3].goal.battles == 3 and w.selected.goal.battles == 2
    w.mode.set("实机执行")
    w.save()
    w.open(w.path)
    assert w.mode.get() == "离线预演"
    w.library.path.unlink()
    w.open(w.path)
    assert w.library is None and w.primary["state"] == "disabled"


@pytest.mark.parametrize("idx", range(10))
def test_round_trip_baselines(tmp_path, monkeypatch, idx):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg = base(tmp_path)
    files = ("routine.example.toml", "docs/examples/hybrid-daily.toml",
             "docs/examples/clan-games-read-only.toml", "routine.event-line.toml",
             "routine.current-18-647-2.toml")
    p = defaults()[0].tasks[3]
    duplicate = RoutineConfig((p, replace(p, id="second", goal=GoalConfig(resource_targets={"gold": 7}),
                            max_duration_sec=1351)), max_gold=9000, max_searches=5, name="同类不同参数")
    plans = [*defaults()[1:5], *(read_plan(ROOT / f) for f in files), duplicate]
    plan = plans[idx]
    settings = settings_path(cfg.source_path)
    old = cfg.source_path.with_suffix(".plans.desktop.json")
    save_library(old, {plan.name: plan})
    save_options(settings, replace(RunOptions.from_config(cfg), routine=plan, dry_run=False))
    before = {p: p.read_bytes() for p in (old, settings, cfg.source_path)}
    library = Library(cfg)
    loaded, pref = library.plans[library.current]
    assert loaded == plan and not pref.emulator and library.options.dry_run
    library.save(loaded, pref)
    library.save(replace(plan, name="副本"), pref)
    library.save(replace(plan, name="改名"), pref, rename="副本")
    reopened = Library(cfg)
    assert reopened.plans[plan.name] == (plan, pref)
    assert reopened.plans["改名"] == (replace(plan, name="改名"), pref)
    assert "副本" not in reopened.plans and reopened.options.dry_run
    assert all(p.read_bytes() == raw for p, raw in before.items())


@pytest.mark.parametrize("fault", ["partial", "missing", "corrupt", "digest", "format"])
def test_fail_closed_on_storage_fault(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    lib = Library(base(tmp_path))
    lib.save(*lib.plans[lib.current])
    if fault == "partial":
        lib.marker.unlink()
    elif fault == "missing":
        lib.path.unlink()
    elif fault == "corrupt":
        lib.path.write_text("{", "utf8")
    else:
        payload = json.loads(lib.path.read_bytes())
        if fault == "format":
            payload["version"] = 9
        else:
            payload["plans"][lib.current]["settings"]["game"] = False
        lib.path.write_text(json.dumps(payload), "utf8")
    with pytest.raises((ConfigError, ValueError)):
        lib.check()


def test_conservative_model_holds(tmp_path, monkeypatch):
    from autococ import task_ledger
    cfg = base(tmp_path)
    ai = replace(cfg.hybrid_ai, max_requests=2, max_cost_cny=.10)
    with pytest.raises(FlowError):
        Allowance(tmp_path, "short", ai, Decimal(".049"))
    costs = Allowance(tmp_path, "first", ai, Decimal(".10"))
    assert [costs.reserve("test"), costs.reserve("retry")] == [1, 2]
    with pytest.raises(FlowError):
        costs.reserve("blocked")
    monkeypatch.setattr(task_ledger, "TOTAL", Decimal(".15"))
    again = Allowance(tmp_path, "second", ai, Decimal(1))
    assert again.reserve("third") == 3
    with pytest.raises(FlowError):
        Allowance(tmp_path, "new", ai, Decimal(10))
    (tmp_path / "00002.hold.json").unlink()
    with pytest.raises(FlowError, match="连续"):
        Allowance(tmp_path, "new", ai, Decimal(10))


@pytest.mark.parametrize("kind", ("collect", "request", "train"))
def test_zero_paid_actions_when_only_maintenance(window, kind):
    w = window
    for i, t in enumerate(w.plan.tasks):
        if t.enabled != (t.kind == kind):
            w.checks[i].invoke()
    assert searches(w.plan, w.pref) == 0
    assert [t.kind for t in enabled(w.snapshot(live=True).prepare().routine)] == [kind]


def test_combo_is_explicit_and_locked(window):
    w = window
    w.combo_plan()
    assert w.snapshot(live=True).prepare().routine.max_searches == 24
    w.controls["-"].invoke()
    with pytest.raises(ConfigError):
        w.snapshot(live=True)


def test_fold_preserves_fields_and_bad_input(window):
    w = window
    count = w.controls["战斗场数"]
    w.controls["更多设置"].invoke()
    assert w.controls["战斗场数"] is count
    seconds = w.controls["本项时长"]
    seconds.delete(0, "end")
    w.controls["更多设置"].invoke()
    assert w.primary["state"] == "disabled"
    w.controls["更多设置"].invoke()
    assert w.controls["本项时长"] is seconds
    seconds.insert(0, "9")
    assert w.selected.max_duration_sec == 540 and w.primary["state"] == "normal"


def test_edit_next_run_while_receiving_progress(window):
    from autococ.queue_lock import run_lock
    w = window
    w.controller.start_job = Mock()
    w.primary.invoke()
    assert w.busy
    w.names[3].invoke()
    w.controls["-"].invoke()
    w.event({"kind": "task_started", "task": "request"})
    assert w.controls["战斗场数"].get() == "2"
    assert w.job.config.routine.tasks[3].goal.battles == 3
    with run_lock():
        w.library.save(w.plan, w.pref)
    assert Library(w.library.base).plans[w.plan.name][0].tasks[3].goal.battles == 2


def test_control_enter_must_not_activate_focused_button(window):
    w = window
    w.controller.start_job = Mock()
    minus = w.controls["-"]
    minus.focus_force()
    w.root.update()
    minus.event_generate("<KeyPress-Return>")
    assert w.count.get() == "2" and not w.busy
    minus.event_generate("<Control-KeyPress-Return>")
    assert w.busy and w.controller.start_job.call_count == 1
    assert w.job.config.routine.tasks[3].goal.battles == 2
    assert w.job.config.runtime.dry_run


@pytest.mark.parametrize("reason,text", [
    ("army_recipe_inspected_and_returned_home", "军队"),
    ("no_collectibles", "可收取"),
    ("collected_resources", "入库"),
    ("storage_full", "已满"),
    ("daily task failed: first: Unconfirmed scout resource reading", "侦察"),
    ("daily task failed: first: No stable free chest successor", "免费宝箱"),
    ("daily task failed: gold storage tooltip/Home navigation could not be verified; detail left untouched",
     "金库"),
    ("daily task failed: first: 免费宝箱显示 11,900 黑油可能溢出，未点击继续，请复核", "未点击继续"),
])
def test_desktop_explains_observed_game_results(reason, text):
    from autococ.desktop import display_reason
    label = display_reason(reason)
    assert text in label and "daily task failed" not in label
    assert display_reason("unmapped_reason") == "unmapped_reason"


def test_chest_permission_is_only_for_this_start(window):
    def walk(widget):
        for child in widget.winfo_children():
            yield child
            yield from walk(child)
    assert not window.snapshot().free_overflow
    window.tools()
    window.root.update()
    next(w for w in walk(window.root) if isinstance(w, tk.Checkbutton) and "黑油奖励" in w["text"]).invoke()
    next(w for w in walk(window.root) if isinstance(w, tk.Button) and w["text"] == "应用到草稿").invoke()
    assert window.snapshot().free_overflow
    window.controller = Mock(running=False)
    window.start()
    assert window.job.free_overflow and not window.snapshot().free_overflow
    assert "free_overflow" not in window.job.snapshot


@pytest.mark.parametrize("change,shown", [
    ({}, True), ({"returned_home": False}, False), ({"strategy": "single_edge"}, False),
    ({"deployment_error": "Timer expired"}, False), ({"deployment": {"issued_placements": 1}}, False),
])
def test_limited_gift_report_explains_missing_card_only_before_attempt(change, shown):
    from autococ.desktop import report_text

    reason = "search_limit_reached_without_target"
    metrics = dict(strategy="event_line", deployment_error="No independent siege boundary", returned_home=True,
                   deployment=dict(issued_placements=0, attempted_placements=0, offensive_actions=0))
    metrics.update(change)
    task = dict(task="gift", status="limited", reason=reason, metrics=metrics)
    report = report_text(dict(mode="live", task_results=[task], stop_reason=reason))
    assert ("未确认独立赠兵卡" in report) is shown
    assert ("未找到符合条件的对手" in report) is not shown


def test_read_only_calendar_and_single_paint_per_poll(window, monkeypatch):
    from autococ.task_editor import title
    assert title(TaskSpec("read", "clan_games", games_mode="read_only")) == "只读部落竞赛"
    app = window
    app.job = app.snapshot()
    app.showing_progress = app.busy = True
    paint = Mock()
    monkeypatch.setattr(app, "progress_view", paint)
    for i in range(10):
        app.controller.events.put({"kind": "startup", "text": str(i)})
    app.poll()
    assert app.progress_note == "9" and app.route["text"] == "9"
    paint.assert_called_once()


def test_close_drains_final_message_after_thread_has_exited(window):
    w = window
    w.controller.start_job = Mock()
    w.start()
    assert w.busy and not w.controller.running
    w.close()
    w.poll()
    assert w.root.winfo_exists() and w.closing
    w.showing_progress = False
    w.controller.events.put(dict(kind="finished", summary=dict(
        stop_reason="cancelled", mode="dry-run", failures=0, cancelled=True, battles_completed=0,
        battles_won=0, provenance={}, task_results=[]), report=Path("final.json")))
    w.poll()
    assert w.report == Path("final.json") and not w.root.winfo_exists()


@pytest.mark.parametrize(("current", "goal", "text"), [
    ({"gold": 32_000_000, "elixir": 33_000_000, "gems": 99},
     {"gold": 32_000_000, "elixir": 33_000_000}, "金币 32,000,000 / 32,000,000   圣水 33,000,000 / 33,000,000"),
    ({"dark_elixir": 0}, {"dark_elixir": 530_000}, "黑油 0 / 530,000"),
    ({}, {"elixir": 9}, "圣水 — / 9"),
    (8, 10, "8 / 10"),
])
def test_progress_labels_use_readable_inventory_and_counts(window, current, goal, text):
    w = window
    w.controller.start_job = Mock()
    w.primary.invoke()
    w.event(dict(kind="battle_progress", phase="检查目标", battles_completed=0, battles_won=0,
                 goal_current=current, goal_target=goal))
    assert w.progress_note == w.route["text"] == "检查目标   " + text
    assert "gems" not in w.progress_note and "{" not in w.progress_note
