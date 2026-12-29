"""Queue entry points with withdrawn Tk windows, fake devices and no model calls."""
from dataclasses import replace
import json
import logging
from pathlib import Path
from threading import Event
import socket
import tkinter as tk
from tkinter import ttk
from unittest.mock import Mock

import pytest

from autococ import cli, desktop, gui, single_round
from autococ.config import load_config
from autococ.errors import ConfigError
from autococ.plans import GAMES_MODES, HYBRID, HYBRID_LABEL, load_library, preview, read_plan, save_library
from autococ.reporting import RunStats, TaskResult
from autococ.routine_config import GoalConfig, RoutineConfig, TaskSpec, routine_from_dict, routine_to_dict

EXAMPLE = Path(__file__).parents[1] / "docs/examples/hybrid-daily.toml"


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected device or network access")

    monkeypatch.setattr(cli, "DeviceManager", forbidden)
    monkeypatch.setattr(desktop, "DeviceManager", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(cli, "setup_logging", lambda *args: logging.getLogger("test.hybrid_ui"))
    path = tmp_path / "config.toml"
    path.write_text(f'[runtime]\nreport_dir = "{tmp_path.as_posix()}"\n', encoding="utf8")
    return path


def run(path, *args):
    return cli.main(["run", "--config", str(path), *map(str, args)])


def test_example_cli_and_desktop_dry_run(config, capsys):
    assert run(config, "--routine", EXAMPLE, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "只读任务板" in out and HYBRID_LABEL in out and "3,600 金币" in out
    assert "战前选边未授权" in out and "20 次 / 1 元" in out
    report = json.loads(next(config.parent.glob("run-*.json")).read_text("utf8"))
    assert report["simulated"] == 4 and report["battles_completed"] == 0
    options = replace(desktop.RunOptions.from_config(load_config(config)), routine=read_plan(EXAMPLE))
    controller = desktop.DesktopController()
    controller.start(config, options)
    controller.thread.join(timeout=20)
    assert not controller.running
    events = list(controller.events.queue)
    assert not any(e["kind"] in ("error", "connecting") for e in events)
    summary = events[-1]["summary"]
    assert summary["simulated"] == 4 and summary["mode"] == "dry-run"
    assert summary["provenance"]["plan"] == report["provenance"]["plan"]


@pytest.mark.parametrize("mode", ["read_only", "current", "accept_one", "continuous"])
def test_cli_overrides_round_trip(config, capsys, mode):
    path = config.with_name("saved.json")
    config.write_text(config.read_text("utf8") + """
[hybrid_ai]
activity_enabled = true
battle_enabled = true
max_requests = 7
max_cost_cny = 0.25
api_key_env = "TEST_HYBRID_KEY"
""", encoding="utf8")
    options = ("--routine", EXAMPLE, "--dry-run", "--games-mode", mode, "--personal-target", "975",
               "--max-challenges", "2" if mode == "continuous" else "1", "--max-stalled-battles", "3",
               "--strategy", HYBRID, "--save-routine", path)
    assert run(config, *options) == 0
    text = capsys.readouterr().out
    assert GAMES_MODES[mode] in text and "个人目标 975 分" in text
    assert "7 次 / 0.25 元" in text and "TEST_HYBRID_KEY" not in text
    assert ("绑定本期部落" in text) == (mode in ("accept_one", "continuous"))
    assert "hybrid_ai" not in path.read_text("utf8")
    games = read_plan(path).tasks[2]
    assert games.personal_target == 975 and games.goal.target is None
    assert games.max_stalled_battles == 3 and games.games_mode == mode
    assert (games.strategy == HYBRID) == (mode != "read_only")
    assert run(config, "--routine", path, "--dry-run") == 0
    assert run(config, *options) == 1  # Never replace a previous export.


def test_bad_overrides_and_unauthorized_live_are_rejected(config):
    assert run(config, "--dry-run", "--strategy", HYBRID) == 1
    assert run(config, "--dry-run", "--routine", EXAMPLE, "--personal-target", "0") == 1
    assert run(config, "--routine", EXAMPLE) == 1
    assert run(config, "--routine", EXAMPLE, "--games-mode", "accept_one", "--strategy", "two_edge") == 1
    with pytest.raises(ConfigError):
        desktop.DesktopController().start(config, replace(desktop.RunOptions.from_config(load_config(config)),
                                                           routine=read_plan(EXAMPLE), dry_run=False))


def test_old_and_new_games_are_distinct_and_strict(tmp_path):
    old = routine_from_dict({"tasks": [{"id": "legacy", "kind": "clan_games",
                                       "goal": {"adapter_path": "legacy.toml", "target": 5}}]})
    new = replace(old.tasks[0], id="new", goal=GoalConfig(target=5), games_mode="continuous",
                  personal_target=1234, max_challenges=4, max_stalled_battles=3)
    plan = RoutineConfig((new,), name="竞赛", max_searches=3, max_gold=5400)
    path = tmp_path / "library.json"
    save_library(path, {old.name: old, plan.name: plan})
    assert list(load_library(path).values()) == [old, plan]
    assert "旧版适配器" in preview(old) and "个人目标" not in preview(old)
    text = preview(plan)
    assert "1,234 分" in text and "单条挑战目标 5" in text and "5,400 金币" in text
    assert "最多搜敌 0 次" in preview(replace(plan, tasks=(replace(new, games_mode="read_only"),)))
    for key, value in (("games_mode", "auto"), ("personal_target", True), ("max_stalled_battles", 0),
                       ("max_challenges", 1.5), ("activity_enabled", True)):
        raw = routine_to_dict(plan)
        raw["tasks"][0][key] = value
        with pytest.raises(ConfigError):
            routine_from_dict(raw)


@pytest.fixture(scope="module")
def interpreter():
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


@pytest.fixture
def app(interpreter, config, monkeypatch):
    root = tk.Toplevel(interpreter)
    root.withdraw()
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *args, **kwargs: pytest.fail(str(args)))
    controller = Mock(running=False)
    try:
        yield gui.AutoCOCApp(root, config, controller=controller)
    finally:
        root.destroy()


def choose(parent, label):
    for child in parent.winfo_children():
        if isinstance(child, ttk.Combobox) and label in child.cget("values"):
            child.set(label)
            child.event_generate("<<ComboboxSelected>>")
            return True
        if choose(child, label):
            return True
    return False


def test_gui_new_row_switch_save_preview_and_stop(app, monkeypatch):
    app.change_rows("clan_games")
    key = app.selected_task.get()
    assert app.task_fields[key]["games_mode"].get() == "read_only"
    assert choose(app.task_config, GAMES_MODES["continuous"])
    assert choose(app.task_config, HYBRID_LABEL)
    fields = app.task_fields[key]
    fields["target"].set("9")
    fields["personal_target"].set("1875")
    fields["max_challenges"].set("3")
    fields["max_stalled_battles"].set("4")
    app._open_task_config("resources")
    assert choose(app.task_config, HYBRID_LABEL)
    app._save()
    saved = app._options().routine
    app._load()
    assert app._options().routine == saved
    assert app.mode.get() == "离线预演"
    show = Mock()
    monkeypatch.setattr(gui.messagebox, "showinfo", show)
    app.show_plan()
    assert "个人目标 1,875 分" in show.call_args.args[1] and "未授权" in show.call_args.args[1]
    app.start()
    options = app.controller.start.call_args.args[1]
    tasks = {t.id: t for t in options.routine.tasks}
    assert tasks["resources"].strategy == tasks[key].strategy == HYBRID
    assert tasks[key].goal.target == 9 and tasks[key].personal_target == 1875
    assert tasks[key].max_challenges == 3 and tasks[key].max_stalled_battles == 4
    assert tasks["clan_games"].games_mode == ""
    app.stop()
    app.controller.stop.assert_called_once_with()


def test_cli_and_desktop_route_to_guarded_runner_and_stop(config, monkeypatch, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-placeholder")
    config.write_text(config.read_text("utf8") + f"""
[adb]
manual_serial = "127.0.0.1:16416"
[mumu]
install_dir = "{config.parent.as_posix()}"
instance_index = 1
[hybrid_ai]
battle_enabled = true
activity_enabled = true
""", encoding="utf8")
    fake = Mock()
    fake.return_value.connect.return_value.serial = "offline"
    monkeypatch.setattr(cli, "DeviceManager", fake)
    monkeypatch.setattr(desktop, "DeviceManager", fake)
    ready = Event()
    calls = []

    def fake_run(self, routine):
        calls.append((self.config, self.stop_event))
        if self.stop_event is None:
            raise KeyboardInterrupt
        ready.set()
        assert self.stop_event.wait(5)
        return RunStats(profile="daily", mode="live", stop_reason="interrupted by user")

    monkeypatch.setattr(single_round.SingleRunner, "run_routine", fake_run)
    assert run(config, "--routine", EXAMPLE, "--games-mode", "continuous", "--strategy", HYBRID) == 130
    assert "绑定本期部落" in capsys.readouterr().out
    controller = desktop.DesktopController()
    options = replace(desktop.RunOptions.from_config(load_config(config)), routine=read_plan(EXAMPLE), dry_run=False)
    controller.start(config, options)
    assert ready.wait(5)
    controller.stop()
    controller.thread.join(5)
    assert not controller.running and calls[1][1] is controller.stop_event and controller.stop_event.is_set()
    assert calls[0][0].routine.tasks[2].games_mode == "continuous"
    assert calls[0][0].routine.tasks[2].strategy == HYBRID
    assert calls[1][0].routine.tasks[2].games_mode == "read_only"
    for cfg, _ in calls:
        assert cfg.routine.tasks[3].strategy == HYBRID
        assert Path(cfg.routine.tasks[3].strategy_file).name == "single_edge.toml"
        assert cfg.hybrid_ai.battle_enabled and cfg.hybrid_ai.activity_enabled


def test_report_shows_actual_score_and_card_separately(capsys):
    metrics = dict(receipt_kind="clan_games", personal_score=400, personal_target=1000,
                   challenges_completed=0, candidates={"C1": dict(objective="loot_gold", target=100000, points=50)})
    stats = RunStats(profile="daily", mode="live")
    stats.record_task(TaskResult("games", "succeeded", "board_read", evidence=[Path("test.png")], metrics=metrics))
    assert cli._print_run(stats) == 0
    for text in (capsys.readouterr().out, desktop.report_text(desktop.summarize_run(stats))):
        assert "个人积分 400" in text and "还差 600 分" in text and "C1 掠夺金币 100000（50 分）" in text


def test_standalone_read_only_example_has_no_funded_search_or_ambiguous_budget():
    plan = read_plan(EXAMPLE.with_name("clan-games-read-only.toml"))
    assert len(plan.tasks) == 1 and plan.tasks[0].games_mode == "read_only"
    text = preview(plan, max_runs=10)
    assert "最多搜敌 0 次" in text and "搜敌预算" not in text


def test_observed_task_reports_separate_counters_and_win_requirement():
    from autococ.plans import games_receipt
    actual = games_receipt(dict(receipt_kind="clan_games", personal_score=1600, personal_cap=9000,
                                observed_task=dict(objective="win_streak", progress=0, target=5,
                                                   points=800, countdown=1800)))
    assert "个人积分 1600 / 9000" in actual and "联机连胜 0/5（800 分）" in actual
    assert "剩余 30 分钟" in actual and "已保留原任务" in actual


def test_imported_plan_preserves_seconds_and_legacy_target(app):
    plan = read_plan(EXAMPLE)
    old = TaskSpec("old", "clan_games", enabled=False, max_duration_sec=371,
                   goal=GoalConfig(target=7, building_type="air_defense", adapter_path="old.toml"))
    plan = replace(plan, max_duration_sec=1501, tasks=(*plan.tasks, old))
    app.switch_plan(plan)
    app._save()
    app._load()
    assert app._options().routine == plan
