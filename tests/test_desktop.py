from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

from autococ.config import load_config
from autococ.desktop import (DesktopController, RunOptions, desktop_config, load_options,
                             report_history, report_text, save_options)
from autococ.errors import ConfigError
from autococ.objectives import GoalProgress
from autococ.reporting import RunStats
from autococ.routine_config import GoalConfig, ResourceFilter, RoutineConfig, TaskSpec


class DesktopTests(unittest.TestCase):
    def test_event_check_preflight_is_explicit_and_uses_single_worker_slot(self):
        controller = DesktopController()
        adapter = Path(__file__).resolve().parents[1] / "assets/catalogs/rift_event_18_647_2.adapter.toml"
        with patch.object(controller, "_run_event_check") as worker:
            controller.start_event_check(self.path, self.options, str(adapter))
            controller.thread.join(3)
        worker.assert_called_once()
        self.assertEqual(worker.call_args.args[1], adapter)
        self.assertFalse(worker.call_args.args[0].runtime.dry_run)
        with self.assertRaises(ConfigError):
            controller.start_event_check(self.path, self.options, "")
        controller.thread = SimpleNamespace(is_alive=lambda: True)
        with self.assertRaises(RuntimeError):
            controller.start_event_check(self.path, self.options, str(adapter))

    def test_event_check_normal_and_stop_keep_navigation_only_receipts(self):
        from autococ.scene import SceneSnapshot
        from autococ.errors import FlowError, StopRequested
        from autococ.flow import verify_home as production_verify_home
        from autococ.reporting import TaskResult
        adapter = Path(__file__).resolve().parents[1] / "assets/catalogs/rift_event_18_647_2.adapter.toml"
        config = desktop_config(self.path, self.options)
        template = config.vision.template_dir / "daily_event_calendar_18_647_2.png"
        template.parent.mkdir(parents=True, exist_ok=True)
        template.write_bytes(b"mock template bytes")

        def run_case(*, interrupted=False, changed_gems=False, unknown=False, repeated_home=False,
                     inactive_reason=None, client_version="18.647.2", startup_scene=None):
            controller = DesktopController()
            session = SimpleNamespace(action_count=2, client_version=client_version, client_version_code=186472,
                                      deadline=time.monotonic() + 600, task_deadline=time.monotonic() + 600)
            session.begin_task = Mock()
            session.check_deadline = Mock()
            session.close = Mock()
            serial = 0
            def shot(gems=231):
                nonlocal serial
                serial += 1
                path = session.directory / "frames" / f"{serial:05d}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"frame-{serial}".encode())
                return SceneSnapshot("village", .99, path, {"village_type": "home",
                    "buttons": [{"name": "attack"}, {"name": "shop"}],
                    "observed_at_monotonic": time.monotonic() + serial / 10,
                    "resources": {"gold": 100, "elixir": 200, "dark_elixir": 3, "gems": gems}})
            def connect(_config, _adb, _serial, directory, **_kwargs):
                session.directory = directory
                (directory / "events.jsonl").write_text("", encoding="utf-8")
                return session
            home_calls = []
            home_frames = []
            def home(_session):
                home_calls.append(True)
                captured = shot(232 if changed_gems and len(home_calls) > 1 else 231)
                home_frames.append(captured)
                return captured
            def observe(_label):
                if startup_scene == "stopped" and _label == "launch-home-check":
                    raise StopRequested("interrupted by user")
                if startup_scene in {"disconnected", "account_in_use"} and _label == "launch-home-check":
                    captured = shot()
                    return SceneSnapshot(startup_scene, .99, captured.screenshot_path, captured.observations)
                return home_frames[-1] if repeated_home else shot(232 if changed_gems else 231)
            session.observe = Mock(side_effect=observe)
            progress = (GoalProgress(False, reason=inactive_reason, available=False) if inactive_reason else
                        GoalProgress(False, 13925, 16000, "in_progress"))
            reader = Mock(side_effect=(StopRequested("interrupted by user") if interrupted else
                                       FlowError("account_in_use") if unknown else None),
                          return_value=progress)
            startup = TaskResult("launch", "succeeded", "home", evidence=[self.path])
            recovery = TaskResult("recover", "failed" if startup_scene == "account_in_use" else "succeeded",
                                  "account_in_use" if startup_scene == "account_in_use" else "single_retry_and_village_verified",
                                  evidence=[self.path], metrics={"retry_actions": 0 if startup_scene == "account_in_use" else 1})
            verify_patch = (patch("autococ.flow.verify_home", wraps=production_verify_home) if startup_scene
                            else patch("autococ.flow.verify_home", return_value=startup))
            with (patch("autococ.desktop.DeviceManager") as manager,
                  patch("autococ.session.GameSession.connect", side_effect=connect),
                  patch("autococ.flow.return_to_village", side_effect=home),
                  patch("autococ.flow.recover_connection", return_value=recovery) as recover,
                  verify_patch as verify,
                  patch("autococ.objectives.read_progress", reader)):
                manager.return_value.connect.return_value.serial = "mock"
                controller._run_event_check(config, adapter)
                if client_version != "18.647.2":
                    verify.assert_not_called()
                if startup_scene in {"disconnected", "account_in_use"}:
                    recover.assert_called_once()
            started = controller.events.get_nowait()
            finished = controller.events.get_nowait()
            result = finished["result"]
            self.assertEqual(started["kind"], "event_check_started")
            self.assertEqual(finished["kind"], "event_check_finished")
            self.assertEqual(json.loads((Path(finished["output"]) / "summary.json").read_text(encoding="utf-8")), result)
            self.assertEqual(result["battle_inputs"], 0)
            self.assertEqual(result["claim_inputs"], 0)
            self.assertEqual(result["army_edit_inputs"], 0)
            self.assertFalse(result["formal_acceptance"])
            return result, len(home_calls), reader.call_count, session

        success, homes, calls, session = run_case()
        self.assertEqual((success["status"], success["returned_home"], homes, calls),
                         ("completed", True, 2, 1))
        self.assertEqual(len(success["home_after"]), 2)
        self.assertEqual((success["client_version_code"], success["device_serial"], success["game_package"]),
                         (186472, "mock", config.game.package_name))
        self.assertEqual(success["baseline_resolution"], list(config.game.baseline_resolution))
        self.assertEqual(success["effective_config_overrides"]["adb.manual_serial"], config.adb.manual_serial)
        self.assertEqual(success["effective_config_overrides"]["device.serial"], "mock")
        self.assertEqual(success["effective_config_overrides"]["client.version"], "18.647.2")
        session.close.assert_called_once()
        stopped, homes, calls, _ = run_case(interrupted=True)
        self.assertEqual((stopped["status"], stopped["returned_home"], homes, calls),
                         ("cancelled", False, 1, 1))
        changed, homes, calls, _ = run_case(changed_gems=True)
        self.assertEqual((changed["status"], changed["returned_home"], homes, calls),
                         ("failed", False, 2, 1))
        uncertain, homes, calls, _ = run_case(unknown=True)
        self.assertEqual((uncertain["status"], uncertain["returned_home"], homes, calls),
                         ("failed", False, 1, 1))
        repeated, homes, calls, _ = run_case(repeated_home=True)
        self.assertEqual((repeated["status"], repeated["returned_home"], homes, calls),
                         ("failed", False, 2, 1))
        idle, homes, calls, _ = run_case(startup_scene="disconnected")
        self.assertEqual((idle["status"], idle["startup"]["metrics"]["retry_actions"], homes, calls),
                         ("completed", 1, 2, 1))
        occupied, homes, calls, _ = run_case(startup_scene="account_in_use")
        self.assertEqual((occupied["status"], homes, calls), ("failed", 0, 0))
        stopped, homes, calls, _ = run_case(startup_scene="stopped")
        self.assertEqual((stopped["status"], homes, calls), ("cancelled", 0, 0))
        wrong_version, homes, calls, _ = run_case(client_version="0.0")
        self.assertEqual((wrong_version["status"], homes, calls), ("failed", 0, 0))
        self.assertIn("version", wrong_version["reason"])
        inactive, homes, calls, _ = run_case(inactive_reason="event_inactive")
        self.assertEqual((inactive["status"], inactive["reason"], homes, calls),
                         ("skipped", "event_inactive", 2, 1))
        other, homes, calls, _ = run_case(inactive_reason="unverified")
        self.assertEqual((other["status"], other["reason"], homes, calls),
                         ("failed", "unverified", 2, 1))

    def test_picker_uses_same_worker_slot_and_passes_stop_callback(self):
        controller = DesktopController()
        output = self.root / "picker-run"
        captured = {}
        def fake_collect(config_path, path, *, max_troop_pages, limit_sec, stop):
            captured.update({"config": config_path, "output": path, "pages": max_troop_pages,
                             "limit": limit_sec, "stop": stop})
            return {"status": "completed"}
        with patch("autococ.picker_collection.collect_picker", side_effect=fake_collect):
            controller.start_picker(self.path, output, max_troop_pages=3, limit_sec=150)
            controller.thread.join(3)
        self.assertEqual(captured["output"], output)
        self.assertEqual((captured["pages"], captured["limit"]), (3, 150))
        self.assertFalse(captured["stop"]())
        controller.stop()
        self.assertTrue(captured["stop"]())
        self.assertEqual(controller.events.get_nowait()["kind"], "picker_started")
        self.assertEqual(controller.events.get_nowait()["kind"], "picker_finished")

    def test_picker_rejects_existing_or_inside_project_output_before_worker(self):
        controller = DesktopController()
        existing = self.root / "picker-existing"
        existing.mkdir()
        with self.assertRaises(ValueError):
            controller.start_picker(self.path, existing)
        self.assertFalse(controller.running)
        inside_project = Path(__file__).resolve().parents[1] / "picker-not-created"
        with self.assertRaises(ValueError):
            controller.start_picker(self.path, inside_project)
        self.assertFalse(controller.running)

    def test_report_keeps_plan_input_consumption_and_battle_separate(self):
        text = report_text({"mode": "live", "task_results": [{"task": "battle", "status": "failed",
            "metrics": {"vision_agent": {"plan_ready": True, "input_sent": True,
                "consumption_verified": False, "burst_elapsed_sec": .8, "burst_limit_sec": 2},
                "returned_home": True, "rounds_completed": 1}}]})
        self.assertIn("计划就绪：已确认", text)
        self.assertIn("消费已核验：未确认", text)
        self.assertIn("战斗完成：已确认", text)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        home = patch.object(Path, "home", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)
        self.path = self.root / "config.toml"
        self.path.write_text("", encoding="utf-8")
        self.config = load_config(self.path)
        self.options = RunOptions.from_config(self.config)

    def test_options_reject_invalid_tasks_limits_and_modes(self):
        for changes in ({"tasks": ()}, {"tasks": ("battle",)}, {"tasks": ("launch", "launch")},
                        {"tasks": ("launch", "settle")}, {"max_runs": 0}, {"max_duration_sec": True},
                        {"min_expected_resources": -1}, {"max_searches": 0}, {"dry_run": "false"}):
            with self.subTest(changes=changes), self.assertRaises(ConfigError):
                replace(self.options, **changes).validate()

    def test_gui_overrides_preserve_config_and_anchor_output_paths(self):
        before = self.path.read_bytes()
        config = desktop_config(self.path, replace(self.options, tasks=("launch", "battle"), max_runs=2))
        self.assertTrue(config.runtime.dry_run)
        self.assertEqual(config.runtime.report_dir, self.root / "reports")
        self.assertEqual(config.vision.template_dir, self.root / "assets" / "templates")
        self.assertEqual(config.profiles["desktop"].enabled_tasks, ("launch", "battle"))
        self.assertEqual(config.stop.max_runs, 2)
        self.assertTrue(config.reporting.write_markdown)
        self.assertEqual(self.path.read_bytes(), before)

    def test_saved_options_round_trip_but_never_restore_live_mode(self):
        path = self.root / "desktop.json"
        options = replace(self.options, dry_run=False, max_runs=7, serial="127.0.0.1:1234")
        save_options(path, options)
        loaded = load_options(path, self.config)
        self.assertEqual(replace(loaded, routine=None), replace(options, dry_run=True))
        self.assertIsNotNone(loaded.routine)
        self.assertEqual(next(task for task in loaded.routine.tasks if task.id == "resources").max_battles, 7)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["dry_run"] = False
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertTrue(load_options(path, self.config).dry_run)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_routine_settings_round_trip_keeps_order_and_independent_goals(self):
        routine = RoutineConfig((
            TaskSpec("event", "event", goal=GoalConfig(adapter_path="events/current.toml", target=30),
                     resource_filter=ResourceFilter(enabled=False)),
            TaskSpec("resources", "resources", strategy="edrag_line",
                     resource_filter=ResourceFilter(min_gold=600000, min_total=None),
                     goal=GoalConfig(resource_targets={"gold": 24000000})),
            TaskSpec("clan_games", "clan_games", goal=GoalConfig(building_type="spell_factory", target=4))),
            maintenance_interval_sec=600)
        options = replace(self.options, routine=routine, dry_run=False)
        path = self.root / "desktop.json"
        save_options(path, options)
        loaded = load_options(path, self.config)
        self.assertEqual(loaded.routine, routine)
        self.assertTrue(loaded.dry_run)
        self.assertEqual(desktop_config(self.path, loaded).routine, routine)

    def test_routine_worker_uses_routine_entrypoint(self):
        routine = RoutineConfig((TaskSpec("resources", "resources"),))
        controller = DesktopController()
        stats = RunStats(profile="routine", mode="dry-run", stop_reason="completed")
        with patch("autococ.desktop.FlowRunner") as runner:
            runner.return_value.run_routine.return_value = stats
            controller.start(self.path, replace(self.options, routine=routine))
            controller.thread.join(3)
            runner.return_value.run_routine.assert_called_once_with(routine)
            runner.return_value.run_profile.assert_not_called()

    def test_multi_goal_dry_run_reports_order_without_contacting_device(self):
        routine = RoutineConfig((TaskSpec("collect", "collect"), TaskSpec("resources", "resources"),
                                 TaskSpec("event", "event"), TaskSpec("clan_games", "clan_games")))
        controller = DesktopController()
        with patch("autococ.desktop.DeviceManager") as device:
            controller.start(self.path, replace(self.options, routine=routine))
            controller.thread.join(5)
            device.assert_not_called()
        events = []
        while not controller.events.empty():
            events.append(controller.events.get_nowait())
        finished = next(event for event in events if event["kind"] == "finished")
        self.assertEqual([result["task"] for result in finished["summary"]["task_results"]],
                         ["collect", "resources", "event", "clan_games"])
        self.assertEqual(finished["summary"]["simulated"], 4)
        self.assertEqual(finished["summary"]["battles_completed"], 0)

    def test_missing_routine_file_fails_before_worker_or_device_connection(self):
        routine = RoutineConfig((TaskSpec("resources", "resources", strategy_file="missing.toml"),))
        controller = DesktopController()
        with patch("autococ.desktop.DeviceManager") as device, self.assertRaises(ConfigError):
            controller.start(self.path, replace(self.options, routine=routine, dry_run=False))
        self.assertIsNone(controller.thread)
        device.assert_not_called()

    def test_empty_selection_fails_before_live_connection(self):
        routine = RoutineConfig((TaskSpec("resources", "resources", enabled=False),))
        controller = DesktopController()
        with patch("autococ.desktop.DeviceManager") as device, self.assertRaises(ConfigError):
            controller.start(self.path, replace(self.options, routine=routine, dry_run=False))
        self.assertIsNone(controller.thread)
        device.assert_not_called()

    def test_relative_strategy_file_uses_selected_config_directory(self):
        (self.root / "battle.toml").write_text(
            'id = "single_edge"\nlabel = "单边"\narmy_mode = "captured"\n'
            '[[steps]]\naction = "deploy_troop"\nunit_id = "*"\ncount = "all"\nedge = "first"\n',
            encoding="utf-8")
        routine = RoutineConfig((TaskSpec("resources", "resources", strategy_file="battle.toml"),))
        controller = DesktopController()
        with patch("autococ.desktop.DeviceManager") as device:
            controller.start(self.path, replace(self.options, routine=routine))
            controller.thread.join(5)
            device.assert_not_called()
        self.assertFalse(controller.running)
        reports, errors = report_history(self.root / "reports")
        self.assertEqual(errors, [])
        self.assertEqual(reports[0][1]["simulated"], 1)

    def test_two_edge_desktop_configuration_and_saved_selection(self):
        options = replace(self.options, strategy="two_edge", tasks=("launch", "battle"))
        self.assertEqual(desktop_config(self.path, options).battle.strategy, "two_edge")
        path = self.root / "desktop.json"
        save_options(path, options)
        self.assertEqual(load_options(path, self.config).strategy, "two_edge")
        resource = next(task for task in load_options(path, self.config).routine.tasks if task.kind == "resources")
        self.assertFalse(resource.resource_filter.enabled)

    def test_malformed_settings_do_not_silently_enable_defaults(self):
        path = self.root / "desktop.json"
        for text in ("{", "[]", '{"tasks": ["launch"]}'):
            path.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(ConfigError):
                load_options(path, self.config)

    def test_dry_run_worker_never_constructs_device_or_session(self):
        controller = DesktopController()
        with patch("autococ.desktop.DeviceManager") as manager, patch("autococ.flow.GameSession.connect") as connect:
            controller.start(self.path, self.options)
            controller.thread.join(5)
            self.assertFalse(controller.running)
            manager.assert_not_called()
            connect.assert_not_called()
        events = []
        while not controller.events.empty():
            events.append(controller.events.get_nowait())
        final = next(e for e in events if e["kind"] == "finished")
        self.assertEqual(final["summary"]["mode"], "dry-run")
        self.assertEqual(final["summary"]["successes"], 0)
        self.assertEqual(final["summary"]["simulated"], len(self.options.tasks))
        self.assertTrue(final["report"].is_file())
        reports, errors = report_history(self.root / "reports")
        self.assertEqual((len(reports), errors), (1, []))

    def test_double_start_rejected_and_stop_reaches_worker(self):
        controller = DesktopController()
        entered = Event()

        def run(profile):
            entered.set()
            controller.stop_event.wait(3)
            return RunStats(profile=profile, mode="dry-run", stop_reason="interrupted by user")

        with patch("autococ.desktop.FlowRunner") as runner:
            runner.return_value.run_profile.side_effect = run
            controller.start(self.path, self.options)
            self.assertTrue(entered.wait(2))
            with self.assertRaises(RuntimeError):
                controller.start(self.path, self.options)
            controller.stop()
            controller.thread.join(3)
            self.assertIs(runner.call_args.kwargs["stop_event"], controller.stop_event)
        self.assertFalse(controller.running)

    def test_connection_failure_is_reported_instead_of_hanging_ui(self):
        controller = DesktopController()
        with patch("autococ.desktop.DeviceManager") as manager:
            manager.return_value.connect.side_effect = OSError("test device unavailable")
            controller.start(self.path, replace(self.options, dry_run=False))
            controller.thread.join(3)
        self.assertFalse(controller.running)
        reports, _ = report_history(self.root / "reports")
        self.assertEqual(reports[0][1]["failures"], 1)
        self.assertIn("test device unavailable", reports[0][1]["stop_reason"])

    def test_cancelled_connection_is_not_reported_as_failure(self):
        from autococ.errors import StopRequested
        controller = DesktopController()
        with patch("autococ.desktop.DeviceManager") as manager, patch("autococ.desktop.FlowRunner") as runner:
            manager.return_value.connect.side_effect = StopRequested()
            controller.start(self.path, replace(self.options, dry_run=False))
            controller.thread.join(3)
            runner.assert_not_called()
        reports, _ = report_history(self.root / "reports")
        self.assertEqual(reports[0][1]["failures"], 0)
        self.assertEqual(reports[0][1]["cancelled"], 1)

    def test_corrupt_history_is_skipped_and_unknown_income_stays_unknown(self):
        good = {"mode": "live", "task_results": [], "resource_metrics": {"net_gold_elixir_per_hour": None}}
        (self.root / "run-1.json").write_text(json.dumps(good), encoding="utf-8")
        (self.root / "run-2.json").write_text('{"mode":"live","task_results":[1]}', encoding="utf-8")
        (self.root / "run-3.json").write_text("{", encoding="utf-8")
        reports, errors = report_history(self.root)
        self.assertEqual((len(reports), len(errors)), (1, 2))
        self.assertIn("经营净产出 / 小时：未知", report_text(good))
        self.assertIn("不适用（离线预演）", report_text({**good, "mode": "dry-run"}))
