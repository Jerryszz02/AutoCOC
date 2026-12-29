"""Command-line entry point."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import uuid4

from .capture import CaptureClient
from .config import load_config
from .device import DeviceManager, resolve_game_display
from .errors import AutoCOCError
from .flow import FlowRunner
from .mumu import MuMuClient
from .reporting import RunStats, setup_logging
from .scene import SceneSnapshot
from .strategies import STRATEGIES
from .vision import ScreenshotRecognizer
from .plans import HYBRID, supports_hybrid_battle, games_receipt, preview, read_plan, resolve_files
from .routine_config import routine_from_dict, routine_to_dict, BATTLE_KINDS, GAMES_MODES


def _queue_overrides(routine, args):
    games = {k: getattr(args, k) for k in ("games_mode", "personal_target", "max_challenges", "max_stalled_battles")
             if getattr(args, k) is not None}
    if games:
        candidates = [t for t in routine.tasks if t.enabled and t.kind == "clan_games"] if routine else []
        if len(candidates) != 1:
            raise ValueError("竞赛参数需要恰好一项已启用的部落竞赛任务")
        selected = candidates[0]
        routine = replace(routine, tasks=tuple(replace(t, **games) if t is selected else t for t in routine.tasks))
    if args.strategy == HYBRID and (not routine or not any(t.enabled and supports_hybrid_battle(t) for t in routine.tasks)):
        raise ValueError("雷龙清边需要启用刷资源或可战斗的新版竞赛任务")
    if not routine or not (args.strategy or args.strategy_file or args.once):
        return routine

    def update(task):
        if task.kind not in BATTLE_KINDS:
            return task
        if args.once:
            task = replace(task, max_battles=1)
        if args.strategy == HYBRID and not (task.enabled and supports_hybrid_battle(task)):
            return task
        if args.strategy:
            return replace(task, strategy=args.strategy, strategy_file="")
        if args.strategy_file:
            if task.strategy == HYBRID:
                raise ValueError("雷龙清边使用固定兵组预检，不能覆盖打法文件")
            return replace(task, strategy_file=str(args.strategy_file.resolve()))
        return task

    return replace(routine, tasks=tuple(update(t) for t in routine.tasks))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autococ")
    parser.add_argument("command", nargs="?", choices=["check", "capture", "inspect", "run", "sample", "gui", "capabilities"], default="check")
    parser.add_argument("--config", default="config.toml", help="Path to config.toml")
    parser.add_argument("--profile", default="core-loop", help="Profile name for the run command")
    parser.add_argument("--image", type=Path, help="Inspect an existing screenshot without connecting to ADB")
    parser.add_argument("--once", action="store_true", help="Run one complete profile cycle")
    parser.add_argument("--dry-run", action="store_true", help="Plan the run without connecting to or operating the game")
    parser.add_argument("--strategy", choices=(*STRATEGIES, HYBRID), help="Override strategy (edrag_hybrid requires a daily queue)")
    parser.add_argument("--strategy-file", type=Path, help="Local TOML deployment strategy for run")
    parser.add_argument("--routine", type=Path, help="Daily tasks in a TOML or JSON file (run only)")
    parser.add_argument("--games-mode", choices=GAMES_MODES, help="Override the single enabled Clan Games task")
    parser.add_argument("--personal-target", type=int, help="Personal score goal, independent of the challenge target")
    parser.add_argument("--max-challenges", type=int, help="Clan Games challenge cap")
    parser.add_argument("--max-stalled-battles", type=int, help="Stop after this many battles without progress")
    parser.add_argument("--save-routine", type=Path, help="Save the validated dry-run queue to a new JSON file")
    parser.add_argument("--daily-once", action="store_true", help="Fixed MuMu daily, up to 3600 gold")
    parser.add_argument("--combo-acceptance", action="store_true",
                        help="Stage 1.5 guarded combination run (60+ min, at most 43,200 gold)")
    parser.add_argument("--single-search", action="store_true", help="Limit --daily-once to one preview")
    parser.add_argument("--deepseek-recovery", action="store_true",
                        help="Allow masked exception crops only (2/run, 3/day, 8s)")
    parser.add_argument("--preflight", action="store_true", help="Print offline run checks only")
    args = parser.parse_args(argv)
    if args.preflight:
        if args.command != "run" or args.save_routine:
            parser.error("--preflight requires run without plan export")
        args.dry_run = True
    if any(x is not None for x in (args.games_mode, args.personal_target, args.max_challenges,
                                    args.max_stalled_battles, args.save_routine)):
        if args.command != "run" or args.daily_once or args.combo_acceptance:
            parser.error("Clan Games and --save-routine require a custom run queue")
    if args.save_routine and (not args.dry_run or args.save_routine.suffix.lower() != ".json"):
        parser.error("--save-routine requires --dry-run and a new .json file")
    if args.combo_acceptance and (args.command != "run" or args.daily_once or args.routine
                                  or args.once or args.strategy or args.strategy_file):
        parser.error("--combo-acceptance is a fixed run and does not accept task overrides")
    if args.daily_once and (args.command != "run" or args.routine or args.strategy or args.strategy_file):
        parser.error("--daily-once is a fixed run without other strategy or routine options")
    if (args.deepseek_recovery or args.single_search) and not args.daily_once:
        parser.error("--single-search and --deepseek-recovery require --daily-once")
    if args.image is not None and args.command != "inspect":
        parser.error("--image is only valid with inspect")
    if (args.once or args.dry_run) and args.command != "run":
        parser.error("--once and --dry-run are only valid with run")
    if args.strategy is not None and args.command != "run":
        parser.error("--strategy is only valid with run")
    if (args.routine or args.strategy_file) and args.command != "run":
        parser.error("--routine and --strategy-file are only valid with run")
    if args.strategy and args.strategy_file:
        parser.error("Choose --strategy or --strategy-file")
    if args.command == "gui":
        from .gui import main as gui_main
        return gui_main(["--config", args.config])
    if args.command == "sample":
        print("sample is deprecated; capturing one game screenshot. This is not a completed game task.", file=sys.stderr)
        args.command = "capture"

    try:
        config = load_config(args.config)
        if args.command == "capabilities":
            from .unit_catalog import coverage, template_manifest
            from .building_vision import building_coverage, building_manifest
            unit_samples = template_manifest()
            units = coverage()
            for unit_id, item in units.items():
                samples = [entry for entry in unit_samples["templates"] if entry.get("unit_id") == unit_id]
                item["sampled_surfaces"] = sorted({entry["surface"] for entry in samples
                                                  if isinstance(entry.get("surface"), str)})
                item["sampled_states"] = sorted({entry["state"] for entry in samples
                                                if isinstance(entry.get("state"), str)})
            print(json.dumps({"sample_client_version": unit_samples.get("client", "unknown"),
                              "sample_version_code": unit_samples.get("version_code"),
                              "building_sample_client_version": building_manifest().get("client_version", "unknown"),
                              "coverage_note": "Samples on disk do not imply full roster or live acceptance",
                              "units": units, "buildings": building_coverage(),
                                "donation": "live window calibration pending"}, ensure_ascii=False, indent=2))
            return 0
        if args.routine:
            config = replace(config, routine=read_plan(args.routine.resolve()))
        if args.command == "run":
            config = replace(config, routine=_queue_overrides(config.routine, args))
            if args.save_routine and not config.routine:
                raise ValueError("--save-routine 需要日常方案")
        if args.strategy is not None and args.strategy != HYBRID:
            config = replace(config, battle=replace(config.battle, strategy=args.strategy, strategy_file=""))
        if args.strategy_file:
            from .strategy_config import load_strategy
            load_strategy(args.strategy_file)
            config = replace(config, battle=replace(config.battle, strategy_file=str(args.strategy_file.resolve())))
        if args.once:
            config = replace(config, stop=replace(config.stop, max_runs=1))
        if args.dry_run:
            config = replace(config, runtime=replace(config.runtime, dry_run=True))
        if args.combo_acceptance:
            from .combo import ComboRunner, check_window, combo_plan
            if config.routine:
                raise ValueError("组合验收不能覆盖配置中已有的任务队列")
            config = replace(config, routine=combo_plan())
            if not config.runtime.dry_run:
                check_window(datetime.now())
        if args.daily_once:
            if config.routine:
                raise ValueError("配置已指定队列，不能与固定单轮模板同时使用")
            from .single_round import preset, SingleRunner
            config = preset(config, searches=1 if args.single_search else 2)
        if config.routine and args.command == "run":
            from .single_round import prepare_queue, uses_hybrid_queue
            from .daily import validate_routine_files
            original = config.routine
            hybrid = uses_hybrid_queue(original)
            if args.combo_acceptance or hybrid or not config.runtime.dry_run:
                config = prepare_queue(config)
            validate_routine_files(config, config.routine)
            if hybrid and not args.preflight:
                print(preview(config.routine, config.hybrid_ai, max_runs=config.stop.max_runs), flush=True)
            if args.save_routine:
                exported = resolve_files(original, config.source_path.resolve().parent)
                with args.save_routine.open("x", encoding="utf8") as stream:
                    json.dump(routine_to_dict(exported), stream, ensure_ascii=False, indent=2)
        elif args.command == "run" and config.battle.strategy_file:
            from .strategy_config import load_strategy
            configured = Path(config.battle.strategy_file)
            load_strategy(configured if configured.is_absolute() else config.source_path.resolve().parent / configured)
        if args.command == "run":
            from .preflight import record, notice
            check = record(config, "single" if args.daily_once else args.profile)
            if args.preflight:
                print(json.dumps(check, ensure_ascii=False, default=str, indent=2))
                return 2 if check["blockers"] else 0
            print(notice(check), flush=True)
            if not config.runtime.dry_run and check["blockers"]:
                raise ValueError(notice(check))
        logger = setup_logging(config.runtime.log_level, config.runtime.report_dir)
        logger.info("Loaded config: %s", Path(args.config))
        logger.info("ADB path: %s", config.adb.adb_path)

        if args.command == "inspect" and args.image is not None:
            if not args.image.is_file():
                raise FileNotFoundError(f"Screenshot does not exist: {args.image}")
            snapshot = ScreenshotRecognizer(config.ocr, config.game.baseline_resolution).recognize(args.image)
            _print_snapshot(snapshot)
            return 0

        if args.command == "run" and config.runtime.dry_run:
            if args.combo_acceptance:
                runner = ComboRunner(config, _DryRunADB(), "dry-run", logger=logger)
                return _print_run(runner.run_routine(config.routine))
            if args.daily_once:
                return _print_run(SingleRunner(config, _DryRunADB(), "dry-run", logger=logger).run_profile("single"))
            runner = FlowRunner(config, _DryRunADB(), "dry-run", logger=logger)  # type: ignore[arg-type]
            return _print_run(runner.run_routine(config.routine) if config.routine else runner.run_profile(args.profile))

        manager = DeviceManager(config, logger=logger)
        try:
            device = manager.connect()
        except (AutoCOCError, OSError, ValueError) as exc:
            if not args.daily_once:
                raise
            from .reporting import TaskResult, write_report
            stats = RunStats(profile="single", mode="live", provenance={"single_round": {"core_complete": False}})
            stats.stop_reason = f"Connection failed: {exc}"
            stats.record_task(TaskResult("initialization", "failed", stats.stop_reason))
            logger.info("Report: %s", write_report(config.runtime.report_dir, stats))
            return _print_run(stats)
        if args.command == "run":
            print(f"Connected device: {device.serial}")
            if args.daily_once:
                runner = SingleRunner(config, manager.adb, device.serial, logger=logger, recovery=args.deepseek_recovery)
                return _print_run(runner.run_profile("single"))
            from .single_round import queue_runner
            factory = queue_runner if config.routine else FlowRunner
            if args.combo_acceptance:
                factory = ComboRunner
            runner = factory(config, manager.adb, device.serial, logger=logger)
            stats = runner.run_routine(config.routine) if config.routine else runner.run_profile(args.profile)
            result = _print_run(stats)
            if args.combo_acceptance and result == 0:
                from .combo_evidence import audit_combo_report
                audit = audit_combo_report(config.runtime.report_dir / f"run-{stats.run_id}.json")
                print(json.dumps(audit, ensure_ascii=False))
                return 0 if audit["status"] == "PASS" else 1
            return result

        from .queue_lock import run_lock
        with run_lock():
            target = resolve_game_display(manager.adb, device.serial, config.game.package_name,
                                          display_id=config.game.display_id, timeout_sec=config.runtime.step_timeout_sec)
            native = None
            try:
                if config.mumu is not None:
                    native = MuMuClient(config.mumu.install_dir, config.mumu.instance_index, device.serial,
                                        config.game.package_name, target.logical_id,
                                        timeout_sec=config.runtime.step_timeout_sec,
                                        png_compression_level=config.runtime.png_compression_level)
                capture = CaptureClient(manager.adb, device.serial, config.runtime.step_timeout_sec,
                                        screenshot_display_id=target.physical_id, input_display_id=target.logical_id,
                                        native=native, prefer_raw=config.runtime.png_compression_level == 0,
                                        png_compression_level=config.runtime.png_compression_level)
                stamp = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{uuid4().hex[:8]}"
                screenshot = capture.capture_screenshot_artifact(config.runtime.screenshot_dir / f"{args.command}-{stamp}.png")
            finally:
                if native is not None:
                    native.close()
        if args.command == "inspect":
            snapshot = ScreenshotRecognizer(config.ocr, config.game.baseline_resolution).recognize(screenshot.path)
            _print_snapshot(snapshot, device_serial=device.serial,
                            logical_display_id=target.logical_id, physical_display_id=target.physical_id)
        else:
            print(f"Connected device: {device.serial}")
            print(f"Game package: {config.game.package_name}")
            print(f"Logical display: {target.logical_id}; physical display: {target.physical_id}")
            print(f"Screenshot: {screenshot.path}")
            print(f"Screenshot resolution: {screenshot.width}x{screenshot.height}")
            print(f"Screenshot elapsed: {screenshot.elapsed_sec:.3f}s")
        return 0
    except (AutoCOCError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        return 130


def _print_snapshot(snapshot: SceneSnapshot, **metadata: object) -> None:
    print(json.dumps({"scene": snapshot.scene, "confidence": snapshot.confidence,
                      "screenshot_path": str(snapshot.screenshot_path),
                      "observations": snapshot.observations, **metadata},
                     ensure_ascii=False, indent=2, default=str, allow_nan=False))


def _print_run(stats: RunStats) -> int:
    print(f"Profile: {stats.profile}; mode: {stats.mode}; run: {stats.run_id}")
    print(f"Cycles: {stats.cycles}; attempts: {stats.attempts}; successes: {stats.successes}; "
          f"failures: {stats.failures}; skipped: {stats.skipped}; simulated: {stats.simulated}")
    print(f"Stop reason: {stats.stop_reason or 'not set'}")
    if "interrupted" in stats.stop_reason.lower():
        return 130
    if stats.profile == "single" and "single_round" in stats.provenance:
        from .desktop import TASK_LABELS, STATUS_LABELS
        for result in stats.task_results:
            print(f"{TASK_LABELS.get(result.task, result.task)}  {STATUS_LABELS.get(result.status, result.status)}"
                  + (f"  {result.reason}" if result.status != "simulated" else ""))
        summary = stats.provenance["single_round"]
        if summary["core_complete"]:
            net = summary["core_net"]
            print(f"主流程完成  {'胜利' if summary['victory'] else '失败'}  {summary['stars']} 星  "
                  f"金币 {net['gold']:+,}  圣水 {net['elixir']:+,}  黑油 {net['dark_elixir']:+,}  宝石 {net['gems']:+,}")
        if stats.mode == "live" and not summary["core_complete"]:
            return 1
    if "combo" in stats.provenance:
        from .combo import DESCRIPTION, SUCCESS, progress_text
        print(DESCRIPTION)
        print(progress_text(stats.provenance["combo"]))
        if stats.mode == "live" and stats.stop_reason != SUCCESS:
            return 1
    elif stats.provenance.get("plan"):
        from .single_round import uses_hybrid_queue
        plan = routine_from_dict(stats.provenance["plan"])
        if not uses_hybrid_queue(plan):
            print(preview(plan))
    if stats.profile == "daily":
        for result in stats.task_results:
            if result.metrics.get("strategy") == "event_line":
                m = result.metrics
                d = m.get("deployment") or {}
                if result.status == "succeeded" and d.get("verified") and m.get("inventory_reconciled"):
                    print(f"活动赠兵投放 {d['deployed_units']}/{d['before_count']}，"
                          f"摧毁 {m['percentage']}%，{m['stars']} 星，已回村核账")
                else:
                    print("活动赠兵未完成核验 · " + (m.get("deployment_error") or result.reason))
            if receipt := games_receipt(result.metrics):
                print(f"部落竞赛 · {result.reason} · {receipt}")
        print(f"Battles completed: {stats.battles_completed}; won: {stats.battles_won}; goals completed: {stats.goals_completed}")
    if stats.failures or any(result.status in {"failed", "not_supported", "limited"} for result in stats.task_results):
        return 1
    if stats.mode == "dry-run":
        return 0
    return 0 if any(result.status in {"succeeded", "skipped"} for result in stats.task_results) else 1


class _DryRunADB:
    def run(self, *args: object, **kwargs: object) -> object:
        raise RuntimeError("dry-run ADB should not execute commands")

    def run_bytes(self, *args: object, **kwargs: object) -> bytes:
        raise RuntimeError("dry-run ADB should not execute commands")


if __name__ == "__main__":
    raise SystemExit(main())
