"""Sequential daily tasks, independent battle goals, and verified live counters."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
from uuid import uuid4

from .config import ProfileConfig
from .errors import CapabilityUnavailable, ConfigError, FlowError, StopRequested
from .objectives import read_progress
from .reporting import RunStats, TaskResult, capture_run_provenance, resource_metrics
from .routine_config import BATTLE_KINDS, RoutineConfig


class _RecordedTaskFailure(FlowError):
    """Abort the queue without recording the same task failure twice."""


def _ore_inventory_task(session, spec) -> TaskResult:
    """Read current ore balances once; this does not verify a reward delta."""
    from .current_ore import read as read_current_ore_inventory

    receipt = None
    failure = None
    try:
        receipt = read_current_ore_inventory(session, timeout_sec=min(180, spec.max_duration_sec))
    except StopRequested:
        raise
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    frames = []
    if isinstance(receipt, dict):
        selected = receipt.get("selected")
        inventory = receipt.get("inventory")
        closed = receipt.get("close")
        if isinstance(selected, dict) and selected.get("frame"):
            frames.append(selected["frame"])
        if isinstance(inventory, dict):
            frames.extend(item["frame"] for item in (inventory.get("frames") or [])
                          if isinstance(item, dict) and item.get("frame"))
        if isinstance(closed, dict) and closed.get("frame"):
            frames.append(closed["frame"])
        frames.extend(item["frame"] for item in (receipt.get("home_evidence") or [])
                      if isinstance(item, dict) and item.get("frame"))
    current = getattr(session, "last_snapshot", None)
    if not frames and current is not None:
        frames.append(str(current.screenshot_path))
    evidence = [Path(path) for path in dict.fromkeys(frames)]
    inventory = receipt.get("inventory") if isinstance(receipt, dict) else None
    homes = receipt.get("home_evidence") if isinstance(receipt, dict) else None
    verified = (isinstance(receipt, dict) and receipt.get("status") == "stable_inventory_read"
                and receipt.get("returned_home") is True
                and isinstance(inventory, dict) and inventory.get("status") == "stable_inventory_read"
                and isinstance(homes, list) and len(homes) == 2)
    metrics = {"receipt_kind": "ore_inventory", "receipt": receipt,
               "inventory": inventory, "home_evidence": homes,
               "inventory_read_verified": bool(verified),
               "returned_home": bool(verified),
               "account_verified": bool(verified and receipt.get("account_verified") is True),
               "reward_inventory_verified": False, "formal_success": False,
               "failure": failure}
    if not verified:
        return TaskResult(spec.id, "failed", failure or "ore_inventory_read_unverified",
                          evidence=evidence, metrics=metrics)
    return TaskResult(spec.id, "succeeded", "ore_inventory_stable_read_returned_home",
                      evidence=evidence, metrics=metrics)


def validate_routine_files(config, routine):
    """Validate the self-contained daily plan before connecting to the emulator."""
    routine.validate()
    if not any(task.enabled for task in routine.tasks):
        raise ConfigError("Select at least one daily task")


def run_routine(runner, routine: RoutineConfig) -> RunStats:
    from .flow import return_to_village
    from .single_round import PRICE, SingleRunner, prepare_queue, uses_model_queue
    validate_routine_files(runner.config, routine)
    desktop = getattr(runner, "desktop_run", None)
    free_only = desktop is not None and desktop.pref.free_only
    model_queue = uses_model_queue(routine)
    enabled = tuple(t for t in routine.tasks if t.enabled)
    if not runner.config.runtime.dry_run:
        if not isinstance(runner, SingleRunner):
            raise ConfigError("实机操作必须通过已核验的日常队列运行")
        prepared = prepare_queue(replace(runner.config, routine=routine), free_only=free_only)
        if prepared != runner.config:
            raise ConfigError("日常方案与执行配置不一致")
        if desktop is None and any(t.event_track for t in enabled):
            raise ConfigError("战场寻宝仅支持已核验的桌面日常")
    config = replace(runner.config, routine=routine,
                     profiles={"daily": ProfileConfig(("launch",) + tuple(t.kind for t in enabled))})
    stats = RunStats(profile="daily", device_serial=runner.serial,
                     mode="dry-run" if config.runtime.dry_run else "live",
                     provenance=capture_run_provenance(config, "daily"))
    from .routine_config import routine_to_dict
    stats.provenance["plan"] = routine_to_dict(routine)
    if desktop is not None:
        stats.provenance["desktop"] = desktop.receipt
    runner._notify("run_started", run_id=stats.run_id, mode=stats.mode, tasks=tuple(t.id for t in enabled))
    session = None
    active = None
    seen_battles = set()
    task_started_at = time.monotonic()
    last_maintenance = time.monotonic()
    event_log_failed = False

    def record(result, *, notify=True):
        nonlocal event_log_failed
        stats.record_task(result)
        if session is not None:
            runner._record_resolution(session, stats)
            if not event_log_failed and not runner._record_event(session, stats, result):
                event_log_failed = True
                # While handling another failure, preserve the original reason
                # and let the final report record it even if the journal is full.
                if result.status not in {"failed", "cancelled"}:
                    raise FlowError("Unable to record verified result")
        if notify:
            runner._notify("task_result", task=result.task, status=result.status, reason=result.reason,
                           evidence=result.evidence, metrics=result.metrics)

    def maintenance(spec, *, periodic=False):
        session.begin_task()
        return_to_village(session)
        if not periodic:
            runner._notify("task_started", task=spec.id, cycle=1)
        result = runner._handler(spec.kind)(session)
        result = replace(result, task=spec.id,
                         metrics={**result.metrics, "receipt_kind": spec.kind, "periodic": periodic})
        record(result, notify=not periodic)
        if result.status == "failed":
            raise _RecordedTaskFailure(f"{spec.id}: {result.reason}")
        if spec.kind != "ore_inventory":
            try:
                return return_to_village(session)
            except Exception as exc:
                if desktop is None:
                    raise
                # The handler has already committed its receipt. A later home check
                # must not turn a confirmed send or skip into a second request.
                frame = session.last_snapshot
                record(TaskResult("maintenance_return", "failed", str(exc),
                                  evidence=[frame.screenshot_path] if frame else [],
                                  metrics={"receipt_kind": "maintenance_return",
                                           "after_task": spec.id, "periodic": periodic}))
                raise _RecordedTaskFailure(f"maintenance_return: {exc}") from exc

    def confirmed_home(known_home=None):
        # A just-verified Home frame remains valid when no input followed it.
        if known_home is not None and session.last_snapshot is known_home:
            return known_home
        # A prior progress or maintenance task may have used its own deadline.
        # Refresh that task allowance only for safe navigation, never global.
        session.begin_task()
        return return_to_village(session)

    def limit_for_battle_budget(spec, completed, *, phase, progress=None, known_home=None):
        """Leave Home without starting a battle that cannot use its full task window."""
        runner._check_stop()
        remaining = session.deadline - time.monotonic()
        required = config.runtime.task_timeout_sec
        if remaining >= required:
            return False
        home = confirmed_home(known_home)
        evidence = list(progress.evidence) if progress is not None else []
        evidence.append(home.screenshot_path)
        record(TaskResult(spec.id, "limited", "global_battle_budget_insufficient",
                          evidence=list(dict.fromkeys(evidence)),
                          metrics={"receipt_kind": "battle_budget", "phase": phase,
                                   "completed_battles": completed,
                                   "global_remaining_sec": max(0.0, remaining),
                                   "required_battle_task_sec": required,
                                   "returned_home": True, "formal_success": False}))
        return True

    def execute_battle(task, completed, current_goal):
        nonlocal last_verified_home
        # Progress checks and periodic work used a different task window.
        # Grant the admitted battle its own full window, capped by global.
        runner._check_stop()
        if free_only:
            raise FlowError("免费检查禁止搜敌")
        if task.strategy == "edrag_hybrid":
            from .hybrid_queue import check_advice_budget
            session.pending.check()
            check_advice_budget(session)
            if (completed >= task.max_battles or stats.battles_completed >= config.stop.max_runs
                    or session.searches_left < 1 or task_started_at + task.max_duration_sec <= time.monotonic()):
                raise FlowError("Daily battle budget exhausted")
        session.begin_task()
        battle_id = uuid4().hex
        session.battle_id = battle_id
        battle_number = completed + 1

        def progress(phase, **data):
            gains = resource_metrics(stats)["resources"]
            runner._notify("battle_progress", task_id=task.id, battle_id=battle_id, phase=phase,
                battle_number=battle_number, battles_completed=stats.battles_completed,
                battles_won=stats.battles_won,
                stars=sum(r.metrics.get("stars") or 0 for r in stats.task_results
                          if r.status == "succeeded" and r.metrics.get("receipt_kind") == "battle"),
                net=(runner.summary.get("net") or {}) if desktop is not None else {},
                resource_gains={key: value["battle_gross"] for key, value in gains.items()}, **data)

        # GameSession reports semantic stages, keeping UI updates independent of logging.
        session.progress_callback = progress
        progress("准备军队")
        session.task_deadline = min(session.task_deadline, task_started_at + task.max_duration_sec)
        session.battle_search_limit = min(task.max_searches, session.searches_left)
        session.config = replace(session.config, battle=replace(session.config.battle,
            max_searches=session.battle_search_limit))
        result = runner._handler("battle")(session)
        result = replace(result, task=task.id, metrics={**result.metrics,
            "receipt_kind": "battle", "battle_id": battle_id, "objective": task.kind,
            "goal_before": current_goal})
        settled_home = (result.metrics.get("returned_home") is True and
                        type(result.metrics.get("rounds_completed")) is int and
                        result.metrics["rounds_completed"] == 1 and result.status == "succeeded"
                        and result.metrics.get("inventory_reconciled") is True)
        if settled_home and battle_id in seen_battles:
            raise FlowError("Duplicate battle receipt")
        if settled_home:
            seen_battles.add(battle_id)
            stats.battles_completed += 1
            stats.battles_won += int(result.metrics.get("victory") is True)
            stats.cycles += 1
            current = session.last_snapshot
            if (current is not None and current.scene == "village"
                    and current.observations.get("village_type") == "home"):
                last_verified_home = current
        record(result, notify=False)
        if settled_home:
            progress("已回村", resources=result.metrics.get("resources_after"))
        return result, settled_home

    try:
        runner._check_stop()
        if config.runtime.dry_run:
            for task in enabled:
                runner._check_stop()
                runner._notify("task_started", task=task.id, cycle=1)
                record(TaskResult(task.id, "simulated", "Planning only: no game action or outcome was verified"))
            stats.stop_reason = "dry-run planning complete; real success count remains zero"
            return stats
        options = {"stop_event": runner.stop_event} if runner.stop_event is not None else {}
        session = runner.session_factory(config, runner.adb, runner.serial, config.runtime.report_dir / stats.run_id,
                                         launch=False, logger=runner.logger, **options)
        version = getattr(session, "client_version", None)
        if isinstance(version, str) and version:
            stats.provenance["client_version"] = version
        stats.events_path = session.events_path
        session.begin_task()
        session.searches_left = 0 if free_only else min(routine.max_searches, routine.max_gold // PRICE)
        launched = runner._handler("launch")(session)
        record(launched, notify=False)
        if launched.status != "succeeded":
            raise _RecordedTaskFailure(f"launch: {launched.reason}")
        if session.last_snapshot.observations.get("village_type") != "home":
            raise CapabilityUnavailable("Cannot positively identify the main Home Village")
        last_verified_home = session.last_snapshot
        for task in enabled:
            runner._check_stop()
            session.pending.check()
            active = task
            if desktop is not None:
                desktop.begin(session, task, stats)
            task_started_at = time.monotonic()
            if task.kind not in BATTLE_KINDS:
                runner._check_stop()
                remaining = session.deadline - time.monotonic()
                required = 135
                if remaining < required:
                    home = confirmed_home(last_verified_home)
                    record(TaskResult(task.id, "limited", "global_maintenance_budget_insufficient",
                                      evidence=[home.screenshot_path],
                                      metrics={"receipt_kind": "maintenance_budget",
                                               "phase": "before_initial_maintenance",
                                               "global_remaining_sec": max(0.0, remaining),
                                               "required_task_sec": required,
                                               "returned_home": True, "formal_success": False}))
                    stats.stop_reason = "daily task queue limited by global maintenance budget"
                    active = None
                    break
                last_verified_home = maintenance(task)
                if last_verified_home is None:
                    current = session.last_snapshot
                    if (current is not None and current.scene == "village"
                            and current.observations.get("village_type") == "home"):
                        last_verified_home = current
                active = None
                continue
            runner._notify("task_started", task=task.id, cycle=1)
            if task.games_mode == "read_only":
                # A later task's permission must never leak into a read-only board check.
                session.config = replace(config, hybrid_ai=replace(
                    config.hybrid_ai, battle_enabled=False, activity_enabled=False))
            else:
                session.config = replace(config, battle=replace(config.battle, objective=task.kind,
                    strategy=task.strategy, max_searches=task.max_searches))
            if task.games_mode:
                from .hybrid_queue import games_task
                result = games_task(runner, session, task, task_started_at, stats, execute_battle)
                if (result.status == "failed" and stats.task_results[-1].status == "failed"
                        and stats.task_results[-1].metrics.get("receipt_kind") == "battle"):
                    # execute_battle already recorded the failed attempt and its costs.
                    raise _RecordedTaskFailure(f"{task.id}: {result.reason}")
                record(result)
                if result.status == "failed":
                    raise _RecordedTaskFailure(f"{task.id}: {result.reason}")
                if result.status == "succeeded" and task.games_mode != "read_only":
                    stats.goals_completed += 1
                last_verified_home = session.last_snapshot
                session.config = config
                active = None
                if result.reason in {"battle_budget_insufficient", "challenge_limit"} and not task.continue_on_limit:
                    stats.stop_reason = result.reason
                    break
                if result.status == "succeeded" and task.stop_on_goal:
                    stats.stop_reason = "goal_reached"
                    break
                continue
            completed = 0
            last_progress = None
            previous_goal = None
            previous_battle_id = None
            track_progress = None
            while True:
                runner._check_stop()
                session.begin_task()
                last_verified_home = None
                try:
                    progress_task = desktop.progress_task(task) if desktop is not None else task
                    if task.event_track:
                        from .battle_treasure import read_treasure
                        last_progress, track_progress = read_treasure(
                            session, task, runner.balance, track_progress, after_battle=bool(previous_battle_id))
                    else:
                        last_progress = read_progress(session, progress_task)
                    if last_progress.values != runner.balance:
                        raise FlowError("Inventory changed before goal verification")
                    if progress_task.goal.battles:
                        last_progress = replace(last_progress, current=completed, target=progress_task.goal.battles,
                                                completed=completed >= progress_task.goal.battles)
                except CapabilityUnavailable as exc:
                    # The reader has either issued no input or returned from an anchored panel.
                    home = return_to_village(session)
                    record(TaskResult(task.id, "not_supported", str(exc), evidence=[home.screenshot_path]))
                    break
                if not last_progress.available:
                    record(TaskResult(task.id, "skipped", last_progress.reason, evidence=list(last_progress.evidence)))
                    break
                current_goal = {"current": last_progress.current, "target": last_progress.target,
                                "completed": last_progress.completed, "values": last_progress.values}
                if task.event_track:
                    current_goal["battle_treasure"] = track_progress
                session.goal_progress = current_goal
                if desktop is not None:
                    desktop.goal(session, task, current_goal, last_progress.evidence)
                if previous_battle_id and last_progress.evidence:
                    record(TaskResult(task.id, "succeeded", "goal_progress_observed",
                        evidence=list(last_progress.evidence), metrics={"receipt_kind": "goal_progress",
                        "battle_id": previous_battle_id, "before": previous_goal, "after": current_goal}), notify=False)
                    previous_battle_id = None
                runner._notify("battle_progress", task_id=task.id, battle_number=completed + 1,
                    phase="战场寻宝 · 已收集" if task.event_track else "检查目标",
                    battles_completed=stats.battles_completed, battles_won=stats.battles_won,
                    goal_current=last_progress.current, goal_target=last_progress.target,
                    resources=last_progress.values if task.kind == "resources" else None)
                if last_progress.completed:
                    stats.goals_completed += 1
                    record(TaskResult(task.id, "succeeded", "goal_reached", evidence=list(last_progress.evidence),
                                      metrics={"goal_current": last_progress.current, "goal_target": last_progress.target,
                                               "goals_completed": stats.goals_completed}))
                    break
                remaining_task = task.max_duration_sec - (time.monotonic() - task_started_at)
                if (completed >= task.max_battles or remaining_task <= 0
                        or stats.battles_completed >= config.stop.max_runs
                        or session.searches_left < 1 or remaining_task < 290):
                    record(TaskResult(task.id, "limited", "task_limit_reached", evidence=list(last_progress.evidence),
                                      metrics={"completed_battles": completed, "goal_current": last_progress.current,
                                               "goal_target": last_progress.target}))
                    break
                if routine.maintenance_interval_sec and time.monotonic() - last_maintenance >= routine.maintenance_interval_sec:
                    maintenance_limit = None
                    for daily_task in enabled:
                        if daily_task.kind not in BATTLE_KINDS and daily_task.kind != "ore_inventory":
                            runner._check_stop()
                            if time.monotonic() - task_started_at >= task.max_duration_sec:
                                maintenance_limit = "task_limit_reached"
                                break
                            if limit_for_battle_budget(task, completed, phase="before_maintenance",
                                                       progress=last_progress,
                                                       known_home=last_verified_home):
                                maintenance_limit = "global_battle_budget_insufficient"
                                break
                            last_verified_home = maintenance(daily_task, periodic=True)
                    if maintenance_limit:
                        # A budget result was already recorded when global time was short.
                        if maintenance_limit == "task_limit_reached":
                            home = confirmed_home(last_verified_home)
                            record(TaskResult(task.id, "limited", "task_limit_reached",
                                              evidence=[home.screenshot_path],
                                              metrics={"completed_battles": completed,
                                                       "returned_home": True}))
                        break
                    last_maintenance = time.monotonic()
                    # Collection can itself reach a stock goal. Refresh the goal
                    # before spending another search or starting another battle.
                    continue
                if limit_for_battle_budget(task, completed, phase="before_battle",
                                           progress=last_progress):
                    break
                result, settled_home = execute_battle(task, completed, current_goal)
                battle_id = result.metrics["battle_id"]
                if settled_home:
                    completed += 1
                if result.status in {"not_supported", "skipped"}:
                    home = return_to_village(session)
                    runner._notify("task_result", task=task.id, status=result.status, reason=result.reason,
                                   evidence=[home.screenshot_path], metrics=result.metrics)
                    break
                if result.status == "limited":
                    return_to_village(session)
                    runner._notify("task_result", task=task.id, status="limited", reason=result.reason, metrics=result.metrics)
                    break
                if result.status == "failed":
                    raise _RecordedTaskFailure(f"{task.id}: {result.reason}")
                if result.status != "succeeded" or not settled_home:
                    raise FlowError(f"{task.id}: {result.reason}")
                previous_goal, previous_battle_id = current_goal, battle_id
            session.progress_callback = None
            session.config = config
            active = None
            last = stats.task_results[-1]
            if last.reason == "goal_reached" and task.stop_on_goal:
                stats.stop_reason = "goal_reached"
                break
            if last.status in {"limited", "not_supported"} and not (
                    last.reason == "task_limit_reached" and task.continue_on_limit and session.searches_left):
                stats.stop_reason = last.reason
                break
        if not stats.stop_reason:
            stats.stop_reason = "daily task queue finished"
    except (StopRequested, KeyboardInterrupt):
        from .reporting import interrupted_battle_metrics
        frame = getattr(session, "last_snapshot", None)
        record(TaskResult(active.id if active else "daily", "cancelled", "interrupted by user",
                          evidence=[frame.screenshot_path] if frame else [],
                          metrics=interrupted_battle_metrics(session) if active and active.kind in BATTLE_KINDS else {}))
        stats.stop_reason = "interrupted by user"
    except CapabilityUnavailable as exc:
        if model_queue:
            # Never navigate away from an unconfirmed challenge or battle.
            record(TaskResult(active.id if active else "daily", "failed", str(exc)))
            stats.stop_reason = str(exc)
            return stats
        # Capability issues outside the progress reader still require a verified safe home.
        try:
            home = return_to_village(session) if session else None
            record(TaskResult(active.id if active else "daily", "not_supported", str(exc),
                              evidence=[home.screenshot_path] if home else []))
            stats.stop_reason = str(exc)
        except Exception as recovery_error:
            stats.stop_reason = f"Cannot verify home after unsupported task: {recovery_error}"
            record(TaskResult(active.id if active else "daily", "failed", stats.stop_reason))
    except Exception as exc:
        frame = getattr(session, "last_snapshot", None)
        stats.stop_reason = f"daily task failed: {exc}"
        if not isinstance(exc, _RecordedTaskFailure):
            record(TaskResult(active.id if active else "initialization", "failed", str(exc),
                              elapsed_sec=time.monotonic() - task_started_at,
                              evidence=[frame.screenshot_path] if frame else []))
        runner.logger.exception("Daily task failed")
    finally:
        if session is not None:
            if model_queue:
                client = getattr(session, "_hybrid_client", None)
                stats.provenance["hybrid_ai"] = {"records": [dict(row) for row in getattr(client, "records", ())]}
            try:
                session.close()
            except Exception as exc:
                stats.record_task(TaskResult("transport_cleanup", "failed", str(exc)))
                stats.stop_reason += f"; transport cleanup failed: {exc}"
        if desktop is not None:
            desktop.finish(stats, session)
        runner._finish_report(stats)
    return stats
