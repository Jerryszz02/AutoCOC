"""Restartable free daily acceptance. A prepared step is never replayed."""
from dataclasses import replace
from pathlib import Path

from .battle_timeline import require
from .config import load_config
from .daily import run_routine
from .errors import FlowError
from .live_acceptance import connect
from .preflight import offline
from .queue_lock import live_guard
from .routine_config import GoalConfig, RoutineConfig, TaskSpec
from .single_round import ROOT, SingleRunner, prepare_queue
from .tool_campaign import digest, prior, read

GOAL = 7_000_000


def next_step(folder):
    """Trust only a contiguous sequence of finished, locally bound reports."""
    for index, step in enumerate(("collect", "goal")):
        started = folder / f"{index}.started.json"
        done = folder / f"{index}.done.json"
        if not done.exists():
            require(not started.exists(), "Review interrupted daily step before resuming")
            require(not any(folder.glob(f"{index+1}.*.json")), "Noncontiguous daily history")
            return index, step
        receipt = read(done)
        require(read(started) == {"goal": GOAL, "step": step}, "Daily plan changed")
        run = receipt["run"]
        require(Path(run).name == run and run not in (".", "..", ""), "Invalid daily run")
        report = folder / ("run-" + run + ".json")
        events = folder / run / "events.jsonl"
        require(receipt["report"] == digest(report) and receipt["events"] == digest(events),
                "Daily evidence changed")
        verify_result(read(report), run, step)
    return 2, "done"


def verify_result(report, run, step):
    results = report["task_results"]
    summary = report["provenance"]["single_round"]
    require(report["mode"] == "live" and report["run_id"] == run and not report["failures"]
            and not report["battles_completed"] and summary["net"]["gems"] == 0
            and [r["task"] for r in results] == ["launch", step]
            and all(r["status"] in ("succeeded", "skipped") for r in results)
            and results[0]["status"] == "succeeded", "Unverified free run")
    if step == "goal":
        require(results[-1]["reason"] == "goal_reached" and report["stop_reason"] == "goal_reached"
                and summary["final"]["gold"] >= GOAL, "Resource target not confirmed")
    return summary["net"]


def free_session(*args, **kwargs):
    def deny_search(*_, **__):
        raise FlowError("No paid searches in a free run")

    session = connect(*args, **kwargs)
    session.reserve_search = deny_search
    return session


def advance(path, output, *, live=False):
    """Stop after each durable checkpoint, resume the remaining step on restart."""
    folder = output / "restart"
    base = load_config(path)
    base = replace(base, runtime=replace(base.runtime, report_dir=output))
    require(folder.resolve() == folder, "Invalid checkpoint path")
    if live:
        require(not base.runtime.dry_run, "Live configuration required")
    task = TaskSpec("goal", "resources", strategy_file=str(ROOT / "strategies/single_edge.toml"),
                    max_battles=1, max_searches=1, goal=GoalConfig(resource_targets={"gold": GOAL}),
                    stop_on_goal=True)
    index, step = next_step(folder)
    if step == "done":
        return dict(step=step, resumed=True, live=False)
    tasks = ((TaskSpec("collect", "collect"),) if index == 0 else
             (task, TaskSpec("after_goal", "train")))
    routine = RoutineConfig(tasks, max_searches=1, max_gold=1800, max_duration_sec=360)
    config = prepare_queue(replace(base, routine=routine, runtime=replace(
        base.runtime, report_dir=folder, png_compression_level=0)))
    require(not offline(config)["blockers"], "Free daily preflight failed")
    if not live:
        return dict(step=step, resumed=bool(index), live=False)
    with live_guard(base):
        require(next_step(folder) == (index, step), "Daily state changed during preflight")
        require(not (output / "STOP").exists(), "Manual stop")
        folder.mkdir(parents=True, exist_ok=True)
        prior._save(folder / f"{index}.started.json", dict(step=step, goal=GOAL))
        runner = SingleRunner(config, None, config.adb.manual_serial)
        runner.session_factory = free_session
        stats = run_routine(runner, config.routine)
        run = stats.run_id
        report = folder / ("run-" + run + ".json")
        net = verify_result(read(report), run, step)
        receipt = dict(run=run, report=digest(report), events=digest(folder / run / "events.jsonl"))
        prior._save(folder / f"{index}.done.json", receipt)
        return dict(step=step, resumed=bool(index), run=run, net=net, live=True)
