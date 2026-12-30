"""Single desktop dispatch path. The worker owns the live lock and every device call."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
import json
import logging
from pathlib import Path
from threading import Thread
import time
from uuid import uuid4

from .config import AppConfig
from .daily import run_routine, validate_routine_files
from .desktop import DesktopController, desktop_config, _QueueLogHandler
from .errors import ConfigError, FlowError, StopRequested
from .flow import FlowRunner
from .preflight import record
from .queue_lock import live_guard
from .reporting import RunStats, TaskResult, summarize_run, write_report
from .routine_config import GoalConfig
from .single_round import SingleRunner, PRICE, prepare_queue, preset
from .task_ledger import Allowance, Checkpoint, OfflineAllowance, balance, file_hash, search_ledger
from .task_plans import Preferences, digest, enabled, issues, packed, searches
from .task_startup import Startup, SERIAL, account_reference, available, awake, check_maa


@dataclass(frozen=True)
class Job:
    config: AppConfig
    pref: Preferences
    snapshot: dict
    combo: bool = False
    consent: bool = False
    recovery: bool = False
    resume: bool = False
    free_overflow: bool = False

    @property
    def duration(self):
        return self.pref.seconds if self.pref.farm else self.config.routine.max_duration_sec

    @property
    def battle_cap(self):
        if self.combo:
            from .combo import MAX_BATTLES
            return MAX_BATTLES
        return self.config.stop.max_runs

    def queue_config(self, config):
        if tuple(t.kind for t in enabled(config.routine)) == ("ore_inventory",):
            return replace(preset(config), routine=config.routine, stop=config.stop)
        prepared = prepare_queue(config)
        return replace(prepared, stop=replace(prepared.stop, max_runs=self.battle_cap))

    def check(self):
        plan = self.config.routine
        blockers = issues(plan, self.pref, self.battle_cap if not self.config.runtime.dry_run else None)
        if blockers:
            raise ConfigError("，".join(blockers))
        tasks = enabled(plan)
        if self.combo:
            from .combo import combo_plan
            if plan != combo_plan() or self.pref != Preferences(False, False) or self.recovery:
                raise ConfigError("组合验收仅支持原固定方案，复用前台游戏，不调用模型")
        if any(t.strategy == "event_line" for t in tasks) and self.recovery:
            raise ConfigError("活动赠兵禁止外发，请关闭异常恢复")
        if self.pref.free_only and self.recovery:
            raise ConfigError("免费检查不能外发")
        if self.pref.pause_after:
            self.split()
        if self.resume and not self.pref.pause_after:
            raise ConfigError("未选择可续办的步骤")

    def split(self):
        tasks = enabled(self.config.routine)
        ids = [t.id for t in tasks]
        if self.pref.pause_after not in ids:
            raise ConfigError("暂停位置必须启用")
        i = ids.index(self.pref.pause_after) + 1
        if (not tasks[i:] or any(t.kind not in ("collect", "request", "train") for t in tasks[:i])
                or self.config.routine.maintenance_interval_sec or self.recovery):
            raise ConfigError("仅支持在首段维护后暂停，后段需有任务，不能开启周期维护或异常恢复")
        return tasks[:i], tasks[i:]

    def prepare(self):
        self.check()
        config = self.config
        tasks = enabled(config.routine)
        ai = config.hybrid_ai
        if not config.runtime.dry_run:
            if any(t.event_track for t in tasks) and (self.recovery or self.pref.fixed or any(
                    t.strategy == "edrag_hybrid" or t.games_mode for t in tasks)):
                raise ConfigError("战场寻宝使用本地单边投放，请关闭在线规划、竞赛和异常恢复")
            for i, t in enumerate(tasks, 1):
                if t.kind == "ore_inventory" and (
                        len(tasks) != 1 or self.recovery or self.pref.pause_after or self.pref.farm
                        or config.routine.maintenance_interval_sec):
                    raise ConfigError("读取矿石请单独运行，并关闭异常恢复和周期维护，整轮未启动")
                if (t.kind in ("event", "event_reward") and not t.event_track) or (
                        t.kind == "clan_games" and not t.games_mode):
                    raise ConfigError(f"第 {i} 项依赖旧活动适配，尚未核验 19.32.21，整轮未启动")
                if t.games_mode in ("accept_one", "continuous") and not self.consent:
                    raise ConfigError("本轮未明确同意竞赛首次接取和参赛归属")
            if any(t.strategy == "edrag_hybrid" and t.games_mode != "read_only" for t in tasks):
                if not ai.strict_scout_names:
                    raise ConfigError("需要在配置中启用严格遮挡")
            if self.pref.free_only and any(t.strategy == "edrag_hybrid" for t in tasks):
                raise ConfigError("免费检查不能使用模型打法")
        if self.pref.free_only or self.combo or not any(t.games_mode != "read_only" and
                (t.games_mode or t.strategy == "edrag_hybrid") for t in tasks):
            config = replace(config, hybrid_ai=replace(ai, activity_enabled=False, battle_enabled=False))
        if not config.runtime.dry_run:
            config = self.queue_config(config)
            if "single" not in config.profiles:
                raise ConfigError("所选方案没有可用的实机执行器")
        validate_routine_files(config, config.routine)
        return config


def freeze(path, options, plan, pref, *, live=False, **kwargs):
    plan, pref = deepcopy((plan, pref))
    opts = replace(options, routine=plan, dry_run=not live, max_duration_sec=plan.max_duration_sec)
    config = desktop_config(path, opts)
    job = Job(config, pref, packed(plan, pref), **kwargs)
    job.check()
    return job


def executor(task, pref):
    if task.id in pref.fixed:
        if task.strategy != "edrag_hybrid" or task.kind != "resources":
            raise ConfigError("固定计划绑定不匹配")
        return "live_battle"
    if task.strategy == "edrag_hybrid":
        return "hybrid_battle"
    if task.strategy == "event_line":
        return "event_line"
    if task.event_track:
        return "battle_treasure_single_edge"
    return "single_edge" if task.kind == "resources" else task.kind


def verify_child(stats, folder, expected):
    """Allow a subsequent search only with one paid tap and one acknowledged gift swipe."""
    from .timeline_ledger import inputs
    from .event_line import verified
    if (stats.failures or stats.battles_completed != 1
            or (Path.home() / ".autococ/single-pending.json").exists()):
        raise FlowError("赠兵单场未完整核账，禁止继续")
    report = json.loads((folder / f"run-{stats.run_id}.json").read_bytes())
    receipt, = [t for t in report["task_results"] if t["metrics"].get("receipt_kind") == "battle"]
    summary = report["provenance"]["single_round"]
    m = receipt["metrics"]
    rows = (folder / stats.run_id / "events.jsonl").read_bytes().splitlines()
    returned, paid = inputs(list(map(json.loads, rows)))
    if (report["run_id"] != stats.run_id or report["mode"] != "live" or receipt["status"] != "succeeded"
            or not verified(m, 1) or paid != 1 or m["search_cost_gold"] != PRICE
            or sum(r["operation"] == "event_line" for r in returned.values()) != 1
            or not summary["core_complete"] or summary["initial"] != m["resources_before"]
            or summary["final"] != m["resources_after"] or summary["net"]["gems"] != 0
            or expected is not None and expected != summary["initial"]):
        raise FlowError("赠兵划动、库存或搜敌回执不一致")
    return summary["final"]


@contextmanager
def performance_scope():
    """Use the measured OCR setup when supported. Restore this process on every exit."""
    from .campaign_cpu import performance_cores
    from .hybrid_acceptance import Refused
    with ExitStack() as stack:
        try:
            stack.enter_context(performance_cores())
        except (Refused, OSError):
            yield False
        else:
            yield True


def progress_totals(previous, battles, wins, stars, net):
    return dict(battles=battles + len(previous), wins=wins + sum(r["wins"] for r in previous),
                stars=stars + sum(r["stars"] for r in previous),
                net={k: v + sum(p["net"][k] for p in previous) for k, v in (net or {}).items()})


class DesktopRun:
    def __init__(self, job, check, stop, notify, start):
        self.job, self.pref, self.check = job, job.pref, check
        self.stop, self.notify, self.start, self.end = stop, notify, start, start + job.duration
        self.group = uuid4().hex
        self.expected = self.allowance = self.reference = None
        self.step = 0
        self.verified_segments = []
        self.new_receipt()

    def new_receipt(self):
        self.step += 1
        self.receipt = dict(snapshot=self.job.snapshot, group=self.group, segment=self.step,
                            log=self.check.get("desktop_log"),
                            previous=list(self.verified_segments),
                            revision=self.check["revision"], source=self.check["fingerprint"],
                            started=time.time(), steps=[], goals=[], combo=self.job.combo,
                            resume=self.job.resume, external=self.job.recovery,
                            free_overflow=self.job.free_overflow is True,
                            battle_cap=self.job.battle_cap,
                            search_cap=searches(self.job.config.routine, self.pref, self.job.battle_cap))

    def connect(self, config, adb, serial, directory, **kwargs):
        from .live_acceptance import connect
        if self.stop.is_set():
            raise StopRequested()
        if self.step == 1:
            start, pref = self.start, self.pref
        else:
            start = time.monotonic()
            pref = replace(self.pref, emulator=False, game=False)
        startup = Startup(config, pref, self.stop, self.notify, start, self.end)
        self.receipt["startup"] = startup.log
        adb = startup.connect()
        session = connect(config, adb, serial, directory, reference=self.reference, **kwargs)
        try:
            session.startup_wait = startup.wait
            try:
                startup.confirm(session, self.expected)
            finally:
                session.startup_wait = None
            session.desktop_allowance = self.allowance or OfflineAllowance()
            session.collection_guard = session.pending
            session.allow_free_overflow = self.job.free_overflow is True
            if self.receipt['search_cap'] == 0:
                def reject(*args):
                    raise FlowError("仅检查库存，本轮禁止搜敌")
                session.reserve_search = reject
            return session
        except BaseException:
            session.close()
            raise

    def begin(self, session, task, stats):
        session.pending.check()
        identity = executor(task, self.pref)
        session.live_timeline = identity != "hybrid_battle"
        session.recognizer.live_timeline = session.live_timeline
        if self.receipt['search_cap'] == 0:
            session.searches_left = 0
        row = dict(task=task.id, executor=identity, searches=session.searches_left,
                   battles_left=self.job.battle_cap - len(self.verified_segments) - stats.battles_completed,
                   holds=len(self.allowance.entries) if self.allowance else 0,
                   gold=session.searches_left * PRICE, battles=stats.battles_completed,
                   seconds_left=max(0, int(self.end - time.monotonic())))
        self.receipt["steps"].append(row)
        session.event("desktop_step", **row)

    def progress_task(self, task):
        if task.strategy == "event_line" and self.pref.farm:
            return replace(task, goal=GoalConfig(full_resources=self.pref.farm, match_any=self.pref.any_full))
        return task

    def goal(self, session, task, current, evidence):
        row = dict(id=task.id, progress=current, evidence=list(map(str, evidence)),
                   searches_left=session.searches_left)
        self.receipt["goals"].append(row)
        session.event("desktop_goal", **row)

    def finish(self, stats, session):
        self.receipt.update(ended=time.time(), stop=stats.stop_reason,
                            holds=self.allowance.entries if self.allowance else [],
                            pending=not self.job.config.runtime.dry_run and
                            (Path.home() / ".autococ/single-pending.json").exists())
        if session is not None:
            self.receipt["remaining_searches"] = getattr(session, "searches_left", 0)
            if not self.job.config.runtime.dry_run:
                try:
                    self.receipt["search_ledger"] = search_ledger(stats)
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    self.receipt["search_ledger"] = {"error": "incomplete_input_journal"}

    def run(self, config, logger):
        folder = config.runtime.report_dir
        if config.runtime.dry_run:
            runner = FlowRunner(config, None, "dry-run", logger=logger, stop_event=self.stop, progress=self.notify)
            runner.desktop_run = self
            return run_routine(runner, config.routine)
        with live_guard(config), awake(), performance_scope() as optimized:
            self.receipt["performance_cores"] = optimized
            if self.stop.is_set():
                raise StopRequested()
            if self.job.combo:
                from .combo import check_window
                check_window(datetime.now())
            available(datetime.now(), self.job.duration)
            check_maa()
            if (folder / "STOP").exists():
                raise FlowError("报告目录有停止标记")
            self.reference = account_reference()
            binding = digest([SERIAL, file_hash(self.reference), self.job.snapshot["sha256"],
                              file_hash(config.source_path), self.check["fingerprint"], self.job.battle_cap])
            checkpoint = None
            if self.pref.pause_after:
                first, rest = self.job.split()
                checkpoint = Checkpoint(folder, binding, [t.id for t in first])
                if self.job.resume:
                    old = checkpoint.resume()
                    self.expected = old["final"]
                    self.end -= old["seconds"]
                config = replace(config, routine=replace(config.routine, tasks=rest if self.job.resume else first))
                config = self.job.queue_config(config)
            elif (folder / "desktop-resume.json").exists():
                raise FlowError("存在未续办的任务，请先复核记录")
            if self.check["model_requests"] or self.job.recovery:
                ai = config.hybrid_ai
                self.allowance = Allowance(Path.home() / ".autococ/task-ui-cost", self.group, ai,
                                           balance(ai.api_key_env))
            if checkpoint and not self.job.resume:
                checkpoint.write("started")
            from .combo import ComboRunner
            cls = ComboRunner if self.job.combo else SingleRunner
            while True:
                if self.stop.is_set():
                    raise StopRequested()
                self.receipt.update(binding=binding, performance_cores=optimized)
                runner = cls(config, None, SERIAL, logger=logger, progress=self.notify, stop_event=self.stop,
                             recovery=self.job.recovery)
                if self.job.combo:
                    runner.validate_plan(config.routine)
                runner.session_factory = self.connect
                runner.desktop_run = self
                if checkpoint and self.job.resume:
                    checkpoint.write("resuming", previous=old["run"])
                stats = run_routine(runner, config.routine)
                if checkpoint:
                    if stats.failures or any(t.status not in ("succeeded", "skipped") for t in stats.task_results):
                        return stats
                    if self.job.resume:
                        checkpoint.archive(stats.run_id)
                    else:
                        checkpoint.complete(folder / f"run-{stats.run_id}.json", time.monotonic() - self.start)
                    return stats
                if not self.pref.farm or not self.receipt["goals"] or stats.failures or self.stop.is_set():
                    return stats
                if stats.battles_completed:
                    self.expected = verify_child(stats, folder, self.expected)
                if (self.receipt["goals"][-1]["progress"]["completed"]
                        or self.step >= self.pref.rounds or self.end - time.monotonic() < 420
                        or not stats.battles_completed or stats.stop_reason != "task_limit_reached"):
                    return stats
                summary = stats.provenance["single_round"]
                self.verified_segments.append(dict(
                    run=stats.run_id, report=file_hash(folder / f"run-{stats.run_id}.json"),
                    events=file_hash(folder / stats.run_id / "events.jsonl"), net=summary["net"],
                    wins=stats.battles_won, stars=summary["stars"], searches=1, gold=PRICE))
                self.notify({"kind": "farm", "number": self.step, "run": stats.run_id,
                             "previous": list(self.verified_segments)})
                self.new_receipt()


class ToolsController(DesktopController):
    """The old read-only tools keep their own live guard and stop event."""
    @contextmanager
    def ready(self, seconds):
        with awake():
            available(datetime.now(), seconds)
            check_maa()
            if self.stop_event.is_set():
                raise StopRequested()
            yield

    def _run_picker(self, config_path, output, pages, limit_sec):
        try:
            with self.ready(limit_sec):
                super()._run_picker(config_path, output, pages, limit_sec)
        except (Exception, StopRequested) as exc:
            self.events.put(dict(kind="picker_finished", output=str(output),
                                 result=dict(status="failed", reason=str(exc), output=str(output))))

    def _run_event_check(self, config, adapter_path):
        try:
            with self.ready(config.stop.max_duration_sec):
                super()._run_event_check(config, adapter_path)
        except (Exception, StopRequested) as exc:
            self.events.put(dict(kind="event_check_finished", output=str(config.runtime.report_dir),
                                 result=dict(status="failed", reason=str(exc))))


class TaskController(DesktopController):
    def start_job(self, job):
        if self.running:
            raise RuntimeError("本轮仍在运行")
        self.stop_event.clear()
        self.thread = Thread(target=self.worker, args=(job, time.monotonic()),
                             name="AutoCOC-desktop", daemon=False)
        self.thread.start()

    def worker(self, job, started):
        logger = logging.getLogger("autococ.tasks." + uuid4().hex)
        logger.propagate = False
        logger.setLevel(logging.INFO)
        logger.addHandler(_QueueLogHandler(self.events))
        report = run = None
        folder = job.config.runtime.report_dir
        try:
            config = job.prepare()
            folder.mkdir(parents=True, exist_ok=True)
            name = f"desktop-{uuid4().hex}.log"
            logger.addHandler(logging.FileHandler(folder / name, encoding="utf8"))
            check = record(config, "desktop")
            run = DesktopRun(job, {**check, "desktop_log": name}, self.stop_event, self.events.put, started)
            logger.info("方案 %s 模式 %s", job.snapshot["sha256"], "预演" if config.runtime.dry_run else "实机")
            if not config.runtime.dry_run and check["blockers"]:
                raise ConfigError("，".join(check["blockers"]))
            stats = run.run(config, logger)
            report = folder / f"run-{stats.run_id}.json"
        except (Exception, KeyboardInterrupt) as exc:
            reason = "已停止" if isinstance(exc, KeyboardInterrupt) else str(exc)
            stats = RunStats(profile="desktop", mode="dry-run" if job.config.runtime.dry_run else "live",
                             stop_reason=reason, provenance={"desktop": run.receipt if run else {"snapshot": job.snapshot}})
            if run is not None:
                run.finish(stats, None)
            stats.record_task(TaskResult("准备", "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed", reason))
            try:
                report = write_report(folder, stats).with_suffix(".json")
            except OSError:
                stats.stop_reason += "，报告写入失败"
            logger.error("%s", reason)
        finally:
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()
        self.events.put(dict(kind="finished", summary=summarize_run(stats),
                             report=report if report and report.is_file() else None))
