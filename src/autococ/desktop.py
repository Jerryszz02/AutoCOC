"""Desktop settings, report browsing and a cooperative background runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import hashlib
import json
import logging
import math
from pathlib import Path
from queue import Queue
from threading import Event, Thread
import time
from uuid import uuid4

from .config import AppConfig, ProfileConfig, VisionAgentConfig, load_config, load_vision_agent
from .device import DeviceManager
from .strategies import STRATEGIES
from .plans import HYBRID, HYBRID_LABEL, games_receipt, preview
from .errors import ConfigError, StopRequested
from .home_evidence import home_navigation_verified
from .flow import FlowRunner
from .reporting import RunStats, TaskResult, summarize_run, write_report
from .routine_config import GoalConfig, RoutineConfig, TaskSpec, default_routine, routine_from_dict, routine_to_dict


TASK_LABELS = {"launch": "连接与启动", "collect": "收集资源", "request": "请求增援",
               "donate": "部落捐兵", "train": "检查军队", "battle": "自动对战", "recover": "恢复连接",
               "resources": "刷资源", "event": "刷活动", "event_reward": "领取免费活动奖励",
               "ore_inventory": "读取矿石库存",
               "clan_games": "部落竞赛"}
STATUS_LABELS = {"succeeded": "成功", "failed": "失败", "skipped": "跳过", "simulated": "预演",
                 "running": "进行中", "pending": "等待", "not_supported": "未支持",
                 "cancelled": "已停止", "limited": "达到限额"}
STRATEGY_LABELS = {name: entry.label for name, entry in STRATEGIES.items()} | {HYBRID: HYBRID_LABEL}


def display_status(status: str, reason: str = "") -> str:
    if status == "limited" and reason == "event_reward_ui_acknowledged_inventory_unverified":
        return "待核验"
    return STATUS_LABELS.get(status, status)


def display_reason(reason: str) -> str:
    if reason.startswith("daily task failed: "):
        detail = reason.removeprefix("daily task failed: ")
        task, separator, cause = detail.partition(": ")
        if separator and task and " " not in task:
            if task == "maintenance_return":
                return "回村复核停止，" + display_reason(cause)
            return f"任务 {task} 已停止，{display_reason(cause)}"
        return "本轮已停止，" + display_reason(detail)
    for key, name in (("gold", "金库"), ("elixir", "圣水库"), ("dark_elixir", "黑油库")):
        if reason == f"{key} storage tooltip/Home navigation could not be verified; detail left untouched":
            return f"无法核实{name}容量或主村位置，已保留详情页"
    return {"Game interruption: disconnected": "游戏连接中断，未重复操作",
            "Game interruption: account_in_use": "有其他设备连接村庄，已停止操作",
            "Game interruption: maintenance": "游戏正在维护，已停止操作",
            "Collection requires a recognized village, observed disconnected":
                "收集时连接中断，库存未核实。请先复核报告，勿重复收取",
            "Unexplained inventory change after battle": "战斗后库存变化无法解释，已停止并保留待核记录",
            "Unit placement consumption could not be verified": "无法确认实际下兵数量，已停止投放，未补点",
            "Pair placement selection not verified": "首次投放后未确认原兵种仍选中，已停止投放",
            "Pair placement count changed unexpectedly": "首次投放后余兵数异常，已停止投放",
            "Pair placement consumption unconfirmed": "首次投放后未确认余兵，已停止投放，未补点",
            "No verified Clan Games section in visible events": "未在活动列表确认部落竞赛入口",
            "no_collectibles": "当前没有可收取的资源",
            "collected_resources": "已收集资源并核实入库",
            "storage_full": "对应资源仓库已满，未收取",
            "collected_resources_remaining_storage_full": "已核实入库，其余资源仓库已满",
            "collection_target_limit": "已达到本次收集次数上限",
            "collection_postcondition_unverified": "未能同时确认气泡消失和库存增加",
            "army_recipe_inspected_and_returned_home": "已核对军队并回到主村",
            "Unconfirmed scout resource reading": "侦察资源读数不一致，未继续投放",
            "No stable free chest successor": "免费宝箱后续画面无法确认，已停止操作",
            "Missing, uniform or mismatched game frame": "游戏画面丢失、纯色或尺寸不符",
            "Previous action unconfirmed. Review single-pending.json": "上轮操作尚未核实，请查看运行记录",
            "Planning only: no game action or outcome was verified": "预演完成，未操作游戏",
            "dry-run planning complete; real success count remains zero": "离线预演完成，真实成功数为 0",
            "interrupted by user": "已按用户要求停止",
            "interrupted by user before verification completed": "用户停止，当前任务结果尚未核验",
            "request_record_and_cooldown_verified": "请求记录与冷却已核验",
            "clan_castle_full": "城堡已满，未发送请求",
            "request_cooldown": "增援请求仍在冷却",
            "no_donation_requests_in_scanned_chat": "已扫描范围内没有可捐请求",
            "donation_interaction_not_supported": "捐兵窗口尚未完成实机适配",
            "goal_reached": "游戏中的目标已达成",
            "goal_progress_observed": "已读取游戏中的目标进度",
            "task_limit_reached": "已达到场数或时长上限，目标尚未达成",
            "search_limit_reached_without_target": "搜索上限内未找到符合条件的对手",
            "daily task queue finished": "本次任务已全部处理",
            "event_inactive": "当前活动已结束或不适用",
            "event_reward_no_opportunity": "当前目标没有可领取的免费奖励",
            "event_reward_ui_acknowledged_inventory_unverified": "领取界面已确认，矿石库存尚未核验",
            "event_reward_claim_unknown": "免费奖励领取结果未确认",
            "event_reward_close_unverified": "领奖页面未能安全关闭并确认回村",
            "ore_inventory_stable_read_returned_home": "矿石库存已稳定读取并确认回村（非领奖到账证明）",
            "ore_inventory_read_unverified": "矿石库存读取或回村结果未核验",
            "calibration_required": "本期任务板尚未校准，已跳过",
            "board_read": "已读取部落竞赛任务板",
            "personal_target_reached": "已达到个人积分目标",
            "target_exceeds_personal_cap": "个人目标超过本期上限",
            "no_active_challenge": "没有已接挑战",
            "activity_or_actions_disabled": "未授权竞赛识别或尚未开放实机操作",
            "no_feasible_challenge": "没有可在预算内确认并完成的挑战",
            "battle_budget_insufficient": "剩余预算不足以开始竞赛战斗",
            "challenge_stalled": "挑战连续无进展，已停止",
            "challenge_completed": "已完成挑战",
            "challenge_target_mismatch": "已接挑战与单条目标不符",
            "challenge_limit": "已达到挑战上限",
            "no_accepted_clan_challenge": "尚未接受支持的部落竞赛任务",
            "No calibrated progress adapter selected for this task": "请先配置当前活动或竞赛的进度识别",
            "strategy_actions_settlement_and_return_verified": "打法动作、结算及回村已确认",
            "edrag_line_troops_settlement_and_return_verified": "单边部队、英雄投放、结算及回村已确认",
            "two_edge_troops_settlement_and_return_verified": "两边部队投放、结算及回村已确认",
            "Game village and navigation controls recognized": "村庄及导航入口已确认"}.get(reason, reason)


@dataclass(frozen=True)
class RunOptions:
    tasks: tuple[str, ...]
    max_runs: int
    max_duration_sec: int
    min_expected_resources: int
    max_searches: int
    serial: str
    dry_run: bool = True
    strategy: str = "verified"
    routine: RoutineConfig | None = None
    vision_agent: VisionAgentConfig | None = None

    @classmethod
    def from_config(cls, config: AppConfig) -> "RunOptions":
        profile = config.profiles.get("core-loop", next(iter(config.profiles.values())))
        return cls(profile.enabled_tasks, config.stop.max_runs, config.stop.max_duration_sec,
                   config.battle.min_expected_resources, config.battle.max_searches, config.adb.manual_serial,
                   strategy=config.battle.strategy, routine=config.routine, vision_agent=config.vision_agent)

    def validate(self) -> None:
        if not self.tasks or self.tasks[0] != "launch":
            raise ConfigError("任务必须以连接与启动开始")
        if any(task not in TASK_LABELS for task in self.tasks) or len(set(self.tasks)) != len(self.tasks):
            raise ConfigError("任务包含未支持的名称或重复项")
        for name, value, minimum in (("轮次", self.max_runs, 1), ("运行时长", self.max_duration_sec, 1),
                                     ("最低资源", self.min_expected_resources, 0), ("搜索上限", self.max_searches, 1)):
            if type(value) is not int or value < minimum:
                raise ConfigError(f"{name}必须为不小于 {minimum} 的整数")
        if type(self.dry_run) is not bool or not isinstance(self.serial, str):
            raise ConfigError("运行模式或设备地址无效")
        if self.strategy not in STRATEGY_LABELS or (self.strategy == HYBRID and self.routine is None):
            raise ConfigError("对战策略无效")
        if self.routine is not None:
            self.routine.validate()
        if self.vision_agent is not None and not isinstance(self.vision_agent, VisionAgentConfig):
            raise ConfigError("视觉代理配置无效")


def desktop_config(path: Path, options: RunOptions) -> AppConfig:
    options.validate()
    config = load_config(path.resolve())
    base = config.source_path.parent

    def absolute(value: Path) -> Path:
        return value if value.is_absolute() else (base / value).resolve()

    return replace(config, adb=replace(config.adb, manual_serial=options.serial.strip()),
                   runtime=replace(config.runtime, dry_run=options.dry_run,
                                   screenshot_dir=absolute(config.runtime.screenshot_dir),
                                   report_dir=absolute(config.runtime.report_dir)),
                   vision=replace(config.vision, template_dir=absolute(config.vision.template_dir)),
                   stop=replace(config.stop, max_runs=options.max_runs, max_duration_sec=options.max_duration_sec),
                   battle=replace(config.battle, min_expected_resources=options.min_expected_resources,
                                  max_searches=options.max_searches,
                                  strategy=config.battle.strategy if options.strategy == HYBRID else options.strategy),
                   reporting=replace(config.reporting, write_markdown=True),
                   profiles={"desktop": ProfileConfig(tuple(task for task in options.tasks if task in
                                                             {"launch", "collect", "request", "donate", "train", "battle", "recover"}))},
                   routine=options.routine,
                   vision_agent=options.vision_agent or config.vision_agent)


def settings_path(config_path: Path) -> Path:
    return config_path.with_name(config_path.stem + ".desktop.json")


def save_options(path: Path, options: RunOptions) -> None:
    options.validate()
    # Opening the application must never restore a previous live-run choice.
    payload = asdict(replace(options, dry_run=True))
    if options.routine is not None:
        payload["routine"] = routine_to_dict(options.routine)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_options(path: Path, config: AppConfig) -> RunOptions:
    if not path.exists():
        return RunOptions.from_config(config)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
            raise ValueError("方案格式无效")
        payload["tasks"] = tuple(payload["tasks"])
        payload["dry_run"] = True
        if payload.get("routine") is not None:
            payload["routine"] = routine_from_dict(payload["routine"])
        if payload.get("vision_agent") is not None:
            payload["vision_agent"] = load_vision_agent(payload["vision_agent"])
        options = RunOptions(**payload)
        options.validate()
        if options.routine is None:
            options = replace(options, routine=default_routine(desktop_config(config.source_path, options)))
        return options
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"无法读取界面方案：{exc}") from exc


def report_history(directory: Path, limit: int = 100) -> tuple[list[tuple[Path, dict]], list[str]]:
    reports, errors = [], []
    for path in sorted(directory.glob("run-*.json"), reverse=True)[:limit]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("mode") not in {"live", "dry-run"}:
                raise ValueError("不是有效的运行报告")
            if not isinstance(payload.get("task_results"), list):
                raise ValueError("缺少任务结果")
            for result in payload["task_results"]:
                if not isinstance(result, dict) or not isinstance(result.get("evidence", []), list):
                    raise ValueError("任务结果格式无效")
                if any(not isinstance(name, str) for name in result.get("evidence", [])):
                    raise ValueError("截图路径格式无效")
            if payload.get("resource_metrics") is not None and not isinstance(payload["resource_metrics"], dict):
                raise ValueError("收益字段格式无效")
            reports.append((path, payload))
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
    return reports, errors


def task_reason(result: dict) -> str:
    reason = str(result.get("reason", "未知"))
    metrics = result.get("metrics") or {}
    if (reason == "ore_inventory_stable_read_returned_home" and result.get("status") == "succeeded"
            and metrics.get("inventory_read_verified") and metrics.get("returned_home")):
        ores = (metrics.get("inventory") or {}).get("ores") or {}
        labels = {"shiny": "闪亮", "glowy": "璀璨", "starry": "星辉"}
        if all(isinstance(ores.get(k), dict) and type(ores[k].get("amount")) is int for k in labels):
            counts = "，".join(f"{label} {ores[k]['amount']:,}" for k, label in labels.items())
            return f"矿石库存已核实并回村，{counts}"
    actions = metrics.get("deployment") or {}
    if (reason == "search_limit_reached_without_target" and result.get("status") == "limited"
            and metrics.get("strategy") == "event_line" and metrics.get("returned_home") is True
            and metrics.get("deployment_error") == "No independent siege boundary"
            and all(actions.get(key) == 0 for key in ("issued_placements", "attempted_placements", "offensive_actions"))):
        return "未确认独立赠兵卡，未投放，已回村。请等赠兵可用后再试"
    return display_reason(reason)


def stop_summary(payload: dict) -> str:
    reason = str(payload.get("stop_reason", "未知"))
    tasks = payload.get("task_results")
    if (reason == "search_limit_reached_without_target" and isinstance(tasks, list)
            and tasks and isinstance(tasks[-1], dict) and tasks[-1].get("reason") == reason):
        return task_reason(tasks[-1])
    if (isinstance(tasks, list) and tasks and isinstance(tasks[-1], dict)
            and tasks[-1].get("reason") == "ore_inventory_stable_read_returned_home"
            and not payload.get("failures") and (tasks[-1].get("metrics") or {}).get("account_verified")):
        return task_reason(tasks[-1])
    return display_reason(reason)


def report_text(payload: dict) -> str:
    mode = "离线预演 · 不计真实成功与收益" if payload.get("mode") == "dry-run" else "实机运行 · 是否验收以证据为准"
    lines = [mode, f"运行：{payload.get('run_id', '未知')}", f"开始：{payload.get('started_at', '未知')}",
             f"停止原因：{stop_summary(payload)}", ""]
    for result in payload.get("task_results", []):
        if isinstance(result, dict):
            key = result.get("task")
            name = "启动准备" if key == "initialization" else TASK_LABELS.get(key, key)
            if (result.get("metrics") or {}).get("receipt_kind") == "maintenance_return":
                name = "回村复核"
            lines.extend([f"{name} · "
                          f"{display_status(result.get('status'), result.get('reason', ''))}",
                          task_reason(result), ""])
            if receipt := games_receipt(result.get("metrics")):
                lines.append(receipt)
            agent = (result.get("metrics") or {}).get("vision_agent")
            if isinstance(agent, dict):
                def phase(key):
                    return "已确认" if agent.get(key) is True else "未确认"
                lines.append(f"计划就绪：{phase('plan_ready')}；整批输入已发出：{phase('input_sent')}；"
                             f"消费已核验：{phase('consumption_verified')}")
                elapsed, limit = agent.get("burst_elapsed_sec"), agent.get("burst_limit_sec")
                lines.append(f"整批输入耗时 / 上限：{elapsed if elapsed is not None else '未知'} / "
                             f"{limit if limit is not None else '未知'} 秒")
                lines.append("战斗完成：" + ("已确认" if (result.get("metrics") or {}).get("returned_home") is True
                             and (result.get("metrics") or {}).get("rounds_completed") == 1 else "未确认"))
    if payload.get("mode") == "live":
        lines.append("战斗：完成 {battles_completed} / 胜利 {battles_won} / 目标达成 {goals_completed}".format(
            battles_completed=payload.get("battles_completed", 0),
            battles_won=payload.get("battles_won", 0),
            goals_completed=payload.get("goals_completed", 0)))
    metrics = payload.get("resource_metrics") or {}
    for name, field in (("金币与圣水战斗毛产出 / 小时", "battle_gold_elixir_per_hour"),
                        ("金币与圣水经营净产出 / 小时", "net_gold_elixir_per_hour")):
        value = metrics.get(field)
        display = "不适用（离线预演）" if payload.get("mode") != "live" else "未知" if value is None else str(value)
        lines.append(f"{name}：{display}")
    return "\n".join(lines)


class _QueueLogHandler(logging.Handler):
    def __init__(self, events: Queue) -> None:
        super().__init__()
        self.events = events
        self.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        self.events.put({"kind": "log", "text": self.format(record)})


class DesktopController:
    def __init__(self) -> None:
        self.events: Queue[dict] = Queue()
        self.stop_event = Event()
        self.thread: Thread | None = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start_single(self, path: Path, *, serial: str, dry_run: bool, recovery: bool) -> None:
        from .single_round import preset
        if self.running:
            raise RuntimeError("已有任务正在运行")
        config = load_config(path.resolve())
        config = preset(replace(config, adb=replace(config.adb, manual_serial=serial.strip()),
                                runtime=replace(config.runtime, dry_run=dry_run,
                                                report_dir=config.source_path.parent / config.runtime.report_dir)))
        self.stop_event.clear()
        self.thread = Thread(target=self._run, args=(config,), kwargs={"single": True, "recovery": recovery},
                             name="AutoCOC-single", daemon=False)
        self.thread.start()

    def start(self, path: Path, options: RunOptions, *, recovery=False) -> None:
        if self.running:
            raise RuntimeError("已有任务正在运行")
        config = desktop_config(path, options)
        if config.routine is not None:
            from .single_round import prepare_queue, uses_hybrid_queue
            if not config.runtime.dry_run or uses_hybrid_queue(config.routine):
                config = prepare_queue(config)
            from .daily import validate_routine_files
            validate_routine_files(config, config.routine)
            if not any(task.enabled for task in config.routine.tasks):
                raise ConfigError("请至少勾选一项本次任务")
        self.stop_event.clear()
        self.thread = Thread(target=self._run, args=(config,), kwargs={"recovery": recovery}, name="AutoCOC-runner", daemon=False)
        self.thread.start()

    def start_picker(self, config_path: Path, output: Path, *, max_troop_pages: int = 3,
                     limit_sec: int = 150) -> None:
        """Start an explicit device collection in the same single worker slot."""
        if self.running:
            raise RuntimeError("已有任务正在运行")
        if (type(max_troop_pages) is not int or not 1 <= max_troop_pages <= 5
                or type(limit_sec) is not int or not 60 <= limit_sec <= 180
                or output.exists() or output.is_symlink()
                or output.resolve().is_relative_to(Path(__file__).resolve().parents[2])):
            raise ValueError("页数、时限或新输出目录无效")
        self.stop_event.clear()
        self.thread = Thread(target=self._run_picker,
                             args=(config_path, output, max_troop_pages, limit_sec),
                             name="AutoCOC-picker-collector", daemon=False)
        self.thread.start()

    def start_event_check(self, path: Path, options: RunOptions, adapter_path: str) -> None:
        """Explicit live, read-only event progress check in the shared worker slot."""
        if self.running:
            raise RuntimeError("已有任务正在运行")
        from .objectives import load_adapter

        config = desktop_config(path, replace(options, dry_run=False))
        selected = Path(adapter_path.strip()) if isinstance(adapter_path, str) and adapter_path.strip() else None
        if selected is None:
            raise ConfigError("请显式选择当前活动进度适配文件")
        selected = selected if selected.is_absolute() else config.source_path.parent / selected
        selected = selected.resolve()
        adapter = load_adapter(selected)
        if adapter.kind != "event":
            raise ConfigError("只读活动检查只能使用活动适配文件")
        self.stop_event.clear()
        self.thread = Thread(target=self._run_event_check, args=(config, selected),
                             name="AutoCOC-event-progress-check", daemon=False)
        self.thread.start()

    def _run_event_check(self, config: AppConfig, adapter_path: Path) -> None:
        from .queue_lock import live_guard
        try:
            with live_guard(config):
                self._event_check_locked(config, adapter_path)
        except Exception as exc:
            self.events.put({"kind": "event_check_finished", "result": {
                "status": "failed", "reason": str(exc)}, "output": str(config.runtime.report_dir)})

    def _event_check_locked(self, config, adapter_path):
        """Use the bounded startup recovery, then navigate with the production reader."""
        from .flow import return_to_village, verify_home
        from .objectives import load_adapter, read_progress
        from .session import GameSession

        def sha(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        def safe_sha(path: Path) -> str | None:
            try:
                return sha(path)
            except OSError:
                return None

        def home_record(snapshot) -> dict:
            buttons = snapshot.observations.get("buttons")
            if (snapshot.scene != "village" or snapshot.observations.get("village_type") != "home"
                    or not math.isfinite(snapshot.confidence)
                    or snapshot.confidence < .8 or not isinstance(buttons, list)
                    or not home_navigation_verified(snapshot)):
                raise ValueError("HOME 导航证据未核验")
            return {"frame": str(snapshot.screenshot_path), "sha256": sha(Path(snapshot.screenshot_path)),
                    "observed_at_monotonic": snapshot.observations.get("observed_at_monotonic"),
                    "resources": snapshot.observations.get("resources")}

        directory = config.runtime.report_dir / f"event-check-{uuid4().hex}"
        template = None
        source_paths = {name: Path(__file__).with_name(name) for name in
                        ("desktop.py", "gui.py", "objectives.py", "flow.py", "session.py")}
        result = {"schema": "desktop_event_readonly_check_v1", "status": "failed",
                  "reason": "not_started", "returned_home": False, "formal_acceptance": False,
                  "battle_inputs": 0, "claim_inputs": 0, "army_edit_inputs": 0,
                  "config_path": str(config.source_path), "adapter_path": str(adapter_path),
                  "config_sha256_before": None, "adapter_sha256_before": None,
                  "entry_template_path": None,
                  "entry_template_sha256_before": None,
                  "source_sha256_before": None,
                  "device_serial": None, "client_version": None, "client_version_code": None,
                  "game_package": config.game.package_name,
                  "baseline_resolution": list(config.game.baseline_resolution),
                  "effective_config_overrides": {"adb.manual_serial": config.adb.manual_serial,
                                                 "runtime.dry_run": config.runtime.dry_run},
                  "progress": None, "home_before": None, "home_after": [], "action_count": 0}
        session = None
        self.events.put({"kind": "event_check_started", "output": str(directory)})
        try:
            config.runtime.report_dir.mkdir(parents=True, exist_ok=True)
            directory.mkdir(exist_ok=False)
            if self.stop_event.is_set():
                raise StopRequested("interrupted by user")
            adapter = load_adapter(adapter_path)
            if adapter.kind != "event":
                raise ConfigError("只读活动检查只能使用活动适配文件")
            template = config.vision.template_dir / f"{adapter.entry_template}.png" if adapter.entry_template else None
            result["entry_template_path"] = str(template) if template else None
            result["config_sha256_before"] = sha(config.source_path)
            result["adapter_sha256_before"] = sha(adapter_path)
            if template is not None:
                result["entry_template_sha256_before"] = sha(template)
            result["source_sha256_before"] = {name: sha(path) for name, path in source_paths.items()}
            manager = DeviceManager(config)
            device = manager.connect()
            result["device_serial"] = device.serial
            if self.stop_event.is_set():
                raise StopRequested("interrupted by user")
            session = GameSession.connect(config, manager.adb, device.serial, directory,
                                          launch=True, stop_event=self.stop_event)
            session.begin_task()
            session.deadline = min(session.deadline, time.monotonic() + 120)
            session.task_deadline = min(session.task_deadline, session.deadline)
            result["client_version"] = session.client_version
            result["client_version_code"] = session.client_version_code
            result["effective_config_overrides"].update({"device.serial": device.serial,
                                                          "client.version": session.client_version,
                                                          "client.version_code": session.client_version_code})
            if adapter.client_versions and session.client_version not in adapter.client_versions:
                raise ConfigError("Current client version is outside progress adapter applicability")
            startup = verify_home(session)
            result["startup"] = {"status": startup.status, "reason": startup.reason,
                                 "metrics": startup.metrics,
                                 "evidence": [str(path) for path in startup.evidence]}
            if startup.status != "succeeded":
                raise ValueError(f"Startup HOME verification failed: {startup.reason}")
            # The startup result can be a recovery receipt; this capture must be
            # a fresh HOME frame before the progress reader begins navigation.
            first = return_to_village(session)
            result["home_before"] = home_record(first)
            task = TaskSpec("event_check", "event", goal=GoalConfig(adapter_path=str(adapter_path)))
            progress = read_progress(session, task)
            result["progress"] = {"available": progress.available, "completed": progress.completed,
                                  "current": progress.current, "target": progress.target,
                                  "reason": progress.reason, "values": progress.values,
                                  "evidence": [str(path) for path in progress.evidence]}
            # The production reader already returns HOME. Require two further
            # fresh HOME captures before calling the round trip verified.
            after_first = return_to_village(session)
            after_second = session.observe("event-check-home-confirm-2")
            homes = [home_record(shot) for shot in (after_first, after_second)]
            result["home_after"] = homes
            sequence = [result["home_before"], *homes]
            times = [row["observed_at_monotonic"] for row in sequence]
            if (len({row["frame"] for row in sequence}) != 3
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in times)
                    or not times[0] < times[1] < times[2]):
                raise ValueError("HOME 原帧顺序或独立性未核验")
            before_resources = result["home_before"]["resources"]
            if (not isinstance(before_resources, dict)
                    or not all(isinstance(row["resources"], dict) for row in homes)
                    or type(before_resources.get("gems")) is not int
                    or any(type(row["resources"].get("gems")) is not int or
                           row["resources"]["gems"] != before_resources["gems"] for row in homes)
                    or homes[0]["resources"] != homes[1]["resources"]):
                raise ValueError("HOME 库存双帧或前后宝石核对失败")
            session.check_deadline()
            if (sha(config.source_path) != result["config_sha256_before"]
                    or sha(adapter_path) != result["adapter_sha256_before"]
                    or (template is not None and sha(template) != result["entry_template_sha256_before"])
                    or {name: sha(path) for name, path in source_paths.items()} != result["source_sha256_before"]):
                raise ValueError("配置或适配文件在检查期间改变")
            status = ("completed" if progress.available else
                      "skipped" if progress.reason == "event_inactive" else "failed")
            result.update(status=status,
                          reason=progress.reason, returned_home=True, gems_unchanged=True)
        except StopRequested as exc:
            result.update(status="cancelled", reason=str(exc))
        except Exception as exc:
            result["reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            if session is not None:
                result["action_count"] = session.action_count
                try:
                    session.close()
                except Exception as exc:
                    result.update(status="failed", reason=f"session_close_failed:{type(exc).__name__}",
                                  returned_home=False)
            if directory.is_dir():
                result["frames"] = [{"path": str(path), "sha256": safe_sha(path)}
                                    for path in sorted((directory / "frames").glob("*.png"))]
                events = directory / "events.jsonl"
                result["events_sha256"] = safe_sha(events) if events.is_file() else None
                result["config_sha256_after"] = safe_sha(config.source_path)
                result["adapter_sha256_after"] = safe_sha(adapter_path)
                result["entry_template_sha256_after"] = safe_sha(template) if template else None
                result["source_sha256_after"] = {name: safe_sha(path) for name, path in source_paths.items()}
                changed = any(result[key + "_before"] is not None and
                              result[key + "_before"] != result[key + "_after"]
                              for key in ("config_sha256", "adapter_sha256", "entry_template_sha256", "source_sha256"))
                if changed or any(row["sha256"] is None for row in result["frames"]):
                    result.update(status="failed", reason="source_config_or_adapter_changed_during_event_check",
                                  returned_home=False)
                with (directory / "summary.json").open("x", encoding="utf-8") as stream:
                    json.dump(result, stream, ensure_ascii=False, indent=2, default=str)
                    stream.write("\n")
            self.events.put({"kind": "event_check_finished", "result": result, "output": str(directory)})

    def _run_picker(self, config_path: Path, output: Path, pages: int, limit_sec: int) -> None:
        from .picker_collection import collect_picker

        self.events.put({"kind": "picker_started", "output": str(output)})
        try:
            result = collect_picker(config_path, output, max_troop_pages=pages,
                                    limit_sec=limit_sec, stop=self.stop_event.is_set)
        except Exception as exc:
            result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}",
                      "output": str(output)}
        self.events.put({"kind": "picker_finished", "result": result, "output": str(output)})

    def stop(self) -> None:
        self.stop_event.set()

    def _run(self, config: AppConfig, *, single=False, recovery=False) -> None:
        logger = logging.getLogger("autococ.desktop." + uuid4().hex)
        logger.setLevel(config.runtime.log_level)
        logger.propagate = False
        logger.addHandler(_QueueLogHandler(self.events))
        stats = None
        report = None
        try:
            config.runtime.report_dir.mkdir(parents=True, exist_ok=True)
            log_path = config.runtime.report_dir / f"desktop-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
            handler = logging.FileHandler(log_path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
            if self.stop_event.is_set():
                raise StopRequested()
            from .preflight import record, notice
            check = record(config, "single" if single else "desktop")
            logger.info("%s", notice(check))
            if not config.runtime.dry_run and check["blockers"]:
                raise ConfigError(notice(check))
            if config.routine is not None:
                logger.info("%s", preview(config.routine, config.hybrid_ai, max_runs=config.stop.max_runs))
            if config.runtime.dry_run:
                adb, serial = None, "dry-run"
            else:
                self.events.put({"kind": "connecting"})
                manager = DeviceManager(config, logger=logger)
                device = manager.connect()
                adb, serial = manager.adb, device.serial
            if single:
                from .single_round import SingleRunner
                runner = SingleRunner(config, adb, serial, logger=logger, stop_event=self.stop_event,
                                      progress=self.events.put, recovery=recovery)
                stats = runner.run_profile("single")
            else:
                from .single_round import queue_runner
                factory = FlowRunner if config.runtime.dry_run or not config.routine else queue_runner
                runner = factory(config, adb, serial, logger=logger, stop_event=self.stop_event,
                                    progress=self.events.put)
                if recovery and getattr(runner, "guarded", False) is True and not config.runtime.dry_run:
                    from .overlay import Recovery
                    runner.recovery = Recovery(enabled=True)
                stats = runner.run_routine(config.routine) if config.routine is not None else runner.run_profile("desktop")
            report = config.runtime.report_dir / f"run-{stats.run_id}.json"
        except (Exception, KeyboardInterrupt) as exc:
            stats = RunStats(profile="single" if single else "desktop", mode="dry-run" if config.runtime.dry_run else "live")
            interrupted = isinstance(exc, KeyboardInterrupt)
            stats.stop_reason = "interrupted by user" if interrupted else f"initialization failed: {exc}"
            stats.record_task(TaskResult("initialization", "cancelled" if interrupted else "failed", stats.stop_reason,
                                         metrics={"interrupted": interrupted}))
            try:
                report = write_report(config.runtime.report_dir, stats).with_suffix(".json")
            except OSError as report_error:
                self.events.put({"kind": "error", "text": f"报告保存失败：{report_error}"})
            if not interrupted:
                self.events.put({"kind": "error", "text": str(exc)})
        finally:
            if stats is not None:
                self.events.put({"kind": "finished", "summary": summarize_run(stats),
                                 "report": report if report is not None and report.is_file() else None})
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()
