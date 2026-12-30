"""Desktop settings, report browsing and a cooperative background runner."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
from queue import Queue
from threading import Event, Thread

from .config import AppConfig, load_config
from .plans import games_receipt
from .errors import ConfigError
from .routine_config import RoutineConfig


TASK_LABELS = {"launch": "连接与启动", "collect": "收集资源", "request": "请求增援",
               "train": "检查军队", "battle": "自动对战", "recover": "恢复连接",
               "resources": "刷资源", "event": "刷活动",
               "ore_inventory": "读取矿石库存",
               "clan_games": "部落竞赛"}
STATUS_LABELS = {"succeeded": "成功", "failed": "失败", "skipped": "跳过", "simulated": "预演",
                 "running": "进行中", "pending": "等待", "not_supported": "未支持",
                 "cancelled": "已停止", "limited": "达到限额"}


def display_status(status: str, reason: str = "") -> str:
    return STATUS_LABELS.get(status, status)


def display_reason(reason: str) -> str:
    if reason.startswith("Timeline expired at "):
        return "战斗画面确认超时，已停止后续投放"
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
            "No verified Clan Games section in visible events": "未在活动列表确认部落竞赛入口",
            "no_collectibles": "当前没有可收取的资源",
            "collected_resources": "已收集资源并核实入库",
            "storage_full": "对应资源仓库已满，未收取",
            "collected_resources_remaining_storage_full": "已核实入库，其余资源仓库已满",
            "collection_target_limit": "已达到本次收集次数上限",
            "collection_postcondition_unverified": "未能同时确认气泡消失和库存增加",
            "army_recipe_inspected_and_returned_home": "已核对军队并回到主村",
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
            "goal_reached": "游戏中的目标已达成",
            "goal_progress_observed": "已读取游戏中的目标进度",
            "task_limit_reached": "已达到场数或时长上限，目标尚未达成",
            "model_undecided": "DeepSeek 未能判断阵型，未投兵，已回村",
            "search_limit_reached_without_target": "搜索上限内未找到符合条件的对手",
            "daily task queue finished": "本次任务已全部处理",
            "event_inactive": "当前活动已结束或不适用",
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
            "Game village and navigation controls recognized": "村庄及导航入口已确认"}.get(reason, reason)


@dataclass(frozen=True)
class RunOptions:
    max_runs: int
    max_duration_sec: int
    serial: str
    dry_run: bool = True
    routine: RoutineConfig | None = None

    @classmethod
    def from_config(cls, config: AppConfig) -> "RunOptions":
        return cls(config.stop.max_runs, config.stop.max_duration_sec, config.adb.manual_serial,
                   routine=config.routine)

    def validate(self) -> None:
        for name, value in (("场数", self.max_runs), ("运行时长", self.max_duration_sec)):
            if type(value) is not int or value < 1:
                raise ConfigError(f"{name}必须为正整数")
        if type(self.dry_run) is not bool or not isinstance(self.serial, str):
            raise ConfigError("运行模式或设备地址无效")
        if self.routine is not None:
            self.routine.validate()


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
                   reporting=replace(config.reporting, write_markdown=True),
                   routine=options.routine)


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
    if (isinstance(tasks, list) and tasks and isinstance(tasks[-1], dict)
            and (tasks[-1].get("metrics") or {}).get("interruption_reconciled") is True):
        return display_reason(str(tasks[-1].get("reason", reason))) + "。已回村并核账，未计为完成"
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

    def stop(self) -> None:
        self.stop_event.set()
