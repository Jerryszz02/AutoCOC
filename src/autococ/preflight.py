"""Shared offline diagnostics. No device discovery, model requests or reservations."""
from dataclasses import replace
from decimal import Decimal
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryFile

from .config import ProfileConfig
from .deepseek_client import RESERVE_CNY
from .errors import AutoCOCError, FlowError
from .reporting import capture_run_provenance
from .routine_config import routine_to_dict

ROOT = Path(__file__).resolve().parents[2]
MIN_FREE = 512 * 1024 * 1024


def storage(directory):
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free < MIN_FREE:
        raise FlowError("报告目录可用空间不足 512 MiB")
    with TemporaryFile(dir=directory) as probe:
        probe.write(b"autococ")
        probe.flush()
        os.fsync(probe.fileno())
    return free


def offline(config, profile="core-loop"):
    from .plans import supports_hybrid_battle
    from .daily import validate_routine_files
    from .single_round import PRICE, prepare_queue
    blockers = []
    if config.routine:
        try:
            # Preserve legacy offline previews, but also report whether the
            # guarded live queue can represent the current editor contents.
            config = prepare_queue(config)
            validate_routine_files(config, config.routine)
        except (AutoCOCError, OSError, ValueError) as exc:
            blockers.append("实机队列校验失败 " + type(exc).__name__)
    tasks = [t for t in config.routine.tasks if t.enabled] if config.routine else []
    fixed_device = profile == "single" or "single" in config.profiles
    if config.routine:
        config = replace(config, profiles={"daily": ProfileConfig(("launch", *(t.kind for t in tasks)))})
        profile = "daily"
    if profile not in config.profiles:
        blockers.append("指定运行方案不存在")
        profile = next(iter(config.profiles))
    info = capture_run_provenance(config, profile)
    if not info["tasks"] or config.routine and not tasks:
        blockers.append("没有启用任务")
    if info["errors"]:
        blockers.append("源码、配置或策略摘要不完整")
    if Path.cwd().joinpath("src/autococ").is_dir() and Path.cwd().resolve() != ROOT:
        blockers.append("当前目录与加载的源码不一致")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, timeout=5,
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
        blockers.append("无法确定源码提交")
    try:
        free = storage(config.runtime.report_dir)
    except (OSError, FlowError):
        free = None
        blockers.append("报告目录不可持久写入或空间不足")
    pending = Path.home()/".autococ"/"single-pending.json"
    if (pending.parent/"daily.lock").exists():
        from .queue_lock import run_lock
        try:
            with run_lock():
                pass
        except (OSError, FlowError):
            blockers.append("设备操作锁被占用或不可访问")
    if (pending.parent/"tool-acceptance-20261226/active.lock").exists():
        blockers.append("验收正在运行或异常中断")
    if pending.exists():
        blockers.append("存在未核清的操作")
    ai = config.hybrid_ai
    paid = [t for t in tasks if supports_hybrid_battle(t)]
    needs_battle = any(t.strategy == "edrag_hybrid" for t in paid)
    needs_activity = any(t.games_mode in ("current", "accept_one", "continuous") for t in tasks)
    needs_key = needs_battle or needs_activity or ai.activity_enabled and any(t.games_mode for t in tasks)
    if needs_battle and not ai.battle_enabled or needs_activity and not ai.activity_enabled:
        blockers.append("方案所需模型未启用")
    if needs_key and ai.api_key_env not in os.environ:
        blockers.append("模型凭据环境变量未配置")
    required = int(needs_battle) + int(needs_activity) + int(any(
        t.games_mode in ("accept_one", "continuous") for t in tasks))
    if required > ai.max_requests or required*RESERVE_CNY > Decimal(str(ai.max_cost_cny)):
        blockers.append("模型预算不足")
    weights = False
    if config.ocr.provider in ("auto", "rapidocr"):
        spec = find_spec("rapidocr")
        if spec and spec.origin and find_spec("onnxruntime"):
            models = Path(spec.origin).parent/"models"
            try:
                weights = all((models/f).stat().st_size and os.access(models/f, os.R_OK) for f in (
                    "PP-OCRv6_det_small.onnx", "ch_ppocr_mobile_v2.0_cls_mobile.onnx", "PP-OCRv6_rec_small.onnx"))
            except OSError:
                pass
    if not weights:
        blockers.append("本地 OCR 未启用或权重不可读")
    if paid and (config.routine.max_gold < PRICE or not config.routine.max_searches):
        blockers.append("首笔搜敌预算不足")
    first_paid = paid[0].id if paid else "battle" if "battle" in info["tasks"] else None
    target = dict(instance=config.mumu.instance_index if config.mumu else None,
                  display=config.game.display_id, package=config.game.package_name,
                  baseline=list(config.game.baseline_resolution), manual_device=bool(config.adb.manual_serial.strip()))
    if fixed_device:
        from .single_round import PACKAGE
        if (target["instance"] != 1 or config.adb.manual_serial.strip() != "127.0.0.1:16416"
                or target["package"] != PACKAGE or config.game.launch_activity or target["baseline"] != [1280, 720]):
            blockers.append("固定日常实例、设备或游戏配置不符")
    return dict(source=str(ROOT), revision=revision, config=str(config.source_path.resolve()),
                fingerprint=info["source_fingerprint_sha256"], python=info["python_version"],
                effective_config=info["effective_config_sha256"],
                dependencies=info["dependencies"], ocr=bool(weights), reports=str(config.runtime.report_dir.resolve()),
                free_bytes=free, blockers=blockers, target=target, first_paid_task=first_paid,
                tasks=info["tasks"], plan=routine_to_dict(config.routine) if config.routine else None,
                max_runs=config.stop.max_runs, strict_scout_names=ai.strict_scout_names,
                key_present=ai.api_key_env in os.environ if needs_key else None,
                model_requests=ai.max_requests if needs_key else 0, model_cny=ai.max_cost_cny if needs_key else 0,
                device_checked=False)


def notice(result):
    detail = "、".join(result["blockers"]) or "离线依赖已核对，设备待核验"
    return (f"运行前检查  {result['source']} @ {str(result['revision'])[:10]}  {detail}  "
            f"首个可能付费的任务 {result['first_paid_task'] or '无队列搜敌'}")


def record(config, profile):
    result = offline(config, profile)
    if result["free_bytes"] is not None:
        from uuid import uuid4
        with (config.runtime.report_dir/f"preflight-{uuid4().hex}.json").open("x", encoding="utf8") as stream:
            json.dump(result, stream, ensure_ascii=False, default=str, indent=2)
    return result
