"""Named local routines and a shared, side-effect-free run preview."""
from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

from .routine_config import routine_from_dict, routine_to_dict

NAMES = {"gold": "金币", "elixir": "圣水", "dark_elixir": "黑油"}


def read_plan(path: Path):
    import tomllib
    text = path.read_text("utf-8-sig")
    data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
    plan = routine_from_dict(data.get("routine", data) if isinstance(data, dict) else data)

    def absolute(value):
        return str((path.parent / value).resolve()) if value else ""

    return replace(plan, tasks=tuple(replace(t, strategy_file=absolute(t.strategy_file),
        goal=replace(t.goal, adapter_path=absolute(t.goal.adapter_path))) for t in plan.tasks))


def load_library(path):
    if not path.exists():
        return {}
    payload = json.loads(path.read_text("utf8"))
    return {name: routine_from_dict(data) for name, data in payload.items()}


def save_library(path, plans):
    payload = {name: routine_to_dict(plan) for name, plan in plans.items()}
    temp = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def target_text(task):
    g = task.goal
    if task.kind == "donate":
        return "已暂停"
    if task.kind != "resources":
        return {"collect": "收集并核账", "train": "只读检查", "request": "仅免费"}.get(task.kind, "按配置")
    conditions = [f"{NAMES[k]} ≥ {v:,}" for k, v in g.resource_targets.items()]
    conditions.extend(NAMES[k] + "满仓" for k in g.full_resources)
    return (" 或 " if g.match_any else " 且 ").join(conditions) or f"打够 {g.battles or task.max_battles} 场"


def preview(plan):
    from .desktop import TASK_LABELS
    from .single_round import PRICE
    plan.validate()
    active = [t for t in plan.tasks if t.enabled and t.kind != "donate"]
    searches = min(plan.max_searches, plan.max_gold // PRICE,
                   sum(t.max_searches * min(t.max_battles, t.goal.battles or t.max_battles)
                       for t in active if t.kind == "resources"))
    lines = [f"{plan.name}   ·   v{plan.version}   ·   {plan.max_duration_sec / 60:g} 分钟",
             f"最多搜敌 {searches} 次   /   {searches * PRICE:,} 金币"]
    for i, t in enumerate(active, 1):
        lines.append(f"{i:02}   {TASK_LABELS[t.kind]}    {target_text(t)}")
        if t.kind == "resources":
            lines.append(f"       单边投放 · 上限 {t.max_battles} 场 · 每场最多 {min(plan.max_searches, plan.max_gold // PRICE, t.max_searches)} 次搜敌")
    return "\n".join(lines)
