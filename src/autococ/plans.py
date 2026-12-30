"""Import routines and describe task targets and receipts."""
import json
from pathlib import Path

from .routine_config import routine_from_dict

NAMES = {"gold": "金币", "elixir": "圣水", "dark_elixir": "黑油"}
GAMES_MODES = {
    "read_only": "只读任务板",
    "current": "续做已接挑战",
    "accept_one": "单次接取",
    "continuous": "连续接取至目标",
}
ACCEPT_RISK = "首次接取会占用参赛名额并绑定本期部落。仅考虑主村普通对战累计掠夺金币、圣水或摧毁率且无需获胜的挑战。"


def read_plan(path: Path):
    import tomllib
    text = path.read_text("utf-8-sig")
    data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
    return routine_from_dict(data.get("routine", data) if isinstance(data, dict) else data)


def games_receipt(metrics):
    """Show confirmed personal points and actual card conditions, never infer an award."""
    if not isinstance(metrics, dict) or metrics.get("receipt_kind") != "clan_games":
        return ""
    score, target = metrics.get("personal_score"), metrics.get("personal_target")
    terms = [f"个人积分 {score if type(score) is int else '未知'}"]
    cap = metrics.get("personal_cap")
    if type(score) is int and type(cap) is int and cap > 0:
        terms[0] += f" / {cap}"
    if type(score) is int and type(target) is int:
        terms.append(f"目标 {target}，还差 {max(0, target - score)} 分")
    current = metrics.get("observed_task")
    if isinstance(current, dict) and all(type(current.get(k)) is int for k in
                                         ("progress", "target", "points", "countdown")):
        streak = current.get("objective") == "win_streak"
        name = "联机连胜" if streak else "已接挑战"
        terms.append(f"{name} {current['progress']}/{current['target']}（{current['points']} 分）")
        terms.append(f"挑战剩余 {current['countdown'] // 60} 分钟")
        terms.append("需要连胜，已保留原任务" if streak else "未核实完整条件，已保留原任务")
    if type(metrics.get("challenges_completed")) is int:
        terms.append(f"已完成 {metrics['challenges_completed']} 条")
    objectives = {"loot_gold": "掠夺金币", "loot_elixir": "掠夺圣水", "destruction": "累计摧毁率"}
    cards = metrics.get("candidates")
    if isinstance(metrics.get("challenge"), dict):
        cards = {"当前挑战": metrics["challenge"]}
    if isinstance(cards, dict):
        for key, card in cards.items():
            if isinstance(card, dict) and isinstance(card.get("objective"), str) and card["objective"] in objectives:
                terms.append(f"{key} {objectives[card['objective']]} {card.get('target')}（{card.get('points')} 分）")
    return " · ".join(terms)


def target_text(task):
    g = task.goal
    if task.kind == "clan_games":
        mode = GAMES_MODES[task.games_mode]
        if task.games_mode == "read_only":
            return mode
        target = "本期个人上限" if task.personal_target is None else f"{task.personal_target:,} 分"
        return f"{mode} · 个人目标 {target}"
    if task.event_track:
        return f"战场寻宝 · 累计 {g.target} 个"
    if task.kind != "resources":
        return {"collect": "收集并核账", "train": "只读检查", "request": "仅免费"}.get(task.kind, "按配置")
    conditions = [f"{NAMES[k]} ≥ {v:,}" for k, v in g.resource_targets.items()]
    conditions.extend(NAMES[k] + "满仓" for k in g.full_resources)
    return (" 或 " if g.match_any else " 且 ").join(conditions) or f"打够 {g.battles or task.max_battles} 场"
