"""Named local routines and a shared, side-effect-free run preview."""
from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

from .errors import ConfigError
from .routine_config import routine_from_dict, routine_to_dict

NAMES = {"gold": "金币", "elixir": "圣水", "dark_elixir": "黑油"}
HYBRID = "edrag_hybrid"
HYBRID_LABEL = "雷龙清边（战前 DeepSeek）"
GAMES_MODES = {
    "": "旧版适配器（已接任务）",
    "read_only": "只读任务板",
    "current": "续做已接挑战",
    "accept_one": "单次接取",
    "continuous": "连续接取至目标",
}
ACCEPT_RISK = "首次接取会占用参赛名额并绑定本期部落。仅考虑主村普通对战累计掠夺金币、圣水或摧毁率且无需获胜的挑战。"


def supports_hybrid_battle(task):
    return task.kind == "resources" or (task.kind == "clan_games" and task.games_mode not in ("", "read_only"))


def ai_notice(ai):
    def permission(enabled):
        return "已授权" if enabled else "未授权"

    return (f"DeepSeek  ·  战前选边{permission(ai.battle_enabled)}  ·  竞赛识别{permission(ai.activity_enabled)}"
            f"  ·  每轮共用上限 {ai.max_requests} 次 / {ai.max_cost_cny:g} 元\n"
            "仅主配置 [hybrid_ai] 可授权。实机可能发送脱敏阵图或编号卡片、任务文字和必要数值并产生费用。"
            + ("战前公开名称严格遮挡。" if ai.strict_scout_names else "战前侦察裁片可能保留公开名称或徽章。")
            + "离线预演不外发。实机自动操作有封号风险。")


def read_plan(path: Path):
    import tomllib
    text = path.read_text("utf-8-sig")
    data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
    plan = routine_from_dict(data.get("routine", data) if isinstance(data, dict) else data)

    return resolve_files(plan, path.parent)


def resolve_files(plan, directory):
    def absolute(value):
        return str((directory / value).resolve()) if value else ""

    return replace(plan, tasks=tuple(replace(t, strategy_file=absolute(t.strategy_file),
        goal=replace(t.goal, adapter_path=absolute(t.goal.adapter_path))) for t in plan.tasks))


def load_library(path):
    if not path.exists():
        return {}
    payload = json.loads(path.read_text("utf8"))
    if not isinstance(payload, dict):
        raise ConfigError("方案库必须是以方案名称为键的对象")
    plans = {name: routine_from_dict(data) for name, data in payload.items()}
    if any(name != plan.name for name, plan in plans.items()):
        raise ConfigError("方案库名称与方案内容不一致")
    return plans


def save_library(path, plans):
    payload = {name: routine_to_dict(plan) for name, plan in plans.items()}
    temp = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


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
    if task.kind == "donate":
        return "已暂停"
    if task.kind == "clan_games":
        mode = GAMES_MODES[task.games_mode]
        if not task.games_mode:
            return mode + (f" · 单条挑战目标 {g.target}" if g.target is not None else "")
        target = "本期个人上限" if task.personal_target is None else f"{task.personal_target:,} 分"
        return f"{mode} · 个人目标 {target}"
    if task.event_track:
        return f"战场寻宝 · 累计 {g.target} 个"
    if task.kind != "resources":
        return {"collect": "收集并核账", "train": "只读检查", "request": "仅免费"}.get(task.kind, "按配置")
    conditions = [f"{NAMES[k]} ≥ {v:,}" for k, v in g.resource_targets.items()]
    conditions.extend(NAMES[k] + "满仓" for k in g.full_resources)
    return (" 或 " if g.match_any else " 且 ").join(conditions) or f"打够 {g.battles or task.max_battles} 场"


def preview(plan, ai=None, *, max_runs=None):
    from .desktop import TASK_LABELS
    from .single_round import PRICE
    plan.validate()
    active = [t for t in plan.tasks if t.enabled and t.kind != "donate"]
    cap = min(plan.max_searches, plan.max_gold // PRICE)
    searches = min(cap, sum(t.max_searches * min(t.max_battles, t.goal.battles or t.max_battles)
                            for t in active if supports_hybrid_battle(t)))
    lines = [f"{plan.name}   ·   v{plan.version}   ·   {plan.max_duration_sec / 60:g} 分钟",
             f"最多搜敌 {searches} 次   /   {searches * PRICE:,} 金币"]
    if searches and max_runs is not None and any(t.games_mode or t.strategy == HYBRID for t in active):
        lines.append(f"整轮战斗上限 {max_runs} 场 · 搜敌预算 {plan.max_searches} 次 / {plan.max_gold:,} 金币")
    for i, t in enumerate(active, 1):
        lines.append(f"{i:02}   {TASK_LABELS[t.kind]}    {target_text(t)}")
        if t.games_mode:
            if t.games_mode == "read_only":
                if not t.stop_on_goal and any(supports_hybrid_battle(a) for a in active[i:]):
                    lines.append("       只读仅限此项，后续战斗可能付费搜敌")
                lines.append("       不接取、不开战 · 可核对已接挑战详情" + (" · 读板成功后结束整轮" if t.stop_on_goal else ""))
            else:
                if t.games_mode in ("accept_one", "continuous"):
                    lines.append("       " + ACCEPT_RISK)
                else:
                    lines.append("       不接新挑战")
                limit = t.max_challenges if t.games_mode == "continuous" else 1
                lines.append(f"       最多 {limit} 条挑战 · 连续 {t.max_stalled_battles} 场无进展停止")
            if t.goal.target is not None:
                lines.append(f"       单条挑战目标 {t.goal.target}")
        if t.strategy == "event_line":
            lines.append("       只投战斗栏额外赠送的一组兵，沿左上边划一次。常规配兵不变。")
            lines.append("       搜敌扣费后才能确认是否有赠兵。识别不清就停，不换对手。")
        elif supports_hybrid_battle(t):
            strategy = HYBRID_LABEL if t.strategy == HYBRID else "单边投放"
            lines.append(f"       {strategy} · 上限 {t.max_battles} 场 / {t.max_duration_sec / 60:g} 分钟"
                         f" · 每场最多 {min(cap, t.max_searches)} 次搜敌")
            lines.append("       达标结束整轮" if t.stop_on_goal else "       达标并安全回村后继续下一项")
    if any(t.games_mode or t.strategy == HYBRID for t in active):
        if ai is not None:
            lines.append(ai_notice(ai))
        if any(t.games_mode for t in active):
            lines.append("离线无法确定本期分数、已接挑战或可选卡片。")
    return "\n".join(lines)
