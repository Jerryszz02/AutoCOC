"""Guard Clan Games at the daily queue boundary. Never issue game input here."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
import time

from .errors import FlowError
from .reporting import TaskResult
from .single_round import PRICE, read_inventory


def check_advice_budget(session):
    """Do not commit a challenge or pay for a scout with no advice left."""
    from .deepseek_client import RESERVE_CNY, get_client
    ai = session.config.hybrid_ai
    if (session.config.battle.strategy != "edrag_hybrid" or not ai.battle_enabled
            or not ai.strict_scout_names or getattr(session, "live_timeline", False) is not True):
        raise FlowError("DeepSeek 战前固定计划未就绪")
    allowance = getattr(session, "desktop_allowance", None)
    if allowance is not None:
        allowance.check()
    client = get_client(session)
    # Include in-flight and cancelled requests, as the shared client does.
    with client._lock:
        if client._blocked or (client._current is not None and not client._current._finished.is_set()):
            raise FlowError("DeepSeek advice blocked or still pending")
        required = len(client._seen) + 1
    if required > ai.max_requests or required * RESERVE_CNY > Decimal(str(ai.max_cost_cny)):
        raise FlowError("Insufficient DeepSeek battle advice budget")


def games_task(runner, session, task, started, stats, execute_battle):
    from .clan_games import run_clan_games

    evidence = []
    battle_ids = []
    accepted = 0
    blocked = False
    in_battle = False
    remaining = session.config.stop.max_runs - stats.battles_completed
    task = replace(task, max_battles=min(remaining, task.max_battles))
    deadline = min(session.deadline, started + task.max_duration_sec)
    session.task_deadline = deadline
    session.boundary = None
    session.goal_progress = {"games_mode": task.games_mode, "personal_target": task.personal_target}

    def checkpoint():
        runner._check_stop()
        session.check_device()
        session.pending.check()
        if blocked or time.monotonic() >= deadline:
            raise FlowError("Clan Games stopped or expired")

    def home():
        checkpoint()
        frame = session.observe("clan-games-home")
        evidence.append(frame.screenshot_path)
        if (read_inventory(session, frame, evidence) != runner.balance
                or runner.balance["gems"] != runner.initial["gems"]):
            raise FlowError("Inventory changed outside a verified battle")
        checkpoint()

    def require_budget():
        checkpoint()
        if (not session.config.hybrid_ai.activity_enabled or task.games_mode == "read_only"
                or session.searches_left < 1
                or runner.balance["gold"] < PRICE or len(battle_ids) >= task.max_battles
                or stats.battles_completed >= session.config.stop.max_runs
                or deadline - time.monotonic() < session.config.runtime.task_timeout_sec):
            raise FlowError("Insufficient Clan Games battle budget")
        check_advice_budget(session)

    def before_begin(action):
        nonlocal accepted
        if in_battle and action == "battle":
            return
        require_budget()
        limit = task.max_challenges if task.games_mode == "continuous" else 1
        if (in_battle or action != "clan_games_accept" or task.games_mode not in {"accept_one", "continuous"}
                or accepted >= limit):
            raise FlowError("Clan Games acceptance not authorized")
        accepted += 1

    def battle():
        nonlocal blocked, in_battle
        try:
            home()
            require_budget()
            in_battle = True
            result, settled = execute_battle(task, len(battle_ids), deepcopy(session.goal_progress))
            if not settled or result.status != "succeeded":
                raise FlowError(f"Clan Games battle unconfirmed: {result.reason}")
            battle_ids.append(result.metrics["battle_id"])
            checkpoint()
            return deepcopy(result.metrics)
        except (Exception, KeyboardInterrupt):
            # Do not allow another attempt even if the controller catches the exception.
            blocked = True
            raise
        finally:
            in_battle = False
            session.task_deadline = deadline
            session.progress_callback = None

    home()
    session.pending.before_begin = before_begin
    try:
        receipt = run_clan_games(session, task, battle=battle, evidence=evidence)
        if not isinstance(receipt, dict) or receipt.get("status") not in ("succeeded", "skipped", "failed"):
            raise FlowError("Invalid Clan Games receipt")
        status = receipt["status"]
        reason = receipt.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise FlowError("Missing Clan Games stop reason")
        if status != "failed":
            home()
            challenges = receipt.get("challenges_completed")
            score = receipt.get("personal_score")
            if (type(receipt.get("battles")) is not int or receipt["battles"] != len(battle_ids)
                    or type(challenges) is not int or not 0 <= challenges <= task.max_challenges
                    or task.games_mode != "continuous" and challenges > 1
                    or score is not None and (type(score) is not int or score < 0)
                    or challenges and score is None or receipt.get("returned_home", True) is not True
                    or status == "succeeded" and task.games_mode != "read_only" and score is None):
                raise FlowError("Inconsistent Clan Games progress or battle count")
        return TaskResult(task.id, status, reason, evidence=evidence,
                          elapsed_sec=time.monotonic() - started,
                          metrics={**receipt, "receipt_kind": "clan_games", "battle_ids": battle_ids,
                                   "returned_home": status != "failed", "games_mode": task.games_mode})
    except FlowError as exc:
        return TaskResult(task.id, "failed", str(exc), evidence=evidence,
                          elapsed_sec=time.monotonic() - started,
                          metrics={"receipt_kind": "clan_games", "battle_ids": battle_ids,
                                   "games_mode": task.games_mode, "pending": session.pending.action})
    finally:
        blocked = True
        session.pending.before_begin = None
