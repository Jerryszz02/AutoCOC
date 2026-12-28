"""Clan Games queue entry point. No payment, refresh, abandonment or reward inputs.

run_clan_games(session, task, *, battle, evidence) -> dict. battle() returns
one reconciled Home receipt or raises. Use the same RoundSession and pending
marker as daily. Activity model pages: board/detail/active/completed/other.
C1..Cn refer to calibrated, local OCR regions in this frame only. Each card
has id, village=home, mode=multiplayer, objective=loot_gold/loot_elixir/
destruction, cumulative=True, target, points, duration_sec, requires_win=False.
"""
from __future__ import annotations

import time
from uuid import uuid4

from .clan_games_navigation import Navigator
from .clan_games_scene import Profile, relative
from .errors import FlowError


def _client(session):
    from .deepseek_client import get_client
    return get_client(session)


def _stable(nav, previous):
    frame, current = nav.reread()
    if (previous.signature() != current.signature()
            or previous.remaining is not None and current.remaining > previous.remaining
            or previous.countdown is not None and current.countdown > previous.countdown):
        raise FlowError("Games page changed during verification")
    return frame, current


def _check_model(result, reading, candidates):
    if result["page"] != reading.page:
        raise FlowError("Activity model and local page disagree")
    checked = set()
    for card in result["cards"]:
        key = card["id"]
        if key not in candidates or key in checked:
            raise FlowError("Unexpected model card")
        for name, expected in candidates[key].wire().items():
            if type(card.get(name)) is not type(expected) or card[name] != expected:
                raise FlowError("Model challenge conditions disagree with OCR")
        checked.add(key)
    choice = result["choice"]
    if (choice is not None and choice not in checked) or checked != set(candidates):
        raise FlowError("Missing or unverified model choice")
    return choice


class _Run:
    def __init__(self, session, task, battle, evidence):
        self.session, self.task, self.battle = session, task, battle
        self.profile = Profile.load(session)
        self.nav = Navigator(session, self.profile, evidence)
        self.ai = getattr(getattr(session.config, "hybrid_ai", None), "activity_enabled", False) is True
        self.deadline = min(session.deadline, session.task_deadline, time.monotonic() + task.max_duration_sec)
        self.completed = self.battles = self.accepted = self.stalled = 0
        self.history = []
        self.target = task.personal_target
        self.challenge_target = task.goal.target

    def finish(self, frame, reading, status, reason):
        if frame is not None:
            self.nav.close(frame)
        self.session.pending.check()
        return dict(status=status, reason=reason, personal_score=reading.score, personal_cap=reading.cap,
                    initial_score=self.initial_score, personal_target=self.target,
                    challenges_completed=self.completed, challenges_accepted=self.accepted,
                    battles=self.battles, page=reading.page, remaining_sec=reading.remaining,
                    challenge_remaining_sec=reading.countdown, progress=reading.progress,
                    challenge=reading.challenge.wire() if reading.challenge else None,
                    candidates={k: c.wire() for k, c in reading.cards}, history=self.history,
                    returned_home=True, calibrated=self.profile is not None)

    def budget(self, reading):
        self.session.check_deadline()
        available = min(self.task.max_battles - self.battles, self.session.searches_left)
        remaining = min(self.deadline - time.monotonic(), self.profile.ends_at - time.time(),
                        reading.remaining, reading.countdown or reading.remaining)
        return max(0, available), max(0, int(remaining))

    def estimate(self, card, reading):
        estimate = self.profile.estimates.get(card.objective)
        if not estimate or self.challenge_target not in (None, card.target):
            return None
        quantity, per_battle = estimate
        needed = (card.target + quantity - 1) // quantity
        count, remaining = self.budget(reading)
        total = needed * max(290, per_battle, self.session.config.runtime.task_timeout_sec) + 60
        return total if needed <= count and total < min(remaining, card.duration_sec) else None

    def model(self, frame, reading, candidates, *, inspect=False):
        count, remaining = self.budget(reading)
        deadline = min(self.deadline, self.session.task_deadline, time.monotonic() + min(20, remaining))
        if deadline <= time.monotonic():
            raise FlowError("Games advice deadline exceeded")
        inputs = {}
        for key, card in candidates.items():
            box = self.profile.slots[key] if reading.page == "board" else self.profile.boxes["challenge"]
            inputs[key] = {**card.wire(), "bbox": relative(box)}
            if reading.page == "board" and (estimate := self.estimate(card, reading)):
                inputs[key]["estimated_sec"] = estimate
        result = _client(self.session).choose_activity(
            image_path=frame.screenshot_path, roi=relative(self.profile.boxes["model"]),
            candidates=inputs, context=dict(read_only=inspect, remaining_battles=count,
                                           remaining_points=max(0, self.target - reading.score),
                                           remaining_sec=remaining),
            request_id=uuid4().hex, deadline=deadline)
        self.session.check_deadline()
        if time.monotonic() >= deadline:
            raise FlowError("Late games model response")
        choice = _check_model(result, reading, candidates)
        if reading.page in {"detail", "active"} and result["reason"] not in {"verified", "read_only"}:
            raise FlowError("Unconfirmed activity conditions")
        if inspect and choice is not None:
            raise FlowError("Unexpected model choice during inspection")
        self.history.append(dict(page=reading.page, choice=choice,
                                 estimates={k: v.get("estimated_sec") for k, v in inputs.items()},
                                 reason=result["reason"]))
        return choice

    def select(self, frame, reading):
        eligible = {key: c for key, c in reading.cards if self.estimate(c, reading)}
        if not eligible:
            return None
        key = self.model(frame, reading, eligible)
        if not key:
            return None
        frame, reading = _stable(self.nav, reading)
        selected = eligible[key]
        if not self.estimate(selected, reading):
            raise FlowError("Games budget changed before inspection")
        frame, detail = self.nav.detail(frame, key, reading)
        if (detail.page != "detail" or detail.challenge != selected or detail.score != reading.score
                or detail.cap != reading.cap):
            raise FlowError("Selected challenge changed; no acceptance")
        self.model(frame, detail, {key: selected}, inspect=True)
        frame, detail = _stable(self.nav, detail)

        def check_budget():
            if not self.estimate(selected, detail):
                raise FlowError("Insufficient budget before challenge acceptance")

        self.session.event("games_accept_intent", challenge=selected.wire(),
                           personal_score=detail.score, frame=str(frame.screenshot_path))
        frame, active = self.nav.accept(frame, detail, check_budget)
        self.accepted += 1
        return frame, active

    def open(self):
        self.session.pending.check()
        frame = self.nav.open()
        reading = self.nav.read(frame)
        return _stable(self.nav, reading)

    def after_battle(self, before, started, receipt):
        self.session.pending.check()
        frame = self.nav.open()
        after = self.nav.read(frame)
        # The counter or personal score may update one frame after the panel.
        # Only the unchanged old state and the exact pending completion may lag.
        for _ in range(3):
            if (after.cap != before.cap or after.score != before.score
                    or after.page not in {"board", "completed", "active"}
                    or after.page != "board" and after.challenge != before.challenge
                    or after.page == "active" and after.progress != before.progress):
                break
            frame, after = self.nav.reread()
        frame, after = _stable(self.nav, after)
        if after.cap != before.cap or after.score is None:
            raise FlowError("Games period or score unconfirmed after battle")
        delta = after.score - before.score
        if after.page == "active":
            if (after.challenge != before.challenge or after.progress < before.progress or delta != 0
                    or after.countdown > before.countdown
                    or abs(before.countdown - after.countdown - (time.monotonic() - started)) > 65):
                raise FlowError("Games challenge, timer or progress changed unexpectedly")
            self.stalled = self.stalled + 1 if before.progress == after.progress else 0
        elif after.page in {"board", "completed"}:
            if ((after.page == "completed" and after.challenge != before.challenge)
                    or delta != min(before.challenge.points, before.cap - before.score) or delta <= 0):
                raise FlowError("Challenge disappeared without verified personal points")
            self.completed += 1
            self.stalled = 0
        else:
            raise FlowError("No verified games outcome")
        entry = dict(battle_id=receipt.get("battle_id"), challenge=before.challenge.wire(),
                     before=before.progress, after=after.progress, score_before=before.score,
                     score_after=after.score, points_added=delta)
        self.history.append(entry)
        self.session.event("games_battle_verified", **entry)
        return frame, after

    def run(self):
        mode = self.task.games_mode
        frame, reading = self.open()
        self.initial_score = reading.score
        self.initial_cap = reading.cap
        if self.profile is None:
            # The icon board has an independently verifiable personal score
            # and timer. A successful read grants no challenge permissions.
            if mode == "read_only":
                from .clan_games_scene import observed_board, observed_progress, red_counter
                observed = observed_board(frame)
                if (observed is not None and observed == reading and reading.score is not None
                        and reading.cap is not None and reading.remaining and reading.remaining > 0):
                    progress = observed_progress(frame)
                    fresh, checked = _stable(self.nav, reading)
                    if (observed_board(fresh) != checked or observed_progress(fresh) != progress
                            or checked.page == "active" and not progress):
                        raise FlowError("Inconsistent observed games progress")
                    if checked.page == "red_card":
                        red = red_counter(fresh)
                        if not red or red_counter(frame) != red:
                            raise FlowError("Inconsistent inactive card counter")
                    detail = self.nav.read_current(fresh, checked, progress) if progress else None
                    receipt = self.finish(None if detail else fresh, checked, "succeeded", "board_read")
                    receipt.update(read_scope="observed_counters", progress_target=progress[1] if progress else None)
                    if checked.page == "red_card":
                        receipt.update(ineligible_reason="red_card", inactive_counter=list(red))
                    if detail:
                        receipt.update(observed_task=detail, challenge_remaining_sec=detail["countdown"],
                                       ineligible_reason=("requires_win_streak" if detail["objective"] == "win_streak"
                                                          else "unsupported_active_challenge"))
                    return receipt
            return self.finish(frame, reading, "skipped", "calibration_required")
        if reading.page in {"ineligible", "closed", "rewards", "expired", "unsupported"}:
            return self.finish(frame, reading, "skipped", reading.page)
        if reading.page == "detail":
            raise FlowError("Unexpected open challenge detail")
        if self.target is None:
            self.target = self.initial_cap
        if self.target > self.initial_cap:
            return self.finish(frame, reading, "failed", "target_exceeds_personal_cap")
        if mode == "read_only":
            if self.ai:
                cards = dict(reading.cards) if reading.page == "board" else {"C1": reading.challenge}
                self.model(frame, reading, cards, inspect=True)
            return self.finish(frame, reading, "succeeded", "board_read")
        if reading.score >= self.target:
            return self.finish(frame, reading, "succeeded", "personal_target_reached")
        if not (self.ai and self.profile.actions):
            return self.finish(frame, reading, "skipped", "activity_or_actions_disabled")

        if getattr(self.session, "campaign_trial", False) is True and reading.page == "active":
            # Each comparison step owns exactly one battle. Never commit a
            # different challenge or spend a scout on a multi-battle estimate.
            estimate = self.profile.estimates.get(reading.challenge.objective)
            count, remaining = self.budget(reading)
            if (mode != "current" or not estimate or count != 1
                    or type(reading.progress) is not int
                    or not 0 < reading.challenge.target-reading.progress <= estimate[0]
                    or remaining <= max(290, estimate[1], self.session.config.runtime.task_timeout_sec)+60):
                return self.finish(frame, reading, "skipped", "challenge_outside_trial")

        while True:
            if reading.page == "board":
                if mode == "current":
                    return self.finish(frame, reading, "skipped", "no_active_challenge")
                selected = self.select(frame, reading)
                if selected is None:
                    return self.finish(frame, reading, "skipped", "no_feasible_challenge")
                frame, reading = selected
            elif reading.page == "active":
                # Verify existing conditions once. Do not re-send identical OCR after every battle.
                if self.challenge_target not in (None, reading.challenge.target):
                    return self.finish(frame, reading, "skipped", "challenge_target_mismatch")
                if self.battles == 0:
                    self.model(frame, reading, {"C1": reading.challenge}, inspect=True)
                    frame, reading = _stable(self.nav, reading)
            else:
                return self.finish(frame, reading, "skipped", "no_board_available")

            started = time.monotonic()
            self.nav.close(frame)
            self.session.pending.check()
            count, remaining = self.budget(reading)
            reserve = max(320, self.session.config.runtime.task_timeout_sec)
            if count < 1 or remaining <= reserve + time.monotonic() - started:
                return self.finish(None, reading, "skipped", "battle_budget_insufficient")
            self.session.goal_progress = dict(games_mode=mode, personal_target=self.target,
                                              personal_score=reading.score, challenge=reading.challenge.wire(),
                                              progress=reading.progress)
            receipt = self.battle()
            if (not isinstance(receipt, dict) or receipt.get("returned_home") is not True
                    or receipt.get("inventory_reconciled") is not True
                    or type(receipt.get("rounds_completed")) is not int or receipt["rounds_completed"] != 1):
                raise FlowError("Missing reconciled battle receipt")
            self.battles += 1
            frame, reading = self.after_battle(reading, started, receipt)
            if reading.score >= self.target:
                return self.finish(frame, reading, "succeeded", "personal_target_reached")
            if self.stalled >= self.task.max_stalled_battles:
                return self.finish(frame, reading, "failed", "challenge_stalled")
            if reading.page != "active":
                if mode != "continuous":
                    return self.finish(frame, reading, "succeeded", "challenge_completed")
                if self.completed >= self.task.max_challenges:
                    return self.finish(frame, reading, "skipped", "challenge_limit")
                if reading.page == "completed":
                    self.nav.close(frame)
                    score = reading.score
                    frame, reading = self.open()
                    if reading.page != "board" or reading.score != score or reading.cap != self.initial_cap:
                        raise FlowError("Next games board not verified")


def run_clan_games(session, task, *, battle, evidence):
    """Run under daily's device lock. Never recover by retrying an input or battle."""
    if (task.kind != "clan_games" or task.games_mode not in {"read_only", "current", "accept_one", "continuous"}
            or session.client_version != "19.32.21" or session.config.runtime.dry_run
            or getattr(session, "single_round", False) is not True):
        raise FlowError("Unsupported games task or session")
    session.check_device()
    session.pending.check()
    return _Run(session, task, battle, evidence).run()
