"""Run resource battles and verify deployment, settlement, and return inventory."""

from __future__ import annotations

from datetime import datetime
import hashlib
import math
from pathlib import Path
import time

from .errors import AutoCOCError, CapabilityUnavailable, DeploymentError, FlowError
from .flow import return_to_village
from .reporting import TaskResult
from .resource_capacity import read_resource_capacity
from .scene import SceneSnapshot
from .session import GameSession


RESOURCES = ("gold", "elixir", "dark_elixir")


def inspect_army(session: GameSession) -> TaskResult:
    """Inspect the displayed recipe; clan capacity does not prove received troops."""
    started_at, started = datetime.now(), time.monotonic()
    evidence: list[Path] = []
    metrics: dict[str, object] = {}
    status, reason = "failed", "army_inspection_incomplete"
    try:
        home = return_to_village(session)
        evidence.append(home.screenshot_path)
        from .army_navigation import open_current_army
        army_frame = open_current_army(session, home, evidence)
        evidence.append(army_frame.screenshot_path)
        if getattr(session, "single_round", False) is True:
            from .single_round import verify_army
            army_frame, army = verify_army(session, army_frame, evidence)
            metrics.update(army)
        else:
            metrics.update(_read_army(army_frame))
        home = return_to_village(session)
        evidence.append(home.screenshot_path)
        status, reason = "succeeded", "army_recipe_inspected_and_returned_home"
    except AutoCOCError as exc:
        reason = str(exc)
        _retain_last_frame(session, evidence)
    return TaskResult("train", status, reason, started_at, time.monotonic() - started, evidence, metrics)


def run_battle(session: GameSession) -> TaskResult:
    started_at, started = datetime.now(), time.monotonic()
    prior_battle_reward_receipt = getattr(session, "battle_reward_receipt", None)
    session._battle_reward_run_initial_receipt = prior_battle_reward_receipt
    evidence: list[Path] = []
    searches: list[dict[str, object]] = []
    metrics: dict[str, object] = {
        "searches": searches, "search_count": 0,
        "search_cost_gold": 0, "confirmed_search_cost_gold": 0,
        "search_cost_elixir": 0, "search_cost_dark_elixir": 0,
        "deployment": None, "settlement_observed": None, "inventory_reconciled": False,
        "preflight_rejections": [],
    }
    status, reason = "failed", "battle_verification_incomplete"
    settlement_error: str | None = None
    event_line = session.config.battle.strategy == "event_line"

    def progress(phase):
        callback = getattr(session, "progress_callback", None)
        if callable(callback):
            callback(phase)
    metrics["strategy"] = session.config.battle.strategy
    try:
        from .single_round import read_inventory, verify_army
        from .hybrid_battle import preview_input, retry_preview

        if (getattr(session, "single_round", False) is not True
                or getattr(session, "live_timeline", False) is not True
                or session.native is None):
            raise FlowError("Battle requires a verified current session")
        if event_line:
            from .event_line import check_profile, deploy
            check_profile(session)
        elif (session.config.battle.strategy == "edrag_hybrid"
              and session.config.hybrid_ai.battle_enabled is True
              and session.config.hybrid_ai.strict_scout_names is True):
            from .live_battle import deploy
        else:
            raise FlowError("Battle requires an explicitly enabled DeepSeek plan")
        home = return_to_village(session)
        if home.observations.get("village_type") == "builder_base":
            raise CapabilityUnavailable("Main Home Village is required")
        evidence.append(home.screenshot_path)
        if read_inventory(session, home, evidence) != session.expected_balance:
            raise FlowError("Pre-search inventory changed")
        home = session.last_snapshot
        before = _inventory(home)
        metrics["resources_before"] = before
        session.click(home, "attack")
        menu = session.wait_for({"search"}, timeout_sec=30, label="battle-menu")
        evidence.append(menu.screenshot_path)
        pending_cost = _search_price(menu)
        session.validate_price(menu, 0, before["gold"])
        session.click(menu, "find_match_regular")
        army_frame = session.wait_for({"training"}, timeout_sec=45, label="battle-army-confirmation")
        evidence.append(army_frame.screenshot_path)
        army_frame, army = verify_army(session, army_frame, evidence)
        metrics["army"] = army

        total_search_cost = 0
        session.reserve_search(pending_cost, 0)
        metrics["search_cost_gold"] = None
        session.click(army_frame, "attack")
        progress("等待侦察画面")
        scout = _next_candidate(session)
        try:
            while True:
                evidence.append(scout.screenshot_path)
                total_search_cost += pending_cost
                metrics["search_cost_gold"] = total_search_cost
                metrics["confirmed_search_cost_gold"] = total_search_cost
                search = dict(candidate=len(searches) + 1, frame=str(scout.screenshot_path),
                              search_cost_gold=pending_cost)
                searches.append(search)
                metrics["search_count"] = len(searches)
                screened_at = time.monotonic()
                session.event("battle_candidate", **search)
                scout.observations["expected_army_manifest"] = army["recipe"]["manifest"]
                progress("核对活动赠兵" if event_line else "DeepSeek 战前规划")
                try:
                    deployed = deploy(session, scout, session.hybrid_previous_scout, screened_at=screened_at)
                    break
                except DeploymentError as rejected:
                    partial = rejected.partial_receipt
                    # A failed or undecidable request can never spend the next search.
                    if (event_line or partial.get("decision") != "skip"
                            or partial.get("retryable") is not True or partial.get("attempted_placements") != 0):
                        raise
                    rejection = dict(**search, skipped=True, reason=str(rejected),
                                     decision_sec=partial["decision_sec"],
                                     decision_window_sec=partial["decision_window_sec"],
                                     evidence=list(partial["evidence"]))
                    search["preflight_rejection"] = rejection
                    metrics["preflight_rejections"].append(rejection)
                    session.event("battle_preflight_rejected", **rejection)
                    if len(searches) >= session.config.battle.max_searches or session.searches_left <= 0:
                        raise
                    fresh = retry_preview(session, session.last_snapshot, partial, evidence)
                    pending_cost = _search_price(fresh)
                    session.validate_price(fresh, total_search_cost, before["gold"])
                    session.reserve_search(pending_cost, total_search_cost)
                    metrics["search_cost_gold"] = None
                    metrics["next_search_cost_unconfirmed"] = True
                    preview_input(session, fresh, "next", partial["expires"])
                    scout = _next_candidate(session, previous=fresh)
                    metrics["next_search_cost_unconfirmed"] = False
        except DeploymentError as exc:
            metrics["deployment"] = exc.partial_receipt
            if exc.partial_receipt.get("interruption") == "account_in_use":
                raise
            last = session.last_snapshot
            units = exc.partial_receipt.get("deployed_units")
            issued = exc.partial_receipt.get("issued_placements", 0)
            offensive = exc.partial_receipt.get("offensive_actions", units)
            verified_partial = exc.partial_receipt.get("verified") is True and type(offensive) is int and offensive > 0
            attempted = exc.partial_receipt.get("attempted_placements", 0)
            attempted_deployment = (type(issued) is int and issued > 0 or
                              type(attempted) is int and attempted > 0)
            if not attempted_deployment and not verified_partial:
                # Freezing may consume the preview without placing anything.
                # The old scout cannot authorize an exit after that delay.
                metrics["deployment_error"] = str(exc)
                try:
                    current = session.observe("battle-failure-check")
                    evidence.append(current.screenshot_path)
                    if current.scene == "enemy_village":
                        from .hybrid_battle import cleanup_view
                        current = cleanup_view(session, current, exc.partial_receipt, evidence)
                    if current.scene == "enemy_village":
                        _require_scene(current, {"enemy_village"})
                        _leave_scout(session, current)
                        home = return_to_village(session)
                        evidence.append(home.screenshot_path)
                        metrics["returned_home"] = True
                    elif current.scene in {"battle", "settlement"}:
                        _require_scene(current, {"battle", "settlement"})
                        last = current
                    else:
                        raise FlowError("Battle failure scene is not verified for cleanup")
                except AutoCOCError as recovery_error:
                    metrics["deployment_recovery_error"] = str(recovery_error)
                    raise exc
                if metrics.get("returned_home") is True:
                    no_event_swipe = (event_line and attempted == issued == units == offensive == 0
                                      and not session._uncertain_input)
                    skipped = (exc.partial_receipt.get("decision") == "skip"
                               and exc.partial_receipt.get("retryable") is True and attempted == issued == 0)
                    if (not event_line and exc.partial_receipt.get("decision") == "unknown"
                            and attempted == issued == units == offensive == 0 and not session._uncertain_input):
                        return TaskResult("battle", "limited", "model_undecided",
                                          started_at, time.monotonic() - started, evidence, metrics)
                    if ((no_event_swipe or skipped)
                            and len(searches) >= session.config.battle.max_searches):
                        # No field input. The daily wrapper independently checks
                        # the exact paid search delta before clearing its marker.
                        return TaskResult("battle", "limited", "search_limit_reached_without_target",
                                          started_at, time.monotonic() - started, evidence, metrics)
                    raise
            # Preparation can consume the preview timer before any placement.
            # A positively observed battle still needs settlement/home cleanup;
            # it never makes this failed deployment a successful receipt.
            expired_preview = (last is not None and last.scene in {"battle", "settlement"}
                               and math.isfinite(last.confidence) and last.confidence >= .8)
            if (last is None or not (verified_partial or attempted_deployment or expired_preview)
                    or last.scene not in {"enemy_village", "battle", "settlement"}):
                raise
            # A partial attack still needs its result recorded and a safe return
            # home. Do not replay deployment actions after an uncertain result.
            deployed = last
            deployed.observations["deployment"] = exc.partial_receipt
            metrics["deployment_error"] = str(exc)
        evidence.append(deployed.screenshot_path)
        deployment = deployed.observations.get("deployment")
        metrics["deployment"] = deployment
        _require_scene(deployed, {"enemy_village", "battle", "settlement"})
        cleanup_only = "deployment_error" in metrics
        if not isinstance(deployment, dict) or not cleanup_only and deployment.get("verified") is not True:
            raise FlowError("Deployment has no verified receipt")
        positive_actions = deployment.get("offensive_actions")
        if (type(positive_actions) is not int or positive_actions < 0
                or positive_actions == 0 and not cleanup_only):
            raise FlowError("No positive troop deployment was verified")
        deployment_evidence = deployment.get("evidence")
        if not isinstance(deployment_evidence, list) or not deployment_evidence:
            raise FlowError("Deployment receipt has no screenshot evidence")
        evidence.extend(Path(path) for path in deployment_evidence)

        progress("等待结算" if deployment.get("completed") is True
                 else "投放核验失败，等待结算")
        settlement_timeout = session.config.battle.settlement_timeout_sec or session.config.battle.deploy_timeout_sec
        settlement_frame = deployed if deployed.scene == "settlement" else session.wait_for(
            {"settlement"}, timeout_sec=settlement_timeout + (35 if cleanup_only else 0), label="battle-settlement",
            purpose="settlement", poll_interval_sec=5)
        settlement = None
        reads: list[dict[str, object]] = []
        metrics["settlement_reads"] = reads
        read_started = time.monotonic()
        read_deadline = read_started + 35
        prior_settlement = None
        stable_result = False
        max_settlement_reads = 12
        for attempt in range(max_settlement_reads):  # Every reread must be a new saved frame.
            if settlement_frame.screenshot_path not in evidence:
                evidence.append(settlement_frame.screenshot_path)
            observed = settlement_frame.observations.get("settlement")
            metrics["settlement_observed"] = observed
            reading = {"frame": str(settlement_frame.screenshot_path), "scene": settlement_frame.scene,
                       "settlement": observed, "elapsed_sec": time.monotonic() - read_started,
                       "valid": False, "error": None}
            reads.append(reading)
            try:
                session.check_deadline()
                if attempt and time.monotonic() >= read_deadline:
                    raise FlowError("Settlement reread window exceeded")
                settlement = _settlement(settlement_frame)
            except AutoCOCError as exc:
                reading["error"] = str(exc)
                settlement_error = str(exc)
                prior_settlement = None
            else:
                reading["valid"] = True
                # The result screen counts up its percentage and loot after
                # appearing. A single valid OCR read can still be transitional.
                values = (settlement["percentage"], settlement["stars"],
                          tuple(settlement[group][name] for group in ("loot", "bonus")
                                for name in RESOURCES))
                if (prior_settlement is not None and prior_settlement[0] == values
                        and prior_settlement[1] != str(settlement_frame.screenshot_path)):
                    stable_result = True
                    settlement_error = None
                    break
                prior_settlement = (values, str(settlement_frame.screenshot_path))
                settlement_error = "Settlement values have not stabilized"
            if attempt == max_settlement_reads - 1 or time.monotonic() >= read_deadline:
                break
            session.check_deadline()
            time.sleep(min(session.config.runtime.poll_interval_sec, 1, max(0, read_deadline - time.monotonic())))
            session.check_deadline()
            if time.monotonic() >= read_deadline:
                break
            settlement_frame = session.observe("battle-settlement-reread", purpose="settlement")
        metrics["settlement_validation_error"] = settlement_error
        # An unsupported or unstable result can still be left safely through
        # the current positively recognized settlement's return control. It
        # never authorizes a result, reward, or successful task. Never act on
        # an older settlement if the newest observation is another scene.
        session.check_deadline()
        _require_scene(settlement_frame, {"settlement"})
        progress("结算回村")
        check_star_bonus = (getattr(session, "single_round", False) is True
                            and getattr(session, "client_version", None) == "19.32.21"
                            and settlement_error is None and settlement is not None
                            and stable_result and (_verified_stars(settlement) or 0) > 0)
        targets = {"village", "battle_reward"} if check_star_bonus else {"village"}
        if isinstance(settlement_frame.observations.get("battle_reward_claim"), dict):
            # A chest-bearing result has a distinct claim control.  Its free
            # chain must finish on new evidence before the old battle ledger
            # can be reconciled; failed deployment remains failed below.
            if settlement_error is not None or settlement is None or not stable_result:
                raise FlowError(settlement_error or "Battle chest settlement was not stable")
            from .timeline_rewards import finish as finish_claimed_battle_reward
            home_after, metrics["battle_reward"] = finish_claimed_battle_reward(
                session, settlement_frame, evidence)
        else:
            session.click(settlement_frame, "return_home")
            home_after = session.wait_for(targets | {"popup"}, timeout_sec=45, label="battle-return-home")
        if home_after.scene == "popup":
            raise FlowError("Unrecognized popup after battle return")
        if check_star_bonus:
            if home_after.scene == "village":
                # Star Bonus may cover the first HOME frame after the battle.
                evidence.append(home_after.screenshot_path)
                time.sleep(1)
                home_after = session.wait_for(targets, timeout_sec=18,
                                              label="star-bonus-check")
            if home_after.scene == "battle_reward":
                from .star_bonus import finish_star_bonus
                progress("领取胜利之星奖励")
                home_after = finish_star_bonus(session, home_after, evidence, metrics.setdefault("star_bonus", {}))
        evidence.append(home_after.screenshot_path)
        home_after = return_to_village(session, initial_snapshot=home_after)
        if home_after.screenshot_path not in evidence:
            evidence.append(home_after.screenshot_path)
        if isinstance(metrics.get("battle_reward"), dict) and metrics["battle_reward"].get("returned_home") is True:
            metrics["returned_home"] = True
        if not stable_result:
            metrics.update(returned_home=True, rounds_completed=1,
                           resources_after=home_after.observations.get("resources"), victory=None)
            raise FlowError(settlement_error or "Settlement values could not be confirmed stable")
        # A finished battle is independent of whether every planned action or
        # resource reconciliation succeeded. Both its settlement and safe home
        # are now observed; keep that fact even when later checks fail.
        provisional_outcome = _settlement_requires_inventory_reconciliation(settlement)
        observed_stars = None if provisional_outcome else _verified_stars(metrics["settlement_observed"])
        metrics.update(returned_home=True, rounds_completed=1, victory=None)
        if getattr(session, "single_round", False) is True:
            read_inventory(session, home_after, evidence)
            home_after = session.last_snapshot
        metrics["resources_after"] = home_after.observations.get("resources")
        observed = metrics["settlement_observed"] or {}
        after = home_after.observations.get("resources") or {}
        if type(before.get("gems")) is int and type(after.get("gems")) is int and before["gems"] != after["gems"]:
            # Village counters animate from zero on arrival. Confirm a
            # discrepancy from fresh frames before reporting a balance change.
            reads = [{"frame": str(home_after.screenshot_path), "resources": after}]
            metrics["home_resource_reads"] = reads
            for _ in range(3):
                session.check_deadline()
                time.sleep(min(session.config.runtime.poll_interval_sec, 1))
                home_after = session.observe("battle-home-resources")
                evidence.append(home_after.screenshot_path)
                _require_scene(home_after, {"village"})
                after = home_after.observations.get("resources") or {}
                reads.append({"frame": str(home_after.screenshot_path), "resources": after})
                metrics["resources_after"] = after
                if after.get("gems") == before["gems"]:
                    break
            else:
                raise FlowError("Gem balance changed during battle or could not be reverified")
        if settlement_error is None and settlement is not None:
            # A failed deployment can still have an independently verified
            # result and home inventory. Record that ledger evidence before
            # preserving the deployment failure below. Provisional zeros
            # from an absent settlement row become reportable only after
            # the exact resource delta agrees.
            try:
                verified_after = _inventory(home_after)
            except FlowError:
                pass
            else:
                reward = metrics.get("battle_reward")
                current_claim = (isinstance(reward, dict) and reward.get("kind") == "battle_chest_ui"
                                 and reward.get("returned_home") is True
                                 and reward.get("client_version") == "19.32.21"
                                 and reward is getattr(session, "battle_reward_receipt", None)
                                 and reward is not prior_battle_reward_receipt)
                ledger, home_after = _reconcile_return_inventory(
                    session, home_after, before, verified_after, settlement,
                    total_search_cost, evidence,
                    allow_capacity=(not provisional_outcome or
                                    _verified_regular_defeat_allows_capacity(
                                        settlement, getattr(session, "client_version", None),
                                        current_claim=current_claim)),
                    chest_reward=reward or metrics.get("star_bonus"))
                metrics.update(ledger)
        if not metrics["inventory_reconciled"]:
            raise FlowError("Provisional settlement rewards need exact inventory reconciliation" if provisional_outcome
                            else "Battle settlement does not reconcile with return-home inventory")
        for group, prefix in (("loot", "loot"), ("bonus", "bonus")):
            for resource in RESOURCES:
                proof = (observed.get("evidence") or {}).get(group) or {}
                proof = proof.get(resource, proof)
                metrics[f"{prefix}_{resource}"] = (None if not proof or
                                                   proof.get("requires_inventory_reconciliation") and
                                                   not metrics["inventory_reconciled"] else
                                                   (observed.get(group) or {}).get(resource))
        stars = _verified_stars(observed) if provisional_outcome else observed_stars
        metrics.update(stars=stars, percentage=observed.get("percentage"),
                       victory=stars > 0 if type(stars) is int else None)
        if deployment.get("completed") is not True:
            raise FlowError(metrics.get("deployment_error") or "Battle deployment is incomplete")
        session.event("battle_round_verified", settlement_frame=str(settlement_frame.screenshot_path),
                      home_frame=str(home_after.screenshot_path), victory=metrics["victory"])
        return TaskResult("battle", "succeeded", "deployment_settlement_and_return_inventory_verified",
                          started_at, time.monotonic() - started, evidence, metrics)
    except (AutoCOCError, OSError) as exc:
        # Report-storage failure must not discard an already observed settlement
        # and return. The caller still stops on failure while retaining its count.
        if isinstance(exc, CapabilityUnavailable):
            status = "not_supported"
        reason = metrics.get("deployment_error") or settlement_error or str(exc)
        chest_receipt = getattr(session, "battle_reward_receipt", None)
        if (chest_receipt is not prior_battle_reward_receipt and isinstance(chest_receipt, dict)
                and chest_receipt.get("kind") == "battle_chest_ui"):
            metrics["battle_reward"] = chest_receipt
        if settlement_error is not None:
            metrics["settlement_validation_error"] = settlement_error
            if str(exc) != settlement_error:
                metrics["settlement_followup_error"] = str(exc)
        if isinstance(exc, DeploymentError):
            metrics["deployment"] = exc.partial_receipt
            for path in exc.partial_receipt.get("evidence", []):
                if Path(path) not in evidence:
                    evidence.append(Path(path))
        _retain_last_frame(session, evidence)
    return TaskResult("battle", status, reason, started_at, time.monotonic() - started, evidence, metrics)


def _leave_scout(session, scout):
    """Exit an unstarted match only through recognized navigation and an anchored prompt."""
    _require_scene(scout, {"enemy_village"})
    if getattr(session, "allow_scout_exit", True) is False:
        raise FlowError("This session forbids scout exit")
    from .hybrid_battle import preview_input
    preview_input(session, scout, "end_battle")
    current = session.wait_for({"village", "search", "popup"}, timeout_sec=45, label="search-limit-exit")
    if current.scene == "popup":
        prompts = [item for item in current.observations.get("ocr", [])
                   if item.get("confidence", 0) >= .95 and
                   item.get("text", "").replace(" ", "").rstrip("?？!！") in
                   {"确定要放弃战斗吗", "确定要结束战斗吗", "结束战斗", "放弃战斗"}]
        if len(prompts) != 1:
            raise FlowError("Unrecognized search exit prompt")
        session.click(current, "confirm")
        session.wait_for({"village", "search"}, timeout_sec=20, label="search-exit-home")


def _require_scene(snapshot: SceneSnapshot, scenes: set[str]) -> None:
    if snapshot.scene not in scenes or not math.isfinite(snapshot.confidence) or snapshot.confidence < 0.8:
        raise FlowError(f"Expected battle scene {sorted(scenes)}, observed {snapshot.scene}")


def _inventory(snapshot: SceneSnapshot) -> dict[str, int]:
    _require_scene(snapshot, {"village"})
    values = snapshot.observations.get("resources")
    if snapshot.observations.get("resource_source") != "village_inventory" or not isinstance(values, dict):
        raise FlowError("Village inventory source is not verified")
    if any(type(values.get(name)) is not int or values[name] < 0 for name in (*RESOURCES, "gems")):
        raise FlowError("Village inventory is incomplete")
    return {name: values[name] for name in (*RESOURCES, "gems")}


def _reconcile_return_inventory(
    session: GameSession, home: SceneSnapshot, before: dict[str, int], after: dict[str, int],
    settlement: dict, search_cost: int, evidence: list[Path], *, allow_capacity: bool,
    chest_reward: dict | None = None,
) -> tuple[dict[str, object], SceneSnapshot]:
    """Use a capacity only for a positive shortfall confirmed by its own HUD detail."""
    gross = {name: settlement["loot"][name] + settlement["bonus"][name] for name in RESOURCES}
    base = {name: before[name] - (search_cost if name == "gold" else 0) for name in RESOURCES}
    chest = {name: 0 for name in RESOURCES}
    overflow = isinstance(chest_reward, dict) and "overflow_result" in chest_reward
    if overflow:
        # Bind the result to this session's completed one-shot chain. A warning on
        # its own proves neither consent nor how much reached the home inventory.
        receipt = chest_reward
        prize = receipt.get("overflow_result")
        actions = receipt.get("input_attempts")
        if not (getattr(session, "allow_free_overflow", False) is True
                and receipt is getattr(session, "battle_reward_receipt", None)
                and receipt.get("overflow_authorized") is True and receipt.get("returned_home") is True
                and receipt.get("kind") == "battle_chest_ui"
                and receipt.get("reward_item") == "dark_elixir" and receipt.get("item_quantity") == 11900
                and isinstance(prize, dict) and prize.get("overflow_warning") is True
                and prize.get("item") == "dark_elixir" and prize.get("amount") == 11900
                and isinstance(actions, list) and len(actions) == 6
                and actions[-1].get("frame_sha256") == prize.get("sha256")
                and actions[-1].get("point") == [650, 634] and all(a.get("input_returned") is True for a in actions)
                and (receipt.get("reward_amount") is None or receipt.get("reward_amount") == 11900)):
            return {"inventory_reconciled": False, "chest_reward_rejected": True}, home
        chest["dark_elixir"] = 11900
    if (isinstance(chest_reward, dict) and
            type(chest_reward.get("reward_amount")) is int and
            chest_reward.get("currency_reward_observed") is not True):
        return {"inventory_reconciled": False, "chest_reward_rejected": True}, home
    if isinstance(chest_reward, dict) and chest_reward.get("currency_reward_observed") is True:
        item, amount = chest_reward.get("reward_item"), chest_reward.get("reward_amount")
        proof = chest_reward.get("currency_reward_evidence")
        home_frames = chest_reward.get("home_frames")
        if (chest_reward.get("kind") != "battle_chest_ui" or
                chest_reward.get("status") != "ui_complete_home_currency_observed" or
                chest_reward.get("returned_home") is not True or
                item not in RESOURCES or type(amount) is not int or amount <= 0 or
                not isinstance(proof, dict) or proof.get("resource") != item or
                proof.get("amount") != amount or not isinstance(proof.get("frame"), str) or
                not proof["frame"] or not isinstance(proof.get("frame_sha256"), str) or
                not proof["frame_sha256"] or not isinstance(home_frames, list) or
                len(home_frames) != 2 or any(not isinstance(row, dict) for row in home_frames) or
                home_frames[1].get("frame") != chest_reward.get("home_frame") or
                home_frames[1].get("frame_sha256") != chest_reward.get("home_frame_sha256")):
            return {"inventory_reconciled": False, "chest_reward_rejected": True}, home
        ids: set[str] = set()
        paths: set[Path] = set()
        bound_frames: set[tuple[str, str]] = set()
        for row in home_frames:
            frame_id, frame_path, claimed_hash = (row.get("frame_id"), row.get("frame"),
                                                  row.get("frame_sha256"))
            if (not isinstance(frame_id, str) or not frame_id or frame_id in ids or
                    not isinstance(frame_path, str) or not frame_path or
                    not isinstance(claimed_hash, str) or not claimed_hash or
                    row.get("resources") != after):
                return {"inventory_reconciled": False, "chest_reward_rejected": True}, home
            try:
                path = Path(frame_path).resolve(strict=True)
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                return {"inventory_reconciled": False, "chest_reward_rejected": True}, home
            if path in paths or actual_hash != claimed_hash:
                return {"inventory_reconciled": False, "chest_reward_rejected": True}, home
            ids.add(frame_id)
            paths.add(path)
            bound_frames.add((frame_path, claimed_hash))
        if (proof["frame"], proof["frame_sha256"]) not in bound_frames:
            return {"inventory_reconciled": False, "chest_reward_rejected": True}, home
        chest[item] = amount
    expected = {name: base[name] + gross[name] + chest[name] for name in RESOURCES}
    delta = {name: after[name] - before[name] for name in (*RESOURCES, "gems")}
    result: dict[str, object] = {
        "inventory_delta": delta,
        "expected_inventory_delta": {name: expected[name] - before[name] for name in RESOURCES},
        "expected_chest_reward": chest.copy(),
        "inventory_reconciled": False,
    }
    if delta["gems"] != 0:
        return result, home
    mismatched = [name for name in RESOURCES if after[name] != expected[name]]
    capacities: dict[str, int] = {}
    capacity_proofs: dict[str, object] = {}
    if mismatched and allow_capacity and getattr(session, "client_version", None) == "19.32.21" and all(
        (not chest[name] or overflow and name == "dark_elixir") and (gross[name] > 0 or chest[name] > 0)
        and base[name] <= after[name] < expected[name] for name in mismatched
    ):
        for name in mismatched:
            proof, home, frames = read_resource_capacity(session, home, name)
            evidence.extend(frames)
            capacities[name] = proof["capacity"]
            capacity_proofs[name] = proof
        result["resource_capacity_evidence"] = capacity_proofs
        result["resources_after"] = home.observations.get("resources")
    from .resource_capacity import verified_overstock
    for name in RESOURCES:
        if name not in capacities:
            if after[name] != expected[name]:
                return result, home
            continue
        cap = capacities[name]
        if cap >= expected[name] or (cap < base[name] and not verified_overstock(session, name, base[name], cap)):
            return result, home
        # Ordinary battle loot may fill available space, never debit an existing surplus.
        limit = max(base[name], cap)
        if overflow and name == "dark_elixir":
            credit = after[name] - min(base[name] + gross[name], limit)
            if not (0 <= credit <= chest[name] and (credit == chest[name] or after[name] == limit)):
                return result, home
            result["chest_overflow_dark_elixir"] = chest[name] - credit
            chest[name] = credit
        elif after[name] != limit:
            return result, home
    result["inventory_reconciled"] = True
    result["inventory_reconciliation_method"] = "capacity_capped" if capacities else "exact"
    if any(chest.values()) or overflow:
        chest_reward["reward_inventory_verified"] = True
    if overflow:
        result.setdefault("chest_overflow_dark_elixir", 0)
        chest_reward.update(credited_amount=chest["dark_elixir"],
                            overflow_amount=result["chest_overflow_dark_elixir"])
    for name in RESOURCES:
        credited = after[name] - base[name] - chest[name]
        result[f"battle_credited_{name}"] = credited
        result[f"chest_credited_{name}"] = chest[name]
        result[f"overflow_{name}"] = gross[name] - credited
    return result, home


def _read_army(snapshot: SceneSnapshot) -> dict[str, object]:
    _require_scene(snapshot, {"training"})
    army = snapshot.observations.get("army")
    if not isinstance(army, dict):
        raise FlowError("Army recipe is unreadable")
    full = {}
    for name in ("troops", "spells"):
        ratio = army.get(name)
        if not isinstance(ratio, dict) or any(type(ratio.get(key)) is not int for key in ("used", "capacity")):
            raise FlowError(f"Army {name} capacity is unreadable")
        if not 0 <= ratio["used"] <= ratio["capacity"] or name == "troops" and ratio["capacity"] == 0:
            raise FlowError(f"Army {name} capacity is invalid")
        full[f"{name}_full"] = ratio["used"] == ratio["capacity"]
    manifest = army.get("manifest")
    if (not isinstance(manifest, dict) or manifest.get("complete") is not True
            or manifest.get("supported_layout") is not True
            or manifest.get("frame") != str(snapshot.screenshot_path)):
        raise FlowError("Independent army card manifest is incomplete")
    return {"recipe": army, **full, "clan_received_unknown": True, "heroes_available": None}


def _verified_army_identities(rows, kind, client_version):
    if (not isinstance(client_version, str) or client_version in {"", "unknown"}
            or not isinstance(rows, list) or not rows):
        return False
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            return False
        unit_id = row.get("unit_id")
        evidence = row.get("evidence")
        identity = evidence.get("identity") if isinstance(evidence, dict) else None
        if (not isinstance(unit_id, str) or not unit_id or unit_id in seen
                or row.get("kind") != kind or row.get("source") != "army"
                or not isinstance(identity, dict)
                or identity.get("unit_id") != unit_id
                or identity.get("version_verified") is not True
                or identity.get("template_client_version") != client_version
                or type(identity.get("confidence")) not in (int, float)
                or not math.isfinite(identity["confidence"])
                or not .9 <= identity["confidence"] <= 1):
            return False
        seen.add(unit_id)
    return True


def _search_price(snapshot: SceneSnapshot) -> int:
    value = snapshot.observations.get("search_cost_gold")
    if type(value) is not int or value < 0:
        raise FlowError("Search gold cost is unreadable")
    return value


def _next_candidate(session: GameSession, previous: SceneSnapshot | None = None) -> SceneSnapshot:
    """Bind a paid search to the new scout clock and a stationary pair of map frames."""
    from .hybrid_battle import _preview

    wait = 150
    deadline = time.monotonic() + wait
    previous_end = sum(_preview(previous)) if previous is not None else None
    snapshot = session.wait_for({"enemy_village"}, timeout_sec=wait, label="battle-candidate")
    stable = _wait_for_clear_scout(session, snapshot, deadline)
    if previous_end is not None:
        # A one-second difference can be timer rounding or capture jitter.
        # Require a reset on both frames, never a changed OCR value or name.
        first = session.hybrid_previous_scout
        if min(sum(_preview(first)), sum(_preview(stable))) <= previous_end + 2:
            raise FlowError("New opponent countdown was not confirmed")
    return stable


def _wait_for_clear_scout(session: GameSession, snapshot: SceneSnapshot, deadline: float) -> SceneSnapshot:
    from .terrain import measure_camera_motion, measure_cloud_cover

    previous_clear = None
    toolbar_rereads = 0
    while True:
        session.check_deadline()
        if time.monotonic() >= deadline:
            raise FlowError("Scout camera deadline exceeded before a clear stable map")
        _require_scene(snapshot, {"enemy_village"})
        cloud = measure_cloud_cover(snapshot.screenshot_path)
        motion = None
        if not cloud["obscured"] and previous_clear is not None:
            motion = measure_camera_motion(previous_clear.screenshot_path, snapshot.screenshot_path)
        ready = motion is not None and motion["stationary"] is True
        session.event("scout_camera_readiness", frame=str(snapshot.screenshot_path), cloud=cloud,
                      previous_frame=str(previous_clear.screenshot_path) if previous_clear is not None else None,
                      motion=motion, ready=ready)
        session.check_deadline()
        if time.monotonic() >= deadline:
            raise FlowError("Scout camera deadline exceeded before a clear stable map")
        if ready and getattr(session, "single_round", False) is True and toolbar_rereads < 2:
            from .single_round import ROSTER
            cards = [slot for slot in (snapshot.observations.get("battle") or {}).get("slots", ())
                     if slot.get("kind") == "troop"]
            if (tuple(c.get("unit_id") for c in cards) == tuple(unit for unit, _ in ROSTER)
                    and any(c.get("count") is None for c in cards)
                    and all(c.get("count") in (None, total) for c, (_, total) in zip(cards, ROSTER))):
                ready = False
                toolbar_rereads += 1
                session.event("missing_stack_reread", attempt=toolbar_rereads,
                              frame=str(snapshot.screenshot_path))
        if ready:
            session.hybrid_previous_scout = previous_clear
            return snapshot
        previous_clear = None if cloud["obscured"] else snapshot
        time.sleep(min(session.config.runtime.poll_interval_sec, 1, max(0, deadline-time.monotonic())))
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise FlowError("Scout camera deadline exceeded before a clear stable map")
        snapshot = session.wait_for({"enemy_village"}, timeout_sec=remaining, label="scout-camera-ready")


def _settlement(snapshot: SceneSnapshot) -> dict:
    _require_scene(snapshot, {"settlement"})
    result = snapshot.observations.get("settlement")
    if not isinstance(result, dict) or not result.get("evidence"):
        raise FlowError("Settlement has no recognition evidence")
    for group in ("loot", "bonus"):
        values = result.get(group)
        if not isinstance(values, dict) or any(type(values.get(resource)) is not int or values[resource] < 0 for resource in RESOURCES):
            raise FlowError(f"Settlement {group} resources are incomplete")
    for name, maximum in (("percentage", 100), ("stars", 3)):
        value = result.get(name)
        if type(value) is not int or not 0 <= value <= maximum:
            raise FlowError(f"Settlement {name} is invalid")
    if _verified_stars(result) is None:
        raise FlowError("Settlement stars have no independent recognition evidence")
    if result["evidence"].get("layout") == "defeat_with_claim_three_rows_v1":
        from .timeline_rewards import claim as verify_claim
        claim = snapshot.observations.get("battle_reward_claim") or {}
        if claim.get("client_version") != "19.32.21":
            raise FlowError("Missing current battle reward claim")
        verify_claim(snapshot)
        proof = result["evidence"].get("loot") or {}
        if (result["stars"] != 0 or result["percentage"] >= 50 or any(result["bonus"].values())
                or any(not isinstance(proof.get(k), dict) or proof[k].get("source") != "native_digits"
                       or type(proof[k].get("confidence")) not in (int, float)
                       or not .98 <= proof[k]["confidence"] <= 1 for k in RESOURCES)):
            raise FlowError("Chest claim without verified native loot")
    return result


def _settlement_requires_inventory_reconciliation(result: dict | None) -> bool:
    if not isinstance(result, dict):
        return False
    evidence = result.get("evidence")
    if not isinstance(evidence, dict):
        return False
    bonus = evidence.get("bonus")
    loot = evidence.get("loot")
    return any(
        isinstance(group, dict) and (group.get("requires_inventory_reconciliation") is True or
                                     any(isinstance(group.get(resource), dict) and
                                         group[resource].get("requires_inventory_reconciliation") is True
                                         for resource in RESOURCES))
        for group in (loot, bonus))


def _verified_regular_defeat_allows_capacity(result: dict | None, version=None, *, current_claim=False) -> bool:
    """Permit caps only for individually verified defeat rows after a safe return.

    An omitted dark row stays exact-match-only (zero gross cannot be capped).
    The existing capacity reader still owns the client-version,
    positive-shortfall, current-HOME, and exact-capacity checks.
    """
    if (not isinstance(result, dict) or _verified_stars(result) != 0 or
            result.get("event_reward") is not None):
        return False
    evidence = result.get("evidence")
    layout = evidence.get("layout") if isinstance(evidence, dict) else None
    two_rows = version == "19.32.21" and layout == "regular_defeat_gold_elixir_only_v1"
    # _settlement already bound the free claim button and all three native
    # amounts. Apply the same independent digit and icon checks to these rows
    # only after this battle's reward chain returned home.
    claimed = (version == "19.32.21" and current_claim is True
               and layout == "defeat_with_claim_three_rows_v1")
    if not two_rows and not claimed and layout != "regular_defeat_three_rows_v1":
        return False
    loot = result.get("loot")
    bonus = result.get("bonus")
    if (not isinstance(loot, dict) or any(type(loot.get(resource)) is not int or loot[resource] < 0
                                          for resource in RESOURCES) or
            not isinstance(bonus, dict) or any(type(bonus.get(resource)) is not int or bonus[resource] != 0
                                               for resource in RESOURCES)):
        return False

    bonus_proof = evidence.get("bonus")
    if (not isinstance(bonus_proof, dict) or
            bonus_proof.get("source") != "verified_no_bonus_layout" or
            bonus_proof.get("layout") != layout or
            bonus_proof.get("requires_inventory_reconciliation") is not True):
        return False
    loot_proofs = evidence.get("loot")
    if not isinstance(loot_proofs, dict) or loot_proofs.get("requires_inventory_reconciliation") is True:
        return False
    resource_icons = evidence.get("resource_icons")
    if not isinstance(resource_icons, dict):
        return False

    def valid_box(value: object) -> bool:
        return (isinstance(value, (list, tuple)) and len(value) == 4 and
                all(type(edge) is int and edge >= 0 for edge in value) and
                value[2] > value[0] and value[3] > value[1])

    visible = list(RESOURCES)
    if two_rows:
        absent = loot_proofs.get("dark_elixir")
        if (loot["dark_elixir"] != 0 or "dark_elixir" in resource_icons or not isinstance(absent, dict)
                or absent.get("source") != "verified_absent_resource_row_layout"
                or absent.get("layout") != layout or absent.get("requires_inventory_reconciliation") is not True
                or not isinstance(absent.get("anchors"), dict)
                or set(absent["anchors"]) != {"received", "return", "losses", "defeat"}
                or not isinstance(absent.get("separator_rows"), list) or len(absent["separator_rows"]) != 2
                or absent.get("anchors") != bonus_proof.get("anchors")
                or absent.get("separator_rows") != bonus_proof.get("separator_rows")):
            return False
        visible.remove("dark_elixir")
    icon_y: dict[str, int] = {}
    for resource in visible:
        proof = loot_proofs.get(resource)
        if not isinstance(proof, dict) or proof.get("requires_inventory_reconciliation") is True:
            return False
        if claimed and proof.get("source") != "native_digits":
            return False
        if proof.get("source") == "native_digits" and version == "19.32.21":
            reads = proof.get("native_reads")
            if (not isinstance(reads, list) or len(reads) != 2
                    or proof.get("digit_count") != len(str(loot[resource]))
                    or not all(isinstance(row, dict) and row.get("text") == str(loot[resource])
                               and valid_box(row.get("bbox")) and type(row.get("confidence")) in (float, int)
                               and .9 <= row["confidence"] <= 1 for row in reads)
                    or tuple(reads[0]["bbox"]) == tuple(reads[1]["bbox"])):
                return False
        elif proof.get("source") not in {"full_ocr", "glyph_line_roi"}:
            return False
        text = proof.get("text")
        if not isinstance(text, str) or not text.strip() or any(
                char not in "0123456789 ,.-，" for char in text):
            return False
        digits = "".join(char for char in text if "0" <= char <= "9")
        if not digits or int(digits) != loot[resource]:
            return False
        confidence = proof.get("confidence")
        icon = resource_icons.get(resource)
        icon_box = icon.get("bbox_at_1280x720") if isinstance(icon, dict) else None
        expected_comparison = "opaque_drop_body" if resource == "dark_elixir" else "full_template"
        template_name = str(icon.get("template", "")).replace("\\", "/").rsplit("/", 1)[-1] if isinstance(icon, dict) else ""
        if (type(confidence) not in (int, float) or not math.isfinite(confidence) or
                not .9 <= confidence <= 1 or not valid_box(proof.get("bbox")) or
                not isinstance(icon, dict) or type(icon.get("confidence")) not in (int, float) or
                not math.isfinite(icon["confidence"]) or not .9 <= icon["confidence"] <= 1 or
                not valid_box(icon_box) or proof.get("resource_icon") != icon or
                template_name != f"settlement_{resource}.png" or
                not (icon.get("comparison") == expected_comparison
                     or version == "19.32.21" and resource in {"gold", "elixir"}
                     and icon.get("comparison") == "opaque_loot_body" and icon["confidence"] >= .94)):
            return False
        icon_y[resource] = icon_box[1]
    if len(set(icon_y.values())) != len(visible) or sorted(icon_y, key=icon_y.get) != visible:
        return False
    return True


def _verified_stars(result: dict | None) -> int | None:
    if not isinstance(result, dict):
        return None
    stars = result.get("stars")
    proof = (result.get("evidence") or {}).get("stars")
    if type(stars) is not int or not 0 <= stars <= 3 or not isinstance(proof, dict):
        return None
    label = proof.get("result")
    confidence = label.get("confidence") if isinstance(label, dict) else None
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not .9 <= confidence <= 1:
        return None
    source = proof.get("source")
    if stars == 0:
        percentage = result.get("percentage")
        return 0 if (source == "explicit_defeat_result" and type(percentage) is int and
                     0 <= percentage < 50) else None
    shapes = proof.get("shapes")
    if (source == "explicit_victory_star_shapes" and isinstance(shapes, list) and
            len(shapes) == stars and all(isinstance(shape, dict) and shape.get("verified") is True for shape in shapes)):
        return stars
    return None


def _retain_last_frame(session: GameSession, evidence: list[Path]) -> None:
    if session.last_snapshot is not None and session.last_snapshot.screenshot_path not in evidence:
        evidence.append(session.last_snapshot.screenshot_path)
