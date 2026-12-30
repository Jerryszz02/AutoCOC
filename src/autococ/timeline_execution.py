"""Absolute-clock execution and deterministic local device double for timeline-1."""
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from .battle_timeline import Decision, require
from .battle_timeline import ActionReceipt, PreparedInput


@dataclass
class SimClock:
    ms: int = 0

    def now(self):
        return self.ms / 1000

    def until(self, target):
        self.ms = max(self.ms, target)


@dataclass
class SimDevice:
    """Simulated inputs only. Faults are bound to command IDs, including selects."""
    clock: SimClock
    opponent: str
    view: str
    remaining: dict[str, int]
    faults: dict[str, str] = field(default_factory=dict)
    lag_ms: dict[str, int] = field(default_factory=dict)
    deployed: set = field(default_factory=set)
    activated: set = field(default_factory=set)
    selected: str | None = None
    inputs: list = field(default_factory=list)
    stopped: bool = False

    @classmethod
    def for_scout(cls, clock, scout, **kwargs):
        return cls(clock, scout.opponent, scout.view, {c.unit: c.count for c in scout.cards}, **kwargs)

    def check(self, command):
        fault = self.faults.get(command.action_id)
        if self.stopped or fault == "stop":
            return "stopped"
        if fault in {"disconnect", "settlement", "camera", "missing_card"}:
            return fault
        unit = command.unit_id
        if command.kind == "activate_ability":
            if fault == "unavailable":
                return "unavailable"
            if unit not in self.deployed or unit in self.activated:
                return "hero_state"
        elif command.kind != "select" and self.selected != unit:
            return "wrong_card"
        return None

    def issue(self, command: PreparedInput, cost_ms: int):
        now = self.clock.ms
        self.inputs.append((command, now))
        fault = self.faults.get(command.action_id)
        self.clock.ms += cost_ms + self.lag_ms.get(command.action_id, 0)
        unit = command.unit_id
        if fault == "unknown":
            return None
        if command.kind == "select":
            self.selected = "other" if fault == "wrong_card" else unit
        elif command.kind == "activate_ability":
            if fault != "unchanged":
                self.activated.add(unit)
        else:
            if fault != "unchanged":
                self.remaining[unit] -= 2 if fault == "count" else 1
                if command.kind == "deploy_hero":
                    self.deployed.add(unit)
        return now


@dataclass(frozen=True)
class Event:
    planned_ms: int
    actual_ms: int | None
    receipt: ActionReceipt


@dataclass
class Execution:
    status: str = "ready"
    events: list[Event] = field(default_factory=list)
    zero_ms: int | None = None

    def counts(self):
        return dict(Counter(e.receipt.kind for e in self.events
                            if e.receipt.status == "confirmed" and e.receipt.kind != "select"))


def execute(plan: Decision, device: SimDevice, *, started: set[str],
            stop_requested: Callable[[], bool] = lambda: False) -> Execution:
    """Consume the lock once, including failures. No decision callback during combat."""
    scout, timing = plan.scout, plan.timing
    require(plan.kind == "attack" and plan.actions and scout.opponent not in started,
            "Not an unused attack decision")
    started.add(scout.opponent)
    clock = device.clock
    expected = {card.unit: card.count for card in scout.cards}
    result = Execution()
    skipped = False

    def record(command, planned, actual, status, *, issued=False, reason=None):
        confirmed = status == "confirmed"
        consumed = int(command.kind not in {"select", "activate_ability"}) if confirmed else None
        receipt = ActionReceipt(command.action_id, command.kind, command.unit_id, command.source,
                                command.point, int(issued), clock.now() if issued and confirmed else None,
                                int(issued), consumed, status, reason)
        result.events.append(Event(planned, actual, receipt))

    for item in plan.actions:
        inputs = (item.select, item.command) if item.select else (item.command,)
        for command in inputs:
            select = command.kind == "select"
            planned = item.at_ms - (timing.select_ms if select else 0)
            if result.zero_ms is not None:
                clock.until(result.zero_ms + planned)
            fault = device.check(command)
            if stop_requested():
                fault = "stopped"
            elif (device.opponent, device.view) != (scout.opponent, scout.view):
                fault = "view_changed"
            elif device.remaining != expected:
                fault = "inventory_conflict"
            elif result.zero_ms is None:
                if not scout.seen_at <= clock.now() < scout.deadline:
                    fault = "expired"
            elif clock.ms - result.zero_ms - planned > timing.tolerance_ms:
                fault = "late"
            if fault:
                if fault == "unavailable" and command.kind == "activate_ability":
                    skipped = True
                    record(command, planned, None, "skipped", reason=fault)
                    continue
                result.status = fault
                record(command, planned, None, "stopped", reason=fault)
                return result
            before = clock.ms
            if result.zero_ms is None and not select:
                result.zero_ms = before
            issued = device.issue(command, timing.select_ms if select else timing.effect_ms)
            actual = before - result.zero_ms if result.zero_ms is not None else None
            if result.zero_ms is not None and result.events and result.events[0].actual_ms is None:
                # The first selection precedes the actual attack epoch.
                first = result.events[0]
                result.events[0] = Event(first.planned_ms, device.inputs[0][1] - result.zero_ms, first.receipt)
            if command.kind not in ("select", "activate_ability"):
                expected[command.unit_id] -= 1
            if (issued is None or device.remaining != expected
                    or select and device.selected != command.unit_id
                    or command.kind == "deploy_hero" and command.unit_id not in device.deployed
                    or command.kind == "activate_ability" and command.unit_id not in device.activated):
                result.status = "unknown_effect"
                record(command, planned, actual, "unknown", issued=True, reason=result.status)
                return result
            record(command, planned, actual, "confirmed", issued=True)
    result.status = "skill_skipped" if skipped else "complete"
    return result
