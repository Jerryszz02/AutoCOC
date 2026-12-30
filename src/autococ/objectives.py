"""Read actual goal progress; battle count is never a proxy for game progress."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import re
import time

from .errors import CapabilityUnavailable, FlowError
from .home_evidence import home_navigation_verified
from .routine_config import TaskSpec


@dataclass(frozen=True)
class GoalProgress:
    completed: bool
    current: object = None
    target: object = None
    reason: str = "goal_not_configured"
    evidence: tuple[Path, ...] = ()
    values: dict = field(default_factory=dict)
    available: bool = True

def _texts(snapshot, *, roi=None):
    width, height = snapshot.observations.get("baseline_resolution", (1280, 720))
    if (type(width) is not int or type(height) is not int or min(width, height) <= 0):
        return
    for item in snapshot.observations.get("ocr", []):
        if not isinstance(item, dict):
            continue
        confidence = item.get("confidence", 0)
        box = item.get("bbox")
        if (type(confidence) not in {int, float} or not math.isfinite(confidence)
                or not .9 <= confidence <= 1 or not isinstance(item.get("text"), str)
                or not isinstance(box, (tuple, list)) or len(box) != 4
                or any(type(v) not in {int, float} or not math.isfinite(v) for v in box)
                or not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height):
            continue
        x = (box[0] + box[2]) * 640 / width
        y = (box[1] + box[3]) * 360 / height
        if roi is None or roi[0] <= x <= roi[2] and roi[1] <= y <= roi[3]:
            yield item


def _normalized(text):
    return re.sub(r"\s+", "", text).casefold()


def _roi_contains(outer, inner):
    return outer[0] <= inner[0] < inner[2] <= outer[2] and outer[1] <= inner[1] < inner[3] <= outer[3]

def resource_progress(snapshot, task: TaskSpec) -> GoalProgress:
    if (snapshot.scene != "village" or not math.isfinite(snapshot.confidence) or snapshot.confidence < .8
            or snapshot.observations.get("resource_source") != "village_inventory"):
        raise FlowError("Goal needs current village inventory, not opponent or settlement resources")
    targets = dict(task.goal.resource_targets)
    resources = snapshot.observations.get("resources") or {}
    capacities = snapshot.observations.get("resource_capacities") or {}
    for name in task.goal.full_resources:
        capacity = capacities.get(name)
        if type(capacity) is not int or capacity <= 0:
            raise CapabilityUnavailable(f"Cannot read {name} storage capacity; use a numeric stock target")
        targets[name] = max(targets.get(name, 0), capacity)
    if not targets:
        return GoalProgress(False, reason="bounded_battles_only", evidence=(snapshot.screenshot_path,), values=resources)
    observed = {name: resources.get(name) for name in targets}
    if any(type(value) is not int or value < 0 for value in observed.values()):
        raise FlowError("Required village resource amount unreadable")
    completed = (any if task.goal.match_any else all)(observed[name] >= target for name, target in targets.items())
    return GoalProgress(completed, observed, targets, "goal_reached" if completed else "in_progress",
                        (snapshot.screenshot_path,), resources)


def _resource_signature(snapshot, task: TaskSpec):
    """Relevant inventory and capacity values, or None while their counters animate."""
    if (snapshot.scene != "village" or not math.isfinite(snapshot.confidence) or snapshot.confidence < .8
            or snapshot.observations.get("resource_source") != "village_inventory"):
        raise FlowError("Goal needs current village inventory, not opponent or settlement resources")
    resources = snapshot.observations.get("resources") or {}
    capacities = snapshot.observations.get("resource_capacities") or {}
    names = set(task.goal.resource_targets) | set(task.goal.full_resources)
    amounts = tuple(resources.get(name) for name in sorted(names))
    full = tuple(capacities.get(name) for name in sorted(task.goal.full_resources))
    if any(type(value) is not int or value < 0 for value in amounts):
        return None
    if any(type(value) is not int or value <= 0 for value in full):
        return None
    return amounts, full


def _stable_resource_progress(session, task: TaskSpec, first):
    """Wait through the counter animation, then require three matching fresh readings."""
    from .flow import return_to_village
    capacities = {}
    detail_frames = []
    if getattr(session, "single_round", False) is True:
        from .resource_capacity import read_resource_capacity
        for name in task.goal.full_resources:
            proof, first, paths = read_resource_capacity(session, first, name)
            capacities[name] = proof["capacity"]
            detail_frames.extend(paths)

    def signature(frame):
        if capacities:
            frame.observations["resource_capacities"] = capacities
        if getattr(session, "single_round", False) is True:
            from .single_round import inventory
            if not home_navigation_verified(frame) or frame.observations.get("village_type") != "home":
                raise FlowError("Main village navigation changed while reading inventory")
            sig = _resource_signature(frame, task)
            try:
                values = inventory(frame)
            except FlowError:
                return None
            return (sig, values) if sig is not None else None
        return _resource_signature(frame, task)

    signatures = [signature(first)]
    latest = first
    seen_frames = {first.screenshot_path}
    evidence = [first.screenshot_path]
    guarded = getattr(session, "single_round", False) is True
    for _ in range(7 if guarded else 4):
        # A capture loop alone can sample the same early zero repeatedly.
        for _ in range(5):
            session.check_deadline()
            time.sleep(.1)
        latest = return_to_village(session)
        if latest.screenshot_path in seen_frames:
            raise FlowError("Inventory verification requires a fresh screenshot")
        seen_frames.add(latest.screenshot_path)
        evidence.append(latest.screenshot_path)
        signatures.append(signature(latest))
        if guarded and len(signatures) >= 3 and signatures[-1] is not None and signatures[-1] == signatures[-2] == signatures[-3]:
            break
    if signatures[-1] is not None and signatures[-1] == signatures[-2] == signatures[-3]:
        return replace(resource_progress(latest, task), evidence=tuple(detail_frames + evidence))
    if signatures[-1] is None:
        # Preserve the established distinction between unreadable stock and unknown capacity.
        resource_progress(latest, task)
    raise FlowError("Village inventory did not stabilize across fresh observations")


def read_progress(session, task: TaskSpec) -> GoalProgress:
    from .flow import return_to_village
    home = return_to_village(session)
    if task.kind == "resources":
        if not task.goal.resource_targets and not task.goal.full_resources and getattr(session, "single_round", False) is not True:
            return resource_progress(home, task)
        return _stable_resource_progress(session, task, home)
    raise CapabilityUnavailable("Only village stock goals use the inventory reader")
