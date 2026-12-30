"""Collect visible village resources and verify their inventory effects."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import time
from typing import Literal, TypedDict

from .errors import AutoCOCError, FlowError
from .reporting import TaskResult
from .scene import SCENE_VILLAGE, SceneSnapshot
from .session import GameSession


RESOURCES = ("gold", "elixir", "dark_elixir")
MAX_TARGETS = 30
VERIFICATION_OBSERVATIONS = 3


class CollectionTarget(TypedDict):
    resource: str
    point: tuple[int, int]
    bbox: tuple[int, int, int, int]
    confidence: float
    template: str


def collect_resources(session: GameSession) -> TaskResult:
    """Each credited collection needs a vanished bubble and an inventory increase."""
    started_at = datetime.now()
    started = time.monotonic()
    evidence: list[Path] = []
    verified: list[dict[str, object]] = []
    collected = {resource: 0 for resource in RESOURCES}
    attempted_targets = 0
    metrics: dict[str, object] = {
        "resources_before": None, "resources_after": None,
        "verified_collections": verified,
    }

    def finish(status: Literal["succeeded", "skipped", "failed"], reason: str) -> TaskResult:
        metrics["attempted_targets"] = attempted_targets
        metrics.update({f"collected_{resource}": value for resource, value in collected.items()})
        return TaskResult("collect", status, reason, started_at=started_at,
                          elapsed_sec=time.monotonic() - started, evidence=evidence, metrics=metrics)

    def observe(label: str) -> SceneSnapshot:
        snapshot = session.observe(label)
        evidence.append(snapshot.screenshot_path)
        metrics["resources_after"] = snapshot.observations.get("resources")
        if len(evidence) == 1:
            metrics["resources_before"] = snapshot.observations.get("resources")
        return snapshot

    try:
        current = observe("collect-before")
        inventory, targets = _inventory(current), _targets(current)
        if not targets and getattr(session, "single_round", False) is True:
            from .single_round import inventory as home_inventory
            first = current
            before = home_inventory(current)
            current = observe("collect-empty-confirm")
            if home_inventory(current) != before or current.screenshot_path == evidence[0]:
                raise FlowError("Unstable empty village")
            targets = _targets(current)
            if not targets and _confirm_full(session, first, current, evidence, metrics):
                return finish("skipped", "storage_full")
        while True:
            session.check_deadline()
            if not targets:
                return finish("succeeded" if verified else "skipped",
                              "collected_resources" if verified else "no_collectibles")
            available = [target for target in targets if not _storage_full(current, target["resource"], inventory)]
            if not available:
                metrics["storage_full_resources"] = sorted({target["resource"] for target in targets})
                return finish("succeeded" if verified else "skipped",
                              "collected_resources_remaining_storage_full" if verified else "storage_full")
            if attempted_targets >= MAX_TARGETS:
                return finish("failed", "collection_target_limit")

            target = available[0]
            before, before_inventory = current, inventory
            guard = getattr(session, "collection_guard", None)
            if guard is not None:
                # SingleRunner clears this only after all deltas and Home have
                # been verified. Never start replay after a disconnect mid-tap.
                if attempted_targets:
                    guard._check_owner("collect")
                else:
                    guard.begin("collect")
            attempted_targets += 1
            session.tap(before, target["point"], reason=f"Collect {target['resource']} bubble: {target['template']}")
            settled_inventory: dict[str, int] | None = None
            settled_frame: Path | None = None
            for observation in range(VERIFICATION_OBSERVATIONS):
                time.sleep(min(session.config.runtime.poll_interval_sec, 1.0))
                current = observe("collect-verify")
                if current.screenshot_path in evidence[:-1]:
                    raise FlowError("Collection verification reused a screenshot")
                partial_inventory = _inventory_values(current)
                targets = _targets(current)
                if any(value is not None and value < before_inventory[resource]
                       for resource, value in partial_inventory.items()):
                    raise FlowError("Inventory decreased during collection; resource change is not attributable")
                if any(value is None for value in partial_inventory.values()):
                    # A fresh recognized village may catch the balance animation
                    # between OCR reads. Spend the existing observation budget,
                    # never another collection tap or a remembered balance.
                    if observation == VERIFICATION_OBSERVATIONS - 1:
                        raise FlowError("Village resource inventory is incomplete")
                    settled_inventory, settled_frame = None, None
                    continue
                inventory = _inventory(current)
                resource = target["resource"]
                increase = inventory[resource] - before_inventory[resource]
                disappeared = not any(_overlaps(target["bbox"], item["bbox"]) for item in targets)
                if disappeared and increase > 0:
                    if inventory == settled_inventory:
                        collected[resource] += increase
                        event = {
                            "target": target, "resource": resource, "increase": increase,
                            "resources_before": dict(before_inventory), "resources_after": dict(inventory),
                            "before_frame": str(before.screenshot_path), "after_frame": str(current.screenshot_path),
                            "stable_inventory_frames": [str(settled_frame), str(current.screenshot_path)],
                        }
                        verified.append(event)
                        session.event("collection_verified", **event)
                        break
                    # The HUD counts upward during collection. A readable
                    # intermediate amount must not become the credited total.
                    settled_inventory, settled_frame = dict(inventory), current.screenshot_path
                else:
                    settled_inventory, settled_frame = None, None
                if observation == VERIFICATION_OBSERVATIONS - 1:
                    return finish("failed", "collection_postcondition_unverified")
    except AutoCOCError as exc:
        return finish("failed", str(exc))


def _inventory(snapshot: SceneSnapshot) -> dict[str, int]:
    values = _inventory_values(snapshot)
    if any(value is None for value in values.values()):
        raise FlowError("Village resource inventory is incomplete")
    return {resource: int(values[resource]) for resource in RESOURCES}


def _inventory_values(snapshot: SceneSnapshot) -> dict[str, int | None]:
    if snapshot.scene != SCENE_VILLAGE or snapshot.confidence < 0.8:
        raise FlowError(f"Collection requires a recognized village, observed {snapshot.scene}")
    if snapshot.observations.get("resource_source") != "village_inventory":
        raise FlowError("Collection requires village inventory readings")
    values = snapshot.observations.get("resources")
    if not isinstance(values, dict) or any(
        values.get(resource) is not None and
        (type(values[resource]) is not int or values[resource] < 0) for resource in RESOURCES
    ):
        raise FlowError("Village resource inventory is invalid")
    return {resource: values.get(resource) for resource in RESOURCES}


def _targets(snapshot: SceneSnapshot) -> list[CollectionTarget]:
    items = snapshot.observations.get("collectibles")
    if not isinstance(items, list):
        raise FlowError("Collection observations are unavailable")
    targets: list[CollectionTarget] = []
    for item in items:
        if not isinstance(item, dict):
            raise FlowError("Invalid collection target")
        point, box = item.get("point"), item.get("bbox")
        confidence = item.get("confidence")
        if (
            item.get("resource") not in RESOURCES
            or not isinstance(point, (tuple, list)) or len(point) != 2
            or not isinstance(box, (tuple, list)) or len(box) != 4
            or any(type(value) is not int for value in (*point, *box))
            or not (box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3])
            or type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0.88 <= confidence <= 1
            or not isinstance(item.get("template"), str) or not item["template"]
        ):
            raise FlowError("Collection target lacks reliable template or geometry evidence")
        targets.append(CollectionTarget(resource=item["resource"], point=tuple(point), bbox=tuple(box),
                                        confidence=float(confidence), template=item["template"]))
    return targets


def _full_bubbles(path: Path) -> dict[str, list[dict]]:
    """Red bubbles are evidence for a capacity check, never touch targets."""
    import cv2
    import numpy as np

    from .images import read_frame, read_template

    source = read_frame(path, cv2.IMREAD_COLOR)
    if source is None or source.shape != (1440, 2560, 3):
        raise FlowError("无法核实满仓气泡的主村原图")
    image = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
    hue, sat, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    red = (((hue <= 13) | (hue >= 175)) & (sat > 145) & (value > 135)).astype(np.uint8)
    contours, _ = cv2.findContours(red[72:498, 115:1180], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = {}
    root = Path(__file__).resolve().parents[2] / "assets" / "templates"
    for contour in contours:
        left, top, width, height = cv2.boundingRect(contour)
        x, y = left + 115, top + 72
        if (not 27 <= width <= 35 or not width <= height <= width + 5
                or x + width >= 998 and y <= 274):
            continue
        coverage = red[y:y + height, x:x + width].mean()
        if not .34 <= coverage <= .56:
            continue
        # Only the inside of the coin/drop is common to normal and blocked bubbles.
        crop = image[y:y + height, x:x + width]
        scales = [cv2.resize(crop, (n, n + 1)) for n in (36, 37, 38)]
        scores = {}
        for name in RESOURCES:
            template = read_template(root / f"collect_{name}.png")
            if template is None or template.shape != (36, 40, 3):
                raise FlowError("无法核实资源气泡模板")
            scores[name] = max(float(cv2.matchTemplate(s, template[11:25, 11:29],
                                                       cv2.TM_CCOEFF_NORMED)[7:16, 6:14].max()) for s in scales)
        best, second, _ = sorted(scores, key=scores.get, reverse=True)
        if scores[best] >= .90 and scores[best] - scores[second] >= .10:
            result.setdefault(best, []).append(dict(bbox=[x, y, x + width, y + height],
                                                   confidence=round(scores[best], 5)))
    return result


def _confirm_full(session, first, second, evidence, metrics):
    """Disambiguate a fresh empty check on the current live village only."""
    from .resource_capacity import read_resource_capacity
    from .single_round import inventory

    if (getattr(session, "client_version", None) != "19.32.21"
            or getattr(session, "client_version_code", None) != 190032022
            or getattr(session, "live_timeline", False) is not True):
        return False
    pair = [_full_bubbles(frame.screenshot_path) for frame in (first, second)]
    if not any(pair):
        return False
    if (pair[0].keys() != pair[1].keys() or not all(
            any(_overlaps(a["bbox"], b["bbox"]) for a in pair[0][key] for b in pair[1][key])
            for key in pair[0])):
        raise FlowError("两帧满仓气泡不一致，未收取")
    metrics["blocked_bubbles"] = pair
    capacities = metrics["storage_evidence"] = {}
    home = second
    before = inventory(second)
    for key in RESOURCES:
        if key not in pair[0]:
            continue
        session.check_deadline()
        proof, home, paths = read_resource_capacity(session, home, key)
        evidence.extend(paths)
        capacities[key] = proof
        capacity = proof["capacity"]
        if (inventory(home) != before or proof["resource"] != key or type(capacity) is not int
                or not 0 < capacity <= before[key] or _targets(home)):
            raise FlowError("满仓气泡与当前仓库读数不一致，未收取")
    metrics["storage_full_resources"] = sorted(capacities)
    return True


def _storage_full(snapshot: SceneSnapshot, resource: str, inventory: dict[str, int]) -> bool:
    # Capacity is optional evidence; an unchanged balance never establishes full storage.
    capacities = snapshot.observations.get("resource_capacities", {})
    capacity = capacities.get(resource) if isinstance(capacities, dict) else None
    return type(capacity) is int and capacity > 0 and inventory[resource] >= capacity


def _overlaps(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1]))
    area = min((first[2] - first[0]) * (first[3] - first[1]),
               (second[2] - second[0]) * (second[3] - second[1]))
    return intersection / area > 0.3
