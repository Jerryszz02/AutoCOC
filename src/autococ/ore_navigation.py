"""Shared geometry and OCR evidence for the current blacksmith."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from .home_evidence import home_navigation_verified

_TEMPLATES = Path(__file__).resolve().parents[2] / "assets" / "templates"


_TITLE_ROI = (535, 450, 740, 510)


_EQUIPMENT_ROI = (680, 580, 740, 616)


_INFO_ROI = (540, 580, 610, 617)


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _ocr_digest(ocr: list[dict]) -> str:
    return hashlib.sha256(json.dumps(ocr, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _inside(box: object, roi: tuple[int, int, int, int]) -> bool:
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(value) in (int, float) and math.isfinite(value) for value in box)
            and roi[0] <= box[0] < box[2] <= roi[2]
            and roi[1] <= box[1] < box[3] <= roi[3])


def _overlaps(box: object, roi: tuple[int, int, int, int]) -> bool:
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(value) in (int, float) and math.isfinite(value) for value in box)
            and box[0] < roi[2] and box[2] > roi[0]
            and box[1] < roi[3] and box[3] > roi[1])


def _exact(ocr: list[dict], label: str, roi: tuple[int, int, int, int],
           minimum: float) -> dict | None:
    matches = [item for item in ocr if item.get("text") == label and _inside(item.get("bbox"), roi)]
    if len(matches) != 1:
        return None
    confidence = matches[0].get("confidence")
    return (matches[0] if type(confidence) in (int, float) and math.isfinite(confidence)
            and minimum <= confidence <= 1 else None)


def _home(snapshot) -> bool:
    o = snapshot.observations
    return (snapshot.scene == "village" and snapshot.confidence >= .8
            and o.get("village_type") == "home"
            and o.get("resource_source") == "village_inventory"
            and o.get("account_in_use") is None
            and home_navigation_verified(snapshot)
            and isinstance(o.get("ocr"), list)
            and not any("另一个设备正在连接这个村庄" in str(item.get("text", ""))
                        for item in o["ocr"] if isinstance(item, dict)))


def _looks_selected(snapshot) -> bool:
    """A different or unreadable selected-building menu must not trigger a tap."""
    ocr = snapshot.observations.get("ocr")
    if not isinstance(ocr, list):
        return False
    return any(isinstance(item, dict) and (
        (item.get("text") == "装备" and _inside(item.get("bbox"), _EQUIPMENT_ROI))
        or (item.get("text") == "信息" and _inside(item.get("bbox"), _INFO_ROI))
        or (_overlaps(item.get("bbox"), _TITLE_ROI) and
            ("级" in str(item.get("text", "")) or "铁匠" in str(item.get("text", "")))))
        for item in ocr)
