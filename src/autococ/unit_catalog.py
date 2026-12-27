"""Stable home-village unit names and evidence-based card identity.

The catalogue describes possible units; it does not imply image coverage or an
unlocked unit in the current village. Templates are deliberately opt-in.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


UnitKind = Literal["troop", "hero", "spell", "siege"]
CATALOG_ROOT = Path(__file__).resolve().parents[2] / "assets" / "catalogs"


@dataclass(frozen=True)
class Unit:
    unit_id: str
    kind: UnitKind
    name: str
    source: str = "army"
    housing_space: int | None = None


# Independently observed information panels / picker space labels on 18.600.7;
# 18.647.2 archer and totem details also confirm one housing space each;
# the level-4 Furnace detail independently shows 18 housing spaces.
# Unobserved units keep None; capacity checks must never treat that as zero.
_SAMPLED_HOUSING = {"electro_dragon": 30, "dragon_rider": 25, "balloon": 5,
                    "dragon": 20, "baby_dragon": 10, "archer": 1, "furnace": 18,
                    "lightning_spell": 1, "totem_spell": 1}


def _units(kind: UnitKind, values: str, *, source: str = "army") -> tuple[Unit, ...]:
    return tuple(Unit(unit_id, kind, unit_id.replace("_", " ").title(), source,
                      _SAMPLED_HOUSING.get(unit_id))
                 for unit_id in values.split())


# IDs are intentionally English snake_case and independent of the displayed
# language, card order, level, hero equipment and pet. The list is a registry,
# not a promise that every unit has been sampled on this client version.
UNITS = (
    *_units("troop", "barbarian archer giant goblin wall_breaker balloon wizard healer dragon pekka baby_dragon miner electro_dragon yeti dragon_rider electro_titan root_rider thrower"),
    *_units("troop", "minion hog_rider valkyrie golem witch lava_hound bowler ice_golem headhunter apprentice_warden druid meteor_golem furnace"),
    *_units("troop", "super_barbarian super_archer super_giant sneaky_goblin super_wall_breaker rocket_balloon super_wizard super_dragon inferno_dragon super_miner super_minion super_valkyrie super_witch ice_hound", source="super_troop"),
    *_units("troop", "event_super_pekka", source="event"),
    *_units("hero", "barbarian_king archer_queen grand_warden royal_champion minion_prince dragon_duke"),
    *_units("spell", "lightning_spell healing_spell rage_spell jump_spell freeze_spell clone_spell invisibility_spell recall_spell revival_spell poison_spell earthquake_spell haste_spell skeleton_spell bat_spell overgrowth_spell totem_spell"),
    *_units("siege", "wall_wrecker battle_blimp stone_slammer siege_barracks log_launcher flame_flinger battle_drill troop_launcher sky_wagon"),
)
UNIT_BY_ID = {unit.unit_id: unit for unit in UNITS}


@dataclass(frozen=True)
class ArmyRequirement:
    unit_id: str
    count: int
    optional: bool = False

    def __post_init__(self) -> None:
        if get_unit(self.unit_id) is None:
            raise ValueError(f"Unknown home-village unit ID: {self.unit_id}")
        if type(self.count) is not int or self.count <= 0:
            raise ValueError("Army requirement count must be a positive integer")
        if type(self.optional) is not bool:
            raise ValueError("Army requirement optional must be boolean")


@dataclass(frozen=True)
class ArmyRecipe:
    units: tuple[ArmyRequirement, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.units, tuple) or not self.units:
            raise ValueError("ArmyRecipe needs a nonempty tuple of requirements")
        if any(not isinstance(item, ArmyRequirement) for item in self.units):
            raise ValueError("ArmyRecipe contains an invalid requirement")
        ids = [item.unit_id for item in self.units]
        if len(set(ids)) != len(ids):
            raise ValueError("ArmyRecipe has duplicate unit IDs")
        if all(item.optional for item in self.units):
            raise ValueError("ArmyRecipe needs at least one required unit")


def get_unit(unit_id: str) -> Unit | None:
    return UNIT_BY_ID.get(unit_id)


def template_manifest(root: Path = CATALOG_ROOT, *, client_version: str | None = None) -> dict:
    filename = "unit_templates.json" if client_version in (None, "18.600.7") else (
        "unit_templates_18_647_2.json" if client_version == "18.647.2" else
        "unit_templates_18_647_5.json" if client_version == "18.647.5" else
        "unit_templates_19_32_21.json" if client_version == "19.32.21" else None)
    if filename is None:
        return {"client": "unknown", "templates": []}
    path = root / filename
    if not path.is_file():
        return {"client": "unknown", "templates": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("templates"), list):
        raise ValueError("Invalid unit template manifest")
    return data


def _manifest_version_verified(manifest: dict, client_version: str | None) -> bool:
    if (client_version is None or manifest.get("client") == "unknown"
            or manifest.get("client") != client_version):
        return False
    if client_version == "19.32.21":
        return type(manifest.get("version_code")) is int and manifest["version_code"] == 190032022
    if client_version == "18.647.5":
        return type(manifest.get("version_code")) is int and manifest["version_code"] == 180647006
    return True


def _entry_verified(entry: dict, path: Path, client_version: str | None, *, payload: bytes | None = None) -> bool:
    """Bind new-client identity samples to their declared version and bytes."""
    if client_version not in {"18.647.5", "19.32.21"}:
        return True
    if (entry.get("client_version") != client_version
            or type(entry.get("version_code")) is not int
            or entry["version_code"] != (190032022 if client_version == "19.32.21" else 180647006)):
        return False
    try:
        return hashlib.sha256(path.read_bytes() if payload is None else payload).hexdigest() == entry.get("template_sha256")
    except OSError:
        return False


def coverage(root: Path = CATALOG_ROOT, *, client_version: str | None = None) -> dict[str, dict[str, object]]:
    """Report samples present on disk, separately from catalogue membership."""
    manifest = template_manifest(root, client_version=client_version)
    result = {unit.unit_id: {"kind": unit.kind, "catalogued": True,
                             "recognition": "unavailable", "templates": 0}
              for unit in UNITS}
    for entry in manifest["templates"]:
        unit_id = entry.get("unit_id")
        relative = entry.get("path")
        if unit_id not in result or not isinstance(relative, str):
            continue
        path = (root / relative).resolve()
        if path.is_file() and path.is_relative_to(root.resolve()):
            result[unit_id]["templates"] += 1
            result[unit_id]["recognition"] = "sampled"
    return result


def _portrait_score(crop, encoded, scales):
    template = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if template is None or min(template.shape[:2]) < 12:
        return -1.
    best = -1.
    for scale in scales:
        sample = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        if sample.shape[0] > crop.shape[0] or sample.shape[1] > crop.shape[1]:
            continue
        score = float(cv2.matchTemplate(crop, sample, cv2.TM_CCOEFF_NORMED).max())
        if math.isfinite(score):
            best = max(best, score)
    return best


@lru_cache(maxsize=192)
def _portrait_cached(pixels: bytes, shape: tuple, encoded: bytes, scales: tuple) -> float:
    """Reuse only the scalar comparison of identical bytes, never a slot or its count."""
    return _portrait_score(np.frombuffer(pixels, dtype=np.uint8).reshape(shape), encoded, scales)


def recognize_card_identity(
    image: np.ndarray, box: tuple[int, int, int, int], kind: str, *,
    root: Path = CATALOG_ROOT, surface: str = "battle", threshold: float = .94,
    client_version: str | None = None,
) -> dict[str, object]:
    """Match the card portrait against versioned samples, never its slot index.

    The caller supplies a located card and its kind. Count OCR is independent of
    this result. A missing, ambiguous, or unsampled portrait stays unknown.
    """
    left, top, right, bottom = box
    manifest = template_manifest(root, client_version=client_version)
    manifest_version = str(manifest.get("client", "unknown"))
    version_verified = _manifest_version_verified(manifest, client_version)
    result: dict[str, object] = {"unit_id": None, "confidence": None,
                                  "reason": "no_supported_template", "evidence": [],
                                  "template_client_version": manifest_version,
                                  "version_verified": version_verified}
    if not version_verified:
        result["reason"] = "client_version_unverified"
        return result
    if not (0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]):
        result["reason"] = "invalid_card_box"
        return result
    entries = manifest["templates"]
    candidates: list[tuple[float, str, str]] = []
    # Sampled portraits exclude the quantity header and any pet icon.
    crop_top = top + (3 if kind == "hero" else 22)
    crop = image[max(crop_top, 0):min(bottom - 6, image.shape[0]),
                 max(left + 5, 0):min(right - 5, image.shape[1])]
    if not crop.size:
        return result
    battle_card = client_version == "19.32.21" and surface == "battle"
    pixels = (crop.tobytes() if battle_card and crop.dtype == np.uint8 and crop.nbytes <= 65536 else None)
    scales = (.9, 1., 1.1, .95, 1.05) if battle_card and kind == "troop" else (.9, 1., 1.1)
    for entry in entries:
        unit_id = entry.get("unit_id")
        unit = UNIT_BY_ID.get(unit_id)
        if unit is None or unit.kind != kind or entry.get("surface") != surface:
            continue
        relative = entry.get("path")
        if not isinstance(relative, str):
            continue
        template_path = (root / relative).resolve()
        if not template_path.is_relative_to(root.resolve()) or not template_path.is_file():
            continue
        try:
            encoded = template_path.read_bytes()
        except OSError:
            continue
        if not _entry_verified(entry, template_path, client_version, payload=encoded):
            continue
        if pixels is not None and len(encoded) <= 65536:
            best = _portrait_cached(pixels, crop.shape, encoded, scales)
        else:
            best = _portrait_score(crop, encoded, scales)
        if best >= 0:
            candidates.append((best, unit_id, str(template_path)))
    candidates.sort(reverse=True)
    result["evidence"] = [{"score": round(score, 5), "unit_id": unit_id, "template": path}
                          for score, unit_id, path in candidates[:3]]
    if not candidates:
        return result
    best, unit_id, _ = candidates[0]
    result["confidence"] = round(best, 5)
    runner_up = next((s for s, other, _ in candidates if other != unit_id), None)
    result["identity_margin"] = None if runner_up is None else round(best-runner_up, 5)
    if best < threshold:
        result["reason"] = "below_identity_threshold"
    elif any(best - score < .04 for score, other_id, _ in candidates[1:] if other_id != unit_id):
        result["reason"] = "ambiguous_identity"
    else:
        result.update(unit_id=unit_id, reason="portrait_template")
    return result


def recognize_large_hero_identity(
    image: np.ndarray, box: tuple[int, int, int, int], *,
    root: Path = CATALOG_ROOT, client_version: str | None = None,
) -> dict[str, object]:
    """Identify one independently bordered My Army hero card.

    Large portraits animate. A small face pattern and the upper-card colour
    distribution must *both* agree with samples for the same hero. Neither
    the card's position, pet nor equipment contributes to its ID.
    """
    manifest = template_manifest(root, client_version=client_version)
    version = str(manifest.get("client", "unknown"))
    result: dict[str, object] = {"unit_id": None, "confidence": None,
                                  "reason": "no_supported_template", "evidence": [],
                                  "template_client_version": version,
                                  "version_verified": _manifest_version_verified(manifest, client_version)}
    if not result["version_verified"]:
        result["reason"] = "client_version_unverified"
        return result
    left, top, right, bottom = box
    if not (0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]
            and 112 <= right - left <= 138 and 465 <= bottom - top <= 510):
        result["reason"] = "invalid_hero_card_box"
        return result
    portrait = image[top + 35:top + 355, left + 5:right - 6]
    full = image[top + 35:top + 355, left + 5:left + 119]
    if portrait.shape[0] != 320 or full.shape[1] != 114:
        result["reason"] = "invalid_hero_card_crop"
        return result
    current_hsv = cv2.cvtColor(full, cv2.COLOR_BGR2HSV)
    current_hist = cv2.calcHist([current_hsv], [0, 1], None, [24, 12], [0, 180, 0, 256])
    cv2.normalize(current_hist, current_hist)
    profiles: dict[str, dict[str, float]] = {}
    for entry in manifest["templates"]:
        unit_id = entry.get("unit_id")
        unit = UNIT_BY_ID.get(unit_id)
        if unit is None or unit.kind != "hero" or entry.get("surface") != "army_hero":
            continue
        relative = entry.get("path")
        if not isinstance(relative, str):
            continue
        path = (root / relative).resolve()
        if (not path.is_relative_to(root.resolve()) or not path.is_file()
                or not _entry_verified(entry, path, client_version)):
            continue
        template = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if template is None:
            continue
        profile = profiles.setdefault(unit_id, {"face": -1.0, "color_profile": -1.0})
        if entry.get("role") == "face" and (template.shape[0] <= portrait.shape[0]
                                            and template.shape[1] <= portrait.shape[1]):
            score = float(cv2.matchTemplate(portrait, template, cv2.TM_CCOEFF_NORMED).max())
            if math.isfinite(score):
                profile["face"] = max(profile["face"], score)
        elif entry.get("role") == "color_profile" and template.shape == full.shape:
            hsv = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 12], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            score = float(cv2.compareHist(current_hist, hist, cv2.HISTCMP_CORREL))
            if math.isfinite(score):
                profile["color_profile"] = max(profile["color_profile"], score)
    ranked = sorted(profiles.items(), key=lambda item: min(item[1].values()), reverse=True)
    result["evidence"] = [{"unit_id": unit_id, "face_score": round(scores["face"], 5),
                          "color_score": round(scores["color_profile"], 5)}
                          for unit_id, scores in ranked]
    if not ranked:
        return result
    best_id, best = ranked[0]
    if best["face"] < .85 or best["color_profile"] < .8:
        result["reason"] = "below_identity_threshold"
        return result
    if any((best["face"] - other["face"] < .15 or
            best["color_profile"] - other["color_profile"] < .14)
           for other_id, other in ranked[1:] if other_id != best_id):
        result["reason"] = "ambiguous_identity"
        return result
    result.update(unit_id=best_id,
                  confidence=round(min(.99, max(best["face"], best["color_profile"])), 5),
                  reason="face_and_upper_card_visual_profile")
    return result
