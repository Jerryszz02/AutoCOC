"""Verify troop portraits in the army screen and battle toolbar."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


CATALOG_ROOT = Path(__file__).resolve().parents[2] / "assets" / "catalogs"
SUPPORTED_TROOPS = frozenset({"electro_dragon", "healer", "wizard", "archer"})


def template_manifest(root: Path = CATALOG_ROOT, *, client_version: str | None = None) -> dict:
    path = root / "unit_templates_19_32_21.json"
    if client_version != "19.32.21" or not path.is_file():
        return {"client": "unknown", "templates": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("templates"), list):
        raise ValueError("Invalid unit template manifest")
    return data


def _manifest_version_verified(manifest: dict, client_version: str | None) -> bool:
    return (client_version == manifest.get("client") == "19.32.21"
            and type(manifest.get("version_code")) is int and manifest["version_code"] == 190032022)


def _entry_verified(entry: dict, path: Path, client_version: str | None, *, payload: bytes | None = None) -> bool:
    """Bind identity samples to their declared version and bytes."""
    if (client_version != "19.32.21" or entry.get("client_version") != client_version
            or type(entry.get("version_code")) is not int or entry["version_code"] != 190032022):
        return False
    try:
        return hashlib.sha256(path.read_bytes() if payload is None else payload).hexdigest() == entry.get("template_sha256")
    except OSError:
        return False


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
    if kind != "troop" or surface not in ("army", "battle"):
        return result
    entries = manifest["templates"]
    candidates: list[tuple[float, str, str]] = []
    # Sampled portraits exclude the quantity header.
    crop_top = top + 22
    crop = image[max(crop_top, 0):min(bottom - 6, image.shape[0]),
                 max(left + 5, 0):min(right - 5, image.shape[1])]
    if not crop.size:
        return result
    battle_card = surface == "battle"
    pixels = (crop.tobytes() if battle_card and crop.dtype == np.uint8 and crop.nbytes <= 65536 else None)
    scales = (.9, 1., 1.1, .95, 1.05) if battle_card else (.9, 1., 1.1)
    for entry in entries:
        unit_id = entry.get("unit_id")
        if not isinstance(unit_id, str) or unit_id not in SUPPORTED_TROOPS or entry.get("surface") != surface:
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
