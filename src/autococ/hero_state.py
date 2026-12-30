"""Local evidence for previously located support cards, without issuing actions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from .images import read_template


HERO_PHASE_TEMPLATE_IDS = {
    "grand_warden": "warden", "barbarian_king": "barbarian_king",
    "minion_prince": "minion_prince", "archer_queen": "archer_queen",
}


def _match(image, template_path: Path, roi: tuple[int, int, int, int], scales=(1.0,), *,
           mask_kind: Literal["pet"] | None = None) -> dict | None:
    import cv2
    import numpy as np

    if not template_path.is_file():
        return None
    template = read_template(template_path)
    if template is None:
        return None
    mask = None
    if mask_kind == "pet":
        height, width = template.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(mask, (width // 2, height // 2), (width // 2 - 3, height // 2 - 3), 0, 0, 360, 255, -1)
    left, top, right, bottom = roi
    region = image[top:bottom, left:right]
    best = None
    for scale in scales:
        candidate = read_template(template_path, scale)
        height, width = candidate.shape[:2]
        if height > region.shape[0] or width > region.shape[1]:
            continue
        candidate_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) if mask is not None else None
        scores = cv2.matchTemplate(region, candidate, cv2.TM_CCOEFF_NORMED, mask=candidate_mask)
        scores[~np.isfinite(scores)] = -1
        _, score, _, location = cv2.minMaxLoc(scores)
        if score >= .9 and (best is None or score > best["confidence"]):
            x, y = location
            best = {"template": str(template_path), "confidence": round(score, 5), "scale": scale,
                    "bbox": [left + x, top + y, left + x + width, top + y + height]}
            if mask_kind is not None:
                best["comparison"] = f"opaque_{mask_kind}_foreground"
    return best
