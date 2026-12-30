"""Read independently located troop and spell quantities from My Army."""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import re
from collections.abc import Sequence

import cv2
import numpy as np

from .locator import scale_box
from .ocr import OCRProvider, OCRText
from .unit_catalog import recognize_card_identity


_BASE = (1280, 720)
_ROWS = {"troops": (545, 188, 1255, 305), "spells": (545, 365, 995, 483)}


def recognize_army_manifest(
    screenshot_path: str | Path, provider: OCRProvider, texts: Sequence[OCRText], *,
    baseline_resolution: tuple[int, int] = _BASE, client_version: str | None = None,
    capacities: dict[str, object] | None = None,
    groups: Sequence[str] = ("troops", "spells"),
) -> dict[str, object]:
    """`texts` and returned card boxes use `baseline_resolution`; provider boxes are native."""
    if not groups or any(group not in _ROWS for group in groups):
        raise ValueError("groups must contain troops and/or spells")
    selected = tuple(dict.fromkeys(groups))
    path = Path(screenshot_path)
    result = {"frame": str(path), "layout": "my_army_rows_v1", "supported_layout": False,
              "complete": False, "troops": [], "spells": [], "unknowns": [],
              "complete_kinds": {"troop": False, "spell": False},
              "source_resolution": None, "baseline_resolution": list(baseline_resolution),
              "layout_evidence": {"anchors": {}, "rows": {}}}
    unknowns = result["unknowns"]
    try:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        image = None
    if image is None:
        unknowns.append({"reason": "image_unreadable"})
        return result
    height, width = image.shape[:2]
    result["source_resolution"] = [width, height]
    if abs(width / height - 1280 / 720) > .01:
        unknowns.append({"reason": "unsupported_aspect_ratio"})
    native_image = image
    image = cv2.resize(image, _BASE, interpolation=cv2.INTER_AREA)
    canonical = [OCRText(item.text, item.confidence, None if item.bbox is None else scale_box(
        item.bbox, from_resolution=baseline_resolution, to_resolution=_BASE)) for item in texts]
    for label, roi in (("我的军队", (210, 55, 310, 100)), ("已保存的配置", (570, 55, 710, 100)),
                       ("精选库", (950, 55, 1045, 100))):
        anchors = [item for item in canonical if item.text.strip() == label and _confident(item)
                   and _inside(item, roi)]
        if len(anchors) != 1:
            unknowns.append({"reason": "missing_or_ambiguous_layout_anchor", "label": label})
        else:
            result["layout_evidence"]["anchors"][label] = asdict(anchors[0])
    result["supported_layout"] = not unknowns
    if not result["supported_layout"]:
        return result

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    foreground = (((hsv[:, :, 0] >= 40) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 100))
                  | ((hsv[:, :, 1] <= 90) & (hsv[:, :, 2] >= 190))).astype(np.uint8)
    for group in selected:
        roi = _ROWS[group]
        left, top, right, bottom = roi
        mask = foreground[top:bottom, left:right]
        uncovered = mask.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (96 <= w <= 101 and 95 <= h <= 101):
                continue
            sides = [float(part.mean()) for part in (
                mask[y + 8:y + h - 8, x:x + 4], mask[y + 8:y + h - 8, x + w - 4:x + w],
                mask[y:y + 4, x + 10:x + w - 10], mask[y + h - 4:y + h, x + 10:x + w - 10],
            )]
            if min(sides[0], sides[1], sides[3]) < .7 or sides[2] < .55:
                continue
            boxes.append(((x + left, y + top, x + left + w, y + top + h), sides))
            uncovered[y:y + h, x:x + w] = 0
        boxes.sort(key=lambda item: item[0][0])
        row_unknowns = []
        header = capacities.get(group) if isinstance(capacities, dict) else None
        explicit_zero = (isinstance(header, dict) and type(header.get("used")) is int
                         and header["used"] == 0 and type(header.get("capacity")) is int
                         and header["capacity"] >= 0)
        if not boxes and not explicit_zero:
            row_unknowns.append("no_complete_card_borders")
        if boxes and explicit_zero:
            row_unknowns.append("visible_cards_conflict_with_zero_capacity")
        expected_top = 194 if group == "troops" else 373
        for index, (box, _) in enumerate(boxes):
            if abs(box[1] - expected_top) > 3:
                row_unknowns.append("card_vertical_alignment_changed")
            if index == 0 and abs(box[0] - 558) > 3:
                row_unknowns.append("leftmost_card_missing_or_scrolled")
            if index and not 3 <= box[0] - boxes[index - 1][0][2] <= 8:
                row_unknowns.append("card_row_not_contiguous")
        # Every colored/bright border fragment, including a clipped extra card in
        # the right tail, must belong to a complete card independent of its OCR.
        residual = int(np.count_nonzero(uncovered))
        if residual > 8:
            row_unknowns.append("uncovered_card_pixels_or_clipped_tail")
        result["layout_evidence"]["rows"][group] = {
            "roi_at_1280x720": list(roi), "detected_card_count": len(boxes),
            "uncovered_foreground_pixels": residual, "complete": not row_unknowns,
            "zero_capacity_header": header if explicit_zero else None,
        }
        unknowns.extend({"group": group, "reason": reason} for reason in dict.fromkeys(row_unknowns))
        for box, sides in boxes:
            count, count_evidence = _read_count(path, provider, canonical, box, (width, height), baseline_resolution,
                                                image, native_image, client_version)
            card_box = list(scale_box(box, from_resolution=_BASE, to_resolution=baseline_resolution))
            identity = recognize_card_identity(image, box, "troop" if group == "troops" else "spell",
                                               surface="army", client_version=client_version)
            result[group].append({"bbox": card_box, "point": [(card_box[0] + card_box[2]) // 2,
                                                                    (card_box[1] + card_box[3]) // 2],
                                  "kind": "troop" if group == "troops" else "spell", "source": "army",
                                  "unit_id": identity["unit_id"], "identity_confidence": identity["confidence"],
                                  "level": None, "available": None,
                                  "count": count, "evidence": {
                "geometry": {"method": "independent_card_border", "side_support": sides,
                             "bbox_at_1280x720": list(box)}, "count": count_evidence,
                "identity": identity,
            }})
            if count is None:
                unknowns.append({"group": group, "bbox": card_box, "reason": "missing_or_ambiguous_exact_quantity"})
        result["complete_kinds"]["troop" if group == "troops" else "spell"] = not any(
            item.get("group") == group for item in unknowns)
    result["complete"] = not unknowns
    result["identity_complete"] = result["complete"] and all(
        card["unit_id"] is not None for group in ("troops", "spells") for card in result[group])
    return result


def _confident(item: OCRText) -> bool:
    return math.isfinite(item.confidence) and .9 <= item.confidence <= 1


def _inside(item: OCRText, roi: tuple[int, int, int, int]) -> bool:
    if item.bbox is None:
        return False
    left, top, right, bottom = item.bbox
    return roi[0] <= (left + right) / 2 <= roi[2] and roi[1] <= (top + bottom) / 2 <= roi[3]


def _read_count(path, provider, texts, box, native_resolution, baseline_resolution,
                canonical_image, native_image, client_version):
    roi = (box[0], box[1], box[0] + 70, box[1] + 28)
    candidates = [item for item in texts if _confident(item) and _inside(item, roi)
                  and re.fullmatch(r"[xX×]\s*[0-9]+", item.text.strip())]
    source = "full_ocr"
    if not candidates:
        native_roi = scale_box(roi, from_resolution=_BASE, to_resolution=native_resolution)
        candidates = [OCRText(item.text, item.confidence, None if item.bbox is None else scale_box(
            item.bbox, from_resolution=native_resolution, to_resolution=_BASE))
            for item in provider.recognize_line(path, native_roi)
            if _confident(item) and re.fullmatch(r"[xX×]\s*[0-9]+", item.text.strip())]
        candidates = [item for item in candidates if _inside(item, roi)]
        source = "line_roi"
    evidence = {"source": source, "roi_at_1280x720": list(roi), "reads": [
        asdict(OCRText(item.text, item.confidence, None if item.bbox is None else scale_box(
            item.bbox, from_resolution=_BASE, to_resolution=baseline_resolution))) for item in candidates]}
    if len(candidates) != 1:
        # The spell cards' purple/icy background can defeat full-frame and
        # native line OCR. Re-read only the quantity glyphs with several
        # contrast transforms, retaining the exact text and confidence. This
        # never guesses from card order, capacity, or the neighboring cards.
        reader = getattr(provider, "recognize_line_image", None)
        if callable(reader) and len(candidates) == 0:
            left, top = box[:2]
            tiny = canonical_image[top + 1:top + 27, left:left + 40]
            gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY)
            variants = {"gray": gray, "inverted": 255 - gray,
                        "threshold": cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)[1]}
            native_box = scale_box((left, top + 1, left + 40, top + 27),
                                   from_resolution=_BASE, to_resolution=native_resolution)
            nl, nt, nr, nb = native_box
            native_gray = cv2.cvtColor(native_image[nt:nb, nl:nr], cv2.COLOR_BGR2GRAY)
            variants.update({"native_gray": native_gray, "native_inverted": 255 - native_gray,
                             "native_threshold": cv2.threshold(native_gray, 170, 255, cv2.THRESH_BINARY)[1]})
            if client_version == "19.32.21":
                # The bright healer background overlaps the right of the header.
                for width in (34, 37, 43, 46):
                    crop = canonical_image[top:top + 28, left:left + width]
                    variants[f"header_{width}"] = cv2.resize(crop, None, fx=2, fy=2)
            reads = []
            for variant, sample in variants.items():
                output = reader(sample)
                if isinstance(output, (list, tuple)):
                    reads.extend({"variant": variant, "text": item.text,
                                  "confidence": item.confidence} for item in output
                                 if isinstance(item, OCRText))
            evidence["contrast_reads"] = reads
            valid = [item for item in reads if math.isfinite(item["confidence"])
                     and item["confidence"] >= .9
                     and re.fullmatch(r"[xX×]\s*[0-9]+", item["text"].strip())]
            values = {int(re.sub(r"\D", "", item["text"])) for item in valid}
            if len(values) == 1 and next(iter(values)) > 0:
                evidence["source"] = "contrast_line_roi"
                return next(iter(values)), evidence
        return None, evidence
    count = int(re.sub(r"\D", "", candidates[0].text))
    return count if count > 0 else None, evidence
