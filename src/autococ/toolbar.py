"""Recover a partially detected scout row from independent quantity and edge anchors."""
from dataclasses import asdict
from pathlib import Path
import re

import cv2
import numpy as np

from .errors import OCRError
from .images import read_template
from .ocr import OCRText
from .unit_catalog import recognize_card_identity


def _quantity(text):
    return int(re.sub(r"\D", "", text.text))


def _headers(texts, threshold):
    return sorted((t for t in texts if t.bbox and threshold <= t.confidence <= 1
                   and 580 <= (t.bbox[1]+t.bbox[3])/2 <= 630
                   and re.fullmatch(r"[xX×]\s*[0-9]{1,3}", t.text.strip())), key=lambda t: t.bbox[0])


def _pitch(headers):
    if len(headers) < 4:
        return None
    if any(not (4 <= l < r < 1268 and 12 <= r-l <= 65 and 12 <= b-t <= 36)
           for l, t, r, b in (item.bbox for item in headers[:4])):
        return None
    # The right edge of x1 vs x10 is more stable than its centre.
    gaps = np.diff([t.bbox[2] for t in headers[:4]])
    pitch = float(np.median(gaps))
    if 85 <= pitch <= 108 and max(abs(gaps-pitch)) <= 7:
        return pitch
    return None


def _local_counts(image, line_reader):
    """One bounded pass over the number row, excluding adjacent map lettering."""
    mask = cv2.inRange(image[575:636, :600], (185,)*3, (255,)*3)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    glyphs = [(int(x), int(y), int(x+w), int(y+h)) for x, y, w, h, area in stats
              if 589 <= 575+y+h/2 <= 624 and 4 <= w <= 39 and 7 <= h <= 24 and 21 <= area < 450]
    groups = []
    for x, y, b, t in sorted(glyphs):
        if (groups and x-groups[-1][2] <= 6
                and min(t, groups[-1][3])-max(y, groups[-1][1]) >= 4):
            l, top, r, bot = groups.pop()
            groups.append((l, min(top, y), max(r, b), max(bot, t)))
        else:
            groups.append((x, y, b, t))
    cells = [(x, y, b, t) for x, y, b, t in groups if 15 <= b-x <= 52]
    if not 4 <= len(cells) <= 8:
        return
    for x, y, b, t in cells:
        roi = image[575+y-5:575+t+5, max(0, x-5):b+5]
        result = line_reader(roi)
        if len(result) == 1 and isinstance(result[0], OCRText):
            yield OCRText(result[0].text, result[0].confidence, (x-4, 575+y-4, b+4, 575+t+4))


def _aligned_slots(image, slots, headers):
    """Test a provisional hue label at the actual height of the quantity row."""
    cy = round(float(np.median([(t.bbox[1]+t.bbox[3])/2 for t in headers[:4]])))
    hsv = cv2.cvtColor(image[cy-5:cy+3], cv2.COLOR_BGR2HSV)
    for s in slots:
        # Never reclassify an identified unit, reinforcement or conflicting count.
        if (s["unit_id"] or s["source"] != "army" or s["evidence"].get("header_conflict")
                or s["evidence"]["identity"].get("reason") == "ambiguous_identity"):
            yield s
            continue
        x, _, r, _ = s["bbox"]
        band = hsv[:, x+6:r-6]
        active = (band[:, :, 1] > 60) & (band[:, :, 0] > 70) & (band[:, :, 0] < 170)
        if active.any():
            h = float(np.median(band[:, :, 0][active]))
            cyan = active & (band[:, :, 0] >= 99) & (band[:, :, 0] < 118)
            kind = None
            if s["kind"] in ("siege", "spell") and s["count"] and 99 <= h < 118 and cyan[:, :24].mean() > .7:
                kind = "troop"  # Still needs independent portrait, rim, quantity and source checks.
            elif (s["kind"] == "troop" and s["count"] is None and (h < 97 or h >= 121)
                  and active.mean() > .25 and cyan.mean() < .1):
                kind = "unknown"  # Keep the slot. A surviving unassigned blue header still vetoes.
            if kind:
                yield dict(s, kind=kind, evidence=dict(s["evidence"], aligned_hue=h, original_kind=s["kind"]))
                continue
        yield s


def missing_stack(native, slot, texts, line_reader, threshold):
    """Double-read an empty header on an independently recognized idle troop."""
    proof = slot["evidence"]
    if (slot["kind"] != "troop" or slot["source"] != "army" or not slot["unit_id"]
            or slot["count"] is not None or proof.get("count") or proof.get("header_conflict")
            or proof.get("selection_outline") is not False or not .97 <= (slot["confidence"] or 0) <= 1
            or not proof["identity"].get("version_verified") or native.shape != (1440, 2560, 3)
            or not callable(line_reader)):
        return None
    x, _ = slot["point"]
    l, t, r, b = slot["bbox"]
    if (not (110 <= x <= 500 and 593 <= t <= 597 and 708 <= b <= 714 and 86 <= r-l <= 92)
            or any(row.bbox and row.bbox[0] < r and row.bbox[2] > l
                   and row.bbox[1] < 622 and row.bbox[3] > 595 for row in texts)):
        return None
    reads = []
    for top, bottom, left in ((593, 620, -5), (591, 624, -14), (593, 621, -1)):
        try:
            lines = line_reader(native[2*top:2*bottom, 2*(x+left):2*(x+48)])
        except OCRError:
            return None
        if len(lines) != 1 or not threshold <= lines[0].confidence <= 1:
            continue
        match = re.fullmatch(r"[xX×]([1-9][0-9]?)", lines[0].text)
        if not match:
            return None
        reads.append((int(match[1]), lines[0].confidence))
    if len(reads) < 2 or len({n for n, _ in reads}) != 1:
        return None
    return dict(text="x" + str(reads[0][0]), count=reads[0][0], confidence=min(c for _, c in reads),
                bbox=(x-14, 591, x+48, 624), method="native_header", reads=reads)


def fuse_toolbar(image, texts, slots, version, *, line_reader=None, threshold=.9):
    """No expected units/counts as input. Return original observations on ambiguity."""
    troops = [s for s in slots if s["kind"] == "troop"]
    if (version != "19.32.21" or image.shape != (720, 1280, 3)
            or any(s["source"] != "army" or s["evidence"].get("header_conflict") for s in troops)
            or len(troops) == 4 and all(s["unit_id"] and s["count"] is not None for s in troops)):
        return slots
    observed = headers = _headers(texts, threshold)
    # Some event armies have a non-blue bonus card to the left of the
    # regular four. Preserve it, but do not count its header as troop #1.
    if len(headers) >= 5 and slots and troops:
        first = slots[0]
        left, top, right, bottom = first["bbox"]
        pitch = _pitch(headers[1:])
        if (first["kind"] == "siege" and first.get("unit_id") is None
                and first.get("source") == "army" and first.get("count") == _quantity(headers[0]) == 30
                and 5 <= left <= 22 and 95 <= right <= 110 and 590 <= top <= 600 and 705 <= bottom <= 715
                and left <= headers[0].bbox[0] < headers[0].bbox[2] <= right + 3
                and first["evidence"].get("header_hue") == 90 and pitch is not None
                and all(s["bbox"][0] >= right for s in slots[1:])):
            aligned = list(_aligned_slots(image, slots[1:], headers[1:]))
            if sum(s["kind"] == "troop" for s in aligned) <= 4:
                restored = _recover(image, headers[1:], aligned, version, pitch)
                if restored and restored[0]["bbox"][0] >= right:
                    return [dict(s, index=i) for i, s in enumerate([first] + restored)]
            return slots
    pitch = _pitch(headers)
    if pitch is None and len(observed) >= 2 and callable(line_reader):
        try:
            headers = _headers(_local_counts(image, line_reader), threshold)
        except OCRError:
            return slots
        pitch = _pitch(headers)
        if pitch is not None:
            # A reread may separate merged glyphs. It cannot outvote a strong
            # conflicting reading, duplicate or unexpected additional stack.
            seen = set()
            for t in observed:
                center = (t.bbox[0]+t.bbox[2])/2
                if center > headers[3].bbox[2]+pitch*.5:
                    continue
                matches = [u for u in headers[:4] if abs((u.bbox[0]+u.bbox[2])/2-center) < pitch*.35]
                if len(matches) != 1 or _quantity(matches[0]) != _quantity(t) or matches[0].bbox in seen:
                    return slots
                seen.add(matches[0].bbox)
    if pitch is None:
        return slots
    aligned = list(_aligned_slots(image, slots, headers))
    if sum(s["kind"] == "troop" for s in aligned) > 4:
        return slots
    return _recover(image, headers, aligned, version, pitch) or slots


def blank_gap(hsv, slots, texts, start):
    """A dark, featureless area between identified slots is not another card."""
    boxes = [s["bbox"] for s in slots if s["kind"] == "troop" and s["unit_id"]]
    if not boxes:
        return False
    left = max([0] + [b[2]+4 for b in boxes if b[2] <= start])
    right = min([1280] + [b[0]-4 for b in boxes if b[0] >= start+28])
    # The detector requires 26 out of 28 columns. Its two tolerated columns
    # can legitimately extend into the four-pixel guard around a known slot.
    if min(right, start+28) - max(left, start) < 26:
        return False
    if any(t.bbox and left <= (t.bbox[0]+t.bbox[2])/2 < right
           and 580 <= (t.bbox[1]+t.bbox[3])/2 <= 630 and re.search(r"[0-9]", t.text) for t in texts):
        return False
    # Inspect the entire gap, including the portrait. A bright glyph, artwork
    # or an upright rim preserves the veto, even if quantity OCR missed it.
    v = hsv[592:691, left:right, 2]
    if v.max() >= 145 or v.std() >= 22:
        return False
    edges = cv2.Sobel(v, cv2.CV_32F, 1, 0)
    return bool(np.abs(np.median(edges, axis=0)).max() < 80)


def _card_edges(gray, gx, end, pitch, previous):
    """Rank complete pairs. A stronger isolated edge can belong to a neighbour."""
    for right in sorted(range(end-4, end+11), key=lambda b: gx[b-1]):
        if gx[right-1] > -150:
            break
        rim = (gray[60:116, right-3:right] > 180).any(axis=1).mean() > .85
        lefts = range(max(3, previous-2*int(rim), right-round(1.015*pitch)), right-round(.84*pitch))
        pairs = [a for a in lefts if gx[a] >= 150 and (rim or right-a <= pitch*.96)
                 and ((gray[60:116, a:a+3] > 180).any(axis=1).mean() > .85) == rim]
        if pairs:
            return max(pairs, key=lambda a: gx[a]), right, rim
    return None


def _recover(image, headers, slots, version, pitch):
    troops = [s for s in slots if s["kind"] == "troop"]
    badge = read_template(Path(__file__).resolve().parents[2] / "assets/templates/battle_clan_badge.png")
    if badge is None:
        return None
    gray = cv2.cvtColor(image[570:], cv2.COLOR_BGR2GRAY)
    gx = np.median(cv2.Sobel(gray[60:116], cv2.CV_32F, 1, 0), axis=0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    hsv = cv2.cvtColor(image[570:], cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (99, 65, 60), (117, 255, 255))
    recovered = []
    for header in headers[:4]:
        x, _, end, _ = header.bbox
        known = [s for s in troops if s["bbox"][0] < (x+end)/2 < s["bbox"][2]]
        if (len(known) == 1 and known[0]["unit_id"] and known[0]["confidence"] >= .94
                and (not recovered or known[0]["bbox"][0] >= recovered[-1]["bbox"][2])
                and known[0]["evidence"]["identity"].get("version_verified")
                and known[0]["count"] == _quantity(header)
                and sum(known[0]["bbox"][0] < (t.bbox[0]+t.bbox[2])/2 < known[0]["bbox"][2]
                        for t in headers) == 1):
            recovered.append(known[0])
            continue
        edges = _card_edges(gray, gx, end, pitch, recovered[-1]["bbox"][2] if recovered else 0)
        if edges is None:
            return None
        left, right, right_rim = edges
        if (not left < (x+end)/2 < right
                or sum(left < (t.bbox[0]+t.bbox[2])/2 < right for t in headers) != 1):
            return None
        middle = slice(left+10, right-10)
        edges = np.median(gy[128:149, middle], axis=1)
        base = 128 + int(np.argmin(edges))
        if right_rim:
            supported = [j for j in range(128, 149) if edges[j-128] <= -125
                         and np.mean(cyan[j-3:j, middle] > 0) >= .7]
            if supported:
                base = min(supported, key=lambda j: edges[j-128])
        height = round(1.2*pitch)
        if right_rim:
            # Ignore the sides of the selection rim for the portrait, preserving the
            # individual colour and count checks on the raised inner card.
            left, right = left+2, right-2
        top = base-height
        if (top < 4 or np.median(gy[base, middle]) > -125
                or np.mean(cyan[top+4:top+15, left+6:left+30] > 0) < .5
                or max(np.mean(cyan[base-4+d:base-1+d, middle] > 0) for d in (-1, 0, 1)) < .7):
            return None
        box = [left, top+570, right, base+570]
        # Do not promote an unclassified reinforcement into a regular troop.
        badge_region = image[box[1]-3:box[1]+38, left:left+46]
        for scale in (.9, 1., 1.1):
            sample = cv2.resize(badge, None, fx=scale, fy=scale)
            if cv2.minMaxLoc(cv2.matchTemplate(badge_region, sample, cv2.TM_CCOEFF_NORMED))[1] >= .94:
                return None
        # Check the observed portrait at the measured scale. No template is
        # chosen by position, and a contradiction in the primary pass vetoes.
        crop = cv2.resize(image[box[1]:box[3], left:right], (89, 116))
        proof = recognize_card_identity(crop, (0, 0, 89, 116), "troop", client_version=version)
        if proof.get("reason") == "ambiguous_identity":
            return None
        if not proof.get("unit_id") or (proof["confidence"] or 0) < .95:
            # Check the adjacent rounding of both dimensions without lowering the score.
            aligned = cv2.resize(image[box[1]:box[3], left:right], (88, 115), interpolation=cv2.INTER_CUBIC)
            alt = recognize_card_identity(aligned, (0, 0, 88, 115), "troop", client_version=version)
            if alt.get("reason") == "ambiguous_identity" or (proof.get("unit_id") and
                    alt.get("unit_id") and alt["unit_id"] != proof["unit_id"]):
                return None
            if (alt.get("confidence") or 0) > (proof.get("confidence") or 0):
                proof = alt
        unit = proof.get("unit_id")
        count = _quantity(header)
        if (not unit or not proof["version_verified"] or proof["confidence"] < .95
                or recovered and not 0 <= left-recovered[-1]["bbox"][2] <= pitch*.22):
            return None
        matches = [s for s in slots if left <= s["point"][0] < right]
        if len(matches) > 1 or any(
                s["kind"] not in ("troop", "unknown") or s["source"] != "army" or s["unit_id"] not in (None, unit)
                or s["count"] not in (None, count)
                or s["evidence"]["identity"].get("reason") == "ambiguous_identity" for s in matches):
            return None
        recovered.append(dict(kind="troop", unit_id=unit, count=count, source="army", bbox=box,
                              point=[(left+right)//2, (box[1]+box[3])//2], confidence=proof["confidence"],
                              level=None, available=None, evidence=dict(method="paired_header_edges",
                              pitch=pitch, identity=proof, count=asdict(header))))
    if any(a["bbox"][2] > b["bbox"][0] for a, b in zip(recovered, recovered[1:])):
        return None
    if any(not any(c["bbox"][0] <= s["point"][0] < c["bbox"][2] for c in recovered) for s in troops):
        return None
    others = [s for s in slots if s["kind"] != "troop" and not any(
        c["bbox"][0] <= s["point"][0] < c["bbox"][2] for c in recovered)]
    if any(s["bbox"][0] < recovered[-1]["bbox"][2] for s in others):
        return None
    return [dict(s, index=i) for i, s in enumerate(recovered+others)]
