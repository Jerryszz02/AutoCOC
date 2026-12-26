"""Recover a partially detected scout row from independent quantity and edge anchors."""
from dataclasses import asdict
from pathlib import Path
import re

import cv2
import numpy as np

from .images import read_template
from .unit_catalog import recognize_card_identity


def fuse_toolbar(image, texts, slots, version):
    """No expected units/counts as input. Return original observations on ambiguity."""
    troops = [s for s in slots if s["kind"] == "troop"]
    if (version != "19.32.21" or len(troops) > 4
            or any(s["source"] != "army" or s["evidence"].get("header_conflict") for s in troops)
            or len(troops) == 4 and all(s["unit_id"] and s["count"] is not None for s in troops)):
        return slots
    badge = read_template(Path(__file__).resolve().parents[2] / "assets/templates/battle_clan_badge.png")
    if badge is None:
        return slots
    headers = sorted((t for t in texts if t.bbox and .9 <= t.confidence <= 1
                      and 580 <= (t.bbox[1]+t.bbox[3])/2 <= 630
                      and re.fullmatch(r"[xX×]\s*\d+", t.text.strip())), key=lambda t: t.bbox[0])
    if len(headers) < 4:
        return slots
    # A quantity's right edge is more stable than its centre for x1 vs x10.
    ends = [t.bbox[2] for t in headers[:4]]
    pitch = float(np.median(np.diff(ends)))
    if not 85 <= pitch <= 108 or any(abs(p-pitch) > 7 for p in np.diff(ends)):
        return slots
    gray = cv2.cvtColor(image[570:], cv2.COLOR_BGR2GRAY)
    gx = np.median(cv2.Sobel(gray[60:116], cv2.CV_32F, 1, 0), axis=0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    hsv = cv2.cvtColor(image[570:], cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (99, 65, 60), (117, 255, 255))
    recovered = []
    for header in headers[:4]:
        x, y, end, bottom = header.bbox
        if not 12 <= end-x <= 65 or not 12 <= bottom-y <= 45 or end >= 1268:
            return slots
        known = [s for s in troops if s["bbox"][0] < (x+end)/2 < s["bbox"][2]]
        if (len(known) == 1 and known[0]["unit_id"] and known[0]["confidence"] >= .94
                and known[0]["evidence"]["identity"].get("version_verified")
                and known[0]["count"] == int(re.sub(r"\D", "", header.text))
                and sum(known[0]["bbox"][0] < (t.bbox[0]+t.bbox[2])/2 < known[0]["bbox"][2]
                        for t in headers) == 1):
            recovered.append(known[0])
            continue
        right = min(range(end-4, end+11), key=lambda b: gx[b-1])
        lefts = range(max(3, right-round(1.015*pitch)), right-round(.84*pitch))
        if not lefts:
            return slots
        # A neighbouring selected rim can be stronger than this card's
        # left edge. Pair like edges across the portrait before ranking.
        right_rim = (gray[60:116, right-3:right] > 205).any(axis=1).mean() > .85
        lefts = [a for a in lefts
                 if ((gray[60:116, a:a+3] > 205).any(axis=1).mean() > .85) == right_rim
                 and (not recovered or a+2*int(right_rim) >= recovered[-1]["bbox"][2])
                 and (right_rim or right-a <= pitch*.96)]
        if not lefts:
            return slots
        left = max(lefts, key=lambda a: gx[a])
        if (gx[left] < 150 or gx[right-1] > -150
                or not left < (x+end)/2 < right
                or sum(left < (t.bbox[0]+t.bbox[2])/2 < right for t in headers) != 1):
            return slots
        middle = slice(left+10, right-10)
        base = int(np.argmin(np.median(gy[128:149, middle], axis=1))) + 128
        height = round(1.2*pitch)
        white = right_rim
        if white:
            # Ignore the outer selection rim for the portrait, preserving the
            # individual colour and count checks on the raised inner card.
            left, right, base = left+2, right-2, base-2
        top = base-height
        if (top < 4 or np.median(gy[base+2*int(white), middle]) > -125
                or np.mean(cyan[top+4:top+15, left+6:left+30] > 0) < .5
                or np.mean(cyan[base-4:base-1, middle] > 0) < .7):
            return slots
        box = [left, top+570, right, base+570]
        # Do not promote an unclassified reinforcement into a regular troop.
        badge_region = image[box[1]-3:box[1]+38, left:left+46]
        for scale in (.9, 1., 1.1):
            sample = cv2.resize(badge, None, fx=scale, fy=scale)
            if cv2.minMaxLoc(cv2.matchTemplate(badge_region, sample, cv2.TM_CCOEFF_NORMED))[1] >= .94:
                return slots
        # Check the observed portrait at the measured scale. No template is
        # chosen by position, and a contradiction in the primary pass vetoes.
        crop = cv2.resize(image[box[1]:box[3], left:right], (89, 116))
        proof = recognize_card_identity(crop, (0, 0, 89, 116), "troop", client_version=version)
        unit = proof.get("unit_id")
        count = int(re.sub(r"\D", "", header.text))
        if (not unit or not proof["version_verified"] or proof["confidence"] < .95
                or recovered and not 0 <= left-recovered[-1]["bbox"][2] <= pitch*.22):
            return slots
        matches = [s for s in slots if left <= s["point"][0] < right]
        if len(matches) > 1 or any(
                s["kind"] not in ("troop", "unknown") or s["source"] != "army" or s["unit_id"] not in (None, unit)
                or s["count"] not in (None, count)
                or s["evidence"]["identity"].get("reason") == "ambiguous_identity" for s in matches):
            return slots
        recovered.append(dict(kind="troop", unit_id=unit, count=count, source="army", bbox=box,
                              point=[(left+right)//2, (box[1]+box[3])//2], confidence=proof["confidence"],
                              level=None, available=None, evidence=dict(method="paired_header_edges",
                              pitch=pitch, identity=proof, count=asdict(header))))
    if any(a["bbox"][2] > b["bbox"][0] for a, b in zip(recovered, recovered[1:])):
        return slots
    if any(not any(c["bbox"][0] <= s["point"][0] < c["bbox"][2] for c in recovered) for s in troops):
        return slots
    others = [s for s in slots if s["kind"] != "troop" and not any(
        c["bbox"][0] <= s["point"][0] < c["bbox"][2] for c in recovered)]
    if any(s["bbox"][0] < recovered[-1]["bbox"][2] for s in others):
        return slots
    return [dict(s, index=i) for i, s in enumerate(recovered+others)]
