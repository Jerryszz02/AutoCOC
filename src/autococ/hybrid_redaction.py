"""Local, detection-only privacy pass for normalized 1280 x 720 scout frames."""

import cv2
import numpy as np


class PublicLabelUncertain(ValueError):
    """Only the public castle label could not be localized."""


def _castle_label(frame, boxes):
    # Match the second HUD line to its miniature on the map. Use only this
    # frame's pixels, never the string, a saved emblem or a fixed castle ROI.
    rows = [r for (x, y, r, b), _ in boxes
            if 48 <= x <= 90 and 43 <= (y+b)/2 <= 57]
    if not rows:
        # No clan is possible. Don't assume this if the detector missed a
        # bright line, even a short one. Ignore isolated background glints.
        heading = frame[42:57, 65:160]
        if (np.count_nonzero(heading.min(axis=2) >= 155) > 12
                or np.count_nonzero(heading.max(axis=2) >= 200) > 12):
            raise PublicLabelUncertain("Unresolved scout heading")
        return None
    if len(rows) != 1 or not 105 <= rows[0] <= 350:
        raise PublicLabelUncertain("Ambiguous scout heading")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    reference = gray[38:63, 65:rows[0]-3]
    if reference.std() < 25:
        raise PublicLabelUncertain("Insufficient scout heading contrast")
    # Search past the crop edges too. A label can be outside the crop
    # while the shield above it is still visible.
    peaks = []
    # A fresh village can start one zoom step closer than the last one.
    # Compare both scale bands together: a second plausible location at a
    # different zoom is still ambiguous. Never loosen either score gate.
    for scale in (.45, .46, .47, .51, .52, .53):
        patch = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = patch.shape
        scores = cv2.matchTemplate(gray[66:615], patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        peaks.append((score, x+w//2, y+h//2+66, w))
        # Other maxima near this peak describe the same label.
        scores[max(0, y-12):y+13, max(0, x-16):x+17] = 0
        _, other, _, (x, y) = cv2.minMaxLoc(scores)
        peaks.append((other, x+w//2, y+h//2+66, w))

    score, x, y, width = max(peaks)
    if score < .62 or any(s > score-.06 and (abs(u-x) > 16 or abs(v-y) > 12)
                          for s, u, v, _ in peaks):
        raise PublicLabelUncertain("Unconfirmed scout label")
    return x, y, width


def _outlined_lines(image):
    # Independent of OCR and template correlation. Look for a narrow row
    # of light strokes with dark outlines both above and below. Count the
    # occupied columns too, so a single reflection doesn't look like text.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    low = cv2.erode(gray, np.ones((9, 1), np.uint8))
    light = cv2.inRange(image, (135, 145, 145), (255, 255, 255))
    strokes = ((light != 0) & (low < 85) & (cv2.subtract(gray, low) >= 95)).astype(np.uint8)

    def count(mask, w, h):
        return cv2.boxFilter(mask, -1, (w, h), normalize=False)

    rails = count((gray <= 80).astype(np.uint8), 19, 3)
    columns = (count(strokes, 1, 5) > 0).astype(np.uint8)
    dense = (count(strokes, 19, 5) >= 30) & (count(columns, 19, 1) >= 14)
    dense[4:-4] &= (rails[:-8] >= 19) & (rails[8:] >= 19)
    dense[:4] = dense[-4:] = False
    stats = cv2.connectedComponentsWithStats(dense.astype(np.uint8))[2]
    for x, y, w, h, area in stats[1:]:
        if w >= 10 and area >= 30:
            yield int(x+w//2), int(y+h//2), int(w)


def _cover(image, x, y, width, *, partial=False):
    # Extend beyond the glyphs to include colored suffixes, ornaments and
    # the shield. A stroke-only match can be off-centre within the name.
    half = width//2 + (44 if partial else 18)
    badge = 40 if partial else 21
    image[max(y-11, 0):y+12, max(x-half, 0):x+half+1] = 0
    image[max(y-34, 0):y+1, max(x-badge, 0):x+badge+1] = 0


def private_battle_crop(frame, boxes, bounds, *, public_names=False, audit=None):
    """Return a masked copy before drawing any public direction/zone markers."""
    if frame.shape != (720, 1280, 3) or not boxes:
        raise ValueError("Missing normalized scout evidence")
    try:
        castle = _castle_label(frame, boxes)
    except PublicLabelUncertain:
        if not public_names:
            raise
        castle = None
        if audit is not None:
            audit["public_label"] = "unresolved"
    safe = frame.copy()
    safe[:285, :302] = safe[:285, 978:] = 0
    safe[430:, :229] = safe[430:, 1051:] = 0
    safe[502:] = 0  # Include the rounded top of the lower buttons.
    left, top, right, bottom = bounds
    crop = safe[top:bottom, left:right]
    for x, y, width in _outlined_lines(crop):
        if (castle is None or abs(y+top-castle[1]) > 10
                or abs(x+left-castle[0]) > castle[2]//2):
            _cover(safe, x+left, y+top, width, partial=True)
    if castle is not None:
        _cover(safe, *castle)
    for (x, y, r, b), _ in boxes:
        safe[max(y-6, 0):b+6, max(x-8, 0):r+8] = 0
    return crop
