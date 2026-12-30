"""Local, detection-only privacy pass for normalized 1280 x 720 scout frames."""

import cv2
import numpy as np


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


def _cover(image, x, y, width):
    # Extend beyond the glyphs to include colored suffixes, ornaments and
    # the shield. A stroke-only match can be off-centre within the name.
    half = width//2 + 44
    badge = 40
    image[max(y-11, 0):y+12, max(x-half, 0):x+half+1] = 0
    image[max(y-34, 0):y+1, max(x-badge, 0):x+badge+1] = 0
