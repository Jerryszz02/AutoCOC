"""Local-only western approach geometry, in the 1280 × 720 action space."""
from __future__ import annotations

import cv2
import numpy as np

from .errors import FlowError
from .images import read_frame
from .terrain import _western_line_frontier


def image_at(path):
    image = read_frame(path)
    if image is None or image.shape[:2] != (1440, 2560):
        raise FlowError("Hybrid battle requires a full 2560x1440 capture")
    return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)


def _grass(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (27, 65, 70), (85, 235, 255))


def _thin_red(image, width):
    # Thin red edge on an isometric tile. Broad roofs cannot establish a line.
    blue, green, red = cv2.split(image.astype(np.int16))
    contrast = (red - (green + blue) // 2).clip(0, 255).astype(np.uint8)
    thin = cv2.morphologyEx(contrast, cv2.MORPH_TOPHAT, np.ones((width, width), np.uint8))
    return ((thin >= 18) & (red > green + 18) & (red > blue + 25)).astype(np.uint8)


def _ridge(image):
    mask = _thin_red(image, 5)
    mask[:100] = mask[495:] = 0
    mask[:, :100] = mask[:, 600:] = 0
    return mask


def line_options(image):
    """Require one supported outer sweep with clear ground along its entire length."""
    ridge = _ridge(image)
    frontier = _western_line_frontier(ridge)
    return _project(ridge, frontier, cv2.blur(_grass(image), (9, 9)))


def native_options(image, path):
    """Recover thin edges lost in downsampling on the same selected frame."""
    source = read_frame(path)
    if (source is None or source.shape != (1440, 2560, 3)
            or not np.array_equal(cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA), image)):
        raise FlowError("Hybrid boundary frame changed")
    # Keep the same two-pixel action-space radius at twice the resolution.
    # At least two source pixels in a cell must independently meet the contrast test.
    red = _thin_red(source[:1000, :1200], 9)
    native = np.zeros(image.shape[:2], np.uint8)
    native[:500, :600] = red.reshape(500, 2, 600, 2).sum(axis=(1, 3)) >= 2
    native[:100] = native[495:] = 0
    native[:, :100] = 0
    baseline = _ridge(image)
    frontier = np.minimum.reduce([_western_line_frontier(mask) for mask in (baseline, native, baseline | native)])
    grass = cv2.resize(_grass(source), (1280, 720), interpolation=cv2.INTER_AREA)
    ground = np.minimum(cv2.blur(grass, (9, 9)), cv2.blur(_grass(image), (9, 9)))
    return _project(native, frontier, ground, baseline)


def _project(ridge, frontier, grass, baseline=None):
    frontier = np.min(np.lib.stride_tricks.sliding_window_view(frontier, 7), axis=1)
    support = cv2.dilate(ridge, np.ones((3, 3), np.uint8))
    corroboration = None if baseline is None else cv2.dilate(baseline, np.ones((3, 3), np.uint8))
    options = {}
    # Project onto fixed isometric axes. Search connected runs, never interpolate
    # across a fold, and veto any closer diagonal at the same height.
    for direction, sign, start, end in (("A", -1, 125, 300), ("B", 1, 360, 480)):
        ys = np.arange(start, end + 1)
        xs = (np.arange(100, 560)[:, None] + sign * (ys - start) / .75).round().astype(int)
        xs = xs.clip(0, 799)
        supported = support[ys, xs] > 0
        # At most two missed scanlines, with positive support at both ends.
        joined = cv2.morphologyEx(supported.astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((1, 3), np.uint8)).astype(bool)
        best = None
        for offset in (32, 26):
            taps = xs - offset
            valid = (joined & (taps >= 180) & (taps <= 440)
                     & ((ys >= 210) | (taps >= 230))
                     & (ys + .75 * taps >= 360) & (ys - .75 * taps <= 265)
                     & (taps + 13 < frontier[ys - 3]) & (grass[ys, taps] >= 220))
            for row in np.flatnonzero(valid.sum(axis=1) >= 49):
                bounds = np.flatnonzero(np.diff(np.r_[False, valid[row], False]))
                for low, stop in bounds.reshape(-1, 2):
                    hits = np.flatnonzero(supported[row, low:stop]) + low
                    if len(hits) < 45:
                        continue
                    i, j = hits[0], hits[-1]
                    if j - i < 48 or len(hits) < .93 * (j - i + 1) or taps[row, i:j+1].min() > 330:
                        continue
                    # Never combine incomplete lines. Require the full native
                    # sweep above and independent support in the smaller view.
                    if (corroboration is not None
                            and (corroboration[ys[i:j+1], xs[row, i:j+1]] > 0).mean() < .80):
                        continue
                    score = int(j-i), offset, -int(taps[row, i])
                    if best is None or score > best[0]:
                        indices = np.linspace(i, j, 10).round().astype(int)
                        points = [[int(taps[row, k]), int(ys[k])] for k in indices]
                        best = score, points
        if best:
            options[direction] = best[1]
    return options


class ObscuredGrass(FlowError):
    """All points are outside the frontier, but the grass is no longer clear."""


def validate_ground(image, points):
    """After combat the red line fades. Veto obstructions or new outer ridges."""
    grass = cv2.blur(_grass(image), (9, 9))
    frontier = _western_line_frontier(_ridge(image))
    obscured = False
    for x, y in points:
        if frontier[y-3:y+4].min() <= x + 13:
            raise FlowError("Planned deployment ground no longer clear")
        obscured |= bool(grass[y, x] < 220)
    if obscured:
        raise ObscuredGrass("Planned deployment ground no longer clear")


def flank_boxes(points, direction):
    # Look inside the frontier, normal to the selected side. Two disjoint ROIs.
    dy = 39 if direction == "A" else -39
    return [[x + 33, y + dy - 24, x + 81, y + dy + 24] for x, y in (points[0], points[-1])]


def flank_state(before, current, box):
    """Conservative visual proxy for a textured outer target replaced by ground."""
    x, y, right, bottom = box
    a, b = before[y:bottom, x:right], current[y:bottom, x:right]
    target = _grass(a) == 0
    edges = cv2.Canny(a, 65, 135) > 0
    smoke = cv2.inRange(cv2.cvtColor(b, cv2.COLOR_BGR2HSV), (0, 0, 145), (180, 56, 255))
    if (target.mean() < .32 or (target & edges).mean() < .05 or (smoke > 0).mean() > .12):
        return "unknown"
    changed = cv2.absdiff(a, b).max(axis=2) > 30
    if ((_grass(b)[target] > 0).mean() >= .72 and changed[target].mean() >= .75
            and (cv2.Canny(b, 65, 135) > 0).mean() < .55 * edges.mean()):
        return "cleared"
    return "present" if changed[target].mean() < .25 else "unknown"
