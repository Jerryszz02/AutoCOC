"""Local visual proof for reusing the immediately preceding two troop positions."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .deployment import _minimum_zoom_motion
from .hybrid_battle_map import ObscuredGrass, _grass, image_at, validate_ground
from .terrain import measure_camera_motion


def _need(ok):
    if not ok:
        raise ObscuredGrass("Planned deployment ground no longer clear")


def _offset(first, current, points):
    motion = measure_camera_motion(first, current, verify_landmarks=True)
    _need(_minimum_zoom_motion(motion) and motion["inliers"] >= max(80, .95*motion["matched_points"]))
    (a, b, tx), (c, d, ty) = motion["affine"]
    offsets = {(round((a-1)*x+b*y+tx), round(c*x+(d-1)*y+ty)) for x, y in points}
    _need(len(offsets) == 1)
    dx, dy = offsets.pop()
    _need(max(abs(dx), abs(dy)) <= 1)
    return dx, dy


def _patch(image, x, y):
    return image[y-4:y+5, x-4:x+5]


def _changes(a, b, threshold):
    return int(np.count_nonzero(cv2.absdiff(a, b).max(axis=2) > threshold))


def _check_strip(images, offsets, x, y, sign):
    """Register for measurement only. Never change an input coordinate."""
    centers = []
    for (image, grass, smooth), (dx, dy) in zip(images, offsets):
        u, v = x+dx, y+dy
        strip = [(u-round(.6*k), v+sign*round(.8*k)) for k in range(8, 29)]
        _need(all(smooth[j, i] >= 220 for i, j in strip))
        anchor = _patch(image, *strip[-1])
        center = _patch(image, u, v)
        if not centers:
            original = anchor
        else:
            _need(_changes(anchor, original, 8) <= 8
                  and _patch(grass, u, v).mean() >= 50 and center.std(axis=(0, 1)).mean() >= 12
                  and _changes(center, centers[0], 32) >= 32)
        centers.append(center)
    # Movement starts with the confirmed wizard pair and continues through
    # both archer reads. A static obstruction cannot explain this sequence.
    _need(_changes(centers[1], centers[0], 32) >= 41
          and all(_changes(center, centers[1], 32) >= 25 for center in centers[2:])
          and _changes(centers[2], centers[3], 32) >= 4)


def verify_support_ground(frames, points, direction):
    """Require a fresh, ordered four-frame witness on the same stationary map."""
    _need(len(frames) == 4 and direction in ("A", "B") and len(points) == 2 and points[0] != points[1]
          and all(180 <= x <= 440 and 125 <= y <= 480 for x, y in points))
    paths = [frame.screenshot_path for frame in frames]
    seen = [frame.observations for frame in frames]
    _need(len(set(paths)) == 4 and len({o.get("frame_id") for o in seen}) == 4
          and all(f.scene == "battle" and .8 <= f.confidence <= 1 for f in frames))
    for o in seen:
        hud = o["battle"]
        _need(o.get("frame_id") and not o.get("repeated_pixels") and hud.get("phase") == "active"
              and type(hud.get("countdown_seconds")) is int and 1 <= hud["countdown_seconds"] <= 180
              and .9 <= (hud.get("countdown_evidence") or {}).get("confidence", 0) <= 1)
    times = [o["observed_at_monotonic"] for o in seen]
    clocks = [o["battle"]["countdown_seconds"] for o in seen]
    _need(all(math.isfinite(t) for t in times) and times[-1]-times[0] < 15
          and all(a < b for a, b in zip(times, times[1:]))
          and all(a >= b for a, b in zip(clocks, clocks[1:]))
          and all(abs(t+sec-times[0]-clocks[0]) <= 2 for t, sec in zip(times, clocks)))
    offsets = [(0, 0)]+[_offset(paths[0], path, points) for path in paths[1:]]
    images = []
    neighborhood = [(x+i, y+j) for x, y in points for i in range(-1, 2) for j in range(-1, 2)]
    for path in paths:
        image = image_at(path)
        try:
            validate_ground(image, neighborhood)
        except ObscuredGrass:
            # The first image must be clear across the full registration
            # uncertainty. A new ridge is a hard veto on every image.
            _need(images)
        grass = _grass(image)
        images.append((image, grass, cv2.blur(grass, (9, 9))))
    for x, y in points:
        _check_strip(images, offsets, x, y, -1 if direction == "A" else 1)
    return dict(frames=list(map(str, paths)), points=points, offsets=[list(v) for v in offsets])
