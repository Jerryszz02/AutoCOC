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


def _coverage(image):
    grass = _grass(image)
    return image, grass, cv2.blur(grass, (9, 9))


def _sector(reference, images, offsets, x, y, sign):
    """Compare the same exterior quarter-ring with the pre-battle map."""
    base, _, _ = reference
    # Fixed orthogonal paths and a fixed area avoid picking a convenient
    # ray when the original diagonal crosses a permanent non-grass feature.
    j, i = np.mgrid[0:33, 0:33]
    band = (i*i+j*j >= 16**2) & (i*i+j*j <= 32**2)
    stable = band.copy()
    colors = base[y+sign*j, x-i]
    original = _patch(base, x, y)
    centers = []
    for (image, grass, smooth), (dx, dy) in zip([reference, *images], [(0, 0), *offsets]):
        u, v = x+dx, y+dy
        _need(all(min(smooth[v, u-k], smooth[v+sign*k, u]) >= 220 for k in range(8, 29)))
        area = image[v+sign*j, u-i]
        stable &= (grass[v+sign*j, u-i] > 0) & (cv2.absdiff(area, colors).max(axis=2) <= 8)
        centers.append(_patch(image, u, v))
        if len(centers) >= 3:
            _need(_patch(grass, u, v).mean() >= 50 and centers[-1].std(axis=(0, 1)).mean() >= 12
                  and _changes(centers[-1], original, 32) >= 41)
    _need(3*stable.sum() >= 2*band.sum() and _changes(centers[2], centers[1], 32) >= 41
          and all(_changes(centers[2], patch, 32) >= 25 for patch in centers[3:])
          and _changes(centers[3], centers[4], 32) >= 25)


def _neighborhood(group):
    return [(x+i, y+j) for x, y in group for i in range(-1, 2) for j in range(-1, 2)]


def _returned_camera(reference, images, offsets, hidden, visible, sign):
    """After a one-pixel shake, compare the final terrain at the original coordinates."""
    _need(offsets[-1] == (0, 0) and all(offset != (0, 0) for offset in offsets[1:3])
          and images[-2][2][hidden[1], hidden[0]] < 220)
    base = reference[0]
    _need(np.array_equal(_patch(base, *visible), _patch(images[-1][0], *visible)))
    j, i = np.mgrid[0:33, 0:33]
    band = (i*i+j*j >= 16**2) & (i*i+j*j <= 32**2)
    for x, y in (hidden, visible):
        colors = base[y+sign*j, x-i]
        centers = []
        exact = band.copy()
        for (image, grass, smooth), (dx, dy) in zip([reference, *images], [(0, 0), *offsets]):
            u, v = x+dx, y+dy
            _need(all(smooth[v+sign*round(.8*k), u-round(.6*k)] >= 220 for k in range(8, 29)))
            delta = cv2.absdiff(image[v+sign*j, u-i], colors).max(axis=2)
            exterior = band & (grass[v+sign*j, u-i] > 0)
            _need(20*exterior.sum() >= 19*band.sum() and 3*(exterior & (delta <= 8)).sum() >= 2*band.sum())
            if (dx, dy) == (0, 0):
                exact &= exterior & (delta == 0)
            centers.append(_patch(image, u, v))
            if (x, y) == hidden and len(centers) >= 3:
                _need(_patch(grass, u, v).mean() >= 50 and centers[-1].std(axis=(0, 1)).mean() >= 12
                      and _changes(centers[-1], centers[0], 32) >= 41
                      and _changes(centers[-1], centers[-2], 32) >= 41)
        _need(20*exact.sum() >= 19*band.sum())
        if (x, y) == hidden:
            _need(_changes(centers[2], centers[-1], 32) >= 41)


def _witness(frames, points, direction, size):
    _need(len(frames) == size and direction in ("A", "B") and len(points) == 2 and points[0] != points[1]
          and all(180 <= x <= 440 and 125 <= y <= 480 for x, y in points))
    paths = [frame.screenshot_path for frame in frames]
    seen = [frame.observations for frame in frames]
    _need(len(set(paths)) == size and len({o.get("frame_id") for o in seen}) == size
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
    images = [_coverage(image_at(path)) for path in paths]
    validate_ground(images[0][0], points)
    for image, _, _ in images:
        try:
            validate_ground(image, _neighborhood(points))
        except ObscuredGrass:
            pass  # Never catch a ridge veto, even at a currently clear point.
    sign = -1 if direction == "A" else 1
    proof = dict(frames=list(map(str, paths)), points=points, offsets=[list(v) for v in offsets])
    return images, offsets, sign, proof


def _reference(boundary, frames, points):
    _need(boundary is not None and boundary.scene == "enemy_village" and .8 <= boundary.confidence <= 1
          and boundary.observations["battle"]["phase"] == "scout"
          and boundary.screenshot_path not in {f.screenshot_path for f in frames}
          and not boundary.observations.get("repeated_pixels")
          and boundary.observations["observed_at_monotonic"] < frames[0].observations["observed_at_monotonic"]
          and _offset(frames[0].screenshot_path, boundary.screenshot_path, points) == (0, 0))
    reference = _coverage(image_at(boundary.screenshot_path))
    validate_ground(reference[0], _neighborhood(points))
    return reference


def verify_wizard_ground(frames, points, direction, *, boundary):
    """Check the clear healer receipt and both wizard reads against the original sweep."""
    images, offsets, sign, proof = _witness(frames, points, direction, 3)
    reference = _reference(boundary, frames, points)
    validate_ground(images[0][0], _neighborhood(points))
    hidden = [[x, y] for x, y in points if images[1][2][y, x] < 220]
    _need(len(hidden) == 1 and hidden == [[x, y] for x, y in points if images[2][2][y, x] < 220])
    j, i = np.mgrid[0:33, 0:33]
    band = (i*i+j*j >= 16**2) & (i*i+j*j <= 32**2)
    for x, y in points:
        base = reference[0][y+sign*j, x-i]
        stable = band.copy()
        centers = []
        for (image, grass, smooth), (dx, dy) in zip([reference, *images], [(0, 0), *offsets]):
            u, v = x+dx, y+dy
            _need(all(smooth[v+sign*round(.8*k), u-round(.6*k)] >= 220 for k in range(8, 29)))
            stable &= (grass[v+sign*j, u-i] > 0) & (
                cv2.absdiff(image[v+sign*j, u-i], base).max(axis=2) <= 8)
            centers.append(_patch(image, u, v))
            if [x, y] != hidden[0]:
                validate_ground(image, _neighborhood([(x, y)]))
            elif len(centers) >= 3:
                # The clear-to-obscured transition must be visible after the
                # healer receipt. Camera registration alone cannot establish it.
                _need(min(smooth[y, x], smooth[v, u]) >= 170 and centers[-1].std(axis=(0, 1)).mean() >= 18
                      and _changes(centers[-1], centers[1], 32) >= 40
                      and _changes(centers[-1], centers[0], 32) >= 60)
        _need(4*stable.sum() >= 3*band.sum() and _changes(centers[0], centers[1], 32) >= 60)
        if [x, y] == hidden[0]:
            _need(_changes(centers[2], centers[3], 16) >= 8)
    return dict(proof, boundary=str(boundary.screenshot_path), obscured=hidden[0])


def verify_support_ground(frames, points, direction, *, boundary=None):
    """Require a fresh, ordered four-frame witness on the same stationary map."""
    images, offsets, sign, proof = _witness(frames, points, direction, 4)
    hidden = [(x, y) for x, y in points if images[-1][2][y, x] < 220]
    try:
        validate_ground(images[0][0], _neighborhood(points))
        for x, y in points:
            _check_strip(images, offsets, x, y, sign)
        return proof
    except ObscuredGrass:
        if len(hidden) != 1 or boundary is None:
            raise
    x, y = hidden[0]
    visible = [p for p in points if tuple(p) != (x, y)]
    for image, _, _ in images[-2:]:
        validate_ground(image, _neighborhood(visible))
    validate_ground(images[0][0], _neighborhood(hidden))
    reference = _reference(boundary, frames, points)
    try:
        _sector(reference, images, offsets, x, y, sign)
    except ObscuredGrass:
        _returned_camera(reference, images, offsets, (x, y), visible[0], sign)
        proof["camera_returned"] = True
    return dict(proof, boundary=str(boundary.screenshot_path), obscured=[x, y])
