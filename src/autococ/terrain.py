"""Measure cloud cover and map alignment for live scouting and battle observation."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from pathlib import Path
import math

from .images import read_frame
from .errors import SceneError


def measure_cloud_cover(screenshot_path: str | Path) -> dict:
    """Reject the broad pale veil seen during enemy-village arrival."""
    import cv2

    source = read_frame(screenshot_path, cv2.IMREAD_COLOR)
    if source is None:
        raise SceneError(f"Unable to decode scout screenshot: {screenshot_path}")
    image = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    region = hsv[150:490, 240:1050]
    fraction = float(((region[:, :, 1] < 45) & (region[:, :, 2] > 210)).mean())
    controls = hsv[500:590, :180]
    control_fraction = float(((controls[:, :, 1] < 60) & (controls[:, :, 2] > 210)).mean())
    # A thin cloud can leave the map readable while washing out its controls.
    # Pale map tiles alone do not satisfy this second condition.
    obscured = fraction >= .25 or (fraction >= .1 and control_fraction >= .5)
    return {"obscured": obscured, "pale_fraction": round(fraction, 6),
            "roi_at_1280x720": [240, 150, 1050, 490], "threshold": .25,
            "control_pale_fraction": round(control_fraction, 6),
            "control_roi_at_1280x720": [0, 500, 180, 590],
            "joint_map_threshold": .1, "control_threshold": .5}


def _stationary_landmarks(points, targets, distances):
    """Require exact, high-similarity correspondences throughout the map."""
    import numpy as np

    strong = np.asarray(distances) < 12
    fixed = strong & np.all(points == targets, axis=1)
    count = int(fixed.sum())
    if count < 200 or count < .9 * strong.sum():
        return None
    grid = np.histogram2d(*points[fixed].T, bins=[[240, 645, 1050], [150, 320, 490]])[0]
    if grid.min() < 25:
        return None
    return {"matched_points": int(strong.sum()), "inliers": count, "quadrants": grid.astype(int).tolist()}


_feature_cache: ContextVar[dict | None] = ContextVar("camera_features", default=None)


@contextmanager
def camera_feature_scope():
    """Share ORB extraction within a single attack, never a motion decision."""
    cache = {}
    token = _feature_cache.set(cache)
    try:
        yield
    finally:
        cache.clear()
        _feature_cache.reset(token)


def _camera_features(image):
    import cv2
    import numpy as np

    # The resized grayscale bytes are the detector input. Never key by a
    # filename or a prior match, and never retain the source pixels here.
    cache = _feature_cache.get()
    if cache is not None:
        key = hashlib.sha256(image).digest()
        if key in cache:
            cache[key] = cache.pop(key)
            return cache[key]
    mask = np.zeros((720, 1280), dtype=np.uint8)
    mask[150:490, 240:1050] = 255
    features = cv2.ORB_create(nfeatures=1200).detectAndCompute(image, mask)
    if cache is not None:
        if len(cache) >= 6:
            del cache[next(iter(cache))]
        cache[key] = features
    return features


def measure_camera_motion(before_path: str | Path, after_path: str | Path, *,
                          verify_landmarks: bool = False) -> dict:
    """Compare map features only; unknown correspondence never authorizes a retry."""
    import cv2
    import numpy as np

    result = {"stationary": None, "matched_points": 0, "inliers": 0, "affine": None,
              "roi_at_1280x720": [240, 150, 1050, 490]}
    features = []
    for path in (before_path, after_path):
        source = read_frame(path, cv2.IMREAD_GRAYSCALE)
        if source is None:
            raise SceneError(f"Unable to decode camera screenshot: {path}")
        image = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
        points, descriptors = _camera_features(image)
        if descriptors is None:
            return result
        features.append((points, descriptors))
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(features[0][1], features[1][1])
    matches = [match for match in matches if match.distance < 40]
    result["matched_points"] = len(matches)
    if len(matches) < 40:
        return result
    before = np.float32([features[0][0][match.queryIdx].pt for match in matches])
    after = np.float32([features[1][0][match.trainIdx].pt for match in matches])
    affine, inliers = cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC, ransacReprojThreshold=3)
    if affine is None or inliers is None or not np.isfinite(affine).all():
        return result
    count = int(inliers.sum())
    result.update(inliers=count, affine=affine.tolist())
    # Repetitive buildings produce mismatched descriptors. Only re-evaluate a
    # near-identity fit, never a measured movement or an unlocated camera.
    if (verify_landmarks and .75 <= count / len(matches) < .8
            and np.max(np.abs(affine - np.eye(2, 3))) < .001):
        fixed = _stationary_landmarks(before, after, [match.distance for match in matches])
        if fixed:
            result.update(stationary=True, exact_landmarks=fixed)
            return result
    # A zoom/rotation or inconsistent matches are not evidence of a stationary map.
    if (count < 40 or count / len(matches) < .8 or abs(affine[0, 0] - 1) > .02
            or abs(affine[0, 1]) > .02):
        return result
    result["stationary"] = math.hypot(float(affine[0, 2]), float(affine[1, 2])) < 8
    return result
