"""Battlefield normalization and terrain mask for the fixed-plan grid."""
from __future__ import annotations

import cv2

from .errors import FlowError
from .images import read_frame


def image_at(path):
    image = read_frame(path)
    if image is None or image.shape[:2] != (1440, 2560):
        raise FlowError("Hybrid battle requires a full 2560x1440 capture")
    return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)


def _grass(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (27, 65, 70), (85, 235, 255))
