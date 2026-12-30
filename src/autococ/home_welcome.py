"""Shared home HUD anchors for returning to the village."""
from . import account_guard as campaign

BACKGROUND = ((8, 20, 63, 62), (109, 52, 164, 76), (1145, 166, 1226, 208), (1169, 672, 1225, 709))


def item(frame, point):
    return dict(point=point, sha256=campaign.digest(frame.screenshot_path),
                captured=frame.observations["observed_at_monotonic"])
