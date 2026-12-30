"""Verify a defense summary before returning to the village."""
import cv2
import re
from . import campaign_recovery as recovery
from .campaign_recovery import _need

def safe(frame):
    obs = frame.observations
    _need(.8 <= frame.confidence <= 1 and tuple(obs["source_resolution"]) == (2560, 1440)
          and not obs.get("repeated_pixels") and not (obs.get("cloud_cover") or {}).get("obscured")
          and not any(obs.get(k) is not None for k in ("account_in_use", "battle_reward", "battle_reward_claim",
                                                      "settlement", "star_bonus", "surrender_dialog",
                                                      "event_panel", "event_reward_track"))
          and not re.search(recovery.UNSAFE, "".join("".join(r["text"].split()) for r in obs["ocr"])))


def match(image, template, boxes, *, dim=False):
    for x, y, r, b in boxes:
        old, now = template[y:b, x:r], image[y:b, x:r]
        if dim:
            _need(.375*old.mean() < now.mean() < .425*old.mean())
        _need(old.std() > 8 and cv2.matchTemplate(now, old, cv2.TM_CCOEFF_NORMED)[0, 0] >= .98)


def pair(items):
    first, second = items
    _need(first["sha256"] != second["sha256"] and first["point"] == second["point"]
          and 0 < second["captured"]-first["captured"] < 15)
    return second["point"]
