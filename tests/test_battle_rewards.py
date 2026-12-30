"""The new client must reject unverifiable and conflicting reward amounts."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autococ.battle_rewards import observe_battle_chest_currency_banner, record_chest_home
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot


FIXTURES = Path(__file__).parent / "fixtures" / "battle_rewards"
NEW_PROVENANCE = json.loads((FIXTURES / "083520-provenance.json").read_text(encoding="utf-8"))


def test_missing_or_conflicting_banner_never_invents_currency():
    source = NEW_PROVENANCE["fixtures"]["home_banner"]
    path = FIXTURES / source["fixture"]
    assert observe_battle_chest_currency_banner(path, [], client_version="19.32.21") is None
    assert observe_battle_chest_currency_banner(path, source["recorded_ocr"], client_version="18.600.7") is None
    too_confident = [dict(item, confidence=1.01) if "一个宝箱并获得了" in item["text"] else item
                     for item in source["recorded_ocr"]]
    assert observe_battle_chest_currency_banner(path, too_confident, client_version="19.32.21") is None
    conflicting = source["recorded_ocr"] + [dict(
        next(item for item in source["recorded_ocr"] if "一个宝箱并获得了" in item["text"]),
        text="一个宝箱并获得了123X金币")]
    assert observe_battle_chest_currency_banner(path, conflicting, client_version="19.32.21") is None


def test_confirmed_banner_is_bound_to_distinct_home_frames(tmp_path):
    source = NEW_PROVENANCE["fixtures"]["home_banner"]
    path = FIXTURES / source["fixture"]
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == source["fixture_sha256"]
    other = tmp_path / "home.png"
    other.write_bytes(data)
    frames = [SceneSnapshot("village", 1, image, dict(frame_id=str(index), resources={},
               ocr=source["recorded_ocr"])) for index, image in enumerate((path, other))]
    session = SimpleNamespace(client_version="19.32.21", config=SimpleNamespace(
        game=SimpleNamespace(baseline_resolution=(1280, 720))))
    receipt = {}
    record_chest_home(session, frames, receipt, require_currency=True)
    assert receipt["currency_reward_observed"] and receipt["reward_amount"] > 0
    with pytest.raises(FlowError):
        record_chest_home(session, [frames[0], frames[0]], {}, require_currency=True)
