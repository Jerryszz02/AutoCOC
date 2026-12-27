"""Only a current, cost-free closed chest can authorize a single strike."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autococ import campaign_chest as b, tool_campaign as c
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot


@pytest.fixture
def frame(monkeypatch, tmp_path):
    shot = tmp_path/"frame.png"
    shot.write_bytes(b"synthetic")
    monkeypatch.setattr(b, "image_at", lambda path: object())
    monkeypatch.setattr(b.rewards, "_score", lambda *a: .999)
    monkeypatch.setattr(b.rewards, "_hammers", lambda image: (4, [.3]*4))
    rows = [dict(text="点击！", bbox=[594, 162, 662, 202], confidence=.99),
            dict(text="普通", bbox=[604, 513, 656, 548], confidence=.99)]
    return SceneSnapshot("unknown", 0., shot, dict(ocr=rows, buttons=[], source_resolution=[2560, 1440]))


@pytest.mark.parametrize("issue", ["ok", "rare", "delayed", "rare4", "weak", "offer", "宝石", "跳过", "登录", "确认",
                                  "free", "title", "location", "extra", "template", "zero", "missing", "overlay"])
def test_closed_chest_only(frame, issue, monkeypatch):
    obs = frame.observations
    if issue in ("rare", "rare4"):
        obs["ocr"][1]["text"] = "稀有"
    if issue == "delayed":
        obs["ocr"].append(dict(text="跳过", bbox=[1172, 640, 1213, 665], confidence=.99))
    if issue in ("ok", "rare", "delayed"):
        if issue == "rare":
            monkeypatch.setattr(b.rewards, "_hammers", lambda image: (3, [0, .3, .3, .3]))
        proof = b.chest(frame)
        assert proof["remaining"] == (3 if issue == "rare" else 4)
        assert proof["button"]["point"] == [640, 390]
        return
    if issue == "weak":
        obs["ocr"][0]["confidence"] = .81
    elif issue == "offer":
        obs["buttons"] = [dict(name="purchase")]
    elif issue == "title":
        obs["ocr"][0]["text"] = "点击购买"
    elif issue == "location":
        obs["ocr"][0]["bbox"] = [0, 0, 50, 100]
    elif issue == "extra":
        obs["ocr"] *= 2
    elif issue == "template":
        monkeypatch.setattr(b.rewards, "_score", lambda *a: .97)
    elif issue in ("zero", "missing"):
        monkeypatch.setattr(b.rewards, "_hammers", lambda image: (0, [0]*4) if issue == "zero" else None)
    elif issue == "overlay":
        obs["account_in_use"] = {}
    elif issue != "rare4":
        obs["ocr"].append(dict(obs["ocr"][0], text=issue))
    with pytest.raises(FlowError):
        b.chest(frame)


@pytest.mark.parametrize("issue", ["ok", "skip", "mismatch", "duplicate", "crash", "downgrade"])
def test_each_explicit_step_is_exclusive(tmp_path, frame, issue, monkeypatch):
    root = tmp_path/"ledger"
    folder = root/"review-test"
    session = Mock(directory=folder/"chest-4", client_version="19.32.21", action_count=0, _uncertain_input=False)
    session.directory.mkdir(parents=True)
    session.events_path = session.directory/"events.jsonl"
    session.config.ocr = None
    evidence = dict(run="test", pending="pending")
    monkeypatch.setattr(b.recovery, "pending", lambda *a: "pending")
    monkeypatch.setattr(b, "ChestRecognizer", lambda *a: SimpleNamespace())
    monkeypatch.setattr(b.time, "sleep", lambda *a: None)
    proof = b.chest(frame)
    second = dict(proof, sha256="b"*64)
    if issue == "mismatch":
        second["remaining"] = 3
    if issue == "duplicate":
        second = proof
    session.observe.side_effect = [SimpleNamespace(observations=dict(battle_reward=row, observed_at_monotonic=t))
                                   for t, row in enumerate([proof, second])]*2
    name = "chest-3" if issue == "skip" else "chest-4"
    intent = folder/f"{name}-intent.json"
    returned = folder/f"{name}-returned.json"

    def act(snapshot, point, *, reason):
        assert intent.exists() and reason == b.STRIKE
        if issue == "crash":
            raise OSError()
        session.action_count = 1
        session.events_path.write_bytes(b"ok")

    session.tap.side_effect = act
    if issue == "ok":
        assert b.strike(session, root, evidence, name, "ordinary")["pending"]
        assert returned.exists() and session.tap.call_count == 1
    else:
        with pytest.raises((OSError, FlowError)):
            b.strike(session, root, evidence, name, "rare" if issue == "downgrade" else "ordinary")
        assert not returned.exists()
    if issue in ("ok", "crash"):
        with pytest.raises(FileExistsError):
            b.strike(session, root, evidence, name, "ordinary")
        assert session.tap.call_count == 1
    else:
        assert not intent.exists() and not session.tap.called


@pytest.mark.parametrize("name", ["chest-5", "chest-0", "chest--1", "chest-4", "chest-1"])
def test_no_arbitrary_stages_or_model_authorizations(name):
    with pytest.raises(FlowError):
        c.run(name, Path("missing"), live=True, reviewed="invalid", allow_games=name in b.STAGES)
