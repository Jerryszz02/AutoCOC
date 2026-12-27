"""Verify independent offline diagnostics and immutable sample inputs."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import tool_chain as replay


def samples(tmp_path):
    folder = tmp_path / "one" / "frames"
    folder.mkdir(parents=True)
    roles, frames = {}, {}
    for role in ("zoom", "boundary"):
        key = f"one/frames/{role}.png"
        payload = role.encode()
        (tmp_path / key).write_bytes(payload)
        frames[key] = dict(path=key, status="present", sha256=hashlib.sha256(payload).hexdigest())
        roles[role] = key
    case = dict(session="one", roles=roles, actions=[])
    return dict(schema=1, root=str(tmp_path), frames=frames, battles=[case])


def test_bind_session_and_digest(tmp_path):
    data = samples(tmp_path)
    name = data["battles"][0]["roles"]["zoom"]
    path = replay.frame_path(data, "one", name)
    for other in ("two/frames/zoom.png", "../one/frames/zoom.png", str(path)):
        with pytest.raises(ValueError):
            replay.frame_path(data, "one", other)
    path.write_bytes(b"different")
    with pytest.raises(ValueError):
        replay.frame_path(data, "one", name)


def test_report_continues_after_missing_frame_without_claiming_success(tmp_path, monkeypatch):
    data = samples(tmp_path)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(data))
    (tmp_path / data["battles"][0]["roles"]["zoom"]).unlink()
    observer = SimpleNamespace(cards={}, anchors={}, remember=lambda frame: None)
    frame = SimpleNamespace(scene="battle", confidence=.99, observations={})
    monkeypatch.setattr(replay, "ScreenshotRecognizer",
                        lambda config: SimpleNamespace(battle_observer=observer, recognize=lambda _: frame))
    def unreadable(frame):
        raise ValueError("private")

    monkeypatch.setattr(replay.battle, "_roster", unreadable)
    monkeypatch.setattr(replay.battle, "_clear_view", lambda f: object())
    monkeypatch.setattr(replay.battle, "line_options", lambda image: {})
    folder = tmp_path / "out"
    summary = replay.replay(path, folder, [1], active=True)
    assert summary["mode"] == "offline"
    raw = (folder / "checks.jsonl").read_text()
    assert "private" not in raw and str(tmp_path) not in raw
    checks = json.loads(raw)["checks"]
    assert checks["zoom.frame"] == checks["boundary.roster"] == "ValueError"
    assert checks["boundary.scout"] == "rejected"
    assert checks["boundary.motion"] == checks["boundary.archer"] == "missing"
    assert checks["boundary.lines"] == "no_line" and checks["active.archer"] == "missing"
    with pytest.raises(FileExistsError):
        replay.replay(path, folder)
    for cases in ([], [1, 1], [0], [2]):
        with pytest.raises(ValueError):
            replay.replay(path, tmp_path / "other", cases)
