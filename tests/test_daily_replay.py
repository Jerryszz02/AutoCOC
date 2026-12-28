import json
from pathlib import Path

import pytest

from autococ import daily_replay as replay
from autococ.errors import FlowError
from autococ.local_navigation import Intent, Page


def fixture(tmp_path, monkeypatch, *, issue=True):
    directory = tmp_path / "20261227-012345-123456-a1b2c3d4"
    folder = directory / "frames"
    folder.mkdir(parents=True)
    events = []

    def add(kind, n, **values):
        events.append(dict(run=directory.name, kind=kind, frame_number=n, monotonic=len(events), **values))

    add("session_connected", 0, client_version="19.32.21", client_version_code=190032022, logical_display_id=3)
    for n, page in enumerate(["home", "home", "menu", "army", "army"], 1):
        frame = folder / f"{n:05}-example.png"
        frame.write_bytes(str(n).encode())
        add("observation", n, scene="village" if page == "home" else "search" if page == "menu" else "training",
            confidence=1, frame=str(frame), observations=dict(frame_id=str(n), page=page))
        if n in (1, 3) and issue:
            point = [82, 628] if n == 1 else [195, 518]
            add("tap", n, frame=str(frame), point=point)
            params = dict(operation="tap", input_id=n, point=[2*k for k in point], display=3)
            add("input_prepared", n, **params)
            add("input_returned", n, simulated=False, **params)

    def pages(frame, *_):
        name = frame.observations["page"]
        return Page(name, Intent("tap", (82, 628) if name == "home" else (195, 518)) if name != "army" else None)

    monkeypatch.setattr(replay, "recognize", pages)
    (directory / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    return replay.Recording(directory, tmp_path)


def test_seek_from_input_before_failure(tmp_path, monkeypatch):
    source = fixture(tmp_path, monkeypatch)
    Path(source.views[1]["frame"]).unlink()  # An irrelevant frame must not be decoded.
    assert len(list(source.steps())) == 5
    result = replay.replay(source, "menu", at=4)
    assert result["start"] == 3 and result["outcome"] == "observed"
    assert [r["page"] for r in result["frames"]] == ["menu", "army", "army"]


@pytest.mark.parametrize("change", ["time", "point", "new_action"])
def test_first_difference_cuts_off_old_evidence(change, tmp_path, monkeypatch):
    source = fixture(tmp_path, monkeypatch)
    if change == "point":
        source.controls[1][0]["point"] = [81, 628]
        for e in source.controls[1][1:]:
            e["point"] = [162, 1256]
    if change == "new_action":
        source.controls[3].clear()
    Path(source.views[4]["frame"]).unlink()
    result = replay.replay(source, "menu", delay_ms=int(change == "time"))
    assert result["outcome"] == "diverged"
    assert result["first_difference"] == result["frames"][-1]["frame"] == (3 if change == "new_action" else 1)


@pytest.mark.parametrize("change", ["input_id", "simulated", "display", "missing", "frame", "unknown"])
def test_bad_recording(change, tmp_path, monkeypatch):
    source = fixture(tmp_path, monkeypatch)
    if change == "missing":
        Path(source.views[2]["frame"]).unlink()
    elif change == "frame":
        source.views[2]["frame"] = source.views[1]["frame"]
    elif change == "unknown":
        source.controls[1].pop()
    else:
        source.controls[1][-1][change] = 99
    with pytest.raises(FlowError):
        replay.replay(source, "menu")
