import hashlib
import json
from pathlib import Path

import pytest


def test_compare_keeps_misses_detects_drift_and_duplicate_keys(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from tool_compare import compare
    original = tmp_path/"source.png"
    original.write_bytes(b"synthetic")
    base = dict(source=str(original), digest=hashlib.sha256(original.read_bytes()).hexdigest(),
                id="first", ms=5, outcome="read")
    paths = [tmp_path/n for n in ("base", "after", "repeat")]
    for p, outcome in zip(paths, ("FlowError", "read", "wrong_page")):
        p.mkdir()
        (p/"frames.jsonl").write_text(json.dumps(dict(base, outcome=outcome))+"\n")
    summary = compare(paths, tmp_path/"out")
    assert summary["repeat_differences"] == 1 and summary["runs"][0]["outcomes"] == {"FlowError": 1}
    with pytest.raises(FileExistsError):
        compare(paths, tmp_path/"out")
    data = paths[-1]/"frames.jsonl"
    data.write_text(json.dumps(dict(base, digest="wrong")))
    with pytest.raises(ValueError):
        compare(paths, tmp_path/"other")
    data.write_text((json.dumps(base)+"\n")*2)
    with pytest.raises(ValueError):
        compare(paths, tmp_path/"duplicate")


def test_timeline_does_not_promote_intent_to_effect(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from tool_review import timeline
    report = dict(run_id="test", provenance={}, mode="live", failures=1, task_results=[])
    item = dict(input_id=1, operation="tap", point=[8, 10])
    events = [dict(kind="tap", reason="private"), dict(kind="input_prepared", **item)]
    info, rows = timeline(report, events)
    assert info["unpaired"] == [1] and info["transport"] == "unknown"
    assert "private" not in str(rows)
    events.append(dict(kind="input_returned", **item))
    info, _ = timeline(report, events)
    assert not info["unpaired"] and info["counts"]["hybrid_batch"] == 0
    with pytest.raises(ValueError):
        timeline(report, events + events)
