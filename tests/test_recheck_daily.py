import json
from types import SimpleNamespace

import pytest

from autococ.errors import FlowError
from scripts import recheck_daily as history


def recording(root, n):
    run = f"20261228-01010{n}-123456-12345678"
    directory = root / run
    folder = root / ("review-" + run)
    directory.mkdir()
    folder.mkdir()
    before = dict(gold=5000, elixir=0, dark_elixir=0, gems=3)
    after = dict(before, gold=3300)
    net = dict.fromkeys(after, 0) | {"gold": -1700}
    single = dict(initial=before, final=after, net=net)
    loot = dict(gold=100, elixir=0, dark_elixir=0)
    metrics = dict(receipt_kind="battle", search_count=1, search_cost_gold=1800,
                   inventory_delta=net, settlement_observed=dict(loot=loot, bonus=dict.fromkeys(loot, 0)))
    for key in loot:
        metrics.update({f"battle_credited_{key}": loot[key], f"overflow_{key}": 0, f"chest_credited_{key}": 0})
    report = dict(run_id=run, provenance=dict(client_version="19.32.21", effective_config_sha256="config",
                  source_fingerprint_sha256="source", single_round=single), task_results=[dict(metrics=metrics)])
    file = root / f"run-{run}.json"
    file.write_text(json.dumps(report))
    pending = folder / "single-pending.json"
    pending.write_text(json.dumps(dict(run=run, action="battle")))
    events = directory / "events.jsonl"
    events.write_text("{}")
    pair = []
    for i in (1, 2):
        path = folder / f"return-{i}-123.png"
        path.write_bytes(bytes([i]))
        pair.append(dict(file=path.name, sha256=history.campaign.digest(path)))
    receipt = dict(run=run, passed=False, initial=before, final=after, gems_spent=0, home=pair,
                   report_sha256=history.campaign.digest(file), pending_sha256=history.campaign.digest(pending),
                   events_sha256=history.campaign.digest(events), paid_searches=1, game_gold=1800)
    (folder / "receipt.json").write_text(json.dumps(receipt))
    return directory


@pytest.fixture
def check(tmp_path, monkeypatch):
    ref = tmp_path / "ref"
    ref.write_bytes(b"reference")
    monkeypatch.setattr(history.campaign, "account", lambda *_: None)
    monkeypatch.setattr(history, "inventory", lambda _: dict(gold=3300, elixir=0, dark_elixir=0, gems=3))

    def run(*directories, rules="v1", full=False):
        return history.recheck(directories, reference=ref, rules=rules, cache=tmp_path / "cache",
                               reader=SimpleNamespace(recognize=lambda _: None), full=full)
    return run


def test_prefix_reuse_append_and_rule_change(check, tmp_path):
    a, b = recording(tmp_path, 1), recording(tmp_path, 2)
    assert not check(a)[0]["reused"]
    assert [r["reused"] for r in check(a, b)] == [True, False]
    assert all(r["reused"] for r in check(a, b))
    assert not any(r["reused"] for r in check(a, b, full=True))
    assert not any(r["reused"] for r in check(a, b, rules="v2"))
    receipt = tmp_path / ("review-" + a.name) / "receipt.json"
    receipt.write_bytes(receipt.read_bytes() + b" ")
    assert not any(r["reused"] for r in check(a, b))
    with pytest.raises(FlowError):
        check(b, a)


@pytest.mark.parametrize("change", ["return", "event", "pending", "receipt", "ledger"])
def test_cached_recognition_cannot_hide_changed_evidence(change, check, tmp_path):
    run = recording(tmp_path, 1)
    folder = tmp_path / ("review-" + run.name)
    check(run)
    if change == "return":
        (folder / "return-1-123.png").write_bytes(b"other")
    elif change == "event":
        (run / "events.jsonl").write_bytes(b"other")
    elif change == "pending":
        (folder / "single-pending.json").unlink()
    elif change == "ledger":
        (tmp_path / f"run-{run.name}.json").unlink()
    else:
        (folder / "receipt.json").unlink()
    with pytest.raises(FlowError):
        check(run)
