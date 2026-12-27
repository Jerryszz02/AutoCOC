"""A returned victory with missing placements is still a failed operation."""
from copy import deepcopy
import os

import pytest

from autococ import campaign_home_idle as home, returned_ground as review, tool_campaign as campaign
from autococ.errors import FlowError

RUN = "20260508-112244-123456-11223344"
PREVIOUS = "20260507-222122-321123-11223355"


@pytest.mark.parametrize("fault", ["", "claim", "login", "button", "duplicate", "missing", "cost",
                                   "repeat", "scene", "weak", "display", "account"])
def test_transition_is_only_a_noninteractive_cross_check(tmp_path, monkeypatch, fault):
    from autococ.home_evidence import RESOURCE_ROIS
    rows = [dict(text=str(i+100), confidence=.94, bbox=roi) for i, roi in enumerate(RESOURCE_ROIS.values())]
    balances = dict(zip(RESOURCE_ROIS, range(100, 104)))
    obs = dict(ocr=rows, source_resolution=[2560, 1440], baseline_resolution=[1280, 720], buttons=[])
    path = tmp_path/"transit.png"
    path.write_bytes(b"wrong" if fault == "account" else b"home")
    view = dict(frame=str(path), scene="village" if fault == "scene" else "unknown", confidence=0, observations=obs)
    if fault == "claim":
        obs["battle_reward_claim"] = True
    if fault == "login":
        rows.append(dict(text="登录 验证"))
    if fault == "button":
        obs["buttons"].append(dict(name="attack"))
    if fault == "duplicate":
        rows.append(rows[0])
    if fault == "missing":
        rows.pop()
    if fault == "cost":
        balances["gems"] -= 1
    if fault == "repeat":
        obs["repeated_pixels"] = True
    if fault == "weak":
        rows[0]["confidence"] = .89
    if fault == "display":
        obs["source_resolution"] = [1280, 720]
    monkeypatch.setattr(review.recovery, "_check_home", lambda expected, got: review._need(expected == got))
    if fault:
        with pytest.raises(FlowError):
            review._transition(view, b"home", balances)
    else:
        assert review._transition(view, b"home", balances) is None
        assert view["scene"] == "unknown" and obs["buttons"] == []


@pytest.mark.parametrize("fault", ["", "search", "gold", "gems", "percentage", "stars", "actions",
                                   "attempted_placements", "issued_placements", "deployed_units",
                                   "offensive_actions", "completed", "verified"])
def test_zoom_must_return_empty_after_one_search(fault):
    initial = dict(gold=3100, gems=10)
    final = dict(gold=1300, gems=10)
    deploy = dict(actions=[], completed=False, verified=False, attempted_placements=0, issued_placements=0,
                  deployed_units=0, offensive_actions=0)
    m = dict(deployment=deploy, search_count=1, percentage=0, stars=0)
    if fault in final:
        final[fault] -= 1
    elif fault == "search":
        m["search_count"] = 2
    elif fault in m:
        m[fault] = 1
    elif fault:
        deploy[fault] = [{}] if fault == "actions" else 1
    if fault:
        with pytest.raises(FlowError):
            review._zoom_return(m, initial, final)
    else:
        review._zoom_return(m, initial, final)


@pytest.mark.parametrize("fault", ["", "loss", "changed", "reward", "stars", "victory", "loot", "percent",
                                   "input", "time", "button", "repeat", "other"])
def test_return_is_bound_to_the_verified_settlement(fault):
    result = dict(stars=1, percentage=55, loot=dict(gold=12), bonus=dict(gold=3), event_reward=None,
                  evidence=dict(source="read"))
    if fault == "loss":
        result.update(stars=0, percentage=41)
    m = dict(stars=result["stars"], percentage=result["percentage"], victory=fault != "loss",
             settlement_observed=result)
    views = [dict(frame=str(i), time=i, scene="settlement", confidence=.95, observations=dict(
        settlement=deepcopy(result), buttons=[dict(name="return_home")])) for i in range(3)]
    first = views[0]["observations"]
    if fault == "changed":
        views[1]["observations"]["settlement"]["evidence"] = {}
    if fault == "reward":
        first["battle_reward"] = {"item": "unknown"}
    if fault == "stars":
        m["stars"] = 2
    if fault == "victory":
        m["victory"] = False
    if fault == "percent":
        m["percentage"] = 49
    if fault == "loot":
        first["settlement"]["loot"]["gold"] += 1
    if fault == "button":
        first["buttons"].append(dict(name="claim"))
    if fault == "repeat":
        first["repeated_pixels"] = True
    if fault == "other":
        views[2]["scene"] = "unknown"
    tap = dict(frame="0" if fault == "input" else "1", time=3 if fault == "time" else 1.5)
    if fault in ("", "loss"):
        review._settled(m, views, tap)
    else:
        with pytest.raises(FlowError):
            review._settled(m, views, tap)


def prepared(tmp_path):
    root = tmp_path/"ledger"
    folder = root/f"review-{RUN}"
    folder.mkdir(parents=True)
    (root/RUN).mkdir()
    source = tmp_path/"single-pending.json"
    source.write_bytes(('{"action": "battle", "run": "'+RUN+'"}\n').encode())
    report, log = root/f"run-{RUN}.json", root/RUN/"events.jsonl"
    report.write_bytes(b"report")
    log.write_bytes(b"events")
    mark = root/f"retested-{PREVIOUS}.json"
    campaign.prior._save(mark, dict(run=RUN, stage="short-1", passed=False))
    os.utime(report, (10, 10))
    os.utime(mark, (20, 20))
    result = dict(run=RUN, kind=review.KIND, pending_sha256=campaign.digest(source), passed=False, completed=False,
                  report_sha256=campaign.digest(report), events_sha256=campaign.digest(log),
                  origin=dict(previous=PREVIOUS, result=campaign.digest(mark)))
    return root, folder, source, result


@pytest.mark.parametrize("fault", ["", "changed", "wrong", "active", "paid", "placed", "receipt", "log", "report"])
def test_archive_never_replaces_a_marker_or_releases_unrelated_work(tmp_path, fault):
    root, folder, marker, record = prepared(tmp_path)
    if fault == "wrong":
        marker.write_bytes(b"{}")
        record["pending_sha256"] = campaign.digest(marker)
    if fault == "changed":
        marker.write_bytes(marker.read_bytes()+b"\n")
    if fault in ("active", "paid", "placed", "receipt", "log", "report"):
        {"active": root/"active.lock", "paid": root/f"replacement-{RUN}.json",
         "placed": folder/marker.name, "receipt": folder/"receipt.json",
         "log": root/RUN/"events.jsonl", "report": root/f"run-{RUN}.json"}[fault].write_bytes(b"unexpected")
    before = marker.read_bytes()
    if fault:
        with pytest.raises(FlowError):
            review.archive(root, record)
        assert marker.read_bytes() == before
    else:
        review.archive(root, record)
        assert (folder/marker.name).read_bytes() == before and not marker.exists()
        assert campaign.read(folder/"receipt.json") == record
        with pytest.raises(FlowError):
            review.archive(root, record)


@pytest.mark.parametrize("fault", ["", "zoom", "support", "wrong_type", "previous", "newer", "consumed", "claimed", "touch", "changed"])
def test_archived_home_reload_requires_the_last_unconsumed_result(tmp_path, fault):
    root, folder, marker, record = prepared(tmp_path)
    if fault == "support":
        record["kind"] = review.SUPPORT_KIND
    if fault in ("zoom", "wrong_type"):
        record["kind"] = review.ZOOM_KIND if fault == "zoom" else "other"
    if fault == "previous":
        record["origin"]["previous"] = "../unrelated"
    if fault == "changed":
        record["origin"]["result"] = "0"*64
    review.archive(root, record)
    if fault in ("newer", "claimed", "consumed", "touch"):
        {"newer": root/"readonly-new.json", "claimed": root/f"replacement-{RUN}.json",
         "consumed": root/f"home-idle-{RUN}-intent.json", "touch": root/f"run-{RUN}.json"}[fault].touch()
    if fault not in ("", "zoom", "support"):
        with pytest.raises(FlowError):
            home.available(root, RUN)
    else:
        home.available(root, RUN)


@pytest.mark.parametrize("fault", ["", "changed", "different_run", "sample", "other_result", "claim", "later"])
def test_equal_timestamp_only_for_the_archived_report(tmp_path, fault):
    root, folder, marker, record = prepared(tmp_path)
    review.archive(root, record)
    report = root/f"run-{RUN}.json"
    result = root/f"retested-{PREVIOUS}.json"
    if fault == "changed":
        report.write_bytes(b"modified")
    tied = {"different_run": root/f"run-{PREVIOUS}.json", "sample": root/"readonly-other.json",
            "other_result": root/f"retested-{RUN}.json", "claim": root/f"replacement-{PREVIOUS}.json"}.get(fault)
    if tied:
        tied.write_bytes(report.read_bytes())
        os.utime(tied, (20, 20))
    os.utime(report, (20, 21 if fault == "later" else 20))
    assert result.stat().st_mtime_ns == 20_000_000_000
    if fault:
        with pytest.raises(FlowError):
            home.available(root, RUN)
    else:
        home.available(root, RUN)


@pytest.mark.parametrize("option", ["allow_scout", "allow_games", "games", "unpaid", "replace_failed",
                                    "project_frames", "close_detail"])
def test_review_has_no_game_or_network_options(tmp_path, monkeypatch, option):
    monkeypatch.setattr(campaign, "directory", lambda: tmp_path)
    with pytest.raises(FlowError):
        campaign.run(review.STAGE, tmp_path/"unused", reviewed=RUN, check_ledger=True, **{option: True})
