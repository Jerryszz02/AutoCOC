from pathlib import Path
from types import SimpleNamespace

import pytest

from autococ import scout_review as s


@pytest.mark.parametrize("fault", ["", "mixed", "attempt", "actions", "target", "screen", "not_missing", "same",
                                   "clock", "motion", "changed", "group", "source", "extra", "follow", "weak"])
def test_last_missing_gold_replays_three_frames_without_rewriting_the_rejection(tmp_path, monkeypatch, fault):
    from copy import deepcopy
    target = dict(gold=None, elixir=400000, dark_elixir=30)
    choice = dict(should_attack=False, can_search_next=False, target=target.copy(), gold_elixir_total=None,
                  reasons=["gold_elixir unreadable", "search limit reached"])
    names = ["1-battle-candidate.png", "2-scout-camera-ready.png", "3-continuous-line-failure-check.png"]
    if fault == "follow":
        names[-1] = "3-refresh.png"
    views = []
    for i, name in enumerate(names):
        path = tmp_path/name
        path.write_bytes(name.encode())
        obs = dict(resources=target.copy(), resource_source="enemy_available", resource_evidence={},
                   source_resolution=[2560, 1440], baseline_resolution=[1280, 720], battle=dict(phase="scout"),
                   seconds=28-i, ocr=[])
        views.append(dict(frame=str(path), time=i+1, scene="enemy_village", confidence=.99, observations=obs))
    search = dict(frame=views[1]["frame"], decision=choice)
    deploy = dict(evidence=[search["frame"]], completed=False, verified=False, offensive_actions=0,
                  attempted_placements=0, issued_placements=0, deployed_units=0)
    if fault == "mixed":
        search["preflight_rejection"] = {}
    if fault == "attempt":
        deploy["attempted_placements"] = 1
    if fault == "actions":
        deploy["actions"] = []
    if fault == "target":
        choice["target"]["gold"] = 500000
    if fault == "screen":
        choice["should_attack"] = True
    if fault == "not_missing":
        obs["resources"]["gold"] = 500000
    if fault == "weak":
        obs["resource_evidence"]["elixir"] = dict(source="unverified_scout_amount")
    if fault == "clock":
        obs["seconds"] = 27
    original = deepcopy(views)
    audit = s.Evidence(tmp_path, views, [])
    monkeypatch.setattr(s.battle, "_clear_view", lambda frame: None)
    monkeypatch.setattr(s.battle, "_roster", lambda frame: None)
    monkeypatch.setattr(s.battle, "_motion", lambda *args: fault != "motion")
    monkeypatch.setattr(s, "_candidate_changed", lambda *args: fault != "same")
    monkeypatch.setattr(s, "_remaining_seconds", lambda frame: frame.observations["seconds"])

    def read(path, *args, **kwargs):
        row = dict(source="full_ocr" if fault == "source" else "native_scout_amount", fragments=[1, 2],
                   group_reads=[1]*(3 if fault == "group" else 4), native_reads=[1, 2])
        values = dict(target, gold=500000+int(fault == "changed" and path.name == names[-1]))
        if fault == "extra":
            values["dark_elixir"] = 35
        return values, dict(gold=row)

    monkeypatch.setattr(s, "ScreenshotRecognizer", lambda _: SimpleNamespace(_enemy_resources=read))
    if fault:
        from autococ.errors import FlowError
        with pytest.raises(FlowError):
            s._split_gold_return(audit, object(), search, deploy)
    else:
        s._split_gold_return(audit, object(), search, deploy)
        assert len(audit.hashes) == 3
    assert views == original


@pytest.mark.parametrize("fault", ["", "comma", "changed_digit", "missing", "suffix", "embedded", "colour",
                                   "low", "unverified", "unclear", "new_amount", "icon", "position", "timer",
                                   "duplicate", "mask", "wrong_first", "wrong_last", "inset", "second_inset"])
def test_dark_reread_only_corroborates_the_unused_prefix(monkeypatch, fault):
    from copy import deepcopy
    import numpy as np

    digits, box = "4321", [63, 170, 134, 198]
    icon = dict(bbox_at_1280x720=[35, 170, 58, 195], confidence=.93)
    original = dict(source="adjacent_row", text=digits, bbox=box, confidence=.999)
    sample = dict(digits=digits, confidence=.999)
    raw = dict(source="unverified_scout_amount", original=original, resource_icon=icon)
    valid = dict(raw, source="native_scout_amount", native_reads=[sample, sample], text=digits)
    def frame(i, evidence, value):
        return SimpleNamespace(screenshot_path=Path(f"{i}.png"), seconds=30-3*i, observations=dict(
            resource_source="enemy_available", resources=dict(dark_elixir=value),
            resource_evidence=dict(dark_elixir=deepcopy(evidence))))
    weak = frame(1, raw, None)
    first, last = frame(2, valid, 4321), frame(3, valid, 4321)
    images = {f.screenshot_path: np.zeros((1440, 2560, 3), np.uint8) for f in (weak, first, last)}
    monkeypatch.setattr(s, "read_frame", images.get)
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: f.seconds)
    binary = dict(comma="4321,", changed_digit="4322.", missing="432.", suffix="4321x",
                  embedded="43.21").get(fault, "4321.")
    def read(patch):
        text = binary if patch.ndim == 2 else ("3321" if fault == "colour" else digits)
        return [SimpleNamespace(text=text, confidence=.97 if fault == "low" else .999)]
    calls = []
    def confirm(image, crop, item):
        calls.append(crop)
        if len(calls) == dict(inset=1, second_inset=2, wrong_first=3, wrong_last=4).get(fault):
            return item, [sample, dict(sample, digits="4322")]
        return item, [sample, sample]
    reader = SimpleNamespace(provider=SimpleNamespace(recognize_line_image=read), _confirm_scout_amount=confirm)
    if fault == "unverified":
        last.observations["resource_evidence"]["dark_elixir"] = raw
    if fault == "unclear":
        first.observations["resource_evidence"]["dark_elixir"]["native_reads"] = [sample]
    if fault == "new_amount":
        last.observations["resources"]["dark_elixir"] = 4331
    if fault == "icon":
        raw["resource_icon"]["confidence"] = .8
    if fault == "position":
        first.observations["resource_evidence"]["dark_elixir"]["original"]["bbox"][0] += 4
    if fault == "timer":
        last.seconds = first.seconds
    if fault == "duplicate":
        last.screenshot_path = first.screenshot_path
    if fault == "mask":
        images[first.screenshot_path][350:360, 150:160] = 255
    saved = deepcopy(weak.observations)
    if fault in ("", "comma"):
        amount, proof = s._dark_prefix(reader, weak, first, last, raw)
        assert amount == 4321 and len(proof["native_reads"]) == 4
        assert calls == [(64, 171, 133, 197), (65, 172, 132, 196), tuple(box), tuple(box)]
    else:
        with pytest.raises(s.Refused):
            s._dark_prefix(reader, weak, first, last, raw)
    assert weak.observations == saved


def filtered_pair(tmp_path, monkeypatch, reason):
    """One local rejection, followed by one eligible candidate with the only model call."""
    metrics, views, controls = two_searches(
        tmp_path, monkeypatch, clock=reason == s.BAD_REPLY, skipped_candidates=(2,) if reason == s.MODEL_SKIP else ())
    first, second = metrics["searches"]
    del first["preflight_rejection"]
    metrics["preflight_rejections"].pop(0)
    start = next(i for i, e in enumerate(controls) if e["kind"] == "search_reserved" and e["remaining"] == 0)
    controls = controls[:10] + controls[start:]
    for row in controls[10:]:
        if "input_id" in row:
            row["input_id"] -= 2
    first["frame"] = controls[11]["frame"]
    at = next(i for i, view in enumerate(views) if view["frame"] == first["frame"])
    views = views[:3] + views[at:]
    metrics.update(deployment_error=reason, search_count=2, battle_id="sample")
    if reason == s.BAD_REPLY:
        metrics["deployment"] = dict(evidence=metrics["deployment"]["evidence"], expires=30)
        follow = Path(views[-2]["frame"]).with_name("follow-continuous-line-failure-check.png")
        follow.write_bytes(b"follow")
        views.insert(-1, dict(views[-2], observations={}, frame=str(follow), time=views[-2]["time"]+.5))
        for i, view in enumerate(views[-5:-1]):
            view["observations"].update(battle=dict(phase="scout"), observed_at_monotonic=5+2*i, seconds=25-2*i)
    old = s._remaining_seconds
    def seconds(frame):
        if str(frame.screenshot_path) == first["frame"]:
            return 28
        if "seconds" in frame.observations:
            return frame.observations["seconds"]
        return old(frame)
    monkeypatch.setattr(s, "_remaining_seconds", seconds)
    events = []
    for i, search in enumerate((first, second), 1):
        amount = 299999 if i == 1 else 300000
        target = dict(gold=amount-100000, elixir=100000, dark_elixir=20)
        search["decision"] = dict(target=target, gold_elixir_total=amount, should_attack=i == 2, can_search_next=i == 1,
                                  reasons=["gold_elixir=299999; below minimum=300000" if i == 1
                                           else "all resource floors met"])
        view = next(v for v in views if v["frame"] == search["frame"])
        view["observations"].update(resource_source="enemy_available", resources=target.copy())
        view["frame_number"] = i
        events.extend([dict(view, kind="observation"),
                       dict(kind="scout_camera_readiness", frame=search["frame"], frame_number=i,
                            ready=True, battle_id="sample"),
                       dict(kind="battle_candidate", frame_number=i, battle_id="sample",
                            **{k: v for k, v in search.items() if k != "preflight_rejection"}),
                       dict(kind="search_reserved" if i == 1 else "input_prepared")])
    metrics["selected_target"] = second["decision"]["target"].copy()
    return metrics, views, controls, events


@pytest.mark.parametrize("reason", [s.BAD_REPLY, s.MODEL_SKIP, s.NO_LINE])
@pytest.mark.parametrize("fault", ["", "ready", "amount", "source", "uncertain", "floor", "extra", "missed",
                                   "charge", "target", "opponent", "tap", "decision", "battle", "slot", "filtered"])
def test_local_resource_skip_requires_two_paid_opponents_and_consistent_decisions(tmp_path, monkeypatch, reason, fault):
    m, views, controls, events = filtered_pair(tmp_path, monkeypatch, reason)
    first, second = m["searches"]
    if fault == "ready":
        events[1]["ready"] = False
    if fault == "amount":
        views[3]["observations"]["resources"]["gold"] += 1
    if fault == "source":
        views[3]["observations"]["resource_source"] = "village"
    if fault == "uncertain":
        views[3]["observations"]["resource_evidence"] = dict(gold=dict(source="unverified_scout_amount"))
    if fault == "floor":
        first["decision"]["reasons"] = ["gold_elixir=299999; below minimum=400000"]
    if fault == "extra":
        controls.insert(10, dict(kind="input_prepared", time=controls[10]["time"]))
    if fault == "missed":
        del controls[13]
    if fault == "charge":
        controls[10]["cost"] = 0
    if fault == "target":
        m["selected_target"]["gold"] -= 1
    if fault == "opponent":
        monkeypatch.setattr(s, "_candidate_changed", lambda *a: False)
    if fault == "tap":
        controls[11]["frame"] = second["frame"]
    if fault == "decision":
        events[6]["decision"] = first["decision"]
    if fault == "battle":
        events[2]["battle_id"] = "other"
    if fault == "slot":
        events[5]["frame_number"] = 1
    if fault == "filtered":
        second["decision"]["should_attack"] = False
    if fault:
        with pytest.raises(s.Refused):
            s.check_filtered_events(m, events)
            s.scout_sequence(tmp_path, "run", m, views, controls)
    else:
        s.check_filtered_events(m, events)
        assert len(s.scout_sequence(tmp_path, "run", m, views, controls)) == (4 if reason == s.MODEL_SKIP else 5)


def test_clock_replay_never_changes_the_input_event(tmp_path, monkeypatch):
    path = tmp_path/"zoom.png"
    path.write_bytes(b"original")
    view = dict(frame=str(path), time=1, scene="enemy_village", confidence=.98,
                observations=dict(battle=dict(phase="scout")))
    monkeypatch.setattr(s.battle, "_clear_view", lambda _: None)
    monkeypatch.setattr(s.battle, "_roster", lambda _: [])
    for _ in range(3):
        snap = s.Evidence(tmp_path, [view], []).scout(str(path))
        assert "countdown_seconds" not in snap.observations["battle"]
        snap.observations["battle"]["countdown_seconds"] = 13
    assert view["observations"] == dict(battle=dict(phase="scout"))


@pytest.mark.parametrize("fault", ["", "early", "missing", "reset", "tap", "unverified", "wrong_frame",
                                   "clock", "skew", "camera", "duplicate", "late", "select"])
def test_zoom_deadline_needs_the_untapped_last_zoom_and_a_fresh_clock(tmp_path, monkeypatch, fault):
    metrics, views, controls = two_searches(tmp_path, monkeypatch)
    search = metrics["searches"][0]
    first, scout, zoom, edge = search.pop("preflight_rejection")["evidence"]
    controls = controls[:14] + controls[-3:]
    for event in controls[-2:]:
        event["input_id"] = 5
    views = views[:7] + views[-1:]
    follow = Path(edge).with_name("after-continuous-line-failure-check.png")
    follow.write_bytes(b"follow")
    views[6]["frame"] = str(follow)
    for v, t, n in zip(views[3:7], (100, 105, 121, 125.4), (30, 25, 9, 5)):
        v["observations"].update(observed_at_monotonic=t, seconds=n)
    views[5]["monotonic"] = 124.9 if fault == "early" else 125.1
    controls[13]["monotonic"] = 125.2
    deploy = dict(evidence=[first, scout, zoom], expires=130, completed=False, verified=False, actions=[],
                  minimum_zoom=dict(frame=zoom, gesture_count=1, verified=True),
                  zoom_probes=[dict(frame=zoom, converged=True)], advice=dict(entry=["B"]),
                  decision_sec=7, request_sec=.2, decision_window_sec=14)
    metrics.update(deployment_error=s.ZOOM_DEADLINE, searches=[search], preflight_rejections=[], deployment=deploy)
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: f.observations["seconds"])
    if fault == "missing":
        del controls[13]
    if fault == "reset":
        views[6]["observations"]["seconds"] = 30
    if fault == "tap":
        controls.insert(-3, dict(kind="tap", time=views[6]["time"]))
    if fault == "unverified":
        controls[13]["verified"] = False
    if fault == "wrong_frame":
        deploy["minimum_zoom"]["frame"] = scout
    if fault == "clock":
        deploy["expires"] = 129
    if fault == "skew":
        views[4]["observations"]["seconds"] = 29
    if fault == "camera":
        monkeypatch.setattr(s.battle, "_motion", lambda *a, **kw: kw.get("zoom", False))
    if fault == "duplicate":
        follow.write_bytes(Path(zoom).read_bytes())
    if fault == "late":
        controls[13]["monotonic"] = 125.5
    if fault == "select":
        deploy["boundary_candidates"] = []
    if fault:
        with pytest.raises(s.Refused):
            s.scout_sequence(tmp_path, "run", metrics, views, controls)
    else:
        assert len(s.scout_sequence(tmp_path, "run", metrics, views, controls)) == 4


@pytest.mark.parametrize("fault", ["", "extra", "point", "no_follow", "late", "reset", "time", "action",
                                   "cancelled", "changed", "no_zoom", "duplicate"])
def test_discarded_reply_needs_a_complete_scout_sequence(tmp_path, monkeypatch, fault):
    metrics, views, controls = two_searches(tmp_path, monkeypatch, clock=True)
    metrics["deployment_error"] = s.BAD_REPLY
    names = metrics["deployment"]["evidence"]
    metrics["deployment"] = dict(evidence=names, expires=30)
    zoom = views[-2]
    follow = Path(zoom["frame"]).with_name("follow-continuous-line-failure-check.png")
    follow.write_bytes(b"follow")
    views.insert(-1, dict(zoom, frame=str(follow), time=zoom["time"]+.5))
    for i, view in enumerate(views[-5:-1]):
        view["observations"] = dict(view["observations"], observed_at_monotonic=5+2*i, seconds=25-2*i)
    old = s._remaining_seconds
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: f.observations["seconds"]
                        if "seconds" in f.observations else old(f))
    if fault == "extra":
        controls.insert(-3, dict(controls[-3]))
    if fault == "point":
        metrics["deployment"]["line"] = []
    if fault == "no_follow":
        del views[-2]
    if fault == "late":
        views[-2]["observations"]["seconds"] = 3
    if fault == "reset":
        views[-2]["observations"]["seconds"] = 24
    if fault == "time":
        metrics["deployment"]["expires"] = 31
    if fault == "action":
        metrics["deployment"]["decision_sec"] = 1
    if fault == "cancelled":
        controls[-4]["simulated"] = True
    if fault == "changed":
        monkeypatch.setattr(s, "_candidate_changed", lambda *a: False)
    if fault == "no_zoom":
        del controls[-5:-3]
    if fault == "duplicate":
        follow.write_bytes(Path(zoom["frame"]).read_bytes())
    if fault:
        with pytest.raises(s.Refused):
            s.scout_sequence(tmp_path, "run", metrics, views, controls)
    else:
        assert len(s.scout_sequence(tmp_path, "run", metrics, views, controls)) == 9


@pytest.mark.parametrize("fault", ["", "before", "late", "room", "reset", "reason", "reordered",
                                   "mistimed", "lost_frame", "duplicate", "changed", "stale", "not_missing"])
def test_expired_switch_requires_the_original_deadline(monkeypatch, fault):
    def frame(t, n):
        return SimpleNamespace(observations=dict(observed_at_monotonic=t, battle={}), seconds=n)

    first, scout, zoom, edge = frame(100, 26), frame(105, 21), frame(112, 14), frame(117, 9)
    retry = frame(120, None)
    name = "00018-hybrid-retry-check.png"
    audit = SimpleNamespace(views={name: dict(monotonic=123)}, scout=lambda path: retry)
    veto = dict(monotonic=119)
    metrics = dict(deployment=dict(expires=126), preflight_retry_error=s.MISSING_CLOCK)
    if fault == "before":
        metrics["preflight_retry_error"] = "Cannot safely replace this hybrid preview"
        veto["monotonic"] = 121
        audit.views.clear()
    if fault == "late":
        metrics["preflight_retry_error"] = "Insufficient preview time to search again"
    if fault == "room":
        audit.views[name]["monotonic"] = 120
    if fault == "reset":
        edge.seconds = 28
    if fault == "reason":
        metrics["preflight_retry_error"] = "Opponent changed"
    if fault == "reordered":
        zoom.observations["observed_at_monotonic"] = 104
    if fault == "mistimed":
        metrics["deployment"]["expires"] = 119
    if fault == "lost_frame":
        audit.views.clear()
    if fault == "duplicate":
        audit.views["00019-hybrid-retry-check.png"] = {}
    if fault == "stale":
        retry.observations["observed_at_monotonic"] = 118
    if fault == "not_missing":
        retry.observations["battle"]["countdown_seconds"] = 8
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: f.seconds)
    monkeypatch.setattr(s.battle, "_same_opponent", lambda *a: None)
    monkeypatch.setattr(s.battle, "_motion", lambda *a: fault != "changed")
    args = audit, metrics, veto, first, scout, [zoom], edge
    if fault in ("", "before", "late"):
        s._expired_switch(*args)
    else:
        with pytest.raises(s.Refused):
            s._expired_switch(*args)


@pytest.mark.parametrize("fault", ["", "frame", "scores", "seconds"])
def test_late_clock_receipt_needs_exact_frame_and_local_verification(monkeypatch, fault):
    frame = SimpleNamespace(screenshot_path=Path("zoom.png"))
    proof = dict(kind="hybrid_scout_clock_verified", time=2, frame="bad.png" if fault == "frame" else "zoom.png",
                 seconds=15 if fault == "seconds" else 13, scores=[.98, .99])
    audit = s.Evidence(Path("."), [], [proof])
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: 13)
    monkeypatch.setattr(s, "_check_clock", lambda *a: dict(scores=[.98, .97 if fault == "scores" else .99]))
    if not fault:
        s._paired_read(audit, None, None, [frame])
        assert not audit.controls
    else:
        with pytest.raises(s.Refused):
            s._paired_read(audit, None, None, [frame])


@pytest.mark.parametrize("fault", ["", "legacy", "first", "both", "usable", "unknown", "duplicate",
                                   "mismatch", "missing", "unrecorded", "null", "changed", "partial"])
def test_scout_veto_replays_the_actual_recommended_flanks(fault):
    line = [[220+8*i, 370+6*i] for i in range(10)]
    assert s.battle._valid_line("B", line)
    rejected = dict(recommended=["A"], detected=["B"])
    final = dict(advice=dict(entry=["A"]), boundary_candidates=["B"])
    if fault in ("legacy", "unrecorded"):
        rejected = {}
    if fault in ("first", "unrecorded"):
        final = None
    if fault == "both":
        final["advice"]["entry"] = rejected["recommended"] = ["A", "B"]
    if fault == "usable":
        final["advice"]["entry"] = rejected["recommended"] = ["B"]
    if fault == "unknown":
        final["advice"]["entry"] = rejected["recommended"] = ["C"]
    if fault == "duplicate":
        final["advice"]["entry"] = rejected["recommended"] = ["A", "A"]
    if fault == "mismatch":
        rejected["recommended"] = ["B"]
    if fault == "missing":
        del final["boundary_candidates"]
    if fault == "null":
        rejected["detected"] = None
    if fault == "changed":
        final["boundary_candidates"] = rejected["detected"] = []
    if fault == "partial":
        del rejected["recommended"]
    if fault in ("", "legacy", "first"):
        s._review_flanks({"B": line}, rejected, final)
    else:
        with pytest.raises(s.Refused):
            s._review_flanks({"B": line}, rejected, final)


def two_searches(tmp_path, monkeypatch, clock=False, skipped_candidates=()):
    folder = tmp_path/"run"/"frames"
    folder.mkdir(parents=True)
    controls, views, searches, skipped = [], [], [], []
    time = 0
    sequence = 0
    unit = dict(point=[55, 610], bbox=[12, 580, 101, 701])

    def event(kind, **fields):
        nonlocal time
        time += 1
        controls.append(dict(kind=kind, time=time, **fields))

    def pair(op="zoom_out", point=None):
        nonlocal sequence
        sequence += 1
        data = dict(input_id=sequence, operation=op, point=point)
        event("input_prepared", **data)
        event("input_returned", **data, simulated=False)

    def view(scene="enemy_village", button=None):
        nonlocal time
        time += 1
        path = folder/f"{time}.png"
        path.write_bytes(path.name.encode())
        info = dict(battle=dict(phase="scout"))
        if button:
            info["buttons"] = [dict(name=button, point=[20, 25])]
        views.append(dict(frame=str(path), confidence=.99, time=time, scene=scene, observations=info))
        return str(path)

    def tap(scene, button, name=None):
        name = name or view(scene, button)
        point = [20, 25] if button else unit["point"]
        event("tap", scene=scene, frame=name, point=point,
              reason="Recognized "+button if button else "Reveal hybrid troop boundary")
        pair("tap", [2*p for p in point])

    tap("village", "attack")
    tap("search", "find_match_regular")
    event("search_reserved", cost=1800, total=1800, remaining=1)
    tap("training", "attack")
    for i in (1, 2):
        first, scout = view(), view()
        search = dict(candidate=i, frame=scout, search_cost_gold=1800)
        searches.append(search)
        pair()
        zoom = view()
        names = [first, scout, zoom]
        if clock and i == 2:
            break
        veto = dict(candidate=i, frame=scout, search_cost_gold=1800, evidence=names,
                    phase="hybrid_scout", reason=s.NO_LINE)
        if i in skipped_candidates:
            veto.update(reason=s.MODEL_SKIP, skipped=True, decision_sec=2.5, decision_window_sec=15.)
        else:
            event("zoom_observed", frame=zoom, converged=True)
            event("line_minimum_zoom", frame=zoom, gesture_count=1, verified=True)
            tap("enemy_village", None, zoom)
            names.append(view())
        search["preflight_rejection"] = veto
        skipped.append(veto)
        event("battle_preflight_rejected", **veto)
        if i == 1:
            next_frame = view(button="next")
            event("search_reserved", cost=1800, total=3600, remaining=0)
            tap("enemy_village", "next", next_frame)
    tap("settlement", "return_home")
    metrics = dict(searches=searches, preflight_rejections=skipped, deployment=dict(
                       evidence=names, retryable=not clock, advice=dict(entry=["A"]), boundary_candidates=[]),
                   deployment_error=s.MISSING_CLOCK if clock else s.NO_LINE)
    if 2 in skipped_candidates:
        metrics.update(deployment_error=s.MODEL_SKIP, deployment=dict(
            evidence=names, retryable=True, advice=dict(entry=[], threat=[], reason="skip"),
            decision_sec=2.5, decision_window_sec=15.))
    monkeypatch.setattr(s.battle, "_motion", lambda *a, **kw: True)
    monkeypatch.setattr(s.battle, "_clear_view", lambda f: None)
    monkeypatch.setattr(s.battle, "_roster", lambda f: [unit])
    monkeypatch.setattr(s.battle, "_same_opponent", lambda *a, **kw: None)
    monkeypatch.setattr(s.battle, "line_options", lambda im: {})
    monkeypatch.setattr(s.battle, "image_at", lambda path: None)
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: 100-int(f.screenshot_path.stem))
    monkeypatch.setattr(s, "_candidate_changed", lambda *args: True)
    monkeypatch.setattr(s, "selected_card_bbox", lambda *args: unit["bbox"])
    monkeypatch.setattr(s, "_check_clock", lambda *args: None)
    return metrics, views, controls


@pytest.mark.parametrize("fault", ["", "native_line", "missing", "different", "unknown", "unrecorded"])
def test_boundary_scan_replay_uses_the_recorded_algorithm(tmp_path, monkeypatch, fault):
    metrics, views, controls = two_searches(tmp_path, monkeypatch)
    events = [e for e in controls if e["kind"] == "battle_preflight_rejected"]
    for i, row in enumerate(metrics["preflight_rejections"]):
        row.update(boundary_scan=s.battle.BOUNDARY_SCAN, recommended=["A"], detected=[])
        events[i].update(row)
    metrics["deployment"]["boundary_scan"] = s.battle.BOUNDARY_SCAN
    if fault == "missing":
        events[0].pop("boundary_scan")
    if fault == "different":
        metrics["deployment"].pop("boundary_scan")
    if fault == "unknown":
        metrics["preflight_rejections"][0]["boundary_scan"] = events[0]["boundary_scan"] = "unrecognized"
    if fault == "unrecorded":
        metrics["preflight_rejections"][0].pop("boundary_scan")
    calls = []
    def scan(image, path):
        calls.append(str(path))
        return {"A": []} if fault == "native_line" else {}
    monkeypatch.setattr(s.battle, "native_options", scan)
    if fault:
        with pytest.raises(s.Refused):
            s.scout_sequence(tmp_path, "run", metrics, views, controls)
    else:
        assert len(s.scout_sequence(tmp_path, "run", metrics, views, controls)) == 9
        assert calls == [e["evidence"][-1] for e in events]


@pytest.mark.parametrize("fault", [
    "", "same", "changed", "partial", "card", "zoom", "line", "attempt", "unknown", "veto", "retry", "raw",
])
def test_heading_dispute_replays_the_switch_and_selection(tmp_path, monkeypatch, fault):
    from autococ import combat

    metrics, views, controls = two_searches(tmp_path, monkeypatch)
    metrics["deployment_error"] = s.HEADER_CHANGED
    metrics["searches"][1].pop("preflight_rejection")
    metrics["preflight_rejections"].pop()
    veto = next(e for e in controls if e["kind"] == "battle_preflight_rejected" and e["candidate"] == 2)
    if fault != "veto":
        controls.remove(veto)
    deploy = metrics["deployment"]
    names = deploy["evidence"]
    deploy.pop("boundary_candidates")
    deploy.update(retryable=fault == "retry", minimum_zoom=dict(frame=names[2], gesture_count=1, verified=True),
                  zoom_probes=[dict(frame=names[2], converged=fault != "zoom")])

    def identity(frame):
        edge = str(frame.screenshot_path) == names[-1]
        amount = None if fault == "partial" else 1+int(edge and fault == "changed")
        return (amount, 2, 3), ("!ruby" if edge and fault != "same" else "ruby",)

    monkeypatch.setattr(combat, "_candidate_identity", identity)
    if fault == "card":
        monkeypatch.setattr(s, "selected_card_bbox", lambda *a: None)
    if fault == "line":
        deploy["line"] = []
    if fault == "attempt":
        controls.insert(-3, dict(kind="tap", frame=names[-1], scene="enemy_village", time=veto["time"],
                                 reason="Place hybrid electro_dragon", point=[200, 310]))
    if fault in ("raw", "unknown"):
        controls.insert(-3, dict(kind="tap" if fault == "raw" else "input_unknown", time=veto["time"]))
    if fault:
        with pytest.raises(s.Refused):
            s.scout_sequence(tmp_path, "run", metrics, views, controls)
    else:
        assert len(s.scout_sequence(tmp_path, "run", metrics, views, controls)) == 9


@pytest.mark.parametrize("fault", ["", "weak_pair", "missing_first", "bad_second", "wrong_source",
                                   "no_match", "late", "order", "stale", "extra_input", "card", "zoom",
                                   "unknown", "extra", "clock"])
def test_weak_amount_requires_ordered_prefix_and_independent_followup(tmp_path, monkeypatch, fault):
    metrics, views, controls = two_searches(tmp_path, monkeypatch, clock=True)
    metrics["deployment_error"] = s.AMOUNT_DISPUTE
    deploy = metrics["deployment"]
    deploy.pop("boundary_candidates")
    deploy.pop("advice")
    first, scout, zoom = deploy["evidence"]
    time = next(v["time"] for v in views if v["frame"] == first)
    weak = Path(first).with_name("weak.png")
    follow = weak.with_name("after-continuous-line-failure-check.png")
    for path, at in ((weak, time-.6), (follow, int(Path(zoom).stem)+.5)):
        path.write_bytes(path.name.encode())
        views.append(dict(frame=str(path), time=at, confidence=.99, scene="enemy_village",
                          observations=dict(battle=dict(phase="scout"))))
    marker = dict(kind="scout_amount_reread", frame=str(weak), time=time-.4, attempt=1)
    if fault in ("weak_pair", "missing_first", "bad_second", "wrong_source"):
        for view in views:
            if view["frame"] not in (zoom, str(follow)):
                continue
            source = "full_ocr"
            if fault == "wrong_source" and view["frame"] == str(follow):
                source = "line_with_suffix"
            status = "full_ocr" if fault == "missing_first" and view["frame"] == zoom else "unverified_scout_amount"
            view["observations"]["resource_evidence"] = dict(gold=dict(source=status, original=dict(source=source)))
    controls.insert(-5, marker)
    if fault == "late":
        marker["time"] = time+.1
    if fault == "order":
        marker["attempt"] = 2
    if fault == "stale":
        follow.write_bytes(weak.read_bytes())
    if fault in ("extra_input", "unknown"):
        controls.insert(-3, dict(kind="input_unknown" if fault == "unknown" else "input_prepared", time=time+5))
    if fault == "card":
        deploy["boundary_candidates"] = []
    if fault == "zoom":
        deploy["zoom_probes"] = [dict(frame=zoom, converged=True)]
    if fault == "extra":
        deploy["evidence"].append(str(follow))
    calls = []
    def check_amount(shot, confirmed):
        calls.append((str(shot.screenshot_path), str(confirmed.screenshot_path)))
        s.require(fault != "no_match")
        s.require(fault != "bad_second" or shot.screenshot_path != follow)
        return shot
    monkeypatch.setattr(s, "_check_amount", check_amount)
    seconds = {str(weak): 96, str(follow): 98 if fault == "clock" else 8}
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: (
        seconds[str(f.screenshot_path)] if str(f.screenshot_path) in seconds else 100-int(f.screenshot_path.stem)))
    if fault in ("", "weak_pair"):
        assert len(s.scout_sequence(tmp_path, "run", metrics, views, controls)) == 10
        assert calls == [(str(weak), first), (zoom, scout)]+([(str(follow), scout)] if fault else [])
    else:
        with pytest.raises(s.Refused):
            s.scout_sequence(tmp_path, "run", metrics, views, controls)


@pytest.mark.parametrize("skipped", [(1,), (2,), (1, 2)])
@pytest.mark.parametrize("fault", ["", "marker", "late", "mismatch", "receipt", "wrong_tap", "placement"])
def test_verified_skips_cannot_hide_input_or_change_the_next_opponent(tmp_path, monkeypatch, skipped, fault):
    metrics, views, controls = two_searches(tmp_path, monkeypatch, skipped_candidates=skipped)
    index = skipped[0]
    veto = metrics["preflight_rejections"][index-1]
    event = next(e for e in controls if e["kind"] == "battle_preflight_rejected" and e["candidate"] == index)
    if fault == "marker":
        veto["skipped"] = event["skipped"] = False
    elif fault == "late":
        veto["decision_sec"] = event["decision_sec"] = 15.
    elif fault == "mismatch":
        event["decision_sec"] = 2.
    elif fault == "receipt":
        metrics["deployment_error"] = s.NO_LINE if 2 in skipped else s.MODEL_SKIP
    elif fault == "wrong_tap":
        next(e for e in controls if e.get("reason") == "Recognized next")["point"] = [1, 2]
    elif fault == "placement":
        controls.insert(controls.index(event), dict(kind="tap", time=event["time"]))
    if fault:
        with pytest.raises(s.Refused):
            s.scout_sequence(tmp_path, "run", metrics, views, controls)
    else:
        assert len(s.scout_sequence(tmp_path, "run", metrics, views, controls)) == 9-len(skipped)


@pytest.mark.parametrize("fault", ["", "delay", "timer", "new_clock", "stale", "motion", "late_charge"])
def test_switch_replay_requires_a_fresh_clock_inside_the_original_window(monkeypatch, fault):
    def frame(at, seconds):
        return SimpleNamespace(observations=dict(observed_at_monotonic=at, battle={}), seconds=seconds)

    first, scout, zoom = frame(100, 28), frame(104, 24), frame(110, 18)
    weak, fresh = frame(112, None), frame(115, 13)
    marker = dict(kind="hybrid_switch_reread", frame="weak", time=114, monotonic=114.)
    charge = dict(kind="search_reserved", monotonic=119.)
    audit = s.Evidence(Path("frames"), [], [marker, charge, dict(kind="tap", frame="fresh")])
    monkeypatch.setattr(audit, "scout", lambda name: {"weak": weak, "fresh": fresh}[name])
    monkeypatch.setattr(s.battle, "_same_opponent", lambda *a: None)
    monkeypatch.setattr(s.battle, "_motion", lambda *a: fault != "motion")
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: f.seconds)
    if fault == "delay":
        marker["monotonic"] = 120.
    elif fault == "timer":
        weak.observations["battle"]["countdown_seconds"] = 12
    elif fault == "new_clock":
        fresh.seconds = 17
    elif fault == "stale":
        fresh.observations["observed_at_monotonic"] = 112
    elif fault == "late_charge":
        charge["monotonic"] = 123.
    args = audit, first, scout, zoom, [zoom]
    if fault:
        with pytest.raises(s.Refused):
            s._retry_frame(*args)
    else:
        assert s._retry_frame(*args) is fresh


@pytest.mark.parametrize("fault", ["", "clock", "extra", "unknown", "missing", "amount", "simulated",
                                   "point", "order", "same", "line", "zoom", "card", "frame", "reason",
                                   "button", "duplicate", "charge", "next"])
def test_no_attack_review_requires_distinct_scouts_and_exact_controls(tmp_path, monkeypatch, fault):
    metrics, views, controls = two_searches(tmp_path, monkeypatch, clock=fault == "clock")
    if fault == "extra":
        controls.append(controls[-1])
    elif fault == "unknown":
        controls[-1]["kind"] = "input_unknown"
    elif fault == "missing":
        del controls[-1]
    elif fault == "amount":
        metrics["searches"][1]["search_cost_gold"] = 0
    elif fault == "simulated":
        controls[-1]["simulated"] = True
    elif fault == "point":
        controls[-1]["point"] = [0, 0]
    elif fault == "order":
        controls[0]["time"] = 200
    elif fault == "same":
        monkeypatch.setattr(s, "_candidate_changed", lambda *a: False)
    elif fault == "line":
        monkeypatch.setattr(s.battle, "line_options", lambda *a: {"A": []})
    elif fault == "zoom":
        next(e for e in controls if e["kind"] == "zoom_observed")["converged"] = False
    elif fault == "card":
        monkeypatch.setattr(s, "selected_card_bbox", lambda *a: None)
    elif fault == "frame":
        Path(views[3]["frame"]).unlink()
    elif fault == "reason":
        metrics["preflight_rejections"][0]["reason"] = "other"
    elif fault == "button":
        views[0]["observations"]["buttons"][0]["point"] = [20, 26]
    elif fault == "duplicate":
        views.append(views[0])
    elif fault == "charge":
        next(e for e in controls if e["kind"] == "search_reserved")["total"] = 3600
    elif fault == "next":
        next(e for e in controls if e.get("reason") == "Recognized next")["reason"] = "other"
    if fault in ("", "clock"):
        assert len(s.scout_sequence(tmp_path, "run", metrics, views, controls)) == (8 if fault else 9)
    else:
        with pytest.raises(s.Refused):
            s.scout_sequence(tmp_path, "run", metrics, views, controls)


@pytest.mark.parametrize("seconds,fault", [(None, ""), (624, ""), (124, ""), (624, "no_repair"),
                                           (624, "mismatch"), (624, "missing"), (124, "strong")])
def test_active_timer_replay_recomputes_weak_and_missing_clocks(monkeypatch, seconds, fault):
    from autococ import ground_review as g

    hud = dict(phase="active", countdown_seconds=seconds,
               countdown_evidence=dict(confidence=.99 if fault == "strong" else .81))
    shot = SimpleNamespace(observations=dict(battle=hud))
    event = dict(source="active_clock_pair", frame="shot", seconds=124, confidence=.99)
    pending = [] if fault == "missing" else [dict(event, kind="hybrid_timer_verified", time=1)]
    audit = s.Evidence(Path("frames"), [], pending)
    monkeypatch.setattr(audit, "snapshot", lambda *a: shot)
    def repair(session, frame):
        if fault != "no_repair":
            proof = dict(event, seconds=123 if fault == "mismatch" else 124)
            hud.update(countdown_seconds=proof["seconds"], countdown_evidence=proof)
    monkeypatch.setattr(g.battle, "_verify_active_clock", repair)
    monkeypatch.setattr(g.battle, "_same_opponent", lambda *a, **kw: None)
    monkeypatch.setattr(g.battle, "_motion", lambda *a: True)
    monkeypatch.setattr(g.battle, "_confirm_card", lambda *a, **kw: None)
    if fault in ("no_repair", "missing", "mismatch"):
        with pytest.raises(s.Refused):
            g._active(audit, "shot", None, None, None, None, 8)
    else:
        assert g._active(audit, "shot", None, None, None, None, 8) is shot
        assert bool(audit.controls) == (fault == "strong")


@pytest.mark.parametrize("fault", ["", "wrong_point", "wrong_count", "no_timeout", "time", "extra", "missing",
                                   "grass", "choice", "sequence", "pair", "other", "flank", "third", "timer"])
def test_two_flank_failure_needs_complete_prefix_and_ground_veto(tmp_path, monkeypatch, fault):
    from types import SimpleNamespace
    from autococ import ground_review as g

    metrics, views, controls = two_searches(tmp_path, monkeypatch)
    search = metrics["searches"][0]
    names = search.pop("preflight_rejection")["evidence"]
    controls = controls[:17]
    views = views[:7]
    moment = views[-1]["time"]
    unit = dict(unit_id="electro_dragon", point=[55, 610], bbox=[12, 580, 101, 701])
    line = [[320-8*i, 170+6*i] for i in range(10)]
    def event(kind, **kw):
        nonlocal moment
        moment += .1
        controls.append(dict(kind=kind, time=moment, **kw))

    def view(scene="battle", delay=2):
        nonlocal moment
        moment += delay
        path = tmp_path/"run"/"frames"/f"live-{len(views)}.png"
        path.write_bytes(path.name.encode())
        hud = dict(phase="active", countdown_seconds=120, countdown_evidence=dict(confidence=.99))
        data = dict(battle=hud, buttons=[dict(name="return_home", point=[8, 8])])
        views.append(dict(frame=str(path), time=moment, scene=scene, observations=data, confidence=.99))
        if scene == "battle":
            names.append(str(path))
        return str(path)

    def tap(frame, scene, number, point, reason="Place hybrid electro_dragon"):
        event("tap", frame=frame, scene=scene, reason=reason, point=point)
        pair = dict(input_id=number, operation="tap", point=[p*2 for p in point])
        event("input_prepared", **pair)
        event("input_returned", simulated=False, **pair)

    event("selection_verified", unit=unit["unit_id"], frame=names[3])
    actions = []
    for n, point in enumerate((line[0], line[-1]), 1):
        before = names[-1] if n == 1 else view()
        tap(before, "enemy_village" if n == 1 else "battle", 5+n, point)
        after = view()
        action = dict(action="deploy_troop", unit_id=unit["unit_id"], source="army", card_bbox=unit["bbox"],
                      before_count=11-n, after_count=10-n, consumed=1, before_frame=before, after_frame=after,
                      attempted_placements=1, issued_placements=1, points=[point], issued_points=[point])
        actions.append(action)
        event("hybrid_batch", batch=n, **action)
    flanks = [dict(frame=view(delay=5), elapsed_sec=5*i, states=["unknown"]*2) for i in (1, 2, 3)]
    tap(view("settlement"), "settlement", 8, [8, 8], "Recognized return_home")
    deploy = dict(evidence=names, verified=False, completed=False, actions=actions, attempted_placements=2,
                  issued_placements=2, deployed_units=2, offensive_actions=2, flank_observations=flanks,
                  first_input_remaining_sec=10, decision_sec=2, decision_window_sec=16, funnel="timeout",
                  line=line, direction="A", flank_boxes=g.battle.flank_boxes(line, "A"), boundary_candidates=["A"],
                  advice=dict(entry=["A"]), zoom_probes=[dict(frame=names[2], converged=True)],
                  minimum_zoom=dict(frame=names[2], verified=True, gesture_count=1))
    metrics.update(deployment=deploy, deployment_error=g.GROUND_VETO, preflight_rejections=[], searches=[search])
    monkeypatch.setattr(g.battle, "_roster", lambda f: [unit])
    monkeypatch.setattr(g.battle, "_remaining_seconds", lambda view: 30 if str(view.screenshot_path) == names[0] else 25)
    monkeypatch.setattr(g.battle, "_confirm_card", lambda *a, **k: None)
    monkeypatch.setattr(g.battle, "line_options", lambda im: {"A": line})
    monkeypatch.setattr(g.battle, "flank_state", lambda *a: "unknown")
    monkeypatch.setattr(g, "ScreenshotRecognizer", lambda *a: SimpleNamespace(
        battle_observer=SimpleNamespace(remember=lambda f: None)))

    def check(image, points):
        if len(points) == 8 and fault != "grass":
            raise g.battle.ObscuredGrass("obscured")
    monkeypatch.setattr(g.battle, "validate_ground", check)
    if fault == "wrong_point":
        controls[18]["point"] = line[1]
    elif fault == "wrong_count":
        actions[1]["after_count"] = 7
    elif fault == "no_timeout":
        flanks[-1]["elapsed_sec"] = 13
    elif fault == "time":
        views[-2]["time"] -= 3
    elif fault == "extra":
        controls.append(controls[-1])
    elif fault == "missing":
        del controls[20]
    elif fault == "choice":
        deploy["advice"]["entry"] = ["B"]
    elif fault == "sequence":
        controls[21]["batch"] = 2
    elif fault == "pair":
        controls[20]["simulated"] = True
    elif fault == "other":
        deploy["direction"] = "B"
    elif fault == "flank":
        flanks[0]["states"] = ["cleared"]*2
    elif fault == "third":
        deploy["attempted_placements"] = 3
    elif fault == "timer":
        views[-2]["observations"]["battle"]["countdown_seconds"] = 181
    if fault:
        with pytest.raises(s.Refused):
            g.ground_sequence(tmp_path, "run", metrics, views, controls)
    else:
        assert len(g.ground_sequence(tmp_path, "run", metrics, views, controls)) == 10
