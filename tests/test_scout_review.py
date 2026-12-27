from pathlib import Path

import pytest

from autococ import scout_review as s


def two_searches(tmp_path, monkeypatch, clock=False):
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
        event("zoom_observed", frame=zoom, converged=True)
        event("line_minimum_zoom", frame=zoom, gesture_count=1, verified=True)
        tap("enemy_village", None, zoom)
        names.append(view())
        veto = dict(candidate=i, frame=scout, search_cost_gold=1800, evidence=names,
                    phase="hybrid_scout", reason=s.NO_LINE)
        search["preflight_rejection"] = veto
        skipped.append(veto)
        event("battle_preflight_rejected", **veto)
        if i == 1:
            next_frame = view(button="next")
            event("search_reserved", cost=1800, total=3600, remaining=0)
            tap("enemy_village", "next", next_frame)
    tap("settlement", "return_home")
    metrics = dict(searches=searches, preflight_rejections=skipped, deployment=dict(evidence=names, retryable=not clock),
                   deployment_error=s.MISSING_CLOCK if clock else s.NO_LINE)
    monkeypatch.setattr(s.battle, "_motion", lambda *a, **kw: True)
    monkeypatch.setattr(s.battle, "_clear_view", lambda f: None)
    monkeypatch.setattr(s.battle, "_roster", lambda f: [unit])
    monkeypatch.setattr(s.battle, "_same_opponent", lambda *a: None)
    monkeypatch.setattr(s.battle, "line_options", lambda im: {})
    monkeypatch.setattr(s.battle, "image_at", lambda path: None)
    monkeypatch.setattr(s, "_remaining_seconds", lambda f: 100-int(f.screenshot_path.stem))
    monkeypatch.setattr(s, "_candidate_changed", lambda *args: True)
    monkeypatch.setattr(s, "selected_card_bbox", lambda *args: unit["bbox"])
    monkeypatch.setattr(s, "_check_clock", lambda *args: None)
    return metrics, views, controls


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
