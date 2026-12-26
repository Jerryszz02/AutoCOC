"""Offline evidence index. No device transport or OCR engine is needed."""
from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime
import hashlib
from html import escape
import json
from pathlib import Path
import re
from statistics import median

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "reports/hybrid-samples"
LABELS = ("entry", "event_list", "board", "detail", "accepted", "progress", "score",
          "completed", "no_board", "unknown", "scout", "boundary", "before", "after", "settlement")


def _session(root, name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("invalid session name")
    path = root / name
    if path.resolve() != path or (path / "frames").resolve() != path / "frames":
        raise ValueError("redirected session")
    return path


def _key(name, ref):
    # Never follow a path from a log. Absolute and Windows paths must have the
    # same session/frames suffix, even if the report tree has moved.
    parts = str(ref or "").replace("\\", "/").split("/")
    if len(parts) > 1 and parts[-3:-1] not in ([name, "frames"], ["frames"]):
        return None
    if not re.fullmatch(r"[\w.-]+\.png", parts[-1]):
        return None
    return f"{name}/frames/{parts[-1]}"


def _clock(obs):
    if obs.get("capture_timestamp_basis") == "capture_request_start":
        try:
            stamp = datetime.fromisoformat(obs.get("captured_at_utc", ""))
            if stamp.utcoffset() is not None:
                return stamp.timestamp()
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def _seconds(obs):
    words = [row["text"].strip() for row in obs.get("ocr", [])
             if row.get("confidence", 0) >= .9 and row.get("text")
             and len(row.get("bbox", [])) == 4
             and 500 <= row["bbox"][0] <= 740 and 0 <= row["bbox"][1] < 90]
    values = [int(w[:-1]) for w in words if re.fullmatch(r"\d{1,2}秒", w)]
    if any("开战倒计时" in w for w in words) and len(values) == 1 and values[0] <= 30:
        return values[0]
    return None


def _activity(obs):
    words = {str(row.get("text", "")).strip() for row in obs.get("ocr", [])}
    text = " ".join(words)
    if "带领部落加入部落竞赛" in text:
        return "loading_tip"
    if "赛季日历" in text and "部落竞赛" in text:
        return "calendar"
    if {"部落竞赛", "挑战", "部落", "奖励", "您的积分"} <= words:
        return "current_detail" if "放弃" in words else "icon_board"
    if {"活动", "部落竞赛", "打开", "剩余时间："} <= words:
        return "event_list_entry"
    if {"活动", "今日活动"} <= words:
        return "event_list_entry" if {"部落竞赛", "打开"} <= words else "event_list"
    if "部落竞赛" in text or any(w in text for w in ("挑战详情", "挑战积分", "个人积分", "竞赛任务")):
        return "needs_review"
    return None


def _record(root, key, event):
    obs = event.get("observations") or {}
    row = dict(path=key, scene=event.get("scene"), observed=event.get("time"),
               requested=_clock(obs), resolution=obs.get("source_resolution"),
               countdown_sec=_seconds(obs) if event.get("scene") == "enemy_village" else None)
    path = root / key
    if not path.is_file() or path.resolve() != path:
        return dict(row, status="missing")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    status = "present"
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or not data.endswith(b"IEND\xaeB\x60\x82"):
        status = "invalid_png"
    if event.get("sha256") and digest != event["sha256"]:
        status = "changed"
    return dict(row, status=status, sha256=digest)


def _delta(end, start):
    if end is not None and start is not None and end >= start:
        return round(end - start, 4)
    return None


def _timing(samples, roles, decision, zoom, first):
    prev, stable, before = [samples.get(roles.get(k), {}) for k in ("previous", "stable", "before")]
    window = None
    if decision is not None and all(
        f.get("status") == "present" and f.get("requested") is not None
        and f.get("countdown_sec") is not None for f in (prev, stable)
    ) and prev["requested"] < stable["requested"] <= decision and prev["countdown_sec"] >= stable["countdown_sec"]:
        expiry = min(f["requested"] + f["countdown_sec"] for f in (prev, stable))
        window = round(max(0, min(25, expiry - decision - 5)), 4)
    return dict(previous_to_decision=_delta(decision, prev.get("requested")),
                stable_to_decision=_delta(decision, stable.get("requested")),
                decision_to_zoom=_delta(zoom, decision), zoom_to_first=_delta(first, zoom),
                before_to_first=_delta(first, before.get("observed")),
                decision_to_first=_delta(first, decision), initial_window=window)


def _battle(name, metrics, events, samples, collect):
    def key(ref):
        return _key(name, ref)

    bid = metrics["battle_id"]
    searches = metrics.get("searches", [])
    accepted = [row for row in searches if row.get("decision", {}).get("should_attack") is True]
    anchor = key(accepted[-1].get("frame")) if accepted else None
    actions = []
    for row in (metrics.get("deployment") or {}).get("actions", []):
        action = {k: row.get(k) for k in ("unit_id", "before_count", "after_count", "points", "consumed")}
        action.update(before=key(row.get("before_frame")), after=key(row.get("after_frame")))
        actions.append(action)
    roles = dict(previous=None, stable=None, zoom=None, boundary=None, before=None,
                 after=None, settlement=None, home=None)
    result = dict(session=name, battle_id=bid, roles=roles, actions=actions, search_count=len(searches),
                  skipped=[key(x.get("frame")) for x in searches
                           if x.get("decision", {}).get("should_attack") is False],
                  victory=metrics.get("victory"), stars=metrics.get("stars"),
                  percentage=metrics.get("percentage"), boundaries=[], zoom_frames=[], probes=[], flanks=[],
                  settlement_reads=[], issues=[], single_point=False)
    issues = result["issues"]
    candidates = [i for i, x in enumerate(events) if x["kind"] == "battle_candidate"
                  and anchor and x.get("key") == anchor and (x.get("decision") or {}).get("should_attack") is True]
    decision = zoom = first = None
    if len(candidates) != 1:
        issues.append("missing_or_ambiguous_candidate")
    else:
        i = candidates[0]
        decision = events[i].get("time")
        start = max((j + 1 for j in range(i) if events[j]["kind"] in
                     ("battle_candidate", "search_reserved", "battle_round_verified")), default=0)
        scout = events[start:i]
        ready = [x for x in scout if x["kind"] == "scout_camera_readiness"
                 and x["key"] == anchor and x.get("ready") is True
                 and (x.get("cloud") or {}).get("obscured") is False]
        enemy_frames = {x["key"] for x in scout if x["kind"] == "observation" and x.get("scene") == "enemy_village"}
        if len(ready) == 1 and anchor in enemy_frames:
            roles["stable"] = anchor
            previous = key(ready[0].get("previous_frame"))
            if previous and previous in enemy_frames and previous != anchor and any(
                x["kind"] == "scout_camera_readiness" and x["key"] == previous
                and (x.get("cloud") or {}).get("obscured") is False for x in scout
            ):
                roles["previous"] = previous
        end = next((j for j in range(i + 1, len(events)) if events[j]["kind"] in
                    ("battle_candidate", "search_reserved", "battle_round_verified", "task_result")), len(events))
        segment = events[i + 1:end]
        observed = {x["key"] for x in segment if x["kind"] == "observation" and x["key"]}
        for action in actions:
            for side in ("before", "after"):
                if action[side] not in observed:
                    issues.append(f"unlinked_{side}")
                    action[side] = None
        if actions:
            roles.update(before=actions[0]["before"], after=actions[0]["after"])
            points = actions[0]["points"] or []
            result["single_point"] = len(points) > 1 and len(set(map(tuple, points))) == 1
        for x in segment:
            frame = x["key"]
            if not frame or frame not in observed:
                continue
            if x["kind"] == "observation":
                if ("-line-boundary" in frame or "-hybrid-boundary" in frame) and first is None:
                    result["boundaries"].append(frame)
                    roles["boundary"] = frame
                if "-line-zoom-" in frame or "-hybrid-zoom" in frame:
                    result["zoom_frames"].append(frame)
                if "-hybrid-flanks" in frame or "-hybrid-second-flank" in frame:
                    result["flanks"].append(frame)
                if "-ground-probe-" in frame:
                    result["probes"].append(frame)
                if x.get("scene") == "settlement" and frame in {
                    key(row.get("frame")) for row in metrics.get("settlement_reads", [])
                }:
                    result["settlement_reads"].append(frame)
            elif x["kind"] == "line_minimum_zoom" and x.get("verified") is True and first is None:
                roles["zoom"], zoom = frame, x.get("time")
            elif (x["kind"] == "tap" and frame == roles["before"] and first is None
                  and x.get("reason", "").startswith(("Place selected troop", "Place hybrid "))):
                first = x.get("time")
        if end < len(events) and events[end]["kind"] == "battle_round_verified":
            settlement = key(events[end].get("settlement_frame"))
            home = key(events[end].get("home_frame"))
            if settlement in result["settlement_reads"]:
                roles["settlement"] = settlement
            if home and any(x["key"] == home and x.get("scene") == "village" for x in segment):
                roles["home"] = home

    for field in ("boundaries", "zoom_frames", "probes", "flanks", "settlement_reads", "skipped"):
        for frame in result[field]:
            collect(frame)
    for action in actions:
        for side in ("before", "after"):
            collect(action[side])
    for role, frame in roles.items():
        collect(frame)
        if samples.get(frame, {}).get("status") != "present":
            issues.append("missing_" + role)
    result["timing_sec"] = _timing(samples, roles, decision, zoom, first)
    result.update(decision_at=decision, zoom_at=zoom, first_command_at=first)
    return result


def _load_session(root, name, include_battles, data):
    directory = _session(root, name)
    log = directory / "events.jsonl"
    report = root / f"run-{name}.json"
    summary = dict(session=name, report=False, events=log.is_file(), invalid_lines=0)
    receipts, observations, events = {}, {}, []
    samples = data["frames"]

    def collect(frame):
        if frame and frame not in samples:
            samples[frame] = _record(root, frame, observations.get(frame, {}))

    def receipt(row):
        metrics = row.get("metrics") or {}
        if metrics.get("battle_id") and (metrics.get("searches") or metrics.get("deployment")):
            receipts.setdefault(metrics["battle_id"], metrics)

    if include_battles and not report.is_file() and not log.is_file():
        raise ValueError("session has neither report nor event log")
    if include_battles and report.is_file() and report.resolve() == report:
        run = json.loads(report.read_text(encoding="utf-8-sig"))
        if run.get("run_id") != name:
            raise ValueError("session/report mismatch")
        summary.update(report=True, battles_reported=run.get("battles_completed"))
        for row in run.get("task_results", []):
            receipt(row)
    if log.is_file() and log.resolve() == log:
        with log.open(encoding="utf-8-sig") as stream:
            for line in stream:
                try:
                    x = json.loads(line)
                    if not isinstance(x, dict) or not x.get("kind"):
                        raise ValueError()
                except ValueError:
                    summary["invalid_lines"] += 1
                    if include_battles:
                        events.append({"kind": "search_reserved"})
                    continue
                k = x["kind"]
                frame = x["key"] = _key(name, x.get("frame"))
                if k == "observation":
                    label = x.get("manual_label")
                    category = "manual" if label in LABELS else _activity(x.get("observations") or {})
                    if frame and not category and re.search(r"-games-(list|panel|reread|detail|active|score)", frame):
                        category = "needs_review"
                    if frame and (include_battles or category):
                        observations[frame] = x
                    if category:
                        collect(frame)
                        data["activities"].append(dict(session=name, category=category, frame=frame,
                                                       label=label if label in LABELS else None, verified=False))
                if include_battles:
                    if k == "task_result":
                        receipt(x)
                    events.append(x)
    if include_battles:
        for metrics in receipts.values():
            battle = _battle(name, metrics, events, samples, collect)
            battle["games_receipts"] = [
                {key: event.get(key) for key in ("time", "before", "after", "score_before", "score_after", "points_added")}
                for event in events if event["kind"] == "games_battle_verified"
                and event.get("battle_id") == battle["battle_id"]
            ]
            data["battles"].append(battle)
        summary["battle_groups"] = len(receipts)
    if include_battles or observations or summary["invalid_lines"]:
        data["sessions"].append(summary)


def build_index(root: Path, sessions, *, scan_activities=False):
    root = root.resolve(strict=True)
    names = set(sessions)
    if not names and not scan_activities:
        raise ValueError("select sessions or scan activities")
    data = dict(schema=1, root=str(root), sessions=[], battles=[], activities=[], frames={})
    logs = {p.parent.name for p in root.glob("*/events.jsonl")} if scan_activities else set()
    for name in sorted(names | logs):
        _load_session(root, name, name in names, data)
    frames = data["frames"]
    groups = {}
    for path, f in frames.items():
        if f["status"] == "present":
            groups.setdefault(f["sha256"], []).append(path)
    for row in data["activities"]:
        row["status"] = frames.get(row["frame"], {}).get("status", "missing")
    data["content_groups"] = groups
    windows = [b["timing_sec"]["initial_window"] for b in data["battles"]
               if b["timing_sec"]["initial_window"] is not None]
    data["summary"] = dict(
        log_sessions_scanned=len(logs), paired_windows=len(windows),
        median_initial_window_sec=median(windows) if windows else None, battles=len(data["battles"]),
        single_point=sum(b["single_point"] for b in data["battles"]),
        unique_images=len(groups), frame_status=dict(Counter(x["status"] for x in frames.values())),
        activities=dict(Counter(a["category"] for a in data["activities"])),
        unique_activities=len({frames[a["frame"]]["sha256"] for a in data["activities"]
                               if a["status"] == "present"}),
        board_status="unverified" if any(a["category"] in ("manual", "needs_review", "icon_board", "current_detail")
                                         for a in data["activities"]) else "no_board_evidence",
    )
    return data


def _html(data):
    def tile(title, frame):
        info = data["frames"].get(frame, {})
        title = escape(title)
        if info.get("status") != "present":
            return f'<span>{title} · 缺帧或失效</span>'
        url = escape((Path(data["root"]) / frame).as_uri())
        return (f'<a href="{url}" target="_blank" rel="noreferrer"><img loading="lazy" '
                f'src="{url}" alt="{title}">{title} · {escape(Path(frame).name[:5])}</a>')

    summary = data["summary"]
    yield """<!doctype html><html lang=zh><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src file:; style-src 'unsafe-inline'">
<title>AutoCOC · 本机证据</title><style>
body{font:16px/1.6 system-ui;background:#111923;color:#e3edf9;max-width:1400px;margin:auto;padding:3vw}
section{border-top:1px solid #456;padding:16px 0}b,summary{color:#ffce85}
a{color:#7ddcd2;text-decoration:none}img{width:100%;display:block}summary{cursor:pointer}
div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(225px,100%),1fr));gap:12px}
small{color:#aabed1}span{color:#f89}details{margin-top:12px}
</style><h1>AutoCOC · 本机证据</h1>
<p>原图仅在本机查看，可能包含玩家信息。时间单位为秒，首令指日志记录的投放指令，窗口为历史估算。</p>"""
    yield (f'<p>{summary["battles"]} 场战斗 · {summary["single_point"]} 场首批单点 · '
           f'{summary["unique_images"]} 张去重图 · <a href="timing.csv">计时表</a> · '
           '<a href="manifest.json">机器清单</a></p>')
    yield (f'<section><h2>活动与人工采集 · {len(data["activities"])} 帧，'
           f'{summary["unique_activities"]} 张去重图</h2>'
           '<b>分类仅供浏览。任务板与挑战详情的核验结果请查看对应运行报告。</b><div>')
    titles = {"loading_tip": "加载提示", "calendar": "赛季日历", "event_list_entry": "活动列表 · 入口候选",
              "icon_board": "竞赛任务板 · 图标", "current_detail": "已接挑战 · 详情",
              "event_list": "普通列表", "needs_review": "页面待辨认"}
    seen = set()
    for a in data["activities"]:
        digest = data["frames"].get(a["frame"], {}).get("sha256")
        marker = (digest, a["category"], a["label"])
        if digest and marker in seen:
            continue
        seen.add(marker)
        yield tile(titles.get(a["category"], f'人工 · {a["label"]}'), a["frame"])
    yield "</div></section>"
    for i, b in enumerate(data["battles"], 1):
        yield (f'<section><h2>#{i} {"· 首批单点" if b["single_point"] else ""}</h2>'
               f'<small>{escape(b["session"])} / {escape(str(b["battle_id"]))}</small>')
        t = b["timing_sec"]
        yield "<p>" + " · ".join(f'{label} {t[k]:.2f}' if t[k] is not None else f"{label} 缺证"
                                for label, k in (("侦察至通过", "previous_to_decision"),
                                                 ("通过至缩放", "decision_to_zoom"),
                                                 ("缩放至首令", "zoom_to_first"),
                                                 ("初始窗口", "initial_window"))) + "</p><div>"
        for k, label in (("previous", "前一清晰帧"), ("stable", "稳定帧"), ("zoom", "缩放"),
                         ("boundary", "末次边界"), ("before", "投放前"), ("after", "投放后"),
                         ("settlement", "结算"), ("home", "回村")):
            yield tile(label, b["roles"][k])
        yield "</div><details><summary>缩放、边界、探测、各批消耗及结算复读</summary><div>"
        for field in ("zoom_frames", "boundaries", "probes", "flanks", "settlement_reads"):
            for frame in b[field]:
                yield tile(field, frame)
        for action in b["actions"]:
            for side in ("before", "after"):
                yield tile(f'{action["unit_id"]} · {side} {action[side + "_count"]}', action[side])
        yield "</div></details></section>"
    yield "</html>"


def write_index(data, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    rows = [dict(session=b["session"], battle_id=b["battle_id"], **b["timing_sec"]) for b in data["battles"]]
    with (output / "timing.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["session", "battle_id", *_timing({}, {}, None, None, None)]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "manifest.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "index.html").write_text("\n".join(_html(data)), encoding="utf-8")
