"""Compare offline evidence by source and case, preserving misses and timing."""
import argparse
from collections import Counter
import hashlib
from html import escape
import json
from pathlib import Path

from tool_replay import sources, summarize


def load(folder, filename):
    result = {}
    for line in (folder / filename).read_bytes().splitlines():
        row = json.loads(line)
        key = (row["id"], row.get("index", -1))
        if key in result:
            raise ValueError("Duplicate case")
        result[key] = row
    if not result:
        raise ValueError("No evidence")
    return result


def signature(row):
    return {k: row.get(k) for k in ("id", "index", "group", "expected", "change", "dx", "dy", "scale", "digest")}


def decision(row):
    return [row.get(k) for k in ("outcome", "verdict", "scene", "cards", "options", "privacy")]


def compare(folders, out, manifest=None):
    variants = (folders[0]/"rows.jsonl").exists()
    tables = [load(folder, "rows.jsonl" if variants else "frames.jsonl") for folder in folders]
    base, *repeat = tables
    if not repeat or any(base.keys() != t.keys() or any(signature(base[k]) != signature(t[k])
                         for k in base) for t in repeat):
        raise ValueError("Unmatched case set or parameters")
    paths = {}
    if variants:
        if manifest is None:
            raise ValueError("Source manifest required")
        paths = {key: path for key, path, _ in sources(manifest, None)}
        if set(base) != {(key, i) for key in paths for i in range(100)}:
            raise ValueError("Incomplete variants")
        digests = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
        if any(r["digest"] != digests[r["id"]] for r in base.values()):
            raise ValueError("Changed source")
    out.mkdir(parents=True, exist_ok=False)
    changes = Counter()
    inconsistent = 0
    failures = {}
    regressions = []
    rows = []
    for key, first in base.items():
        series = [t[key] for t in tables]
        last = series[-1]
        changes[first["outcome"]+" → "+last["outcome"]] += 1
        changed = any(decision(r) != decision(last) for r in series[1:-1])
        inconsistent += int(changed)
        issue = last["outcome"] not in ("read", "reject", "unlabelled")
        if issue:
            label = last.get("group", "original")+"/"+last.get("reason", last["outcome"])
            sample = dict(id=key[0], index=key[1], ms=last["ms"])
            entry = failures.setdefault(label, dict(count=0, first=sample, slowest=sample))
            entry["count"] += 1
            if sample["ms"] > entry["slowest"]["ms"]:
                entry["slowest"] = sample
            if first["outcome"] in ("read", "reject"):
                regressions.append(sample)
        path = paths[key[0]] if variants else Path(first["source"])
        cells = [f'<a href="{escape(path.resolve().as_uri())}">{escape(key[0])}</a>',
                 escape(str(key[1])), escape(first.get("change", "")), escape(first.get("expected", ""))]
        for r in series:
            detail = [r["outcome"], r["ms"], r.get("reason", ""), r.get("privacy", {})]
            cells.append(escape(" ".join(map(str, detail))))
        cells.append("复跑不一致" if changed else "")
        css = "alarm" if changed or last["outcome"] == "false_accept" else "issue" if issue else "normal"
        rows.append(f'<tr class="{css}"><td>' + "</td><td>".join(cells) + "</td></tr>")
    labels = ["原图", "序号", "变化", "期望", *[escape(f.name)+" / ms" for f in folders], "复核"]
    html = ('<!doctype html><meta charset=utf-8><title>离线回放比较</title>'
            '<style>body{font:14px system-ui}td,th{padding:.4em;text-align:left}'
            'th{position:sticky;top:0;background:#def}tr:nth-child(even){background:#eee}'
            '.issue td{background:#fff0c2}.alarm td{background:#ffc8c8}</style>'
            f'<h1>离线回放比较</h1><p>共 {len(rows)} 条，退化 {len(regressions)} 条，复跑不一致 {inconsistent} 条</p>'
            '<label><input type="checkbox" onchange="document.querySelectorAll(\x27.normal\x27).forEach('
            'el=>el.hidden=this.checked)">只看未完成或不一致项</label>'
            '<table><tr><th>' + '</th><th>'.join(labels) + '</th></tr>' + ''.join(rows) + '</table>')
    summary = dict(transitions=dict(changes), repeat_differences=inconsistent,
                   failures=failures, regressions=regressions,
                   runs=[dict(name=f.name, **summarize(list(t.values()))) for f, t in zip(folders, tables)])
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    (out/"index.html").write_text(html, encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+", help="baseline followed by one or more identical reruns")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(compare(args.folders, args.out, args.manifest))
