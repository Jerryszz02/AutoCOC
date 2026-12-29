"""Select offline pytest cases by changed path. Default is a preview."""
import argparse
from collections import defaultdict
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
LEAGUE = (
    "league_menu::test_recap_matches_only_this_menu_and_an_independent_close",
    "league_menu::test_other_controls_and_risky_overlays_are_rejected",
    "local_navigation::test_league",
)
# A small edit gets the reproducer and adjacent guards. A batch also covers callers.
GROUPS = {
    "league": (LEAGUE, ("league_menu", "local_navigation")),
    "navigation": (("local_navigation", "daily_replay", *LEAGUE[:2]),
                   ("games_observed_board", "calendar_template", "home_evidence", "army_navigation")),
    "replay": (("daily_replay",), ("local_navigation",)),
    "popup": (("panel_recovery",), ("overlay", "local_navigation", "offline_round")),
    "battle": (("battle_timeline",), ("offline_round", "strategy_runtime", "preparation_countdown")),
    "round": (("offline_round",), ("daily", "daily_cli", "hybrid_ui", "single_round", "battle_rewards",
                                  "social", "village", "clan_games_hybrid")),
    "shared": (("actions", "session", "device", "local_navigation", "battle_timeline", "offline_round"),
               ("daily", "single_round", "combat", "strategy_runtime", "tool_campaign")),
    "ledger": (("tool_campaign", "history_resources", "hybrid_acceptance"), ("single_round", "hybrid_queue")),
    "task_ui": (("task_ui", "task_startup", "task_dispatch", "task_conditions", "task_interruptions", "task_fees",
                 "task_worker", "current_ore"),
                ("gui", "custom_plans", "desktop", "mumu", "device", "session", "single_round", "daily",
                 "hybrid_queue", "combo", "deepseek_client", "live_timeline", "event_line", "overlay",
                 "clan_games_hybrid", "hybrid_ui", "star_bonus", "resource_capacity", "campaign_cpu",
                 "recovery", "picker_collection", "ore_inventory")),
    "selection": (("test_changes",), ()),
    "history": (("recheck_daily",), ("history_resources", "tool_campaign")),
}
MODULES = {
    **dict.fromkeys(("task_window", "task_editor", "task_widgets", "task_plans", "task_startup",
                     "task_runtime", "task_ledger", "queue_lock", "current_ore", "task_worker", "task_welcome"), "task_ui"),
    "league_menu": "league", "local_navigation": "navigation", "clan_games_navigation": "navigation",
    "daily_replay": "replay", "replay_daily": "replay", "panel_recovery": "popup",
    "battle_timeline": "battle", "timeline_execution": "battle", "simulate_round": "round",
    "offline_round": "round", "daily": "round", "test_changes": "selection", "recheck_daily": "history",
    **dict.fromkeys(("session", "actions", "locator", "device", "vision", "adb", "capture", "images"), "shared"),
    **dict.fromkeys(("tool_campaign", "history_resources", "hybrid_acceptance"), "ledger"),
}


def changed(base, root=ROOT):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root).decode("utf8").rstrip("\0").split("\0")
    return sorted(set(git("diff", "--name-only", "--no-renames", "-z", base, "--")
                      + git("ls-files", "--others", "--exclude-standard", "-z")) - {""})


def select(paths, batch=False):
    reasons = defaultdict(list)
    cases, broaden = set(), []
    for path in sorted(set(paths)):
        file = Path(path)
        if file.suffix.lower() in (".md", ".rst"):
            reasons["docs"].append(path)
            continue
        if path.startswith("tests/") and file.name.startswith("test_") and (ROOT / path).is_file():
            cases.add(path)
            reasons["tests"].append(path)
            continue
        group = "task_ui" if path.startswith("src/autococ/ui/") else (MODULES.get(file.stem) if file.suffix == ".py" else None)
        if not group:
            match = f"tests/test_{file.stem}.py"
            callers = [p for p in (ROOT / "tests").glob("test_*.py")
                       if file.suffix == ".py" and file.stem in p.read_text(encoding="utf8")]
            if (ROOT / match).is_file():
                cases.add(match)
            cases.update(p.relative_to(ROOT).as_posix() for p in callers)
            broaden.append(path)
            if not callers and not (ROOT / match).is_file():
                reasons["unmapped_full_offline"].append(path)
                return ["tests"], dict(reasons), broaden
            reasons["unmapped_callers"].append(path)
            continue
        reasons[group].append(path)
        direct, callers = GROUPS[group]
        for name in direct + (callers if batch else ()):
            module, _, test = name.partition("::")
            cases.add(f"tests/test_{module}.py" + ("::" + test if test else ""))
    return sorted(case for case in cases if "::" not in case or case.split("::")[0] not in cases), dict(reasons), broaden


def fingerprint(cases, samples, root=ROOT):
    """Fail closed on code, assets, config, environment, fixture or explicit sample changes."""
    digest = hashlib.sha256()
    packages = sorted((p.name, p.version) for p in metadata.distributions())
    digest.update(repr((sys.version, sys.executable, packages, cases)).encode())
    deps = {root / "pyproject.toml", Path(__file__)}
    for directory in ("src", "assets", "configs", "strategies", "scripts"):
        deps.update(p for p in (root / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    # Cacheable synthetic tests do not load the historical screenshot tree.
    # A caller replaying specific files supplies --sample for each dependency.
    deps.update(root.glob("*.example.toml"))
    deps.add(root / "docs/examples/hybrid-daily.toml")
    deps.update((root / "tests").glob("conftest.py"))
    deps.update(root / case.split("::")[0] for case in cases)
    for p in sorted(deps.union(samples)):
        digest.update(str(p).encode())
        with p.open("rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="Last verified commit or ref")
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--sample", type=Path, action="append", default=[])
    args = parser.parse_args()
    started = time.monotonic()
    paths = changed(args.base)
    cases, reasons, broaden = select(paths, args.batch)
    print(json.dumps(dict(base=args.base, selected=cases, reasons=reasons, expanded_for=broaden,
                          excluded=["live", "paid model", "unlisted local recordings"]), indent=2), flush=True)
    if not args.run or not cases:
        return 0
    # Only self-contained cases are cacheable. Never reuse the result of an
    # unbounded fallback suite or a test with undeclared local dependencies.
    pure = {"local_navigation", "daily_replay", "test_changes", "battle_timeline", "offline_round", "panel_recovery", "recheck_daily"}
    cacheable = all(Path(c.split("::")[0]).stem.removeprefix("test_") in pure or
                    c.startswith("tests/test_league_menu.py::") for c in cases)
    if cacheable:
        key = fingerprint(cases, args.sample)
        marker = ROOT / "reports" / "selected-tests" / key
        if marker.is_file() and marker.read_text() == key:
            print(f"Reused successful offline selection ({time.monotonic()-started:.2f}s)")
            return 0
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    with TemporaryDirectory(prefix="autococ-test-home-") as home:
        env.update(HOME=home, USERPROFILE=home)
        for key in list(env):
            if key.upper().startswith("DEEPSEEK_"):
                del env[key]
        result = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *cases],
                                cwd=ROOT, env=env)
    if not result.returncode and cacheable and key == fingerprint(cases, args.sample):
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(key)
    print(f"Selection elapsed {time.monotonic()-started:.2f}s")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
