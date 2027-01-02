"""Windows entry point for the version 1 desktop."""
import json
import multiprocessing
import os
from pathlib import Path
import sys

ROOT = Path(sys.executable).parent


def first_run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "config.toml"
    if not config.exists():
        sample = (ROOT / "config.example.toml").read_text(encoding="utf-8")
        templates = json.dumps(str(ROOT / "assets/templates"), ensure_ascii=False)
        with config.open("x", encoding="utf-8") as stream:
            stream.write(sample.replace('"assets/templates"', templates))
    return config


def main():
    multiprocessing.freeze_support()
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    if sys.argv[1:] == ["--self-test"]:
        from smoke import check
        return check(first_run)
    from autococ.gui import main as gui
    config = first_run(Path(os.environ["LOCALAPPDATA"]) / "AutoCOC" / "1.0")
    os.chdir(config.parent)
    return gui(["--config", str(config)])


if __name__ == "__main__":
    raise SystemExit(main())
