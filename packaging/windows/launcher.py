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
    from autococ.runtime_paths import initialize_release, release_dir
    from autococ.errors import AutoCOCError
    try:
        initialize_release()
    except (OSError, ValueError, AutoCOCError) as exc:
        from tkinter import messagebox
        messagebox.showerror("AutoCOC", f"正式版数据初始化失败，请核对旧版记录后重试。\n{exc}")
        return 1
    config = first_run(release_dir())
    os.chdir(config.parent)
    return gui(["--config", str(config)])


if __name__ == "__main__":
    raise SystemExit(main())
