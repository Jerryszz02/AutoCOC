"""Start the daily task window in offline preview mode."""
from __future__ import annotations

import argparse
from pathlib import Path
import tkinter as tk

from .task_window import TaskWindow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autococ-gui")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    args = parser.parse_args(argv)
    root = tk.Tk()
    TaskWindow(root, args.config)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
