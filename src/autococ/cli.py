"""One desktop entry and an offline configuration check. No alternate live runner."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import load_config
from .errors import AutoCOCError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autococ")
    parser.add_argument("command", choices=("gui", "check"), default="gui", nargs="?")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    args = parser.parse_args(argv)
    if args.command == "gui":
        from .gui import main as start
        return start(["--config", str(args.config)])
    try:
        load_config(args.config)
    except (AutoCOCError, OSError, ValueError):
        print("无法读取或验证配置，请检查文件格式与任务设置。", file=sys.stderr)
        return 1
    print("本地配置格式检查通过。未连接模拟器，未调用模型。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
