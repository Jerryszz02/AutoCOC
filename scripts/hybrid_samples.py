"""Local evidence indexing by default. Only the explicit capture subcommand uses ADB."""
import argparse
import json
from pathlib import Path
import sys

from autococ.errors import AutoCOCError, FlowError
from autococ.hybrid_samples import DEFAULT_OUTPUT, LABELS, build_index, write_index


def main(argv=None):
    parser = argparse.ArgumentParser(description="本机证据索引与只读采集", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="离线整理历史报告")
    index.add_argument("--reports", type=Path, default=Path("reports"))
    index.add_argument("--session", action="append", default=[])
    index.add_argument("--scan-activities", action="store_true")
    live = commands.add_parser("capture", help="仅经授权后手动启用", allow_abbrev=False)
    live.add_argument("--live", action="store_true", required=True)
    live.add_argument("--confirm-current-account", action="store_true", required=True)
    live.add_argument("--config", type=Path, required=True)
    live.add_argument("--home-reference", type=Path, required=True)
    live.add_argument("--label", choices=LABELS, required=True)
    live.add_argument("--count", type=int, default=1)
    live.add_argument("--interval-sec", type=float, default=1.)
    live.add_argument("--prepare-sec", type=float, default=15.)
    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            if not args.session and not args.scan_activities:
                parser.error("指定 --session 或 --scan-activities")
            data = build_index(args.reports, args.session, scan_activities=args.scan_activities)
            output = DEFAULT_OUTPUT
            write_index(data, output)
            print(json.dumps(data["summary"], ensure_ascii=False))
        else:
            from autococ.hybrid_samples_capture import capture

            output = capture(args.config, args.home_reference, args.label,
                             confirm_account=args.confirm_current_account, count=args.count,
                             interval=args.interval_sec, prepare=args.prepare_sec)
        print(output / "index.html")
    except FlowError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (AutoCOCError, OSError, ValueError) as exc:
        print(f"本机采集或索引失败，检查设备、配置与报告文件（{type(exc).__name__}）", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
