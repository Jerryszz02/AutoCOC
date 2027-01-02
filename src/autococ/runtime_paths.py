"""Persistent data for the installed desktop is independent of source checkouts."""
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from .errors import FlowError


def release_dir():
    return Path(os.environ["LOCALAPPDATA"]) / "AutoCOC" / "1.0"


def state_dir():
    if getattr(sys, "frozen", False):
        return release_dir() / "state"
    return Path.home() / ".autococ"


def pending_path():
    return state_dir() / "single-pending.json"


def initialize_release():
    """Publish a standalone snapshot once. Never merge back or refresh from development."""
    from .queue_lock import run_lock

    target = release_dir() / "state"
    if target.is_dir():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with run_lock():
        if target.is_dir():
            return
        old = Path.home() / ".autococ"
        with TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp) / "state"
            stage.mkdir()
            # V1 uses timestamped run IDs. Phase 2 uses UUID hex IDs.
            # Preserve V1 and unknown markers conservatively, including malformed ones.
            for name in ("single-pending.json", "task-home.png", "task-home.json"):
                source = old / name
                if source.exists():
                    if source.resolve() != source or not source.is_file():
                        raise FlowError("旧版记录路径已重定向或无效")
                    if name == "single-pending.json":
                        try:
                            record = json.loads(source.read_bytes())
                        except ValueError:
                            record = None
                        if (isinstance(record, dict) and set(record) == {"run", "action"}
                                and record["action"] in ("collect", "request", "battle")
                                and isinstance(record["run"], str)
                                and re.fullmatch("[a-f0-9]{32}", record["run"])):
                            continue
                    shutil.copyfile(source, stage / name)
            for name in ("task-ui-cost", "exception-budget"):
                folder = old / name
                if folder.exists():
                    if folder.resolve() != folder or not folder.is_dir():
                        raise FlowError("旧版费用目录无效")
                    (stage / name).mkdir()
                    for entry in folder.iterdir():
                        if entry.resolve() != entry or not entry.is_file():
                            raise FlowError("旧版费用记录无效")
                        shutil.copyfile(entry, stage / name / entry.name)
            image, marker = stage / "task-home.png", stage / "task-home.json"
            if image.exists() or marker.exists():
                if (not image.exists() or not marker.exists()
                        or json.loads(marker.read_bytes()) != {"hud": sha256(image.read_bytes()).hexdigest()}):
                    raise FlowError("旧版主村参考不完整或校验失败")
            elif (old / "hybrid-acceptance-20261225" / "first.result.json").is_file():
                from .account_guard import reference_home
                from .device_reader import _check_home
                data = reference_home().read_bytes()
                _check_home(data, data)
                image.write_bytes(data)
                marker.write_text(json.dumps({"hud": sha256(data).hexdigest()}), encoding="utf8")
            stage.rename(target)
