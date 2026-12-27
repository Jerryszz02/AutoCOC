"""A second local volume for new battle images only. The campaign ledger never moves."""
import re
import shutil
import tempfile
from pathlib import Path

from .hybrid_acceptance import Refused
from .single_round import ROOT

RUN = r"\d{8}-\d{6}-\d{6}-[0-9a-f]{8}"
PROJECT = ROOT/"reports"/"tool-acceptance-20261226"


def _direct(folder):
    if not folder.is_dir() or folder.resolve() != folder:
        raise Refused("战斗截图目录不存在或被重定向")
    return folder


def preflight_frames():
    """Only the pre-created private reports directory is eligible."""
    folder = _direct(PROJECT)
    free = shutil.disk_usage(folder).free
    if free < 1024**3:
        raise Refused("战斗截图目录可用空间不足 1 GiB")
    with tempfile.TemporaryFile(dir=folder) as stream:
        stream.write(b"probe")
    return free


def reserve_frames(directory: Path):
    """Allocate a new run once, before connecting. Never copy or migrate prior evidence."""
    run = directory.name
    if (not re.fullmatch(RUN, run) or directory.resolve() != directory or (directory/"frames").exists()
            or (directory/"project-frames").exists()):
        raise Refused("战斗截图运行编号或目录冲突")
    directory.mkdir(parents=True, exist_ok=True)
    folder = _direct(PROJECT)/run
    folder.mkdir(exist_ok=False)
    _direct(folder)
    (folder/"frames").mkdir()
    with (directory/"project-frames").open("xb") as stream:
        stream.write(run.encode("ascii"))
    return frame_directory(directory, project=True)


def frame_directory(directory: Path, *, project=False):
    """The marker binds the run name, never an arbitrary external path."""
    marker = directory/"project-frames"
    regular = directory/"frames"
    if not project and not marker.exists() and not marker.is_symlink():
        return regular
    run = directory.name
    if (not re.fullmatch(RUN, run) or regular.exists() or regular.is_symlink()
            or not marker.is_file() or marker.resolve() != marker or marker.read_bytes() != run.encode("ascii")):
        raise Refused("战斗截图目录与原运行不符")
    return _direct(_direct(PROJECT)/run/"frames")


def verify_frames(directory: Path, events):
    """Recheck the run binding after capture, including a lost or replaced marker."""
    expected = frame_directory(directory)
    for event in events:
        if event["kind"] == "observation":
            path = Path(event["frame"])
            if path.parent != expected or path.resolve() != path or not path.is_file():
                raise Refused("战斗观测原图缺失或不在对应运行目录")
