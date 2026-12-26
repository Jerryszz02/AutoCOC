"""Process-wide Windows/Unix advisory lock. OS releases it even after a crash."""
from contextlib import contextmanager
from pathlib import Path

from .errors import FlowError


@contextmanager
def run_lock():
    path = Path.home() / ".autococ" / "daily.lock"
    path.parent.mkdir(exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            import sys
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise FlowError("已有日常正在运行") from exc
        yield


@contextmanager
def live_guard(config, *, campaign=False):
    if config.runtime.dry_run:
        yield
        return
    with run_lock():
        from .preflight import storage
        if not campaign and (Path.home()/".autococ/tool-acceptance-20261226/active.lock").exists():
            raise FlowError("Active or interrupted acceptance campaign")
        if (Path.home()/".autococ/single-pending.json").exists():
            raise FlowError("Previous action unconfirmed. Review single-pending.json")
        storage(config.runtime.report_dir)
        yield
