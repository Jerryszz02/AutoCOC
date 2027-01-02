"""Process-wide Windows/Unix advisory lock. OS releases it even after a crash."""
from contextlib import contextmanager
from pathlib import Path

from .runtime_paths import pending_path, state_dir
from .errors import FlowError


@contextmanager
def run_lock():
    with _lock_file(device_lock_path(), "已有日常正在运行"):
        yield


def device_lock_path():
    # Even older development builds must not drive MuMu at the same time.
    return Path.home() / ".autococ" / "daily.lock"


def plan_lock():
    # Writing next round's immutable plan is independent of the device lease.
    return _lock_file(state_dir() / "plans.lock", "其他窗口正在保存方案")


@contextmanager
def _lock_file(path, message):
    path.parent.mkdir(parents=True, exist_ok=True)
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
            raise FlowError(message) from exc
        yield


@contextmanager
def live_guard(config):
    if config.runtime.dry_run:
        yield
        return
    with run_lock():
        from .preflight import storage
        if pending_path().exists():
            raise FlowError("Previous action unconfirmed. Review single-pending.json")
        storage(config.runtime.report_dir)
        yield
