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
