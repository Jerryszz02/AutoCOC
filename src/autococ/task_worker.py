"""Keep native OCR initialization and long calls outside the Tk interpreter."""
from __future__ import annotations

from multiprocessing import get_context, parent_process
from threading import Lock, Thread

from .reporting import RunStats, TaskResult, summarize_run
from .task_runtime import TaskController


class _Progress:
    def __init__(self, sender, stop):
        self.lock = Lock()
        self.sender = sender
        self.stop = stop

    def put(self, event):
        try:
            with self.lock:
                self.sender.send(event)
        except (EOFError, OSError):
            # A closed window cannot authorize any more work.
            self.stop.set()


def _execute(job, started, stop, sender):
    parent = parent_process()

    def watch():
        parent.join()
        stop.set()

    if parent is not None:
        Thread(target=watch, name="AutoCOC-parent", daemon=True).start()
    with sender:
        runner = TaskController()
        runner.events = _Progress(sender, stop)
        runner.stop_event = stop
        runner.worker(job, started)


class WindowController(TaskController):
    """The existing desktop worker owns locks, budget, pending actions and release."""
    _signal = None

    def stop(self):
        super().stop()
        signal = self._signal
        if signal is not None:
            signal.set()

    def worker(self, job, started):
        if job.config.runtime.dry_run:
            return super().worker(job, started)
        self._supervise(job, started)

    def _supervise(self, job, started, target=_execute):
        finished = None
        try:
            ctx = get_context("spawn")
            stop = self._signal = ctx.Event()
            if self.stop_event.is_set():
                stop.set()
            receiver, sender = ctx.Pipe(duplex=False)
            with receiver, sender:
                process = ctx.Process(target=target, args=(job, started, stop, sender),
                                      name="AutoCOC-game", daemon=False)
                process.start()
                sender.close()
                try:
                    while True:
                        try:
                            event = receiver.recv()
                        except (EOFError, BrokenPipeError):
                            break
                        if event["kind"] == "finished":
                            finished = event
                        else:
                            self.events.put(event)
                finally:
                    if finished is None:
                        stop.set()
                        receiver.close()
                    process.join()
                    code = process.exitcode
                    process.close()
                if code != 0:
                    finished = None
        except Exception:
            # Do not serialize exception text, job settings or sensitive device state.
            finished = None
        finally:
            self._signal = None
        if finished is None:
            # Never replay after a crash or infer a result from the previous report.
            reason = "执行进程未正常结束，请复核本次报告和未决记录"
            stats = RunStats(profile="desktop", mode="live", stop_reason=reason,
                             provenance={"desktop": {"snapshot": job.snapshot}})
            stats.record_task(TaskResult("执行", "failed", reason))
            finished = dict(kind="finished", summary=summarize_run(stats), report=None)
        self.events.put(finished)
