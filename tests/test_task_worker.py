"""Real Windows spawn, synthetic device boundary, no game or external calls."""
from multiprocessing import active_children
import os
from queue import Empty
from threading import Thread
import time

import pytest

from autococ.task_worker import WindowController
from test_task_ui import tk_host, window


def _pause(job, started, stop, sender):
    with sender:
        sender.send(dict(kind="startup", text=str(os.getpid())))
        assert stop.wait(12)
        sender.send(dict(kind="finished", summary="stopped", report=None))


def _lost(job, started, stop, sender):
    sender.send(dict(kind="startup", text=str(os.getpid())))
    sender.close()


@pytest.mark.parametrize("early", [False, True])
def test_signal_reaches_spawned_worker_before_and_after_start(window, early):
    job = window.snapshot()
    controller = WindowController()
    if early:
        controller.stop()
    controller.thread = Thread(target=controller._supervise, args=(job, time.monotonic(), _pause))
    controller.thread.start()
    ready = controller.events.get(timeout=20)
    pid = int(ready["text"])
    assert pid != os.getpid()
    controller.stop()
    controller.thread.join(10)
    assert not controller.running
    assert controller.events.get_nowait()["summary"] == "stopped"
    assert pid not in [p.pid for p in active_children()]


def test_worker_loss_never_replays_or_invents_a_result(window):
    controller = WindowController()
    controller._supervise(window.snapshot(), time.monotonic(), _lost)
    assert controller.events.get_nowait()["kind"] == "startup"
    end = controller.events.get_nowait()
    assert end["kind"] == "finished" and end["report"] is None
    assert end["summary"]["failures"] == 1 and "复核" in end["summary"]["stop_reason"]
    with pytest.raises(Empty):
        controller.events.get_nowait()


def test_child_runs_frozen_plan_and_relays_report(window):
    controller = WindowController()
    job = window.snapshot(live=False)
    controller._supervise(job, time.monotonic())
    result = None
    while not controller.events.empty():
        result = controller.events.get_nowait()
    assert result["kind"] == "finished" and result["report"].is_file()
    assert result["summary"]["provenance"]["desktop"]["snapshot"] == job.snapshot
    assert result["summary"]["mode"] == "dry-run"
