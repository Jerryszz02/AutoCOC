"""Offline coverage of the optional, process-local campaign scheduling mode."""
import struct

import pytest

from autococ import campaign_cpu as cpu
from autococ.ocr import inference_threads


def row(index, core, efficiency=1, flags=0, group=0):
    return struct.pack("<IIIHBB2xBB12x", 32, 0, 100 + index, group, index, core, efficiency, flags)


FAST = b"".join(row(i, i // 2, flags=i % 2) for i in range(12))
SLOW = row(12, 6, 0)


def test_mask_respects_existing_limits_and_capacity():
    assert cpu._performance_mask(FAST + SLOW, 0x1FFF) == 0xFFF
    assert cpu._performance_mask(FAST + SLOW, 0x1FFD) == 0xFFD
    with pytest.raises(cpu.Refused):
        cpu._performance_mask(FAST + SLOW, 0x1FFC)


@pytest.mark.parametrize("flags", [2, 4, 8, 16, 255])
def test_reserved_or_unknown_cpu_flags_excluded(flags):
    assert cpu._performance_mask(FAST + SLOW + row(13, 7, flags=flags), 0x3FFF) == 0xFFF


@pytest.mark.parametrize("records", [
    b"", FAST, FAST + SLOW[:-1], FAST + SLOW + SLOW, FAST + SLOW + b"x",
    FAST + row(12, 6, 0, group=1), FAST + row(64, 6, 0),
    struct.pack("<II", 0, 0), struct.pack("<II", 8, 0),
])
def test_unverified_topology_is_rejected(records):
    with pytest.raises(cpu.Refused):
        cpu._performance_mask(records, 0xFFFF)


@pytest.mark.parametrize("error", [None, cpu.Refused, KeyboardInterrupt])
def test_worker_restores_cpu_and_ocr_on_every_exit(monkeypatch, error):
    calls = []
    original = inference_threads.get()
    monkeypatch.setattr(cpu, "_windows_affinity", lambda: (0x1FFF, 0xFFF, calls.append))

    def run():
        with cpu.performance_cores():
            assert calls == [0xFFF] and inference_threads.get() == 6
            if error:
                raise error()

    if error:
        with pytest.raises(error):
            run()
    else:
        run()
    assert calls == [0xFFF, 0x1FFF] and inference_threads.get() == original


def test_schedule_failure_precedes_any_run(monkeypatch):
    def unsupported():
        raise cpu.Refused("unsupported")

    monkeypatch.setattr(cpu, "_windows_affinity", unsupported)
    with pytest.raises(cpu.Refused), cpu.performance_cores():
        pytest.fail("unsupported scope must never start")
