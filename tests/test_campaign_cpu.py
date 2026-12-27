"""Offline coverage of the optional, process-local campaign scheduling mode."""
import json
import struct

import pytest

from autococ import campaign_cpu as cpu, tool_campaign as campaign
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


@pytest.mark.parametrize("outcome", ["pass", "error", "stop"])
def test_command_scope_restores_cpu_and_ocr_on_every_exit(monkeypatch, capsys, outcome):
    calls = []
    monkeypatch.setattr(cpu, "_windows_affinity", lambda: (0x1FFF, 0xFFF, calls.append))

    def execute(*args, **kwargs):
        assert calls == [0xFFF] and inference_threads.get() == 6
        if outcome == "error":
            raise campaign.REFUSED("blocked")
        if outcome == "stop":
            raise KeyboardInterrupt()
        return {"passed": True}

    monkeypatch.setattr(campaign, "run", execute)
    code = campaign.main(["short-1", "--config", "offline", "--performance-cores"])
    assert calls == [0xFFF, 0x1FFF] and inference_threads.get() == 4
    if outcome == "pass":
        assert code == 0
        assert json.loads(capsys.readouterr().out) == dict(passed=True, performance_cores=True, ocr_threads=6)
    else:
        assert code == 2


def test_schedule_failure_precedes_any_run_and_default_does_not_probe(monkeypatch):
    def unsupported():
        raise cpu.Refused("unsupported")

    calls = []
    monkeypatch.setattr(cpu, "_windows_affinity", unsupported)
    monkeypatch.setattr(campaign, "run", lambda *a, **kw: calls.append(inference_threads.get()) or {})
    assert campaign.main(["short-1", "--config", "offline", "--performance-cores"]) == 2
    assert campaign.main(["readonly", "--config", "offline", "--performance-cores"]) == 2
    assert not calls
    assert campaign.main(["short-1", "--config", "offline"]) == 0
    assert calls == [4]
