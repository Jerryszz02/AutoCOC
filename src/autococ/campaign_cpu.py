"""Opt-in scheduling for one Windows battle campaign command."""
from contextlib import contextmanager
import ctypes
import struct
import sys

from .hybrid_acceptance import Refused
from .ocr import inference_threads

THREADS = 6


def _performance_mask(data, allowed):
    """Read SYSTEM_CPU_SET_INFORMATION records for one processor group."""
    cpus = {}
    offset = 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise Refused("CPU 信息不完整")
        size, kind = struct.unpack_from("<II", data, offset)
        if size < 8 or size > len(data) - offset:
            raise Refused("CPU 记录长度无效")
        if kind == 0:
            if size < 32:
                raise Refused("CPU 集信息不完整")
            group, logical, core, efficiency, flags = struct.unpack_from("<HBB2xBB", data, offset + 12)
            if group or logical >= 64 or logical in cpus:
                raise Refused("CPU 组或编号不受支持")
            cpus[logical] = core, efficiency, flags
        offset += size
    classes = {efficiency for _, efficiency, _ in cpus.values()}
    if len(classes) < 2:
        raise Refused("未检测到不同性能等级的 CPU")
    # Leave dynamic parking to Windows. Keep logical siblings eligible even
    # if parked now, but exclude allocated, real-time and unknown flags.
    chosen = {i: core for i, (core, efficiency, flags) in cpus.items()
              if allowed & (1 << i) and efficiency == max(classes) and not flags & ~1}
    if len(set(chosen.values())) < THREADS:
        raise Refused("可用高性能物理核心不足")
    return sum(1 << i for i in chosen)


def _windows_affinity():
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise Refused("高性能核心选项仅支持 64 位 Windows")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    process = ctypes.c_void_p(-1)  # Current process pseudo-handle.
    original, system = ctypes.c_size_t(), ctypes.c_size_t()
    if (api.GetActiveProcessorGroupCount() != 1
            or not api.GetProcessAffinityMask(process, ctypes.byref(original), ctypes.byref(system))):
        raise Refused("无法确认当前进程 CPU 范围")
    size = ctypes.c_uint32()
    query = api.GetSystemCpuSetInformation
    query(None, 0, ctypes.byref(size), process, 0)
    if not 32 <= size.value <= 1024 * 1024:
        raise Refused("无法读取 CPU 集长度")
    buf = ctypes.create_string_buffer(size.value)
    if not query(buf, len(buf), ctypes.byref(size), process, 0) or size.value > len(buf):
        raise Refused("无法读取 CPU 集信息")
    target = _performance_mask(buf.raw[:size.value], original.value & system.value)

    def apply(mask):
        if not api.SetProcessAffinityMask(process, ctypes.c_size_t(mask)):
            raise Refused("无法设置或恢复本次验收进程的 CPU 范围")

    return original.value, target, apply


@contextmanager
def performance_cores():
    original, target, apply = _windows_affinity()
    apply(target)
    try:
        token = inference_threads.set(THREADS)
        try:
            yield
        finally:
            inference_threads.reset(token)
    finally:
        apply(original)
