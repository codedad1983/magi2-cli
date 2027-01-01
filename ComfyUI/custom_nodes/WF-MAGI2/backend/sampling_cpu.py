"""Scope a Windows hybrid-CPU preference to the thread feeding the sampling loop."""
from contextlib import contextmanager
import logging
import struct
import sys

log = logging.getLogger(__name__)


def _preferred(data):
    # Variable-length SYSTEM_CPU_SET_INFORMATION records. Leave reserved CPU
    # sets, non-hybrid machines and multi-group configurations to Windows.
    cores = {}
    pos = 0
    while pos < len(data):
        if len(data) - pos < 20:
            return None
        size, kind, _, group, cpu, _, _, _, grade, flags = struct.unpack_from("<IIIHBBBBBB", data, pos)
        if size < 20 or size > len(data) - pos or kind or group or cpu >= 64 or cpu in cores or flags & 2:
            return None
        cores[cpu] = grade
        pos += size
    if len(set(cores.values())) < 2:
        return None
    best = max(cores.values())
    return sum(1 << i for i in cores), sum(1 << i for i in cores if cores[i] == best)


def _enter():
    import ctypes as c
    from ctypes import wintypes as w

    if c.sizeof(c.c_void_p) != 8:
        return None
    api = c.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentThread.restype = api.GetCurrentProcess.restype = w.HANDLE
    thread, process = w.HANDLE(api.GetCurrentThread()), w.HANDLE(api.GetCurrentProcess())
    needed = w.DWORD()
    # Keep existing explicit CPU assignments and process restrictions intact.
    for query, handle in ((api.GetThreadSelectedCpuSets, thread), (api.GetProcessDefaultCpuSets, process)):
        if not query(handle, None, 0, c.byref(needed)) or needed.value:
            return None
    query = api.GetSystemCpuSetInformation
    query(None, 0, c.byref(needed), process, 0)
    if not 0 < needed.value <= 65536:
        return None
    data = c.create_string_buffer(needed.value)
    if not query(data, len(data), c.byref(needed), process, 0):
        return None
    masks = _preferred(data.raw[:needed.value])
    if not masks:
        return None
    full, fast = masks
    affinity = c.create_string_buffer(16)
    if not api.GetThreadGroupAffinity(thread, affinity) or struct.unpack_from("<QH", affinity.raw) != (full, 0):
        return None
    apply = api.SetThreadAffinityMask
    apply.argtypes = [w.HANDLE, c.c_size_t]
    apply.restype = c.c_size_t
    previous = apply(thread, fast)
    if not previous:
        return None

    def restore():
        # Do not overwrite an assignment made by the user during sampling.
        if not api.GetThreadGroupAffinity(thread, affinity):
            log.warning("MAGI-2 could not verify the sampling thread mask (Windows error %d)", c.get_last_error())
            return
        if struct.unpack_from("<QH", affinity.raw) != (fast, 0):
            return
        if not apply(thread, previous):
            log.warning("MAGI-2 could not restore sampling thread affinity (Windows error %d)", c.get_last_error())

    return fast, restore


@contextmanager
def sampler_cores(enabled):
    trial = None
    if enabled and sys.platform == "win32":
        try:
            trial = _enter()
        except (AttributeError, OSError, ValueError, struct.error):
            log.debug("MAGI-2 will use the existing Windows CPU assignment", exc_info=True)
    try:
        yield trial[0] if trial else 0
    finally:
        if trial:
            trial[1]()
