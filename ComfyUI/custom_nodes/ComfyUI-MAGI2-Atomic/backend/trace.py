"""Per-execution spans and per-step counters. CUDA timing is deferred to the step boundary."""
import json
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from collections import defaultdict
from pathlib import Path

CURRENT = ContextVar('atomic_magi_trace', default=None)


def span(label):
    t = CURRENT.get()
    return t.span(label) if t and t.detail else nullcontext()


def run(label, fn, *args, **kwargs):
    t = CURRENT.get()
    if not t or not t.detail:
        return fn(*args, **kwargs)
    with t.span(label):
        return fn(*args, **kwargs)


def cpu_wait(future):
    t = CURRENT.get()
    if t is None or not t.detail:
        return future.result()
    start = time.perf_counter()
    try:
        return future.result()
    finally:
        t.wait += time.perf_counter()-start


def io_bytes():
    try:
        for line in Path('/proc/self/io').read_text().splitlines():
            if line.startswith('read_bytes:'):
                return int(line.split()[-1])
    except (OSError,ValueError):
        pass
    return None


class Trace:
    def __init__(self, path, detail_step, mode, bits):
        self.path, self.detail_step, self.mode, self.bits = path, detail_step, mode, bits
        self.detail = False
        self.steps = []
        self.pending = []
        self.wait = 0.
        self.resident = mode != 'Benchmark v1'
        self.radix = mode == 'Resident + radix-4'

    @contextmanager
    def span(self, name):
        import torch
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
            b.record()
            self.pending.append((name, a, b))

    def emit(self, obj):
        if self.path is not None:
            with self.path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(obj, allow_nan=False, ensure_ascii=False)+'\n')

    def begin(self, step):
        import torch
        from . import moe_blackwell as mk
        self.detail = self.detail_step==step
        self.wait = 0.
        self.pending.clear()
        self.start_counts = mk.stats.copy()
        self.io_start = io_bytes()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()

    def end(self, wrapper):
        import torch
        from . import moe_blackwell as mk
        torch.cuda.synchronize()
        wall = time.perf_counter()-self.started
        disk = io_bytes()
        counts = dict(mk.stats-self.start_counts)
        if counts.get('joint_heads')!=576 or any(counts.get(f'q{self.bits}_k{k}_calls')!=576 for k in (512,2048)):
            raise RuntimeError(f'Unexpected MoE dispatch for Q{self.bits}: {counts}')
        step = dict(step=wrapper._step_idx, wall_s=wall, peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
                    read_bytes=None if disk is None or self.io_start is None else disk-self.io_start,
                    direct_io=bool(wrapper.reader.has_direct_io),vram_layers=len(wrapper._layer_moe_vram),
                    ram_layers=len(wrapper._layer_moe_ram),counts=counts)
        if self.detail:
            spans = defaultdict(float)
            calls = defaultdict(int)
            for name,a,b in self.pending:
                spans[name]+=a.elapsed_time(b)
                calls[name]+=1
            step.update(cuda_ms=dict(spans),span_calls=dict(calls),cpu_future_wait_ms=self.wait*1000)
        self.pending.clear()
        self.detail=False
        self.steps.append(step)
        self.emit(step)
