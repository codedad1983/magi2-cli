"""Keep MAGI-2's expert weights in page-locked RAM and copy them to the GPU before they are needed.

The experts are 218 GiB of the 227 GiB model. As many layers as fit stay in VRAM while sampling. For the others, a ring of GPU
slots always holds the next experts in execution order, so the copies overlap the computation (0.12 s per layer over PCIe 5.0
x16). Layers that do not fit in RAM either are read from disk ahead of time in every step. Everything else stays in VRAM."""
import errno
import logging
import mmap
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain, cycle
from pathlib import Path
from threading import Lock

import torch
from safetensors import safe_open

from ..backend import magi2 as m, stream as st, weights as w
from . import dense, kernels as kn
from .attention import attend

log = logging.getLogger(__name__)
GIB = 1 << 30
LAYER = 6 * GIB + 72 * (1 << 20)  # one layer's experts with their scales
DENSE = 8.6 * GIB                 # all other weights
BATCH = 128                       # experts per slot
SLOT = LAYER // 32
SLOTS, FEW = 32, 4                # slots of the ring: a whole layer, and the fewest that keep the copies ahead
PAGE, CHUNK = 4096, 1 << 26       # reads that skip the file cache need whole pages


def free_ram():
    """Bytes that can still be page-locked. File cache counts as free, because the kernel drops it on demand. Shared memory does not."""
    import psutil
    free = psutil.virtual_memory().available
    try:
        g = Path("/sys/fs/cgroup")
        stat = dict(x.split() for x in (g / "memory.stat").read_text().splitlines())
        free = min(free, int((g / "memory.max").read_text()) - int((g / "memory.current").read_text()) + int(stat["file"]) - int(stat["shmem"]))
    except (OSError, ValueError, KeyError):  # no limit, or not a cgroup v2 container
        pass
    return free


def plan(tokens, device, session=None, *, ram_gib=None, vram_gib=None):
    """Budgets for the experts. RAM beyond what VRAM leaves over keeps copies of the VRAM layers, so the next run starts at once."""
    kept = len(session.ram) * LAYER if session else 0
    ram = free_ram() + kept - 16 * GIB
    vram = w._cuda_headroom(torch.device(device)) - DENSE - (3.5 + tokens * .00014) * GIB  # working memory, measured
    slots = max(FEW, min(SLOTS, int(vram // SLOT)))
    count = lambda have, want: max(0, min(36, int(min(have, have if want is None else want * GIB) // LAYER)))
    n_ram, n_vram = count(ram, ram_gib), count(vram - slots * SLOT, vram_gib)
    if n_ram + n_vram < 36:
        n_ram = max(0, n_ram - Disk.BLOCKS)
        if n_ram + n_vram < 28:  # so many layers from disk set the pace, whatever the ring does
            slots, n_vram = FEW, count(vram - FEW * SLOT, vram_gib)
    if session is not None:
        session.slots = slots
    log.info("MAGI-2 experts: %d of 36 layers in VRAM, %d in RAM, %d read from disk in every step", n_vram, n_ram, max(0, 36 - n_ram - n_vram))
    return w.Swap(BATCH, 4096, True, True, n_ram * LAYER / GIB, n_vram * LAYER / GIB)


class Block:
    """One layer's four expert tensors, read straight from the checkpoint into one page-locked buffer."""
    direct = hasattr(os, "O_DIRECT")

    def __init__(self, specs):
        size = sum((start % PAGE + n + PAGE - 1) // PAGE * PAGE for start, n, _, _ in specs)
        self.buf = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        try:
            self.buf.madvise(mmap.MADV_HUGEPAGE)  # faster to fault in and to lock
        except (AttributeError, OSError):
            pass
        self.view = torch.frombuffer(self.buf, dtype=torch.uint8)
        self.locked = False

    def read(self, path, specs, cached=True):
        """specs: [(file offset, bytes, dtype, shape)] -> tensors in this buffer. With cached=False the reads skip the file cache."""
        jobs, out, at = [], [], 0
        for start, size, dtype, shape in specs:
            skip = start % PAGE  # keeps the file's alignment, so both kinds of reads fill the same places
            jobs += [(start - skip + o, at + o, min(CHUNK, skip + size - o)) for o in range(0, skip + size, CHUNK)]
            out.append(self.view[at + skip:at + skip + size].view(dtype).view(shape))
            at += (skip + size + PAGE - 1) // PAGE * PAGE
        if cached or not Block.direct or not self._read(path, jobs, os.O_DIRECT):
            self._read(path, jobs, 0)
        if not self.locked:
            err = torch.cuda.cudart().cudaHostRegister(self.view.data_ptr(), len(self.view), 0)
            if int(err):
                raise MemoryError(f"CUDA could not lock {len(self.view) / GIB:.1f} GiB of RAM (error {int(err)}). Lower the RAM limit.")
            self.locked = True
        return out

    def _read(self, path, jobs, flag):
        """False if this disk cannot skip the file cache."""
        fd, mem = None, memoryview(self.buf)

        def job(j):
            src, dst, n = j
            while n > 0:
                got = os.preadv(fd, [mem[dst:dst + ((n + PAGE - 1) // PAGE * PAGE if flag else n)]], src)
                if got <= 0:
                    raise OSError(f"{path} ended early")
                src, dst, n = src + got, dst + got, n - got
        try:
            fd = os.open(path, os.O_RDONLY | flag)
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(job, jobs))
        except OSError as e:
            if not flag or e.errno != errno.EINVAL:
                raise
            Block.direct = False
            return False
        finally:
            if fd is not None:
                os.close(fd)
            mem.release()
        return True

    def free(self):
        if self.locked:
            torch.cuda.cudart().cudaHostUnregister(self.view.data_ptr())
            self.locked = False
        self.view = None  # the mapping goes away with its last tensor


def bank_specs(path, i):
    s = os.stat(path)
    offsets = w._tensor_offsets(str(path), s.st_size, s.st_mtime_ns)
    out = []
    for name, dtype, shape in (("W_gate_up.weight", torch.int8, (4096, 4096, 256)), ("W_gate_up.weight_scale", torch.float32, (4096, 4096)),
                               ("W_down.weight", torch.int8, (4096, 512, 1024)), ("W_down.weight_scale", torch.float32, (4096, 512))):
        a, b = offsets[f"block.layers.{i}.mlp.moe_mlp.{name}"]
        out.append((a, b - a, dtype, shape))
    return out


def read_ahead(path, i):
    """Read everything but layer i's experts into the file cache with many threads. Page faults read it far slower."""
    s = os.stat(path)
    offsets = w._tensor_offsets(str(path), s.st_size, s.st_mtime_ns)
    size = 1 << 22
    spans = w._merge_ranges(v for k, v in offsets.items() if not k.startswith(f"block.layers.{i}.mlp.moe_mlp.W_"))
    fd = os.open(path, os.O_RDONLY)
    try:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda job: len(os.pread(fd, *job)), [(min(size, b - o), o) for a, b in spans for o in range(a, b, size)]))
    finally:
        os.close(fd)


class Session:
    """Expert weights that stay in RAM between runs. Keep one per loaded model and call release() to free the RAM."""

    def __init__(self):
        self._lock, self.key, self.ram, self.slots = Lock(), None, {}, SLOTS

    def retained_gib(self, device=None):
        return len(self.ram) * LAYER / GIB, 0

    def retained_budget(self, device=None):
        return None

    def load(self, path, i):
        """Layer i's tensors in page-locked RAM."""
        if i not in self.ram:
            specs = bank_specs(path, i)
            block = Block(specs)
            self.ram[i] = block, block.read(path, specs)
        return self.ram[i][1]

    def release(self):
        for block, parts in self.ram.values():
            parts.clear()
            block.free()
        self.ram.clear()
        self.key = None

    @contextmanager
    def open(self, root, swap, device, on_layer, interrupt, cfg, *, files):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("This MAGI-2 model is in use by another sampler")
        try:
            key = [(str(f), os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in files]
            if key != self.key:
                self.release()
                self.key = key
            model = Model(self, root, swap, device, on_layer, interrupt, cfg, files=files)
            try:
                yield model
            finally:
                model.close()
        finally:
            self._lock.release()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


class Ring:
    """GPU slots that always hold the next expert batches in execution order, across layers and across steps.

    The main thread queues everything. CUDA events order the copy stream and the compute stream."""

    def __init__(self, src, dev, slots):
        self.dev, self.src, self.copy = dev, src, torch.cuda.Stream(dev)
        self.order = [(l, b) for l in sorted(src) for b in range(4096 // BATCH)]
        self.n = min(slots, len(self.order))
        first = src[self.order[0][0]]
        with torch.cuda.stream(self.copy):  # memory of its own, see Model.stay
            self.slot = [[torch.empty((BATCH, *t.shape[1:]), dtype=t.dtype, device=dev) for t in first] for _ in range(self.n)]
        # The slots are recycled memory: queued work may still use its old contents, and the copy stream does not wait for that.
        torch.cuda.synchronize(dev)
        self.ready, self.head, self.tail = [None] * self.n, 0, 0
        for _ in range(self.n):
            self.fill(None)

    def fill(self, used):
        k = self.tail % self.n
        l, b = self.order[self.tail % len(self.order)]
        with torch.cuda.stream(self.copy):
            if used is not None:
                self.copy.wait_event(used)
            for d, s in zip(self.slot[k], self.src[l]):
                d.copy_(s[b * BATCH:(b + 1) * BATCH], non_blocking=True)
            self.ready[k] = self.copy.record_event()
        self.tail += 1

    def reader(self, layer):
        return RingReader(self, layer)


class RingReader:
    pool = None  # nothing to throttle: slots are reused in order through events

    def __init__(self, ring, layer):
        self.r, self.layer = ring, layer

    def batches(self, spans):
        r, main = self.r, torch.cuda.current_stream(self.r.dev)
        want = {lo // BATCH for lo, _ in spans}
        for b in range(4096 // BATCH):
            k = r.head % r.n
            if r.order[r.head % len(r.order)] != (self.layer, b):
                raise RuntimeError("The MAGI-2 weight ring lost its place")
            if b in want:
                main.wait_event(r.ready[k])
                yield r.slot[k][:2], r.slot[k][2:]
            r.head += 1
            r.fill(main.record_event())  # everything that reads this slot is queued before this point


class Disk:
    """Layers read ahead of time into page-locked buffers: `first` in the first step, `layers` again in every later one."""
    BLOCKS = 2

    def __init__(self, files, first, layers, dev):
        self.files, self.dev, self.todo = files, dev, chain(sorted(first), cycle(sorted(layers)))
        self.pool, self.jobs = ThreadPoolExecutor(1), deque()
        specs = [bank_specs(files[i + 1], i) for i in first]
        self.blocks = [Block(max(specs, key=lambda s: sum(x[0] % PAGE + x[1] for x in s))) for _ in range(self.BLOCKS if layers else 1)]
        for b in self.blocks:
            self._fill(b, None)

    def _fill(self, block, used):
        i = next(self.todo, None)
        if i is None:
            return

        def job():
            if used is not None:
                used.synchronize()
            return block.read(self.files[i + 1], bank_specs(self.files[i + 1], i), cached=False)
        self.jobs.append((i, block, self.pool.submit(job)))

    def reader(self, layer):
        i, block, job = self.jobs.popleft()
        if i != layer:
            raise RuntimeError("The MAGI-2 disk reader lost its place")
        return Direct(job.result(), self.dev, lambda: self._fill(block, torch.cuda.current_stream(self.dev).record_event()))

    def close(self):
        for _, _, job in self.jobs:
            job.cancel()
        self.pool.shutdown(wait=True)
        for b in self.blocks:
            b.free()


class Direct:
    """Batches straight from tensors in VRAM or page-locked RAM."""
    pool = None

    def __init__(self, parts, dev, done=lambda: None):
        self.parts, self.dev, self.done = parts, dev, done

    def batches(self, spans):
        for lo, hi in spans:
            p = [t[lo:hi].to(self.dev, non_blocking=True) for t in self.parts]
            yield p[:2], p[2:]
        self.done()


class Model(st.StreamingTransformer):
    def __init__(self, session, root, swap, device, on_layer, interrupt, cfg, *, files):
        super().__init__(root, replace(swap, ram_cache_gb=0, vram_cache_gb=0, experts_per_batch=BATCH), device, on_layer, interrupt, cfg, files=files)
        self.session, self.layers, self.ring, self.disk, self.pending = session, {}, None, None, {}
        self.eng = kn.Fused(mode="int8", predecode=True, half=True, rows=65536, fused_route=True)
        self.dense = dense.Glue(keep16=("split",))
        self.dense.st = st
        self.core = attend(m.attention_with_sinks)
        n_ram, n_vram = (round(x * GIB / LAYER) for x in (swap.ram_cache_gb, swap.vram_cache_gb))
        moe = [i for i in range(self.cfg.num_layers) if self._is_moe(i)]
        spread = lambda n, of: {of[int((j + .5) * len(of) / n)] for j in range(n)} if n else set()
        self.in_vram = spread(min(n_vram, len(moe)), moe)
        rest = [i for i in moe if i not in self.in_vram]
        self.streamed = spread(min(n_ram, len(rest)), rest)  # copied to the GPU in every step
        self.in_ram = self.streamed | spread(min(n_ram - len(self.streamed), len(self.in_vram)), sorted(self.in_vram))
        self.on_disk = [i for i in rest if i not in self.streamed]
        for i in [i for i in session.ram if i not in self.in_ram]:  # a smaller limit than last time
            block, parts = session.ram.pop(i)
            parts.clear()
            block.free()
        # PyTorch keeps a memory pool per stream. What stays on the GPU is allocated under this one: loaded between the working
        # buffers, it would leave gaps of several GiB. All work still runs on the default stream.
        self.stay = torch.cuda.Stream(device)
        self.loader = ThreadPoolExecutor(1)
        for i in sorted(self.in_ram - set(session.ram)):
            self.pending[i] = self.loader.submit(session.load, files[i + 1], i)
        if not self.streamed & set(self.pending):
            self._arm()
        once = self.in_vram - self.in_ram
        if once or self.on_disk:
            self.disk = Disk(files, [*once, *self.on_disk], self.on_disk, self._device)
        # The other weights are loaded a few layers ahead of the first step.
        self.ahead = ThreadPoolExecutor(1)
        self.small = {i: self.ahead.submit(self._load_small, i, f) for i, f in enumerate(files[1:])}

    def _is_moe(self, i):
        s = os.stat(self.files[i + 1])
        return f"block.layers.{i}.mlp.moe_mlp.W_down.weight" in w._tensor_offsets(str(self.files[i + 1]), s.st_size, s.st_mtime_ns)

    def _arm(self):
        if self.streamed:
            self.ring = Ring({i: self.session.ram[i][1] for i in self.streamed}, self._device, self.session.slots)

    def close(self):
        for f in (*self.pending.values(), *self.small.values()):
            f.cancel()
        self.loader.shutdown(wait=True)
        self.ahead.shutdown(wait=True)
        self.small.clear()
        torch.cuda.synchronize(self._device)
        if self.disk is not None:
            self.disk.close()
        self.layers.clear()
        self.ring = None
        self.eng = self.dense = None
        super().close()
        torch.cuda.empty_cache()

    def _load_small(self, i, path):
        """Layer i on the GPU, without its experts. All copies are queued on the default stream, like the computation."""
        read_ahead(path, i)
        with safe_open(path, framework="pt", device="cpu") as f:
            with torch.device("meta"):
                layer = m.TransformerLayer(self.cfg, i)
            st._load(f, layer, f"block.layers.{i}.", "cpu", None, source=path)
        for branch in (layer.mhc_attn, layer.mhc_mlp):
            branch.parts = self._keep(dense.split_head(branch.proj))
            del branch.proj.weight
        for t in chain(layer.parameters(), layer.buffers()):
            t.data, = self._keep([t.data])
        for mod in layer.modules():
            if isinstance(mod, st.Projector):
                mod.matrix.parts = self._keep(mod.matrix.parts)
        return layer

    def _load_layer(self, i, path):
        layer = self.small.pop(i).result()
        if i in self.in_ram:
            job = self.pending.pop(i, None)
            parts = job.result() if job else self.session.ram[i][1]
            self._put(layer, self._keep(parts) if i in self.in_vram else parts)
        elif i in self.in_vram:
            reader = self.disk.reader(i)
            self._put(layer, self._keep(reader.parts))
            reader.done()
        self.layers[i] = layer
        return layer

    def _keep(self, parts):
        with torch.cuda.stream(self.stay):
            new = [torch.empty_like(p, device=self._device) for p in parts]
        return [d.copy_(p, non_blocking=True) for d, p in zip(new, parts)]

    @staticmethod
    def _put(layer, parts):
        moe = layer.mlp.moe_mlp
        moe.source_W_gate_up.parts, moe.source_W_down.parts = parts[:2], parts[2:]

    def _run_layers(self, hidden, rope, ctx):
        with torch.cuda.stream(self.stay):
            self.eng.reserve(self._device, len(hidden), BATCH)
        for i, path in enumerate(self.files[1:]):
            layer = self.layers.get(i) or self._load_layer(i, path)
            s = hidden.view(len(hidden), layer.n, -1)
            for attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
                self.interrupt()
                post, res, x = self.dense.branch_inputs(branch, s, ctx.sizes)
                out = self.dense.attention(layer.attention, x, rope, ctx, self.options, self.core) if attn else self._mlp(i, layer.mlp, x, ctx)
                del x
                if not st.fast_mhc_post(s, out, post, res):
                    raise RuntimeError("MAGI-2 needs Triton for its residual kernel")
                del out, res, post
            self.on_layer()
        if self.ring is None:
            self._arm()

    def _mlp(self, i, module, x, ctx):
        def routed(moe, job):
            if i in self.on_disk:
                reader = self.disk.reader(i)
            elif i in self.streamed and self.ring is not None:
                reader = self.ring.reader(i)
            else:
                reader = Direct([*moe.source_W_gate_up.parts, *moe.source_W_down.parts], x.device)
            return kn.finish(self.eng, moe, self.options, self.interrupt, reader, job, x.new_empty(len(x), moe.num_heads, moe.d_head))
        return self.dense.mlp(self.eng, routed, module, x, ctx)
