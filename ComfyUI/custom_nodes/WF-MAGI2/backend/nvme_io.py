"""Bounded read-only staging for packed MAGI-2 ConvRot, W4A8 and NVFP4 experts on Windows."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple
import logging
import os
import sys

import psutil
import torch

from .weights import AUX, _MIN_CACHE_BYTES, _tensor_offsets, _cuda_headroom

log = logging.getLogger(__name__)
ALIGN = 4096
GIB = 1024 ** 3
_ZERO = memoryview(bytes(1024 ** 2))


def _round_up(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _open_reader(path):
    """Use a unique synchronous handle per worker. The checkpoint is always read-only."""
    import ctypes as c
    from ctypes import wintypes as wt
    import msvcrt

    dll = c.WinDLL("kernel32", use_last_error=True)
    openfile = dll.CreateFileW
    openfile.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, c.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
    openfile.restype = wt.HANDLE
    # GENERIC_READ, share read/write/delete, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING
    handle = openfile(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except Exception:
        dll.CloseHandle(wt.HANDLE(handle))
        raise
    return os.fdopen(fd, "rb", buffering=0)


# The group width must divide the 256 experts in a head. The planner and both
# reader guards use the same limit so a larger VRAM budget cannot disable I/O.
MAX_DIRECT_BATCH = 32
DIRECT_FORMATS = ("convrot_w4a4", "asym_w4a8_int8", "nvfp4")


def direct_batch_limit(limit):
    return 1 << (min(limit, MAX_DIRECT_BATCH).bit_length() - 1)


class _Part(NamedTuple):
    # Dataset storage may start at a different sector displacement per tensor.
    source: int | None
    stride: int
    offset: int
    padding: int
    shared: bool = False


def _layout(path, layer, groups, batch):
    """Read the packed weights and any FP8 scale tiles into a single upload."""
    st = path.stat()
    offsets = _tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
    if not offsets or len(groups) != 2 or len(groups[0]) not in (2, 3, 4):
        return
    nvfp4, w4a8 = len(groups[0]) == 3, len(groups[0]) == 4
    weight_dtype = torch.uint8 if nvfp4 else torch.int8
    if groups[0][0].ndim != 3:
        return
    rows = len(groups[0][0])
    keys = [f"block.layers.{layer}.mlp.moe_mlp.W_{name}." for name in ("gate_up", "down")]
    for parts in groups:
        if len(parts) != len(groups[0]) or any(not t.is_contiguous() for t in parts):
            return
        weight = parts[0]
        if weight.ndim != 3 or weight.dtype != weight_dtype or not rows or len(weight) != rows:
            return
        if nvfp4 or w4a8:
            rel, scale = parts[1:3]
            if (rel.dtype != torch.float8_e4m3fn or weight.shape[-1] % 8
                    or rel.shape != (*weight.shape[:-1], weight.shape[-1] // 8)):
                return
            # Preserve the tiled order consumed by unpack(). Scale 2 is one
            # FP32 value per expert, not a shared codebook or a channel scale.
            if nvfp4 and (weight.shape[-2] % 128 or weight.shape[-1] % 32):
                return
            if w4a8 and (parts[3].dtype != torch.float32 or parts[3].shape != (16,)):
                return
        else:
            scale = parts[1]
        scale_shape = (rows,) if nvfp4 else weight.shape[:-1]
        if scale.dtype != torch.float32 or scale.shape != scale_shape:
            return

    # Direct ranges start on sector boundaries in the host slab. Preserve the
    # displacement for each individual bank, including non-aligned W4A8 files.
    fields = ("weight",)
    if nvfp4 or w4a8:
        fields += ("weight_scale" if nvfp4 else "weight_s_rel",)
    pads = {offsets[k + field][0] % ALIGN for field in fields for k in keys}
    prefix = pads.pop() if len(pads) == 1 else 0
    cursor = 0
    entries = []
    for part, field in enumerate(fields):
        for key, bank in zip(keys, groups):
            t = bank[part]
            base, end = offsets[key + field]
            stride = t.nbytes // rows
            if end - base != t.nbytes or not 0 < stride <= len(_ZERO) or stride % ALIGN:
                return
            pad = base % ALIGN
            entries.append(_Part(base - pad, stride, cursor + pad - prefix, pad))
            cursor += _round_up(pad + stride * batch)
    # FP32 scales are per expert. Only the W4A8 codebook is shared.
    # Keep these on 4-byte GPU offsets.
    for part in range(len(fields), len(groups[0])):
        for bank in groups:
            t = bank[part]
            shared = part == 3
            stride = t.nbytes if shared else t.nbytes // rows
            entries.append(_Part(None, stride, cursor, 0, shared))
            cursor += stride if shared else batch * stride
    return (str(path), st.st_size, st.st_mtime_ns), prefix, cursor, entries


def _fill(file, data, plan, groups, lo, routes, ready):
    if ready is not None:
        ready.synchronize()
    _, prefix, _, entries = plan
    count = len(routes)
    runs = []
    i = 0
    while i < count:
        if not routes[i]:
            i += 1
            continue
        j = i + 1
        while j < count and routes[j]:
            j += 1
        runs.append((i, j))
        i = j
    read_bytes = requests = 0
    for i, entry in enumerate(entries):
        pos = prefix + entry.offset
        if entry.source is None:
            tensor = groups[i % 2][i // 2]
            part = tensor if entry.shared else tensor[lo:lo+count]
            data[pos:pos + part.nbytes] = memoryview(part.numpy()).cast("B")
            continue
        stride = entry.stride
        requests += len(runs)
        for start, end in runs:
            offset = pos - entry.padding + start * stride
            needed = entry.padding + (end - start) * stride
            length = _round_up(needed)
            file.seek(entry.source + (lo + start) * stride)
            got = file.readinto(data[offset:offset + length])
            # The final aligned read can extend past an unpadded EOF.
            if not got or got < needed:
                raise OSError("Short NVMe expert read")
            read_bytes += got
        # Neighbouring sector reads can overlap inactive rows.
        for index, active in enumerate(routes):
            if not active:
                offset = pos + index * stride
                data[offset:offset + stride] = _ZERO[:stride]
    return read_bytes, requests


def _views(payload, entries, groups, count):
    result = []
    for i, parts in enumerate(groups):
        group = []
        for j, t in enumerate(parts):
            entry = entries[i + 2 * j]
            n = entry.stride if entry.shared else count * entry.stride
            shape = t.shape if entry.shared else (count, *t.shape[1:])
            group.append(payload[entry.offset:entry.offset + n].view(t.dtype).view(shape))
        result.append(group)
    return tuple(result)


def _common_bytes(layer_files):
    """Count large non-routed GroupedLinear matrices in the selected shards."""
    total = 0
    for item in layer_files:
        path = Path(item)
        stat = path.stat()
        entries = _tensor_offsets(str(path), stat.st_size, stat.st_mtime_ns)
        if entries is None:
            # No direct layout available. Prefer the common-matrix cache.
            return float("inf")
        for key, (a, b) in entries.items():
            if b - a < _MIN_CACHE_BYTES:
                continue
            if (".attention.linear_qkv." in key or ".attention.linear_proj." in key
                    or (".mlp." in key and ".moe_mlp." not in key)):
                total += b - a
    return total + (64 * 1024**2 if total else 0)


class ExpertStream:
    """Keep high-traffic packed expert groups from step one in VRAM, then RAM.

    Routing remains exact. Cold groups are loaded as needed with aligned direct reads.
    All tiers are scoped to one sampling call. No cross-prompt routing assumptions.
    """

    def __init__(self, mode, layers):
        self.mode, self.layers = mode, tuple(layers)
        self.hot = {}
        self.gpu_hot = {}
        self.heat = {}
        self.moves = self.h2d = self.requests = self.d2h = self.extra = 0
        self.total_direct_bytes = self.total_h2d_bytes = 0
        self.total_gpu_hits = self.total_host_hits = 0
        self.scratch_stop = False
        self.workspace = {}
        self.staging = []
        self.gpu_limit = self.gpu_used = self.gpu_hits = self.gpu_saved = 0
        self.gpu_stop = False
        self.format = ""
        self._probed = None
        self.gpu_peak = self.host_peak = 0
        self.gpu_guard = self.next_check = 0
        self.available_vram = 0.0
        self.trims = 0
        self.cache = None
        self.buffers = []
        self.limit = self.used = self.hits = self.cold = self.saved = self.skipped = 0
        self.enabled = sys.platform == "win32" and mode != "standard"

    def check_format(self, probe):
        # Validate before planning, so other layouts keep their standard budgets.
        if self.enabled and probe is not None and probe != self._probed:
            import json
            from safetensors import safe_open
            try:
                with safe_open(probe, framework="pt", device="cpu") as f:
                    for name in ("down", "gate_up"):
                        meta = f"block.layers.{self.layers[0]}.mlp.moe_mlp.W_{name}.comfy_quant"
                        if meta not in f.keys():
                            self.disable("missing expert quantization metadata")
                            break
                        info = json.loads(bytes(f.get_tensor(meta).tolist()))
                        fmt = info["format"]
                        if (fmt not in DIRECT_FORMATS or (self.format and self.format != fmt)
                                or (fmt == "asym_w4a8_int8" and info.get("group_size", 16) != 16)):
                            self.disable("requires matching INT4-ConvRot, NVFP4 or W4A8 (group 16) experts")
                            break
                        self.format = fmt
                self._probed = probe
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                self.disable(exc)

    def reserve(self, ram, prefetch, device, *, batch=8, experts=256, probe=None):
        if self.enabled and (not prefetch or torch.device(device).type != "cuda"
                             or not 1 <= batch <= MAX_DIRECT_BATCH or experts % batch):
            self.disable(f"requires CUDA prefetch with a batch <={MAX_DIRECT_BATCH} that divides the expert count")
        self.check_format(probe)
        if not self.enabled:
            return ram
        if self.mode in ("nvme_hot", "nvme_dynamic"):
            self.limit = int(max(0, min(ram * .8, ram - .5)) * GIB)
        log.info("MAGI-2 MoE reader: %s | %s | %d experts/batch", self.mode, self.format, batch)
        return ram - self.limit / GIB

    def bind_cache(self, cache, layer_files=()):
        if cache is not None:
            cache.vram_guard = self.gpu_guard
        if self.enabled and cache is not None:
            self.cache = cache
            cache.stream_banks = True
            if self.mode == "nvme_dynamic":
                # Protect the common matrices of this checkpoint across both tiers.
                # Remaining VRAM already excludes live usage and the clip's working set.
                ram = cache.remaining + self.limit
                vram = cache.vram_remaining
                reserve = _common_bytes(layer_files)
                spill = max(0, ram + vram - reserve)
                self.gpu_limit = min(vram, max(spill // 2, spill - ram))
                self.limit = min(ram, spill - self.gpu_limit)
                cache.remaining = ram - self.limit
            elif self.mode == "nvme_hot":
                self.gpu_limit = min(2 * GIB, cache.vram_remaining)
            cache.vram_remaining -= self.gpu_limit
            log.info("MAGI-2 budgets for packed experts: %.2f GiB VRAM / %.2f GiB RAM",
                     self.gpu_limit / GIB, self.limit / GIB)

    def close(self):
        if self.cache is not None:
            self.cache.stream_banks = False
            self.cache.remaining += self.limit
            self.cache.vram_remaining += self.gpu_limit
            self.cache = None
        self.hot.clear()
        self.heat.clear()
        self.gpu_hot.clear()
        self.staging.clear()
        self.workspace.clear()
        self.gpu_used = 0
        self.buffers.clear()
        self.used = 0

    def report(self):
        self.total_direct_bytes += self.cold
        self.total_h2d_bytes += self.h2d
        self.total_gpu_hits += self.gpu_hits
        self.total_host_hits += self.hits
        if self.enabled:
            log.info("MAGI-2 MoE %s: VRAM %.2f GiB / %d hits / %.2f GB reused, "
                     "RAM %.2f GiB / %d hits / %.2f GB reused, %.2f GB skipped, "
                     "%.2f GB direct reads, %d pool trims",
                     self.mode, self.gpu_used / GIB, self.gpu_hits, self.gpu_saved / 1e9,
                     self.used / GIB, self.hits, self.saved / 1e9, self.skipped / 1e9,
                     self.cold / 1e9, self.trims)
            log.info("MAGI-2 transfers: %d read requests, %.3f GB H2D, %.3f GB D2H, "
                     "%d replacements, %.3f GB extra weights for complete groups",
                     self.requests, self.h2d / 1e9, self.d2h / 1e9, self.moves, self.extra / 1e9)
        self.gpu_hits = self.gpu_saved = self.trims = 0
        self.hits = self.cold = self.saved = self.skipped = 0
        self.moves = self.h2d = self.requests = self.d2h = self.extra = 0

    def _select(self, stats, layer, spans, counts, payload_size, n, heads, file_id):
        """Plan next-step residents per layer (or head for the small-memory path).

        One group can change per tier in a pass. A spare slot lets the old resident
        finish its current use before retirement. No new insertions in the last step.
        """
        dynamic = self.mode == "nvme_dynamic"
        if ((stats.step and not dynamic) or stats.step + 1 >= stats.steps
                or (not self.limit and not self.gpu_limit)):
            return set(), set(), {}, {}
        group, groups = self.layers.index(layer), len(self.layers)
        first_head, last_head = min(counts) // n, max(counts) // n
        by_head = first_head == last_head
        if by_head:
            group, groups = group * heads + first_head, groups * heads
        width = spans[0][1] - spans[0][0]

        def residents(cache):
            return {key[2]: key for key in cache
                    if key[0] == file_id and key[1] == layer and key[3] - key[2] == width
                    and (not by_head or key[2] // n == first_head)}

        # Most of the value comes from avoiding a full group read. More tokens
        # raise confidence in future reuse but do not multiply the bytes saved.
        centers = sum(counts.values()) / max(1, len(spans))
        score = {}
        for lo, hi in spans:
            hits, traffic = 0, 0
            for k in range(lo, hi):
                hits += bool(counts[k])
                traffic += counts[k]
            now = .75 * hits / width + .25 * min(1., traffic / max(1, 2 * centers))
            if dynamic:
                key = (file_id, layer, lo, hi)
                now = .65 * now + .35 * self.heat.get(key, now)
                self.heat[key] = now
            score[lo] = now
        ranked = sorted(score, key=score.get, reverse=True)

        def slots(budget):
            total = budget // payload_size
            if dynamic and total > 1:
                total -= 1
            return (group + 1) * total // groups - group * total // groups

        old_gpu, old_cpu = residents(self.gpu_hot), residents(self.hot)
        if not stats.step:
            ng = 0 if self.gpu_stop else slots(self.gpu_limit)
            nc = slots(self.limit)
            return set(ranked[:ng]), set(ranked[ng:ng + nc]), {}, {}

        def change(old, budget, used, exclude):
            available = slots(budget)
            if not available or used + payload_size > budget:
                return set(), {}
            candidate = next((x for x in ranked if x not in old and x not in exclude), None)
            if candidate is None:
                return set(), {}
            keep = set(old).difference(exclude)
            if len(keep) < available:
                return {candidate}, {}
            last = min(keep, key=lambda x: (score.get(x, 0.), x))
            if score[candidate] <= score.get(last, 0.) + .055:
                return set(), {}
            return {candidate}, {candidate: old[last]}

        promote, retire_gpu = (set(), {}) if self.gpu_stop else change(
            old_gpu, self.gpu_limit, self.gpu_used, set())
        # When promoting from RAM, free that host slot once the upload completes.
        gpu_next = (set(old_gpu) - {k[2] for k in retire_gpu.values()}) | promote
        warm, retire_cpu = change(old_cpu, self.limit, self.used, gpu_next)
        for lo in promote.intersection(old_cpu):
            retire_cpu[lo] = old_cpu[lo]
        return promote, warm, retire_gpu, retire_cpu

    def _retire(self, plan, file_id, layer, width):
        promote, warm, retire_gpu, retire_cpu = plan
        for lo, key in retire_gpu.items():
            if (file_id, layer, lo, lo + width) in self.gpu_hot and key in self.gpu_hot:
                self.gpu_used -= self.gpu_hot.pop(key).nbytes
                self.moves += 1
        for lo, key in retire_cpu.items():
            target = self.gpu_hot if lo in promote else self.hot
            if (file_id, layer, lo, lo + width) in target and key in self.hot:
                self.used -= len(self.hot.pop(key))
                self.moves += 1


    def shed_gpu(self):
        """Give up optional residents before retrying an allocation."""
        self.gpu_stop = True
        self.gpu_hot.clear()
        self.gpu_used = 0
        torch.cuda.empty_cache()
        log.warning("MAGI-2 released expert VRAM residents under memory pressure")

    def _pressure(self, device):
        # With cudaMallocAsync, many differently sized temporaries can fill the
        # driver pool even when the working set is small. Trim only under pressure.
        if torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) < 3 * GIB:
            return
        free, total = torch.cuda.mem_get_info(device)
        if free < min(2 * GIB, total // 6):
            torch.cuda.empty_cache()
            self.trims += 1

    def _allocate(self, n, size):
        if len(self.buffers) >= n and self.buffers[0].numel() == size:
            return
        buffers = []
        for _ in range(n):
            raw = torch.empty(size + ALIGN, device="cpu", dtype=torch.uint8, pin_memory=True)
            pad = (-raw.data_ptr()) % ALIGN
            buffers.append(raw[pad:pad + size])
        self.buffers = buffers

    def run(self, reader, spans, stats):
        layer = reader.layer_index
        batch = spans[0][1] - spans[0][0]
        groups = (reader.gate.parts, reader.down.parts)
        if (not self.enabled or reader.pool is None or not (1 <= batch <= MAX_DIRECT_BATCH)
                or any(hi - lo != batch for lo, hi in spans)
                or reader.gate.fmt not in DIRECT_FORMATS or reader.gate.fmt != reader.down.fmt
                or (self.format and reader.gate.fmt != self.format)
                or any(len(bank) != 1 + len(AUX[reader.gate.fmt]) for bank in groups)
                or any(t.device.type != "cpu" for parts in groups for t in parts)):
            if self.enabled:
                self.disable("incompatible expert format, batch shape or device")
            return None
        try:
            plan = _layout(Path(reader.layer_path), layer, groups, batch)
            if plan is None:
                self.disable("incompatible checkpoint layout")
                return None
            file_id, prefix, total, entries = plan
            block = prefix + total
            wide = (batch == 32 and stats.expand_cache and self.mode == "nvme_dynamic"
                    and psutil.virtual_memory().available > 7 * GIB)
            cap = (256 if wide else 128) * 1024**2
            depth = min(5 if wide else 6, len(spans), max(1, cap // block))
            self._allocate(depth, block)
            n = len(stats.current[layer, 0])
            counts = {k: stats.current[layer, k // n][k % n] for lo, hi in spans for k in range(lo, hi)}
            size = sum(e.stride for e in entries if e.source is not None)
            winners = self._select(stats, layer, spans, counts, total, n, len(groups[0][0]) // n, file_id)
        except (OSError, KeyError, ValueError, RuntimeError, MemoryError) as exc:
            self.disable(exc)
            return None
        return self._iterate(reader, spans, depth, winners, plan, groups, counts, size)

    def disable(self, problem):
        log.warning("MAGI-2 NVMe fallback to standard reader: %s", problem)
        self.enabled = False
        self.close()

    def _gpu_slot_fits(self, device, total):
        if self.gpu_stop or self.gpu_used + total > self.gpu_limit:
            return False
        # Bounded rechecks during cache growth, never on every expert inference.
        # Tighten the limit if another application took VRAM after planning.
        if self.gpu_guard and self.gpu_used >= self.next_check:
            spare = max(0, _cuda_headroom(device) - self.gpu_guard)
            if spare < total:
                self.gpu_stop = True
                log.info("MAGI-2 paused new VRAM expert residents at %.2f GiB (working margin)", self.gpu_used / GIB)
                return False
            self.next_check = self.gpu_used + max(total, min(256 * 1024**2, spare // 2))
        return True

    def _host_slot_fits(self, total):
        reserve = 9 * GIB
        if self.cache is not None and self.mode == "nvme_dynamic":
            reserve = max(reserve, 8 * GIB + self.cache.remaining)
        return psutil.virtual_memory().available > reserve + total

    def _allocate_device(self, reader, depth, total):
        with torch.cuda.device(reader.device), torch.cuda.stream(reader.stream):
            if (len(self.staging) < depth or self.staging[0].numel() != total
                    or self.staging[0].device != reader.device):
                self.staging = [torch.empty(total, device=reader.device, dtype=torch.uint8)
                                for _ in range(depth)]

    def _iterate(self, reader, spans, depth, winners, plan, groups, counts, size):
        file_id, prefix, total, entries = plan
        consumer = torch.cuda.current_stream(reader.device)
        queue, events = deque(), [None] * depth
        finished = [None] * depth
        completed = 0
        views = []
        failure = None
        retain_gpu, retain_cpu, _, _ = winners

        def fill_host(slot, lo, hi, saved, ready):
            if saved is None:
                complete = lo in retain_cpu or lo in retain_gpu
                routes = [complete or bool(counts[k]) for k in range(lo, hi)]
                return _fill(files[slot], views[slot], plan, groups, lo, routes, ready)
            if ready is not None:
                ready.synchronize()
            views[slot][prefix:prefix + total] = saved
            return 0, 0

        self._pressure(reader.device)
        # One aligned host slot per worker. GPU slots are only overwritten after their
        # last consumer, avoiding a fresh cross-stream CUDA allocation per batch.
        try:
            self._allocate_device(reader, depth, total)
        except torch.cuda.OutOfMemoryError:
            self.disable("insufficient VRAM for paired transfer slots")
        if not self.enabled:
            torch.cuda.empty_cache()
            yield from reader.batches(spans)
            return
        try:
            with ExitStack() as stack:
                files = [stack.enter_context(_open_reader(file_id[0])) for _ in range(depth)]
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=depth, thread_name_prefix="magi-nvme"))
                views = [memoryview(t.numpy()) for t in self.buffers[:depth]]

                def submit(i):
                    lo, hi = spans[i]
                    key = file_id, reader.layer_index, lo, hi
                    slot = i % depth
                    gpu = self.gpu_hot.get(key)
                    host = self.hot.get(key)
                    ticket = (None if gpu is not None else
                              pool.submit(fill_host, slot, lo, hi, host, events[slot]))
                    queue.append((ticket, slot, lo, hi, key, gpu, host is not None))

                for i in range(depth):
                    submit(i)
                while queue:
                    ticket, slot, lo, hi, key, gpu, cache_hit = queue.popleft()
                    active = sum(bool(counts[k]) for k in range(lo, hi))
                    if completed and not completed % 32:
                        self._pressure(reader.device)
                    if gpu is not None:
                        payload = gpu
                        self.gpu_hits += 1
                        self.gpu_saved += size * active
                        if (lo in retain_cpu and self.used + total <= self.limit
                                and self._host_slot_fits(total)):
                            # Only a demoted group needs device-to-host traffic.
                            self.hot[key] = gpu.cpu().numpy().tobytes()
                            self.d2h += total
                            self.used += total
                    else:
                        transferred, reads = ticket.result()
                        self.cold += transferred
                        self.requests += reads
                        self.h2d += total
                        if cache_hit:
                            self.hits += 1
                            self.saved += size * active
                        elif lo not in retain_gpu and lo not in retain_cpu:
                            self.skipped += size * (hi - lo - active)
                        else:
                            self.extra += size * (hi - lo - active)
                        host = self.buffers[slot][prefix:prefix + total]
                        if (lo in retain_cpu and self.used + total <= self.limit
                                and self._host_slot_fits(total)):
                            self.hot[key] = bytes(views[slot][prefix:prefix + total])
                            self.used += total
                        with torch.cuda.device(reader.device), torch.cuda.stream(reader.stream):
                            if lo in retain_gpu and self._gpu_slot_fits(reader.device, total):
                                try:
                                    payload = host.to(reader.device, non_blocking=True)
                                    self.gpu_hot[key] = payload
                                    self.gpu_used += total
                                    self.gpu_peak = max(self.gpu_peak, self.gpu_used)
                                except torch.cuda.OutOfMemoryError:
                                    self.shed_gpu()
                            if key not in self.gpu_hot:
                                if finished[slot] is not None:
                                    reader.stream.wait_event(finished[slot])
                                payload = self.staging[slot]
                                payload.copy_(host, non_blocking=True)
                            events[slot] = reader.stream.record_event()
                        consumer.wait_event(events[slot])
                        payload.record_stream(consumer)
                    self.host_peak = max(self.host_peak, self.used)
                    completed += 1
                    if completed + depth - 1 < len(spans):
                        submit(completed + depth - 1)
                    try:
                        yield _views(payload, entries, groups, hi - lo)
                    finally:
                        if key not in self.gpu_hot:
                            finished[slot] = consumer.record_event()
                    del payload
        except (OSError, MemoryError) as exc:
            failure = str(exc)
        finally:
            for ev in events:
                if ev is not None:
                    ev.synchronize()
            # The next layer may use the same slots and a fresh group of events.
            reader.stream.wait_stream(consumer)
            # Finalize even if a caller closes the iterator immediately after taking
            # the last group. Only retire a source if its replacement is present.
            if failure is None and completed == len(spans):
                self._retire(winners, file_id, reader.layer_index, spans[0][1] - spans[0][0])
        views.clear()
        queue.clear()
        if failure is not None:
            self.disable(failure)
        if completed < len(spans):
            # Never replay completed groups. They were already accumulated by the caller.
            yield from reader.batches(spans[completed:])

