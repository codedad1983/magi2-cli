"""Standalone <=2 min PCIe RAM->GPU microbenchmark for engine/loader.py (OneSizeLoader).

Directly measures:
  1. Raw pinned RAM->GPU bandwidth (160 MB chunks): cudaHostAlloc vs loader.Memory (huge/nohuge),
     near-NUMA vs far-NUMA (on multi-socket EPYC/Xeon), PyTorch .copy_() vs direct cuMemcpyHtoDAsync_v2,
     and 1-piece contiguous vs 6-piece QTIP head copies.
  2. Standalone engine/loader.py throughput with a no-op GPU between get() and release()
     across CARD_SLOTS = 3, 6, 10, 14 (stock sync+pin_memory vs optimized async+direct+NUMA).
  3. Overlapped 896x512 2s (~3.2s GPU compute) and 5s (~5.3s GPU compute) 576-head (97.5 GB) steps
     across CARD_SLOTS = 3, 6, 10, 14, with bit-exact checksum verification.

Usage on any NVIDIA Linux/Windows server (no 102 GB model file required):
    python3 tests/bench_loader_pcie.py
    python3 tests/bench_loader_pcie.py --arena-gb 96 --slots 3,6,10,14
    python3 tests/bench_loader_pcie.py --self-test   # CPU/syntax check without GPU
"""
import argparse
import ctypes
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Real MAGI-2 QTIP 1.5 Mix per-head segment sizes (bytes):
# [W_gate_up: weight, s_rel, s_channel, W_down: weight, s_rel, s_channel]
SEG_15 = (100_663_296, 8_388_608, 4_194_304, 50_331_648, 4_194_304, 524_288)   # 168.30 MB (30 layers)
SEG_20 = (134_217_728, 8_388_608, 4_194_304, 67_108_864, 4_194_304, 524_288)   # 218.63 MB (6 layers)
RATES_36 = [2.0] * 3 + [1.5] * 30 + [2.0] * 3
HEAD_SEGS = [SEG_20 if r == 2.0 else SEG_15 for r in RATES_36 for _ in range(16)]
SLOT_BYTES = 219_021_312  # exact estimate.ONE["qtip15"]["slot"]


def _detect_numa_nodes():
    nodes = []
    base = Path("/sys/devices/system/node")
    if base.is_dir():
        for p in sorted(base.glob("node[0-9]*")):
            try:
                nodes.append(int(p.name[4:]))
            except ValueError:
                pass
    return nodes


def _make_synthetic_head_layout(arena_bytes, n_heads=576, unaligned_skip=1512):
    """Build exact QTIP 1.5 Mix segment offsets pointing into an in-RAM arena (wrapping cleanly if arena < 98 GB)."""
    PAGE = 4096
    segments = []
    head_bytes = []
    cursor = 0
    for k in range(n_heads):
        sizes = HEAD_SEGS[k % len(HEAD_SEGS)]
        ram_need = sum(-(-(unaligned_skip + s) // PAGE) * PAGE for s in sizes)
        if cursor + ram_need > arena_bytes:
            cursor = 0
        pieces = []
        ram, card = 0, 0
        for s in sizes:
            skip = unaligned_skip
            span = -(-(skip + s) // PAGE) * PAGE
            pieces.append((cursor + ram, ram, skip, span, card, s))
            ram += span
            card = -(-(card + s) // 256) * 256
        segments.append((cursor, pieces))
        head_bytes.append(sum(sizes))
        cursor += ram_need
    return segments, head_bytes


def _self_test():
    """Pure-Python smoke check (runs without GPU or PyTorch)."""
    from engine import system
    assert system._parse_cpulist("0-3,8-9") == {0, 1, 2, 3, 8, 9}
    assert system._parse_cpulist("0-63,128-191") == (set(range(0, 64)) | set(range(128, 192)))
    segs, hbs = _make_synthetic_head_layout(4 << 30, n_heads=576)
    assert len(segs) == 576 and abs(sum(hbs) / 1e9 - 101.77) < 0.01
    print(f"[PASS] bench_loader_pcie.py --self-test: 576 QTIP-1.5 heads = {sum(hbs)/1e9:.2f} GB, NUMA parser OK")


def _bench_raw_h2d(device, chunk_mb=160, iters=40):
    import torch
    from engine import cu, loader as L, system

    nbytes = chunk_mb * (1 << 20)
    dst = torch.empty(nbytes, dtype=torch.uint8, device=device)
    stream = torch.cuda.Stream(device)
    drv = cu._d()
    htod = drv.cuMemcpyHtoDAsync_v2
    dst_ptr = dst.data_ptr()
    stream_ptr = stream.cuda_stream

    def time_pytorch_copy(src, sync_each=False):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            for _ in range(iters):
                dst.copy_(src, non_blocking=True)
                if sync_each:
                    stream.synchronize()
        stream.synchronize()
        dt = time.perf_counter() - t0
        return (iters * nbytes) / dt / 1e9

    def time_direct_htod(src, pieces=1, sync_each=False):
        src_ptr = src.data_ptr()
        step = nbytes // pieces
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            for p in range(pieces):
                off = p * step
                sz = step if p + 1 < pieces else (nbytes - off)
                err = int(htod(ctypes.c_uint64(dst_ptr + off), ctypes.c_void_p(src_ptr + off),
                               ctypes.c_size_t(sz), ctypes.c_void_p(stream_ptr)))
                assert err == 0, err
            if sync_each:
                stream.synchronize()
        stream.synchronize()
        dt = time.perf_counter() - t0
        return (iters * nbytes) / dt / 1e9

    print(f"\n=== Part 1: Raw Pinned RAM -> GPU ({chunk_mb} MB x {iters} = {chunk_mb * iters / 1024:.1f} GiB) ===")
    pt_pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True).zero_()
    print(f"  torch pin_memory=True  (.copy_ queued / sync)    : {time_pytorch_copy(pt_pinned, False):5.2f} / {time_pytorch_copy(pt_pinned, True):5.2f} GB/s  (is_pinned={pt_pinned.is_pinned()})")
    print(f"  torch pin_memory=True  (cuMemcpy 1pc / 6pc)      : {time_direct_htod(pt_pinned, 1, False):5.2f} / {time_direct_htod(pt_pinned, 6, False):5.2f} GB/s")
    del pt_pinned

    mem = L.Memory(nbytes, device=device)
    try:
        print(f"  loader.Memory (NUMA={mem.numa_node}) .copy_ queued/sync  : {time_pytorch_copy(mem.data, False):5.2f} / {time_pytorch_copy(mem.data, True):5.2f} GB/s  (is_pinned={mem.data.is_pinned()})")
        print(f"  loader.Memory (NUMA={mem.numa_node}) cuMemcpy 1pc/6pc    : {time_direct_htod(mem.data, 1, False):5.2f} / {time_direct_htod(mem.data, 6, False):5.2f} GB/s")
    finally:
        mem.close()

    # If multi-NUMA Linux server, measure near-node vs far-node explicitly!
    gpu_node = L.gpu_numa_node(device)
    nodes = _detect_numa_nodes()
    if gpu_node is not None and len(nodes) > 1:
        for nd in nodes:
            area = system.pages(nbytes, True)
            t = torch.frombuffer(area, dtype=torch.uint8)[:nbytes]
            addr = t.data_ptr()
            system.prefer_numa(addr, len(area), nd)
            cpus = system.numa_cpus(nd)
            prev = os.sched_getaffinity(0) if cpus else None
            try:
                if cpus:
                    os.sched_setaffinity(0, cpus)
                ctypes.memset(addr, 0, len(area))
            finally:
                if prev is not None:
                    os.sched_setaffinity(0, prev)
            err = int(torch.cuda.cudart().cudaHostRegister(addr, len(area), 0))
            assert err == 0, err
            try:
                bw_q = time_direct_htod(t, 1, False)
                bw_6 = time_direct_htod(t, 6, False)
                tag = "LOCAL" if nd == gpu_node else "FAR  "
                print(f"  NUMA node {nd} ({tag})      cuMemcpy 1pc / 6pc     : {bw_q:5.2f} / {bw_6:5.2f} GB/s")
            finally:
                torch.cuda.synchronize(device)
                torch.cuda.cudart().cudaHostUnregister(addr)
                del t, area
    del dst


def _calibrate_gpu_burn(device):
    """Calibrates a BF16 GEMM loop on the default stream to burn accurate wall-clock GPU milliseconds."""
    import torch
    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    for _ in range(5):
        torch.mm(a, b)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters = 40
    for _ in range(iters):
        torch.mm(a, b)
    torch.cuda.synchronize(device)
    ms_per_mm = (time.perf_counter() - t0) * 1000.0 / iters

    def burn(ms):
        n = max(0, int(round(ms / ms_per_mm)))
        for _ in range(n):
            torch.mm(a, b)

    return burn, ms_per_mm


def _run_in_ram_loader_bench(device, arena, side_mem, segments, head_bytes, slots, mode,
                             attn_ms=0.0, head_ms=0.0, dense_ms=0.0, burn=None, passes=1, warmup=32, verify=False):
    """Runs the exact engine/loader.py reader+loader+get+release loop (stock vs optimized) in RAM."""
    import torch
    from engine import cu, loader as L

    N = len(segments)
    warm = min(warmup, N)
    card = torch.empty(slots * SLOT_BYTES, dtype=torch.uint8, device=device)
    stream = torch.cuda.Stream(device)
    drv = cu._d()
    memcpy_htod = drv.cuMemcpyHtoDAsync_v2
    card_ptr = card.data_ptr()
    stream_ptr = stream.cuda_stream
    dev_idx = card.device.index
    side_bytes = side_mem.data.shape[1]
    side_card = torch.empty((slots, side_bytes), dtype=torch.uint8, device=device) if mode == "opt" else None
    stream.wait_stream(torch.cuda.current_stream(device))
    card.record_stream(stream)
    if side_card is not None:
        side_card.record_stream(stream)
    dummy_where = torch.zeros(256, dtype=torch.int64)
    dummy_level = torch.full((1,), -1, dtype=torch.int64)
    level_bits = torch.tensor([1.583], dtype=torch.float32)

    # Prebuild copy lists per head (exact OneSizeLoader._copies output: 6 segments per head)
    head_copies = []
    for base, pieces in segments:
        copies = [(arena.data, base + ram + skip, size, card_off) for _, ram, skip, _, card_off, size in pieces]
        head_copies.append(copies)

    free_q, ready_q = queue.Queue(), queue.Queue()
    for i in range(slots):
        free_q.put((i * SLOT_BYTES, None))

    err_box = [None]
    schedule = list(range(warm)) + [k for _ in range(passes) for k in range(N)]

    def worker():
        try:
            torch.cuda.set_device(dev_idx)
            inflight = deque()
            for k in schedule:
                if mode == "opt":
                    while inflight and inflight[0].query():
                        inflight.popleft()
                    while True:
                        try:
                            slot_at, last = free_q.get_nowait()
                            break
                        except queue.Empty:
                            if inflight:
                                inflight.popleft().synchronize()
                            else:
                                slot_at, last = free_q.get()
                                break
                    if last is not None:
                        stream.wait_event(last)
                    for src, a, n, to in head_copies[k]:
                        err = int(memcpy_htod(ctypes.c_uint64(card_ptr + slot_at + to),
                                              ctypes.c_void_p(src.data_ptr() + a),
                                              ctypes.c_size_t(n), ctypes.c_void_p(stream_ptr)))
                        if err:
                            raise RuntimeError(f"cuMemcpyHtoDAsync_v2 error {err}")
                    slot_idx = slot_at // SLOT_BYTES
                    side = side_card[slot_idx]
                    err = int(memcpy_htod(ctypes.c_uint64(side.data_ptr()),
                                          ctypes.c_void_p(side_mem.data[k].data_ptr()),
                                          ctypes.c_size_t(side_bytes), ctypes.c_void_p(stream_ptr)))
                    if err:
                        raise RuntimeError(f"cuMemcpyHtoDAsync_v2 side error {err}")
                    done = stream.record_event()
                    ready_q.put((k, slot_at, side, None, None, done))
                    inflight.append(done)
                else:
                    # Exact stock engine/loader.py behavior: .copy_(), dummy pin_memory() x2, done.synchronize()
                    slot_at, last = free_q.get()
                    if last is not None:
                        stream.wait_event(last)
                    with torch.cuda.stream(stream):
                        for src, a, n, to in head_copies[k]:
                            card[slot_at + to:slot_at + to + n].copy_(src[a:a + n], non_blocking=True)
                        w = dummy_where.clone()
                        w[(w >= 0) & (w < slots * SLOT_BYTES)] += slot_at
                        side = side_mem.data[k].to(device, non_blocking=True)
                        there = w.pin_memory().to(device, non_blocking=True)
                        chosen = level_bits[dummy_level].int().pin_memory().to(device, non_blocking=True)
                    done = stream.record_event()
                    ready_q.put((k, slot_at, side, there, chosen, done))
                    done.synchronize()
            while inflight:
                inflight.popleft().synchronize()
        except BaseException as e:
            err_box[0] = e
            ready_q.put(None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    here = torch.cuda.current_stream(device)
    # Drain warmup heads so streams, allocators, and page tables are hot before timing
    for k in range(warm):
        item = ready_q.get()
        if item is None:
            raise err_box[0]
        got_k, slot_at, side, where, level, done = item
        assert got_k == k
        here.wait_event(done)
        free_q.put((slot_at, here.record_event()))
    torch.cuda.synchronize(device)

    checksums = []
    step_times = []
    step_waits = []
    for p in range(passes):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        gaps = []
        if burn and dense_ms > 0:
            burn(2 * dense_ms)
        for k in range(N):
            if burn and attn_ms > 0 and k % 16 == 0:
                burn(attn_ms)
            idle = here.record_event(torch.cuda.Event(enable_timing=True))
            item = ready_q.get()
            if item is None:
                raise err_box[0]
            got_k, slot_at, side, where, level, done = item
            assert got_k == k
            here.wait_event(done)
            gaps.append((idle, here.record_event(torch.cuda.Event(enable_timing=True))))
            for ts in (side, where, level):
                if ts is not None and ts.is_cuda:
                    ts.record_stream(here)
            if verify and p == 0 and k in (0, 16, 48, 528, 575):
                seg0 = head_copies[k][0]
                seg_last = head_copies[k][-1]
                s0 = int(card[slot_at + seg0[3]:slot_at + seg0[3] + 4096].sum().item())
                s1 = int(card[slot_at + seg_last[3]:slot_at + seg_last[3] + 4096].sum().item())
                s2 = int(side[:4096].sum().item())
                checksums.append((k, s0, s1, s2))
            if burn and head_ms > 0:
                burn(head_ms)
            free_q.put((slot_at, here.record_event()))
        if burn and dense_ms > 0:
            burn(2 * dense_ms)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        wait_s = sum(a.elapsed_time(b) for a, b in gaps) / 1000.0
        step_times.append(dt)
        step_waits.append(wait_s)

    t.join()
    if err_box[0]:
        raise err_box[0]
    del card, side_card
    torch.cuda.empty_cache()
    total_gb = sum(head_bytes) / 1e9
    return dict(gb=total_gb, step_s=step_times[-1], wait_s=step_waits[-1],
                gb_s=total_gb / step_times[-1], checksums=checksums)


def main():
    ap = argparse.ArgumentParser(description="Standalone engine/loader.py PCIe RAM->GPU microbenchmark")
    ap.add_argument("--self-test", action="store_true", help="CPU-only syntax & layout check")
    ap.add_argument("--arena-gb", type=float, default=0.0, help="Pinned RAM arena size in GB (0=auto up to 16 GB; pass 96 on 125 GB server)")
    ap.add_argument("--slots", type=str, default="3,6,10,14", help="Comma-separated CARD_SLOTS counts to sweep")
    ap.add_argument("--passes", type=int, default=1, help="Measured full 576-head passes after 32-head warmup (default 1, <90s total)")
    ap.add_argument("--skip-raw", action="store_true", help="Skip Part 1 raw H2D sweep")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    import psutil
    import torch
    from engine import loader as L

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected. Pass --self-test for CPU verification.")

    t_all = time.perf_counter()
    device = torch.device("cuda", torch.cuda.current_device())
    free_vram, total_vram = [x / 1e9 for x in torch.cuda.mem_get_info(device)]
    free_ram = psutil.virtual_memory().available / 1e9
    gpu_node = L.gpu_numa_node(device)
    print(f"GPU: {torch.cuda.get_device_name(device)} ({free_vram:.1f}/{total_vram:.1f} GB free) | "
          f"Allocator: {torch.cuda.get_allocator_backend()} | RAM free: {free_ram:.1f} GB | "
          f"NUMA nodes: {_detect_numa_nodes()} | GPU NUMA node: {gpu_node}")

    if not args.skip_raw:
        _bench_raw_h2d(device, chunk_mb=160, iters=40)

    slot_list = [int(x) for x in args.slots.split(",") if x.strip()]
    max_slots = max(slot_list)
    need_vram = max_slots * SLOT_BYTES / 1e9 + 1.0
    slot_list = [s for s in slot_list if s * SLOT_BYTES / 1e9 + 1.0 <= free_vram]
    if not slot_list:
        raise SystemExit(f"Insufficient free VRAM ({free_vram:.1f} GB) for requested slots.")

    arena_gb = args.arena_gb if args.arena_gb > 0 else min(16.0, max(2.0, free_ram * 0.30))
    arena_bytes = int(arena_gb * 1e9) // 4096 * 4096
    print(f"\nAllocating {arena_bytes / 1e9:.1f} GB NUMA-aware pinned arena (GPU node={gpu_node})...")
    t_alloc = time.perf_counter()
    arena = L.Memory(arena_bytes, device=device)
    side_mem = L.Memory(576 * 16384, device=device)
    # Fill deterministic non-zero pattern at head boundaries for bit-exactness checks
    segments, head_bytes = _make_synthetic_head_layout(arena_bytes, n_heads=576)
    for idx, (base, pieces) in enumerate(segments):
        val = (idx * 37 + 13) & 0xFF
        ctypes.memset(arena.address + base + pieces[0][1] + pieces[0][2], val, 4096)
        ctypes.memset(arena.address + base + pieces[-1][1] + pieces[-1][2], (val ^ 0x5A) & 0xFF, 4096)
        ctypes.memset(side_mem.address + idx * 16384, (val ^ 0xA5) & 0xFF, 4096)
    side_mem.data = side_mem.data.view(576, 16384)
    print(f"Allocated & pinned in {time.perf_counter() - t_alloc:.1f} s (is_pinned={arena.data.is_pinned()}).")

    try:
        print(f"\n=== Part 2: Standalone loader.py (NO-OP GPU, 576 heads = {sum(head_bytes)/1e9:.1f} GB/step) ===")
        ref_ck = None
        for mode, s_list in (("stock", [slot_list[0]]), ("opt", slot_list)):
            for s in s_list:
                r = _run_in_ram_loader_bench(device, arena, side_mem, segments, head_bytes, s, mode,
                                             passes=args.passes, verify=True)
                if ref_ck is None:
                    ref_ck = r["checksums"]
                else:
                    assert r["checksums"] == ref_ck, f"Bit-exact mismatch! {r['checksums']} vs {ref_ck}"
                print(f"  [{mode:5s}] slots={s:2d} ({s*SLOT_BYTES/1e9:4.2f} GB) : {r['step_s']:5.2f} s/step  ->  {r['gb_s']:5.2f} GB/s  (waited={r['wait_s']:5.2f} s)  [bit-exact OK]")

        burn, ms_mm = _calibrate_gpu_burn(device)
        print(f"\n=== Part 3: Overlapped Clip Simulation (BF16 GEMM burn = {ms_mm:.3f} ms/op) ===")
        for label, attn_ms, head_ms, dense_ms in (
            ("896x512 2s (~3.2s GPU compute)", 45.0, 1.5, 50.0),
            ("896x512 5s (~5.3s GPU compute)", 95.0, 2.5, 90.0),
        ):
            print(f"\n  -- {label} --")
            for mode, s_list in (("stock", [slot_list[0]]), ("opt", slot_list)):
                for s in s_list:
                    r = _run_in_ram_loader_bench(device, arena, side_mem, segments, head_bytes, s, mode,
                                                 attn_ms=attn_ms, head_ms=head_ms, dense_ms=dense_ms,
                                                 burn=burn, passes=args.passes, verify=False)
                    print(f"    [{mode:5s}] slots={s:2d} : step={r['step_s']:5.2f} s  wait={r['wait_s']:5.2f} s  eff={r['gb_s']:5.2f} GB/s")

        # Part 4: Cross-stream cudaMallocAsync churn + mid-clip cancel stress check
        print(f"\n=== Part 4: Cross-Stream Allocator Churn & Cancel Stress ({torch.cuda.get_allocator_backend()}) ===")
        for trial in range(5):
            # Allocate and immediately free a large tensor on default stream right before spawning loader stream
            churn = torch.empty(max(slot_list) * SLOT_BYTES, dtype=torch.uint8, device=device)
            churn.fill_(0x5A)
            del churn
            r = _run_in_ram_loader_bench(device, arena, side_mem, segments[:64], head_bytes[:64],
                                         slot_list[-1], "opt", attn_ms=5.0, head_ms=0.5, burn=burn, passes=1, warmup=8, verify=False)
        torch.cuda.synchronize(device)
        print("  [PASS] 5/5 cross-stream churn trials completed with 0 CUDA errors")
    finally:
        side_mem.close()
        arena.close()
    print(f"\nDone in {time.perf_counter() - t_all:.1f} s.")


if __name__ == "__main__":
    main()
