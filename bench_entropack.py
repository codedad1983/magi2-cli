"""Measure EntroPack CUDA plan reuse or Linux direct loading with real weights."""

import argparse
import hashlib
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch

from backend.entropack_ops import EntroPackSlabReader
from backend.pread_safetensors import open_safetensors
from backend.w4a8_ops import _swiglu7_fast


def benchmark_loading(args):
    """Time direct reads into fresh host allocations. Verify all bytes outside the timer."""
    from backend import pread_safetensors as io

    if sys.platform != "linux" or not torch.cuda.is_available():
        raise RuntimeError("The page preparation benchmark needs Linux and CUDA")
    torch.cuda.init()
    if io.FILL_FIRST or not io._load_linux_pin_libs():
        raise RuntimeError(
            "Run standalone with exact Linux pinning available and FILL_FIRST off"
        )
    reader = EntroPackSlabReader(args.model, ram_cache_bytes=0, prefetch_ahead=0)
    try:
        prefix = f"block.layers.{args.layer}.mlp.moe_mlp.W_"
        keys = [
            k
            for k in reader.weight_map
            if k.startswith(prefix)
            and int(k.rsplit("_", 1)[-1]) < args.heads * (256 // reader.chunk_experts)
        ]
        if not keys:
            raise ValueError("No matching expert slabs")
        for shard in {reader.weight_map[k] for k in keys}:
            reader._open_shard(shard)
        reader.ram_cache_bytes = sum(
            reader._open_shard(reader.weight_map[k])[2][k]["shape"][0] for k in keys
        )
        samples = [[], []]
        reference = None
        for enabled in (
            [True, False, False, True, False, True, True, False]
            * ((args.rounds + 1) // 2)
        )[: 4 * args.rounds]:
            reader._alloc_exact_pinned = partial(
                io.alloc_exact_pinned, populate=enabled
            )
            start = time.perf_counter()
            with ThreadPoolExecutor(reader.io_threads) as pool:
                slabs = list(pool.map(reader._load_slab, keys))
            samples[enabled].append(time.perf_counter() - start)
            if not reader._direct_io or not all(t.is_pinned() for t in slabs):
                raise RuntimeError("Direct I/O or pinned memory unavailable")
            digests = [hashlib.sha256(memoryview(t.numpy())).digest() for t in slabs]
            if reference is None:
                reference = digests
            if digests != reference:
                raise ValueError("Compressed slab contents changed")
            nbytes = sum(t.nbytes for t in slabs)
            reader._ram_cache.clear()
            reader._ram_used = 0
            del slabs
        a, b = map(statistics.median, samples)
        print(
            json.dumps(
                {
                    "layer": args.layer,
                    "heads": args.heads,
                    "bytes": nbytes,
                    "slabs": len(keys),
                    "baseline_s": a,
                    "populated_s": b,
                    "reduction_percent": 100 * (1 - b / a),
                    "exact": True,
                    "samples_s": samples,
                },
                indent=2,
            )
        )
    finally:
        reader.close()


@torch.inference_mode()
def benchmark(args):
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    mode = "INT8 (Fast)" if args.int8 else "BF16 (Exact)"
    if args.compact:
        mode = "INT8 (Compact E8)"
    reader = EntroPackSlabReader(args.model, entropack_compute=mode, prefetch_ahead=0)
    try:
        if args.int8 and not reader._use_int8:
            raise RuntimeError("INT8 is unavailable on this system")
        kernel = reader._compact_kernel
        if args.compact and kernel is None:
            raise RuntimeError("Compact E8 is unavailable")
        limit = reader._decode_limit
        if not limit:
            raise ValueError("Enable MAGI2_EP_PLAN_LIMIT for the comparison")
        heads, n = args.heads, args.tokens
        prefix = f"block.layers.{args.layer}.mlp.moe_mlp.W_"
        keys = [
            f"{prefix}{name}.ep_slab_{i:03d}"
            for i in range(heads * (256 // reader.chunk_experts))
            for name in ("gate_up", "down")
        ]
        data = {}
        for shard in sorted({reader.weight_map[k] for k in keys}):
            # Register this shard's per-slab bitrates before measuring.
            reader._open_shard(shard)
            with open_safetensors(reader._base_dir / shard) as f:
                for k in keys:
                    if reader.weight_map[k] == shard:
                        data[k] = f.get_tensor(k).pin_memory()
        reader._read_slab_cpu = data.__getitem__
        reader._queue_ahead = lambda key: True
        x = [
            torch.randn(n, 512, dtype=torch.bfloat16, device="cuda")
            for _ in range(heads)
        ]
        p, ids = torch.randn(heads, n, 256, device="cuda").topk(8)
        p = p.softmax(-1)
        out = torch.empty(n, heads, 512, device="cuda", dtype=torch.bfloat16)

        def run(enabled):
            if args.compact:
                reader._compact_kernel = kernel if enabled else None
            else:
                reader._decode_limit = limit if enabled else 0
            torch.cuda.synchronize()
            start = time.perf_counter()
            reader.run_layer_experts(
                args.layer,
                x,
                p,
                ids,
                list(range(heads)),
                0,
                256,
                8,
                _swiglu7_fast,
                out_buf=out,
            )
            torch.cuda.synchronize()
            return 1000 * (time.perf_counter() - start)

        run(False)
        ref = out.clone()
        if not torch.isfinite(ref).all():
            raise ValueError("Non-finite reference")
        before = torch.cuda.memory_allocated()
        cold = run(True)
        extra = torch.cuda.memory_allocated() - before
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        if args.compact and (not reader.compact_hits or reader._compact_kernel is None):
            raise RuntimeError("No compatible slabs for Compact E8")
        samples = [[], []]
        peaks = [0, 0]
        for enabled in [False, True, True, False] * args.rounds:
            torch.cuda.reset_peak_memory_stats()
            samples[enabled].append(run(enabled))
            peaks[enabled] = max(peaks[enabled], torch.cuda.max_memory_allocated())
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
        a, b = map(statistics.median, samples)
        print(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                    "mode": mode,
                    "layer": args.layer,
                    "heads": heads,
                    "tokens": n,
                    "bytes": sum(t.numel() for t in data.values()),
                    "baseline_ms": a,
                    "compact_ms" if args.compact else "cached_ms": b,
                    "peak_allocated_bytes": peaks,
                    "first_cached_ms": cold,
                    "extra_allocated_bytes": extra,
                    "reduction_percent": 100 * (1 - b / a),
                    "exact": True,
                    "samples_ms": samples,
                    "stats": reader.stats(),
                },
                indent=2,
            )
        )
    finally:
        reader.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Sharded EntroPack model directory")
    parser.add_argument("--heads", type=int, default=1, choices=range(1, 17))
    parser.add_argument("--layer", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument(
        "--loading",
        action="store_true",
        help="Compare direct reads with and without page preparation on Linux",
    )
    parser.add_argument("--compact", action="store_true", help="Compare warmed INT8 Fast and Compact E8")
    args = parser.parse_args()
    if args.compact and args.loading:
        parser.error("--compact and --loading are separate experiments")
    if min(args.tokens, args.rounds) < 1:
        parser.error("tokens and rounds must be positive")
    if args.loading:
        benchmark_loading(args)
    else:
        benchmark(args)
