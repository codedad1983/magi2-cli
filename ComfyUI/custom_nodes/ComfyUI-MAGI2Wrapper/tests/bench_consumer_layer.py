"""Benchmark an entire reduced MAGI layer with deterministic synthetic weights.

From the wrapper repository, use a trusted baseline and a local scratch directory.

    mkdir -p /tmp/magi-old
    git archive 185fb57 backend | tar -xf - -C /tmp/magi-old
    python tests/bench_consumer_layer.py /tmp/magi-old --cap-gib 2.5

The temporary shard takes at most 476 MB. To measure Linux storage reads, set
TMPDIR to a directory on the SSD and add --cold. Check the per-pass read counts
to confirm that pages really were evicted. No downloads or CUDA clock changes.
"""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import stream as current
from backend.magi2_config import ModelConfig, MoEConfig


def load_baseline(root):
    # Load the earlier backend as a separate package so relative imports
    # (including the old attention and grouping code) remain independent.
    spec = importlib.util.spec_from_file_location("baseline_backend", root / "backend" / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    from baseline_backend import stream

    return stream


def storage_reads():
    if not Path("/proc/self/io").exists():
        return None
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return None


CONFIG = ModelConfig(
    num_layers=1,
    hidden_size=2048,
    head_dim=128,
    num_heads_q=16,
    num_heads_kv=2,
    mm_layers=[],
    moe_config=MoEConfig(
        num_experts=32,
        top_k=8,
        num_heads=4,
        moe_layers=[0],
        expert_intermediate_size=2048,
        split_merge_intermediate_size=2048,
    ),
)


def write_shard(fmt, path):
    with torch.device("meta"):
        layer = current.m.TransformerLayer(CONFIG, 0)
    packed = {}
    for name, param in layer.state_dict().items():
        name = "block.layers.0." + name
        shape = param.shape
        if param.dtype == torch.float32:
            packed[name] = torch.ones(shape) if "norm" in name else torch.randn(shape) * 0.01
            continue
        prefix = name.removesuffix(".weight")
        shape, k = shape[:-1], shape[-1]
        scale = 1 / math.sqrt(k)
        spec = dict(format=fmt, convrot_groupsize=256)
        if param.ndim == 3:
            spec["num_experts"] = shape[0]
        packed[prefix + ".comfy_quant"] = torch.tensor(list(json.dumps(spec).encode()), dtype=torch.uint8)
        packed[prefix + ".weight"] = torch.randint(
            0, 256, (*shape, k if fmt == "int8_tensorwise" else k // 2), dtype=torch.uint8
        )
        if fmt != "nvfp4":
            packed[prefix + ".weight"] = packed[prefix + ".weight"].view(torch.int8)
        if fmt == "int8_tensorwise":
            packed[prefix + ".weight_scale"] = torch.full((*shape, 1), scale / 74)
        elif fmt == "convrot_w4a4":
            packed[prefix + ".weight_scale"] = torch.full(shape, scale / 4.6)
        elif fmt == "nvfp4":
            packed[prefix + ".weight_scale"] = torch.ones((*shape, k // 16)).to(torch.float8_e4m3fn)
            packed[prefix + ".weight_scale_2"] = torch.full((shape[0] if len(shape) > 1 else 1,), scale / 3)
        else:
            packed[prefix + ".weight_s_rel"] = torch.ones((*shape, k // 16)).to(torch.float8_e4m3fn)
            packed[prefix + ".weight_s_channel"] = torch.full(shape, scale / 74)
            packed[prefix + ".weight_codebook"] = torch.linspace(-120, 120, 16)
    save_file(packed, path)


@torch.inference_mode()
def measure(baseline, fmt, path, args):
    torch.manual_seed(7891)
    write_shard(fmt, path)
    n = 4096
    context = current.m.ForwardContext(torch.tensor([0] * (n - 320) + [1] * 96 + [2] * 224, device="cuda"), n)
    rope = torch.randn(n, 128, device="cuda")
    original = torch.randn(n, 2048 * 4, device="cuda", dtype=torch.bfloat16)

    def step(lib):
        return lib.run_layer(path, 0, original.clone(), rope, context, CONFIG, lib.Swap(8, 256, True, True))

    # One unmeasured pass per implementation also covers JIT compilation.
    reference = step(baseline)
    updated = step(current)
    if not (torch.isfinite(reference).all() and torch.isfinite(updated).all()):
        raise RuntimeError(f"Nonfinite result for {fmt}")
    result = {
        "bitwise_equal": torch.equal(updated, reference),
        "relative_l2": float((updated.float() - reference.float()).norm() / reference.float().norm()),
        "file_bytes": path.stat().st_size,
    }
    del reference, updated
    peaks = {}
    samples = {"baseline": [], "updated": []}
    reads = {name: [] for name in samples}
    methods = [("baseline", baseline), ("updated", current)]
    with path.open("rb") as file:
        if args.cold:
            os.fsync(file.fileno())
        for i in range(args.repeats):
            for name, lib in methods[:: (-1 if i % 2 else 1)]:
                torch.cuda.synchronize()
                if args.cold:
                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                used = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                initial = storage_reads()
                start = time.perf_counter()
                out = step(lib)
                torch.cuda.synchronize()
                samples[name].append(round(1e3 * (time.perf_counter() - start), 3))
                reads[name].append(storage_reads() - initial if initial is not None else None)
                peaks[name] = max(peaks.get(name, 0), torch.cuda.max_memory_allocated() - used)
                del out
    result.update(
        peak_extra_bytes=peaks,
        read_bytes=reads,
        ms=samples,
        median_ms={k: statistics.median(v) for k, v in samples.items()},
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--cap-gib", type=float)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    if args.cold and not hasattr(os, "POSIX_FADV_DONTNEED"):
        parser.error("--cold requires POSIX_FADV_DONTNEED")
    if args.cap_gib:
        torch.cuda.set_per_process_memory_fraction(args.cap_gib * 2**30 / torch.cuda.mem_get_info()[1])
    baseline = load_baseline(args.baseline)
    results = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "n": 4096,
        "cfg": CONFIG.model_dump(),
        "seed": 7891,
        "cap_gib": args.cap_gib,
        "experts_per_batch": 8,
        "chunk": 256,
        "eviction_requested": args.cold,
        "description": "One reduced synthetic streamed MoE layer, prefetch on, no weight caches. No model downloads.",
        "formats": {},
    }
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "sample.safetensors"
        for fmt in ["int8_tensorwise", "nvfp4", "convrot_w4a4", "asym_w4a8_int8"]:
            results["formats"][fmt] = measure(baseline, fmt, path, args)
            path.unlink()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
