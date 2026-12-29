"""Fair baseline-vs-candidate RTX 4090 benchmark for MAGI-2 480p streaming.

Supports three modes:
  1. ``steps`` (default): Full 40-layer denoising Step 1 + Step 2 on real local
     MAGI-2 shards (using synthetic prompt features, no full 16-step render),
     reporting wall time, /proc/self/io storage reads, effective GB/s, peak
     VRAM, output parity, and projected 16-step denoising time.
  2. ``layers``: Fast multi-layer MoE sweep (e.g. layers 4..9, cold or warm)
     for rapid iteration on real shards or a full-width synthetic fallback.
  3. ``storage``: Standalone NVMe / page-cache / direct-read ceiling probe on
     real or synthetic shards.

Example (on Linux RTX 4090):
    mkdir -p /tmp/magi-base
    git archive 0a2481d backend | tar -xf - -C /tmp/magi-base
    python tests/bench_4090.py --mode layers --baseline /tmp/magi-base \\
        --ckpt /workspace/MAGI-2-NVFP4 --layers 4,5,6,7,8,9 --cold
    python tests/bench_4090.py --mode steps --baseline /tmp/magi-base \\
        --ckpt /workspace/MAGI-2-NVFP4 --ram-gb 24 --vram-gb 8 --steps 2
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import magi2 as cur_magi2
from backend import memory as cur_memory
from backend import sampler as cur_sampler
from backend import stream as cur_stream
from backend import weights as cur_weights
from backend.magi2_config import ModelConfig, MoEConfig

GIB = 1024**3


def load_baseline(root: Path):
    """Import an archived baseline backend as an independent package."""
    root = Path(root).resolve()
    name = "baseline_backend"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, root / "backend" / "__init__.py")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def read_io_counters() -> dict | None:
    path = Path("/proc/self/io")
    if not path.is_file():
        return None
    out = {}
    try:
        for line in path.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = int(v.strip())
    except (OSError, ValueError):
        return None
    return out


def read_io_bytes() -> int | None:
    io = read_io_counters()
    return io.get("read_bytes") if io else None


def evict_paths(paths):
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return False
    for p in paths:
        try:
            with open(p, "rb") as f:
                fadvise(f.fileno(), 0, 0, dontneed)
        except OSError:
            return False
    return True


def host_info():
    import psutil
    info = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_gib": round(torch.cuda.mem_get_info(0)[1] / GIB, 2) if torch.cuda.is_available() else 0.0,
        "torch": torch.__version__,
        "ram_total_gib": round(psutil.virtual_memory().total / GIB, 2),
        "ram_avail_gib": round(cur_weights._available_ram() / GIB, 2),
        "cpu_count": os.cpu_count(),
    }
    try:
        info["cpu_affinity"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return info


def parity_metrics(ref: torch.Tensor, got: torch.Tensor) -> dict:
    r = ref.detach().reshape(-1)
    g = got.detach().reshape(-1)
    n = r.numel()
    chunk = 4 * 1024 * 1024
    dot = norm_r2 = norm_g2 = diff2 = max_abs = 0.0
    finite = True
    bitwise = True
    for i in range(0, n, chunk):
        rs = r[i:i + chunk]
        gs = g[i:i + chunk]
        if finite and not bool(torch.isfinite(gs).all().item()):
            finite = False
        if bitwise and not bool(torch.equal(rs, gs)):
            bitwise = False
        rf = rs.double()
        gf = gs.double()
        d = gf - rf
        dot += float(torch.dot(rf, gf).item())
        norm_r2 += float(torch.dot(rf, rf).item())
        norm_g2 += float(torch.dot(gf, gf).item())
        diff2 += float(torch.dot(d, d).item())
        m = float(d.abs().max().item()) if d.numel() else 0.0
        if m > max_abs:
            max_abs = m
    denom = math.sqrt(norm_r2)
    rel_l2 = math.sqrt(diff2) / denom if denom > 0 else math.sqrt(diff2)
    cos = dot / (math.sqrt(norm_r2) * math.sqrt(norm_g2)) if (norm_r2 > 0 and norm_g2 > 0) else 1.0
    return {
        "finite": finite,
        "bitwise_equal": bitwise,
        "rel_l2": round(rel_l2, 7),
        "cos": round(cos, 7),
        "max_abs": round(max_abs, 6),
    }


def make_synthetic_moe_shards(tmp_dir: Path, layer_ids: list[int], fmt: str, *, num_experts: int = 64):
    """Create full-width MAGI-2 MoE synthetic shards (real hidden/head/expert dims, configurable expert count)."""
    base_cfg = cur_stream.config().arch_config
    cfg = ModelConfig(
        num_layers=max(layer_ids) + 1,
        hidden_size=base_cfg.hidden_size,
        head_dim=base_cfg.head_dim,
        num_heads_q=base_cfg.num_heads_q,
        num_heads_kv=base_cfg.num_heads_kv,
        text_in_channels=base_cfg.text_in_channels,
        intermediate_size=base_cfg.intermediate_size,
        mm_layers=[],
        moe_config=MoEConfig(
            num_experts=num_experts,
            top_k=base_cfg.moe_config.top_k,
            route_scale=base_cfg.moe_config.route_scale,
            num_heads=base_cfg.moe_config.num_heads,
            moe_layers=list(range(max(layer_ids) + 1)),
            expert_intermediate_size=base_cfg.moe_config.expert_intermediate_size,
            shared_expert_intermediate_size=base_cfg.moe_config.shared_expert_intermediate_size,
            modality_specific_expert_intermediate_size=base_cfg.moe_config.modality_specific_expert_intermediate_size,
            split_merge_intermediate_size=base_cfg.moe_config.split_merge_intermediate_size,
        ),
    )
    torch.manual_seed(4090)
    paths = {}
    for li in layer_ids:
        path = tmp_dir / f"synth-layer-{li:02d}.safetensors"
        with torch.device("meta"):
            layer = cur_magi2.TransformerLayer(cfg, li)
        packed = {}
        for name, param in layer.state_dict().items():
            full = f"block.layers.{li}.{name}"
            shape = param.shape
            if param.dtype == torch.float32:
                packed[full] = torch.ones(shape) if "norm" in name else torch.randn(shape) * 0.01
                continue
            prefix = full.removesuffix(".weight")
            out_shape, k = shape[:-1], shape[-1]
            scale = 1.0 / math.sqrt(k)
            spec = dict(format=fmt, convrot_groupsize=256)
            if param.ndim == 3:
                spec["num_experts"] = out_shape[0]
            packed[prefix + ".comfy_quant"] = torch.tensor(list(json.dumps(spec).encode()), dtype=torch.uint8)
            raw = torch.randint(0, 256, (*out_shape, k if fmt == "int8_tensorwise" else k // 2), dtype=torch.uint8)
            packed[prefix + ".weight"] = raw if fmt == "nvfp4" else raw.view(torch.int8)
            if fmt == "int8_tensorwise":
                packed[prefix + ".weight_scale"] = torch.full((*out_shape, 1), scale / 74.0)
            elif fmt == "nvfp4":
                packed[prefix + ".weight_scale"] = torch.ones((*out_shape, k // 16)).to(torch.float8_e4m3fn)
                packed[prefix + ".weight_scale_2"] = torch.full((out_shape[0] if len(out_shape) > 1 else 1,), scale / 3.0)
            elif fmt == "convrot_w4a4":
                packed[prefix + ".weight_scale"] = torch.full(out_shape, scale / 4.6)
            else:
                packed[prefix + ".weight_s_rel"] = torch.ones((*out_shape, k // 16)).to(torch.float8_e4m3fn)
                packed[prefix + ".weight_s_channel"] = torch.full(out_shape, scale / 74.0)
                packed[prefix + ".weight_codebook"] = torch.linspace(-120, 120, 16)
        save_file(packed, path)
        paths[li] = path
    return cfg, paths


def resolve_layer_files(ckpt: Path, layer_ids: list[int]):
    cfg = cur_stream.config().arch_config
    index = json.loads((ckpt / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    paths = {}
    for li in layer_ids:
        prefix = f"block.layers.{li}."
        names = {p for k, p in index.items() if k.startswith(prefix)}
        if len(names) != 1:
            raise ValueError(f"Expected 1 shard for {prefix}, got {names}")
        (fname,) = names
        p = ckpt / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing shard {p}")
        paths[li] = p
    return cfg, paths


@torch.inference_mode()
def run_layer_sweep(lib_name, stream_mod, weights_mod, cfg, layer_ids, paths, swap, hidden0, rope, ctx, *,
                    cold: bool, workers: int | None):
    device = hidden0.device
    hidden = hidden0.clone()
    file_list = [paths[li] for li in layer_ids]
    if cold:
        evict_paths(file_list)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    warm_enabled = swap.prefetch and hidden.is_cuda and weights_mod.supports_readahead()
    wcount = workers if workers is not None else (
        weights_mod.readahead_workers(device, None) if warm_enabled else 1
    )
    ranges = [weights_mod.uncached_file_ranges(p) for p in file_list] if warm_enabled else [[] for _ in file_list]
    sizes = [sum(b - a for a, b in r) for r in ranges]
    staging = weights_mod.PinnedStaging() if (swap.prefetch and device.type == "cuda") else None

    io0 = read_io_bytes()
    t0 = time.perf_counter()
    layer_times = []
    try:
        with weights_mod.ShardWarmer(warm_enabled and bool(sum(sizes)), workers=wcount) as warmer:
            if warm_enabled and ranges[0]:
                # Match stream.py step-2 behavior if candidate schedules first layer, or step-1 if baseline.
                if lib_name == "candidate" and getattr(weights_mod, "_WARM_FIRST_LAYER", False):
                    warmer.schedule(file_list[0], ranges[0], current_bytes=0)
            for idx, (li, fpath) in enumerate(zip(layer_ids, file_list)):
                lt0 = time.perf_counter()
                if hasattr(warmer, "set_current"):
                    warmer.set_current(fpath, sizes[idx])
                if idx + 1 < len(file_list) and ranges[idx + 1]:
                    warmer.schedule(file_list[idx + 1], ranges[idx + 1], current_bytes=sizes[idx])
                kw = {"staging": staging}
                if cold and hasattr(warmer, "evict_consumed"):
                    kw["on_consumed"] = warmer.evict_consumed
                stream_mod.run_layer(fpath, li, hidden, rope, ctx, cfg, swap, lambda: None, None, **kw)
                torch.cuda.synchronize(device)
                warmer.finish_layer(fpath, evict=cold)
                layer_times.append(round(time.perf_counter() - lt0, 3))
    finally:
        if staging is not None:
            staging.clear()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    io1 = read_io_bytes()
    read_bytes = (io1 - io0) if (io0 is not None and io1 is not None) else None
    nominal_bytes = sum(p.stat().st_size for p in file_list)
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_res = torch.cuda.max_memory_reserved(device)
    return {
        "name": lib_name,
        "workers": wcount,
        "elapsed_s": round(elapsed, 3),
        "layer_s": layer_times,
        "steady_median_s": round(statistics.median(layer_times[1:]) if len(layer_times) > 1 else layer_times[0], 3),
        "nominal_gb": round(nominal_bytes / 1e9, 3),
        "read_gb": round(read_bytes / 1e9, 3) if read_bytes is not None else None,
        "effective_gb_s": round((read_bytes / 1e9) / elapsed, 3) if (read_bytes is not None and elapsed > 0) else None,
        "nominal_gb_s": round((nominal_bytes / 1e9) / elapsed, 3) if elapsed > 0 else None,
        "peak_alloc_gib": round(peak_alloc / GIB, 3),
        "peak_reserved_gib": round(peak_res / GIB, 3),
    }, hidden


@torch.inference_mode()
def run_steps_bench(lib_name, pkg_stream, pkg_weights, pkg_sampler, pkg_memory, ckpt: Path, args):
    """Run real 40-layer Step 1 + Step 2 denoising with synthetic 480p prompt features."""
    device = torch.device("cuda:0")
    files = pkg_weights.inspect_checkpoint(ckpt, 40)
    if args.cold:
        evict_paths(files)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(42)
    text = torch.randn((32, 5120), dtype=torch.bfloat16)
    if args.auto:
        req = pkg_memory.requested_limits()
        swap = pkg_memory.plan_clip(req, 27466, device)
    else:
        swap = pkg_weights.Swap(args.experts, args.chunk, True, True, args.ram_gb, args.vram_gb)

    step_records = []
    orig_sample_cfg = pkg_sampler.config()
    ec = orig_sample_cfg.evaluation_config
    t_lat, a_lat = pkg_sampler.lengths(5.0, 12.5)
    grid = (t_lat, 480 // 16, 848 // 16)
    video = pkg_sampler._noise((48, *grid), 42, "base_video", device)
    audio = pkg_sampler._noise((a_lat, 64), 42, "base_audio", device)
    seq = pkg_sampler.Sequence(ec.data_proxy_config, grid=grid, fps=12.5, stride=4, audio_len=a_lat,
                               text=text.to(device), refs=pkg_sampler.References(), device=device)
    schedule = torch.linspace(1.0, 0.0, 17, device="cpu")
    vt = ec.shift * schedule / (1 + (ec.shift - 1) * schedule)
    at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1) * schedule)

    total_ckpt_bytes = sum(Path(f).stat().st_size for f in files[1:])
    model = pkg_stream.StreamingTransformer(ckpt, swap, device, lambda: None, lambda: None,
                                            orig_sample_cfg.arch_config, files=files)
    try:
        for step_idx in range(args.steps):
            torch.cuda.synchronize(device)
            io0 = read_io_counters()
            t0 = time.perf_counter()
            times = vt[step_idx].repeat(t_lat)
            v, u = seq.forward(model, video, times, audio, float(at[step_idx]))
            video.sub_(v * (vt[step_idx] - vt[step_idx + 1]).to(device))
            audio.sub_(u * (at[step_idx] - at[step_idx + 1]).to(device))
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            io1 = read_io_counters()
            rb = (io1["read_bytes"] - io0["read_bytes"]) if (io0 and io1 and "read_bytes" in io0) else None
            rc = (io1["rchar"] - io0["rchar"]) if (io0 and io1 and "rchar" in io0) else None
            ram_u, vram_u = model.cache.used_gib() if model.cache else (0.0, 0.0)
            disk_plan_bytes = (
                sum(b for _, b in model._disk_plan)
                if (step_idx > 0 and model._disk_plan is not None)
                else total_ckpt_bytes
            )
            rec = {
                "step": step_idx + 1,
                "elapsed_s": round(elapsed, 3),
                "nominal_disk_gb": round(disk_plan_bytes / 1e9, 3),
                "nominal_disk_gb_s": round((disk_plan_bytes / 1e9) / elapsed, 3) if elapsed > 0 else None,
                "read_bytes_gb": round(rb / 1e9, 3) if rb is not None else None,
                "read_bytes_gb_s": round((rb / 1e9) / elapsed, 3) if (rb is not None and elapsed > 0) else None,
                "rchar_gb": round(rc / 1e9, 3) if rc is not None else None,
                "ram_cache_gib": round(ram_u, 2),
                "vram_cache_gib": round(vram_u, 2),
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / GIB, 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / GIB, 3),
            }
            print(f"[{lib_name}] step {step_idx+1}/{args.steps}: {rec}", flush=True)
            step_records.append(rec)
    finally:
        model.close()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    s1 = step_records[0]["elapsed_s"]
    s2 = step_records[1]["elapsed_s"] if len(step_records) > 1 else s1
    proj_16 = s1 + 15.0 * s2
    return {
        "name": lib_name,
        "swap": {
            "experts_per_batch": swap.experts_per_batch,
            "token_chunk": swap.token_chunk,
            "ram_cache_gb": swap.ram_cache_gb,
            "vram_cache_gb": swap.vram_cache_gb,
        },
        "tokens": int(seq.valid),
        "steps": step_records,
        "projected_16_step_s": round(proj_16, 1),
        "projected_16_step_min": round(proj_16 / 60.0, 2),
    }, (video.cpu(), audio.cpu())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("layers", "steps"), default="layers")
    p.add_argument("--baseline", type=Path, help="Directory holding archived baseline backend/")
    p.add_argument("--ckpt", type=Path, help="Local MAGI-2 checkpoint directory (real shards)")
    p.add_argument("--layers", default="4,5,6,7,8,9", help="Comma-separated MoE layer indices for --mode layers")
    p.add_argument("--fmt", default="nvfp4", choices=("nvfp4", "int8_tensorwise", "convrot_w4a4", "asym_w4a8_int8"))
    p.add_argument("--synth-experts", type=int, default=64, help="Experts/head for synthetic fallback")
    p.add_argument("--tokens", type=int, default=27391)
    p.add_argument("--experts", type=int, default=16)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--ram-gb", type=float, default=24.0)
    p.add_argument("--vram-gb", type=float, default=8.0)
    p.add_argument("--auto", action="store_true", help="Use automatic plan_clip limits in --mode steps")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--cold", action="store_true", help="Evict shards before each run")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--out", type=Path, help="Optional JSON output path")
    args = p.parse_args()

    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    report = {"host": host_info(), "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}

    base_pkg = load_baseline(args.baseline) if args.baseline else None

    if args.mode == "steps":
        if not args.ckpt or not args.ckpt.is_dir():
            p.error("--mode steps requires --ckpt pointing to a complete MAGI-2 checkpoint directory")
        runs = []
        ref_out = None
        if base_pkg is not None:
            from baseline_backend import memory as bm, sampler as bsa, stream as bst, weights as bw
            res, ref_out = run_steps_bench("baseline", bst, bw, bsa, bm, args.ckpt, args)
            runs.append(res)
        res, got_out = run_steps_bench("candidate", cur_stream, cur_weights, cur_sampler, cur_memory, args.ckpt, args)
        if ref_out is not None:
            res["parity_video"] = parity_metrics(ref_out[0], got_out[0])
            res["parity_audio"] = parity_metrics(ref_out[1], got_out[1])
            base_proj = runs[0]["projected_16_step_s"]
            res["projected_saved_s"] = round(base_proj - res["projected_16_step_s"], 1)
            res["projected_saved_min"] = round((base_proj - res["projected_16_step_s"]) / 60.0, 2)
        runs.append(res)
        report["runs"] = runs
    else:
        layer_ids = [int(x) for x in args.layers.split(",") if x.strip()]
        tmp_ctx = tempfile.TemporaryDirectory() if not args.ckpt else None
        try:
            if args.ckpt:
                cfg, paths = resolve_layer_files(args.ckpt, layer_ids)
                report["source"] = "real_shards"
            else:
                cfg, paths = make_synthetic_moe_shards(Path(tmp_ctx.name), layer_ids, args.fmt,
                                                       num_experts=args.synth_experts)
                report["source"] = f"synthetic_{args.fmt}"

            torch.manual_seed(4090)
            n = args.tokens
            n_vid = int(n * 0.96)
            n_aud = int(n * 0.03)
            n_txt = n - n_vid - n_aud
            mods = torch.tensor([0] * n_vid + [1] * n_aud + [2] * n_txt, device=device)
            ctx = cur_magi2.ForwardContext(mods, n)
            rope = torch.randn(n, cfg.head_dim, device=device)
            hidden0 = torch.randn(n, cfg.hidden_size * cfg.mhc_config.num_stream, device=device, dtype=torch.bfloat16)

            runs = []
            ref_out = None
            if base_pkg is not None:
                from baseline_backend import stream as bst, weights as bw
                b_swap = bw.Swap(args.experts, args.chunk, True, True)
                # Warmup JIT on first layer only (unmeasured)
                bst.run_layer(paths[layer_ids[0]], layer_ids[0], hidden0.clone(), rope, ctx, cfg, b_swap)
                res, ref_out = run_layer_sweep("baseline", bst, bw, cfg, layer_ids, paths, b_swap,
                                               hidden0, rope, ctx, cold=args.cold, workers=args.workers)
                runs.append(res)

            c_swap = cur_weights.Swap(args.experts, args.chunk, True, True)
            cur_stream.run_layer(paths[layer_ids[0]], layer_ids[0], hidden0.clone(), rope, ctx, cfg, c_swap)
            res, got_out = run_layer_sweep("candidate", cur_stream, cur_weights, cfg, layer_ids, paths, c_swap,
                                           hidden0, rope, ctx, cold=args.cold, workers=args.workers)
            if ref_out is not None:
                res["parity"] = parity_metrics(ref_out, got_out)
                res["speedup_x"] = round(runs[0]["elapsed_s"] / res["elapsed_s"], 3) if res["elapsed_s"] > 0 else None
            runs.append(res)
            report["runs"] = runs
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
