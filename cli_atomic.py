"""Standalone CLI for the ComfyUI-MAGI2-Atomic upstream (AtomicBot-ai/ComfyUI-MAGI2-Atomic).

Flow: parse flat arguments -> validate -> prepare upstream backend -> encode text/references
-> first frame -> denoise -> decode + mux -> JSON report.

Upstream loading:
  - Adds ComfyUI/custom_nodes/ComfyUI-MAGI2-Atomic to sys.path and imports backend.pipeline directly.
  - Runtime-only shims come from shared compat.py (Qwen INT8 ConvRot, single-file ear_vae,
    Wan2.2 VAE safetensors + Qwen vision rotary); upstream source files stay byte-identical.
  - Memory tiering is fully delegated to the upstream backend (runner.cache_plan auto values).
  - Upstream has no guide-audio channel; --guide-audio is warned and ignored. LoRA uses PATH + STRENGTH only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from assets import asset_defaults, default_model_root
import common
import compat
import media
import r2v

sys.dont_write_bytecode = True

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

PROJECT_NAME = "ComfyUI-MAGI2-Atomic"
PROJECT_ROOT = Path(__file__).resolve().parent
COMFY_ROOT = PROJECT_ROOT / "ComfyUI"
UPSTREAM_DIR = COMFY_ROOT / "custom_nodes" / "ComfyUI-MAGI2-Atomic"
MODEL_ROOT = default_model_root()
DEFAULTS = asset_defaults(MODEL_ROOT)
GIB = common.GIB

GEN_DEFAULTS = {
    **common.COMMON_DEFAULTS,
    "seconds": 1.0,
    "steps": 2,
    "sampler": "euler",
    "scheduler": "magi2_shifted",
}
IGNORED_OPTIONS = ("model_root", "quality", "bits", "tier_mode", "vram_gb", "ram_gb", "trunk_layers")
ATTENTION_MODES = {
    "Default": "Default",
    "Flash": "Flash H8",
    "SageAttention": "SageAttention",
    "Sol Sparse": "Sol Sparse",
    "Spark": "Spark",
}


# --------------------------------------------------------------------------------------
# Backend loading
# --------------------------------------------------------------------------------------

def _load_backend():
    """Import the pristine Atomic backend and apply shared runtime shims."""
    if str(UPSTREAM_DIR) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_DIR))
    import torch

    torch.backends.cudnn.benchmark = False
    from backend import paths, pipeline

    compat.install_compat(visual_rotary=True)
    return paths, pipeline


def _read_prompt(args: argparse.Namespace) -> str:
    return common.read_prompt(args)


# --------------------------------------------------------------------------------------
# Command line interface
# --------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli_atomic.py",
        description="ComfyUI-MAGI2-Atomic 独立命令行（不使用 ComfyUI 服务；调用其 backend 管线）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python cli_atomic.py --image ref.png --prompt \"...\" --preset 352p --output out.mp4\n"
            "  python cli_atomic.py --image ref.png --prompt \"...\" --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 0.8 --output out.mp4\n"
        ),
    )
    common.add_common_args(
        p, defaults=GEN_DEFAULTS, lora_note="上游 Atomic LoRA 加载器只使用 PATH 与 STRENGTH",
        attention_modes=ATTENTION_MODES,
    )
    return p


# --------------------------------------------------------------------------------------
# Validation / generation
# --------------------------------------------------------------------------------------

def _validate_args(args: argparse.Namespace) -> dict[str, Any]:
    common.warn_ignored_options(args, PROJECT_NAME, IGNORED_OPTIONS)
    if args.guide_audio:
        common.warn_unsupported("--guide-audio", PROJECT_NAME)
        args.guide_audio = None
    args.attention_backend = common.resolve_attention_backend(args.attention_backend, PROJECT_NAME, ATTENTION_MODES)
    cfg = common.resolve_common_args(args)
    common.warn_ignored_lora_fields(cfg["lora_specs"], PROJECT_NAME)
    return cfg


def _generate(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full generation (I2V / R2V, optional LoRA). Returns the report."""
    t_all = time.time()
    width, height = cfg["width"], cfg["height"]
    prompt = cfg["prompt"]
    references = cfg["references"]
    lora_specs = cfg["lora_specs"]

    paths, pipeline = _load_backend()
    model_paths = common.resolve_model_paths(args, DEFAULTS)
    import torch
    from PIL import Image
    from backend import w4a8_ops
    import runner

    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    code_dir = paths.find_magi2_code_dir()

    # ---- 0. reference spec ----
    reference_spec = r2v.chain_spec(references, pipeline.build_reference_spec) if references else None
    ref_latents = None

    # ---- 1. text encoder ----
    t0 = time.time()
    if reference_spec is not None:
        cond = pipeline.encode_text(
            Path(model_paths["qwen"]), prompt, code_dir, tokenizer_override=model_paths["tokenizer"],
            reference_groups=reference_spec["groups"],
        )
    else:
        cond = pipeline.encode_text_batch(
            Path(model_paths["qwen"]), [prompt], code_dir, tokenizer_override=model_paths["tokenizer"]
        )
    t_text = time.time() - t0

    # ---- 2. reference latents ----
    t_refs = 0.0
    if reference_spec is not None:
        t0 = time.time()
        ref_latents = pipeline.encode_references(
            reference_spec, vae_path=Path(model_paths["wan_vae"]), audio_decoder_path=Path(model_paths["ear_vae"]),
            code_dir=code_dir, audio_stats_override=model_paths["audio_stats"],
        )
        t_refs = time.time() - t0

    # ---- 3. first frame ----
    t_frame = 0.0
    first_frame = None
    t0 = time.time()
    if args.image:
        first_frame = pipeline.encode_first_frame(
            Path(model_paths["wan_vae"]), Image.open(args.image).convert("RGB"), width, height, code_dir
        )
    t_frame = time.time() - t0

    # ---- 4. memory plan (upstream automatic values) ----
    device = pipeline.get_device()
    texts = cond.get("texts") or [cond["text"]]
    tail = int(float(args.fps) == 25.0)
    t_lat = 1 + max(0, math.ceil((args.seconds * args.fps - 1 - tail - 1e-6) / 4))
    audio_lat = math.ceil((1 + 4 * (t_lat - 1) + tail) / args.fps * 44100 / 1024)
    ntokens = sum(t_lat * (width // 16) * (height // 16) + audio_lat + x.shape[0] for x in texts)
    free_vram = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else 0
    ram_gb, vram_gb = runner.cache_plan(-1, -1, w4a8_ops._mem_available_bytes(), free_vram, ntokens)
    swap = pipeline.SwapConfig(
        vram_preset="Manual",
        experts_per_batch=128,
        token_chunk=1024,
        prefetch=True,
        fast_grouped_mm=True,
        ram_cache_gb=ram_gb,
        vram_cache_gb=vram_gb,
        direct_io=True,
    )
    bundle = {"model_path": Path(model_paths["main_model"]), "code_dir": code_dir, "swap": swap, "pinned_cache_gib": 0}
    if lora_specs:
        bundle["loras"] = [{"path": s["path"], "strength": float(s["strength"])} for s in lora_specs]

    # ---- 5. denoise ----
    t0 = time.time()
    samples = pipeline.sample_latents(
        bundle,
        cond,
        width=width,
        height=height,
        seconds=args.seconds,
        fps=args.fps,
        steps=args.steps,
        top_k=args.top_k,
        seed=args.seed,
        first_frame=first_frame,
        ref_latents=ref_latents,
        sampler_name=args.sampler,
        scheduler=args.scheduler,
        video_shift=args.video_shift,
        audio_shift=args.audio_shift,
        attention_backend=ATTENTION_MODES[args.attention_backend],
        cache_mode=args.cache_mode,
    )
    t_denoise = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    # ---- 6. decode + mux ----
    t0 = time.time()
    images, audio, out_fps = pipeline.decode_samples(
        samples,
        Path(model_paths["turbo_vae"]),
        Path(model_paths["ear_vae"]),
        tile_size=args.tile_size,
        audio_stats_override=model_paths["audio_stats"],
    )
    t_decode = time.time() - t0
    t0 = time.time()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wave = audio["waveform"][0].float().cpu().numpy().T
    media.save_mp4(images, wave, int(audio["sample_rate"]), float(out_fps), out_path,
                   crf=args.crf, audio_bitrate=args.audio_bitrate)
    t_mux = time.time() - t0

    # ---- 7. report ----
    report = {
        "project": PROJECT_NAME,
        "prompt": prompt,
        "image": args.image,
        "references": r2v.counts(references),
        "width": width, "height": height, "fps": args.fps, "seconds": args.seconds,
        "steps": args.steps, "seed": args.seed, "sampler": args.sampler, "scheduler": args.scheduler,
        "attention_backend": args.attention_backend, "cache_mode": args.cache_mode,
        "vram_cache_gb": round(vram_gb, 1), "ram_cache_gb": round(ram_gb, 1),
        "loras": [{"path": s["path"], "strength": s["strength"]} for s in lora_specs] or None,
        "timings_sec": {
            "text_sec": round(t_text, 2),
            "references_sec": round(t_refs, 2),
            "first_frame_sec": round(t_frame, 2),
            "denoise_sec": round(t_denoise, 2),
            "decode_sec": round(t_decode, 2),
            "mux_sec": round(t_mux, 2),
            "total_sec": round(time.time() - t_all, 2),
        },
        "peak_vram_gib": round(peak_vram, 2),
        "output": str(out_path.resolve()),
    }
    print(json.dumps({"project": report["project"], "timings_sec": report["timings_sec"],
                      "peak_vram_gib": report["peak_vram_gib"]}, ensure_ascii=False))
    return report


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        cfg = _validate_args(args)
        report = _generate(args, cfg)
    except FileNotFoundError as exc:
        print(f"文件错误: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"运行失败: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    report_path = common.write_report(report, args.report_json)
    if report_path is not None:
        print(f"[report] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
