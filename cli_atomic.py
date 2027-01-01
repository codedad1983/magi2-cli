"""Standalone CLI for the ComfyUI-MAGI2-Atomic upstream (AtomicBot-ai/ComfyUI-MAGI2-Atomic).

Drives Atomic's own backend/ pipeline + nodes' call pattern without ComfyUI or a server.
Runtime-only shims from the shared ``compat.py`` for the checkpoints available in this project
(never edits upstream files):
  - Qwen3.5-27B ``int8_tensorwise`` + ConvRot text encoder (Atomic's binder ignores the convrot flag);
  - Wan2.2 VAE ``.safetensors`` file;
  - single-file ``ear_vae_44k.pyt``;
  - Qwen3.5 vision ``rotary_emb`` rebuild on newer transformers.

Examples:
  python cli_atomic.py --prompt "..." --width 640 --height 352 --seconds 1 --steps 2 --output out.mp4
  python cli_atomic.py --image ref.png --prompt "..." --output out.mp4 --report-json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from assets import asset_defaults, default_model_root, parse_lora_specs
import compat
import resolution
import r2v

ROOT = Path(__file__).resolve().parent
ATOMIC_ROOT = ROOT / "ComfyUI" / "custom_nodes" / "ComfyUI-MAGI2-Atomic"
MODELS = default_model_root()
DEFAULTS = asset_defaults(MODELS)


def _import_atomic():
    if str(ATOMIC_ROOT) not in sys.path:
        sys.path.insert(0, str(ATOMIC_ROOT))
    import torch

    torch.backends.cudnn.benchmark = False
    from backend import paths, pipeline

    return paths, pipeline


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli_atomic.py",
        description="ComfyUI-MAGI2-Atomic 独立命令行（不使用 ComfyUI 服务；调用其 backend 管线）",
    )
    p.add_argument("--prompt", default=None, help="提示词；也可用 --prompt-file")
    p.add_argument("--prompt-file", default=None, help="提示词文本文件（UTF-8）")
    p.add_argument("--image", default=None, help="可选首帧图（I2V）")
    _g = p.add_argument_group("R2V 多参考素材（可选，按命令行顺序分配 ref_N 槽位）")
    r2v.add_ref_args(_g)
    _l = p.add_argument_group("LoRA / 自定义参考音频（可选）")
    _l.add_argument("--lora", dest="loras_raw", nargs="+", action="append", metavar="ARG", default=None,
                    help="加载并叠加 LoRA：PATH [STRENGTH=1.0 [SKIP_LAYERS=auto [FIRST_STEP=1 [LAST_STEP=0]]]]；"
                         "上游 Atomic LoRA 加载器只使用 PATH 与 STRENGTH；可重复多次")
    _l.add_argument("--guide-audio", metavar="PATH", default=None,
                    help="自定义参考音频（本上游不支持，传入会报错）")
    _res = p.add_argument_group("分辨率")
    resolution.add_preset_args(_res, default_preset="352p")
    p.add_argument("--fps", type=float, default=12.5)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="magi2_shifted")
    p.add_argument("--attention-backend", default="Default")
    p.add_argument("--cache-mode", default="Off (Exact)")
    p.add_argument("--tile-size", type=int, default=0)
    p.add_argument("--output", required=True)
    p.add_argument("--report-json", default=None)
    p.add_argument("--main-model", default=str(DEFAULTS["main_model"]))
    p.add_argument("--qwen", default=str(DEFAULTS["qwen"]))
    p.add_argument("--tokenizer", default=str(DEFAULTS["tokenizer"]))
    p.add_argument("--wan-vae", default=str(DEFAULTS["wan_vae"]))
    p.add_argument("--turbo-vae", default=str(DEFAULTS["turbo_vae"]))
    p.add_argument("--ear-vae", default=str(DEFAULTS["ear_vae"]))
    p.add_argument("--audio-stats", default=str(DEFAULTS["audio_stats"]))
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--audio-bitrate", default="192k")
    return p


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt and args.prompt_file:
        raise ValueError("--prompt 与 --prompt-file 只能给一个")
    if args.prompt_file:
        try:
            prompt = Path(args.prompt_file).expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"读取提示词文件失败: {exc}") from None
    else:
        prompt = (args.prompt or "").strip()
    if not prompt:
        raise ValueError("需要非空 --prompt 或 --prompt-file")
    return prompt


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        width, height = resolution.resolve_dimensions(args.preset, args.aspect_ratio, args.width, args.height)
        prompt = _read_prompt(args)
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2
    if args.guide_audio:
        print("参数错误: ComfyUI-MAGI2-Atomic 上游不支持 --guide-audio（无 guide audio 条件通道）", file=sys.stderr)
        return 2
    try:
        lora_specs = parse_lora_specs(args.loras_raw, model_root=default_model_root())
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2
    for i, spec in enumerate(lora_specs, 1):
        if str(spec["skip_layers"]).lower() not in ("", "auto", "none") or spec["first_step"] != 1 or spec["last_step"]:
            print(f"提示: 第 {i} 个 LoRA 的 SKIP_LAYERS/步数范围在 Atomic 上游不受支持，仅应用 PATH 与 STRENGTH",
                  file=sys.stderr)
    paths, pipeline = _import_atomic()
    compat.install_compat(visual_rotary=True)
    import torch
    from PIL import Image
    from backend import w4a8_ops
    import runner

    sys.path.insert(0, str(ROOT))
    import media

    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    code_dir = paths.find_magi2_code_dir()
    timings = {}
    t_all = time.time()

    references = r2v.collect(args)
    try:
        r2v.validate_files(references)
    except FileNotFoundError as exc:
        print(f"文件错误: {exc}", file=sys.stderr)
        return 2
    reference_spec = None
    ref_latents = None
    if references:
        reference_spec = r2v.chain_spec(references, pipeline.build_reference_spec)

    t0 = time.time()
    if reference_spec is not None:
        cond = pipeline.encode_text(
            Path(args.qwen), prompt, code_dir, tokenizer_override=args.tokenizer,
            reference_groups=reference_spec["groups"],
        )
    else:
        cond = pipeline.encode_text_batch(
            Path(args.qwen), [prompt], code_dir, tokenizer_override=args.tokenizer
        )
    timings["text_sec"] = round(time.time() - t0, 2)

    if reference_spec is not None:
        t0 = time.time()
        ref_latents = pipeline.encode_references(
            reference_spec, vae_path=Path(args.wan_vae), audio_decoder_path=Path(args.ear_vae),
            code_dir=code_dir, audio_stats_override=args.audio_stats,
        )
        timings["references_sec"] = round(time.time() - t0, 2)

    first_frame = None
    t0 = time.time()
    if args.image:
        first_frame = pipeline.encode_first_frame(
            Path(args.wan_vae), Image.open(args.image).convert("RGB"), width, height, code_dir
        )
    timings["first_frame_sec"] = round(time.time() - t0, 2)

    # 内存分层交给上游 Atomic 自己的自动规划（与上游节点默认 ram_cache_gib=-1 / vram_cache_gib=-1 一致）。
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
    bundle = {"model_path": Path(args.main_model), "code_dir": code_dir, "swap": swap, "pinned_cache_gib": 0}
    if lora_specs:
        bundle["loras"] = [{"path": s["path"], "strength": float(s["strength"])} for s in lora_specs]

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
        video_shift=7.0,
        audio_shift=3.0,
        attention_backend=args.attention_backend,
        cache_mode=args.cache_mode,
    )
    timings["denoise_sec"] = round(time.time() - t0, 2)
    peak_vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0

    t0 = time.time()
    images, audio, fps = pipeline.decode_samples(
        samples,
        Path(args.turbo_vae),
        Path(args.ear_vae),
        tile_size=args.tile_size,
        audio_stats_override=args.audio_stats,
    )
    timings["decode_sec"] = round(time.time() - t0, 2)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    waveform = audio["waveform"][0].float().cpu().numpy().T
    media.save_mp4(images, waveform, int(audio["sample_rate"]), float(fps), out,
                   crf=args.crf, audio_bitrate=args.audio_bitrate)
    timings["total_sec"] = round(time.time() - t_all, 2)

    report = {
        "project": "ComfyUI-MAGI2-Atomic",
        "upstream_commit": "b0d7d29b",
        "prompt": prompt,
        "image": args.image,
        "references": r2v.counts(references),
        "width": width, "height": height, "fps": args.fps, "seconds": args.seconds,
        "steps": args.steps, "seed": args.seed, "sampler": args.sampler, "scheduler": args.scheduler,
        "attention_backend": args.attention_backend, "cache_mode": args.cache_mode,
        "vram_cache_gb": round(vram_gb, 1), "ram_cache_gb": round(ram_gb, 1),
        "loras": [{"path": s["path"], "strength": s["strength"]} for s in lora_specs] or None,
        "timings_sec": timings, "peak_vram_gib": round(peak_vram, 2),
        "output": str(out.resolve()),
    }
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"project": report["project"], "timings_sec": timings, "peak_vram_gib": report["peak_vram_gib"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
