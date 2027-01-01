"""Standalone command line interface for MAGI-2 (upstream MAGI-2-ComfyUI backend).

This file is self-contained so that the repository root only keeps Python modules that every
``cli_*.py`` shares (``assets.py``, ``compat.py``, ``media.py``, ``r2v.py``, ``resolution.py``).  Sections, in order:

1. **Upstream location** - puts ``ComfyUI/custom_nodes/MAGI-2-ComfyUI`` on ``sys.path`` (never
   edits it; bytecode writing is disabled so the pristine checkout stays clean).
2. **Model asset discovery** - shared ``assets.py`` locates weights/tokenizer/decoders/LoRAs under
   ``models/magi-2`` with multi-layout fallback.
3. **Runtime-only shims** - shared ``compat.py`` monkey-patches the untouched upstream backend for
   Qwen INT8 ConvRot, single-file ``ear_vae_44k.pyt`` and Wan2.2 ``.safetensors``.
4. **Generation orchestration** - I2V / R2V multi-reference / LoRA / guide audio, upstream automatic
   VRAM/RAM/NVMe tiering and the JSON report.
5. **Command line interface** - flat argument parsing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assets import (
    QWEN_TOKENIZER_FILES, TURBO_VAED_FILES, AssetCheck, AssetPaths,
    check_assets, default_model_root, discover_loras, parse_lora_specs, resolve_lora_path,
)
from media import load_guide_audio_file, save_mp4
import r2v

# Project sources are flat: this file's directory is the project root.
PROJECT_ROOT = Path(__file__).resolve().parent
GIB = 1024**3

# Keep __pycache__ out of the pristine upstream / ComfyUI trees when importing them at runtime.
sys.dont_write_bytecode = True


######################################################################################
# Upstream project location (ComfyUI/custom_nodes/MAGI-2-ComfyUI, never edited here)
######################################################################################

_env = os.environ.get("MAGI2_UPSTREAM_ROOT")
UPSTREAM_ROOT = Path(_env).expanduser().resolve() if _env else (PROJECT_ROOT / "ComfyUI" / "custom_nodes" / "MAGI-2-ComfyUI").resolve()
BACKEND_DIR = UPSTREAM_ROOT / "backend"
NATIVE_DIR = BACKEND_DIR / "native"
NATIVE_CONFIG = NATIVE_DIR / "magi2.json"


def ensure_upstream_path() -> Path:
    """Validate the upstream checkout and put it on sys.path for ``import backend``."""
    if not (BACKEND_DIR / "pipeline.py").is_file():
        raise FileNotFoundError(
            f"找不到上游项目 backend：{BACKEND_DIR}。请把 MAGI-2-ComfyUI 上游源码放在 "
            "ComfyUI/custom_nodes/MAGI-2-ComfyUI/ 下，或用环境变量 MAGI2_UPSTREAM_ROOT 指定位置。"
        )
    root = str(UPSTREAM_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return UPSTREAM_ROOT


UPSTREAM_ROOT = ensure_upstream_path()


######################################################################################
# Runtime-only shims for the pristine upstream backend (no upstream file is edited)
######################################################################################

from compat import AudioFileAdapter, as_audio_path, bind_int8_tensorwise
from resolution import resolve_dimensions
import compat
import resolution


def install_compat() -> None:
    """Apply all runtime shims once (shared ``compat.py``).  Upstream source files stay byte-identical."""
    compat.install_compat()


######################################################################################
# Generation orchestration (I2V / R2V / LoRA / guide audio / report)
######################################################################################

CACHE_MODES = ("Off (Exact)", "Fast (1.5x)", "Turbo (1.9x)")
SAMPLERS = ("unipc2_bh2_logsnr", "unipc2_bh2_shifted", "euler")
ATTENTION_BACKENDS = ("Auto", "Default", "Mamad Attention", "Kitchen Attention", "Spark", "Similar")


@dataclass
class GenerateSettings:
    image: str | None
    prompt: str
    output: str
    width: int
    height: int
    fps: float = 12.5
    seconds: float = 5.0
    steps: int = 8
    top_k: int = 8
    seed: int = 42
    sampler: str = "unipc2_bh2_logsnr"
    attention_backend: str = "Auto"
    cache_mode: str = "Off (Exact)"
    video_shift: float = 7.0
    audio_shift: float = 3.0
    tile_size: int = 0
    crf: int = 18
    audio_bitrate: str = "192k"
    model_root: str | None = None
    assets: dict[str, str | None] = field(default_factory=dict)
    report_json: str | None = None
    # R2V reference groups, in CLI order.  Entry forms:
    #   {"kind": "image", "path": ...}
    #   {"kind": "video", "path": ..., "include_audio": bool}
    #   {"kind": "video_audio", "video": ..., "audio": ...}
    #   {"kind": "audio", "path": ...}
    references: list[dict[str, Any]] = field(default_factory=list)
    # Upstream LoRA specs: {"path", "strength", "skip_layers", "first_step", "last_step"}
    loras: list[dict[str, Any]] = field(default_factory=list)
    # Optional custom soundtrack guide (the generated video follows this audio).
    guide_audio: str | None = None


def choose_attention_backend(requested: str = "Auto") -> str:
    if requested and requested != "Auto":
        return requested
    g = ""
    try:
        import torch

        if torch.cuda.is_available():
            g = torch.cuda.get_device_name(0).lower()
    except Exception:
        pass
    if any(tok in g for tok in (
        "rtx 30", "rtx 40", "rtx 50", "a100", "h100", "h200", "b100", "b200",
        "l40", "rtx a", "rtx 6000 ada", "rtx pro 6000", "rtx 5000 ada", "rtx 4000 ada",
    )):
        return "Mamad Attention"
    return "Default"


def _prep_environment() -> None:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")


def _reference_summary(ref_spec: dict | None, ref_latents: dict | None) -> dict[str, Any]:
    if not ref_spec:
        return {"count": 0, "groups": [], "images": 0, "videos": 0, "audios": 0}
    groups = ref_spec.get("groups", [])
    summary = {"count": len(groups), "groups": groups, "images": 0, "videos": 0, "audios": 0}
    if ref_latents is not None:
        summary["images"] = len(ref_latents.get("ref_images") or [])
        summary["videos"] = len(ref_latents.get("ref_videos") or [])
        summary["audios"] = len(ref_latents.get("ref_audios") or [])
    return summary


def generate(settings: GenerateSettings, *, print_fn=print) -> dict[str, Any]:
    """Run full generation (I2V / R2V / both, optional LoRA + guide audio). Returns a report."""

    t_all = time.time()
    if not settings.image and not settings.references:
        raise ValueError("至少需要 --image（首帧）或一个 R2V 参考素材（--ref-image / --ref-video / --ref-audio）")
    if settings.image:
        image_path = Path(settings.image).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"参考图不存在: {image_path}")
    else:
        image_path = None
    r2v.validate_files(settings.references)
    for lora in settings.loras:
        p = Path(lora["path"]).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"LoRA 文件不存在: {p}")
    if settings.guide_audio and not Path(settings.guide_audio).expanduser().is_file():
        raise FileNotFoundError(f"参考音频不存在: {settings.guide_audio}")

    overrides = {k: v for k, v in settings.assets.items() if v}
    chk = check_assets(settings.model_root, **overrides)
    if not chk.ok:
        missing = [
            name for name, value in (
                ("model", chk.paths.model), ("qwen", chk.paths.qwen),
                ("qwen_tokenizer", chk.paths.qwen_tokenizer), ("turbo_vae", chk.paths.turbo_vae),
                ("wan_vae", chk.paths.wan_vae), ("ear_vae", chk.paths.ear_vae),
                ("audio_stats", chk.paths.audio_stats),
            ) if value is None
        ]
        raise FileNotFoundError(f"模型目录 {chk.model_root} 缺少: {', '.join(missing)}")
    paths = chk.paths
    out_path = Path(settings.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _prep_environment()
    from backend import pipeline as pipe

    code_dir = pipe.NATIVE_CONFIG.parent
    pipe.ensure_magi2_imports(code_dir)
    install_compat()
    audio_arg = as_audio_path(paths.ear_vae)
    from backend.advisor import automatic_ram_gb

    attention = choose_attention_backend(settings.attention_backend)
    modes = (["i2v"] if image_path is not None else []) + (["r2v"] if settings.references else [])
    extras = (["lora"] if settings.loras else []) + (["guide_audio"] if settings.guide_audio else [])
    print_fn(
        f"[magi2] 模式: {'+'.join(modes + extras)} | 注意力后端: {attention} | 采样器: {settings.sampler}"
        f" | 文本编码器: {paths.qwen.name}",
        flush=True,
    )

    # ---- 0. reference groups (needed by the text encoder and by the sampler) -----------
    t_refs = 0.0
    reference_spec = r2v.chain_spec(settings.references, pipe.build_reference_spec) if settings.references else None
    ref_latents: dict | None = None

    # ---- 1. prompt embedding (+ R2V reference images/videos inside the text encoder) ---
    t0 = time.time()
    cond = pipe.encode_text(
        paths.qwen, settings.prompt, code_dir, tokenizer_override=str(paths.qwen_tokenizer),
        reference_groups=(reference_spec["groups"] if reference_spec else None),
    )
    t_text = time.time() - t0

    # ---- 2. R2V reference latents (Wan2.2 VAE for images/videos, ear-VAE for audio) ------
    if reference_spec is not None:
        t0 = time.time()
        ref_latents = pipe.encode_references(
            reference_spec, vae_path=paths.wan_vae, audio_decoder_path=audio_arg, code_dir=code_dir,
            audio_stats_override=str(paths.audio_stats),
        )
        t_refs = time.time() - t0
        print_fn(
            f"[magi2] R2V 参考素材已编码: images={len(ref_latents['ref_images'])}, "
            f"videos={len(ref_latents['ref_videos'])}, audios={len(ref_latents['ref_audios'])} ({t_refs:.1f}s)",
            flush=True,
        )

    # ---- 3. first frame latent (optional, I2V) -----------------------------------------
    t_frame = 0.0
    first_frame = None
    if image_path is not None:
        t0 = time.time()
        from PIL import Image

        with Image.open(image_path) as im:
            image = im.convert("RGB")
            first_frame = pipe.encode_first_frame(paths.wan_vae, image, settings.width, settings.height, code_dir)
        t_frame = time.time() - t0
        print_fn(
            f"[magi2] 首帧已编码: {settings.width}x{settings.height} -> latent {tuple(first_frame.shape)} ({t_frame:.1f}s)",
            flush=True,
        )

    # ---- 4. custom guide audio (clean prefix, video follows the sound) -----------------
    t_guide = 0.0
    guide = None
    if settings.guide_audio:
        t0 = time.time()
        audio_input = load_guide_audio_file(settings.guide_audio)
        guide = pipe.encode_guide_audio(
            audio_input, audio_arg, code_dir, audio_stats_override=str(paths.audio_stats),
        )
        t_guide = time.time() - t0
        dur = float(guide["waveform"].shape[-1]) / float(guide["sample_rate"])
        print_fn(
            f"[magi2] 参考音频已编码: {dur:.2f}s, {guide['latents'].shape[0]} 个 latent ({t_guide:.1f}s; "
            "前缀保持原声，视频动作跟随该声音)",
            flush=True,
        )

    if settings.loras:
        for i, lora in enumerate(settings.loras, 1):
            print_fn(
                f"[magi2] LoRA {i}: {Path(lora['path']).name} | strength={lora['strength']} | "
                f"skip_layers={lora['skip_layers']} | steps={lora['first_step']}..{lora['last_step'] or 'end'}",
                flush=True,
            )

    # ---- 5. denoising (upstream automatic tiering; upstream code untouched) -------------
    t0 = time.time()
    runtime_plan: dict[str, Any] = {}

    def _plan_cb(d: dict) -> None:
        runtime_plan.clear()
        runtime_plan.update(d)
        print_fn(
            f"[magi2] 运行时确认内存参数: vram_cache={d.get('vram_cache_gb')} GiB, "
            f"ram_cache={d.get('ram_cache_gb')} GiB, experts_per_batch={d.get('experts_per_batch')}, "
            f"token_chunk={d.get('token_chunk')}",
            flush=True,
        )

    import torch

    # Upstream automatic tiering: "Auto (Detect GPU)" lets resolve_swap() choose vram_cache,
    # experts_per_batch and token_chunk from the free card memory; the sampler trims vram_cache to
    # the actual token count (cache_that_fits).  ram_cache uses the upstream advisor's automatic
    # value (free host RAM minus the system reserve).
    ram_cache_gb = float(automatic_ram_gb())
    print_fn(
        f"[magi2] 内存分层: 上游自动（vram_preset=Auto (Detect GPU), ram_cache=自动 {ram_cache_gb:.1f} GiB）",
        flush=True,
    )
    swap = pipe.SwapConfig(
        vram_preset="Auto (Detect GPU)",
        ram_cache_gb=ram_cache_gb,
        keep_in_ram=False,
    )
    bundle = {
        "model_path": paths.model, "code_dir": code_dir, "swap": swap,
        "loras": list(settings.loras) if settings.loras else None,
    }
    samples = pipe.sample_latents(
        bundle, {"text": cond["text"]}, settings.width, settings.height, settings.seconds, settings.fps,
        settings.steps, settings.top_k, settings.seed,
        first_frame=first_frame, ref_latents=ref_latents, guide_audio=guide,
        cache_mode=settings.cache_mode, batch_size=1,
        sampler_name=settings.sampler, scheduler="magi2_shifted",
        video_shift=settings.video_shift, audio_shift=settings.audio_shift,
        attention_backend=attention, plan_cb=_plan_cb,
    )
    t_denoise = time.time() - t0
    # Grab the denoising peak now: decode_samples resets CUDA peak stats for its own stage.
    peak_vram = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    # ---- 6. decode + mux ---------------------------------------------------------------
    t0 = time.time()
    tile = int(settings.tile_size)
    images, audio, out_fps = pipe.decode_samples(
        samples, paths.turbo_vae, audio_arg, tile_size=tile,
        audio_stats_override=str(paths.audio_stats), clip_index=0,
    )
    t_decode = time.time() - t0
    t0 = time.time()
    wave = audio["waveform"][0]  # [2, S]
    save_mp4(
        images, wave, int(audio["sample_rate"]), float(out_fps), out_path,
        crf=settings.crf, audio_bitrate=settings.audio_bitrate,
    )
    t_mux = time.time() - t0

    peak_decode = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    report: dict[str, Any] = {
        "ok": True,
        "output": str(out_path),
        "modes": modes + extras,
        "image": str(image_path) if image_path is not None else None,
        "prompt": settings.prompt,
        "references": _reference_summary(reference_spec, ref_latents),
        "loras": list(settings.loras),
        "guide_audio": str(Path(settings.guide_audio).expanduser().resolve()) if settings.guide_audio else None,
        "width": settings.width,
        "height": settings.height,
        "fps": float(settings.fps),
        "seconds": float(settings.seconds),
        "steps": int(settings.steps),
        "seed": int(settings.seed),
        "sampler": settings.sampler,
        "attention_backend": attention,
        "cache_mode": settings.cache_mode,
        "frames": int(images.shape[0]),
        "audio_samples": int(wave.shape[-1]),
        "audio_sample_rate": int(audio["sample_rate"]),
        "timings_sec": {
            "text_encode": round(t_text, 2),
            "references_encode": round(t_refs, 2),
            "first_frame": round(t_frame, 2),
            "guide_audio_encode": round(t_guide, 2),
            "denoise": round(t_denoise, 2),
            "decode": round(t_decode, 2),
            "mux": round(t_mux, 2),
            "total": round(time.time() - t_all, 2),
        },
        "peak_vram_gib": round(peak_vram, 2),
        "peak_decode_vram_gib": round(peak_decode, 2),
        "assets": paths.as_dict(),
        "runtime_plan": runtime_plan,
        "triton_available": _triton_available(),
        "upstream_backend_modified": False,
    }
    print_fn(
        f"[magi2] 完成: {out_path} | {images.shape[0]} 帧 | {wave.shape[-1] / audio['sample_rate']:.2f}s 音频"
        f" | 去噪 {t_denoise:.1f}s | 解码 {t_decode:.1f}s | 总耗时 {report['timings_sec']['total']:.1f}s",
        flush=True,
    )
    if settings.report_json:
        rp = Path(settings.report_json).expanduser().resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print_fn(f"[magi2] 运行报告: {rp}", flush=True)
    return report


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False



######################################################################################
# Command line interface (generate)
######################################################################################



def _add_asset_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("模型文件（默认在 models/magi-2 下自动查找）")
    g.add_argument("--model-root", default=None, help="权重根目录，默认 <项目>/models/magi-2（或环境变量 MAGI2_MODEL_ROOT）")
    g.add_argument("--model", default=None, help="主扩散模型：magi2_qtip_2bit.safetensors 或分片目录")
    g.add_argument("--qwen", default=None, help="Qwen3.5-27B 量化文本编码器 safetensors")
    g.add_argument("--qwen-tokenizer", default=None, help="Qwen3.5-27B 分词器/config 目录（config.json + tokenizer.json 等）")
    g.add_argument("--turbo-vae", default=None, help="TurboVAED 目录（config.json + model.safetensors）")
    g.add_argument("--vae", default=None, help="Wan2.2 VAE（wan2.2_vae.safetensors 或 Wan2.2_VAE.pth），用于首帧编码")
    g.add_argument("--audio-decoder", default=None, help="εar-VAE 权重 ear_vae_44k.pyt 或其所在目录")
    g.add_argument("--audio-stats", default=None, help="audio_latent_stats.safetensors")


def _add_spec_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("生成规格")
    resolution.add_preset_args(g, default_preset="352p")
    g.add_argument("--fps", type=float, default=12.5, choices=(12.5, 25.0), help="帧率（12.5 或 25，默认 12.5）")
    g.add_argument("--seconds", type=float, default=5.0, help="时长秒数（默认 5.0）")
    g.add_argument("--steps", type=int, default=8, help="去噪步数（默认 8；4 步容易重影，不推荐）")
    g.add_argument("--top-k", type=int, default=8, help="MoE 每 token 激活专家数（默认 8）")
    g.add_argument("--sampler", default="unipc2_bh2_logsnr", choices=SAMPLERS, help="采样器（默认 unipc2_bh2_logsnr）")
    g.add_argument("--attention-backend", default="Auto", choices=ATTENTION_BACKENDS, help="注意力后端（默认 Auto：RTX 30/40/50 等用 Mamad，否则 Default）")
    g.add_argument("--cache-mode", default="Off (Exact)", choices=CACHE_MODES, help="步间缓存（默认 Exact；Fast/Turbo 会牺牲部分运动细节换速度）")
    g.add_argument("--video-shift", type=float, default=7.0, help="视频 shift（默认 7.0）")
    g.add_argument("--audio-shift", type=float, default=3.0, help="音频 shift（默认 3.0）")


def _add_interactive_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("R2V 多参考素材 / 自定义参考音频 / LoRA（均可选，按命令行出现顺序生效）")
    r2v.add_ref_args(g)
    g.add_argument("--guide-audio", metavar="PATH", default=None,
                   help="自定义参考音频/配乐：前缀保持原声、生成画面跟随该声音（wav/flac/ogg，自动重采样 44.1k 立体声，≤31s）")
    g.add_argument("--lora", dest="loras_raw", nargs="+", action="append", metavar="ARG", default=None,
                   help="加载并叠加 LoRA：PATH [STRENGTH=1.0 [SKIP_LAYERS=auto [FIRST_STEP=1 [LAST_STEP=0]]]]；"
                        "PATH 可写全路径或模型目录内文件名（如 magi2_dmd2_v3_4-6step_WIP_g0042.safetensors）；"
                        "可重复多次，例如 --lora a.safetensors 0.8 auto 1 0")


def _add_memory_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("解码")
    g.add_argument("--tile-size", type=int, default=0, help="TurboVAED 解码空间分块像素（默认 0 不分块；显存紧时可设 256/512）")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python cli_alisson.py",
        description="MAGI-2 独立图生视频 / R2V 多参考素材 CLI（不依赖 ComfyUI；显存 / 内存 / NVMe 三级权重分层）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python cli_alisson.py --image ref.png --prompt \"...\" --output out.mp4\n"
            "  python cli_alisson.py --ref-image a.png --ref-image b.png --prompt \"ref_1 meets ref_2 ...\" --preset 352p --output r2v.mp4\n"
            "  python cli_alisson.py --image ref.png --prompt \"...\" --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 1.0 auto 1 0 --output out.mp4\n"
        ),
    )
    _add_asset_args(p)
    _add_spec_args(p)
    _add_memory_args(p)
    gi = p.add_argument_group("输入输出")
    gi.add_argument("--image", default=None, help="首帧参考图路径（I2V，可选；与 R2V 参考素材可同时使用）")
    gi.add_argument("--prompt", default=None, help="提示词；也可用 --prompt-file")
    gi.add_argument("--prompt-file", default=None, help="提示词文本文件（UTF-8）")
    gi.add_argument("--output", required=True, help="输出 MP4 路径")
    gi.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    gi.add_argument("--crf", type=int, default=18, help="H.264 CRF（默认 18）")
    gi.add_argument("--audio-bitrate", default="192k", help="AAC 音频码率（默认 192k）")
    gi.add_argument("--report-json", default=None, help="把运行参数/耗时/显存峰值写成 JSON")
    _add_interactive_args(p)
    return p


def _asset_overrides(args: argparse.Namespace) -> dict[str, str | None]:
    return {
        "model": getattr(args, "model", None),
        "qwen": getattr(args, "qwen", None),
        "qwen_tokenizer": getattr(args, "qwen_tokenizer", None),
        "turbo_vae": getattr(args, "turbo_vae", None),
        "wan_vae": getattr(args, "vae", None),
        "ear_vae": getattr(args, "audio_decoder", None),
        "audio_stats": getattr(args, "audio_stats", None),
    }


def cmd_generate(args: argparse.Namespace) -> int:
    try:
        width, height = resolve_dimensions(args.preset, args.aspect_ratio, args.width, args.height)
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2
    if args.prompt and args.prompt_file:
        print("参数错误: --prompt 与 --prompt-file 只能给一个", file=sys.stderr)
        return 2
    if args.prompt_file:
        try:
            prompt = Path(args.prompt_file).expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            print(f"读取提示词文件失败: {exc}", file=sys.stderr)
            return 2
    else:
        prompt = (args.prompt or "").strip()
    if not prompt:
        print("参数错误: 需要非空 --prompt 或 --prompt-file", file=sys.stderr)
        return 2
    if args.steps < 1 or args.steps > 100:
        print("参数错误: --steps 需在 1..100", file=sys.stderr)
        return 2
    if args.seconds <= 0 or args.seconds > 30:
        print("参数错误: --seconds 需在 (0, 30]，本开源权重按最长 30s 使用", file=sys.stderr)
        return 2

    references = r2v.collect(args)
    if not args.image and not references:
        print("参数错误: 需要 --image（首帧 I2V）或至少一个 R2V 参考素材（--ref-image/--ref-video/--ref-audio）",
              file=sys.stderr)
        return 2
    if args.image and not Path(args.image).expanduser().is_file():
        print(f"文件错误: 首帧参考图不存在: {args.image}", file=sys.stderr)
        return 2
    try:
        r2v.validate_files(references)
    except FileNotFoundError as exc:
        print(f"文件错误: {exc}", file=sys.stderr)
        return 2
    if args.guide_audio and not Path(args.guide_audio).expanduser().is_file():
        print(f"文件错误: 参考音频不存在: {args.guide_audio}", file=sys.stderr)
        return 2
    lora_root = Path(args.model_root).expanduser() if args.model_root else default_model_root()
    try:
        loras = parse_lora_specs(getattr(args, "loras_raw", None), model_root=lora_root)
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2

    s = GenerateSettings(
        image=args.image, prompt=prompt, output=args.output, width=width, height=height,
        fps=args.fps, seconds=args.seconds, steps=args.steps, top_k=args.top_k, seed=args.seed,
        sampler=args.sampler, attention_backend=args.attention_backend, cache_mode=args.cache_mode,
        video_shift=args.video_shift, audio_shift=args.audio_shift, tile_size=args.tile_size,
        crf=args.crf, audio_bitrate=args.audio_bitrate, model_root=args.model_root,
        assets=_asset_overrides(args), report_json=args.report_json,
        references=references, loras=loras, guide_audio=args.guide_audio,
    )
    try:
        generate(s)
    except FileNotFoundError as exc:
        print(f"文件错误: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"参数/素材错误: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"运行失败: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
