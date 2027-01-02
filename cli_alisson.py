"""Standalone CLI for MAGI-2 (upstream MAGI-2-ComfyUI backend).

Flow: parse flat arguments -> validate -> prepare upstream backend -> encode text/references
-> first frame / guide audio -> denoise -> decode + mux -> JSON report.

Upstream loading:
  - Adds ComfyUI/custom_nodes/MAGI-2-ComfyUI to sys.path and imports backend.pipeline directly.
  - Runtime-only shims come from shared compat.py (Qwen INT8 ConvRot, single-file ear_vae,
    Wan2.2 VAE safetensors); upstream source files stay byte-identical.
  - Memory tiering is fully delegated to the upstream backend (SwapConfig auto + automatic_ram_gb).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

from assets import (
    QWEN_TOKENIZER_FILES, TURBO_VAED_FILES, asset_defaults, check_assets, default_model_root,
    discover_loras, parse_lora_specs,
)
from compat import AudioFileAdapter, as_audio_path, bind_int8_tensorwise
from media import load_guide_audio_file
import common
import compat
import media
import r2v

sys.dont_write_bytecode = True

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

PROJECT_NAME = "MAGI-2-ComfyUI"
PROJECT_ROOT = Path(__file__).resolve().parent
COMFY_ROOT = PROJECT_ROOT / "ComfyUI"
_env_upstream = os.environ.get("MAGI2_UPSTREAM_ROOT")
UPSTREAM_DIR = (
    Path(_env_upstream).expanduser().resolve()
    if _env_upstream
    else (COMFY_ROOT / "custom_nodes" / "MAGI-2-ComfyUI").resolve()
)
MODEL_ROOT = default_model_root()
DEFAULTS = asset_defaults(MODEL_ROOT)
GIB = common.GIB

GEN_DEFAULTS = {
    **common.COMMON_DEFAULTS,
    "fps": 12.5,
    "seconds": 5.0,
    "steps": 8,
    "sampler": "unipc2_bh2_logsnr",
    "scheduler": "magi2_shifted",
    "attention_backend": "Auto",
}
IGNORED_OPTIONS = ("quality", "bits", "tier_mode", "vram_gb", "ram_gb", "trunk_layers")


# --------------------------------------------------------------------------------------
# Backend loading / runtime shims
# --------------------------------------------------------------------------------------

def ensure_upstream_path() -> Path:
    """Validate the upstream checkout and put it on sys.path for ``import backend``."""
    backend_dir = UPSTREAM_DIR / "backend"
    if not (backend_dir / "pipeline.py").is_file():
        raise FileNotFoundError(
            f"找不到上游项目 backend：{backend_dir}。请把 MAGI-2-ComfyUI 上游源码放在 "
            "ComfyUI/custom_nodes/MAGI-2-ComfyUI/ 下，或用环境变量 MAGI2_UPSTREAM_ROOT 指定位置。"
        )
    root = str(UPSTREAM_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)
    return UPSTREAM_DIR


UPSTREAM_DIR = ensure_upstream_path()


def install_compat() -> None:
    """Apply all runtime shims once (shared ``compat.py``). Upstream source files stay byte-identical."""
    compat.install_compat()


def _load_backend():
    """Import the pristine backend pipeline, prepare its native code and install shared shims."""
    from backend import pipeline as pipe

    pipe.ensure_magi2_imports(pipe.NATIVE_CONFIG.parent)
    install_compat()
    return pipe


def _read_prompt(args: argparse.Namespace) -> str:
    return common.read_prompt(args)


def _prep_environment() -> None:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")


def _choose_attention_backend(requested: str = "Auto") -> str:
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


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


# --------------------------------------------------------------------------------------
# Command line interface
# --------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli_alisson.py",
        description="MAGI-2 独立图生视频 / R2V 多参考素材 CLI（不依赖 ComfyUI；显存 / 内存 / NVMe 三级权重分层）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python cli_alisson.py --image ref.png --prompt \"...\" --output out.mp4\n"
            "  python cli_alisson.py --ref-image a.png --ref-image b.png --prompt \"ref_1 meets ref_2 ...\" --preset 352p --output r2v.mp4\n"
            "  python cli_alisson.py --image ref.png --prompt \"...\" --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 1.0 auto 1 0 --output out.mp4\n"
        ),
    )
    common.add_common_args(p, defaults=GEN_DEFAULTS)
    return p


# --------------------------------------------------------------------------------------
# Validation / generation
# --------------------------------------------------------------------------------------

def _validate_args(args: argparse.Namespace) -> dict[str, Any]:
    common.warn_ignored_options(args, PROJECT_NAME, IGNORED_OPTIONS)
    cfg = common.resolve_common_args(args, model_root=args.model_root)
    if args.steps < 1 or args.steps > 100:
        raise ValueError("--steps 需在 1..100")
    if args.seconds <= 0 or args.seconds > 30:
        raise ValueError("--seconds 需在 (0, 30]，本开源权重按最长 30s 使用")
    if not args.image and not cfg["references"]:
        raise ValueError("需要 --image（首帧 I2V）或至少一个 R2V 参考素材（--ref-image/--ref-video/--ref-audio）")
    if args.guide_audio and not Path(args.guide_audio).expanduser().is_file():
        raise FileNotFoundError(f"参考音频不存在: {args.guide_audio}")
    return cfg


def _asset_overrides(args: argparse.Namespace) -> dict[str, str | None]:
    return {
        "model": args.main_model,
        "qwen": args.qwen,
        "qwen_tokenizer": args.tokenizer,
        "turbo_vae": args.turbo_vae,
        "wan_vae": args.wan_vae,
        "ear_vae": args.ear_vae,
        "audio_stats": args.audio_stats,
    }


def _generate(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full generation (I2V / R2V / both, optional LoRA + guide audio). Returns the report."""
    t_all = time.time()
    width, height = cfg["width"], cfg["height"]
    prompt = cfg["prompt"]
    references = cfg["references"]
    lora_specs = cfg["lora_specs"]
    guide_audio = args.guide_audio
    image_path = Path(args.image).expanduser().resolve() if args.image else None

    overrides = {k: v for k, v in _asset_overrides(args).items() if v}
    chk = check_assets(args.model_root, **overrides)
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
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _prep_environment()
    pipe = _load_backend()
    code_dir = pipe.NATIVE_CONFIG.parent
    audio_arg = as_audio_path(paths.ear_vae)
    from backend.advisor import automatic_ram_gb

    attention = _choose_attention_backend(args.attention_backend)
    modes = (["i2v"] if image_path is not None else []) + (["r2v"] if references else [])
    extras = (["lora"] if lora_specs else []) + (["guide_audio"] if guide_audio else [])
    print(
        f"[magi2] 模式: {'+'.join(modes + extras)} | 注意力后端: {attention} | 采样器: {args.sampler}"
        f" | 文本编码器: {paths.qwen.name}",
        flush=True,
    )

    # ---- 0. reference spec ----
    t_refs = 0.0
    reference_spec = r2v.chain_spec(references, pipe.build_reference_spec) if references else None
    ref_latents: dict | None = None

    # ---- 1. text encoder ----
    t0 = time.time()
    cond = pipe.encode_text(
        paths.qwen, prompt, code_dir, tokenizer_override=str(paths.qwen_tokenizer),
        reference_groups=(reference_spec["groups"] if reference_spec else None),
    )
    t_text = time.time() - t0

    # ---- 2. reference latents ----
    if reference_spec is not None:
        t0 = time.time()
        ref_latents = pipe.encode_references(
            reference_spec, vae_path=paths.wan_vae, audio_decoder_path=audio_arg, code_dir=code_dir,
            audio_stats_override=str(paths.audio_stats),
        )
        t_refs = time.time() - t0
        print(
            f"[magi2] R2V 参考素材已编码: images={len(ref_latents['ref_images'])}, "
            f"videos={len(ref_latents['ref_videos'])}, audios={len(ref_latents['ref_audios'])} ({t_refs:.1f}s)",
            flush=True,
        )

    # ---- 3. first frame ----
    t_frame = 0.0
    first_frame = None
    if image_path is not None:
        t0 = time.time()
        from PIL import Image

        with Image.open(image_path) as im:
            image = im.convert("RGB")
            first_frame = pipe.encode_first_frame(paths.wan_vae, image, width, height, code_dir)
        t_frame = time.time() - t0
        print(
            f"[magi2] 首帧已编码: {width}x{height} -> latent {tuple(first_frame.shape)} ({t_frame:.1f}s)",
            flush=True,
        )

    # ---- 4. guide audio ----
    t_guide = 0.0
    guide = None
    if guide_audio:
        t0 = time.time()
        guide_input = load_guide_audio_file(guide_audio)
        guide = pipe.encode_guide_audio(
            guide_input, audio_arg, code_dir, audio_stats_override=str(paths.audio_stats),
        )
        t_guide = time.time() - t0
        dur = float(guide["waveform"].shape[-1]) / float(guide["sample_rate"])
        print(
            f"[magi2] 参考音频已编码: {dur:.2f}s, {guide['latents'].shape[0]} 个 latent ({t_guide:.1f}s; "
            "前缀保持原声，视频动作跟随该声音)",
            flush=True,
        )

    if lora_specs:
        for i, lora in enumerate(lora_specs, 1):
            print(
                f"[magi2] LoRA {i}: {Path(lora['path']).name} | strength={lora['strength']} | "
                f"skip_layers={lora['skip_layers']} | steps={lora['first_step']}..{lora['last_step'] or 'end'}",
                flush=True,
            )

    # ---- 5. denoise ----
    t0 = time.time()
    runtime_plan: dict[str, Any] = {}

    def _plan_cb(d: dict) -> None:
        runtime_plan.clear()
        runtime_plan.update(d)
        print(
            f"[magi2] 运行时确认内存参数: vram_cache={d.get('vram_cache_gb')} GiB, "
            f"ram_cache={d.get('ram_cache_gb')} GiB, experts_per_batch={d.get('experts_per_batch')}, "
            f"token_chunk={d.get('token_chunk')}",
            flush=True,
        )

    import torch

    # Upstream automatic tiering: "Auto (Detect GPU)" lets resolve_swap() choose vram_cache,
    # experts_per_batch and token_chunk from the free card memory; the sampler trims vram_cache to
    # the actual token count (cache_that_fits). ram_cache uses the upstream advisor's automatic
    # value (free host RAM minus the system reserve).
    ram_cache_gb = float(automatic_ram_gb())
    print(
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
        "loras": list(lora_specs) if lora_specs else None,
    }
    samples = pipe.sample_latents(
        bundle, {"text": cond["text"]}, width, height, args.seconds, args.fps,
        args.steps, args.top_k, args.seed,
        first_frame=first_frame, ref_latents=ref_latents, guide_audio=guide,
        cache_mode=args.cache_mode, batch_size=1,
        sampler_name=args.sampler, scheduler=args.scheduler,
        video_shift=args.video_shift, audio_shift=args.audio_shift,
        attention_backend=attention, plan_cb=_plan_cb,
    )
    t_denoise = time.time() - t0
    # Grab the denoising peak now: decode_samples resets CUDA peak stats for its own stage.
    peak_vram = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    # ---- 6. decode + mux ----
    t0 = time.time()
    images, audio, out_fps = pipe.decode_samples(
        samples, paths.turbo_vae, audio_arg, tile_size=int(args.tile_size),
        audio_stats_override=str(paths.audio_stats), clip_index=0,
    )
    t_decode = time.time() - t0
    t0 = time.time()
    wave = audio["waveform"][0]  # [2, S]
    media.save_mp4(
        images, wave, int(audio["sample_rate"]), float(out_fps), out_path,
        crf=args.crf, audio_bitrate=args.audio_bitrate,
    )
    t_mux = time.time() - t0

    peak_decode = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    # ---- 7. report ----
    report: dict[str, Any] = {
        "project": PROJECT_NAME,
        "ok": True,
        "output": str(out_path),
        "modes": modes + extras,
        "image": str(image_path) if image_path is not None else None,
        "prompt": prompt,
        "references": _reference_summary(reference_spec, ref_latents),
        "loras": list(lora_specs),
        "guide_audio": str(Path(guide_audio).expanduser().resolve()) if guide_audio else None,
        "width": width,
        "height": height,
        "fps": float(args.fps),
        "seconds": float(args.seconds),
        "steps": int(args.steps),
        "seed": int(args.seed),
        "sampler": args.sampler,
        "attention_backend": attention,
        "cache_mode": args.cache_mode,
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
    print(
        f"[magi2] 完成: {out_path} | {images.shape[0]} 帧 | {wave.shape[-1] / audio['sample_rate']:.2f}s 音频"
        f" | 去噪 {t_denoise:.1f}s | 解码 {t_decode:.1f}s | 总耗时 {report['timings_sec']['total']:.1f}s",
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
