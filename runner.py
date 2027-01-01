"""Generation orchestration for I2V / R2V / LoRA / guide audio on the pristine upstream backend."""

from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from upstream import ensure_upstream_path
from assets import AssetCheck, check_assets
from media import save_mp4
from tiering import (
    GIB, Hardware, MemoryPlan, PlanRequest, detect_hardware, load_inventory, plan_memory,
)

ensure_upstream_path()

# Same presets as the upstream reference CLI; width/height may be overridden explicitly.
PRESETS: dict[str, dict[str, tuple[int, int]]] = {
    "352p": {"16:9": (640, 352), "9:16": (352, 640), "4:3": (512, 384), "3:4": (384, 512), "1:1": (448, 448), "21:9": (768, 320)},
    "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (768, 576), "3:4": (576, 768), "1:1": (672, 672), "21:9": (1024, 432)},
    "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1104, 832), "3:4": (832, 1104), "1:1": (960, 960), "21:9": (1472, 624)},
}
CACHE_MODES = ("Off (Exact)", "Fast (1.5x)", "Turbo (1.9x)")
SAMPLERS = ("unipc2_bh2_logsnr", "unipc2_bh2_shifted", "euler")
ATTENTION_BACKENDS = ("Auto", "Default", "Mamad Attention", "Kitchen Attention", "Spark", "Similar")


class AssetsMissingError(RuntimeError):
    def __init__(self, check: AssetCheck):
        self.check = check
        super().__init__("缺少模型文件: " + ", ".join(m.id for m in check.missing))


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
    tile_size: int = -1
    use_triton: bool = True
    prefetch: bool = True
    direct_io: bool = True
    vram_cache_gb: float | None = None
    ram_cache_gb: float | None = None
    experts_per_batch: int | None = None
    token_chunk: int | None = None
    crf: int = 18
    audio_bitrate: str = "192k"
    prompt_tokens: int = 96
    nvme_gbps: float = 6.0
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


def resolve_dimensions(preset: str, aspect: str, width: int, height: int) -> tuple[int, int]:
    if width > 0 and height > 0:
        w, h = int(width), int(height)
    elif width > 0 or height > 0:
        raise ValueError("--width 与 --height 必须同时提供，或同时留空使用 --preset/--aspect-ratio")
    else:
        if preset not in PRESETS:
            raise ValueError(f"未知 --preset {preset!r}，可选 {list(PRESETS)}")
        if aspect not in PRESETS[preset]:
            raise ValueError(f"未知 --aspect-ratio {aspect!r}，可选 {list(PRESETS[preset])}")
        w, h = PRESETS[preset][aspect]
    if w <= 0 or h <= 0 or w % 16 or h % 16:
        raise ValueError(f"width/height 必须是 16 的正整数倍（Wan2.2 VAE 下采样要求），当前 {w}x{h}")
    return w, h


def choose_attention_backend(hw: Hardware, requested: str = "Auto") -> str:
    if requested and requested != "Auto":
        return requested
    g = (hw.gpu_name or "").lower()
    if hw.cuda_available and any(tok in g for tok in (
        "rtx 30", "rtx 40", "rtx 50", "a100", "h100", "h200", "b100", "b200",
        "l40", "rtx a", "rtx 6000 ada", "rtx pro 6000", "rtx 5000 ada", "rtx 4000 ada",
    )):
        return "Mamad Attention"
    return "Default"


def build_plan(settings: GenerateSettings, check_assets_first: bool = False) -> tuple[MemoryPlan, AssetCheck, Hardware]:
    overrides = {k: v for k, v in settings.assets.items() if v}
    chk = check_assets(settings.model_root, **overrides)
    if check_assets_first and chk.missing:
        raise AssetsMissingError(chk)
    hw = detect_hardware(chk.model_root)
    if chk.paths.model is None:
        raise AssetsMissingError(chk)
    inv = load_inventory(chk.paths.model)
    req = PlanRequest(
        width=settings.width, height=settings.height, fps=settings.fps, seconds=settings.seconds,
        steps=settings.steps, prompt_tokens=settings.prompt_tokens,
        vram_cache_gb=settings.vram_cache_gb, ram_cache_gb=settings.ram_cache_gb,
        experts_per_batch=settings.experts_per_batch, token_chunk=settings.token_chunk,
        nvme_gibps=settings.nvme_gbps,
    )
    plan = plan_memory(inv, hw, req)
    return plan, chk, hw


def _prep_environment() -> None:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")


def _clean_tier_stats(ts: dict | None) -> dict:
    ts = ts or {}
    calls = {str(k): int(v) for k, v in (ts.get("calls") or {}).items()}
    nbytes = {str(k): int(v) for k, v in (ts.get("bytes") or {}).items()}
    return {
        "calls": calls,
        "bytes": nbytes,
        "cached_at_end": {
            "expert_layers_on_vram": int(ts.get("expert_layers_on_vram", 0)),
            "expert_layers_in_ram": int(ts.get("expert_layers_in_ram", 0)),
            "expert_vram_gib": round(int(ts.get("expert_vram_bytes", 0)) / GIB, 2),
            "expert_ram_gib": round(int(ts.get("expert_ram_bytes", 0)) / GIB, 2),
            "dense_layers_on_vram": int(ts.get("dense_layers_on_vram", 0)),
            "dense_vram_gib": round(int(ts.get("dense_vram_bytes", 0)) / GIB, 2),
            "dense_ram_gib": round(int(ts.get("dense_ram_bytes", 0)) / GIB, 2),
        },
    }


def tier_stats_lines(ts: dict, steps: int) -> list[str]:
    if not ts or not ts.get("calls"):
        return []
    calls, b = ts["calls"], ts["bytes"]
    c = ts.get("cached_at_end", {})
    lines = ["三级缓存运行统计（MoE 专家层访问）"]
    lines.append(
        f"  命中: 显存 {calls.get('vram_hit', 0)} 次 | 内存 {calls.get('ram_hit', 0)} 次"
        f" | NVMe 流式 {calls.get('nvme_stream', 0)} 次"
    )
    lines.append(
        f"  首次装入: 显存 {calls.get('vram_fill', 0)} 层 / {b.get('vram_fill', 0)/GIB:.2f} GiB"
        f" | 内存 {calls.get('ram_fill', 0)} 层 / {b.get('ram_fill', 0)/GIB:.2f} GiB"
    )
    if b.get("nvme_stream", 0):
        lines.append(
            f"  NVMe 冷层流式读取累计 {b.get('nvme_stream', 0)/GIB:.2f} GiB（{steps} 步，"
            f"约 {b.get('nvme_stream', 0)/GIB/max(1, steps):.2f} GiB/步）"
        )
    if c:
        lines.append(
            f"  稳定驻留: 显存专家 {c.get('expert_layers_on_vram', 0)} 层 ({c.get('expert_vram_gib', 0):.2f} GiB)"
            f" + 稠密 {c.get('dense_layers_on_vram', 0)} 层 ({c.get('dense_vram_gib', 0):.2f} GiB)"
            f" | 内存专家 {c.get('expert_layers_in_ram', 0)} 层 ({c.get('expert_ram_gib', 0):.2f} GiB)"
        )
    return lines


def build_reference_spec(pipe, references: list[dict[str, Any]]) -> dict | None:
    """Chain upstream ``build_reference_spec`` calls in the exact order given on the CLI."""
    spec: dict | None = None
    for entry in references:
        kind = entry.get("kind")
        if kind == "image":
            spec = pipe.build_reference_spec(prev_refs=spec, image_path=str(entry["path"]))
        elif kind == "video":
            spec = pipe.build_reference_spec(
                prev_refs=spec, video_path=str(entry["path"]),
                include_video_audio=bool(entry.get("include_audio", True)),
            )
        elif kind == "video_audio":
            spec = pipe.build_reference_spec(
                prev_refs=spec, video_path=str(entry["video"]), audio_path=str(entry["audio"]),
                include_video_audio=False,
            )
        elif kind == "audio":
            spec = pipe.build_reference_spec(prev_refs=spec, audio_path=str(entry["path"]))
        else:
            raise ValueError(f"未知参考素材类型: {kind!r}")
    return spec


def load_guide_audio_file(path: str | Path) -> dict[str, Any]:
    """Read a custom soundtrack guide as 44.1 kHz stereo float32 ``[1, 2, S]`` for upstream encode."""
    import numpy as np
    import soundfile as sf
    import torch

    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"参考音频不存在: {p}")
    try:
        data, sr = sf.read(str(p), always_2d=True, dtype="float32")
    except Exception as exc:
        raise RuntimeError(
            f"无法读取参考音频 {p.name}（soundfile 支持 wav/flac/ogg 等；"
            f"如是 mp3/m4a 请先转成 wav）: {exc}"
        ) from exc
    wav = np.ascontiguousarray(data.T)  # [C, S]
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if int(sr) != 44100:
        from scipy.signal import resample_poly

        g = math.gcd(44100, int(sr))
        wav = resample_poly(wav, 44100 // g, int(sr) // g, axis=-1).astype(np.float32)
        sr = 44100
    # Upstream trims to 31 s as well; keep the same bound here so the tensor is small before encoding.
    wav = np.ascontiguousarray(wav[:, : 44100 * 31]).astype(np.float32)
    return {"waveform": torch.from_numpy(wav).unsqueeze(0), "sample_rate": 44100}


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
    for entry in settings.references:
        for key in ("path", "video", "audio"):
            if key in entry:
                p = Path(entry[key]).expanduser()
                if not p.is_file():
                    raise FileNotFoundError(f"R2V 参考素材不存在: {p}")
    for lora in settings.loras:
        p = Path(lora["path"]).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"LoRA 文件不存在: {p}")
    if settings.guide_audio and not Path(settings.guide_audio).expanduser().is_file():
        raise FileNotFoundError(f"参考音频不存在: {settings.guide_audio}")

    plan, chk, hw = build_plan(settings, check_assets_first=True)
    assert chk.paths.model is not None
    paths = chk.paths
    out_path = Path(settings.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for line in plan.summary_lines():
        print_fn(line, flush=True)

    _prep_environment()
    import compat
    from backend import pipeline as pipe

    code_dir = pipe.NATIVE_CONFIG.parent
    pipe.ensure_magi2_imports(code_dir)
    compat.install()
    audio_arg = compat.as_audio_path(paths.ear_vae)

    attention = choose_attention_backend(hw, settings.attention_backend)
    modes = (["i2v"] if image_path is not None else []) + (["r2v"] if settings.references else [])
    extras = (["lora"] if settings.loras else []) + (["guide_audio"] if settings.guide_audio else [])
    print_fn(
        f"[magi2] 模式: {'+'.join(modes + extras)} | 注意力后端: {attention} | 采样器: {settings.sampler}"
        f" | 文本编码器: {paths.qwen.name}",
        flush=True,
    )

    # ---- 0. reference groups (needed by the text encoder and by the sampler) -----------
    t_refs = 0.0
    reference_spec = build_reference_spec(pipe, settings.references) if settings.references else None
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

    # ---- 5. denoising (with project-side OOM retry; upstream code untouched) -----------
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

    vram_try = float(plan.vram_cache_gb)
    epb_try = int(plan.experts_per_batch)
    chunk_try = int(plan.token_chunk)
    samples = None
    attempts = 0
    for attempt in range(3):
        attempts = attempt + 1
        swap = pipe.SwapConfig(
            vram_preset="Manual", experts_per_batch=epb_try, token_chunk=chunk_try,
            prefetch=bool(settings.prefetch), fast_grouped_mm=bool(settings.use_triton),
            ram_cache_gb=float(plan.ram_cache_gb), vram_cache_gb=vram_try,
            direct_io=bool(settings.direct_io), keep_in_ram=False,
        )
        bundle = {
            "model_path": paths.model, "code_dir": code_dir, "swap": swap,
            "loras": list(settings.loras) if settings.loras else None,
        }
        try:
            samples = pipe.sample_latents(
                bundle, {"text": cond["text"]}, settings.width, settings.height, settings.seconds, settings.fps,
                settings.steps, settings.top_k, settings.seed,
                first_frame=first_frame, ref_latents=ref_latents, guide_audio=guide,
                cache_mode=settings.cache_mode, batch_size=1,
                sampler_name=settings.sampler, scheduler="magi2_shifted",
                video_shift=settings.video_shift, audio_shift=settings.audio_shift,
                attention_backend=attention, plan_cb=_plan_cb,
            )
            break
        except torch.cuda.OutOfMemoryError as exc:
            if attempt >= 2:
                raise
            print_fn(
                f"[magi2] 显存不足（{str(exc).splitlines()[0]}）；释放缓存后重试："
                f"vram_cache {vram_try:.2f}->{vram_try * 0.5:.2f} GiB, "
                f"experts_per_batch {epb_try}->{max(16, epb_try // 2)}",
                flush=True,
            )
            vram_try = max(0.0, vram_try * 0.5)
            epb_try = max(16, epb_try // 2)
            chunk_try = max(512, chunk_try // 2)
            gc.collect()
            torch.cuda.empty_cache()
    assert samples is not None
    t_denoise = time.time() - t0
    tier_stats = _clean_tier_stats(compat.last_tier_stats() or samples.get("tier_stats"))
    # Grab the denoising peak now: decode_samples resets CUDA peak stats for its own stage.
    peak_vram = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    # ---- 6. decode + mux ---------------------------------------------------------------
    t0 = time.time()
    tile = int(settings.tile_size) if int(settings.tile_size) >= 0 else int(plan.tile_size)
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
        "sampling_attempts": attempts,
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
        "plan": plan.to_dict(),
        "runtime_plan": runtime_plan,
        "tier_stats": tier_stats,
        "triton_available": _triton_available(),
        "upstream_backend_modified": False,
    }
    for line in tier_stats_lines(tier_stats, settings.steps):
        print_fn(line, flush=True)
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


def check_environment() -> dict[str, Any]:
    """Dependency versions relevant to the standalone runtime."""

    info: dict[str, Any] = {}
    for mod in ("torch", "triton", "comfy_kitchen", "transformers", "safetensors", "diffusers",
                "einops", "soundfile", "imageio_ffmpeg", "numpy", "PIL", "psutil"):
        try:
            m = __import__(mod)
            info[mod] = str(getattr(m, "__version__", "ok"))
        except Exception as exc:
            info[mod] = f"MISSING ({type(exc).__name__}: {exc})"
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["torch_cuda"] = torch.version.cuda
        if info["cuda_available"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cudnn"] = torch.backends.cudnn.version()
    except Exception as exc:
        info["cuda_available"] = False
        info["torch_error"] = str(exc)
    return info
