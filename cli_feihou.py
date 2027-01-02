"""Standalone CLI for the ComfyUI-FeiHou-Easy-MAGI2 upstream (FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2).

Flow: parse flat arguments -> validate -> prepare upstream backend -> encode text/references
-> first frame -> denoise -> decode + mux -> JSON report.

Upstream loading:
  - Imports the hyphenated FeiHou package in-process on the vendored ComfyUI core (ComfyUI/);
    no server process and no server API.
  - No runtime patches: ComfyUI core loads the Qwen3.5 encoder and Wan2.2 VAE natively.
  - Memory tiering uses FeiHou's own tiering.py modes (--tier-mode, default automatic).
  - Upstream has no guide-audio channel and no explicit --ref-video-audio pairing; those flags are
    warned and ignored. LoRA uses PATH + STRENGTH only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

from assets import asset_defaults, default_model_root
import common
import media
import r2v

sys.dont_write_bytecode = True

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

PROJECT_NAME = "ComfyUI-FeiHou-Easy-MAGI2"
PROJECT_ROOT = Path(__file__).resolve().parent
COMFY_ROOT = PROJECT_ROOT / "ComfyUI"
UPSTREAM_DIR = COMFY_ROOT / "custom_nodes" / "ComfyUI-FeiHou-Easy-MAGI2"
MODEL_ROOT = default_model_root()
DEFAULTS = asset_defaults(MODEL_ROOT)
GIB = common.GIB

GEN_DEFAULTS = {
    **common.COMMON_DEFAULTS,
    "seconds": 1.0,
    "steps": 2,
    "sampler": "euler",
    "scheduler": "simple",
}
IGNORED_OPTIONS = (
    "model_root", "tokenizer", "turbo_vae", "top_k", "cache_mode",
    "video_shift", "audio_shift", "tile_size", "quality", "bits", "trunk_layers",
)
ATTENTION_MODES = {
    "Default": "pytorch attention",
    "ComfyKitchen": "comfy kitchen attention",
}


# --------------------------------------------------------------------------------------
# Backend loading
# --------------------------------------------------------------------------------------

def _load_backend():
    """Import the hyphenated custom-node folder as package ``feihou_magi2`` (what ComfyUI does internally)."""
    if "feihou_magi2" in sys.modules:
        return sys.modules["feihou_magi2"]
    for p in (str(UPSTREAM_DIR), str(COMFY_ROOT), str(PROJECT_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location(
        "feihou_magi2", UPSTREAM_DIR / "__init__.py", submodule_search_locations=[str(UPSTREAM_DIR)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["feihou_magi2"] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_prompt(args: argparse.Namespace) -> str:
    return common.read_prompt(args)


# --------------------------------------------------------------------------------------
# Command line interface
# --------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli_feihou.py",
        description="FeiHou Easy MAGI-2 独立命令行（进程内使用仓库内 ComfyUI 核心，不启动服务/API）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python cli_feihou.py --image ref.png --prompt \"...\" --preset 352p --output out.mp4\n"
            "  python cli_feihou.py --ref-image a.png --ref-audio voice.wav --prompt \"@Image1 ...\" --output r2v.mp4\n"
        ),
    )
    common.add_common_args(
        p, defaults=GEN_DEFAULTS, lora_note="上游 FeiHou LoRA 加载器只使用 PATH 与 STRENGTH",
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
    references: list[dict[str, Any]] = []
    for entry in cfg["references"]:
        if entry.get("kind") == "video_audio":
            common.warn_unsupported("--ref-video-audio", PROJECT_NAME, "已拆分为独立的视频与音频参考")
            references.append({"kind": "video", "path": entry["video"], "include_audio": False})
            references.append({"kind": "audio", "path": entry["audio"]})
        else:
            references.append(entry)
    cfg["references"] = references
    common.warn_ignored_lora_fields(cfg["lora_specs"], PROJECT_NAME)
    return cfg


def _generate(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full generation (I2V / T2V / R2V, optional LoRA). Returns the report."""
    t_all = time.time()
    width, height = cfg["width"], cfg["height"]
    prompt = cfg["prompt"]
    references = cfg["references"]
    lora_specs = cfg["lora_specs"]

    _load_backend()
    import torch
    import comfy.samplers
    import comfy.sample
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
    from feihou_magi2 import assets as fh_assets, media as media_tools, nodes
    from feihou_magi2.engine import native as fh_native, pipeline, sequence, video_vae

    tiering = sys.modules["feihou_magi2.tiering"]
    if args.tier_mode not in tiering.MODES:
        raise ValueError(f"unknown --tier-mode {args.tier_mode!r}; choices: {tiering.MODES}")
    model_paths = common.resolve_model_paths(args, DEFAULTS)
    engine = {
        "model": fh_assets.compose(Path(model_paths["main_model"])),
        "text_encoder": Path(model_paths["qwen"]),
        "video_vae": Path(model_paths["wan_vae"]),
        "audio_vae": Path(model_paths["ear_vae"]),
        "audio_stats": Path(model_paths["audio_stats"]),
        "options": {"tier_mode": args.tier_mode, "vram_reserve_gb": float(args.vram_gb),
                    "ram_reserve_gb": float(args.ram_gb)},
    }
    if lora_specs:
        from feihou_magi2.engine import checkpoint as fh_checkpoint, lora as fh_lora, model as fh_network

        groups = fh_checkpoint.read(engine["model"], tiering.LAYERS)[0]
        hidden = fh_network.Shape().hidden
        for spec in lora_specs:
            fh_lora.check(Path(spec["path"]), groups, hidden)
        engine["loras"] = tuple((Path(spec["path"]), float(spec["strength"])) for spec in lora_specs)

    # ---- 0. reference items ----
    reference_items = []
    slot = {"image": 0, "video": 0, "audio": 0}
    for entry in references:
        kind = entry["kind"]
        slot[kind] += 1
        path = str(Path(entry["path"]).expanduser().resolve())
        item = media_tools.MediaItem(kind, slot[kind], path=path)
        if kind == "audio":
            item.has_audio = True
        reference_items.append(item)
    if reference_items:
        reference_items = media_tools.prepare(media_tools.merge(reference_items, []))
        prompt = media_tools.map_mentions(prompt, reference_items, None)

    # ---- 1. text encoder ----
    t0 = time.time()
    cond = pipeline.encode_text(engine["text_encoder"], prompt, reference_items)
    t_text = time.time() - t0

    # ---- 2. reference latents ----
    t_refs = 0.0
    ref_latents = None
    if reference_items:
        t0 = time.time()
        ref_latents = pipeline.encode_references(
            reference_items, not args.no_ref_video_audio, engine["video_vae"], engine["audio_vae"], engine["audio_stats"]
        )
        t_refs = time.time() - t0

    # ---- 3. first frame ----
    t_frame = 0.0
    first_frame = None
    t0 = time.time()
    if args.image:
        first_frame = pipeline.encode_first_frame(Path(args.image), width, height, engine["video_vae"])
    t_frame = time.time() - t0

    # ---- 4. denoise ----
    model = nodes.make_model(engine)
    if args.attention_backend == "Default":
        # Select ComfyUI's PyTorch attention instead of FeiHou's default comfy_kitchen INT8 path.
        from comfy.ldm.modules import attention as comfy_attention
        model.set_model_optimized_attention(comfy_attention.attention_pytorch)
    frames, sounds = sequence.latent_lengths(args.seconds, args.fps)
    latent = fh_native.make_latent((frames, height // 16, width // 16), sounds, first_frame)
    positive = [[cond[None], {"magi2": {"fps": args.fps, "refs": ref_latents}}]]
    sigmas = comfy.samplers.calculate_sigmas(
        model.get_model_object("model_sampling"), args.scheduler, args.steps
    ).cpu()
    noise = Noise_RandomNoise(args.seed).generate_noise(latent)
    sampler = comfy.samplers.sampler_object(args.sampler)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = comfy.sample.sample_custom(
        model, noise, 1.0, sampler, sigmas, positive, [], latent["samples"],
        noise_mask=latent.get("noise_mask"), seed=args.seed,
    )
    t_denoise = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    # ---- 5. decode + mux ----
    t0 = time.time()
    video_lat, audio_lat = out.unbind()
    frames_t = video_vae.VideoVAE(engine["video_vae"]).vae.decode(video_lat)[0].detach().float().clamp(0, 1).cpu()
    audio_vae = sys.modules["feihou_magi2.engine.native"].AudioVAE(engine["audio_vae"], engine["audio_stats"])
    wave = audio_vae.decode(audio_lat).detach().float().cpu()
    t_decode = time.time() - t0
    t0 = time.time()
    sr = 44100
    target = round(frames_t.shape[0] * sr / args.fps)
    wav = wave[0] if wave.dim() == 3 else wave
    wav = wav[:target] if wav.shape[0] >= target else torch.cat([wav, wav[-1:].repeat(target - wav.shape[0], 1)])
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    media.save_mp4(frames_t, wav.numpy(), sr, args.fps, out_path, crf=args.crf, audio_bitrate=args.audio_bitrate)
    t_mux = time.time() - t0

    # ---- 6. report ----
    report = {
        "project": PROJECT_NAME,
        "prompt": prompt,
        "image": args.image,
        "references": r2v.counts(references),
        "width": width, "height": height, "fps": args.fps, "seconds": args.seconds,
        "steps": args.steps, "seed": args.seed, "sampler": args.sampler, "scheduler": args.scheduler,
        "tier_mode": args.tier_mode, "attention_backend": args.attention_backend,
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
