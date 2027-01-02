"""Standalone CLI for ComfyUI-MAGI2-Mamad (mamad8c/ComfyUI-MAGI2-Mamad).

Flow: parse flat arguments -> validate -> prepare upstream backend -> load model + LoRA
-> encode text/references -> first frame / guide audio -> denoise -> decode + mux -> JSON report.

Upstream loading:
  - Runs in-process on the vendored ComfyUI core (ComfyUI/): maps models/magi-2 into
    folder_paths, ensures the ear_vae.pyt alias and calls Mamad's own node classes.
  - No runtime patches: ComfyUI core loads the Qwen3.5 encoder and Wan2.2 VAE natively.
  - Memory tiering uses Mamad's session planner (--ram-gb 0 / --trunk-layers -1 are automatic).
  - R2V and guide audio use MAGI-2 Home Empty Latent -> MAGI-2 Home Sampler (Advanced).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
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

PROJECT_NAME = "ComfyUI-MAGI2-Mamad"
PROJECT_ROOT = Path(__file__).resolve().parent
COMFY_ROOT = PROJECT_ROOT / "ComfyUI"
UPSTREAM_DIR = COMFY_ROOT / "custom_nodes" / "ComfyUI-MAGI2-Mamad"
MODEL_ROOT = default_model_root()
DEFAULTS = asset_defaults(MODEL_ROOT)
GIB = common.GIB

GEN_DEFAULTS = {
    **common.COMMON_DEFAULTS,
    "seconds": 1.0,
    "steps": 2,
    "sampler": "euler",
    "scheduler": "simple",
    "quality": "balanced",
    "bits": "auto",
}
IGNORED_OPTIONS = (
    "model_root", "tokenizer", "turbo_vae", "ear_vae", "audio_stats", "top_k", "sampler",
    "scheduler", "cache_mode", "tile_size", "tier_mode", "vram_gb",
)
ATTENTION_MODES = {
    "Default": "full",
    "Flash": "flash (exact)",
    "SageAttention": "sageattention 2 (8-bit)",
    "ComfyKitchen": "kitchen (8-bit)",
    "Sol Sparse": "sol",
    "Spark": "spark",
    "Mamad": "mamad",
}


# --------------------------------------------------------------------------------------
# Backend loading
# --------------------------------------------------------------------------------------

def _load_backend():
    """Put ComfyUI first on sys.path, map model folders, ensure ear_vae.pyt alias, load Mamad package."""
    for p in (str(COMFY_ROOT), str(PROJECT_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import folder_paths

    folder_paths.models_dir = str(MODEL_ROOT.parent)
    for category in ("diffusion_models", "text_encoders", "vae", "loras"):
        paths, _ = folder_paths.folder_names_and_paths[category]
        if str(MODEL_ROOT) not in paths:
            paths.append(str(MODEL_ROOT))
    folder_paths.folder_names_and_paths["magi2"] = ([str(MODEL_ROOT)], folder_paths.supported_pt_extensions)
    alias = MODEL_ROOT / "ear_vae.pyt"
    if not alias.exists() and DEFAULTS["ear_vae"].is_file():
        try:
            os.symlink(DEFAULTS["ear_vae"], alias)
        except OSError:
            pass
    if "mamad_pkg" in sys.modules:
        return sys.modules["mamad_pkg"]
    spec = importlib.util.spec_from_file_location(
        "mamad_pkg", UPSTREAM_DIR / "__init__.py", submodule_search_locations=[str(UPSTREAM_DIR)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["mamad_pkg"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _read_prompt(args: argparse.Namespace) -> str:
    return common.read_prompt(args)


# --------------------------------------------------------------------------------------
# Command line interface
# --------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli_mamad.py",
        description="ComfyUI-MAGI2-Mamad 独立命令行（进程内调用 ComfyUI 核心与 Mamad 节点，不启动服务）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python cli_mamad.py --image ref.png --prompt \"...\" --preset 352p --output out.mp4\n"
            "  python cli_mamad.py --image ref.png --prompt \"...\" --guide-audio beat.wav --output out.mp4\n"
        ),
    )
    common.add_common_args(p, defaults=GEN_DEFAULTS, attention_modes=ATTENTION_MODES)
    return p


# --------------------------------------------------------------------------------------
# Validation / generation
# --------------------------------------------------------------------------------------

def _validate_args(args: argparse.Namespace) -> dict[str, Any]:
    common.warn_ignored_options(args, PROJECT_NAME, IGNORED_OPTIONS)
    args.attention_backend = common.resolve_attention_backend(args.attention_backend, PROJECT_NAME, ATTENTION_MODES)
    cfg = common.resolve_common_args(args)
    if args.guide_audio and not Path(args.guide_audio).expanduser().is_file():
        raise FileNotFoundError(f"参考音频不存在: {args.guide_audio}")
    return cfg


def _generate(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full generation (I2V / T2V / R2V / guide audio, optional LoRA). Returns the report."""
    t_all = time.time()
    width, height = cfg["width"], cfg["height"]
    prompt = cfg["prompt"]
    references = cfg["references"]
    lora_specs = cfg["lora_specs"]

    _load_backend()
    import numpy as np
    import torch
    import comfy.sd
    import comfy.utils
    from PIL import Image

    guide = media.load_guide_audio_file(args.guide_audio) if args.guide_audio else None
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    nodes = sys.modules["mamad_pkg"].NODE_CLASS_MAPPINGS
    model_paths = common.resolve_model_paths(args, DEFAULTS)

    # VAE object for first frame / decoding
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(model_paths["wan_vae"], safe_load=True))
    reference_spec = r2v.groups_from_entries(references) if references else None

    # ---- 1. model + LoRA + text encoder ----
    t0 = time.time()
    model = nodes["MAGI2HomeLoadModel"]().load(
        experts=Path(model_paths["main_model"]).name, trunk="auto", ram_gb=args.ram_gb, trunk_layers=args.trunk_layers
    )
    model = model[0] if isinstance(model, tuple) else model
    if lora_specs:
        from mamad_pkg.engine import lora as mamad_lora

        added_specs = []
        for spec in lora_specs:
            path = Path(spec["path"])
            mamad_lora.check(path)
            layers = "" if str(spec["skip_layers"]).strip().lower() == "none" else str(spec["skip_layers"])
            steps = {}
            if spec["first_step"] > 1:
                steps["first"] = spec["first_step"]
            if spec["last_step"]:
                steps["last"] = spec["last_step"]
            added_specs += mamad_lora.specs_of(path, float(spec["strength"]), "same", layers, 0.0, 1.0, **steps)
        model = dict(model, loras=[*model.get("loras", ()), *added_specs])
    attention_method = ATTENTION_MODES[args.attention_backend]
    if attention_method != "full":
        # MAGI-2 Home Attention node selects the upstream method (kitchen (8-bit), mamad, sol, ...).
        model = nodes["MAGI2HomeAttention"]().set(
            model, method=attention_method, tau=0.0, tau_noise=-1.0, keep=0.0,
            extra_tokens="auto", first_step=0, last_step=10000, full_layers="auto", nearby_seconds=0.0,
        )[0]

    text, = nodes["MAGI2HomeTextEncode"]().encode(
        text_encoder=Path(model_paths["qwen"]).name, prompt=prompt, references=reference_spec,
        node_id="1", keep=False, convert="off",
    )
    t_text = time.time() - t0

    # ---- 2. reference latents ----
    t_refs = 0.0
    ref_latents = None
    if reference_spec is not None:
        t0 = time.time()
        # pictures_after=0.1 is the node's UI default: the first step does not see reference pictures,
        # so the clip does not begin with one of them (the Python default 0. keeps old workflows).
        ref_latents, = nodes["MAGI2HomeEncodeReferences"]().encode(
            references=reference_spec, vae=vae, pictures_after=0.1
        )
        t_refs = time.time() - t0

    # ---- 3. first frame ----
    t_frame = 0.0
    first_frame = None
    t0 = time.time()
    if args.image:
        img = Image.open(args.image).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # Mamad's sampler crops/resizes to width x height via latent_frame(..., "crop")
        first_frame = torch.from_numpy(arr)[None]
    t_frame = time.time() - t0

    # ---- 4. denoise ----
    t0 = time.time()
    if ref_latents is not None or guide is not None:
        # The deprecated MAGI2HomeSampler has neither ref_latents nor guide_audio, so use the
        # upstream pipeline: MAGI-2 Home Empty Latent (guide_audio) -> MAGI-2 Home Sampler (Advanced).
        latent, = nodes["MAGI2HomeEmptyLatent"]().make(
            width=width, height=height, seconds=args.seconds, fps=args.fps, node_id="1",
            first_frame=first_frame, vae=vae if first_frame is not None else None,
            guide_audio=guide,
        )
        ret = nodes["MAGI2HomeKSamplerAdvanced"]().sample(
            model=model, add_noise="enable", noise_seed=args.seed, steps=args.steps, cfg=1.0,
            sampler_name="euler", scheduler="simple", positive=text, latent_image=latent,
            start_at_step=0, end_at_step=10000, return_with_leftover_noise="disable",
            quality=args.quality, bits=args.bits, video_shift=args.video_shift, audio_shift=args.audio_shift,
            negative=None, noise=None, sampler=None, sigmas=None, ref_latents=ref_latents, node_id="1", graph=None,
        )
        samples_input = ret[1]
    else:
        ret = nodes["MAGI2HomeSampler"]().sample(
            text=text, model=model, width=width, height=height, seconds=args.seconds,
            fps=args.fps, steps=args.steps, seed=args.seed, quality=args.quality, bits=args.bits,
            video_shift=args.video_shift, audio_shift=args.audio_shift, node_id="1", graph=None,
            first_frame=first_frame, vae=vae, sigmas=None,
        )
        samples_input = [ret[1]]
    t_denoise = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0

    # ---- 5. decode + mux ----
    t0 = time.time()
    images, audios, out_fps = nodes["MAGI2HomeDecode"]().decode(
        samples=samples_input, vae=[vae], video=("all",), drop_last_frames=(True,), treble_db=(0.0,),
        even_loudness=(False,), decoding=("same as before",), clean_cuts=(False,), tile_size=(0,),
        graph=(None,), me=("1",),
    )
    t_decode = time.time() - t0
    t0 = time.time()
    frames = images[0].detach().float().cpu()
    audio = audios[0]
    wave = audio["waveform"]
    if hasattr(wave, "detach"):
        wave = wave.detach().float().cpu()
    wave = torch.as_tensor(wave).float().cpu()
    if wave.dim() == 3:
        wave = wave[0]
    sr = int(audio["sample_rate"])
    fps_val = float(out_fps[0] if isinstance(out_fps, (list, tuple)) else out_fps)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    media.save_mp4(frames, wave.numpy(), sr, fps_val, out_path, crf=args.crf, audio_bitrate=args.audio_bitrate)
    t_mux = time.time() - t0

    # ---- 6. report ----
    report = {
        "project": PROJECT_NAME,
        "prompt": prompt,
        "image": args.image,
        "references": r2v.counts(references),
        "width": width, "height": height, "fps": args.fps, "seconds": args.seconds,
        "steps": args.steps, "seed": args.seed, "quality": args.quality, "bits": args.bits,
        "ram_gb": args.ram_gb, "trunk_layers": args.trunk_layers,
        "guide_audio": str(Path(args.guide_audio).expanduser().resolve()) if args.guide_audio else None,
        "loras": [{"path": s["path"], "strength": s["strength"]} for s in lora_specs] or None,
        "attention_backend": args.attention_backend,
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
