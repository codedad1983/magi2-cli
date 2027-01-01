"""Standalone CLI for ComfyUI-MAGI2-Mamad (mamad8c/ComfyUI-MAGI2-Mamad).

Runs entirely in this process on the vendored ComfyUI core (`ComfyUI/`) and the local checkpoints:
maps `models/magi-2` into ComfyUI's `folder_paths` categories, then calls Mamad's own node classes
(LoadModel -> TextEncode -> Sampler -> Decode) without starting a ComfyUI server or using any server API.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from assets import asset_defaults, default_model_root, parse_lora_specs
import resolution
import r2v

ROOT = Path(__file__).resolve().parent
COMFY_ROOT = ROOT / "ComfyUI"
MAMAD_ROOT = COMFY_ROOT / "custom_nodes" / "ComfyUI-MAGI2-Mamad"
MODELS = default_model_root()
_DEFAULTS = asset_defaults(MODELS)
DEFAULTS = {k: _DEFAULTS[k] for k in ("main_model", "qwen", "wan_vae", "ear_vae")}


def setup_environment():
    """Put ComfyUI first on sys.path, map model folders, ensure ear_vae.pyt alias, load Mamad package."""
    for p in (str(COMFY_ROOT), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import folder_paths

    folder_paths.models_dir = str(MODELS.parent)
    for category in ("diffusion_models", "text_encoders", "vae", "loras"):
        paths, _ = folder_paths.folder_names_and_paths[category]
        if str(MODELS) not in paths:
            paths.append(str(MODELS))
    folder_paths.folder_names_and_paths["magi2"] = ([str(MODELS)], folder_paths.supported_pt_extensions)
    alias = MODELS / "ear_vae.pyt"
    if not alias.exists() and DEFAULTS["ear_vae"].is_file():
        try:
            os.symlink(DEFAULTS["ear_vae"], alias)
        except OSError:
            pass
    if "mamad_pkg" in sys.modules:
        return sys.modules["mamad_pkg"]
    spec = importlib.util.spec_from_file_location(
        "mamad_pkg", MAMAD_ROOT / "__init__.py", submodule_search_locations=[str(MAMAD_ROOT)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["mamad_pkg"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cli_mamad.py",
                                description="ComfyUI-MAGI2-Mamad 独立命令行（进程内调用 ComfyUI 核心与 Mamad 节点，不启动服务）")
    p.add_argument("--prompt", default=None, help="提示词；也可用 --prompt-file")
    p.add_argument("--prompt-file", default=None, help="提示词文本文件（UTF-8）")
    p.add_argument("--image", default=None, help="可选首帧图（I2V）")
    _g = p.add_argument_group("R2V 多参考素材（可选，按命令行顺序分配 ref_N 槽位）")
    r2v.add_ref_args(_g)
    _l = p.add_argument_group("LoRA / 自定义参考音频（可选）")
    _l.add_argument("--lora", dest="loras_raw", nargs="+", action="append", metavar="ARG", default=None,
                    help="加载并叠加 LoRA：PATH [STRENGTH=1.0 [SKIP_LAYERS=auto [FIRST_STEP=1 [LAST_STEP=0]]]]；"
                         "PATH 可写全路径或模型目录内文件名；可重复多次")
    _l.add_argument("--guide-audio", metavar="PATH", default=None,
                    help="自定义参考音频/配乐：前缀保持原声、生成画面跟随该声音（wav/flac/ogg，自动重采样 44.1k 立体声，≤31s）")
    _res = p.add_argument_group("分辨率")
    resolution.add_preset_args(_res, default_preset="352p")
    p.add_argument("--fps", type=float, default=12.5)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quality", default="balanced")
    p.add_argument("--bits", default="auto")
    p.add_argument("--video-shift", type=float, default=7.0)
    p.add_argument("--audio-shift", type=float, default=3.0)
    p.add_argument("--ram-gb", type=int, default=0, help="Mamad ram_gb（0=自动）")
    p.add_argument("--trunk-layers", type=int, default=-1)
    p.add_argument("--output", required=True)
    p.add_argument("--report-json", default=None)
    p.add_argument("--main-model", default=str(DEFAULTS["main_model"]))
    p.add_argument("--qwen", default=str(DEFAULTS["qwen"]))
    p.add_argument("--wan-vae", default=str(DEFAULTS["wan_vae"]))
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
        lora_specs = parse_lora_specs(args.loras_raw, model_root=default_model_root())
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2
    if args.guide_audio and not Path(args.guide_audio).expanduser().is_file():
        print(f"文件错误: 参考音频不存在: {args.guide_audio}", file=sys.stderr)
        return 2
    setup_environment()
    import numpy as np
    import torch
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    from PIL import Image

    sys.path.insert(0, str(ROOT))
    import media

    guide = media.load_guide_audio_file(args.guide_audio) if args.guide_audio else None
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    nodes = sys.modules["mamad_pkg"].NODE_CLASS_MAPPINGS
    timings = {}
    t_all = time.time()

    # vae object for first frame / decoding
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(args.wan_vae), safe_load=True))

    references = r2v.collect(args)
    try:
        r2v.validate_files(references)
    except FileNotFoundError as exc:
        print(f"文件错误: {exc}", file=sys.stderr)
        return 2
    ref_spec = r2v.groups_from_entries(references) if references else None

    t0 = time.time()
    model = nodes["MAGI2HomeLoadModel"]().load(
        experts=Path(args.main_model).name, trunk="auto", ram_gb=args.ram_gb, trunk_layers=args.trunk_layers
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

    text, = nodes["MAGI2HomeTextEncode"]().encode(
        text_encoder=Path(args.qwen).name, prompt=prompt, references=ref_spec,
        node_id="1", keep=False, convert="off",
    )
    timings["text_sec"] = round(time.time() - t0, 2)

    ref_latents = None
    if ref_spec is not None:
        t0 = time.time()
        ref_latents, = nodes["MAGI2HomeEncodeReferences"]().encode(references=ref_spec, vae=vae)
        timings["references_sec"] = round(time.time() - t0, 2)

    first_frame = None
    t0 = time.time()
    if args.image:
        img = Image.open(args.image).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # Mamad's sampler crops/resizes to width x height via latent_frame(..., "crop")
        first_frame = torch.from_numpy(arr)[None]
    timings["first_frame_sec"] = round(time.time() - t0, 2)

    t0 = time.time()
    if ref_latents is not None or guide is not None:
        # R2V / guide audio: the deprecated MAGI2HomeSampler has neither ref_latents nor guide_audio, so use
        # the upstream pipeline: MAGI-2 Home Empty Latent (guide_audio) -> MAGI-2 Home Sampler (Advanced).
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
    timings["denoise_sec"] = round(time.time() - t0, 2)
    peak_vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0

    t0 = time.time()
    imgs, auds, fps_out = nodes["MAGI2HomeDecode"]().decode(
        samples=samples_input, vae=[vae], video=("all",), drop_last_frames=(True,), treble_db=(0.0,),
        even_loudness=(False,), decoding=("same as before",), clean_cuts=(False,), tile_size=(0,),
        graph=(None,), me=("1",),
    )
    timings["decode_sec"] = round(time.time() - t0, 2)

    t0 = time.time()
    frames = imgs[0].detach().float().cpu()
    audio = auds[0]
    wave = audio["waveform"]
    if hasattr(wave, "detach"):
        wave = wave.detach().float().cpu()
    wave = torch.as_tensor(wave).float().cpu()
    if wave.dim() == 3:
        wave = wave[0]
    sr = int(audio["sample_rate"])
    fps_val = float(fps_out[0] if isinstance(fps_out, (list, tuple)) else fps_out)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    media.save_mp4(frames, wave.numpy(), sr, fps_val, out_path, crf=args.crf, audio_bitrate=args.audio_bitrate)
    timings["mux_sec"] = round(time.time() - t0, 2)
    timings["total_sec"] = round(time.time() - t_all, 2)

    report = {
        "project": "ComfyUI-MAGI2-Mamad", "upstream_commit": "3d935c91",
        "prompt": prompt, "image": args.image,
        "references": r2v.counts(references),
        "width": width, "height": height, "fps": args.fps, "seconds": args.seconds,
        "steps": args.steps, "seed": args.seed, "quality": args.quality, "bits": args.bits,
        "ram_gb": args.ram_gb, "trunk_layers": args.trunk_layers,
        "guide_audio": str(Path(args.guide_audio).expanduser().resolve()) if args.guide_audio else None,
        "loras": [{"path": s["path"], "strength": s["strength"]} for s in lora_specs] or None,
        "attention_backend": "Mamad built-in",
        "timings_sec": timings, "peak_vram_gib": round(peak_vram, 2), "output": str(out_path.resolve()),
    }
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"project": report["project"], "timings_sec": timings, "peak_vram_gib": report["peak_vram_gib"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
