"""Standalone CLI for the ComfyUI-FeiHou-Easy-MAGI2 upstream (FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2).

Runs in-process on the vendored ComfyUI core (`ComfyUI/`, library import only: no server process and no
server API).  Uses FeiHou's own engine loader/tiering + ComfyUI's sampler in the same order as the
shipped workflow: text -> empty/AV latent -> sample_custom(euler/simple) -> Wan2.2 VAE + ear VAE decode -> MP4.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import r2v

ROOT = Path(__file__).resolve().parent
COMFY_ROOT = ROOT / "ComfyUI"
FEIHOU_ROOT = COMFY_ROOT / "custom_nodes" / "ComfyUI-FeiHou-Easy-MAGI2"
MODELS = ROOT / "models" / "magi-2"

DEFAULTS = {
    "main_model": MODELS / "magi2_qtip_2bit.safetensors",
    "qwen": MODELS / "qwen3.5_27b_int8_convrot.safetensors",
    "wan_vae": MODELS / "wan2.2_vae.safetensors",
    "ear_vae": MODELS / "ear_vae" / "ear_vae_44k.pyt",
    "audio_stats": MODELS / "audio_latent_stats.safetensors",
}


def load_feihou():
    """Import the hyphenated custom-node folder as package ``feihou_magi2`` (what ComfyUI does internally)."""
    if "feihou_magi2" in sys.modules:
        return sys.modules["feihou_magi2"]
    for p in (str(FEIHOU_ROOT), str(COMFY_ROOT), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location(
        "feihou_magi2", FEIHOU_ROOT / "__init__.py", submodule_search_locations=[str(FEIHOU_ROOT)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["feihou_magi2"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cli_feihou.py",
                                description="FeiHou Easy MAGI-2 独立命令行（进程内使用仓库内 ComfyUI 核心，不启动服务/API）")
    p.add_argument("--prompt", required=True)
    p.add_argument("--image", default=None, help="可选首帧图（I2V）")
    _g = p.add_argument_group("R2V 多参考素材（可选；FeiHou 按 图→视频→音频 排槽位，不支持 --ref-video-audio 显式配对）")
    r2v.add_ref_args(_g)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=352)
    p.add_argument("--fps", type=float, default=12.5)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="simple")
    p.add_argument("--tier-mode", default="自动分层（推荐）")
    p.add_argument("--vram-gb", type=float, default=0.0, help="额外显存预留 GiB（对应 vram_reserve_gb）")
    p.add_argument("--ram-gb", type=float, default=0.0, help="额外内存预留 GiB（对应 ram_reserve_gb）")
    p.add_argument("--output", required=True)
    p.add_argument("--report-json", default=None)
    p.add_argument("--main-model", default=str(DEFAULTS["main_model"]))
    p.add_argument("--qwen", default=str(DEFAULTS["qwen"]))
    p.add_argument("--wan-vae", default=str(DEFAULTS["wan_vae"]))
    p.add_argument("--ear-vae", default=str(DEFAULTS["ear_vae"]))
    p.add_argument("--audio-stats", default=str(DEFAULTS["audio_stats"]))
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--audio-bitrate", default="192k")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_feihou()
    import torch
    import comfy.model_management as mm
    import comfy.samplers
    import comfy.sample
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
    from feihou_magi2 import assets, media as media_tools, nodes
    from feihou_magi2.engine import pipeline, sequence, video_vae

    sys.path.insert(0, str(ROOT))
    import media

    t_all = time.time()
    tiering = sys.modules["feihou_magi2.tiering"]
    if args.tier_mode not in tiering.MODES:
        raise SystemExit(f"unknown --tier-mode {args.tier_mode!r}; choices: {tiering.MODES}")
    engine = {
        "model": assets.compose(Path(args.main_model)),
        "text_encoder": Path(args.qwen),
        "video_vae": Path(args.wan_vae),
        "audio_vae": Path(args.ear_vae),
        "audio_stats": Path(args.audio_stats),
        "options": {"tier_mode": args.tier_mode, "vram_reserve_gb": float(args.vram_gb), "ram_reserve_gb": float(args.ram_gb)},
    }

    references = r2v.collect(args)
    try:
        r2v.validate_files(references)
    except FileNotFoundError as exc:
        print(f"文件错误: {exc}", file=sys.stderr)
        return 2
    if any(e.get("kind") == "video_audio" for e in references):
        print("参数错误: FeiHou 上游只支持视频自带音轨（--ref-video）或独立参考音频（--ref-audio），"
              "不支持 --ref-video-audio 显式配对", file=sys.stderr)
        return 2
    ref_items = []
    slot = {"image": 0, "video": 0, "audio": 0}
    for entry in references:
        kind = entry["kind"]
        slot[kind] += 1
        path = str(Path(entry["path"]).expanduser().resolve())
        item = media_tools.MediaItem(kind, slot[kind], path=path)
        if kind == "audio":
            item.has_audio = True
        ref_items.append(item)
    if ref_items:
        ref_items = media_tools.prepare(media_tools.merge(ref_items, []))
    prompt = media_tools.map_mentions(args.prompt, ref_items, None) if ref_items else args.prompt

    timings = {}
    t0 = time.time()
    cond = pipeline.encode_text(engine["text_encoder"], prompt, ref_items)
    timings["text_sec"] = round(time.time() - t0, 2)

    refs = None
    if ref_items:
        t0 = time.time()
        refs = pipeline.encode_references(
            ref_items, not args.no_ref_video_audio, engine["video_vae"], engine["audio_vae"], engine["audio_stats"]
        )
        timings["references_sec"] = round(time.time() - t0, 2)

    t0 = time.time()
    first = None
    if args.image:
        first = pipeline.encode_first_frame(Path(args.image), args.width, args.height, engine["video_vae"])
    timings["first_frame_sec"] = round(time.time() - t0, 2)

    model = nodes.make_model(engine)
    frames, sounds = sequence.latent_lengths(args.seconds, args.fps)
    latent = native_make_latent(frames, args.height // 16, args.width // 16, sounds, first)
    positive = [[cond[None], {"magi2": {"fps": args.fps, "refs": refs}}]]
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
    timings["denoise_sec"] = round(time.time() - t0, 2)
    peak_vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0

    t0 = time.time()
    video_lat, audio_lat = out.unbind()
    frames_t = video_vae.VideoVAE(engine["video_vae"]).vae.decode(video_lat)[0].detach().float().clamp(0, 1).cpu()
    audio_vae = sys.modules["feihou_magi2.engine.native"].AudioVAE(engine["audio_vae"], engine["audio_stats"])
    wave = audio_vae.decode(audio_lat).detach().float().cpu()
    timings["decode_sec"] = round(time.time() - t0, 2)

    t0 = time.time()
    sr = 44100
    target = round(frames_t.shape[0] * sr / args.fps)
    wav = wave[0] if wave.dim() == 3 else wave
    wav = wav[:target] if wav.shape[0] >= target else torch.cat([wav, wav[-1:].repeat(target - wav.shape[0], 1)])
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    media.save_mp4(frames_t, wav.numpy(), sr, args.fps, out_path, crf=args.crf, audio_bitrate=args.audio_bitrate)
    timings["mux_sec"] = round(time.time() - t0, 2)
    timings["total_sec"] = round(time.time() - t_all, 2)

    report = {
        "project": "ComfyUI-FeiHou-Easy-MAGI2", "upstream_commit": "a7ca4f5b",
        "prompt": args.prompt, "image": args.image,
        "references": r2v.counts(references),
        "width": args.width, "height": args.height, "fps": args.fps, "seconds": args.seconds,
        "steps": args.steps, "seed": args.seed, "sampler": args.sampler, "scheduler": args.scheduler,
        "tier_mode": args.tier_mode, "attention_backend": "ComfyUI default",
        "timings_sec": timings, "peak_vram_gib": round(peak_vram, 2), "output": str(out_path.resolve()),
    }
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"project": report["project"], "timings_sec": timings, "peak_vram_gib": report["peak_vram_gib"]}, ensure_ascii=False))
    return 0


def native_make_latent(frames: int, h_lat: int, w_lat: int, sounds: int, first):
    from feihou_magi2.engine import native

    return native.make_latent((frames, h_lat, w_lat), sounds, first)


if __name__ == "__main__":
    raise SystemExit(main())
