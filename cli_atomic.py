"""Standalone CLI for the ComfyUI-MAGI2-Atomic upstream (AtomicBot-ai/ComfyUI-MAGI2-Atomic).

Drives Atomic's own backend/ pipeline + nodes' call pattern without ComfyUI or a server.
Runtime-only shims for the checkpoints available in this project (never edits upstream files):
  - Qwen3.5-27B ``int8_tensorwise`` + ConvRot text encoder (Atomic's binder ignores the convrot flag);
  - Wan2.2 VAE ``.safetensors`` file;
  - single-file ``ear_vae_44k.pyt``.

Examples:
  python cli_atomic.py --prompt "..." --width 640 --height 352 --seconds 1 --steps 2 --output out.mp4
  python cli_atomic.py --image ref.png --prompt "..." --output out.mp4 --report-json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import r2v

ROOT = Path(__file__).resolve().parent
ATOMIC_ROOT = ROOT / "ComfyUI" / "custom_nodes" / "ComfyUI-MAGI2-Atomic"
MODELS = ROOT / "models" / "magi-2"

DEFAULTS = {
    "main_model": MODELS / "magi2_qtip_2bit.safetensors",
    "qwen": MODELS / "qwen3.5_27b_int8_convrot.safetensors",
    "tokenizer": MODELS / "qwen_tokenizer",
    "wan_vae": MODELS / "wan2.2_vae.safetensors",
    "turbo_vae": MODELS / "turbo_vae",
    "ear_vae": MODELS / "ear_vae" / "ear_vae_44k.pyt",
    "audio_stats": MODELS / "audio_latent_stats.safetensors",
}


def _import_atomic():
    if str(ATOMIC_ROOT) not in sys.path:
        sys.path.insert(0, str(ATOMIC_ROOT))
    import torch

    torch.backends.cudnn.benchmark = False
    from backend import paths, pipeline, qwen_w4a8, w4a8_ops
    from backend.native import ear_vae, vae2_2

    return paths, pipeline, qwen_w4a8, w4a8_ops, ear_vae, vae2_2


# --------------------------------------------------------------------------------------
# Runtime shims for the local checkpoints
# --------------------------------------------------------------------------------------

def _install_shims(paths, pipeline, qwen_w4a8, w4a8_ops, ear_vae, vae2_2):
    import torch

    # 1. Qwen int8_tensorwise + ConvRot (x @ H) @ W_rot.T
    base = qwen_w4a8._MetaLinearW4A8

    def _bind_int8(mod, q, scale, bias, convrot_groupsize: int = 0):
        orig_fwd = mod.forward
        group = int(convrot_groupsize or 0)
        if not group:
            w = (q.float() * scale.float()).to(torch.bfloat16)
            w4a8_ops._set_module_param(mod, "weight", w)
            if bias is not None:
                w4a8_ops._set_module_param(mod, "bias", bias)
            return orig_fwd
        w_rot = (q.float() * scale.float()).to(torch.bfloat16).contiguous()
        bias_bf = bias.to(torch.bfloat16) if bias is not None else None
        w4a8_ops._set_module_param(mod, "weight", w_rot)
        if bias_bf is not None:
            w4a8_ops._set_module_param(mod, "bias", bias_bf)

        def _fwd(x):
            orig_shape = x.shape
            x2 = x.reshape(-1, orig_shape[-1])
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            x2 = w4a8_ops.rotate_groups(x2, group)
            out = torch.nn.functional.linear(x2, w_rot, bias_bf)
            return out.reshape(*orig_shape[:-1], out.shape[-1]).to(x.dtype)

        mod.forward = _fwd
        return orig_fwd

    if not getattr(base, "_cli_convrot_patched", False):
        def _load_submodule_keys(self, module, prefix_strip, keys, bucket_id):
            key_set = set(keys)
            consumed = set()
            saved = {}
            for key in keys:
                if not key.endswith(".comfy_quant"):
                    continue
                prefix = key.removesuffix(".comfy_quant")
                marker = self._markers.get(prefix, {})
                fmt = marker.get("format", "")
                local = prefix.removeprefix(prefix_strip)
                mod = module.get_submodule(local) if local else module
                consumed.add(key)
                bk = f"{prefix}.bias"
                bias = self.reader.read_tensor(bk, self.device) if bk in key_set else None
                if bias is not None:
                    consumed.add(bk)
                if fmt == "int8_tensorwise":
                    wk, sk = f"{prefix}.weight", f"{prefix}.weight_scale"
                    consumed.update((wk, sk))
                    q = self.reader.read_tensor(wk, self.device)
                    sc = self.reader.read_tensor(sk, self.device)
                    rot = int(marker.get("convrot_groupsize", 256)) if marker.get("convrot") else 0
                    saved[local] = _bind_int8(mod, q, sc, bias, rot)
                    del q, sc
                else:
                    bits = qwen_w4a8.W4A8JointTextEncoder._BITS_BY_FORMAT.get(fmt)
                    if bits is None:
                        raise RuntimeError(f"Unsupported Qwen3.5 quant format '{fmt}' at {prefix}")
                    wk = f"{prefix}.weight"
                    srk, sck, cbk = f"{prefix}.weight_s_rel", f"{prefix}.weight_s_channel", f"{prefix}.weight_codebook"
                    consumed.update((wk, srk, sck))
                    q = self.reader.read_tensor(wk, self.device)
                    sr = self.reader.read_tensor(srk, self.device)
                    sc = self.reader.read_tensor(sck, self.device)
                    cb = None
                    if cbk in key_set:
                        consumed.add(cbk)
                        cb = self.reader.read_tensor(cbk, self.device)
                    gs = int(marker.get("group_size", 16))
                    rot = int(marker.get("convrot_groupsize", 256))
                    saved[local] = base.bind_w4a8(
                        mod, q, sr, sc, cb, bias, gs, rot, bits, self.device.type == "cuda"
                    )
            for key in keys:
                if key in consumed:
                    continue
                t = self.reader.read_tensor(key, self.device)
                qwen_w4a8._set_module_param(module, key.removeprefix(prefix_strip), t)
            return saved

        base.bind_int8_tensorwise = staticmethod(_bind_int8)
        qwen_w4a8.W4A8JointTextEncoder._load_submodule_keys = _load_submodule_keys
        base._cli_convrot_patched = True

    # 2. Wan2.2 VAE saved as .safetensors
    if not getattr(vae2_2, "_cli_safetensors_patched", False):
        orig_video_vae = vae2_2._video_vae

        def _video_vae(pretrained_path=None, z_dim=16, dim=160, device="cpu", **kwargs):
            if not (pretrained_path and str(pretrained_path).lower().endswith(".safetensors")):
                return orig_video_vae(pretrained_path=pretrained_path, z_dim=z_dim, dim=dim, device=device, **kwargs)
            from safetensors.torch import load_file

            cfg = dict(
                dim=dim, z_dim=z_dim, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                attn_scales=[], temporal_downsample=[True, True, True], dropout=0.0,
            )
            cfg.update(**kwargs)
            with torch.device("meta"):
                model = vae2_2.WanVAE_(**cfg)
            model.load_state_dict(load_file(str(pretrained_path), device="cpu"), assign=True)
            return model

        vae2_2._video_vae = _video_vae
        vae2_2._cli_safetensors_patched = True

    # 3. Single-file ear_vae_44k.pyt
    cls = ear_vae.AudioVAE
    if not getattr(cls, "_cli_direct_file_patched", False):
        orig_init = cls.__init__

        def __init__(self, model_dir: str, stats_path: str, device):
            p = Path(str(model_dir))
            candidates = []
            if p.is_file():
                candidates.append(p)
            candidates += [
                p / "ear_vae_44k.pyt",
                p / "pretrained_weight" / "ear_vae_44k.pyt",
                p / "ear_vae" / "ear_vae_44k.pyt",
            ]
            found = next((c for c in candidates if c.is_file()), None)
            if found is None:
                return orig_init(self, model_dir, stats_path, device)
            self.device = device
            self.vae = ear_vae.EAR_VAE()
            self.vae.load_state_dict(torch.load(str(found), map_location="cpu", weights_only=False))
            self.vae.to(device).eval().requires_grad_(False)
            stats = ear_vae.load_file(stats_path)
            self.mean = stats["mean"].float().to(device).view(1, -1, 1)
            self.std = stats["std"].float().to(device).view(1, -1, 1)

        cls.__init__ = __init__
        cls._cli_direct_file_patched = True

    # 4. Qwen3.5 vision rotary embedding attr name (newer transformers: visual.rotary_emb, not rotary_pos_emb)
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding

    text_cls = qwen_w4a8.W4A8JointTextEncoder
    if not getattr(text_cls, "_cli_visual_rotary_patched", False):
        orig_text_init = text_cls.__init__

        def _text_init(self, *args, **kwargs):
            orig_text_init(self, *args, **kwargs)
            visual = getattr(self.model, "visual", None)
            if visual is not None and hasattr(visual, "rotary_emb"):
                visual.rotary_emb = Qwen3_5VisionRotaryEmbedding(self.model.config.vision_config).to(self.device)

        text_cls.__init__ = _text_init
        text_cls._cli_visual_rotary_patched = True


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli_atomic.py",
        description="ComfyUI-MAGI2-Atomic 独立命令行（不使用 ComfyUI 服务；调用其 backend 管线）",
    )
    p.add_argument("--prompt", required=True)
    p.add_argument("--image", default=None, help="可选首帧图（I2V）")
    _g = p.add_argument_group("R2V 多参考素材（可选，按命令行顺序分配 ref_N 槽位）")
    r2v.add_ref_args(_g)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=352)
    p.add_argument("--fps", type=float, default=12.5)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="magi2_shifted")
    p.add_argument("--attention-backend", default="Default")
    p.add_argument("--cache-mode", default="Off (Exact)")
    p.add_argument("--vram-gb", type=float, default=28.0)
    p.add_argument("--ram-gb", type=float, default=150.0)
    p.add_argument("--experts-per-batch", type=int, default=128)
    p.add_argument("--token-chunk", type=int, default=1024)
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths, pipeline, qwen_w4a8, w4a8_ops, ear_vae, vae2_2 = _import_atomic()
    _install_shims(paths, pipeline, qwen_w4a8, w4a8_ops, ear_vae, vae2_2)
    import torch
    from PIL import Image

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
            Path(args.qwen), args.prompt, code_dir, tokenizer_override=args.tokenizer,
            reference_groups=reference_spec["groups"],
        )
    else:
        cond = pipeline.encode_text_batch(
            Path(args.qwen), [args.prompt], code_dir, tokenizer_override=args.tokenizer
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
            Path(args.wan_vae), Image.open(args.image).convert("RGB"), args.width, args.height, code_dir
        )
    timings["first_frame_sec"] = round(time.time() - t0, 2)

    swap = pipeline.SwapConfig(
        vram_preset="Manual",
        experts_per_batch=args.experts_per_batch,
        token_chunk=args.token_chunk,
        prefetch=True,
        fast_grouped_mm=True,
        ram_cache_gb=args.ram_gb,
        vram_cache_gb=args.vram_gb,
        direct_io=True,
    )
    bundle = {"model_path": Path(args.main_model), "code_dir": code_dir, "swap": swap, "pinned_cache_gib": 0}

    t0 = time.time()
    samples = pipeline.sample_latents(
        bundle,
        cond,
        width=args.width,
        height=args.height,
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
        "prompt": args.prompt,
        "image": args.image,
        "references": r2v.counts(references),
        "width": args.width, "height": args.height, "fps": args.fps, "seconds": args.seconds,
        "steps": args.steps, "seed": args.seed, "sampler": args.sampler, "scheduler": args.scheduler,
        "attention_backend": args.attention_backend, "cache_mode": args.cache_mode,
        "vram_cache_gb": args.vram_gb, "ram_cache_gb": args.ram_gb,
        "timings_sec": timings, "peak_vram_gib": round(peak_vram, 2),
        "output": str(out.resolve()),
    }
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"project": report["project"], "timings_sec": timings, "peak_vram_gib": report["peak_vram_gib"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
