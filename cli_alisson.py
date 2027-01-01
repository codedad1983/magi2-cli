"""Command line interface for the standalone MAGI-2 image-to-video runner."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # keep __pycache__ out of the pristine upstream checkout

import argparse
import json
import math
import re
import time
from pathlib import Path

from assets import check_assets, default_model_root, manifest_dict
from runner import (
    ATTENTION_BACKENDS, CACHE_MODES, SAMPLERS, AssetsMissingError, GenerateSettings,
    build_plan, check_environment, generate, resolve_dimensions,
)
from tiering import GIB, PlanRequest, detect_hardware, load_inventory, plan_memory

ASPECT_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")
PRESETS = ("352p", "540p", "720p")


class _RefAction(argparse.Action):
    """Append a typed R2V reference entry, preserving command-line order across ref flags."""

    def __init__(self, option_strings, dest, kind="image", **kwargs):
        self.kind = kind
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        entries = getattr(namespace, "references", None)
        if entries is None:
            entries = []
            setattr(namespace, "references", entries)
        if self.kind == "video_audio":
            entries.append({"kind": "video_audio", "video": str(values[0]), "audio": str(values[1])})
        elif self.kind == "video":
            entries.append({"kind": "video", "path": str(values), "include_audio": True})
        else:
            entries.append({"kind": self.kind, "path": str(values)})


def _valid_skip_layers(text: str) -> bool:
    t = str(text).strip().lower()
    if t in ("", "auto", "none"):
        return True
    for part in t.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            return False
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if not (0 <= lo <= hi <= 39):
            return False
    return True


def _resolve_lora_path(value: str, model_root: str | Path | None = None) -> Path | None:
    """An existing path, or a file name looked up under the model root (and its loras/ folder)."""
    p = Path(value).expanduser()
    if p.is_file():
        return p.resolve()
    if not p.is_absolute() and model_root:
        root = Path(model_root).expanduser()
        for cand in (root / value, root / "loras" / value, root.parent / value):
            if cand.is_file():
                return cand.resolve()
    return None


def parse_lora_specs(raw: list[list[str]] | None, model_root: str | Path | None = None) -> list[dict]:
    """``--lora PATH [STRENGTH [SKIP_LAYERS [FIRST_STEP [LAST_STEP]]]]`` -> upstream LoRA specs.

    ``PATH`` may be a full path or a file name inside the model directory (e.g. a LoRA placed
    next to the base weights, or under ``loras/``).
    """
    out: list[dict] = []
    for i, vals in enumerate(raw or [], 1):
        if not 1 <= len(vals) <= 5:
            raise ValueError(
                f"第 {i} 个 --lora 需要 1..5 个值：PATH [STRENGTH [SKIP_LAYERS [FIRST_STEP [LAST_STEP]]]]"
            )
        path = _resolve_lora_path(vals[0], model_root)
        if path is None:
            extra = f"（也不在模型目录 {model_root} 或其 loras/ 下）" if model_root else ""
            raise ValueError(f"第 {i} 个 LoRA 文件不存在: {vals[0]}{extra}")
        try:
            strength = float(vals[1]) if len(vals) > 1 else 1.0
            skip_layers = str(vals[2]) if len(vals) > 2 else "auto"
            first_step = int(vals[3]) if len(vals) > 3 else 1
            last_step = int(vals[4]) if len(vals) > 4 else 0
        except ValueError as exc:
            raise ValueError(f"第 {i} 个 --lora 参数无法解析: {exc}") from None
        if not math.isfinite(strength):
            raise ValueError(f"第 {i} 个 --lora 的 STRENGTH 必须是有限数值")
        if not _valid_skip_layers(skip_layers):
            raise ValueError(
                f"第 {i} 个 --lora 的 SKIP_LAYERS 非法: {skip_layers!r}（用 auto / none / 0,1,38-39）"
            )
        if not (1 <= first_step <= 64) or not (0 <= last_step <= 64):
            raise ValueError(f"第 {i} 个 --lora 的步数超出范围（FIRST_STEP 1..64，LAST_STEP 0..64）")
        if last_step and last_step < first_step:
            raise ValueError(f"第 {i} 个 --lora 的 LAST_STEP 不能小于 FIRST_STEP")
        out.append({
            "path": str(path), "strength": strength, "skip_layers": skip_layers,
            "first_step": first_step, "last_step": last_step,
        })
    return out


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
    g.add_argument("--preset", default="540p", choices=PRESETS, help="分辨率档位（默认 540p）")
    g.add_argument("--aspect-ratio", default="16:9", choices=ASPECT_RATIOS, help="画幅（默认 16:9）")
    g.add_argument("--width", type=int, default=0, help="自定义宽度（16 的倍数；与 --height 同时给出时覆盖 preset）")
    g.add_argument("--height", type=int, default=0, help="自定义高度（16 的倍数）")
    g.add_argument("--fps", type=float, default=12.5, choices=(12.5, 25.0), help="帧率（12.5 或 25，默认 12.5）")
    g.add_argument("--seconds", type=float, default=5.0, help="时长秒数（默认 5.0）")
    g.add_argument("--steps", type=int, default=8, help="去噪步数（默认 8；4 步容易重影，不推荐）")
    g.add_argument("--top-k", type=int, default=8, help="MoE 每 token 激活专家数（默认 8）")
    g.add_argument("--sampler", default="unipc2_bh2_logsnr", choices=SAMPLERS, help="采样器（默认 unipc2_bh2_logsnr）")
    g.add_argument("--attention-backend", default="Auto", choices=ATTENTION_BACKENDS, help="注意力后端（默认 Auto：RTX 30/40/50 等用 Mamad，否则 Default）")
    g.add_argument("--cache-mode", default="Off (Exact)", choices=CACHE_MODES, help="步间缓存（默认 Exact；Fast/Turbo 会牺牲部分运动细节换速度）")
    g.add_argument("--video-shift", type=float, default=7.0, help="视频 shift（默认 7.0）")
    g.add_argument("--audio-shift", type=float, default=3.0, help="音频 shift（默认 3.0）")
    g.add_argument("--prompt-tokens", type=int, default=96, help="仅用于内存规划：估算提示词 token 数（默认 96）")


def _add_interactive_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("R2V 多参考素材 / 自定义参考音频 / LoRA（均可选，按命令行出现顺序生效）")
    g.add_argument("--ref-image", dest="references", action=_RefAction, kind="image", metavar="PATH",
                   default=argparse.SUPPRESS, help="R2V 参考图，可重复（最多 50 张；槽位 ref_N / figure_N 按出现顺序）")
    g.add_argument("--ref-video", dest="references", action=_RefAction, kind="video", metavar="PATH",
                   default=argparse.SUPPRESS, help="R2V 参考视频（2-30 秒，最多 10 段）；默认同时使用其自带音轨（静音则忽略）")
    g.add_argument("--ref-video-audio", dest="references", action=_RefAction, kind="video_audio",
                   nargs=2, metavar=("VIDEO", "AUDIO"), default=argparse.SUPPRESS,
                   help="R2V 参考视频并显式配对另一条参考音频文件")
    g.add_argument("--ref-audio", dest="references", action=_RefAction, kind="audio", metavar="PATH",
                   default=argparse.SUPPRESS, help="R2V 独立参考音频（2-30 秒，最多 10 段；槽位 audio_N）")
    g.add_argument("--no-ref-video-audio", action="store_true",
                   help="--ref-video 不自动带入视频自带音轨")
    g.add_argument("--guide-audio", metavar="PATH", default=None,
                   help="自定义参考音频/配乐：前缀保持原声、生成画面跟随该声音（wav/flac/ogg，自动重采样 44.1k 立体声，≤31s）")
    g.add_argument("--lora", dest="loras_raw", nargs="+", action="append", metavar="ARG", default=None,
                   help="加载并叠加 LoRA：PATH [STRENGTH=1.0 [SKIP_LAYERS=auto [FIRST_STEP=1 [LAST_STEP=0]]]]；"
                        "PATH 可写全路径或模型目录内文件名（如 magi2_dmd2_v3_4-6step_WIP_g0042.safetensors）；"
                        "可重复多次，例如 --lora a.safetensors 0.8 auto 1 0")


def _add_memory_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("三级内存 / 性能")
    g.add_argument("--vram-gb", type=float, default=None, help="显存权重缓存预算 GiB（默认自动：可用显存 - 激活工作集 - 1.5）")
    g.add_argument("--ram-gb", type=float, default=None, help="内存权重缓存预算 GiB（默认自动：可用内存 - max(20, 22%%总内存)）")
    g.add_argument("--experts-per-batch", type=int, default=None, help="每批计算的专家数（默认按可用显存自动）")
    g.add_argument("--token-chunk", type=int, default=None, help="token 分块（默认按可用显存自动）")
    g.add_argument("--tile-size", type=int, default=-1, help="TurboVAED 解码空间分块像素（-1 自动，0 不分块）")
    g.add_argument("--nvme-gbps", type=float, default=6.0, help="仅用于规划估算的 NVMe 顺序带宽 GiB/s（默认 6.0，不是实测值）")
    g.add_argument("--no-prefetch", action="store_true", help="关闭 NVMe/内存预取（调试用，更慢）")
    g.add_argument("--no-triton", action="store_true", help="关闭 Triton 分组 GEMM（调试用，更慢）")
    g.add_argument("--no-direct-io", action="store_true", help="关闭 O_DIRECT/无缓冲直读（调试用）")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python cli_alisson.py",
        description="MAGI-2 独立图生视频 / R2V 多参考素材 CLI（不依赖 ComfyUI；显存 / 内存 / NVMe 三级权重分层）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python cli_alisson.py check\n"
            "  python cli_alisson.py plan --preset 540p --seconds 5 --steps 8\n"
            "  python cli_alisson.py generate --image ref.png --prompt \"...\" --output out.mp4\n"
            "  python cli_alisson.py generate --ref-image a.png --ref-image b.png --prompt \"ref_1 meets ref_2 ...\" --preset 352p --output r2v.mp4\n"
            "  python cli_alisson.py generate --image ref.png --prompt \"...\" --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 1.0 auto 1 0 --output out.mp4\n"
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", aliases=["i2v"], help="生成带立体声的视频：I2V 首帧 / R2V 多参考素材 / LoRA / 自定义参考音频")
    _add_asset_args(gen)
    _add_spec_args(gen)
    _add_memory_args(gen)
    gi = gen.add_argument_group("输入输出")
    gi.add_argument("--image", default=None, help="首帧参考图路径（I2V，可选；与 R2V 参考素材可同时使用）")
    gi.add_argument("--prompt", default=None, help="提示词；也可用 --prompt-file")
    gi.add_argument("--prompt-file", default=None, help="提示词文本文件（UTF-8）")
    gi.add_argument("--output", required=True, help="输出 MP4 路径")
    gi.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    gi.add_argument("--crf", type=int, default=18, help="H.264 CRF（默认 18）")
    gi.add_argument("--audio-bitrate", default="192k", help="AAC 音频码率（默认 192k）")
    gi.add_argument("--report-json", default=None, help="把内存规划/耗时/三级缓存统计写成 JSON")
    _add_interactive_args(gen)

    plan = sub.add_parser("plan", help="只做三级内存规划和缺失文件检查，不加载权重")
    _add_asset_args(plan)
    _add_spec_args(plan)
    _add_memory_args(plan)
    plan.add_argument("--json", action="store_true", help="输出 JSON")

    chk = sub.add_parser("check", help="检查运行环境、权重完整性和缺失文件清单")
    _add_asset_args(chk)
    chk.add_argument("--json", action="store_true", help="输出 JSON")
    chk.add_argument("--write-manifest", default=None, help="把缺失文件清单写入指定 JSON 路径（如 missing_assets.json）")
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


def _print_missing(check, stream=sys.stderr) -> None:
    if not check.missing:
        return
    print("缺少以下模型文件（不会自动下载）：", file=stream)
    for item in check.missing:
        print(f"  - [{item.id}] {item.title}", file=stream)
        for f in item.files:
            url = f"{item.endpoint_example}/{item.repo}/resolve/main/{f}"
            print(f"      目标: {Path(item.target_dir) / f}", file=stream)
            print(f"      下载: {url}", file=stream)
    print("完成后重新运行；或运行 ./python/python.exe tools/download_missing.py（从国内镜像 hf-mirror.com 下载）。", file=stream)


def cmd_check(args: argparse.Namespace) -> int:
    chk = check_assets(args.model_root, **_asset_overrides(args))
    env = check_environment()
    hw = detect_hardware(chk.model_root)
    manifest = manifest_dict(chk)
    if args.write_manifest:
        p = Path(args.write_manifest).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload = {"assets": manifest, "environment": env, "hardware": hw.to_dict()}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("运行环境")
        for k in ("torch", "torch_cuda", "cuda_available", "gpu", "cudnn", "triton", "comfy_kitchen",
                  "transformers", "safetensors", "diffusers", "einops", "soundfile", "imageio_ffmpeg"):
            if k in env:
                print(f"  {k:16s} {env[k]}")
        print("硬件")
        print(f"  GPU: {hw.gpu_name or '未检测到 CUDA GPU'} | 显存 {hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB 可用")
        print(f"  内存: {hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GiB 可用 | 模型盘剩余 {hw.disk_free_gb:.1f} GiB")
        print(f"模型目录: {chk.model_root}")
        labels = {
            "model": "主模型 magi2_qtip_2bit", "qwen": "Qwen3.5-27B 文本编码器",
            "qwen_tokenizer": "Qwen3.5-27B 分词器/config", "turbo_vae": "TurboVAED 视频解码器",
            "wan_vae": "Wan2.2 VAE（首帧编码）", "ear_vae": "εar-VAE 44.1k 音频解码器",
            "audio_stats": "音频 latent 统计量",
        }
        for k, v in chk.paths.as_dict().items():
            print(f"  [{'OK' if v else 'MISSING':>7}] {labels.get(k, k)}: {v or '-'}")
        if getattr(chk, "loras", None):
            print(f"  [ {'可选':>5}] LoRA（--lora 可直接写文件名）: " + ", ".join(p.name for p in chk.loras))
        if chk.missing:
            print()
            _print_missing(chk, sys.stdout)
            total = sum(m.approx_bytes for m in chk.missing)
            print(f"\n共缺 {len(chk.missing)} 项，约 {total / 1e6:.1f} MB（{total / GIB:.2f} GiB）。")
            print("状态: 尚不能生成；补齐后重新运行 check。")
        else:
            print("\n状态: 全部就绪，可以运行 generate。")
        if args.write_manifest:
            print(f"缺失清单已写入: {Path(args.write_manifest).resolve()}")
    return 0 if chk.ok else 1


def cmd_plan(args: argparse.Namespace) -> int:
    try:
        width, height = resolve_dimensions(args.preset, args.aspect_ratio, args.width, args.height)
    except ValueError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2
    s = GenerateSettings(
        image="", prompt="", output="", width=width, height=height, fps=args.fps, seconds=args.seconds,
        steps=args.steps, top_k=args.top_k, sampler=args.sampler, attention_backend=args.attention_backend,
        cache_mode=args.cache_mode, video_shift=args.video_shift, audio_shift=args.audio_shift,
        tile_size=args.tile_size, use_triton=not args.no_triton, prefetch=not args.no_prefetch,
        direct_io=not args.no_direct_io, vram_cache_gb=args.vram_gb, ram_cache_gb=args.ram_gb,
        experts_per_batch=args.experts_per_batch, token_chunk=args.token_chunk,
        prompt_tokens=args.prompt_tokens, nvme_gbps=args.nvme_gbps, model_root=args.model_root,
        assets=_asset_overrides(args),
    )
    try:
        plan, chk, hw = build_plan(s, check_assets_first=False)
    except AssetsMissingError as exc:
        print("无法规划：找不到主模型文件。", file=sys.stderr)
        _print_missing(exc.check)
        return 2
    if args.json:
        payload = {
            "plan": plan.to_dict(),
            "assets": manifest_dict(chk),
            "runtime_hint": {
                "vram_preset": "Manual", "vram_cache_gb": plan.vram_cache_gb,
                "ram_cache_gb": plan.ram_cache_gb, "experts_per_batch": plan.experts_per_batch,
                "token_chunk": plan.token_chunk, "tile_size": plan.tile_size,
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for line in plan.summary_lines():
            print(line)
        if chk.missing:
            print("\n注意：以上规划只依赖主模型；实际 generate 前还需要补齐:")
            for item in chk.missing:
                print(f"  - [{item.id}] {item.title} -> {Path(item.target_dir)}")
            print("  运行 python cli_alisson.py check 查看完整下载清单。")
    return 0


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

    references = [dict(e) for e in getattr(args, "references", [])]
    if getattr(args, "no_ref_video_audio", False):
        for entry in references:
            if entry.get("kind") == "video":
                entry["include_audio"] = False
    if not args.image and not references:
        print("参数错误: 需要 --image（首帧 I2V）或至少一个 R2V 参考素材（--ref-image/--ref-video/--ref-audio）",
              file=sys.stderr)
        return 2
    if args.image and not Path(args.image).expanduser().is_file():
        print(f"文件错误: 首帧参考图不存在: {args.image}", file=sys.stderr)
        return 2
    for entry in references:
        for key in ("path", "video", "audio"):
            if key in entry and not Path(entry[key]).expanduser().is_file():
                print(f"文件错误: R2V 参考素材不存在: {entry[key]}", file=sys.stderr)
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
        use_triton=not args.no_triton, prefetch=not args.no_prefetch, direct_io=not args.no_direct_io,
        vram_cache_gb=args.vram_gb, ram_cache_gb=args.ram_gb, experts_per_batch=args.experts_per_batch,
        token_chunk=args.token_chunk, crf=args.crf, audio_bitrate=args.audio_bitrate,
        prompt_tokens=args.prompt_tokens, nvme_gbps=args.nvme_gbps, model_root=args.model_root,
        assets=_asset_overrides(args), report_json=args.report_json,
        references=references, loras=loras, guide_audio=args.guide_audio,
    )
    try:
        generate(s)
    except AssetsMissingError as exc:
        print("缺少模型文件，无法生成：", file=sys.stderr)
        _print_missing(exc.check)
        return 2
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
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check":
        return cmd_check(args)
    if args.command == "plan":
        return cmd_plan(args)
    if args.command in ("generate", "i2v"):
        return cmd_generate(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
