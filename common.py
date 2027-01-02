"""Shared command-line scaffolding for all four ``cli_*.py`` wrappers.

Every wrapper exposes the exact same full option set (model files, generation/sampling,
resolution, R2V references, LoRA and guide audio) built here.  Upstream-specific loading and
sampling stay in each CLI; options a backend cannot honour are announced with a warning on
stderr and ignored (see :func:`warn_ignored_options`).
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path
from typing import Any

import r2v
import resolution
from assets import default_model_root, parse_lora_specs

GIB = 1024 ** 3
DEFAULT_PRESET = "352p"
DEFAULT_ASPECT = "16:9"
DEFAULT_FPS = 12.5
DEFAULT_CRF = 18
DEFAULT_AUDIO_BITRATE = "192k"

LORA_HELP_BASE = (
    "加载并叠加 LoRA：PATH [STRENGTH=1.0 [SKIP_LAYERS=auto [FIRST_STEP=1 [LAST_STEP=0]]]]；"
    "PATH 可写全路径或模型目录内文件名；可重复多次"
)
GUIDE_HELP = (
    "自定义参考音频/配乐：前缀保持原声、生成画面跟随该声音"
    "（wav/flac/ogg，自动重采样 44.1k 立体声，≤31s）"
)

# Path options use ``None`` as default in the parser (so "auto discover" stays possible); each CLI
# fills them from its own ``DEFAULTS`` mapping where it needs concrete files.
MODEL_PATH_KEYS = ("main_model", "qwen", "tokenizer", "wan_vae", "turbo_vae", "ear_vae", "audio_stats")

COMMON_DEFAULTS: dict[str, Any] = {
    "fps": DEFAULT_FPS,
    "seconds": 1.0,
    "steps": 2,
    "top_k": 8,
    "sampler": "euler",
    "scheduler": "simple",
    "attention_backend": "Default",
    "cache_mode": "Off (Exact)",
    "video_shift": 7.0,
    "audio_shift": 3.0,
    "tile_size": 0,
    "quality": "balanced",
    "bits": "auto",
    "tier_mode": "自动分层（推荐）",
    "vram_gb": 0.0,
    "ram_gb": 0.0,
    "trunk_layers": -1,
}

OPTION_LABELS: dict[str, str] = {
    "model_root": "--model-root",
    "main_model": "--main-model",
    "qwen": "--qwen",
    "tokenizer": "--tokenizer",
    "wan_vae": "--wan-vae",
    "turbo_vae": "--turbo-vae",
    "ear_vae": "--ear-vae",
    "audio_stats": "--audio-stats",
    "fps": "--fps",
    "seconds": "--seconds",
    "steps": "--steps",
    "top_k": "--top-k",
    "sampler": "--sampler",
    "scheduler": "--scheduler",
    "attention_backend": "--attention-backend",
    "cache_mode": "--cache-mode",
    "video_shift": "--video-shift",
    "audio_shift": "--audio-shift",
    "tile_size": "--tile-size",
    "quality": "--quality",
    "bits": "--bits",
    "tier_mode": "--tier-mode",
    "vram_gb": "--vram-gb",
    "ram_gb": "--ram-gb",
    "trunk_layers": "--trunk-layers",
    "guide_audio": "--guide-audio",
    "no_ref_video_audio": "--no-ref-video-audio",
}


class _MarkSet(argparse.Action):
    """``store`` action that also records the destination name on ``args._explicit``."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        explicit = getattr(namespace, "_explicit", None)
        if explicit is None:
            explicit = set()
            setattr(namespace, "_explicit", explicit)
        explicit.add(self.dest)


def _opt(help_text: str, default: Any, **kwargs: Any) -> dict[str, Any]:
    return {"action": _MarkSet, "default": default, "help": help_text, **kwargs}


def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    defaults: dict[str, Any] | None = None,
    lora_note: str = "",
    attention_modes: dict[str, str] | None = None,
) -> None:
    """Add the full argument set shared by every CLI (identical names and groups everywhere)."""
    d = {**COMMON_DEFAULTS, **(defaults or {})}
    modes = tuple(attention_modes) if attention_modes else ATTENTION_MODES

    g_io = parser.add_argument_group("输入输出")
    g_io.add_argument("--image", default=None, help="首帧参考图路径（I2V，可选；与 R2V 参考素材可同时使用）")
    g_io.add_argument("--prompt", default=None, help="提示词；也可用 --prompt-file")
    g_io.add_argument("--prompt-file", default=None, help="提示词文本文件（UTF-8）")
    g_io.add_argument("--output", required=True, help="输出 MP4 路径")
    g_io.add_argument("--seed", type=int, default=None, help="随机种子（默认自动随机生成；实际值写入日志与报告）")
    g_io.add_argument("--crf", type=int, default=DEFAULT_CRF, help=f"H.264 CRF（默认 {DEFAULT_CRF}）")
    g_io.add_argument("--audio-bitrate", default=DEFAULT_AUDIO_BITRATE, help=f"AAC 音频码率（默认 {DEFAULT_AUDIO_BITRATE}）")
    g_io.add_argument("--report-json", default=None, help="把运行参数/耗时/显存峰值写成 JSON")

    g_model = parser.add_argument_group("模型文件（默认在 models/magi-2 下自动查找）")
    g_model.add_argument("--model-root", **_opt(
        "权重根目录，默认 <项目>/models/magi-2（或环境变量 MAGI2_MODEL_ROOT）", None))
    g_model.add_argument("--main-model", "--model", dest="main_model", **_opt(
        "主扩散模型：magi2_qtip_2bit.safetensors 或分片目录", None))
    g_model.add_argument("--qwen", **_opt("Qwen3.5-27B 量化文本编码器 safetensors", None))
    g_model.add_argument("--tokenizer", "--qwen-tokenizer", dest="tokenizer", **_opt(
        "Qwen3.5-27B 分词器/config 目录（config.json + tokenizer.json 等）", None))
    g_model.add_argument("--wan-vae", "--vae", dest="wan_vae", **_opt(
        "Wan2.2 VAE（wan2.2_vae.safetensors 或 Wan2.2_VAE.pth），用于首帧/参考编码", None))
    g_model.add_argument("--turbo-vae", **_opt("TurboVAED 目录（config.json + model.safetensors）", None))
    g_model.add_argument("--ear-vae", "--audio-decoder", dest="ear_vae", **_opt(
        "εar-VAE 权重 ear_vae_44k.pyt 或其所在目录", None))
    g_model.add_argument("--audio-stats", **_opt("audio_latent_stats.safetensors", None))

    res_g = parser.add_argument_group("分辨率")
    resolution.add_preset_args(res_g, default_preset=DEFAULT_PRESET, default_aspect=DEFAULT_ASPECT)

    refs_g = parser.add_argument_group("R2V 多参考素材（可选，按命令行顺序分配 ref_N 槽位）")
    r2v.add_ref_args(refs_g)

    lg_g = parser.add_argument_group("LoRA / 自定义参考音频（可选）")
    lg_g.add_argument(
        "--lora", dest="loras_raw", nargs="+", action="append", metavar="ARG", default=None,
        help=LORA_HELP_BASE + (f"；{lora_note}" if lora_note else ""),
    )
    lg_g.add_argument("--guide-audio", metavar="PATH", default=None, help=GUIDE_HELP)

    g_gen = parser.add_argument_group("生成与采样")
    g_gen.add_argument("--fps", type=float, **_opt(f"帧率（默认 {d['fps']}）", d["fps"]))
    g_gen.add_argument("--seconds", type=float, **_opt(f"时长秒数（默认 {d['seconds']}）", d["seconds"]))
    g_gen.add_argument("--steps", type=int, **_opt(f"去噪步数（默认 {d['steps']}）", d["steps"]))
    g_gen.add_argument("--top-k", type=int, **_opt(f"MoE 每 token 激活专家数（默认 {d['top_k']}）", d["top_k"]))
    g_gen.add_argument("--sampler", **_opt(f"采样器名称（默认 {d['sampler']}）", d["sampler"]))
    g_gen.add_argument("--scheduler", **_opt(f"调度器名称（默认 {d['scheduler']}）", d["scheduler"]))
    g_gen.add_argument("--attention-backend", **_opt(
        f"注意力后端（默认 {d['attention_backend']}；可选: {' / '.join(modes)}；不支持的模式直接报错）",
        d["attention_backend"]))
    g_gen.add_argument("--cache-mode", **_opt(f"步间缓存（默认 {d['cache_mode']}）", d["cache_mode"]))
    g_gen.add_argument("--video-shift", type=float, **_opt(f"视频 shift（默认 {d['video_shift']}）", d["video_shift"]))
    g_gen.add_argument("--audio-shift", type=float, **_opt(f"音频 shift（默认 {d['audio_shift']}）", d["audio_shift"]))
    g_gen.add_argument("--tile-size", type=int, **_opt(f"视频解码空间分块像素（默认 {d['tile_size']} 不分块）", d["tile_size"]))
    g_gen.add_argument("--quality", **_opt(f"Mamad 量化档位 fast/balanced/best（默认 {d['quality']}）", d["quality"]))
    g_gen.add_argument("--bits", **_opt(f"Mamad 自定义精度（默认 {d['bits']}）", d["bits"]))
    g_gen.add_argument("--tier-mode", **_opt(f"FeiHou 分层模式（默认 {d['tier_mode']}）", d["tier_mode"]))
    g_gen.add_argument("--vram-gb", type=float, **_opt(f"额外显存预留 GiB（默认 {d['vram_gb']}）", d["vram_gb"]))
    g_gen.add_argument("--ram-gb", type=float, **_opt(f"额外内存预留 GiB / Mamad ram_gb（0=自动，默认 {d['ram_gb']}）", d["ram_gb"]))
    g_gen.add_argument("--trunk-layers", type=int, **_opt(f"Mamad trunk 层数（-1=自动，默认 {d['trunk_layers']}）", d["trunk_layers"]))


# Canonical attention modes shared by all four CLIs.  ``Default`` is the only one every upstream
# implements natively (exact full attention); the rest are mapped per CLI and rejected by CLIs
# whose upstream lacks them.
ATTENTION_MODES = ("Default", "Flash", "SageAttention", "ComfyKitchen", "Sol Sparse", "Spark", "Mamad")

ATTENTION_ALIASES: dict[str, str] = {
    "default": "Default", "comfydefault": "Default", "pytorch": "Default",
    "pytorchattention": "Default", "full": "Default",
    "flash": "Flash", "flashh8": "Flash", "flashexact": "Flash",
    "sage": "SageAttention", "sageattention": "SageAttention",
    "sageattention2": "SageAttention", "sageattention28bit": "SageAttention",
    "comfykitchen": "ComfyKitchen", "kitchen": "ComfyKitchen", "kitchenattention": "ComfyKitchen",
    "comfykitchenattention": "ComfyKitchen", "comfykitchenint8": "ComfyKitchen",
    "kitchen8bit": "ComfyKitchen", "ck": "ComfyKitchen",
    "sol": "Sol Sparse", "solsparse": "Sol Sparse", "solattn": "Sol Sparse",
    "spark": "Spark", "sparkattn": "Spark",
    "mamad": "Mamad", "mamadattention": "Mamad", "mamadattn": "Mamad",
}


def canonical_attention_backend(value: str | None) -> str:
    """Fold a spelling (``kitchen (8-bit)``, ``Mamad Attention``, ...) to the shared canonical name."""
    key = "".join(ch for ch in str(value or "").lower() if ch.isalnum())
    name = ATTENTION_ALIASES.get(key)
    if name is None:
        raise ValueError(f"未知注意力模式 {value!r}；可选: {', '.join(ATTENTION_MODES)}")
    return name


def resolve_attention_backend(value: str | None, project_name: str, modes: dict[str, str]) -> str:
    """Return the canonical mode after checking that ``project_name`` natively supports it.

    ``modes`` maps each supported canonical name to the upstream's own mode token; unsupported
    modes raise ``ValueError`` (no silent fallback).
    """
    canonical = canonical_attention_backend(value)
    if canonical not in modes:
        raise ValueError(f"{project_name} 不支持注意力模式 {canonical}（支持: {', '.join(modes)}）")
    return canonical


def warn_unsupported(option: str, project_name: str, detail: str = "") -> None:
    """Warn on stderr that an upstream cannot honour ``option`` (it will be ignored)."""
    extra = f"（{detail}）" if detail else ""
    print(f"告警: {option} 在当前上游（{project_name}）不受支持，已忽略{extra}", file=sys.stderr)


def warn_ignored_options(args: argparse.Namespace, project_name: str, dests: tuple[str, ...]) -> None:
    """Warn for each explicitly supplied option in ``dests`` (unsupported by this CLI's upstream)."""
    explicit = getattr(args, "_explicit", set())
    for dest in dests:
        if dest in explicit:
            warn_unsupported(OPTION_LABELS[dest], project_name)


def resolve_model_paths(args: argparse.Namespace, defaults: dict[str, Any]) -> dict[str, str]:
    """Explicit model-file overrides falling back to the auto-discovered ``defaults`` paths."""
    return {k: str(getattr(args, k) or defaults[k]) for k in MODEL_PATH_KEYS}


def read_prompt(args: argparse.Namespace) -> str:
    """Resolve ``--prompt`` / ``--prompt-file`` into one non-empty prompt string."""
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


def resolve_common_args(args: argparse.Namespace, *, model_root: str | None = None) -> dict[str, Any]:
    """Validate and resolve the arguments shared by every CLI."""
    width, height = resolution.resolve_dimensions(args.preset, args.aspect_ratio, args.width, args.height)
    prompt = read_prompt(args)
    if args.seed is None:
        args.seed = secrets.randbelow(2 ** 31)
        print(f"[seed] 未指定 --seed，随机生成: {args.seed}", flush=True)
    if args.image and not Path(args.image).expanduser().is_file():
        raise FileNotFoundError(f"首帧参考图不存在: {args.image}")
    references = r2v.collect(args)
    r2v.validate_files(references)
    lora_root = Path(model_root).expanduser() if model_root else default_model_root()
    lora_specs = parse_lora_specs(args.loras_raw, model_root=lora_root)
    return {
        "width": width,
        "height": height,
        "prompt": prompt,
        "references": references,
        "lora_specs": lora_specs,
    }


def warn_ignored_lora_fields(lora_specs: list[dict[str, Any]], project_name: str) -> None:
    """Warn when a backend only consumes PATH/STRENGTH but extra LoRA tuning fields were given."""
    for i, spec in enumerate(lora_specs, 1):
        if str(spec["skip_layers"]).lower() not in ("", "auto", "none") or spec["first_step"] != 1 or spec["last_step"]:
            print(
                f"提示: 第 {i} 个 LoRA 的 SKIP_LAYERS/步数范围在 {project_name} 上游不受支持，"
                "仅应用 PATH 与 STRENGTH",
                file=sys.stderr,
            )


def write_report(report: dict[str, Any], report_json: str | None) -> Path | None:
    """Write the JSON report when requested (creating parent folders) and return its path."""
    if not report_json:
        return None
    path = Path(report_json).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
