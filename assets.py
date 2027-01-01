"""Shared model-asset discovery and optional LoRA lookup for every ``cli_*.py``.

Weights, tokenizer, decoders and optional LoRAs are located under ``models/magi-2`` (or
``MAGI2_MODEL_ROOT``) with automatic fallback across the directory layouts seen in the wild.
Nothing is downloaded or created here.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent

QWEN_TOKENIZER_FILES: tuple[str, ...] = (
    "chat_template.jinja", "config.json", "generation_config.json", "merges.txt",
    "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "video_preprocessor_config.json", "vocab.json",
)
TURBO_VAED_FILES: tuple[str, ...] = ("config.json", "model.safetensors")


@dataclass
class AssetPaths:
    model: Path | None = None
    qwen: Path | None = None
    qwen_tokenizer: Path | None = None
    turbo_vae: Path | None = None
    wan_vae: Path | None = None
    ear_vae: Path | None = None
    audio_stats: Path | None = None

    def as_dict(self) -> dict[str, str | None]:
        return {k: (str(v) if v is not None else None) for k, v in asdict(self).items()}


def _first_file(root: Path, *names: str) -> Path | None:
    for name in names:
        p = root / name
        if p.is_file():
            return p.resolve()
    return None


def _is_dir_with(path: Path | None, required: Iterable[str]) -> bool:
    return path is not None and path.is_dir() and all((path / f).is_file() for f in required)


def _resolve_model(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_file() and p.suffix.lower() == ".safetensors":
            return p
        if p.is_dir() and any(p.glob("*.safetensors")):
            return p
        raise FileNotFoundError(f"--model 不是有效的 safetensors 文件或分片目录: {p}")
    file = _first_file(
        root, "magi2_qtip_2bit.safetensors", "magi2_qtip2_2bit.safetensors",
        "magi2_qtip_15_mix.safetensors", "magi2_qtip15.safetensors",
    )
    if file is not None:
        return file
    for name in ("qtip_2bit_sharded", "qtip_2bit", "qtip_15_mix_sharded", "w4a8_sharded", "magi2"):
        p = root / name
        if p.is_dir() and (any(p.glob("*.safetensors")) or (p / "model.safetensors.index.json").is_file()):
            return p.resolve()
    # Last resort: any single magi2*.safetensors (never qwen*.safetensors).
    cands = sorted(root.glob("magi2*.safetensors"), key=lambda q: q.stat().st_size, reverse=True)
    for p in cands:
        if "qwen" not in p.name.lower() and "wan" not in p.name.lower():
            return p.resolve()
    return None


def _resolve_qwen(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--qwen 权重不存在: {p}")
        return p
    file = _first_file(
        root, "qwen3.5_27b_int8_convrot.safetensors", "qwen3_5_27b_text_int8_convrot.safetensors",
        "qwen3.5_27b_w4a8_int.safetensors", "qwen3.5_27b_w4a8_int8.safetensors",
    )
    if file is not None:
        return file
    for pat in ("qwen*.safetensors", "Qwen*.safetensors"):
        for p in sorted(root.glob(pat)):
            if p.is_file():
                return p.resolve()
    return None


def _resolve_qwen_tokenizer(root: Path, qwen: Path | None, override: str | None) -> Path | None:
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    candidates += [
        root / "qwen_tokenizer", root / "qwen3.5-27b-tokenizer", root / "Qwen3.5-27B",
        root / "qwen3.5_27b_tokenizer", root / "text_encoder",
    ]
    if qwen is not None:
        candidates += [qwen.parent, qwen.parent / "Qwen3.5-27B"]
    for c in candidates:
        if c.is_dir() and all((c / name).is_file() for name in QWEN_TOKENIZER_FILES):
            return c.resolve()
    return None


def _resolve_turbo(root: Path, override: str | None) -> Path | None:
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    candidates += [root / "turbo_vae", root / "turbo_vaed", root / "vae" / "turbo_vae", root / "video_decoder"]
    for c in candidates:
        if _is_dir_with(c, TURBO_VAED_FILES):
            return c.resolve()
    return None


def _resolve_wan_vae(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--vae 权重不存在: {p}")
        return p
    return _first_file(
        root, "wan2.2_vae.safetensors", "Wan2.2_VAE.safetensors", "wan2.2_vae.pth", "Wan2.2_VAE.pth",
        "vae/Wan2.2_VAE.pth", "vae/wan2.2_vae.safetensors",
    )


def _resolve_ear(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_dir():
            p = next((c for c in (
                p / "ear_vae_44k.pyt", p / "pretrained_weight" / "ear_vae_44k.pyt",
            ) if c.is_file()), p / "ear_vae_44k.pyt")
        if not p.is_file():
            raise FileNotFoundError(f"--audio-decoder 权重不存在: {p}")
        return p.resolve()
    return _first_file(
        root, "ear_vae/ear_vae_44k.pyt", "ear_vae/pretrained_weight/ear_vae_44k.pyt",
        "ear_vae_44k.pyt", "pretrained_weight/ear_vae_44k.pyt",
        "vae/ear_vae/pretrained_weight/ear_vae_44k.pyt", "audio_vae/pretrained_weight/ear_vae_44k.pyt",
    )


def _resolve_stats(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--audio-stats 文件不存在: {p}")
        return p
    return _first_file(root, "audio_latent_stats.safetensors", "text_encoder/audio_latent_stats.safetensors")


def discover_loras(root: Path) -> list[Path]:
    """Optional LoRA files placed next to the weights (or under loras/), excluding model weights."""
    root = Path(root)
    found: list[Path] = []
    candidates = sorted(root.glob("*.safetensors"))
    lora_dir = root / "loras"
    if lora_dir.is_dir():
        candidates += sorted(lora_dir.glob("*.safetensors"))
    auxiliary = {"audio_latent_stats.safetensors", "expert_ids.safetensors"}
    for p in candidates:
        if not p.is_file() or p.name.lower() in auxiliary:
            continue
        n = p.name.lower()
        if n.startswith(("qwen", "wan", "magi2_qtip", "magi2_ltx", "magi2_w4a8")) and not any(
            k in n for k in ("lora", "dmd")
        ):
            continue
        if p.stat().st_size > 4 * 1024**3:  # never mistake base weights for LoRA
            continue
        if p not in found:
            found.append(p.resolve())
    return found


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


def parse_lora_specs(raw: list[list[str]] | None, model_root: str | Path | None = None) -> list[dict]:
    """``--lora PATH [STRENGTH [SKIP_LAYERS [FIRST_STEP [LAST_STEP]]]]`` -> LoRA specs.

    ``PATH`` may be a full path or a file name inside the model directory (e.g. a LoRA placed
    next to the base weights, or under ``loras/``).
    """
    out: list[dict] = []
    for i, vals in enumerate(raw or [], 1):
        if not 1 <= len(vals) <= 5:
            raise ValueError(
                f"第 {i} 个 --lora 需要 1..5 个值：PATH [STRENGTH [SKIP_LAYERS [FIRST_STEP [LAST_STEP]]]]"
            )
        path = resolve_lora_path(vals[0], model_root)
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


def resolve_lora_path(value: str, model_root: str | Path | None = None) -> Path | None:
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


def default_model_root() -> Path:
    env = os.environ.get("MAGI2_MODEL_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    local = ROOT / "models" / "magi-2"
    if local.is_dir():
        return local
    return (Path.cwd() / "models" / "magi-2").resolve()


@dataclass
class AssetCheck:
    model_root: Path
    paths: AssetPaths
    loras: list[Path] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all((
            self.paths.model, self.paths.qwen, self.paths.qwen_tokenizer, self.paths.turbo_vae,
            self.paths.wan_vae, self.paths.ear_vae, self.paths.audio_stats,
        ))


def check_assets(model_root: Path | str | None = None, **overrides: str | None) -> AssetCheck:
    """Resolve every required asset under ``model_root``.

    Explicit path overrides accept the CLI flag names without leading dashes:
    ``model, qwen, qwen_tokenizer, turbo_vae, wan_vae, ear_vae, audio_stats``.
    """

    root = Path(model_root).expanduser().resolve() if model_root else default_model_root()
    model = _resolve_model(root, overrides.get("model"))
    qwen = _resolve_qwen(root, overrides.get("qwen"))
    tokenizer = _resolve_qwen_tokenizer(root, qwen, overrides.get("qwen_tokenizer"))
    turbo = _resolve_turbo(root, overrides.get("turbo_vae"))
    wan = _resolve_wan_vae(root, overrides.get("wan_vae"))
    ear = _resolve_ear(root, overrides.get("ear_vae"))
    stats = _resolve_stats(root, overrides.get("audio_stats"))
    paths = AssetPaths(model=model, qwen=qwen, qwen_tokenizer=tokenizer, turbo_vae=turbo,
                       wan_vae=wan, ear_vae=ear, audio_stats=stats)
    return AssetCheck(model_root=root, paths=paths, loras=discover_loras(root))


def asset_defaults(model_root: Path | str | None = None) -> dict[str, Path]:
    """Resolved default paths under the model root, falling back to nominal names when absent."""
    chk = check_assets(model_root)
    root, paths = chk.model_root, chk.paths
    return {
        "main_model": paths.model or (root / "magi2_qtip_2bit.safetensors"),
        "qwen": paths.qwen or (root / "qwen3.5_27b_int8_convrot.safetensors"),
        "tokenizer": paths.qwen_tokenizer or (root / "qwen_tokenizer"),
        "turbo_vae": paths.turbo_vae or (root / "turbo_vae"),
        "wan_vae": paths.wan_vae or (root / "wan2.2_vae.safetensors"),
        "ear_vae": paths.ear_vae or (root / "ear_vae" / "ear_vae_44k.pyt"),
        "audio_stats": paths.audio_stats or (root / "audio_latent_stats.safetensors"),
    }
