"""Model asset discovery, validation and the "missing files" manifest.

Everything here is pure Python (no torch import) so ``plan`` and ``check`` stay fast.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class MissingItem:
    """One downloadable unit (a group of repo files that belong into one target folder)."""

    id: str
    title: str
    reason: str
    repo: str
    files: tuple[str, ...]
    target_dir: str
    sizes: dict[str, int] = field(default_factory=dict)
    required_for: str = "generate"
    endpoint_example: str = "https://hf-mirror.com"

    @property
    def approx_bytes(self) -> int:
        return int(sum(self.sizes.values()))

    def with_root(self, model_root: Path) -> "MissingItem":
        target = str((model_root / self.target_dir).as_posix())
        return MissingItem(
            id=self.id, title=self.title, reason=self.reason, repo=self.repo,
            files=self.files, target_dir=target, sizes=dict(self.sizes),
            required_for=self.required_for, endpoint_example=self.endpoint_example,
        )


# The two things a fresh models/magi-2 folder needs (all present in the current layout).
# Kept as data so ``check --json`` and tools/download_missing.py share one source of truth.
QWEN_TOKENIZER_FILES: dict[str, int] = {
    "chat_template.jinja": 7756,
    "config.json": 4134,
    "generation_config.json": 244,
    "merges.txt": 3353259,
    "preprocessor_config.json": 390,
    "tokenizer.json": 12807982,
    "tokenizer_config.json": 16710,
    "video_preprocessor_config.json": 385,
    "vocab.json": 6722759,
}
TURBO_VAED_FILES: dict[str, int] = {
    "config.json": 700,
    "model.safetensors": 428501176,
}


def _missing_catalog() -> list[MissingItem]:
    return [
        MissingItem(
            id="qwen3.5-27b-tokenizer",
            title="Qwen3.5-27B 分词器与 config（9 个小文件，约 21 MB）",
            reason=(
                "qwen3.5_27b_int8_convrot.safetensors 只含权重；文本编码器还需要 "
                "config.json / tokenizer.json / tokenizer_config.json / chat_template.jinja 等文件。"
            ),
            repo="Qwen/Qwen3.5-27B",
            files=tuple(QWEN_TOKENIZER_FILES),
            target_dir="qwen_tokenizer",
            sizes=dict(QWEN_TOKENIZER_FILES),
            required_for="文本编码 encode_text",
        ),
        MissingItem(
            id="turbo-vaed",
            title="MAGI-2 TurboVAED 视频解码器（config.json + model.safetensors，约 429 MB）",
            reason=(
                "扩散采样只输出视频 latent，需要 TurboVAED 才能解码为 RGB 帧；"
                "Wan2.2 VAE 仅用于首帧编码，不能替代它做快速解码。"
            ),
            repo="sand-ai/MAGI-2-TurboVAED",
            files=tuple(TURBO_VAED_FILES),
            target_dir="turbo_vae",
            sizes=dict(TURBO_VAED_FILES),
            required_for="视频解码 decode_samples",
        ),
    ]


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

    def missing_fields(self) -> list[str]:
        need = ("model", "qwen", "qwen_tokenizer", "turbo_vae", "wan_vae", "ear_vae", "audio_stats")
        return [k for k in need if getattr(self, k) is None]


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
        if _is_dir_with(c, ("config.json", "model.safetensors")):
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


def _resolve_stats(root: Path, override: str | None) -> Path | None:
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--audio-stats 文件不存在: {p}")
        return p
    return _first_file(root, "audio_latent_stats.safetensors", "text_encoder/audio_latent_stats.safetensors")


def default_model_root() -> Path:
    env = os.environ.get("MAGI2_MODEL_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    local = PROJECT_ROOT / "models" / "magi-2"
    if local.is_dir():
        return local
    return (Path.cwd() / "models" / "magi-2").resolve()


@dataclass
class AssetCheck:
    model_root: Path
    paths: AssetPaths
    missing: list[MissingItem]
    loras: list[Path] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing


def check_assets(model_root: Path | str | None = None, **overrides: str | None) -> AssetCheck:
    """Resolve every required asset under ``model_root`` and report what is missing.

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

    missing: list[MissingItem] = []
    catalog = {m.id: m for m in _missing_catalog()}
    if tokenizer is None:
        # Keep the missing manifest accurate: list only tokenizer files that are actually absent.
        item = catalog["qwen3.5-27b-tokenizer"].with_root(root)
        present_dir = root / "qwen_tokenizer"
        absent = tuple(f for f in item.files if not (present_dir / f).is_file())
        if absent:
            item = MissingItem(**{**asdict(item), "files": absent,
                                  "sizes": {f: item.sizes[f] for f in absent}})
            missing.append(item)
    if turbo is None:
        item = catalog["turbo-vaed"].with_root(root)
        present_dir = root / "turbo_vae"
        absent = tuple(f for f in item.files if not (present_dir / f).is_file())
        if absent:
            item = MissingItem(**{**asdict(item), "files": absent,
                                  "sizes": {f: item.sizes[f] for f in absent}})
            missing.append(item)

    # Core weights that were not found at all also belong on the list.
    if model is None:
        missing.append(MissingItem(
            id="main-model", title="MAGI-2 主模型量化权重（magi2_qtip_2bit.safetensors 或分片目录）",
            reason="在模型目录中找不到 magi2*.safetensors 主权重。", repo="Alissonerdx/MAGI-2-ComfyUI",
            files=("magi2_qtip_2bit.safetensors",), target_dir=".", sizes={}, required_for="扩散采样",
        ).with_root(root))
    if qwen is None:
        missing.append(MissingItem(
            id="qwen-weights", title="Qwen3.5-27B 量化文本编码器权重",
            reason="在模型目录中找不到 qwen3.5_27b_int8_convrot.safetensors 或 qwen3.5_27b_w4a8_int.safetensors。",
            repo="Alissonerdx/MAGI-2-ComfyUI", files=("qwen3.5_27b_w4a8_int.safetensors",),
            target_dir=".", sizes={}, required_for="文本编码", endpoint_example="https://hf-mirror.com",
        ).with_root(root))
    if wan is None:
        missing.append(MissingItem(
            id="wan2.2-vae", title="Wan2.2 VAE（首帧图像编码）",
            reason="找不到 wan2.2_vae.safetensors 或 Wan2.2_VAE.pth。", repo="Wan-AI/Wan2.2-TI2V-5B",
            files=("Wan2.2_VAE.pth",), target_dir=".", sizes={}, required_for="首帧编码",
        ).with_root(root))
    if ear is None:
        missing.append(MissingItem(
            id="ear-vae", title="εar-VAE 44.1 kHz 音频解码器权重（ear_vae_44k.pyt）",
            reason="找不到 ear_vae_44k.pyt。", repo="earlab/EAR_VAE",
            files=("ear_vae_44k.pyt",), target_dir="ear_vae",
            sizes={"ear_vae_44k.pyt": 591453838}, required_for="音频解码",
        ).with_root(root))
    if stats is None:
        missing.append(MissingItem(
            id="audio-latent-stats", title="音频 latent 统计量（audio_latent_stats.safetensors）",
            reason="找不到 audio_latent_stats.safetensors。", repo="Alissonerdx/MAGI-2-ComfyUI",
            files=("audio_latent_stats.safetensors",), target_dir=".", sizes={}, required_for="音频解码",
        ).with_root(root))
    return AssetCheck(model_root=root, paths=paths, missing=missing, loras=discover_loras(root))


def manifest_dict(check: AssetCheck) -> dict:
    """JSON-serialisable missing-file manifest (written to missing_assets.json)."""
    instructions = []
    for item in check.missing:
        instructions.append({
            "id": item.id,
            "title": item.title,
            "why": item.reason,
            "repo": item.repo,
            "target_dir": item.target_dir,
            "files": [
                {
                    "path": f,
                    "size_bytes": item.sizes.get(f),
                    "url_hf_mirror": f"{item.endpoint_example}/{item.repo}/resolve/main/{f}",
                    "url_huggingface": f"https://huggingface.co/{item.repo}/resolve/main/{f}",
                }
                for f in item.files
            ],
            "approx_total_bytes": item.approx_bytes,
            "required_for": item.required_for,
            "one_click": (
                "./python/python.exe tools/download_missing.py --only " + item.id
                if item.id in {m.id for m in _missing_catalog()} else None
            ),
        })
    return {
        "model_root": str(check.model_root),
        "ready_to_generate": check.ok,
        "missing": instructions,
        "present": check.paths.as_dict(),
        "optional_loras": [str(p) for p in check.loras],
        "manual_download_hint": (
            "把每个文件放到 target_dir 下并保留文件名/相对路径；例如 "
            "hf download Qwen/Qwen3.5-27B --include \"*.json\" \"*.jinja\" \"*.txt\" "
            "--exclude \"*.safetensors.index.json\" --local-dir <model_root>/qwen_tokenizer"
        ),
    }
