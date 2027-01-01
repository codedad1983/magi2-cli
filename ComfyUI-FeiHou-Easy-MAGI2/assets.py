"""在 ComfyUI 的模型目录里找 MAGI-2 用到的文件。"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from .engine import checkpoint, disk

MODEL_REPO = "https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI"
AUDIO_REPO = "https://huggingface.co/earlab/EAR_VAE"
INDEX, AUDIO_FILE, STATS_FILE = disk.INDEX, "ear_vae_44k.pyt", "audio_latent_stats.safetensors"
SAFETENSORS = (".safetensors",)
WEIGHTS = (".safetensors", ".sft", ".pt", ".pth", ".pyt", ".ckpt", ".bin")

# 种类：(中文名, 找哪些目录, 没有文件时显示的默认名, 放在哪里、从哪里下载)
KINDS = {
    "model": ("MAGI-2 主模型", ("diffusion_models", "magi2"), "magi2_qtip_2bit.safetensors",
              f"models/diffusion_models（下载：{MODEL_REPO}）"),
    "backbone": ("骨干文件", ("diffusion_models", "magi2"), "magi2_lf_non_moe_bf16.safetensors",
                 f"models/diffusion_models（下载：{MODEL_REPO}/tree/main/lf_progressive）"),
    "text_encoder": ("Qwen3.5-27B 文本编码器", ("text_encoders", "magi2"), "qwen3.5_27b_w4a8_int.safetensors",
                     f"models/text_encoders（下载：{MODEL_REPO}）"),
    "video_vae": ("Wan2.2 视频 VAE", ("vae", "magi2"), "wan2.2_vae.safetensors", "models/vae"),
    "audio_vae": ("εar-VAE 音频 VAE", ("vae", "magi2"), AUDIO_FILE, f"models/vae（下载：{AUDIO_REPO}）"),
    "lora": ("MAGI-2 LoRA", ("loras",), "magi2_lora.safetensors", "models/loras"),
    "audio_stats": ("音频潜变量统计", ("diffusion_models", "vae", "magi2"), STATS_FILE,
                    f"主模型旁边或 models/vae（下载：{MODEL_REPO}）"),
}


def _roots(names) -> list[Path]:
    import folder_paths  # type: ignore

    found = []
    for name in names:
        try:
            folders = folder_paths.get_folder_paths(name)
        except KeyError:
            folders = [os.path.join(folder_paths.models_dir, name)]
        for folder in map(Path, folders):
            if folder.is_dir() and folder not in found:
                found.append(folder)
    return found


def _likely(kind: str, name: str) -> bool:
    """名字像不像要找的文件。只用来排序，不用来筛选：文件改成什么名字都要能选到。"""
    low = name.lower()
    if kind == "model":
        return "magi" in low and not any(w in low for w in ("stats", "non_moe", "vae"))
    if kind == "text_encoder":
        return "27b" in low and "qwen" in low
    if kind == "video_vae":
        return "wan" in low and "2.2" in low.replace("_", ".")
    if kind == "audio_vae":
        return "ear" in low and "vae" in low
    return "magi" in low


def _shards(folder: Path) -> set[str] | None:
    """是 MAGI-2 的分片文件夹时，返回属于它的文件名：下拉框里只列文件夹，不逐个列分片。"""
    try:
        weights = disk.index_names(folder)
    except (OSError, ValueError, KeyError):
        return None
    if not any(".moe_mlp." in name for name in weights):
        return None
    split = {p.name for p in folder.glob("experts-*.safetensors")} if (folder / disk.MANIFEST).is_file() else set()
    return {*weights.values(), *split}


def _scan(kind: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    formats = SAFETENSORS if kind in ("model", "lora") else WEIGHTS
    for root in _roots(KINDS[kind][1]):
        for folder, folders, files in os.walk(root, followlinks=True):
            here, skip = Path(folder), None
            if len(here.relative_to(root).parts) >= 4:
                folders.clear()
            if kind == "model" and here != root and any(f.endswith(disk.INDEX_END) for f in files):
                skip = _shards(here)
                if skip is not None:
                    found.setdefault(here.relative_to(root).as_posix(), here)
            for name in files:
                if name.lower().endswith(formats) and name not in (skip or ()):
                    found.setdefault((here / name).relative_to(root).as_posix(), here / name)
    return found


def choices(kind: str) -> list[str]:
    """下拉框选项：目录里的权重文件全部列出，像的排前面。一个都没有时给出默认文件名，节点照样能打开。"""
    try:
        found = sorted(_scan(kind), key=lambda n: (Path(n).name != KINDS[kind][2], not _likely(kind, n), n.lower()))
    except Exception as exc:
        print(f"[Easy MAGI-2] 查找模型文件失败：{exc}")
        found = []
    return found or [KINDS[kind][2]]


def _missing(kind: str, name: str):
    label, _, _, place = KINDS[kind]
    raise FileNotFoundError(f"缺少{label}：{name}。请放到 {place}，再刷新 ComfyUI。")


def resolve(kind: str, name: str = "") -> Path:
    found = _scan(kind)
    name = name or choices(kind)[0]
    if name in found:
        return found[name]
    # 从别处拿来的工作流，子文件夹可能不同，按文件名再找一次
    same = [p for n, p in found.items() if Path(n).name == Path(name.replace("\\", "/")).name]
    if same:
        return same[0]
    _missing(kind, name)


@functools.lru_cache(maxsize=1024)
def _read_contents(path: Path, stamp: tuple) -> checkpoint.Contents:
    return checkpoint.contents(path)


def _contents(path: Path) -> checkpoint.Contents:
    try:
        info = (disk.index_file(path) if path.is_dir() else path).stat()
        return _read_contents(path, (info.st_size, info.st_mtime_ns))
    except (OSError, ValueError, KeyError):
        return checkpoint.Contents(frozenset(), False)  # 没下载完整的文件不参与自动搭配


def _nearby(path: Path) -> list[Path]:
    """可以拿来搭配的其他文件：同一个文件夹里的优先，然后是 ComfyUI 模型目录。合不合适由内容决定，不看名字。"""
    found = []
    if path.parent.is_dir():
        for child in sorted(path.parent.iterdir()):
            if child.suffix.lower() in SAFETENSORS or (child.is_dir() and disk.index_file(child).is_file()):
                found.append(child)
    found += _scan("model").values()
    seen = {path.resolve()}
    return [p for p in found if not (p.resolve() in seen or seen.add(p.resolve()))]


def compose(path: Path) -> checkpoint.Model:
    """把主模型和它需要的配套文件拼成一个可运行的模型。

    有些版本只发布专家：另外找一份骨干（注意力、路由等其余 4%）。“2bit→4bit”只是残差，还要配同系列的 2bit。
    """
    path, have = Path(path), checkpoint.contents(path)
    if not have.experts and not have.backbone:
        raise ValueError(f"{path.name} 不是 MAGI-2 主模型，请在“模型”里重新选择。主模型放在 {KINDS['model'][3]}")
    if not have.experts:
        raise ValueError(f"{path.name} 里没有专家权重，只是骨干。请在“模型”里选专家文件，骨干会自动配上")
    parts = []
    if have.base:
        base = next((p for p in _nearby(path) if have.base in _contents(p).experts), None)
        if base is None:
            name = "magi2_experts_2bit.safetensors" if have.base == "tree2" else "lf_experts_2bit_sharded"
            raise FileNotFoundError(f"{path.name} 是在 2bit 版上加细用的，还需要 {name}，请放到它旁边")
        parts.append((base, "experts"))
    if have.backbone:
        return checkpoint.Model(((path, "all"), *parts))
    options = [(not _contents(p).experts, -i, p) for i, p in enumerate(_nearby(path)) if _contents(p).backbone]
    if not options:
        raise FileNotFoundError(f"{path.name} 只有专家权重，还需要一份骨干文件，例如 {KINDS['backbone'][2]}。请放到 {KINDS['backbone'][3]}")
    rest = max(options)[2]  # 专门的骨干文件优先，其次借用完整模型里的
    return checkpoint.Model(((path, "experts"), *parts, (rest, "backbone")))


def _is_stats(path: Path) -> bool:
    try:
        if path.suffix.lower() not in SAFETENSORS or path.stat().st_size > 65536:
            return False
        header = disk.read_header(path)[0]
        return set(header) == {"mean", "std"} and all(e["shape"] == [64] for e in header.values())
    except (OSError, ValueError, KeyError):
        return False


def audio_stats(model: checkpoint.Model, audio_path: Path) -> Path:
    """声音统计文件不到 1 KB，不用选，自动找：先按原名，改过名的按内容认。"""
    places = [folder for p, _ in model.parts for folder in (p if p.is_dir() else p.parent, p.parent)]
    places.append(Path(audio_path).parent)
    for folder in places:
        if (folder / STATS_FILE).is_file():
            return folder / STATS_FILE
    found = [p for folder in dict.fromkeys(places) for p in sorted(folder.iterdir())]
    found += sorted(_scan("audio_stats").values(), key=lambda p: p.name != STATS_FILE)
    return next((p for p in found if _is_stats(p)), None) or _missing("audio_stats", STATS_FILE)


def check_audio_vae(path: Path) -> None:
    """声音要到最后才解码，选错文件会白跑一场，所以加载时就检查。"""
    from .engine import audio_vae

    try:
        good = audio_vae.MARK in audio_vae.read(path, mmap=True)
    except Exception:
        good = False
    if not good:
        raise ValueError(f"{Path(path).name} 不是 MAGI-2 用的音频 VAE（原名 {AUDIO_FILE}），或者没下载完整，请重新选择")
