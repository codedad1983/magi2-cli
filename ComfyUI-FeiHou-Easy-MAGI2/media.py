"""素材面板数据：读取卡片、截取片段、把 @Image1 这类引用换成 MAGI-2 的编号。"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

LIMITS = {"image": 9, "video": 3, "audio": 3}
NAMES = {"image": "图片", "video": "视频", "audio": "音频"}
TAGS = {"image": "Image", "video": "Video", "audio": "Audio"}
_MODEL_LABEL = {"image": "figure", "video": "video", "audio": "audio"}
CLIP_MIN, CLIP_MAX, TOTAL_MAX, SLACK = 2.0, 30.0, 60.0, 0.1


@dataclass
class MediaItem:
    kind: str
    slot: int
    path: str = ""  # 面板上传的文件
    value: object = None  # 从 Easy H3 素材节点连进来的 IMAGE / VIDEO / AUDIO
    start: float = 0.0
    end: float = 0.0  # 0 表示到结尾
    seconds: float = 0.0
    has_audio: bool = False

    @property
    def label(self) -> str:
        return f"{NAMES[self.kind]}{self.slot}（@{TAGS[self.kind]}{self.slot}）"


def _clock(text: str) -> float:
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        raise ValueError(text)
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def parse_trim(text: str) -> tuple[float, float]:
    """"00:03-00:08" → (3, 8)；空白或 00:00-00:00 表示用整段。"""
    text = str(text or "").strip().replace("：", ":").replace("－", "-").replace("—", "-")
    if not text:
        return 0.0, 0.0
    try:
        start, end = (_clock(p) for p in text.split("-", 1))
    except ValueError:
        raise ValueError(f"截取范围写法不对：{text}（应为 分:秒-分:秒，例如 00:03-00:08）") from None
    if end and end <= start:
        raise ValueError(f"截取范围的结束时间必须晚于开始时间：{text}")
    return start, end


def _comfy_path(record: dict) -> str:
    """把上传记录换成磁盘路径，并确认它没有跑出 ComfyUI 的素材目录。"""
    import folder_paths  # type: ignore

    folders = {
        "input": folder_paths.get_input_directory,
        "output": folder_paths.get_output_directory,
        "temp": folder_paths.get_temp_directory,
    }
    storage = str(record.get("storage") or "input")
    if storage not in folders:
        raise ValueError(f"未知的素材位置：{storage}")
    root = os.path.realpath(folders[storage]())
    path = os.path.realpath(os.path.join(root, str(record.get("subfolder") or ""), str(record.get("filename") or "")))
    try:
        inside = os.path.commonpath([root, path]) == root
    except ValueError:
        inside = False
    if not inside:
        raise ValueError("素材路径不在 ComfyUI 的素材目录里")
    return path


def parse_gallery(media_json: str) -> list[MediaItem]:
    text = str(media_json or "").strip()
    if not text:
        return []
    try:
        records = json.loads(text)["items"]
        assert isinstance(records, list)
    except (ValueError, KeyError, TypeError, AssertionError):
        raise ValueError("素材面板的数据损坏了，请清空卡片后重新上传") from None
    items, seen = [], set()
    for record in records:
        kind, slot = str(record.get("type")), int(record.get("slot") or 0)
        if kind not in LIMITS or not 1 <= slot <= LIMITS[kind] or (kind, slot) in seen:
            raise ValueError(f"素材卡片编号不正确：{kind} {slot}")
        seen.add((kind, slot))
        item = MediaItem(kind, slot, path=_comfy_path(record))
        if not os.path.isfile(item.path):
            raise FileNotFoundError(f"{item.label} 的文件不见了：{record.get('filename')}，请重新上传")
        if kind != "image":
            try:
                item.start, item.end = parse_trim(record.get("trim", ""))
            except ValueError as exc:
                raise ValueError(f"{item.label}：{exc}") from None
        items.append(item)
    return items


def items_from_h3(bundle) -> list[MediaItem]:
    """Easy H3 素材节点的输出（只含连线进去的素材；它面板里上传的文件不在输出里）。"""
    if bundle is None:
        return []
    if not isinstance(bundle, dict) or not isinstance(bundle.get("items"), list):
        raise ValueError("h3_media 只能连接 Easy H3 的素材节点")
    items = []
    for slot, kind, value in bundle["items"]:
        slot = int(slot)
        kind, ordinal = ("image", slot) if slot <= 9 else ("video", slot - 9) if slot <= 12 else ("audio", slot - 12)
        items.append(MediaItem(kind, ordinal, value=value))
    return items


def merge(gallery: list[MediaItem], linked: list[MediaItem]) -> list[MediaItem]:
    """同一张卡片两边都有时用连线的；最后按 图片 → 视频 → 音频、编号从小到大排。"""
    cards = {(i.kind, i.slot): i for i in gallery}
    cards.update({(i.kind, i.slot): i for i in linked})
    order = list(LIMITS)
    return sorted(cards.values(), key=lambda i: (order.index(i.kind), i.slot))


def signature(media_json: str) -> str:
    """文件内容变了（同名覆盖）也要让 ComfyUI 重新执行。"""
    try:
        parts = [(i.path, os.stat(i.path).st_size, os.stat(i.path).st_mtime_ns) for i in parse_gallery(media_json)]
    except Exception as exc:
        return f"error:{exc}"
    return json.dumps(parts)


# --------------------------------------------------------------------------- 引用编号

_MENTION = re.compile(
    r"(?<![A-Za-z0-9_.@])@(image|figure|图片|图像|图|video|视频|audio|音频|声音)\s?(\d+)", re.IGNORECASE
)
_ALIASES = {"image": "image", "figure": "image", "图片": "image", "图像": "image", "图": "image",
            "video": "video", "视频": "video", "audio": "audio", "音频": "audio", "声音": "audio"}


def map_mentions(prompt: str, references: list[MediaItem], first_frame: MediaItem | None = None) -> str:
    """把卡片编号换成 MAGI-2 的编号。

    MAGI-2 按同类素材的先后顺序编号（figure_1、figure_2…），空卡片不占号：只填了
    1 号和 3 号图片时，@Image3 对应 figure_2。
    """
    numbers: dict[tuple[str, int], int] = {}
    for kind in LIMITS:
        for index, item in enumerate((i for i in references if i.kind == kind), 1):
            numbers[(kind, item.slot)] = index
    chinese = bool(re.search(r"[\u4e00-\u9fff]", prompt))

    def swap(match: re.Match) -> str:
        kind, slot = _ALIASES[match[1].lower()], int(match[2])
        if (kind, slot) in numbers:
            label = f"{_MODEL_LABEL[kind]}_{numbers[(kind, slot)]}"
            # 后面紧跟英文字母或数字时补空格，免得粘成一个词
            following = match.string[match.end():match.end() + 1]
            return label + (" " if following.isascii() and (following.isalnum() or following == "_") else "")
        if first_frame is not None and (kind, slot) == ("image", first_frame.slot):
            return "首帧画面" if chinese else "the first frame"
        raise ValueError(f"提示词里写了 {match[0]}，但{NAMES[kind]} {slot} 号卡片没有素材（或当前模式不使用它）")

    return _MENTION.sub(swap, prompt)


# --------------------------------------------------------------------------- 文件准备


def _probe(path: str) -> tuple[float, bool]:
    """(秒数, 有没有声音)。"""
    import av

    with av.open(path) as container:
        seconds = float(container.duration or 0) / 1_000_000
        if not seconds:
            seconds = max((float(s.duration * s.time_base) for s in container.streams if s.duration), default=0.0)
        return seconds, bool(container.streams.audio)


def _cache_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        root = Path(folder_paths.get_temp_directory())
    except Exception:
        root = Path(tempfile.gettempdir())
    folder = root / "feihou_magi2_media"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _cut(item: MediaItem, seconds: float) -> str:
    """把选中的一段另存为临时文件，同一段只切一次；原文件不动。"""
    import imageio_ffmpeg

    stat = os.stat(item.path)
    key = f"{item.path}|{stat.st_size}|{stat.st_mtime_ns}|{item.start}|{seconds}|{item.kind}"
    suffix = ".mp4" if item.kind == "video" else ".wav"
    out = _cache_dir() / (hashlib.sha256(key.encode()).hexdigest()[:20] + suffix)
    if out.is_file():
        return str(out)
    codec = (
        ["-map", "0:V:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
         "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:a", "aac", "-b:a", "256k"]
        if item.kind == "video"
        else ["-map", "0:a:0", "-vn", "-c:a", "pcm_s16le"]
    )
    part = out.with_name(out.stem + ".part" + suffix)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{item.start:.3f}", "-i", item.path, "-t", f"{seconds:.3f}", *codec, str(part),
    ]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode or not part.is_file():
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{item.label} 截取失败：{result.stderr.strip()[-300:]}")
    os.replace(part, out)
    return str(out)


def _keep(data: bytes, suffix: str) -> str:
    """连线进来的素材存成临时文件；按内容命名，同样的内容不重复编码。"""
    out = _cache_dir() / (hashlib.sha256(data).hexdigest()[:20] + suffix)
    if not out.is_file():
        part = out.with_name(out.stem + ".part" + suffix)
        part.write_bytes(data)
        os.replace(part, out)
    return str(out)


def _save_value(item: MediaItem) -> str:
    buffer = io.BytesIO()
    if item.kind == "image":
        from PIL import Image

        pixels = item.value[0] if item.value.ndim == 4 else item.value
        Image.fromarray((pixels[..., :3].float().clamp(0, 1) * 255).round().byte().cpu().numpy()).save(buffer, "PNG")
        return _keep(buffer.getvalue(), ".png")
    if item.kind == "video":
        if not hasattr(item.value, "save_to"):
            raise ValueError(f"{item.label} 需要连接 VIDEO 类型的输出")
        item.value.save_to(buffer)
        return _keep(buffer.getvalue(), ".mp4")
    wave_data = item.value["waveform"]
    wave_data = (wave_data[0] if wave_data.ndim == 3 else wave_data).float().clamp(-1, 1).cpu()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(wave_data.shape[0])
        out.setsampwidth(2)
        out.setframerate(int(item.value["sample_rate"]))
        out.writeframes((wave_data.T * 32767).round().short().contiguous().numpy().tobytes())
    return _keep(buffer.getvalue(), ".wav")


def prepare(items: list[MediaItem]) -> list[MediaItem]:
    """把素材落成文件、按截取范围切好，并检查时长。"""
    for item in items:
        if item.value is not None:
            item.path, item.value = _save_value(item), None
        if item.kind == "image":
            continue
        try:
            length, item.has_audio = _probe(item.path)
        except Exception as exc:
            raise ValueError(f"{item.label} 打不开：{exc}") from exc
        if item.kind == "audio" and not item.has_audio:
            raise ValueError(f"{item.label} 里没有声音")
        if length and item.start >= length:
            raise ValueError(f"{item.label} 的截取起点超出了素材长度（{length:.1f} 秒）")
        end = min(item.end or length, length) if length else item.end
        item.seconds = end - item.start
        if not CLIP_MIN - SLACK <= item.seconds <= CLIP_MAX + SLACK:
            raise ValueError(f"{item.label} 用到的长度是 {item.seconds:.1f} 秒，MAGI-2 只接受 2–30 秒，请调整截取范围")
        if item.start or (item.end and item.end < length - 0.02):
            item.path = _cut(item, item.seconds)
            item.start = item.end = 0.0
    for kind in ("video", "audio"):
        total = sum(i.seconds for i in items if i.kind == kind)
        if total > TOTAL_MAX + SLACK * 3:
            raise ValueError(f"参考{NAMES[kind]}加起来 {total:.1f} 秒，MAGI-2 最多接受 60 秒，请截短")
    return items
