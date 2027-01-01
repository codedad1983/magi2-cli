"""把参考素材变成模型要的尺寸：图片、视频帧、声音。只依赖 ffmpeg（imageio-ffmpeg 自带）和 PIL。"""

from __future__ import annotations

import io
import math
import subprocess

import numpy as np
from PIL import Image, ImageOps

MAX_SECONDS = 30.0
VIDEO_FPS, VIDEO_AREA = 12.5, 896 * 512
CELL = 16
# 参考图放进比例最接近的一档（宽, 高），四周补黑
_SIDES = ((1200, 896), (1248, 832), (1360, 768), (1440, 720), (1568, 672), (1776, 592), (2048, 512))
IMAGE_SIZES = ((1024, 1024), *(s for w, h in _SIDES for s in ((w, h), (h, w))))
LOUDNESS = 10 ** (-31 / 20)
# 文本编码器（Qwen3.5）对图片和视频的像素数限制
QWEN_CELL, QWEN_IMAGE, QWEN_VIDEO = 32, (65536, 12845056), (4096, 25165824)
QWEN_FPS, QWEN_FRAMES = 2.0, 768


def ffmpeg(*args) -> bytes:
    import imageio_ffmpeg

    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", *map(str, args)]
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip()[-300:] or "ffmpeg 处理失败")
    return result.stdout


def open_image(path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_frame(path) -> np.ndarray:
    """[1, H, W, 3]。黑边取整到 16 像素一格，否则黑边边缘会被编码成一条暗线。"""
    image = open_image(path)
    ratio = image.width / image.height
    width, height = min(IMAGE_SIZES, key=lambda s: abs(math.log(ratio) - math.log(s[0] / s[1])))
    fit_w, fit_h = width, height
    if ratio > width / height:
        fit_h = round(image.height / image.width * width)
    elif ratio < width / height:
        fit_w = round(image.width / image.height * height)

    def cells(pad: int) -> int:
        return (pad + CELL // 2) // CELL * CELL

    pad_w, pad_h = width - fit_w, height - fit_h
    left, top = cells(pad_w // 2), cells(pad_h // 2)
    size = width - left - cells(pad_w - pad_w // 2), height - top - cells(pad_h - pad_h // 2)
    if min(size) < 1:  # 极端长条图，黑边取整后就没有画面了
        left, top, size = pad_w // 2, pad_h // 2, (fit_w, fit_h)
    canvas = Image.new("RGB", (width, height))
    canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (left, top))
    return np.array(canvas)[None]


def first_frame(path, width: int, height: int) -> np.ndarray:
    """首帧：按输出比例居中裁剪后缩放，[1, H, W, 3]。"""
    image = open_image(path)
    w, h = image.size
    if (w, h) != (width, height):
        if h / w > height / width:
            crop_w, crop_h = w, int(w * height / width)
        else:
            crop_w, crop_h = int(h * width / height), h
        left, top = (w - crop_w) / 2, (h - crop_h) / 2
        image = image.crop((left, top, (w + crop_w) / 2, (h + crop_h) / 2))
    return np.array(image.resize((width, height), Image.Resampling.LANCZOS))[None]


def video_size(path) -> tuple[int, int]:
    """播放时看到的宽高：让 ffmpeg 解出一帧来看，旋转标记和非方形像素都已处理好。"""
    png = ffmpeg("-i", path, "-map", "0:V:0", "-frames:v", 1, "-vf", "scale=w='max(1,round(iw*sar))':h=ih",
                 "-f", "image2pipe", "-c:v", "png", "pipe:1")
    with Image.open(io.BytesIO(png)) as image:
        return image.size


def fit_area(width: int, height: int, limit: int) -> tuple[int, int]:
    """不超过原面积和上限、最接近原比例的 16 倍数尺寸；同样接近时取大的。"""
    limit = min(width * height, limit)
    cells = limit // CELL**2
    if cells < 1:
        raise ValueError(f"参考视频太小：{width}x{height}")
    if width % CELL == height % CELL == 0 and width * height <= limit:
        return width, height
    ratio = width / height
    scale = math.sqrt(limit / (width * height))
    ideal_w, ideal_h = width * scale / CELL, height * scale / CELL
    if min(ideal_w, ideal_h) < 1:
        return (CELL, cells * CELL) if ideal_w < ideal_h else (cells * CELL, CELL)
    options = set()
    for w in {max(1, math.floor(ideal_w)), max(1, math.ceil(ideal_w))}:
        for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
            options.add((w, h) if w * h <= cells else (w, max(1, cells // w)))
            options.add((w, h) if w * h <= cells else (max(1, cells // h), h))
    w, h = min((o for o in options if o[0] * o[1] <= cells),
               key=lambda o: (abs(math.log(o[0] / o[1] / ratio)), -o[0] * o[1]))
    return w * CELL, h * CELL


def _frames(path, width: int, height: int, rate: str, *extra) -> np.ndarray:
    raw = ffmpeg("-t", MAX_SECONDS, "-i", path, "-map", "0:V:0", "-an", "-sn",
                 "-vf", f"{rate},scale={width}:{height}:flags=lanczos", *extra,
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1")
    size = width * height * 3
    if not raw or len(raw) % size:
        raise ValueError(f"视频解码不完整：{path}")
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def video_frames(path) -> np.ndarray:
    """[4k+1, H, W, 3]：12.5 帧/秒，不够 4k+1 帧时重复最后一帧。"""
    width, height = fit_area(*video_size(path), VIDEO_AREA)
    frames = _frames(path, width, height, f"fps={VIDEO_FPS}:start_time=0")
    return np.concatenate([frames, frames[-1:].repeat((1 - len(frames)) % 4, 0)])


def audio_wave(path, *, own_track: bool = False) -> np.ndarray:
    """[2, S]：44.1 kHz 立体声，只压低过响的声音。``own_track``：视频自带的声音，开头晚于画面时补静音。"""
    align = ["-af", "aresample=async=1:first_pts=0"] if own_track else []
    raw = ffmpeg("-t", MAX_SECONDS, "-i", path, "-map", "0:a:0", "-vn", *align,
                 "-ac", 2, "-ar", 44100, "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1")
    if not raw or len(raw) % 8:
        raise ValueError(f"声音解码失败：{path}")
    wave = np.frombuffer(raw, "<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(wave).all():
        raise ValueError(f"声音里有无效数值：{path}")
    level = float(np.sqrt(np.mean(wave**2)))
    return wave * min(1.0, LOUDNESS / level) if level else wave


# --------------------------------------------------------------------------- 给文本编码器看的版本


def _qwen_size(height: int, width: int, limits: tuple[int, int], frames: int = 1) -> tuple[int, int]:
    cell, (low, high) = QWEN_CELL, limits
    if frames > 1 and min(height, width) < cell:
        scale = max(cell / height, cell / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ValueError("素材太细长（长宽比超过 200）")
    h, w = max(cell, round(height / cell) * cell), max(cell, round(width / cell) * cell)
    held = round(frames / 2) * 2 if frames > 1 else 1
    if held * h * w > high:
        scale = math.sqrt(frames * height * width / high)
        h, w = max(cell, math.floor(height / scale / cell) * cell), max(cell, math.floor(width / scale / cell) * cell)
    elif held * h * w < low:
        scale = math.sqrt(low / (frames * height * width))
        h, w = math.ceil(height * scale / cell) * cell, math.ceil(width * scale / cell) * cell
    return h, w


def qwen_image(path) -> np.ndarray:
    image = open_image(path)
    height, width = _qwen_size(image.height, image.width, QWEN_IMAGE)
    return np.array(image.resize((width, height), Image.Resampling.BICUBIC))[None]


def qwen_video(path, seconds: float) -> tuple[np.ndarray, float]:
    """(帧, 帧率)：每秒 2 帧，至少 2 帧。"""
    seconds = min(seconds, MAX_SECONDS)
    count = max(2, min(QWEN_FRAMES, math.ceil(seconds * QWEN_FPS)))
    width, height = video_size(path)
    height, width = _qwen_size(height, width, QWEN_VIDEO, count)
    frames = _frames(path, width, height, f"fps={QWEN_FPS:.10f}", "-frames:v", QWEN_FRAMES)
    return (frames.repeat(2, 0) if len(frames) == 1 else frames), QWEN_FPS
