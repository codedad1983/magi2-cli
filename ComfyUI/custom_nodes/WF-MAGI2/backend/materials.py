"""One file picker, one material output. Paths always refer to the current ComfyUI input directory."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
VIDEO = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}
AUDIO = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac"}


class Materials(NamedTuple):
    first: object = None
    references: object = None


def files_in_input(files):
    import folder_paths

    if not isinstance(files, str) or len(files) > 32768:
        raise ValueError("请在素材输入里重新选择文件。")
    record = json.loads(files)
    if not isinstance(record, dict) or set(record) - {"images", "video", "audio", "sound"}:
        raise ValueError("素材格式有误，请重新选择文件。")
    images = record.get("images", [])
    sound = record.get("sound", True)
    if not isinstance(images, list) or len(images) > 9 or not isinstance(sound, bool):
        raise ValueError("每次最多上传 9 张图。")
    root = Path(folder_paths.get_input_directory()).resolve()

    def path(name, extensions):
        if (not isinstance(name, str) or not name or any(x in name for x in ("\\", ":", "\0"))
                or any(part in ("", "..", ".") for part in name.split("/"))
                or Path(name).suffix.lower() not in extensions):
            raise ValueError("素材必须是当前 ComfyUI 输入目录中的有效文件。")
        target = (root / name).resolve()
        if not target.is_relative_to(root) or target.suffix.lower() not in extensions:
            raise ValueError("素材路径超出输入目录或文件类型不匹配。")
        if not target.is_file():
            raise FileNotFoundError(f"找不到素材 {name}，请重新上传。")
        return target

    def clips(key, extensions, limit, label):
        names = record.get(key, [])
        if isinstance(names, str):  # Workflows saved with one video/audio field.
            names = [names] if names else []
        if not isinstance(names, list) or len(names) > limit:
            raise ValueError(f"参考{label}最多 {limit} 段。")
        return [path(name, extensions) for name in names]

    from .references import MAX_REFERENCE_AUDIOS, MAX_REFERENCE_VIDEOS
    return ([path(name, IMAGE) for name in images],
            clips("video", VIDEO, MAX_REFERENCE_VIDEOS, "视频"),
            clips("audio", AUDIO, MAX_REFERENCE_AUDIOS, "音频"), sound)


def _read_audio(path, *, optional=False):
    """Decode only the first audio stream. Never called for a muted video."""
    import av
    import torch
    from .references import MAX_REFERENCE_SECONDS, SECONDS_SLACK, REFERENCE_AUDIO_SAMPLE_RATE, _parse_audio

    samples = 0
    pieces = []
    with av.open(str(path)) as source:
        if not source.streams.audio:
            if optional:
                return None
            raise ValueError(f"{path.name} 没有可用的音轨。")
        stream = source.streams.audio[0]
        layout = "mono" if stream.codec_context.channels == 1 else "stereo"
        rate = REFERENCE_AUDIO_SAMPLE_RATE
        converter = av.AudioResampler(format="fltp", layout=layout, rate=rate)
        for frame in source.decode(stream):
            for chunk in converter.resample(frame):
                samples += chunk.samples
                if samples > (MAX_REFERENCE_SECONDS + SECONDS_SLACK) * rate:
                    raise ValueError(f"{path.name} 的音轨超过 30 秒，请先截取片段。")
                pieces.append(torch.from_numpy(chunk.to_ndarray()))
        if not pieces:
            if optional:
                return None
            raise ValueError(f"{path.name} 的音轨为空。")
        pieces.extend(torch.from_numpy(c.to_ndarray()) for c in converter.resample(None))
    return _parse_audio({"waveform": torch.cat(pieces, dim=1), "sample_rate": rate})


def _read_video(path, sound):
    """Keep only the needed RGB frames. Avoid decoding entire videos to a float tensor."""
    import av
    import math
    import numpy as np
    from PIL import Image
    from .references import (CLIP_SECONDS, REFERENCE_VIDEO_FPS, REFERENCE_VIDEO_PIXELS,
                             SECONDS_SLACK, ReferenceGroup, area_resize, sample_frame_indices)

    low, high = CLIP_SECONDS
    kept = []
    count = 0

    def rgb_frame(frame, size):
        # Match ComfyUI's high-precision YUV conversion for aligned video.
        # Use RGB24 for unaligned frames to avoid swscale edge artifacts.
        if frame.width % 32 == 0 and frame.format.name.startswith("yuv") and not frame.format.name.startswith("yuvj"):
            rgb = frame.to_ndarray(format="gbrpf32le")
            np.clip(rgb, 0, 1, out=rgb)
            rgb *= 255
            np.rint(rgb, out=rgb)
            image = Image.fromarray(rgb.astype(np.uint8))
        else:
            image = frame.to_image()
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        # Phone videos often store orientation as a display matrix, like ComfyUI VIDEO.
        turns = round((getattr(frame, "rotation", 0) or 0) / 90) % 4
        return np.rot90(np.asarray(image), turns) if turns else np.asarray(image)

    with av.open(str(path)) as source:
        if not source.streams.video:
            raise ValueError(f"{path.name} 没有可用的视频流。")
        stream = source.streams.video[0]
        fps = float(stream.average_rate or getattr(stream, "guessed_rate", None) or 0)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"无法读取 {path.name} 的帧率。")
        # Preserve source timing for small clips. For large inputs use the same
        # sampling indices as the Wan encoder, including its rounding at EOF.
        shrink = stream.width * stream.height * fps > REFERENCE_VIDEO_PIXELS * REFERENCE_VIDEO_FPS
        rate = min(fps, REFERENCE_VIDEO_FPS) if shrink else fps
        indices = sample_frame_indices(math.ceil(high * fps), fps, rate) if rate < fps else None
        for count, frame in enumerate(source.decode(stream), start=1):
            if count / fps > high + SECONDS_SLACK:
                raise ValueError(f"{path.name} 超过 30 秒，请先截取视频。")
            if count == 1:
                size = area_resize(frame.width, frame.height, REFERENCE_VIDEO_PIXELS)
            if indices is not None and (len(kept) >= len(indices) or count - 1 != indices[len(kept)]):
                continue
            kept.append(rgb_frame(frame, size))
        seconds = count / fps
        if seconds < low - SECONDS_SLACK:
            raise ValueError(f"{path.name} 不足 2 秒，请选 2–30 秒的视频。")
        if indices is not None:
            required = len(sample_frame_indices(count, fps, rate))
            if len(kept) < required:
                kept.append(rgb_frame(frame, size))
            del kept[required:]
    audio = _read_audio(path, optional=True) if sound else None
    return ReferenceGroup(kind="video", video_frames=np.stack(kept), video_fps=rate, audio=audio), seconds


def read_materials(files):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from .references import (CLIP_SECONDS, SECONDS_SLACK, TOTAL_SECONDS, ReferenceBundle,
                             ReferenceGroup, check_limits)

    images, videos, audios, sound = files_in_input(files)
    first, groups = None, []
    for path in images:
        with Image.open(path) as source:
            rgb = np.array(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8)
        if len(images) == 1:
            first = torch.from_numpy(rgb).unsqueeze(0).float().div_(255)
        else:
            groups.append(ReferenceGroup(kind="image", image=rgb))

    video_seconds = audio_seconds = 0.0
    for path in videos:
        group, duration = _read_video(path, sound)
        video_seconds += duration
        if video_seconds > TOTAL_SECONDS + SECONDS_SLACK:
            raise ValueError("参考视频合计超过 60 秒，请删减视频。")
        groups.append(group)
    for path in audios:
        track = _read_audio(path)
        if not CLIP_SECONDS[0] - SECONDS_SLACK <= track.seconds <= CLIP_SECONDS[1] + SECONDS_SLACK:
            raise ValueError(f"{path.name} 时长不合适，请选 2–30 秒的音频。")
        audio_seconds += track.seconds
        if audio_seconds > TOTAL_SECONDS + SECONDS_SLACK:
            raise ValueError("独立参考音频合计超过 60 秒，请删减音频。")
        groups.append(ReferenceGroup(kind="audio", audio=track))
    check_limits(groups)
    return Materials(first, ReferenceBundle(tuple(groups)) if groups else None)
