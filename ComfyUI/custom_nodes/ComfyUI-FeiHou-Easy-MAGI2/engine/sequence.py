"""一次生成的 token 序列：每行属于哪种模态、位置坐标是什么。

行的顺序：[视频][音频][文字][参考音频][参考图片][参考视频]。一个潜变量格子就是一行。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .model import AUDIO, TEXT, VIDEO

AUDIO_RATE = 44100 / 1024  # 每秒音频潜变量数
AXIS_RATE = 5.0  # 时间轴每秒的刻度
REFERENCE_FPS = 12.5
STRIDE = 4  # 每个视频潜变量对应 4 帧（第一个只有 1 帧）


@dataclass
class References:
    """参考素材的潜变量。``parents[k]`` 是第 k 段声音所属的参考视频，独立的声音为 -1。"""

    audios: list = field(default_factory=list)  # [n, 64]
    images: list = field(default_factory=list)  # [48, 1, h, w]
    videos: list = field(default_factory=list)  # [48, t, h, w]
    parents: list = field(default_factory=list)


def _video_seconds(latents: int, fps: float) -> float:
    return (1.0 + (latents - 1) * STRIDE) / fps if latents > 0 else 0.0


def _video_times(latents: int, fps: float, seconds: float | None = None) -> torch.Tensor:
    """第一个潜变量是单独的第一帧，在 0；其余平分剩下的时长，取各段中点。"""
    if latents == 1:
        return torch.zeros(1)
    seconds = _video_seconds(latents, fps) if seconds is None else seconds
    share = (seconds - 1.0 / fps) / (latents - 1)
    middle = 1.0 / fps + share * (torch.arange(latents - 1, dtype=torch.float32) + 0.5)
    return torch.cat([torch.zeros(1), middle]) * AXIS_RATE


def _audio_times(count: int, start: float, seconds: float | None = None) -> torch.Tensor:
    step = 1.0 / AUDIO_RATE if seconds is None else seconds / count
    return start + (torch.arange(count, dtype=torch.float32) + 0.5) * step * AXIS_RATE


def _grid(group: int, times: torch.Tensor, h: int = 1, w: int = 1) -> torch.Tensor:
    """[t*h*w, 10] 坐标：组号、t h w、网格大小、参考大小（与网格相同）。"""
    t = times.numel()
    mesh = torch.meshgrid(times.float(), torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    rows = torch.stack(mesh, -1).reshape(-1, 3)
    n = rows.shape[0]
    size = torch.tensor([t, h, w, t, h, w], dtype=torch.float32).expand(n, -1)
    return torch.cat([torch.full((n, 1), float(group)), rows, size], -1)


def coordinates(grid, fps: float, audio_len: int, text_len: int, refs: References) -> torch.Tensor:
    """文字轴：视频、音频、每个参考各占一个号，文字每个 token 占一个号。
    时间轴：先是要生成的片段，之后每个参考依次往后排，中间隔 1 秒；视频和它自己的声音共用一格。"""
    T, H, W = grid
    seconds = max(_video_seconds(T, fps), audio_len / AUDIO_RATE)
    parts, cursor = [_grid(0, _video_times(T, fps, seconds), H, W)], 1
    if audio_len:
        parts.append(_grid(cursor, _audio_times(audio_len, 0.0, seconds)))
        cursor += 1
    if text_len:
        rows = torch.zeros(text_len, 10)
        rows[:, 0] = torch.arange(cursor, cursor + text_len)
        rows[:, 4], rows[:, 5:] = text_len, 1  # 文字只走第一条轴
        parts.append(rows)
        cursor += text_len + 1

    own = {parent: k for k, parent in enumerate(refs.parents) if parent >= 0}
    slots = [(("audio", k), a.shape[0] / AUDIO_RATE) for k, a in enumerate(refs.audios) if refs.parents[k] < 0]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = _video_seconds(video.shape[1], REFERENCE_FPS)
        if k in own:
            span = max(span, refs.audios[own[k]].shape[0] / AUDIO_RATE)
        slots.append((("video", k), span))
    where, start = {}, (seconds + 1.0) * AXIS_RATE
    for key, span in slots:
        where[key] = cursor, start
        cursor, start = cursor + 1, start + (span + 1.0) * AXIS_RATE

    for k, audio in enumerate(refs.audios):
        group, begin = where["audio", k] if refs.parents[k] < 0 else where["video", refs.parents[k]]
        parts.append(_grid(group, _audio_times(audio.shape[0], begin)))
    for k, image in enumerate(refs.images):
        group, begin = where["image", k]
        parts.append(_grid(group, torch.tensor([begin]), *image.shape[-2:]))
    for k, video in enumerate(refs.videos):
        group, begin = where["video", k]
        parts.append(_grid(group, begin + _video_times(video.shape[1], REFERENCE_FPS), *video.shape[-2:]))
    return torch.cat(parts)


def _time_features(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    rate = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    angle = t.float()[:, None] * 1000.0 * rate[None]
    return torch.cat([angle.cos(), angle.sin()], -1)


def _rows(latent: torch.Tensor) -> torch.Tensor:
    return latent.flatten(1).transpose(0, 1)


def tail_frames(fps: float) -> int:
    """25 帧时最后一帧要多重复一次，凑够整秒。"""
    return 1 if float(fps) == 25.0 else 0


def latent_lengths(seconds: float, fps: float) -> tuple[int, int]:
    """(视频, 音频) 潜变量数。视频解码出 1 + 4k 帧，声音盖满整段。"""
    frames, tail = seconds * fps, tail_frames(fps)
    if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6):
        frames = round(frames)
    video = max(1, math.ceil((frames - 1 - tail) / STRIDE) + 1)
    clip = (1 + STRIDE * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100 / 1024))


class Sequence:
    """除了带噪的视频和音频，其余行每一步都不变，只准备一次。"""

    def __init__(self, grid, fps: float, audio_len: int, text: torch.Tensor, refs: References, device, time_channels=64):
        self.grid, self.time_channels = grid, time_channels
        self.video, self.audio = math.prod(grid), audio_len
        rows = [(AUDIO, a) for a in refs.audios] + [(VIDEO, _rows(v)) for v in (*refs.images, *refs.videos)]
        sizes = [self.video, self.audio, text.shape[0], *(r.shape[0] for _, r in rows)]
        kinds = [VIDEO, AUDIO, TEXT, *(kind for kind, _ in rows)]
        self.modality = torch.repeat_interleave(torch.tensor(kinds), torch.tensor(sizes)).to(device)
        self.coords = coordinates(grid, fps, audio_len, text.shape[0], refs).to(device)
        self.total = sum(sizes)
        self.static = torch.zeros(self.total, 64, device=device)
        start = sum(sizes[:3])
        for _, value in rows:
            self.static[start : start + value.shape[0], : value.shape[1]] = value.to(device).float()
            start += value.shape[0]
        self.text = text.to(device)

    def velocity(self, model, video, video_t, audio, audio_t, tick=lambda layer: None):
        """video [48, T, H, W]，audio [n, 64]；时间 video_t 按帧 [T] 或按格 [T*H*W]，audio_t [n]。"""
        x, times = self.static.clone(), torch.zeros(self.total, device=self.static.device)
        x[: self.video, : video.shape[0]] = _rows(video).float()
        times[: self.video] = video_t.to(times).repeat_interleave(self.video // video_t.numel())
        sound = slice(self.video, self.video + self.audio)
        x[sound, : audio.shape[1]] = audio.float()
        times[sound] = audio_t
        out = model.forward(x, self.text, self.coords, self.modality, _time_features(times, self.time_channels), tick)
        T, H, W = self.grid
        return out[: self.video, : video.shape[0]].reshape(T, H, W, -1).permute(3, 0, 1, 2), out[sound]
