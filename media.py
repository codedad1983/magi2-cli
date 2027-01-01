"""MP4 muxing helpers: raw RGB frames + stereo waveform -> H.264/AAC MP4 via ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def find_ffmpeg() -> str:
    """Prefer the ffmpeg bundled with the project's imageio-ffmpeg, then PATH."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError(
        "找不到 ffmpeg：请确认项目 Python 已安装 imageio-ffmpeg（自带 ffmpeg 可执行文件），"
        "或把 ffmpeg 加入 PATH。"
    )


def _write_wav(path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    """Write [S, channels] float waveform; use soundfile when present, else the stdlib wave writer."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.ndim == 1:
        wav = wav[:, None]
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    try:
        import soundfile as sf

        sf.write(str(path), wav, int(sample_rate), subtype="PCM_16")
        return
    except Exception:
        pass
    import wave

    pcm = np.clip(wav, -1.0, 1.0)
    pcm = (pcm * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def save_mp4(
    images,
    waveform,
    sample_rate: int,
    fps: float,
    out_path: str | Path,
    *,
    crf: int = 18,
    audio_bitrate: str = "192k",
) -> Path:
    """Encode ``images`` [F,H,W,C] in [0,1] and ``waveform`` [S,2] with ffmpeg pipes.

    ``images`` may be a torch tensor or numpy array; it is moved to uint8 RGB on CPU.
    """
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torch

        if isinstance(images, torch.Tensor):
            frames = (images.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        else:
            frames = (np.clip(np.asarray(images, dtype=np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)
        if isinstance(waveform, torch.Tensor):
            wave_np = waveform.detach().float().cpu().numpy()
        else:
            wave_np = np.asarray(waveform, dtype=np.float32)
    except ImportError:
        frames = (np.clip(np.asarray(images, dtype=np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)
        wave_np = np.asarray(waveform, dtype=np.float32)

    if frames.ndim == 3:
        frames = frames[None]
    if wave_np.ndim == 3:  # [1, C, S] -> [S, C]
        wave_np = wave_np[0].T
    if wave_np.ndim == 2 and wave_np.shape[0] <= 2 and wave_np.shape[1] > wave_np.shape[0]:
        wave_np = wave_np.T
    if wave_np.ndim == 1:
        wave_np = wave_np[:, None]
    n_frames, h, w, c = frames.shape
    if c != 3:
        raise ValueError(f"期望 RGB 帧，收到 shape={frames.shape}")
    ffmpeg = find_ffmpeg()
    with tempfile.NamedTemporaryFile(prefix="magi2_audio_", suffix=".wav", delete=False, dir=str(out_path.parent)) as tf:
        wav_path = Path(tf.name)
    try:
        _write_wav(wav_path, wave_np, int(sample_rate))
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{float(fps):g}", "-i", "pipe:0",
            "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", str(int(crf)),
            "-c:a", "aac", "-b:a", str(audio_bitrate), "-shortest", "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(cmd, input=frames.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            tail = proc.stderr.decode("utf-8", "replace")[-2000:]
            raise RuntimeError(f"ffmpeg 封装 MP4 失败 (exit {proc.returncode}):\n{tail}")
    finally:
        wav_path.unlink(missing_ok=True)
    return out_path


def write_silent_or_frames(images, fps: float, out_path: Path) -> Path:
    """Optional fallback: raw-pipe silent frames when no audio data is available."""
    import torch

    frames = (images.detach().float().cpu().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    _, h, w, _ = frames.shape
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{float(fps):g}", "-i", "pipe:0", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.run(cmd, input=frames.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-1500:])
    return out_path


def load_guide_audio_file(path: str | Path) -> dict[str, Any]:
    """Read a custom soundtrack guide as 44.1 kHz stereo float32 ``[1, 2, S]`` for upstream encode."""
    import math

    import numpy as np
    import soundfile as sf
    import torch

    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"参考音频不存在: {p}")
    try:
        data, sr = sf.read(str(p), always_2d=True, dtype="float32")
    except Exception as exc:
        raise RuntimeError(
            f"无法读取参考音频 {p.name}（soundfile 支持 wav/flac/ogg 等；"
            f"如是 mp3/m4a 请先转成 wav）: {exc}"
        ) from exc
    wav = np.ascontiguousarray(data.T)  # [C, S]
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if int(sr) != 44100:
        from scipy.signal import resample_poly

        g = math.gcd(44100, int(sr))
        wav = resample_poly(wav, 44100 // g, int(sr) // g, axis=-1).astype(np.float32)
        sr = 44100
    # Upstream trims to 31 s as well; keep the same bound here so the tensor is small before encoding.
    wav = np.ascontiguousarray(wav[:, : 44100 * 31]).astype(np.float32)
    return {"waveform": torch.from_numpy(wav).unsqueeze(0), "sample_rate": 44100}


