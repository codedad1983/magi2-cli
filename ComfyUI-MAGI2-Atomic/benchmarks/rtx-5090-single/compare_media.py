"""Recompute similarity from the original MP4 files. Requires NumPy and PyAV."""
from pathlib import Path
import itertools
import json
import math
import hashlib

import av
import numpy as np


def ssim(frame_a, frame_b):
    """Mean of non-overlapping 8x8 luminance windows, population moments."""
    def luminance(rgb):
        y = rgb @ np.array([0.299, 0.587, 0.114])
        return y.reshape(44, 8, 80, 8)
    a, b = luminance(frame_a), luminance(frame_b)
    avg_a, avg_b = a.mean(axis=(1, 3)), b.mean(axis=(1, 3))
    u, v = a - avg_a[:, None, :, None], b - avg_b[:, None, :, None]
    va, vb, cov = ((x * y).mean(axis=(1, 3)) for x, y in ((u, u), (v, v), (u, v)))
    luminance_score = (2 * avg_a * avg_b + 6.5025) / (avg_a**2 + avg_b**2 + 6.5025)
    structure_score = (2 * cov + 58.5225) / (va + vb + 58.5225)
    return float((luminance_score * structure_score).mean())


def read_clip(path):
    digest = json.loads((path.parent / "metrics.json").read_text())["mp4_sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path.name} checksum mismatch")
    with av.open(str(path)) as container:
        frames = []
        for i, frame in enumerate(container.decode(video=0)):
            if not math.isclose(frame.time, i / 12.5, abs_tol=0.0001):
                raise ValueError(f"Unexpected time at frame {i}")
            frames.append(frame.to_ndarray(format="rgb24"))
    video = np.stack(frames)
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        if stream.codec_context.sample_rate != 44100 or stream.codec_context.channels != 2:
            raise ValueError("Expected 44.1 kHz stereo")
        audio = np.concatenate([f.to_ndarray() for f in container.decode(audio=0)], axis=1)
    # AAC can include up to one padded final block. Compare exactly 5.2 seconds.
    audio = audio[:, :229320].astype(np.float64)
    if video.shape != (65, 352, 640, 3) or audio.shape != (2, 229320):
        raise ValueError(f"Unexpected video or audio shape in {path.name}")
    if not np.isfinite(audio).all() or np.linalg.norm(audio) == 0:
        raise ValueError("Invalid or silent audio")
    return video, audio


def compare(paths):
    clips = {p.parent.name: read_clip(p) for p in paths}
    results = {}
    for (a, (x, u)), (b, (y, v)) in itertools.combinations(clips.items(), 2):
        scores = [ssim(frame, other) for frame, other in zip(x, y)]
        mse = np.mean([(np.square(frame.astype(np.float64) - other)).mean() for frame, other in zip(x, y)])
        results[f"{a}-{b}"] = {
            "mean_luma_ssim": float(np.mean(scores)),
            "rgb_psnr_db": float(10 * math.log10(255**2 / mse)) if mse > 0 else None,
            "aac_pcm_cosine": float(np.sum(u * v) / (np.linalg.norm(u) * np.linalg.norm(v))),
            "frame_luma_ssim": scores,
        }
    return results


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    print(json.dumps(compare(sorted(folder.glob("q[234]/labrador.mp4"))), indent=2, allow_nan=False))
