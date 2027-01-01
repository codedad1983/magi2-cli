"""WF-MAGI2 duration and audio alignment. Timing is carried by sampler outputs."""
from fractions import Fraction
import math


def frame_count(seconds, fps):
    """Whole frames, nearest frame with ties up. Guard decimal inputs near halves."""
    return max(1, math.floor(float(seconds) * float(fps) + 0.5 + 1e-7))


def as_video(frames, audio, fps):
    from comfy_api.latest import InputImpl, Types
    return InputImpl.VideoFromComponents(Types.VideoComponents(
        images=frames, audio=audio, frame_rate=Fraction(str(fps))))


def finish(frames, sound, fps, count):
    if count < 1 or len(frames) < count:
        raise ValueError(f"WF-MAGI2 解码得到 {len(frames)} 帧，少于目标 {count} 帧。请检查 fps 与解码器。")
    frames = frames[:count]
    samples = round(count * sound["sample_rate"] / fps)
    wave = sound["waveform"][..., :samples].contiguous()
    if wave.shape[-1] < samples:
        import torch.nn.functional as F
        wave = F.pad(wave, (0, samples - wave.shape[-1]))
    audio = dict(sound, waveform=wave)
    return frames, audio, float(fps), as_video(frames, audio, fps)


def run_stats(options, count, fps, elapsed):
    """Actual completed calls only. No model paths, seeds, prompts or private media."""
    call = options.attention_fn
    kernels = () if call is None else (call, call.edge)
    stats = options.expert_stats
    io = stats.io if stats is not None else None
    mode = (io.mode if io.enabled else "standard") if io is not None else "keep_cache"
    info = {"frames": count, "fps": float(fps), "seconds": round(elapsed, 1),
            "io": mode, "fast_cpus": stats.fast_cpus if stats else 0,
            "expert_rows": stats.expert_rows if stats else 0,
            "read_gb": round((io.total_direct_bytes + io.cold) / 1e9, 3) if io else 0,
            "h2d_gb": round((io.total_h2d_bytes + io.h2d) / 1e9, 3) if io else 0,
            "tiles": bool(options.residual_offload), "sage_fp8": 0, "sage_fp16": 0, "sol": 0,
            "native": 0, "partial": 0, "disabled": [],
            "expert_format": io.format if io else "",
            "batch": options.experts_per_batch,
            "available_gib": io.available_vram if io else None,
            "cache_cap_gib": round(options.vram_cache_gb, 2),
            "expert_gpu_gib": round(io.gpu_peak / 2**30, 2) if io else 0,
            "expert_ram_gib": round(io.host_peak / 2**30, 2) if io else 0,
            "gpu_hits": io.total_gpu_hits + io.gpu_hits if io else 0,
            "ram_hits": io.total_host_hits + io.hits if io else 0}
    for backend in kernels:
        if backend is not None:
            if backend.disabled:
                info["disabled"].append(backend.mode)
            info[backend.mode] += int(backend.used)
            info["native"] += int(backend.dense)
            info["partial"] += int(backend.partial)
    return info
