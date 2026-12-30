"""Sand AI's MAGI-2 Euler schedules adapted for an interruptible ComfyUI sampler."""
from contextlib import closing
import hashlib
import logging
import math
import time
from pathlib import Path

import torch

from . import grouped
from .data_proxy import References, Sequence
from .references import ReferenceLatents, reference_token_count, validate_reference_latents
from .stream import StreamingTransformer, config

log = logging.getLogger(__name__)


def _storage_bytes(path=Path("/proc/self/io")):
    """Linux bytes fetched from storage by the ComfyUI process, excluding page-cache hits."""
    try:
        for line in path.read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.partition(":")[2])
    except (OSError, ValueError):
        pass
    return None


def lengths(seconds, fps):
    if not math.isfinite(seconds) or seconds <= 0 or fps not in (12.5, 25.):
        raise ValueError("Expected positive duration at 12.5 or 25 fps")
    frames = seconds * fps
    if abs(frames - round(frames)) < 1e-6:
        frames = round(frames)
    tail = int(fps == 25)
    video = max(1, math.ceil((frames - 1 - tail) / 4) + 1)
    duration = (1 + 4*(video - 1) + tail) / fps
    return video, max(1, math.ceil(duration * 44100 / 1024))


def _noise(shape, seed, stream, device):
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    g = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63)-1))
    return torch.randn((1, *shape), generator=g, device="cpu", dtype=torch.float32)[0].to(device)


def _prepare_refs(references, root, device):
    """Validate reference latents, normalize unnormalized reference audios, and move to `device`."""
    if references is None:
        return References()
    if not isinstance(references, (References, ReferenceLatents)):
        raise TypeError(f"Expected References or ReferenceLatents, got {type(references).__name__}")
    validate_reference_latents(references)
    audios = list(references.audios)
    if isinstance(references, ReferenceLatents) and audios and not references.audio_normalized:
        from .ear_vae import normalize_latents
        stats = Path(root) / "audio_latent_stats.safetensors"
        if not stats.is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        audios = [normalize_latents(a, stats) for a in audios]
    return References(
        audios=[a.to(device=device, dtype=torch.float32) for a in audios],
        images=[i.to(device=device, dtype=torch.float32) for i in references.images],
        videos=[v.to(device=device, dtype=torch.float32) for v in references.videos],
        audio_parents=list(references.audio_parents),
    )


def _log_step_telemetry(model, step_idx, steps, elapsed, before, after):
    """Emit honest per-step streaming, tier-placement, O_DIRECT, and GPU-wait telemetry."""
    if step_idx == 0:
        used = model.cache.used_gib() if model.cache else (0, 0)
        log.info("MAGI-2 cached %.2f GiB in RAM and %.2f GiB in VRAM after step 1", *used)
        if model.cache and hasattr(model.cache, "tier_gib"):
            vg, pg, rg = model.cache.tier_gib()
            if pg > 0 or rg > 0 or vg > 0:
                log.info("MAGI-2 cache tiers: %.2f GiB VRAM, %.2f GiB Pinned RAM, %.2f GiB Pageable RAM",
                         vg, pg, rg)
        plan = model.cache.stripe_plan if (model.cache and hasattr(model.cache, "stripe_plan")) else None
        if plan is not None:
            log.info("MAGI-2 layer-striped placement: %s", plan.summary())
    log.info("MAGI-2 step %d/%d in %.1f s", step_idx + 1, steps, elapsed)
    if before is not None and after is not None and after >= before and elapsed > 0:
        gb = (after - before) / 1e9
        log.info("ComfyUI read %.2f GB from storage (%.2f GB/s across the step)", gb, gb / elapsed)
    stats = getattr(model, "last_stats", None)
    if stats is not None and elapsed > 0 and (
        stats.disk_bytes or stats.pinned_bytes or stats.pageable_bytes or stats.moe_kernel
    ):
        io_mode = (
            "O_DIRECT" if stats.o_direct_active
            else ("buffered-pread" if stats.o_direct_fallback else "cache/mmap")
        )
        disk_gb = stats.disk_bytes / 1e9
        pin_gb = stats.pinned_bytes / 1e9
        pageable_gb = stats.pageable_bytes / 1e9
        eff_gbps = (stats.disk_bytes + stats.pinned_bytes + stats.pageable_bytes) / 1e9 / elapsed
        log.info(
            "MAGI-2 stream [%s | %s]: disk %.2f GB, pinned %.2f GB, pageable %.2f GB, eff %.2f GB/s, "
            "GPU wait %.2f s, head0 prefetches %d",
            io_mode, stats.moe_kernel or "default", disk_gb, pin_gb, pageable_gb, eff_gbps,
            stats.wait_seconds, stats.head0_prefetches,
        )


def _warn_grouped_fallback(swap, device):
    if not swap.fast_grouped_mm:
        return
    if grouped.triton is None:
        reason = "Triton is unavailable"
    elif device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        reason = "fast grouped multiplication requires a CUDA device with compute capability 8.0+"
    elif device in grouped._failed_devices:
        reason = "the Triton kernel previously failed on this device"
    else:
        reason = None
    if reason:
        log.warning("MAGI-2 using PyTorch expert projections because %s. Sampling may be slower.", reason)


@torch.inference_mode()
def sample(root, swap, text, width, height, seconds, fps, steps, seed, device,
           first_frame=None, progress=lambda done, total: None, interrupt=lambda: None,
           *, files=None, session=None, references=None):
    """Joint audio and video denoising with optional clean first-frame and R2V reference conditioning."""
    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    if text.ndim != 2 or text.shape[1] != 5120 or not len(text):
        raise ValueError("Expected MAGI-2 Qwen prompt features [tokens, 5120]")
    t, a = lengths(seconds, fps)
    grid = (t, height // 16, width // 16)
    if first_frame is not None:
        if tuple(first_frame.shape) != (48, 1, *grid[1:]):
            raise ValueError("Match Encode Frame width and height to the sampler")
        first_frame = first_frame.to(device)
    refs = _prepare_refs(references, root, device)
    cfg = config()
    ec = cfg.evaluation_config
    interrupt()
    video = _noise((48, *grid), seed, "base_video", device)
    audio = _noise((a, 64), seed, "base_audio", device)
    seq = Sequence(ec.data_proxy_config, grid=grid, fps=fps, stride=4, audio_len=a,
                   text=text.to(device), refs=refs, device=device)
    schedule = torch.linspace(1., 0., steps + 1, device="cpu")
    vt = ec.shift * schedule / (1 + (ec.shift - 1)*schedule)
    at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1)*schedule)
    layers = cfg.arch_config.num_layers
    done = 0

    def advance():
        nonlocal done
        done += 1
        progress(done, steps*layers)

    args = (root, swap, device, advance, interrupt, cfg.arch_config)
    scope = (session.open(*args, files=files) if session is not None
             else closing(StreamingTransformer(*args, files=files)))
    with scope as model:
        ref_tokens = reference_token_count(refs)
        if ref_tokens:
            log.info("MAGI-2 sampling %d tokens (%d video, %d audio, %d text, %d reference)",
                     seq.valid, seq.V, seq.A, len(text), ref_tokens)
        else:
            log.info("MAGI-2 sampling %d tokens, %d video latents and %d audio latents", seq.valid, t, a)
        if model.cache and model.cache.frozen:
            log.info("MAGI-2 reusing %.2f GiB of RAM and %.2f GiB of VRAM", *model.cache.used_gib())
        else:
            limits = model.cache.limits_gib() if model.cache else (0, 0)
            log.info("MAGI-2 initial cache limits are %.2f GiB of RAM and %.2f GiB of VRAM", *limits)
        _warn_grouped_fallback(swap, video.device)
        for i in range(steps):
            before = _storage_bytes()
            start = time.perf_counter()
            times = vt[i].repeat(t)
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
                times[0] = 0
            v, u = seq.forward(model, video, times, audio, float(at[i]))
            video.sub_(v * (vt[i] - vt[i+1]).to(device))
            audio.sub_(u * (at[i] - at[i+1]).to(device))
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
            if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
                raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i+1}")
            elapsed = time.perf_counter() - start
            after = _storage_bytes()
            _log_step_telemetry(model, i, steps, elapsed, before, after)
        return video.cpu(), audio.cpu()


@torch.inference_mode()
def sample_batch(root, swap, text, width, height, seconds, fps, steps, seeds, device,
                 first_frame=None, progress=lambda done, total: None, interrupt=lambda: None,
                 *, files=None, session=None, references=None):
    """Generate multiple seeds in one pass sharing a single MoE weight stream across all clips."""
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("Expected at least one seed")
    if len(seeds) == 1:
        return [sample(
            root, swap, text, width, height, seconds, fps, steps, seeds[0], device,
            first_frame=first_frame, progress=progress, interrupt=interrupt,
            files=files, session=session, references=references,
        )]
    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    if text.ndim != 2 or text.shape[1] != 5120 or not len(text):
        raise ValueError("Expected MAGI-2 Qwen prompt features [tokens, 5120]")
    t, a = lengths(seconds, fps)
    grid = (t, height // 16, width // 16)
    if first_frame is not None:
        if tuple(first_frame.shape) != (48, 1, *grid[1:]):
            raise ValueError("Match Encode Frame width and height to the sampler")
        first_frame = first_frame.to(device)
    refs = _prepare_refs(references, root, device)
    cfg = config()
    ec = cfg.evaluation_config
    interrupt()
    videos = [_noise((48, *grid), s, "base_video", device) for s in seeds]
    audios = [_noise((a, 64), s, "base_audio", device) for s in seeds]
    seq = Sequence(ec.data_proxy_config, grid=grid, fps=fps, stride=4, audio_len=a,
                   text=text.to(device), refs=refs, device=device)
    schedule = torch.linspace(1., 0., steps + 1, device="cpu")
    vt = ec.shift * schedule / (1 + (ec.shift - 1)*schedule)
    at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1)*schedule)
    layers = cfg.arch_config.num_layers
    done = 0

    def advance():
        nonlocal done
        done += 1
        progress(done, steps*layers)

    args = (root, swap, device, advance, interrupt, cfg.arch_config)
    scope = (session.open(*args, files=files) if session is not None
             else closing(StreamingTransformer(*args, files=files)))
    with scope as model:
        log.info("MAGI-2 batch sampling %d clips (%d tokens/clip, shared weight stream)", len(seeds), seq.valid)
        if model.cache and model.cache.frozen:
            log.info("MAGI-2 reusing %.2f GiB of RAM and %.2f GiB of VRAM", *model.cache.used_gib())
        else:
            limits = model.cache.limits_gib() if model.cache else (0, 0)
            log.info("MAGI-2 initial cache limits are %.2f GiB of RAM and %.2f GiB of VRAM", *limits)
        _warn_grouped_fallback(swap, videos[0].device)
        for i in range(steps):
            before = _storage_bytes()
            start = time.perf_counter()
            times = vt[i].repeat(t)
            if first_frame is not None:
                for video in videos:
                    video[:, :1].copy_(first_frame)
                times[0] = 0
            vs, us = seq.forward_batch(model, videos, times, audios, float(at[i]))
            dv = (vt[i] - vt[i+1]).to(device)
            da = (at[i] - at[i+1]).to(device)
            for video, audio, v, u in zip(videos, audios, vs, us):
                video.sub_(v * dv)
                audio.sub_(u * da)
                if first_frame is not None:
                    video[:, :1].copy_(first_frame)
                if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
                    raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i+1}")
            elapsed = time.perf_counter() - start
            after = _storage_bytes()
            _log_step_telemetry(model, i, steps, elapsed, before, after)
        return [(v.cpu(), u.cpu()) for v, u in zip(videos, audios)]
