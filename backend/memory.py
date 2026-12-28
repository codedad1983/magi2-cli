"""Per-clip resource planning for MAGI-2. No device discovery at import time."""
from dataclasses import replace
import logging
import math

import torch

from .weights import Swap, _GIB, _available_ram, _cuda_headroom

log = logging.getLogger(__name__)


def requested_limits(experts=0, chunk=0, prefetch=True, grouped=True, ram=-1, vram=-1):
    """Expand automatic UI values to upper bounds. Explicit zero caches stay off."""
    if ram < -1 or vram < -1 or chunk < 0:
        raise ValueError("Invalid MAGI-2 memory setting")
    return Swap(experts or 128, chunk or 4096, prefetch, grouped,
                512 if ram == -1 else ram, 256 if vram == -1 else vram)


def activation_reserve(tokens):
    # The full model's four residual streams, attention input, QKV and
    # attention result alone occupy ~96 KiB/token. Allow scratch and overhead.
    return max(8, 4 + math.ceil(tokens * 128 / 1024**2))


def fit_limits(options, tokens, ram_gib, vram_gib, *, retain=False):
    """Choose upper bounds from reclaimable memory, including any reusable cache."""
    reserve = activation_reserve(tokens) + (4 if retain else 0)
    # Leave space for the desktop, codec and allocator fragmentation. Keep
    # two streamed shards' worth of file cache on machines which can afford it.
    ram = max(0, int(min(ram_gib * .85, ram_gib - max(12, min(ram_gib / 2, 26)))))
    vram = max(0, int(min(vram_gib * .83, vram_gib - reserve)))
    if vram_gib < 13:
        vram = 0
    elif vram_gib < 40:
        vram = min(vram, int(vram_gib / 2))
    ram = min(ram, options.ram_cache_gb)
    vram = min(vram, options.vram_cache_gb)

    # A graph exported from a 96 GB server can ask for very large batches.
    # Reduce them on smaller devices and as longer clips fill the residuals.
    spare = vram_gib - vram - tokens * 112 / 1024**2
    if vram_gib < 9 or spare < 4:
        experts, chunk = 8, 256
    elif vram_gib < 17 or spare < 7:
        experts, chunk = 16, 512
    elif vram_gib < 33 or spare < 10:
        experts, chunk = 32, 1024
    elif vram_gib < 65 or spare < 13 or tokens > 65536:
        experts, chunk = 64, 2048
    else:
        experts, chunk = 128, 4096
    return replace(options, experts_per_batch=min(experts, options.experts_per_batch),
                   token_chunk=min(chunk, options.token_chunk), ram_cache_gb=ram, vram_cache_gb=vram)


def plan_clip(options, tokens, device, session=None):
    target = torch.device(device)
    if target.type != "cuda":
        return fit_limits(options, tokens, _available_ram() / _GIB, 0)
    cpu, gpu = session.retained_gib(target) if session else (0, 0)
    ram_gib = _available_ram() / _GIB + cpu
    vram_gib = _cuda_headroom(target) / _GIB + gpu
    safe = fit_limits(options, tokens, ram_gib, vram_gib, retain=session is not None)
    log.info("MAGI-2 planned %d experts, %d tokens/chunk, RAM cache ≤ %d GiB and VRAM cache ≤ %d GiB "
             "for %d tokens with %.1f GiB available VRAM",
             safe.experts_per_batch, safe.token_chunk, safe.ram_cache_gb, safe.vram_cache_gb,
             tokens, vram_gib)
    return safe
