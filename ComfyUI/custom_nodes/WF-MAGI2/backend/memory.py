"""Per-clip resource planning for MAGI-2. No device discovery at import time."""
from contextlib import contextmanager
from dataclasses import replace
import logging
import math

import torch

from . import compute_dtype, turing
from .weights import Swap, _GIB, _available_ram, _canonical_device, _cuda_headroom

log = logging.getLogger(__name__)

_STEP_GIB = 0.125  # 128 MiB: exact binary fraction, bounds rounding loss without float drift.


def _floor_gib(value):
    return max(0, math.floor(value / _STEP_GIB) * _STEP_GIB)


@contextmanager
def residual_buffer(x, width, swap):
    """Host-resident mHC streams only when requested by this workflow."""
    size = len(x) * width * 2
    offload = x.is_cuda and swap.residual_offload
    if not offload:
        yield x.new_empty(len(x), width, dtype=compute_dtype(x.device))
        return

    # The standalone backend also runs outside Comfy. Load its pin manager only
    # when using the staged ComfyUI sampler, never during device discovery.
    from comfy import model_management

    free = _available_ram()
    if free < size + 2 * _GIB:
        raise MemoryError(f"MAGI-2 residuals need {size / _GIB:.2f} GiB RAM plus 2 GiB working space, "
                          f"{free / _GIB:.2f} GiB available")
    host = torch.empty((len(x), width), dtype=compute_dtype(x.device), device="cpu")
    pinned = False
    if free >= size + 4 * _GIB and hasattr(model_management, "unpin_memory"):
        try:
            pinned = model_management.pin_memory(host, evict_active=False)
        except (AttributeError, TypeError, RuntimeError, OSError) as error:
            log.warning("MAGI-2: using pageable host residuals (%s)", error)
    try:
        log.info("MAGI-2 tiled residuals %.2f GiB in RAM (pinned %s), %d rows", size / _GIB, bool(pinned), len(x))
        yield host
    finally:
        # Both directions use the compute stream. Drain queued copies before
        # unregistering the host allocation, including cancellation and errors.
        try:
            torch.cuda.current_stream(x.device).synchronize()
        finally:
            if pinned:
                model_management.unpin_memory(host)


def _batch_limits(vram_gib, spare, tokens):
    # A graph exported from a 96 GB server can ask for very large batches.
    # Reduce them on smaller devices and as longer clips fill the residuals.
    if vram_gib < 9 or spare < 4:
        return 8, 256
    if vram_gib < 17 or spare < 7:
        return 16, 512
    if vram_gib < 33 or spare < 10:
        return 32, 1024
    if vram_gib < 65 or spare < 13 or tokens > 65536:
        return 64, 2048
    return 128, 4096


def requested_limits(experts=0, chunk=0, prefetch=True, grouped=True, ram=-1, vram=-1):
    """Expand automatic UI values to upper bounds. Explicit zero caches stay off."""
    if ram < -1 or vram < -1 or chunk < 0:
        raise ValueError("Invalid MAGI-2 memory setting")
    return Swap(experts or 128, chunk or 4096, prefetch, grouped,
                512 if ram == -1 else ram, 256 if vram == -1 else vram)


def activation_reserve(tokens):
    # Keep a conservative allowance for residual streams, attention, the
    # portable fallback and allocator overhead, even when reusing Q.
    return max(8, math.ceil((4 + tokens * 128 / 1024**2) / _STEP_GIB) * _STEP_GIB)


def _vram_guard(available):
    # Keep some driver/desktop space outside cache and activation estimates.
    return min(3., max(1., available / 16))


def _dynamic_reserve(tokens, available):
    # Grow the working allowance continuously on larger Windows workstations.
    # The extra allowance is capped by both sequence length and available VRAM.
    base = activation_reserve(tokens)
    long_clip = max(0., 4 + tokens * 220 / 1024**2 - base)
    extra = min(long_clip, max(0., (available - 24) / 2))
    return base + extra + _vram_guard(available)


def _direct(options, retain):
    stats = options.expert_stats
    return stats is not None and stats.io.enabled and options.prefetch and not retain


def fit_limits(options, tokens, ram_gib, vram_gib, *, retain=False):
    """Choose upper bounds from reclaimable memory, including any reusable cache."""
    reserve = activation_reserve(tokens) + (4 if retain else 0)
    # Leave space for the desktop, codec and allocator fragmentation. Keep
    # two streamed shards' worth of file cache on machines which can afford it.
    ram = _floor_gib(min(ram_gib * .85, ram_gib - max(12, min(ram_gib / 2, 26))))
    direct = _direct(options, retain)
    dynamic = direct and options.expert_stats.io.mode == "nvme_dynamic"
    if dynamic:
        reserve = _dynamic_reserve(tokens, vram_gib)
    vram = _floor_gib(min(vram_gib * .83, vram_gib - reserve))
    if vram_gib < 13:
        vram = 0
    elif not dynamic and vram_gib < 40:
        vram = min(vram, _floor_gib(vram_gib / 2))
    # Direct reads use small pinned slabs instead of two whole shards of file cache.
    # Only the staged sampler can use the bounded expert scratch buffers.
    stats = options.expert_stats
    if (direct and stats.expand_cache
            and 9 <= vram_gib < 13 and tokens <= 32768):
        ram = max(ram, _floor_gib(min(ram_gib - 10, 12)))
        if stats.io.mode == "nvme_dynamic":
            # Includes bounded staging, attention, the live hidden state, CUDA workspace
            # and safety margin. Reduce residents before a longer clip forces small batches.
            reserve = max(6.75, 4.5 + tokens * 112 / 1024**2)
            vram = _floor_gib(min(4, vram_gib - reserve))
        else:
            vram = _floor_gib(min(2, vram_gib - reserve - .5))
    ram = min(ram, options.ram_cache_gb)
    vram = min(vram, options.vram_cache_gb)

    spare = vram_gib - vram - tokens * 112 / 1024**2
    experts, chunk = _batch_limits(vram_gib, spare, tokens)
    if (dynamic and stats.expand_cache and 10 <= vram_gib < 13
            and ram_gib >= 14 and tokens <= 32768 and spare >= 4.5):
        # Keep the same token tile and increase only the expert transfer group.
        experts = 32
    experts = min(experts, options.experts_per_batch)
    if direct:
        from .nvme_io import direct_batch_limit
        experts = direct_batch_limit(experts)
    return replace(options, experts_per_batch=experts,
                   token_chunk=min(chunk, options.token_chunk), ram_cache_gb=ram, vram_cache_gb=vram)


def plan_clip(options, tokens, device, session=None):
    target = _canonical_device(device)
    cpu, gpu = session.retained_gib(target) if session else (0, 0)
    ram_gib = _available_ram() / _GIB + cpu
    vram_gib = _cuda_headroom(target) / _GIB + gpu if target.type == "cuda" else 0
    if target.type == "cuda" and torch.cuda.is_available() and not torch.version.hip:
        major, minor = torch.cuda.get_device_capability(target)
        total = torch.cuda.get_device_properties(target).total_memory / _GIB
        log.info("[WF-MAGI2] SM%d%d | %.1f GiB VRAM total | %.1f GiB available | %.1f GiB RAM available",
                 major, minor, total, vram_gib, ram_gib)
    if turing(target):
        # PyTorch's portable unpacker uses more transient memory than the fused BF16 kernel.
        log.info("[WF-MAGI2] SM75 experimental | FP16 sampler, native attention, PyTorch expert projections")
        options = replace(options, experts_per_batch=min(8, options.experts_per_batch),
                          token_chunk=min(256, options.token_chunk), fast_grouped_mm=False)
    if options.residual_offload:
        from .stream import config
        arch = config().arch_config
        # Leave the residual allocation plus room for sequence padding outside the weight cache.
        host_gib = (tokens + 1024) * arch.hidden_size * arch.mhc_config.num_stream * 2 / _GIB
        if ram_gib < host_gib + 2:
            raise MemoryError(f"MAGI-2 720p tiles need about {host_gib + 2:.2f} GiB free RAM "
                              f"before caching, found {ram_gib:.2f} GiB. Shorten the clip or free RAM.")
        ram_gib -= host_gib
        # Keep residual offload enabled. Only relax the cache/chunk limits
        # when there is room even without counting any savings from tiling.
        if (_direct(options, session is not None) and options.expert_stats.io.mode == "nvme_dynamic"
                and vram_gib >= _dynamic_reserve(tokens, vram_gib) + 6):
            options = replace(options, token_chunk=min(1024, options.token_chunk))
        else:
            options = replace(options, vram_cache_gb=0, token_chunk=min(256, options.token_chunk))
    safe = fit_limits(options, tokens, ram_gib, vram_gib, retain=session is not None)
    if session is not None and cpu + gpu > 0:
        # Keep a warm session through small increases in available memory.
        # Shrinking limits always take precedence, even for one 128 MiB step.
        previous = session.retained_budget(target)
        if previous is not None:
            ram, vram = previous
            if (0 <= safe.ram_cache_gb - ram <= 1 and
                    0 <= safe.vram_cache_gb - vram <= .5):
                safe = replace(safe, ram_cache_gb=ram, vram_cache_gb=vram)
    if safe.expert_stats is not None:
        io = safe.expert_stats.io
        io.available_vram = round(vram_gib, 2)
        io.gpu_guard = int(_vram_guard(vram_gib) * _GIB)
    log.info("MAGI-2 planned %d experts, %d tokens/chunk, RAM cache ≤ %g GiB and VRAM cache ≤ %g GiB "
             "for %d tokens with %.1f GiB available VRAM",
             safe.experts_per_batch, safe.token_chunk, safe.ram_cache_gb,
             safe.vram_cache_gb, tokens, vram_gib)
    return safe
