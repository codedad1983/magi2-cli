"""Per-clip MAGI-2 acceleration. No process-wide attention or allocator overrides."""
from contextlib import contextmanager
from dataclasses import replace
from importlib.util import find_spec
import logging
import sys

log = logging.getLogger(__name__)


def startup():
    def state(module):
        try:
            return "found" if find_spec(module) is not None else "missing"
        except (ImportError, OSError, ValueError, AttributeError):
            return "unknown"

    log.info("[WF-MAGI2] registered | dynamic expert I/O, cache and CPU scheduling | "
             "SAGE and SOL selected by nodes | SageAttention=%s (bundled Windows fallback) | comfy-kitchen/SOL=%s | Triton=%s | "
             "kernel checks at sampling | 720p tiles default OFF",
             state("sageattention"), state("comfy_kitchen"), state("triton"))


def fast_arch(device):
    """CUDA compute capability, never the marketing name or the amount of VRAM."""
    import torch

    if torch.version.hip or torch.device(device).type != "cuda":
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm{major}{minor}" if major >= 8 else None


def sage_modes(arch):
    # The SM80 binary also covers Ampere consumer cards (SM86). The SM89
    # module ships separate FP8 images for Ada and Blackwell.
    if arch in ("sm80", "sm86", "sm87"):
        return ("sage_fp16",)
    if arch == "sm89":
        return ("sage_fp8", "sage_fp16")
    if arch in ("sm120", "sm121"):
        return ("sage_fp8",)
    return ()


def linked_attention(device, tokens, steps, *, sage, sol):
    if not (sage or sol):
        return "native"
    from .clip_attention import kernel

    arch = fast_arch(device)
    if not arch:
        log.info("[WF-MAGI2] native attention | optional SAGE and SOL require SM80+ CUDA")
        return "native"
    if tokens < 12288:
        log.info("[WF-MAGI2] native attention | GPU %s | %d tokens (fast path starts at 12288)",
                 arch, tokens)
        return "native"

    def available(mode):
        try:
            return callable(kernel(mode, device))
        except Exception as error:
            # Probe optional packages here. Sampling errors are handled separately.
            log.warning("[WF-MAGI2] %s unavailable (%s): %.180s", mode, type(error).__name__, error)
            return False

    dense = next((m for m in sage_modes(arch) if available(m)), None) if sage else None
    sparse = sol and steps > 2 and available("sol")
    log.info("[WF-MAGI2] GPU %s | SAGE=%s | SOL=%s", arch, dense or "off", bool(sparse))
    if dense:
        return dense + ("_sol" if sparse else "")
    return "sol" if sparse else "native"


@contextmanager
def clip_options(swap, device, grid, tokens, steps, first_frame, retained, *,
                 expert_io, expand_cache, attention_mode, tile_720p):
    from .clip_attention import ClipAttention
    from .expert_stats import ExpertStats
    from .stream import config

    if expert_io == "auto":
        expert_io = ("nvme_dynamic" if sys.platform == "win32" and device.type == "cuda"
                     and swap.prefetch and not retained else "standard")
    elif retained and expert_io != "standard":
        raise ValueError("MAGI-2: turn off keep_cache for explicit NVMe streaming.")
    if retained or swap.dmd2 is not None:
        if attention_mode not in ("nodes", "native"):
            raise ValueError("MAGI-2: explicit experimental attention requires keep_cache off and no LoRA.")
        log.info("[WF-MAGI2] native attention: retained weight session or DMD2 LoRA")
        attention_mode = "native"
    elif attention_mode == "nodes":
        attention_mode = linked_attention(device, tokens, steps, sage=swap.sage_fp8, sol=swap.sol)
    elif swap.sage_fp8 or swap.sol:
        log.warning("[WF-MAGI2] legacy Staged Sampler attention_mode=%s overrides SAGE / SOL nodes. "
                    "Use nodes to follow the graph.", attention_mode)

    _, rows, cols = grid
    tiled = bool(tile_720p and min(rows, cols) * 16 >= 720 and device.type == "cuda")
    if tile_720p and not tiled:
        log.warning("[WF-MAGI2] 720p tiles ignored: requires CUDA and a short side of at least 720 px")
    attention = (None if attention_mode == "native"
                 else ClipAttention(attention_mode, grid, first_frame, steps))
    architecture = config().arch_config
    stats = None if retained else ExpertStats(architecture.moe_config.moe_layers, expert_io,
                                              expand_cache, steps=steps)
    try:
        log.info("[WF-MAGI2] requested I/O=%s | attention=%s | 720p tiles=%s | %d steps",
                 expert_io, attention_mode, "ON" if tiled else "OFF", steps)
        yield replace(swap, expert_stats=stats, attention_fn=attention, residual_offload=tiled)
    finally:
        if stats is not None:
            stats.io.close()
        if attention is not None:
            attention.report()
