"""Optional SOL backend for the exact BF16 tensors packed by MAGI-2.
Adapted from Comfy-Org/comfy-kitchen 0.2.41, backends/cuda/sol_attn.
Changes: a restricted local entry point and a private, read-only wheel fallback.
See vendor/sol/LICENSE and vendor/sol/NOTICE.
"""
from functools import lru_cache
import importlib.util
import logging
import math
import sys

import torch
from .auto_accel import fast_arch
from .local_runtime import windows_x64, private_site

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def bundled_sol():
    if not windows_x64() or sys.version_info[:2] > (3, 14):
        raise ImportError("Bundled SOL supports Windows x64 with standard CPython 3.10–3.14")
    group = "sol3" + str(min(12, sys.version_info.minor))
    directory = private_site(group) / "comfy_kitchen" / "backends" / "cuda"
    library, = directory.glob("_C.*.pyd")
    spec = importlib.util.spec_from_file_location(__package__ + "._C", library)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    plan = ext.sol_attn_plan

    def forward(q, k, v, *, tau, sink_blocks, sink_q, key_bias, tail):
        b, t, h, d = q.shape
        if (not q.is_cuda or h != 1 or d != 128 or key_bias.shape != (b, t)
                or key_bias.dtype != torch.float32 or key_bias.device != q.device
                or any(a.shape != q.shape or a.device != q.device or a.dtype != torch.bfloat16
                       or not a.is_contiguous() or a.data_ptr() % 16 for a in (q, k, v))):
            raise ValueError("Unsupported MAGI-2 SOL group")
        with torch.cuda.device(q.device):
            kb = (key_bias * math.log2(math.e)).contiguous()
            out = torch.empty_like(q)
            size = plan(b, t, h, token_aug=0)["total"]
            work = torch.empty(size, dtype=torch.uint8, device=q.device)
            ext.sol_attn(*(a.__dlpack__(stream=-1) for a in (q, k, v, out, work)),
                         b, t, h, d, float(tau), d ** -0.5, *sink_blocks, *sink_q,
                         torch.cuda.current_stream(q.device).cuda_stream,
                         key_bias=kb.__dlpack__(stream=-1), threshold=None, block_len=None,
                         tail=bool(tail), token_aug=0)
            return out

    log.info("[WF-MAGI2] SOL: private comfy-kitchen 0.2.41 CUDA kernel (%s), no host installation", group)
    return forward, plan


@lru_cache(maxsize=4)
def sol_backend(device):
    arch = fast_arch(device)
    if not arch:
        raise ImportError("MAGI-2 SOL requires an SM80+ CUDA device")
    try:
        import comfy_kitchen
        from comfy_kitchen.backends import cuda
        if (callable(getattr(comfy_kitchen, "sol_attn_is_available", None))
                and callable(getattr(cuda, "sol_attn", None))
                and callable(getattr(getattr(cuda, "_C", None), "sol_attn_plan", None))):
            if not comfy_kitchen.sol_attn_is_available(device):
                raise NotImplementedError("Host SOL backend disabled or not supported on this device")
            cuda._C.sol_attn_plan(1, 256, 1, token_aug=0)
            log.info("[WF-MAGI2] SOL: host comfy-kitchen %s", getattr(comfy_kitchen, "__version__", ""))
            return cuda.sol_attn, cuda._C.sol_attn_plan
    except (ImportError, OSError, AttributeError, TypeError):
        pass
    # Only load the private wheel where its CUDA images can execute.
    if arch not in ("sm80", "sm86", "sm87", "sm89", "sm100", "sm103", "sm120", "sm121"):
        raise ImportError(f"No bundled SOL image for {arch}")
    return bundled_sol()
