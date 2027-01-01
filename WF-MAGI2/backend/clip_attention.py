"""Optional per-clip kernels. The native path has no dependency on either package."""
from functools import partial
import logging
import math

import torch

from .attention import attention_with_sinks
from .auto_accel import fast_arch, sage_modes
from .weights import _cuda_headroom

try:
    from triton.errors import TritonError
    _JIT_ERRORS = (TritonError,)
except (ImportError, OSError, RuntimeError):
    _JIT_ERRORS = ()

log = logging.getLogger(__name__)
_SINK_ROWS = 64


def video_order(grid, first_frame, valid, device, spatial=False):
    """After RoPE, group generated rows then the first frame and all other modalities."""
    frames, height, width = grid
    area = height * width
    offset = area if first_frame else 0
    end = frames * area
    if not 0 <= offset < end <= valid:
        raise ValueError("Invalid MAGI-2 video span")
    if spatial:
        def interleave(n):
            return sum(((n >> i) & 1) << (2*i) for i in range(n.bit_length()))
        order = sorted(range(area), key=lambda p: interleave(p % width) + 2*interleave(p // width))
        video = (torch.arange(offset, end, area)[:, None] + torch.tensor(order)[None, :]).flatten()
    else:
        video = torch.arange(offset, end)
    return torch.cat((video, torch.arange(offset), torch.arange(end, valid))).to(device), end - offset


def sol_group(op, q, k, v, sinks, order, video, tau):
    """Pack a small group of Q heads as separate batches, all using one shared KV head.

    Share the learned denominator mass across 64 zero K/V rows to avoid
    extreme single logits. 64 * exp(s_h - log(64)) == exp(s_h). SOL's mask
    puts the full conditioning suffix, including these rows, on its exact branch.
    """
    rows, heads, dim = q.shape
    total = rows + _SINK_ROWS
    def pack(x):
        out = x.new_empty((heads, total, 1, dim))
        out[:, :rows, 0].copy_(x.index_select(0, order).transpose(0, 1))
        out[:, rows:].zero_()
        return out
    bias = torch.zeros((heads, total), device=q.device, dtype=torch.float32)
    bias[:, rows:].copy_(sinks.float()[:, None] - math.log(_SINK_ROWS))
    exact = [video // 64, (total + 63) // 64]
    output = op(pack(q), pack(k), pack(v), tau=tau, sink_blocks=exact, sink_q=exact,
                key_bias=bias, tail=True)
    return output[:, :rows, 0].transpose(0, 1)


def sage_group(op, q, k, v, sinks):
    values, lse = op(q.contiguous()[None], k.contiguous()[None], v.contiguous()[None],
                     tensor_layout="NHD", is_causal=False, return_lse=True)
    if lse.shape != (1, q.shape[1], q.shape[0]) or values.shape != (1, *q.shape):
        raise ValueError("Unexpected SageAttention LSE or output shape")
    mass = torch.sigmoid(lse[0].t().float() - sinks.float())
    torch.mul(values[0], mass[..., None], out=values[0])
    return values[0]


def kernel(mode, device):
    if mode == "sol":
        from .sol_runtime import sol_backend
        return sol_backend(device)[0]
    if mode in ("sage_fp16", "sage_fp8"):
        from .local_runtime import sage_core
        arch = fast_arch(device)
        if mode not in sage_modes(arch):
            raise ImportError(f"Unsupported device for {mode}")
        core = sage_core()
        # SageAttention 2.2 exports the SM120 FP8 kernel via _qattn_sm89.
        capability = "SM80_ENABLED" if mode == "sage_fp16" else "SM89_ENABLED"
        if not getattr(core, capability, False):
            raise ImportError(f"Missing compiled kernel for {mode}")
        if arch in ("sm120", "sm121"):
            return partial(core.sageattn_qk_int8_pv_fp8_cuda,
                           qk_quant_gran="per_warp", pv_accum_dtype="fp32+fp16")
        return (core.sageattn_qk_int8_pv_fp16_cuda if mode == "sage_fp16"
                else core.sageattn_qk_int8_pv_fp8_cuda)
    raise ValueError("Unknown attention mode")


def extra_bytes(mode, valid, group, device):
    """Peak temporary buffers for the current ABI, plus a margin for CUDA/allocator overhead."""
    if mode == "sol":
        from .sol_runtime import sol_backend
        plan = sol_backend(device)[1](group, valid + _SINK_ROWS, 1, token_aug=0)
        # Packed BF16 Q, K, V and output, FP32 key bias and its log2 copy.
        return (288 << 20) + group*(valid + _SINK_ROWS)*(4*128*2 + 8) + int(plan["total"])
    return (448 << 20) + 640*valid*group


class ClipAttention:
    """State belongs to one staged sampling request. Never patched into global Comfy attention."""
    def __init__(self, mode, grid, first_frame, steps):
        self.edge = None
        if mode in ("sage_fp8_sol", "sage_fp16_sol"):
            self.edge = ClipAttention(mode.removesuffix("_sol"), grid, first_frame, steps)
            mode = "sol"
        if mode not in ("sol", "sage_fp16", "sage_fp8"):
            raise ValueError("Unknown MAGI-2 attention mode")
        self.mode, self.grid, self.first_frame, self.steps = mode, grid, first_frame, steps
        self.step = self.used = self.dense = self.partial = 0
        self.disabled = False
        self.op = self.order = None
        self.tau = 0.8
        self.spatial = True
        self.group = 8
        self.estimates = {}
        self.check_first = False

    def begin_step(self):
        self.step += 1
        if self.edge is not None:
            self.edge.begin_step()

    def report(self):
        if self.edge is not None:
            self.edge.report()
        log.info("MAGI-2 attention %s | accelerated %d | native %d | partial %d | disabled %s",
                 self.mode, self.used, self.dense, self.partial, self.disabled)

    def _disable(self, reason):
        self.disabled = True
        log.warning("MAGI-2 %s disabled for this clip: %s. Fallback: %s.", self.mode, reason,
                    "SAGE for subsequent layers" if self.edge is not None else "native")

    def _ready(self, q, k, v, sinks, valid):
        if self.disabled:
            return False
        if self.mode == "sol" and (self.step <= 1 or self.step >= self.steps):
            return False
        if (q.ndim != 3 or q.shape[1:] != (64, 128) or not q.is_cuda or not q.is_contiguous()
                or q.dtype != torch.bfloat16 or sinks.shape != (64,) or sinks.device != q.device
                or k.shape != (len(q), 8, 128) or v.shape != k.shape or not 12288 <= valid <= len(q)
                or any(x.device != q.device or x.dtype != q.dtype for x in (k, v))
                or any(q.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
                       for x in (k, v, sinks))):
            self._disable("unsupported sequence, dtype or storage")
            return False
        if self.op is None:
            arch = fast_arch(q.device)
            if not arch:
                self._disable("unsupported CUDA device")
                return False
            self.check_first = arch.upper()
            self.op = kernel(self.mode, q.device)
            if self.mode == "sol":
                self.order, self.video = video_order(self.grid, self.first_frame, valid, q.device, self.spatial)
            log.info("MAGI-2 preparing %s for %d tokens, group %d", self.mode, valid, self.group)
        if self.mode == "sol" and (len(self.order) != valid or self.order.device != q.device):
            self._disable("changed layout")
            return False
        available = _cuda_headroom(q.device)
        while True:
            size = (valid, self.group)
            if size not in self.estimates:
                self.estimates[size] = extra_bytes(self.mode, *size, q.device)
            if available >= self.estimates[size]:
                return True
            if self.group <= 1:
                self._disable("insufficient VRAM margin")
                return False
            self.group //= 2
            log.info("MAGI-2 %s reducing attention batch to %d Q heads", self.mode, self.group)

    def _end_native(self, q, k, v, sinks, valid, start):
        # Completed heads already hold output. Never read them again as Q.
        if start == 0:
            self.dense += 1
            return attention_with_sinks(q, k, v, sinks, valid, reuse_query=True)
        self.partial += 1
        for a in range(start, 64, self.group):
            hs, ks = slice(a, a+self.group), slice(a//8, a//8+1)
            q[:, hs].copy_(attention_with_sinks(q[:, hs], k[:, ks], v[:, ks], sinks[hs], valid))
        q[valid:].zero_()
        return q

    @torch.inference_mode()
    def __call__(self, q, k, v, sinks, valid):
        if self.edge is not None and (self.disabled or self.step <= 1 or self.step >= self.steps):
            return self.edge(q, k, v, sinks, valid)
        start = 0
        try:
            if self._ready(q, k, v, sinks, valid):
                for start in range(0, 64, self.group):
                    hs, ks = slice(start, start+self.group), slice(start//8, start//8+1)
                    args = q[:valid, hs], k[:valid, ks], v[:valid, ks], sinks[hs]
                    if self.mode == "sol":
                        result = sol_group(self.op, *args, self.order, self.video, self.tau)
                    else:
                        result = sage_group(self.op, *args)
                    # Check the actual full-length group before overwriting any query.
                    # No second inference and no per-layer synchronization.
                    if self.check_first:
                        if (result.shape != args[0].shape or result.dtype != q.dtype
                                or result.device != q.device or not torch.isfinite(result).all().item()):
                            raise ValueError(f"{self.check_first} kernel returned invalid values or layout")
                        log.info("[WF-MAGI2] %s %s first group OK | tokens %d", self.check_first, self.mode, valid)
                        self.check_first = False
                    if self.mode == "sol":
                        q[:valid, hs].index_copy_(0, self.order, result)
                    else:
                        q[:valid, hs].copy_(result)
                    del result
                q[valid:].zero_()
                self.used += 1
                if self.used == 1:
                    log.info("MAGI-2 attention %s active from step %d", self.mode, self.step)
                return q
        except (ImportError, OSError, AttributeError, TypeError, ValueError, NotImplementedError,
                KeyError, AssertionError, torch.OutOfMemoryError) as exc:
            self._disable(f"{type(exc).__name__}: {str(exc)[:180]}")
        except _JIT_ERRORS as exc:
            self._disable(f"optional kernel compilation failed: {type(exc).__name__}: {str(exc)[:160]}")
        except RuntimeError as exc:
            # Invalid binaries are recoverable. Never swallow CUDA device faults.
            if not any(fragment in str(exc).lower() for fragment in (
                    "no kernel image", "invalid device function", "not compiled for",
                    "not compiled with", "no available kernel", "unsupported gpu architecture",
                    "not supported on this gpu", "no kernel found to launch", "unsupported architecture",
                    "not supported on this device", "requires sm_", "unsupported compute capability",
                    "ptxas fatal", "ptxas error", "compiled with an unsupported toolchain",
                    "unsupported ptx version", "unsupported .version")):
                raise
            self._disable(f"kernel unavailable: {str(exc)[:180]}")
        if self.edge is not None and self.disabled and start == 0:
            return self.edge(q, k, v, sinks, valid)
        return self._end_native(q, k, v, sinks, valid, start)
