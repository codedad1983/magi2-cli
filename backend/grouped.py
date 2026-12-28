"""Grouped expert projections for single-device inference.

Inputs are already sorted by expert. The CUDA path uses a small table of row
tiles, so a busy expert never pads unrelated experts to its token count.
"""
import logging
from operator import index

import torch

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_failed_devices = set()

if triton is not None:
    @triton.jit
    def _grouped_kernel(X, W, Y, Tiles,
                        N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // (N // BN)
        col = pid % (N // BN) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = W + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            a = tl.load(X + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0.0)
            b = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(Y + row[:, None] * N + col[None, :], acc, mask=row[:, None] < end)


def _fast(x, w, counts):
    _, n, k = w.shape
    bm, bn, bk = (32 if x.shape[0] <= len(counts) * 32 else 64), 128, 64
    tiles, offset = [], 0
    for i, count in enumerate(counts):
        end = offset + count
        tiles.extend((start, end, i) for start in range(offset, end, bm))
        offset = end
    # Preparing on the host avoids waiting for a GPU-side prefix sum.
    with torch.cuda.device(x.device):
        tab = torch.tensor(tiles, dtype=torch.int32, device="cpu", pin_memory=True)
        tab = tab.to(x.device, non_blocking=True)
        out = x.new_empty((x.shape[0], n))
        _grouped_kernel[(len(tiles) * (n // bn),)](
            x, w, out, tab, n, k, bm, bn, bk, num_warps=4, num_stages=3)
    return out


def _portable(x, w, counts):
    # Avoid a second output-sized allocation for cat().
    out = x.new_empty((x.shape[0], w.shape[1]))
    start = 0
    for i, count in enumerate(counts):
        if count:
            end = start + count
            torch.mm(x[start:end], w[i].T, out=out[start:end])
            start = end
    return out


def grouped_mm(x, w, counts, *, fast=True):
    """Apply [E,N,K] expert weights to consecutive groups of [M,K] tokens.

    counts is a CPU sequence of E row counts, including zeros. Fast mode
    accelerates aligned BF16 inference on supported CUDA cards. Other devices
    use one PyTorch matmul per nonempty expert.
    """
    if x.ndim != 2 or w.ndim != 3 or x.shape[1] != w.shape[2]:
        raise ValueError(f"Expected x[M,K] and w[E,N,K], got {x.shape} and {w.shape}")
    if x.device != w.device or x.dtype != w.dtype:
        raise ValueError("Inputs and weights must share a dtype and device")
    counts = tuple(index(n) for n in counts)
    if len(counts) != w.shape[0] or any(n < 0 for n in counts) or sum(counts) != x.shape[0]:
        raise ValueError("Expected one nonnegative count per expert summing to the number of input rows")
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad) and counts:
        return torch.cat([torch.nn.functional.linear(a, b) for a, b in zip(x.split(counts), w)])
    _, n, k = w.shape
    if (fast and triton is not None and x.is_cuda and x.device not in _failed_devices
            and x.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
            and x.numel() and n and n % 128 == 0 and k % 64 == 0
            and max(x.numel(), w.numel(), x.shape[0] * n) < 2**31
            and torch.cuda.get_device_capability(x.device)[0] >= 8):
        try:
            return _fast(x, w, counts)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_devices.add(x.device)
            log.warning("MAGI-2 Triton expert projection unavailable on %s, using PyTorch: %s", x.device, exc)
    return _portable(x, w, counts)
