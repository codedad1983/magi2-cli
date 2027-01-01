"""Decode a slice of a MAGI-2 moe_binary1_rot256_g16 bank in the rotated basis.

Select the same set of expert rows in all three tensors. The output is BF16.
The grouped Hadamard rotation on the activation side remains the caller's job.
Do not expand all 4096 experts at once. A 256-expert head is sufficient.
"""
import torch


def _check(q, sr, sc):
    k = q.shape[-1] * 8
    if (q.dtype not in (torch.int8, torch.uint8) or sr.dtype != torch.uint8
            or sc.dtype != torch.float32 or sr.shape != (*q.shape[:-1], k // 16)
            or sc.shape != q.shape[:-1] or k not in (512, 2048)
            or q.device != sr.device or q.device != sc.device):
        raise ValueError("Expected packed signs, uint8 group magnitudes and FP32 row scales")
    return k


def reference(q, sr, sc):
    """Eager PyTorch reference for small slices on CPU or GPU."""
    k = _check(q, sr, sc)
    bits = torch.arange(8, device=q.device, dtype=torch.int32)
    sign = ((q.contiguous().view(torch.uint8).int().unsqueeze(-1) >> bits) & 1) * 2 - 1
    amp = sr.float() * sc.unsqueeze(-1)
    return (sign.reshape(*amp.shape, 16) * amp.unsqueeze(-1)).reshape(*sc.shape, k).bfloat16()


try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _binary(Q, Group, Row, Out, K: tl.constexpr, WIDTH: tl.constexpr):
        pid = tl.program_id(0)
        row = (pid // (K // WIDTH)).to(tl.int64)
        col = (pid % (K // WIDTH)) * WIDTH + tl.arange(0, WIDTH)
        byte = tl.load(Q + row * (K // 8) + col // 8).to(tl.uint32)
        positive = ((byte >> (col & 7)) & 1) != 0
        scale = tl.load(Row + row)
        value = tl.load(Group + row * (K // 16) + col // 16).to(tl.float32) * scale
        tl.store(Out + row * K + col, tl.where(positive, value, -value).to(tl.bfloat16))


def decode(q, sr, sc):
    """Triton GPU decoder. Inputs are weight, weight_s_rel and weight_s_channel."""
    k = _check(q, sr, sc)
    if triton is None or not q.is_cuda:
        raise RuntimeError("The fast decoder needs Triton on CUDA. Use reference for CPU slices.")
    out = torch.empty((*sc.shape, k), device=q.device, dtype=torch.bfloat16)
    width = min(k, 1024)
    if out.numel():
        with torch.cuda.device(q.device):
            _binary[(out.numel() // width,)](q.contiguous().view(torch.uint8),
                sr.contiguous(), sc.contiguous(), out, K=k, WIDTH=width, num_warps=4)
    return out
