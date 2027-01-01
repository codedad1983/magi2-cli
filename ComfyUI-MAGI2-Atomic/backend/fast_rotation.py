"""Four radix-4 stages of MAGI-2's specific signed, normalized Hadamard matrix."""
import torch
import triton
import triton.language as tl


@triton.jit
def _h256(X, Out, GROUPS: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * (GROUPS * 256) + tl.arange(0, GROUPS * 256)
    x = tl.load(X + idx).to(tl.float32)
    for _ in tl.static_range(4):
        # The fourth digit is the current radix. Rotate it to the front for the next stage.
        ac, bd = tl.split(tl.reshape(x, (GROUPS, 64, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        ab, cd = a+b, c+d
        u, v = a-b, c-d
        y = tl.join(tl.join(ab+v, cd+u), tl.join(ab-v, cd-u))
        x = tl.reshape(tl.permute(y, (0, 2, 3, 1)), (GROUPS * 256,))
    tl.store(Out + idx, (x * 0.0625).to(tl.bfloat16))


def rotate(x, size=256):
    if size != 256 or x.dtype != torch.bfloat16 or not x.is_cuda or x.shape[-1] % size:
        raise ValueError('This rotation requires CUDA BF16 and groups of 256')
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel() // 256
    if n:
        groups = 4 if n%4 == 0 else (2 if n%2 == 0 else 1)
        with torch.cuda.device(x.device):
            _h256[(n//groups,)](x, out, GROUPS=groups, num_warps=4)
    return out
