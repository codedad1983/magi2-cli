"""Small isolated ConvRot checks. No model files, user inputs or network access."""
import argparse
import json
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    # Embedded / isolated Python does not add the script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from backend import ada_fp8 as fast, grouped, weights
    from backend.magi2 import apply_rope
else:
    from .backend import ada_fp8 as fast, grouped, weights
    from .backend.magi2 import apply_rope


def _check(actual, reference, tolerance):
    # A single broken row (padding, wrong expert, wrong position) must not hide
    # behind a good average over an entire projection.
    ref = reference.float().flatten(1)
    diff = actual.float().flatten(1) - ref
    error = (diff.norm(dim=1) / ref.norm(dim=1).clamp_min(1.e-8)).amax().item()
    if not error <= tolerance:  # Also rejects NaN and infinity.
        raise ValueError(f"relative row error {error:.5g} exceeds {tolerance}")
    return error


def _weights(device, *shape):
    codes = torch.randint(-8, 8, shape, device=device, dtype=torch.int8)
    packed = (codes[..., ::2] & 15) | (codes[..., 1::2] << 4)
    scale = (0.5 + torch.rand(shape[:-1], device=device)) / (4.6 * shape[-1] ** 0.5)
    return (packed, scale), codes


def dense(device):
    # Cover 16-row padding, a zero row and a non-power-of-two hidden width.
    (packed, scale), codes = _weights(device, 512, 6144)
    fp8 = torch.empty_like(codes, dtype=torch.float8_e4m3fn)
    fast._expand_kernel[(packed.numel() // 1024,)](packed.view(torch.int16), fp8.view(torch.int32), 512)
    if not torch.equal(fp8.float(), codes.float()):
        raise ValueError("INT4 expansion mismatch")
    w = fast.Dense(fp8, scale, None, 0, len(fp8))
    x = torch.randn((17, 6144), device=device, dtype=torch.bfloat16)
    x[-1].zero_()
    ref = (x.float() @ codes.float().T) * scale
    y = fast._scaled_linear(x, w, None, False)
    err = _check(y, ref, 0.05)
    fast._scaled_linear(x, w, y, True)
    return max(err, _check(y, ref * 2, 0.05))


def _project(x, counts, codes, scale):
    return torch.cat([(chunk.float() @ w.float().T) * s
                      for chunk, w, s in zip(x.split(counts), codes, scale)])


def moe(device):
    # Two experts share output tokens. Exercise both tile sizes, uneven tails,
    # strided head input, per-256 scaling and repeated scatter destinations.
    gate, wg = _weights(device, 2, 4096, 512)
    down, wd = _weights(device, 2, 512, 2048)
    raw = torch.randn((71, 16, 512), device=device, dtype=torch.bfloat16)[:, 3]
    x = torch.empty(raw.shape, device=device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(len(x), device=device)
    fast._rotate_kernel[(len(x),)](raw, grouped._h16(device), x, scale, raw.stride(0),
                                   512, False, num_warps=1)
    rotated = x.float() * scale[:, None]
    error = _check(rotated, weights.rotate(raw), 0.05)
    for counts in [(29, 17), (67, 41)]:
        group = grouped.prepare_groups(counts)
        ids = torch.arange(group.rows, device=device) % max(counts)
        routes = torch.rand(group.rows, device=device) + 0.1
        pair = raw.new_empty((group.rows, 4096))
        fast._grouped_fp8(x, scale, gate, group, ids, routes, pair, False)
        ref = _project(rotated[ids], counts, wg, gate[1])
        error = max(error, _check(pair, ref, 0.01))
        values, steps = fast.swiglu7_rotate_fp8(pair)
        act = (values.float().reshape(group.rows, 8, 256) * steps[..., None]).flatten(1)
        ref = weights.rotate(grouped.swiglu7(pair, fast=False))
        error = max(error, _check(act, ref, 0.05))
        out = torch.zeros(raw.shape, device=device)
        fast._grouped_fp8(values, steps, down, group, ids, routes, out, True)
        projected = _project(act, counts, wd, down[1]).bfloat16()
        expected = torch.zeros_like(out).index_add_(0, ids, projected.float() * routes[:, None])
        error = max(error, _check(out, expected, 0.01))
    return error


def qk(device):
    n = 17
    raw = torch.randn((n, 10272), device=device, dtype=torch.bfloat16)[:, :10240]
    qw, kw = torch.randn(2, 128, device=device)
    q = raw.new_empty((n, 64, 128))
    k = raw.new_empty((n, 8, 128))
    v = torch.empty_like(k)
    error = 0.
    for width in (96, 128):
        angle = torch.randn(n, width // 2, device=device)
        rope = torch.cat((angle.sin(), angle.cos()), -1)
        for perm in (None, torch.randperm(n, device=device)):
            q.fill_(float("nan"))
            k.fill_(float("nan"))
            v.fill_(float("nan"))
            for start, end in [(0, 5), (5, n)]:
                fast._qk_kernel[(end - start, 9)](
                    raw[start:end], qw, kw, rope, perm, q, k, v, raw.stride(0), start,
                    1.e-6, 64, 8, 128, width, 8, perm is not None, num_warps=4)
            idx = slice(None) if perm is None else perm
            qr, kr, vr = raw.split((8192, 1024, 1024), -1)
            for part, weight, result in [(qr, qw, q), (kr, kw, k)]:
                src = part.float().view_as(result)
                norm = src * torch.rsqrt(src.square().mean(-1, keepdim=True) + 1.e-6)
                error = max(error, _check(result[idx], apply_rope(norm * weight, rope[idx]), 0.001))
            if not torch.equal(v[idx], vr.view_as(v)):
                raise ValueError("V permutation mismatch")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    device = torch.device("cuda", parser.parse_args().device)
    torch.cuda.set_device(device)
    arch = torch.cuda.get_device_capability(device)
    if arch not in ((8, 9), (12, 0)) or fast.triton is None or torch.version.hip:
        parser.error("Requires CUDA SM89 or SM120 and Triton")
    torch.cuda.manual_seed(42)
    passed, failed = {}, {}
    for name, fn in [("dense FP8", dense), ("MoE FP8", moe), ("QK-RoPE", qk)]:
        try:
            error = fn(device)
            torch.cuda.synchronize(device)
            passed[name] = round(error, 7)
        except Exception as exc:
            failed[name] = type(exc).__name__
            print(f"{name}: {str(exc)[:300]}", file=sys.stderr)
    print(json.dumps(dict(arch=arch, device=device.index, torch=str(torch.__version__),
                          triton=fast.triton.__version__, passed=passed, failed=failed)))


if __name__ == "__main__":
    main()
