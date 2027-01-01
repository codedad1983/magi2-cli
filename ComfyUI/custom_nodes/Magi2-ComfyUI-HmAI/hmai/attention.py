"""SageAttention 2++ for MAGI-2's grouped-query attention, which has one learned sink per head."""
import logging
import math

import torch

log = logging.getLogger(__name__)
_state = {}


def _sage():
    try:
        from sageattention.core import sageattn_qk_int8_pv_fp8_cuda
    except Exception as e:  # not installed, or built for another PyTorch
        log.warning("MAGI-2: SageAttention is not usable (%s). Using the slower stock attention.", e)
        return None
    return lambda q, k, v: sageattn_qk_int8_pv_fp8_cuda(q[None], k[None], v[None], tensor_layout="NHD", is_causal=False, qk_quant_gran="per_warp",
                                                        return_lse=True, smooth_k=True, pv_accum_dtype="fp32+fp16")


def _log_sum(q, k, lse, log2):
    """Natural log of each query's softmax sum, [rows, heads]. Some builds return log2 for mean-centered keys."""
    lse = lse[0].squeeze(-1) if lse[0].ndim == 3 else lse[0]
    lse = (lse if lse.shape == q.shape[:2] else lse.transpose(0, 1)).float()
    if not log2:
        return lse
    mean = k.float().mean(0).repeat_interleave(q.shape[1] // k.shape[1], 0)
    return lse * math.log(2.0) + torch.einsum("nhd,hd->nh", q.float(), mean) / math.sqrt(q.shape[2])


def _check(sage, dev):
    """Compare with exact attention on random data once, and find out which log this build returns."""
    g = torch.Generator(dev).manual_seed(0)
    q, k, v = (torch.randn(1024, n, 128, device=dev, generator=g).mul_(.5).add_(b).bfloat16() for n, b in ((64, 0), (8, .35), (8, 0)))
    kk, vv = (x.float().repeat_interleave(8, 1).transpose(0, 1) for x in (k, v))
    score = q.float().transpose(0, 1) @ kk.transpose(1, 2) / math.sqrt(128)
    exact, want = score.logsumexp(-1).transpose(0, 1), (score.softmax(-1) @ vv).transpose(0, 1)
    out, lse = sage(q, k, v)
    err = {b: float((_log_sum(q, k, lse, b) - exact).abs().mean()) for b in (False, True)}
    log2 = err[True] < err[False]
    cos = float(torch.nn.functional.cosine_similarity(out[0].float().flatten(), want.flatten(), 0))
    if err[log2] > .1 or cos < .99:
        raise RuntimeError(f"SageAttention check failed: log error {err[log2]:.3f}, cosine {cos:.4f}")
    return log2


def attend(stock):
    """attention(q, k, v, sinks, valid) that overwrites q. stock is the backend's own attention, used without SageAttention."""
    def f(q, k, v, sinks, valid, *, reuse_query=True):
        if "sage" not in _state:
            sage = _sage() if q.is_cuda else None
            if sage is not None:
                try:
                    _state["log2"] = _check(sage, q.device)
                except Exception as e:
                    log.warning("MAGI-2: %s. Using the slower stock attention.", e)
                    sage = None
            _state["sage"] = sage
        if _state["sage"] is None:
            return stock(q, k, v, sinks, valid, reuse_query=True)
        out, (q, k, v) = q, (x[:valid] for x in (q, k, v))
        values, lse = _state["sage"](q, k, v)
        mass = torch.sigmoid(_log_sum(q, k, lse, _state["log2"]) - sinks.float())
        torch.mul(values[0], mass[..., None], out=out[:valid])
        out[valid:].zero_()
        return out
    return f
