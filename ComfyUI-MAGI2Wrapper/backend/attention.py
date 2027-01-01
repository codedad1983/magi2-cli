"""Grouped-query attention with MAGI-2's learned zero-value softmax sink.

No external FlashAttention or SageAttention build is required. When installed,
optional SageAttention 3 Blackwell FP4 (``sageattn3``) and SageAttention 2 FP8/FP16
(``sageattention``) accelerate long-sequence attention with exact LSE-based sink
correction and bounded KV-group chunking (safe at 720p 15s / 361k tokens on 32 GB
VRAM without materializing full 64-head KV copies).

Select the backend via ``MAGI2_ATTN_BACKEND``:
  - ``auto`` (default): SageAttention 3 FP4 on sm_120+ (if installed) ->
    SageAttention 2 FP8/FP16 (if installed) -> PyTorch cuDNN -> Flash ->
    Efficient -> Tiled. (In ``auto`` mode, SageAttention activates for
    sequences ``valid >= 256``.)
  - ``sage_fp4``: Prefer SageAttention 3 Blackwell FP4, falling back cleanly.
  - ``sage_fp8``: Prefer SageAttention 2 FP8/FP16, falling back cleanly.
  - ``cudnn`` / ``flash`` / ``efficient`` / ``tiled``: Pin PyTorch backend.
"""
from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

# Limit temporary storage for the fp32 sink correction and the portable logits.
# 32M elements = 64 MiB BF16 (~4096 query rows for 64x128), cutting full-sequence
# K/V HBM sweeps by 4x on 480p/720p while remaining safe on 8-12 GB consumer GPUs.
_FUSED_ELEMENTS = 32 * 1024**2
_QUERY_ROWS = 2048
_KEY_ROWS = 4096

# Cap per-KV-group SageAttention scratch to <= 256M elements (~512 MiB BF16 output):
#   - 480p 5s (27k tokens): all 8 KV groups in 1 shot (~428 MiB)
#   - 720p 5s (116k tokens): 2 KV groups/chunk (~450 MiB)
#   - 720p 15s (361k tokens): 1 KV group/chunk (~705 MiB, <= 1.35 GiB peak -> 32 GB safe!)
_SAGE_MAX_ELEMENTS = 256 * 1024**2
_SAGE_AUTO_MIN_VALID = 256

_sage_lib = None
_sage_lib_checked = False
_sage3_lib = None
_sage3_lib_checked = False


def _get_sage3_lib():
    global _sage3_lib, _sage3_lib_checked
    if not _sage3_lib_checked:
        _sage3_lib_checked = True
        try:
            import sageattn3.api as s3
            _sage3_lib = s3
        except Exception:
            _sage3_lib = None
    return _sage3_lib


def _get_sage_lib():
    global _sage_lib, _sage_lib_checked
    if not _sage_lib_checked:
        _sage_lib_checked = True
        try:
            import sageattention
            _sage_lib = sageattention
        except Exception:
            _sage_lib = None
    return _sage_lib


if triton is not None:
    @triton.jit
    def _apply_sink_lse_nhd_kernel(
        Val_ptr,     # [S, H_chunk, D] bf16/fp16 (contiguous)
        Lse_ptr,     # [H_chunk, S_lse] fp32 (contiguous)
        Sink_ptr,    # [H_chunk] fp32
        Out_ptr,     # [S, H_total, D] bf16/fp16 (slice at head offset h0)
        S,
        S_lse,
        stride_os,   # Out_ptr.stride(0) in elements
        H_chunk: tl.constexpr,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """Fused MAGI-2 sink scaling: out[s, h0+h, :] = val[s, h, :] * sigmoid(lse[h, s] - sink[h])."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, D)
        mask_s = offs_s < S
        lse = tl.load(Lse_ptr + pid_h * S_lse + offs_s, mask=mask_s, other=0.0).to(tl.float32)
        sink = tl.load(Sink_ptr + pid_h).to(tl.float32)
        mass = tl.sigmoid(lse - sink)
        in_ptrs = (offs_s[:, None] * H_chunk + pid_h) * D + offs_d[None, :]
        v = tl.load(Val_ptr + in_ptrs, mask=mask_s[:, None], other=0.0).to(tl.float32)
        out_ptrs = offs_s[:, None] * stride_os + pid_h * D + offs_d[None, :]
        tl.store(Out_ptr + out_ptrs, (v * mass[:, None]).to(Out_ptr.dtype.element_ty), mask=mask_s[:, None])

    @triton.jit
    def _apply_sink_lse_bhd_to_nhd_kernel(
        Val_ptr,     # [H_chunk, S_val, D] bf16/fp16 (contiguous)
        Lse_ptr,     # [H_chunk, S_lse] fp32 (contiguous)
        Shift_ptr,   # [H_chunk, S] fp32 (contiguous) = (q @ k_mean) / sqrt(D)
        Sink_ptr,    # [H_chunk] fp32
        Out_ptr,     # [S, H_total, D] bf16/fp16 (slice at head offset h0)
        S,
        S_val,
        S_lse,
        stride_os,   # Out_ptr.stride(0) in elements
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """Fused sink scaling + [H_chunk, S, D] -> [S, H_total, D] transpose for Blackwell FP4 SageAttention 3."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, D)
        mask_s = offs_s < S
        lse = tl.load(Lse_ptr + pid_h * S_lse + offs_s, mask=mask_s, other=0.0).to(tl.float32)
        shift = tl.load(Shift_ptr + pid_h * S + offs_s, mask=mask_s, other=0.0).to(tl.float32)
        sink = tl.load(Sink_ptr + pid_h).to(tl.float32)
        mass = tl.sigmoid(lse + shift - sink)
        in_ptrs = (pid_h * S_val + offs_s[:, None]) * D + offs_d[None, :]
        v = tl.load(Val_ptr + in_ptrs, mask=mask_s[:, None], other=0.0).to(tl.float32)
        out_ptrs = offs_s[:, None] * stride_os + pid_h * D + offs_d[None, :]
        tl.store(Out_ptr + out_ptrs, (v * mass[:, None]).to(Out_ptr.dtype.element_ty), mask=mask_s[:, None])


def _apply_sink_nhd(val0, lse0, sinks_h, dst_slice):
    """Apply exact ``sigmoid(lse - sink)`` scaling from ``[S, H_c, D]`` into ``dst_slice [S, H_c, D]``."""
    valid, h_c, dim = val0.shape
    if (
        triton is not None
        and val0.is_cuda
        and val0.is_contiguous()
        and lse0.is_contiguous()
        and dst_slice.stride(1) == dim
        and dst_slice.stride(2) == 1
        and dim in (64, 128, 256)
    ):
        block_s = 64
        with torch.cuda.device(val0.device):
            _apply_sink_lse_nhd_kernel[((valid + block_s - 1) // block_s, h_c)](
                val0, lse0, sinks_h.contiguous(), dst_slice,
                valid, lse0.shape[1], dst_slice.stride(0),
                H_chunk=h_c, D=dim, BLOCK_S=block_s, num_warps=4,
            )
        return
    step = max(1, _FUSED_ELEMENTS // max(1, h_c * dim))
    for s0 in range(0, valid, step):
        s1 = min(valid, s0 + step)
        norm = lse0[:, s0:s1].transpose(0, 1).float()
        mass = torch.sigmoid(norm - sinks_h[None, :])
        torch.mul(val0[s0:s1], mass[..., None], out=dst_slice[s0:s1])


def _apply_sink_bhd_to_nhd(val0, lse0, shift, sinks_h, dst_slice):
    """Apply exact ``sigmoid(lse + shift - sink)`` scaling from ``[H_c, S_val, D]`` into ``dst_slice [S, H_c, D]``."""
    h_c, s_val, dim = val0.shape
    valid = dst_slice.shape[0]
    if (
        triton is not None
        and val0.is_cuda
        and val0.is_contiguous()
        and lse0.is_contiguous()
        and shift.is_contiguous()
        and dst_slice.stride(1) == dim
        and dst_slice.stride(2) == 1
        and dim in (64, 128)
    ):
        block_s = 64
        with torch.cuda.device(val0.device):
            _apply_sink_lse_bhd_to_nhd_kernel[((valid + block_s - 1) // block_s, h_c)](
                val0, lse0, shift, sinks_h.contiguous(), dst_slice,
                valid, s_val, lse0.shape[1], dst_slice.stride(0),
                D=dim, BLOCK_S=block_s, num_warps=4,
            )
        return
    step = max(1, _FUSED_ELEMENTS // max(1, h_c * dim))
    for s0 in range(0, valid, step):
        s1 = min(valid, s0 + step)
        lse_true = lse0[:, s0:s1].float() + shift[:, s0:s1]
        mass = torch.sigmoid(lse_true - sinks_h[:, None])
        dst_slice[s0:s1].copy_((val0[:, s0:s1, :].float() * mass[:, :, None]).transpose(0, 1).to(dst_slice.dtype))


def _device_capability(device):
    return torch.cuda.get_device_capability(device)


def _sage_fp4(q, k, v, sinks, dst):
    """Blackwell sm_120+ native FP4 SageAttention 3 with exact MAGI-2 softmax sink via natural-log LSE.

    Uses ``per_block_mean=False`` (O(S) ``delta_s`` instead of O(S^2)), GQA-first FP4 quantization
    of K/V, and bounded KV-group chunking so 720p 15s (361k tokens) stays <= 1.35 GiB extra VRAM.
    """
    s3 = _get_sage3_lib()
    if s3 is None or not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16):
        return False
    major, _ = _device_capability(q.device)
    if major < 12:
        return False
    valid, heads, dim = q.shape
    groups = k.shape[1]
    if dim >= 256 or dim not in (64, 128) or heads % groups != 0:
        return False
    per_kv = heads // groups
    g_chunk = max(1, min(groups, _SAGE_MAX_ELEMENTS // max(1, valid * per_kv * dim)))
    pad = (128 - valid % 128) % 128
    is_bf16 = q.dtype == torch.bfloat16

    for g0 in range(0, groups, g_chunk):
        g1 = min(groups, g0 + g_chunk)
        g_n = g1 - g0
        h0, h1 = g0 * per_kv, g1 * per_kv
        h_n = h1 - h0
        kv_slice = slice(g0, g1)
        h_slice = slice(h0, h1)
        try:
            # 1. Smooth K and compute exact sink shift (q_orig @ k_mean) / sqrt(D) before centering Q.
            kb = k[:, kv_slice].transpose(0, 1).unsqueeze(0).contiguous()  # [1, g_n, valid, D]
            k_mean = kb.mean(dim=-2, keepdim=True)                         # [1, g_n, 1, D]
            km_exp = k_mean[0, :, 0, :].repeat_interleave(per_kv, dim=0).float()  # [h_n, D]
            shift = torch.einsum("shd,hd->hs", q[:, h_slice].float(), km_exp).mul_(dim ** -0.5).contiguous()

            kb.sub_(k_mean)
            kb_p = F.pad(kb, (0, 0, 0, pad), value=0).contiguous() if pad else kb
            del kb

            # 2. Pad + center Q in place and compute O(S) delta_s = qm @ k_smooth^T.
            qb = q[:, h_slice].transpose(0, 1).unsqueeze(0)
            qb_p = F.pad(qb, (0, 0, 0, pad), value=0).contiguous() if pad else qb.contiguous()
            qm = qb_p.mean(dim=-2, keepdim=True)  # [1, h_n, 1, D]
            qb_p.sub_(qm)
            qm_g = qm.view(1, g_n, per_kv, dim)
            delta_s = torch.matmul(qm_g, kb_p.transpose(-2, -1)).to(torch.float32).reshape(
                1, h_n, 1, kb_p.shape[2]
            ).contiguous()
            del qm, qm_g

            # 3. Quantize Q, then GQA-first quantize K and V (never expanding full BF16 KV).
            q_fp4, q_sf = s3.scale_and_quant_fp4(qb_p)
            del qb_p

            k_fp4_kv, k_sf_kv = s3.scale_and_quant_fp4_permute(kb_p)
            del kb_p
            k_fp4 = k_fp4_kv.repeat_interleave(per_kv, dim=1).contiguous()
            k_sf = k_sf_kv.repeat_interleave(per_kv, dim=1).contiguous()
            del k_fp4_kv, k_sf_kv

            vb = v[:, kv_slice].transpose(0, 1).unsqueeze(0)
            vb_p = F.pad(vb, (0, 0, 0, pad), value=0).contiguous() if pad else vb.contiguous()
            v_fp4_kv, v_sf_kv = s3.scale_and_quant_fp4_transpose(vb_p)
            del vb_p
            v_fp4 = v_fp4_kv.repeat_interleave(per_kv, dim=1).contiguous()
            v_sf = v_sf_kv.repeat_interleave(per_kv, dim=1).contiguous()
            del v_fp4_kv, v_sf_kv

            res = s3.blockscaled_fp4_attn(
                (q_fp4, q_sf), (k_fp4, k_sf), (v_fp4, v_sf),
                delta_s, valid, is_causal=False, per_block_mean=False, is_bf16=is_bf16,
            )
            if not isinstance(res, tuple) or len(res) < 2 or res[1] is None:
                res = s3.blockscaled_fp4_attn(
                    (q_fp4, q_sf), (k_fp4, k_sf), (v_fp4, v_sf),
                    delta_s, valid, is_causal=False, per_block_mean=False, is_bf16=is_bf16,
                    return_lse=True,
                )
            del q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, delta_s
            if not isinstance(res, tuple) or len(res) < 2 or res[1] is None:
                if g0 == 0:
                    return False
                raise RuntimeError("sageattn3 did not return LSE required for MAGI-2 softmax sinks")
            o_fp4, lse = res[0], res[1]
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            if g0 == 0:
                log.warning("MAGI-2 sageattn3 FP4 call failed (%s), falling back", exc)
                return False
            raise

        # SageAttention 3 returns natural-log LSE on k_smooth; adding `shift` restores exact LSE.
        _apply_sink_bhd_to_nhd(o_fp4[0], lse[0], shift, sinks[h_slice], dst[:, h_slice])
        del o_fp4, lse, shift
    return True


def _sage_fp8(q, k, v, sinks, dst):
    """SageAttention 2 (v2.1+) FP8/FP16 CUDA kernel with exact MAGI-2 softmax sink via natural-log LSE.

    Chunks along KV head groups (and query rows for very long sequences) so full 64-head KV
    copies are never materialized and 720p 15s (361k tokens) stays well inside 32 GB VRAM.
    """
    lib = _get_sage_lib()
    if lib is None or not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16):
        return False
    valid, heads, dim = q.shape
    groups = k.shape[1]
    if dim not in (64, 128) or heads % groups != 0:
        return False

    major, minor = _device_capability(q.device)
    arch = major * 10 + minor
    use_fp8 = arch >= 89 and hasattr(lib, "sageattn_qk_int8_pv_fp8_cuda")
    use_fp16 = hasattr(lib, "sageattn_qk_int8_pv_fp16_cuda")
    if not (use_fp8 or use_fp16):
        return False

    per_kv = heads // groups
    g_chunk = max(1, min(groups, _SAGE_MAX_ELEMENTS // max(1, valid * per_kv * dim)))
    sm_scale = dim ** -0.5
    check_fp32 = os.environ.get("MAGI2_SAGE_CHECK_FP32", "0") == "1"
    # On sm_89/sm_90 (< sm_120), FP8 MMA raw "fp32" accumulation has only 22 valid bits (FP22)
    # and drifts on long sequences; "fp32+fp32" flushes periodically into a true FP32 buffer.
    # On sm_120+ (Blackwell), FP8 MMA hardware accumulation is exact FP32.
    fp32_accum = "fp32" if (major, minor) >= (12, 0) else "fp32+fp32"

    for g0 in range(0, groups, g_chunk):
        g1 = min(groups, g0 + g_chunk)
        h0, h1 = g0 * per_kv, g1 * per_kv
        h_n = h1 - h0
        kv_slice = slice(g0, g1)
        h_slice = slice(h0, h1)
        q_chunk = max(1024, _SAGE_MAX_ELEMENTS // max(1, h_n * dim))
        kg = k[:, kv_slice].unsqueeze(0).contiguous()
        vg = v[:, kv_slice].unsqueeze(0).contiguous()
        for q0 in range(0, valid, q_chunk):
            q1 = min(valid, q0 + q_chunk)
            qg = q[q0:q1, h_slice].unsqueeze(0).contiguous()
            try:
                if use_fp8:
                    # On 720p+ (>250k tokens), FP16 inner P@V accum can overflow; use fp32_accum directly.
                    pv_accum = fp32_accum if valid > 250_000 else "fp32+fp16"
                    values, lse = lib.sageattn_qk_int8_pv_fp8_cuda(
                        qg, kg, vg,
                        tensor_layout="NHD",
                        is_causal=False,
                        qk_quant_gran="per_thread",
                        sm_scale=sm_scale,
                        pv_accum_dtype=pv_accum,
                        smooth_k=True,
                        return_lse=True,
                    )
                    if pv_accum != fp32_accum or check_fp32:
                        if not (torch.isfinite(values).all() and torch.isfinite(lse).all()):
                            del values, lse
                            if pv_accum != fp32_accum:
                                log.warning(
                                    "MAGI-2 sage_fp8 (%s) produced nonfinite output (valid=%d); retrying with %s",
                                    pv_accum, valid, fp32_accum,
                                )
                                values, lse = lib.sageattn_qk_int8_pv_fp8_cuda(
                                    qg, kg, vg,
                                    tensor_layout="NHD",
                                    is_causal=False,
                                    qk_quant_gran="per_thread",
                                    sm_scale=sm_scale,
                                    pv_accum_dtype=fp32_accum,
                                    smooth_k=True,
                                    return_lse=True,
                                )
                            if pv_accum == fp32_accum or not (torch.isfinite(values).all() and torch.isfinite(lse).all()):
                                del qg, kg, vg
                                if g0 == 0 and q0 == 0:
                                    return False
                                raise RuntimeError(f"sage_fp8 ({fp32_accum}) produced nonfinite output")
                else:
                    values, lse = lib.sageattn_qk_int8_pv_fp16_cuda(
                        qg, kg, vg,
                        tensor_layout="NHD",
                        is_causal=False,
                        qk_quant_gran="per_thread",
                        sm_scale=sm_scale,
                        pv_accum_dtype="fp16+fp32",
                        smooth_k=True,
                        smooth_v=False,
                        return_lse=True,
                    )
            except torch.OutOfMemoryError:
                raise
            except Exception as exc:
                if g0 == 0 and q0 == 0:
                    log.warning("MAGI-2 sageattention2 CUDA call failed (%s), falling back", exc)
                    return False
                raise
            del qg
            # SageAttention 2.1+ returns natural-log LSE with smooth_k shift already folded in.
            _apply_sink_nhd(values[0], lse[0], sinks[h_slice], dst[q0:q1, h_slice])
            del values, lse
        del kg, vg
    return True


def _fused(q, k, v, sinks, dst, op, *, grouped, efficient=False, cudnn=False):
    """Use the log normalizer returned by PyTorch to add the sink exactly."""
    rows, heads, dim = q.shape
    groups = k.shape[1]
    per_kv = heads // groups
    span = heads if grouped else per_kv
    chunk = max(1, _FUSED_ELEMENTS // (span * dim))
    for h in range(0, heads, span):
        h_slice = slice(h, h + span)
        kv_slice = slice(h // per_kv, (h + span) // per_kv)
        key = k[:, kv_slice].transpose(0, 1).unsqueeze(0)
        val = v[:, kv_slice].transpose(0, 1).unsqueeze(0)
        if not grouped:
            # One KV head shared by a group of query heads. Never materialize
            # copies of the full key and value sequences for each query head.
            key = key.expand(1, span, -1, -1)
            val = val.expand(1, span, -1, -1)
        for start in range(0, rows, chunk):
            sl = slice(start, start + chunk)
            query = q[sl, h_slice].transpose(0, 1).unsqueeze(0)
            if cudnn:
                args = (None, True, 0.0, False, False)
            elif efficient:
                args = (None, True)
            else:
                args = ()
            try:
                values, lse = op(query, key, val, *args)[:2]
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, TypeError):
                # Some builds export the operator but lack a kernel for
                # this device, head dimension or dtype.
                if not h and not start:
                    return False
                # Already processed queries may now hold the output. If a
                # tail shape is unsupported, only retry the unread rows.
                with torch.autocast(device_type=q.device.type, enabled=False):
                    _tiled(q[start:, h_slice], k[:, kv_slice], v[:, kv_slice],
                           sinks[h_slice], dst[start:, h_slice])
                break
            # The efficient CUDA kernel pads the row dimension of its LSE;
            # cuDNN may return a trailing singleton axis [B, H, Q, 1].
            norm = lse[0, :, :query.shape[2]]
            if norm.ndim == 3:
                norm = norm.squeeze(-1)
            norm = norm.transpose(0, 1)
            mass = torch.sigmoid(norm.float() - sinks[h_slice])
            # FP32 mass promotes the multiply. Cast straight into the
            # destination instead of materializing an FP32 copy of values.
            torch.mul(values[0].transpose(0, 1), mass[..., None], out=dst[sl, h_slice])
            del values, lse, norm, mass
    return True


def _tiled(q, k, v, sinks, dst):
    """Exact online softmax in bounded FP32 tiles, including the sink at initialization."""
    rows, heads, dim = q.shape
    per_kv = heads // k.shape[1]
    step = max(1, _QUERY_ROWS // per_kv)
    for group in range(k.shape[1]):
        h = slice(group * per_kv, (group + 1) * per_kv)
        for start in range(0, rows, step):
            sl = slice(start, start + step)
            query = q[sl, h].reshape(-1, dim).float()
            peak = sinks[h].expand(q[sl].shape[0], -1).reshape(-1, 1)
            mass = torch.ones_like(peak)
            acc = torch.zeros_like(query)
            for offset in range(0, k.shape[0], _KEY_ROWS):
                ks = slice(offset, offset + _KEY_ROWS)
                scores = torch.mm(query, k[ks, group].float().t()).mul_(dim**-0.5)
                new_peak = torch.maximum(peak, scores.amax(-1, keepdim=True))
                factor = torch.where(peak == new_peak, 1., (peak - new_peak).exp())
                scores.sub_(new_peak).exp_()
                acc.mul_(factor).addmm_(scores, v[ks, group].float())
                mass.mul_(factor).add_(scores.sum(-1, keepdim=True))
                peak = new_peak
                del scores
            dst[sl, h].copy_(acc.div_(mass).reshape(-1, per_kv, dim))


def _attn_backend_mode():
    raw = os.environ.get("MAGI2_ATTN_BACKEND", "auto").strip().lower()
    aliases = {
        "": "auto",
        "auto": "auto",
        "sage_fp4": "sage_fp4",
        "sage3": "sage_fp4",
        "sage_cuda_fp4": "sage_fp4",
        "sage_fp8": "sage_fp8",
        "sage2": "sage_fp8",
        "sage_cuda_fp8": "sage_fp8",
        "sage_cuda": "sage_fp8",
        "cudnn": "cudnn",
        "flash": "flash",
        "fa2": "flash",
        "efficient": "efficient",
        "tiled": "tiled",
    }
    if raw not in aliases:
        raise ValueError(
            f"Unknown MAGI2_ATTN_BACKEND={raw!r}; expected one of "
            "'auto', 'sage_fp4', 'sage_fp8', 'cudnn', 'flash', 'efficient', 'tiled'"
        )
    return aliases[raw]


@torch.no_grad()
def attention_with_sinks(q, k, v, sinks, valid, *, reuse_query=False):
    """Attend over the valid prefix, optionally consuming a private query buffer.

    Each output row needs only its own query and the shared keys and values.
    The streaming path owns a contiguous Q allocation and can overwrite it
    once per tile. Preserve non-contiguous views and shared QKV storage.
    """
    rows, heads, dim = q.shape
    if (not heads or not dim or k.shape != v.shape or k.ndim != 3 or k.shape[0] != rows or k.shape[2] != dim
            or not k.shape[1] or heads % k.shape[1] or sinks.shape != (heads,)
            or not 0 <= valid <= rows):
        raise ValueError("Invalid grouped-query attention shapes or valid length")
    if reuse_query and q.is_contiguous() and all(
            q.untyped_storage().data_ptr() != other.untyped_storage().data_ptr()
            for other in (k, v, sinks)):
        out = q
    else:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    out[valid:].zero_()
    if not valid:
        return out
    q, k, v, sinks = q[:valid], k[:valid], v[:valid], sinks.float()

    mode = _attn_backend_mode()
    if mode == "tiled":
        with torch.autocast(device_type=q.device.type, enabled=False):
            _tiled(q, k, v, sinks, out[:valid])
        return out

    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and dim in (64, 128):
        if mode == "sage_fp4":
            if _sage_fp4(q, k, v, sinks, out[:valid]):
                return out
            if _sage_fp8(q, k, v, sinks, out[:valid]):
                return out
        elif mode == "sage_fp8":
            if _sage_fp8(q, k, v, sinks, out[:valid]):
                return out
        elif mode == "auto" and valid >= _SAGE_AUTO_MIN_VALID:
            if _sage_fp4(q, k, v, sinks, out[:valid]):
                return out
            if _sage_fp8(q, k, v, sinks, out[:valid]):
                return out

    options = []
    if q.is_cuda and dim % 8 == 0 and dim <= 256:
        if q.dtype in (torch.float16, torch.bfloat16):
            if mode not in ("flash", "efficient"):
                options.append(("_scaled_dot_product_cudnn_attention", True, False, True))
            if mode != "efficient":
                options.append(("_scaled_dot_product_flash_attention", True, False, False))
        options.append(("_scaled_dot_product_efficient_attention", False, True, False))
    elif q.device.type == "cpu":
        options.append(("_scaled_dot_product_flash_attention_for_cpu", False, False, False))
    for name, grouped, efficient, cudnn in options:
        op = getattr(torch.ops.aten, name, None)
        if op is not None and _fused(q, k, v, sinks, out[:valid], op,
                                     grouped=grouped, efficient=efficient, cudnn=cudnn):
            return out
    with torch.autocast(device_type=q.device.type, enabled=False):
        _tiled(q, k, v, sinks, out[:valid])
    return out
