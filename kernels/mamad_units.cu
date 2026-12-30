// Choosing the single keys with uneven tiles cut into units, for RTX 50: the kernels units and keysu1 at the end. The same lists as keysb1 in mamad_pick.cu, whose helpers stand before them.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

// ============================================================================
// K4 v7 (Production): Blackwell SM120a (RTX 5090 170 SMs / RTX PRO 6000 188 SMs)
// ZERO-SPILL Watt-Optimal Hardware-TMA Persistent Native 8:1 GQA Attention
//
// Highlights:
//  - 8-Warp (256-thread, 1 CTA/SM, 255 regs/thread) -> exact 2 warps/sub-partition,
//    ZERO register spills (`0 bytes stack/spill`), zero __syncthreads() in loop.
//  - Native 8:1 GQA shared-KV reuse: all 8 warps = all 8 Q heads of `h_kv`,
//    sharing every TMA 2D SWIZZLE_128B K & V tile in SMEM (8x less K/V VRAM/BW).
//  - Fused-AB 4x-MMA-per-LDSM (`i8fp8` & `i8f16`):
//    Each `ldmatrix_x4` on K or V feeds BOTH Slice A & Slice B (4 MMAs/LDSM!),
//    cutting SMEM reads & dynamic power by 50% (raises SM boost clock under 575W TDP!).
//  - Exact `sh -> m` fold (`l > 32 -> m += 1, l *= 0.5, O *= 0.5`): eliminates 4
//    live float registers & 4 FADDs per tile with bit-exact softmax/sink/LSE math!
//  - Reusable K5 block-list sparse interface (`tile_indices`, `tile_counts`) +
//    exact MAGI-2 `sinks[Hq]` + Smooth-KV (`k_mean`, `v_mean`) + optional `LSE`.
// ============================================================================

static constexpr float LOG2E       = 1.44269504088896340736f;
static constexpr float LN2         = 0.69314718055994530942f;
static constexpr float P_FP8_SCALE = 64.0f;
static constexpr float P_FP8_LOG2  = 6.0f;
static constexpr float V_FP8_MAX   = 4.0f;

__device__ __forceinline__ uint32_t smem_u32addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_cnt) {
    uint32_t addr = smem_u32addr(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_cnt));
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
    uint32_t addr = smem_u32addr(mbar);
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = smem_u32addr(mbar);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = smem_u32addr(mbar);
    asm volatile(
        "{\n.reg .pred p;\n"
        "W_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n"
        "@!p bra W_%=;\n}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1
) {
    uint32_t s_addr = smem_u32addr(smem_dst);
    uint32_t m_addr = smem_u32addr(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(s_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(m_addr) : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t a = smem_u32addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t a = smem_u32addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_f16_m16n8k32(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_f16_m16n8k16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint16_t cvt_f32x2_e4m3x2(float a, float b) {
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(res) : "f"(b), "f"(a));
    return res;
}

__device__ __forceinline__ uint32_t pack_4xe4m3(float a, float b, float c, float d) {
    uint16_t lo = cvt_f32x2_e4m3x2(a, b);
    uint16_t hi = cvt_f32x2_e4m3x2(c, d);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint32_t pack_4xs8(float a, float b, float c, float d) {
    int ia = __float2int_rn(fminf(fmaxf(a, -127.0f), 127.0f));
    int ib = __float2int_rn(fminf(fmaxf(b, -127.0f), 127.0f));
    int ic = __float2int_rn(fminf(fmaxf(c, -127.0f), 127.0f));
    int id = __float2int_rn(fminf(fmaxf(d, -127.0f), 127.0f));
    return (uint32_t)(uint8_t)(int8_t)ia |
           ((uint32_t)(uint8_t)(int8_t)ib << 8) |
           ((uint32_t)(uint8_t)(int8_t)ic << 16) |
           ((uint32_t)(uint8_t)(int8_t)id << 24);
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
    uint32_t out;
    asm volatile("mul.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t f32_to_h2_u32(float x) {
    __half2 h2 = __float2half2_rn(x);
    return *reinterpret_cast<uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t f32x2_to_h2_u32(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h2);
}

__device__ __forceinline__ float warp_max_4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    return v;
}

__device__ __forceinline__ int32_t warp_imax_4(int32_t v) {
    v = max(v, __shfl_xor_sync(0xffffffff, v, 1));
    v = max(v, __shfl_xor_sync(0xffffffff, v, 2));
    return v;
}

__device__ __forceinline__ float warp_sum_4(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 1);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v;
}

__device__ __forceinline__ float warp_reduce_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

// ============================================================================
// 1. TMA-Native Coalesced Packing Kernels (zero-alloc fused V amax!)
// ============================================================================

template <int Q_TOK_BLK>





// ============================================================================
// 2. ZERO-SPILL CORE COMPUTE HELPERS (`sh` folded into `m` -> -4 regs & -4 FADDs!)
// ============================================================================

__device__ __forceinline__ void run_i8fp8_slice_ragged(
    const uint32_t Qr[4][4], uint32_t O_acc[16][2],
    float q_sc0, float q_sc1,
    float& m0, float& m1, float& l0, float& l1,
    const uint8_t* k_sm, const uint8_t* v_sm,
    float k_sc, bool is_ragged, int valid_cols,
    int tid4, int k_sub_row, int k_col_bit
) {
    int32_t S[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { S[j][0]=0; S[j][1]=0; S[j][2]=0; S[j][3]=0; }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(S[2*j2][0], S[2*j2][1], S[2*j2][2], S[2*j2][3],
                            Qr[kk][0], Qr[kk][1], Qr[kk][2], Qr[kk][3], kb0, kb1);
            mma_s8_m16n8k32(S[2*j2+1][0], S[2*j2+1][1], S[2*j2+1][2], S[2*j2+1][3],
                            Qr[kk][0], Qr[kk][1], Qr[kk][2], Qr[kk][3], kb2, kb3);
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    const float sc0 = q_sc0 * k_sc, sc1 = q_sc1 * k_sc;
    float rm0 = -1e20f, rm1 = -1e20f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c0 = j * 8 + 2 * tid4, c1 = c0 + 1;
        if (!is_ragged || c0 < valid_cols) { rm0 = fmaxf(rm0, (float)S[j][0] * sc0); rm1 = fmaxf(rm1, (float)S[j][2] * sc1); }
        if (!is_ragged || c1 < valid_cols) { rm0 = fmaxf(rm0, (float)S[j][1] * sc0); rm1 = fmaxf(rm1, (float)S[j][3] * sc1); }
    }
    float tmax0 = warp_max_4(rm0), tmax1 = warp_max_4(rm1);

    const bool upd0 = (tmax0 > m0 + 0.25f), upd1 = (tmax1 > m1 + 0.25f);
    const bool hlf0 = (!upd0) && (l0 > 32.0f), hlf1 = (!upd1) && (l1 > 32.0f);
    if (upd0 || upd1 || hlf0 || hlf1) {
        float mn0 = upd0 ? tmax0 : (hlf0 ? (m0 + 1.0f) : m0);
        float mn1 = upd1 ? tmax1 : (hlf1 ? (m1 + 1.0f) : m1);
        float a0 = upd0 ? fast_exp2(m0 - mn0) : (hlf0 ? 0.5f : 1.0f);
        float a1 = upd1 ? fast_exp2(m1 - mn1) : (hlf1 ? 0.5f : 1.0f);
        l0 *= a0; l1 *= a1;
        uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) { O_acc[dt][0] = hmul2_u32(O_acc[dt][0], ha0); O_acc[dt][1] = hmul2_u32(O_acc[dt][1], ha1); }
        m0 = mn0; m1 = mn1;
    }

    const float neg_m0 = P_FP8_LOG2 - m0, neg_m1 = P_FP8_LOG2 - m1;
    float psum0 = 0.0f, psum1 = 0.0f;
    uint32_t P0[4], P1[4];
    #pragma unroll
    for (int kblk = 0; kblk < 2; ++kblk) {
        int jb = kblk * 4;
        uint32_t* Po = kblk ? P1 : P0;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int j0 = jb + half * 2, j1 = j0 + 1;
            int c00 = j0 * 8 + 2 * tid4, c01 = c00 + 1, c10 = j1 * 8 + 2 * tid4, c11 = c10 + 1;
            float a0 = (!is_ragged || c00 < valid_cols) ? fast_exp2(fmaf((float)S[j0][0], sc0, neg_m0)) : 0.0f;
            float a1 = (!is_ragged || c01 < valid_cols) ? fast_exp2(fmaf((float)S[j0][1], sc0, neg_m0)) : 0.0f;
            float a2 = (!is_ragged || c10 < valid_cols) ? fast_exp2(fmaf((float)S[j1][0], sc0, neg_m0)) : 0.0f;
            float a3 = (!is_ragged || c11 < valid_cols) ? fast_exp2(fmaf((float)S[j1][1], sc0, neg_m0)) : 0.0f;
            psum0 += (a0 + a1) + (a2 + a3);
            Po[half * 2] = pack_4xe4m3(a0, a1, a2, a3);

            float b0 = (!is_ragged || c00 < valid_cols) ? fast_exp2(fmaf((float)S[j0][2], sc1, neg_m1)) : 0.0f;
            float b1 = (!is_ragged || c01 < valid_cols) ? fast_exp2(fmaf((float)S[j0][3], sc1, neg_m1)) : 0.0f;
            float b2 = (!is_ragged || c10 < valid_cols) ? fast_exp2(fmaf((float)S[j1][2], sc1, neg_m1)) : 0.0f;
            float b3 = (!is_ragged || c11 < valid_cols) ? fast_exp2(fmaf((float)S[j1][3], sc1, neg_m1)) : 0.0f;
            psum1 += (b0 + b1) + (b2 + b3);
            Po[half * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
    }
    l0 += warp_sum_4(psum0) * (1.0f / P_FP8_SCALE);
    l1 += warp_sum_4(psum1) * (1.0f / P_FP8_SCALE);

    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x4(vb0, vb1, vb2, vb3, v_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    #pragma unroll
    for (int kblk = 0; kblk < 2; ++kblk) {
        const uint32_t* Pp = kblk ? P1 : P0;
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t nb0, nb1, nb2, nb3;
            int ndt2 = (dt2 + 1) & 7, nkblk = kblk + (dt2 == 7 ? 1 : 0);
            if (nkblk < 2) {
                int nd = ndt2 * 16 + k_sub_row, nsr = nd & 63;
                int nsc = (((nd >> 6) << 2) + nkblk * 2 + k_col_bit) ^ (nsr & 7);
                ldmatrix_x4(nb0, nb1, nb2, nb3, v_sm + nsr * 128 + nsc * 16);
            }
            mma_e4m3_f16_m16n8k32(O_acc[2*dt2][0], O_acc[2*dt2][1], Pp[0], Pp[1], Pp[2], Pp[3], vb0, vb1);
            mma_e4m3_f16_m16n8k32(O_acc[2*dt2+1][0], O_acc[2*dt2+1][1], Pp[0], Pp[1], Pp[2], Pp[3], vb2, vb3);
            vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
        }
    }
}

// ZERO-SPILL Fused-AB `i8fp8` (64 keys): 4x MMA/LDSM (-50% SMEM power!), `sh` folded into `m`!
__device__ __forceinline__ void run_i8fp8_fused_ab(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc,
    int k_sub_row, int k_col_bit
) {
    int32_t SA[8][4], SB[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        SA[j][0]=0; SA[j][1]=0; SA[j][2]=0; SA[j][3]=0;
        SB[j][0]=0; SB[j][1]=0; SB[j][2]=0; SB[j][3]=0;
    }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(SA[2*j2][0], SA[2*j2][1], SA[2*j2][2], SA[2*j2][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SB[2*j2][0], SB[2*j2][1], SB[2*j2][2], SB[2*j2][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SA[2*j2+1][0], SA[2*j2+1][1], SA[2*j2+1][2], SA[2*j2+1][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb2, kb3);
            mma_s8_m16n8k32(SB[2*j2+1][0], SB[2*j2+1][1], SB[2*j2+1][2], SB[2*j2+1][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb2, kb3);
            if (kk == 3) {
                imA0 = max(imA0, max(max(SA[2*j2][0], SA[2*j2][1]), max(SA[2*j2+1][0], SA[2*j2+1][1])));
                imA1 = max(imA1, max(max(SA[2*j2][2], SA[2*j2][3]), max(SA[2*j2+1][2], SA[2*j2+1][3])));
                imB0 = max(imB0, max(max(SB[2*j2][0], SB[2*j2][1]), max(SB[2*j2+1][0], SB[2*j2+1][1])));
                imB1 = max(imB1, max(max(SB[2*j2][2], SB[2*j2][3]), max(SB[2*j2+1][2], SB[2*j2+1][3])));
            }
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [](int32_t im0, int32_t im1, float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float tmax0 = (float)warp_imax_4(im0) * sc0, tmax1 = (float)warp_imax_4(im1) * sc1;
        bool u0 = (tmax0 > m0 + 0.25f), u1 = (tmax1 > m1 + 0.25f);
        bool h0 = (!u0) && (l0 > 32.0f), h1 = (!u1) && (l1 > 32.0f);
        if (u0 || u1 || h0 || h1) {
            float mn0 = u0 ? tmax0 : (h0 ? (m0 + 1.0f) : m0);
            float mn1 = u1 ? tmax1 : (h1 ? (m1 + 1.0f) : m1);
            float a0 = u0 ? fast_exp2(m0 - mn0) : (h0 ? 0.5f : 1.0f);
            float a1 = u1 ? fast_exp2(m1 - mn1) : (h1 ? 0.5f : 1.0f);
            l0 *= a0; l1 *= a1;
            uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { O[dt][0] = hmul2_u32(O[dt][0], ha0); O[dt][1] = hmul2_u32(O[dt][1], ha1); }
            m0 = mn0; m1 = mn1;
        }
    };
    const float scA0 = sm_qsc[0] * k_sc, scA1 = sm_qsc[1] * k_sc;
    const float scB0 = sm_qsc[2] * k_sc, scB1 = sm_qsc[3] * k_sc;
    do_rsc(imA0, imA1, scA0, scA1, mA0, mA1, lA0, lA1, OA);
    do_rsc(imB0, imB1, scB0, scB1, mB0, mB1, lB0, lB1, OB);

    const float nmA0 = P_FP8_LOG2 - mA0, nmA1 = P_FP8_LOG2 - mA1;
    const float nmB0 = P_FP8_LOG2 - mB0, nmB1 = P_FP8_LOG2 - mB1;

    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x4(vb0, vb1, vb2, vb3, v_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);

    auto sm_half = [](const int32_t S[8][4], int jb, float sc0, float sc1, float nm0, float nm1,
                      uint32_t P[4], float& ps0, float& ps1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int j0 = jb + h * 2, j1 = j0 + 1;
            float a0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0)), a1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0));
            float a2 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0)), a3 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0));
            ps0 += (a0 + a1) + (a2 + a3);
            P[h * 2] = pack_4xe4m3(a0, a1, a2, a3);
            float b0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1)), b1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1));
            float b2 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1)), b3 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1));
            ps1 += (b0 + b1) + (b2 + b3);
            P[h * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
    };

    float psA0 = 0.0f, psA1 = 0.0f, psB0 = 0.0f, psB1 = 0.0f;
    uint32_t PA0[4], PB0[4], PA1[4], PB1[4];
    sm_half(SA, 0, scA0, scA1, nmA0, nmA1, PA0, psA0, psA1);
    sm_half(SB, 0, scB0, scB1, nmB0, nmB1, PB0, psB0, psB1);

    // FUSED PV(A+B, kblk=0) [8 LDSM.x4 for 32 QMMAs!] || Softmax(A+B, kblk=1)!
    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        int ndt2 = (dt2 + 1) & 7, nkblk = (dt2 == 7) ? 1 : 0;
        int nd = ndt2 * 16 + k_sub_row, nsr = nd & 63;
        int nsc = (((nd >> 6) << 2) + nkblk * 2 + k_col_bit) ^ (nsr & 7);
        ldmatrix_x4(nb0, nb1, nb2, nb3, v_sm + nsr * 128 + nsc * 16);

        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA0[0], PA0[1], PA0[2], PA0[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB0[0], PB0[1], PB0[2], PB0[3], vb0, vb1);
        int is_B = dt2 >> 2, sub = dt2 & 3, row2 = sub >> 1, jbase = 4 + (sub & 1) * 2;
        const int32_t (*Sp)[4] = is_B ? SB : SA;
        float sc = is_B ? (row2 ? scB1 : scB0) : (row2 ? scA1 : scA0);
        float nm = is_B ? (row2 ? nmB1 : nmB0) : (row2 ? nmA1 : nmA0);
        float f0 = fast_exp2(fmaf((float)Sp[jbase][row2*2+0],   sc, nm));
        float f1 = fast_exp2(fmaf((float)Sp[jbase][row2*2+1],   sc, nm));
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA0[0], PA0[1], PA0[2], PA0[3], vb2, vb3);
        float f2 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+0], sc, nm));
        float f3 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+1], sc, nm));
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB0[0], PB0[1], PB0[2], PB0[3], vb2, vb3);
        uint32_t pk = pack_4xe4m3(f0, f1, f2, f3);
        float s4 = (f0 + f1) + (f2 + f3);
        if (!is_B) {
            if (row2 == 0) { psA0 += s4; if ((sub&1)==0) PA1[0]=pk; else PA1[2]=pk; }
            else           { psA1 += s4; if ((sub&1)==0) PA1[1]=pk; else PA1[3]=pk; }
        } else {
            if (row2 == 0) { psB0 += s4; if ((sub&1)==0) PB1[0]=pk; else PB1[2]=pk; }
            else           { psB1 += s4; if ((sub&1)==0) PB1[1]=pk; else PB1[3]=pk; }
        }
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }

    lA0 += warp_sum_4(psA0) * (1.0f / P_FP8_SCALE);
    lA1 += warp_sum_4(psA1) * (1.0f / P_FP8_SCALE);
    lB0 += warp_sum_4(psB0) * (1.0f / P_FP8_SCALE);
    lB1 += warp_sum_4(psB1) * (1.0f / P_FP8_SCALE);

    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        if (dt2 < 7) {
            int nd = (dt2 + 1) * 16 + k_sub_row, nsr = nd & 63;
            int nsc = (((nd >> 6) << 2) + 2 + k_col_bit) ^ (nsr & 7);
            ldmatrix_x4(nb0, nb1, nb2, nb3, v_sm + nsr * 128 + nsc * 16);
        }
        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA1[0], PA1[1], PA1[2], PA1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB1[0], PB1[1], PB1[2], PB1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA1[0], PA1[1], PA1[2], PA1[3], vb2, vb3);
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB1[0], PB1[1], PB1[2], PB1[3], vb2, vb3);
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }
}

__device__ __forceinline__ void run_i8f16_slice_ragged(
    const uint32_t Qr[4][4], uint32_t O_acc[16][2],
    float q_sc0, float q_sc1,
    float& m0, float& m1, float& l0, float& l1,
    const uint8_t* k_sm, const uint8_t* v_sm,
    float k_sc, bool is_ragged, int valid_cols,
    int tid4, int k_sub_row, int k_col_bit, int v_lane_r, int v_lane_hi
) {
    int32_t S[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { S[j][0]=0; S[j][1]=0; S[j][2]=0; S[j][3]=0; }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(S[2*j2][0], S[2*j2][1], S[2*j2][2], S[2*j2][3],
                            Qr[kk][0], Qr[kk][1], Qr[kk][2], Qr[kk][3], kb0, kb1);
            mma_s8_m16n8k32(S[2*j2+1][0], S[2*j2+1][1], S[2*j2+1][2], S[2*j2+1][3],
                            Qr[kk][0], Qr[kk][1], Qr[kk][2], Qr[kk][3], kb2, kb3);
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    const float sc0 = q_sc0 * k_sc, sc1 = q_sc1 * k_sc;
    float rm0 = -1e20f, rm1 = -1e20f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c0 = j * 8 + 2 * tid4, c1 = c0 + 1;
        if (!is_ragged || c0 < valid_cols) { rm0 = fmaxf(rm0, (float)S[j][0] * sc0); rm1 = fmaxf(rm1, (float)S[j][2] * sc1); }
        if (!is_ragged || c1 < valid_cols) { rm0 = fmaxf(rm0, (float)S[j][1] * sc0); rm1 = fmaxf(rm1, (float)S[j][3] * sc1); }
    }
    float tmax0 = warp_max_4(rm0), tmax1 = warp_max_4(rm1);

    const bool upd0 = (tmax0 > m0 + 1.0f), upd1 = (tmax1 > m1 + 1.0f);
    const bool hlf0 = (!upd0) && (l0 > 64.0f), hlf1 = (!upd1) && (l1 > 64.0f);
    if (upd0 || upd1 || hlf0 || hlf1) {
        float mn0 = upd0 ? tmax0 : (hlf0 ? (m0 + 1.0f) : m0);
        float mn1 = upd1 ? tmax1 : (hlf1 ? (m1 + 1.0f) : m1);
        float a0 = upd0 ? fast_exp2(m0 - mn0) : (hlf0 ? 0.5f : 1.0f);
        float a1 = upd1 ? fast_exp2(m1 - mn1) : (hlf1 ? 0.5f : 1.0f);
        l0 *= a0; l1 *= a1;
        uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) { O_acc[dt][0] = hmul2_u32(O_acc[dt][0], ha0); O_acc[dt][1] = hmul2_u32(O_acc[dt][1], ha1); }
        m0 = mn0; m1 = mn1;
    }

    const float neg_m0 = -m0, neg_m1 = -m1;
    float psum0 = 0.0f, psum1 = 0.0f;
    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_sm + v_lane_r * 128 + (v_lane_hi ^ (v_lane_r & 7)) * 16);

    #pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
        int j0 = k16 * 2, j1 = j0 + 1;
        int c00 = j0 * 8 + 2 * tid4, c01 = c00 + 1, c10 = j1 * 8 + 2 * tid4, c11 = c10 + 1;
        float p00 = (!is_ragged || c00 < valid_cols) ? fast_exp2(fmaf((float)S[j0][0], sc0, neg_m0)) : 0.0f;
        float p01 = (!is_ragged || c01 < valid_cols) ? fast_exp2(fmaf((float)S[j0][1], sc0, neg_m0)) : 0.0f;
        float p10 = (!is_ragged || c10 < valid_cols) ? fast_exp2(fmaf((float)S[j1][0], sc0, neg_m0)) : 0.0f;
        float p11 = (!is_ragged || c11 < valid_cols) ? fast_exp2(fmaf((float)S[j1][1], sc0, neg_m0)) : 0.0f;
        psum0 += (p00 + p01) + (p10 + p11);
        uint32_t pa0 = f32x2_to_h2_u32(p00, p01), pa2 = f32x2_to_h2_u32(p10, p11);

        float q00 = (!is_ragged || c00 < valid_cols) ? fast_exp2(fmaf((float)S[j0][2], sc1, neg_m1)) : 0.0f;
        float q01 = (!is_ragged || c01 < valid_cols) ? fast_exp2(fmaf((float)S[j0][3], sc1, neg_m1)) : 0.0f;
        float q10 = (!is_ragged || c10 < valid_cols) ? fast_exp2(fmaf((float)S[j1][2], sc1, neg_m1)) : 0.0f;
        float q11 = (!is_ragged || c11 < valid_cols) ? fast_exp2(fmaf((float)S[j1][3], sc1, neg_m1)) : 0.0f;
        psum1 += (q00 + q01) + (q10 + q11);
        uint32_t pa1 = f32x2_to_h2_u32(q00, q01), pa3 = f32x2_to_h2_u32(q10, q11);

        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t nb0, nb1, nb2, nb3;
            int ndt2 = (dt2 + 1) & 7, nk16 = k16 + (dt2 == 7 ? 1 : 0);
            if (nk16 < 4) {
                int nvr = nk16 * 16 + v_lane_r, ndh = ndt2 >> 2;
                int nch = ((ndt2 & 3) * 2 + v_lane_hi) ^ (nvr & 7);
                ldmatrix_x4_trans(nb0, nb1, nb2, nb3, v_sm + (ndh * 64 + nvr) * 128 + nch * 16);
            }
            mma_f16_f16_m16n8k16(O_acc[2*dt2][0], O_acc[2*dt2][1], pa0, pa1, pa2, pa3, vb0, vb1);
            mma_f16_f16_m16n8k16(O_acc[2*dt2+1][0], O_acc[2*dt2+1][1], pa0, pa1, pa2, pa3, vb2, vb3);
            vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
        }
    }
    l0 += warp_sum_4(psum0);
    l1 += warp_sum_4(psum1);
}

// ZERO-SPILL Fused-AB `i8f16` (4x HMMA/LDSM, -50% SMEM power, 75% Softmax hidden!)
__device__ __forceinline__ void run_i8f16_fused_ab(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc,
    int k_sub_row, int k_col_bit, int v_lane_r, int v_lane_hi
) {
    int32_t SA[8][4], SB[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        SA[j][0]=0; SA[j][1]=0; SA[j][2]=0; SA[j][3]=0;
        SB[j][0]=0; SB[j][1]=0; SB[j][2]=0; SB[j][3]=0;
    }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(SA[2*j2][0], SA[2*j2][1], SA[2*j2][2], SA[2*j2][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SB[2*j2][0], SB[2*j2][1], SB[2*j2][2], SB[2*j2][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SA[2*j2+1][0], SA[2*j2+1][1], SA[2*j2+1][2], SA[2*j2+1][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb2, kb3);
            mma_s8_m16n8k32(SB[2*j2+1][0], SB[2*j2+1][1], SB[2*j2+1][2], SB[2*j2+1][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb2, kb3);
            if (kk == 3) {
                imA0 = max(imA0, max(max(SA[2*j2][0], SA[2*j2][1]), max(SA[2*j2+1][0], SA[2*j2+1][1])));
                imA1 = max(imA1, max(max(SA[2*j2][2], SA[2*j2][3]), max(SA[2*j2+1][2], SA[2*j2+1][3])));
                imB0 = max(imB0, max(max(SB[2*j2][0], SB[2*j2][1]), max(SB[2*j2+1][0], SB[2*j2+1][1])));
                imB1 = max(imB1, max(max(SB[2*j2][2], SB[2*j2][3]), max(SB[2*j2+1][2], SB[2*j2+1][3])));
            }
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [](int32_t im0, int32_t im1, float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float tmax0 = (float)warp_imax_4(im0) * sc0, tmax1 = (float)warp_imax_4(im1) * sc1;
        bool u0 = (tmax0 > m0 + 1.0f), u1 = (tmax1 > m1 + 1.0f);
        bool h0 = (!u0) && (l0 > 64.0f), h1 = (!u1) && (l1 > 64.0f);
        if (u0 || u1 || h0 || h1) {
            float mn0 = u0 ? tmax0 : (h0 ? (m0 + 1.0f) : m0);
            float mn1 = u1 ? tmax1 : (h1 ? (m1 + 1.0f) : m1);
            float a0 = u0 ? fast_exp2(m0 - mn0) : (h0 ? 0.5f : 1.0f);
            float a1 = u1 ? fast_exp2(m1 - mn1) : (h1 ? 0.5f : 1.0f);
            l0 *= a0; l1 *= a1;
            uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { O[dt][0] = hmul2_u32(O[dt][0], ha0); O[dt][1] = hmul2_u32(O[dt][1], ha1); }
            m0 = mn0; m1 = mn1;
        }
    };
    const float scA0 = sm_qsc[0] * k_sc, scA1 = sm_qsc[1] * k_sc;
    const float scB0 = sm_qsc[2] * k_sc, scB1 = sm_qsc[3] * k_sc;
    do_rsc(imA0, imA1, scA0, scA1, mA0, mA1, lA0, lA1, OA);
    do_rsc(imB0, imB1, scB0, scB1, mB0, mB1, lB0, lB1, OB);

    const float nmA0 = -mA0, nmA1 = -mA1, nmB0 = -mB0, nmB1 = -mB1;
    float psA0 = 0.0f, psA1 = 0.0f, psB0 = 0.0f, psB1 = 0.0f;

    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_sm + v_lane_r * 128 + (v_lane_hi ^ (v_lane_r & 7)) * 16);

    auto sm_k16 = [](const int32_t S[8][4], int k16, float sc0, float sc1, float nm0, float nm1,
                     uint32_t P[4], float& ps0, float& ps1) {
        int j0 = k16 * 2, j1 = j0 + 1;
        float e0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0)), e1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0));
        ps0 += e0 + e1; P[0] = f32x2_to_h2_u32(e0, e1);
        e0 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0)); e1 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0));
        ps0 += e0 + e1; P[2] = f32x2_to_h2_u32(e0, e1);
        e0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1)); e1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1));
        ps1 += e0 + e1; P[1] = f32x2_to_h2_u32(e0, e1);
        e0 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1)); e1 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1));
        ps1 += e0 + e1; P[3] = f32x2_to_h2_u32(e0, e1);
    };

    uint32_t PA[4], PB[4];
    sm_k16(SA, 0, scA0, scA1, nmA0, nmA1, PA, psA0, psA1);
    sm_k16(SB, 0, scB0, scB1, nmB0, nmB1, PB, psB0, psB1);

    #pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
        uint32_t nPA[4], nPB[4];
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t nb0, nb1, nb2, nb3;
            int ndt2 = (dt2 + 1) & 7, nk16 = k16 + (dt2 == 7 ? 1 : 0);
            if (nk16 < 4) {
                int nvr = nk16 * 16 + v_lane_r, ndh = ndt2 >> 2;
                int nch = ((ndt2 & 3) * 2 + v_lane_hi) ^ (nvr & 7);
                ldmatrix_x4_trans(nb0, nb1, nb2, nb3, v_sm + (ndh * 64 + nvr) * 128 + nch * 16);
            }
            mma_f16_f16_m16n8k16(OA[2*dt2][0], OA[2*dt2][1], PA[0], PA[1], PA[2], PA[3], vb0, vb1);
            mma_f16_f16_m16n8k16(OB[2*dt2][0], OB[2*dt2][1], PB[0], PB[1], PB[2], PB[3], vb0, vb1);
            if (k16 < 3) {
                int is_B = dt2 >> 2, sub = dt2 & 3, jj = (k16 + 1) * 2 + (sub & 1), r2 = sub >> 1;
                const int32_t (*Sp)[4] = is_B ? SB : SA;
                float sc = is_B ? (r2 ? scB1 : scB0) : (r2 ? scA1 : scA0);
                float nm = is_B ? (r2 ? nmB1 : nmB0) : (r2 ? nmA1 : nmA0);
                float e0 = fast_exp2(fmaf((float)Sp[jj][r2*2+0], sc, nm));
                float e1 = fast_exp2(fmaf((float)Sp[jj][r2*2+1], sc, nm));
                uint32_t pk = f32x2_to_h2_u32(e0, e1);
                int slot = (sub & 1) * 2 + r2;
                if (!is_B) { if (r2 == 0) psA0 += e0 + e1; else psA1 += e0 + e1; nPA[slot] = pk; }
                else       { if (r2 == 0) psB0 += e0 + e1; else psB1 += e0 + e1; nPB[slot] = pk; }
            }
            mma_f16_f16_m16n8k16(OA[2*dt2+1][0], OA[2*dt2+1][1], PA[0], PA[1], PA[2], PA[3], vb2, vb3);
            mma_f16_f16_m16n8k16(OB[2*dt2+1][0], OB[2*dt2+1][1], PB[0], PB[1], PB[2], PB[3], vb2, vb3);
            vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
        }
        if (k16 < 3) {
            PA[0]=nPA[0]; PA[1]=nPA[1]; PA[2]=nPA[2]; PA[3]=nPA[3];
            PB[0]=nPB[0]; PB[1]=nPB[1]; PB[2]=nPB[2]; PB[3]=nPB[3];
        }
    }
    lA0 += warp_sum_4(psA0); lA1 += warp_sum_4(psA1);
    lB0 += warp_sum_4(psB0); lB1 += warp_sum_4(psB1);
}

// ============================================================================
// 3. ZERO-SPILL KERNEL TEMPLATES
//    - i8fp8 BN=64  Fused-AB (`STAGES=4` 65KB / `STAGES=5` 81KB, Dense & K5 Sparse!)
//    - i8fp8 BN=128 Fused-AB (`STAGES=3` 97KB, `#pragma unroll 1` ht=0..1, Dense!)
//    - i8f16 BN=64  Fused-AB (`STAGES=3` 73KB / `STAGES=4` 97KB, Dense & K5 Sparse!)
// ============================================================================



// Values whose rows are keys (as single keys arrive): the transposing load gives pairs of features, a byte shuffle splits them into the even and the odd ones.
__device__ __forceinline__ void nat_v(uint32_t& e0, uint32_t& e1, uint32_t& o0, uint32_t& o1, const uint8_t* v, int kblk, int d16, int sub_row, int col_bit) {
    const int m8 = sub_row & 7, mt = (sub_row >> 3) * 2 + col_bit; uint32_t a, b, c, d;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"((uint32_t)__cvta_generic_to_shared(v + (kblk * 32 + mt * 8 + m8) * 128 + (d16 ^ m8) * 16)));
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(e0) : "r"(a), "r"(b)); asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(e1) : "r"(c), "r"(d));
    asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(o0) : "r"(a), "r"(b)); asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(o1) : "r"(c), "r"(d));
}
// ZERO-SPILL Fused-AB `i8fp8` (64 keys): 4x MMA/LDSM (-50% SMEM power!), `sh` folded into `m`!
__device__ __forceinline__ void run_nat(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc,
    int k_sub_row, int k_col_bit
) {
    int32_t SA[8][4], SB[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        SA[j][0]=0; SA[j][1]=0; SA[j][2]=0; SA[j][3]=0;
        SB[j][0]=0; SB[j][1]=0; SB[j][2]=0; SB[j][3]=0;
    }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(SA[2*j2][0], SA[2*j2][1], SA[2*j2][2], SA[2*j2][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SB[2*j2][0], SB[2*j2][1], SB[2*j2][2], SB[2*j2][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SA[2*j2+1][0], SA[2*j2+1][1], SA[2*j2+1][2], SA[2*j2+1][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb2, kb3);
            mma_s8_m16n8k32(SB[2*j2+1][0], SB[2*j2+1][1], SB[2*j2+1][2], SB[2*j2+1][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb2, kb3);
            if (kk == 3) {
                imA0 = max(imA0, max(max(SA[2*j2][0], SA[2*j2][1]), max(SA[2*j2+1][0], SA[2*j2+1][1])));
                imA1 = max(imA1, max(max(SA[2*j2][2], SA[2*j2][3]), max(SA[2*j2+1][2], SA[2*j2+1][3])));
                imB0 = max(imB0, max(max(SB[2*j2][0], SB[2*j2][1]), max(SB[2*j2+1][0], SB[2*j2+1][1])));
                imB1 = max(imB1, max(max(SB[2*j2][2], SB[2*j2][3]), max(SB[2*j2+1][2], SB[2*j2+1][3])));
            }
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [](int32_t im0, int32_t im1, float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float tmax0 = (float)warp_imax_4(im0) * sc0, tmax1 = (float)warp_imax_4(im1) * sc1;
        bool u0 = (tmax0 > m0 + 0.25f), u1 = (tmax1 > m1 + 0.25f);
        bool h0 = (!u0) && (l0 > 32.0f), h1 = (!u1) && (l1 > 32.0f);
        if (u0 || u1 || h0 || h1) {
            float mn0 = u0 ? tmax0 : (h0 ? (m0 + 1.0f) : m0);
            float mn1 = u1 ? tmax1 : (h1 ? (m1 + 1.0f) : m1);
            float a0 = u0 ? fast_exp2(m0 - mn0) : (h0 ? 0.5f : 1.0f);
            float a1 = u1 ? fast_exp2(m1 - mn1) : (h1 ? 0.5f : 1.0f);
            l0 *= a0; l1 *= a1;
            uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { O[dt][0] = hmul2_u32(O[dt][0], ha0); O[dt][1] = hmul2_u32(O[dt][1], ha1); }
            m0 = mn0; m1 = mn1;
        }
    };
    const float scA0 = sm_qsc[0] * k_sc, scA1 = sm_qsc[1] * k_sc;
    const float scB0 = sm_qsc[2] * k_sc, scB1 = sm_qsc[3] * k_sc;
    do_rsc(imA0, imA1, scA0, scA1, mA0, mA1, lA0, lA1, OA);
    do_rsc(imB0, imB1, scB0, scB1, mB0, mB1, lB0, lB1, OB);

    const float nmA0 = P_FP8_LOG2 - mA0, nmA1 = P_FP8_LOG2 - mA1;
    const float nmB0 = P_FP8_LOG2 - mB0, nmB1 = P_FP8_LOG2 - mB1;

    uint32_t vb0, vb1, vb2, vb3;
    nat_v(vb0, vb1, vb2, vb3, v_sm, 0, 0, k_sub_row, k_col_bit);

    auto sm_half = [](const int32_t S[8][4], int jb, float sc0, float sc1, float nm0, float nm1,
                      uint32_t P[4], float& ps0, float& ps1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int j0 = jb + h * 2, j1 = j0 + 1;
            float a0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0)), a1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0));
            float a2 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0)), a3 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0));
            ps0 += (a0 + a1) + (a2 + a3);
            P[h * 2] = pack_4xe4m3(a0, a1, a2, a3);
            float b0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1)), b1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1));
            float b2 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1)), b3 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1));
            ps1 += (b0 + b1) + (b2 + b3);
            P[h * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
    };

    float psA0 = 0.0f, psA1 = 0.0f, psB0 = 0.0f, psB1 = 0.0f;
    uint32_t PA0[4], PB0[4], PA1[4], PB1[4];
    sm_half(SA, 0, scA0, scA1, nmA0, nmA1, PA0, psA0, psA1);
    sm_half(SB, 0, scB0, scB1, nmB0, nmB1, PB0, psB0, psB1);

    // FUSED PV(A+B, kblk=0) [8 LDSM.x4 for 32 QMMAs!] || Softmax(A+B, kblk=1)!
    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        int ndt2 = (dt2 + 1) & 7, nkblk = (dt2 == 7) ? 1 : 0;
        nat_v(nb0, nb1, nb2, nb3, v_sm, nkblk, ndt2, k_sub_row, k_col_bit);

        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA0[0], PA0[1], PA0[2], PA0[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB0[0], PB0[1], PB0[2], PB0[3], vb0, vb1);
        int is_B = dt2 >> 2, sub = dt2 & 3, row2 = sub >> 1, jbase = 4 + (sub & 1) * 2;
        const int32_t (*Sp)[4] = is_B ? SB : SA;
        float sc = is_B ? (row2 ? scB1 : scB0) : (row2 ? scA1 : scA0);
        float nm = is_B ? (row2 ? nmB1 : nmB0) : (row2 ? nmA1 : nmA0);
        float f0 = fast_exp2(fmaf((float)Sp[jbase][row2*2+0],   sc, nm));
        float f1 = fast_exp2(fmaf((float)Sp[jbase][row2*2+1],   sc, nm));
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA0[0], PA0[1], PA0[2], PA0[3], vb2, vb3);
        float f2 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+0], sc, nm));
        float f3 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+1], sc, nm));
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB0[0], PB0[1], PB0[2], PB0[3], vb2, vb3);
        uint32_t pk = pack_4xe4m3(f0, f1, f2, f3);
        float s4 = (f0 + f1) + (f2 + f3);
        if (!is_B) {
            if (row2 == 0) { psA0 += s4; if ((sub&1)==0) PA1[0]=pk; else PA1[2]=pk; }
            else           { psA1 += s4; if ((sub&1)==0) PA1[1]=pk; else PA1[3]=pk; }
        } else {
            if (row2 == 0) { psB0 += s4; if ((sub&1)==0) PB1[0]=pk; else PB1[2]=pk; }
            else           { psB1 += s4; if ((sub&1)==0) PB1[1]=pk; else PB1[3]=pk; }
        }
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }

    lA0 += warp_sum_4(psA0) * (1.0f / P_FP8_SCALE);
    lA1 += warp_sum_4(psA1) * (1.0f / P_FP8_SCALE);
    lB0 += warp_sum_4(psB0) * (1.0f / P_FP8_SCALE);
    lB1 += warp_sum_4(psB1) * (1.0f / P_FP8_SCALE);

    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        if (dt2 < 7) {
            nat_v(nb0, nb1, nb2, nb3, v_sm, 1, dt2 + 1, k_sub_row, k_col_bit);
        }
        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA1[0], PA1[1], PA1[2], PA1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB1[0], PB1[1], PB1[2], PB1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA1[0], PA1[1], PA1[2], PA1[3], vb2, vb3);
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB1[0], PB1[1], PB1[2], PB1[3], vb2, vb3);
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }
}

__device__ __forceinline__ void run_bias(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc, const float* bias, int tid4,
    int k_sub_row, int k_col_bit
) {
    int32_t SA[8][4], SB[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        SA[j][0]=0; SA[j][1]=0; SA[j][2]=0; SA[j][3]=0;
        SB[j][0]=0; SB[j][1]=0; SB[j][2]=0; SB[j][3]=0;
    }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(SA[2*j2][0], SA[2*j2][1], SA[2*j2][2], SA[2*j2][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SB[2*j2][0], SB[2*j2][1], SB[2*j2][2], SB[2*j2][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SA[2*j2+1][0], SA[2*j2+1][1], SA[2*j2+1][2], SA[2*j2+1][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb2, kb3);
            mma_s8_m16n8k32(SB[2*j2+1][0], SB[2*j2+1][1], SB[2*j2+1][2], SB[2*j2+1][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb2, kb3);
            if (kk == 3) {
                imA0 = max(imA0, max(max(SA[2*j2][0], SA[2*j2][1]), max(SA[2*j2+1][0], SA[2*j2+1][1])));
                imA1 = max(imA1, max(max(SA[2*j2][2], SA[2*j2][3]), max(SA[2*j2+1][2], SA[2*j2+1][3])));
                imB0 = max(imB0, max(max(SB[2*j2][0], SB[2*j2][1]), max(SB[2*j2+1][0], SB[2*j2+1][1])));
                imB1 = max(imB1, max(max(SB[2*j2][2], SB[2*j2][3]), max(SB[2*j2+1][2], SB[2*j2+1][3])));
            }
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [&](const int32_t S[8][4], float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float t0 = -1e30f, t1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { const float z0 = bias[j * 8 + 2 * tid4], z1 = bias[j * 8 + 2 * tid4 + 1]; t0 = fmaxf(t0, fmaxf(fmaf((float)S[j][0], sc0, z0), fmaf((float)S[j][1], sc0, z1))); t1 = fmaxf(t1, fmaxf(fmaf((float)S[j][2], sc1, z0), fmaf((float)S[j][3], sc1, z1))); }
        float tmax0 = warp_max_4(t0), tmax1 = warp_max_4(t1);
        bool u0 = (tmax0 > m0 + 0.25f), u1 = (tmax1 > m1 + 0.25f);
        bool h0 = (!u0) && (l0 > 32.0f), h1 = (!u1) && (l1 > 32.0f);
        if (u0 || u1 || h0 || h1) {
            float mn0 = u0 ? tmax0 : (h0 ? (m0 + 1.0f) : m0);
            float mn1 = u1 ? tmax1 : (h1 ? (m1 + 1.0f) : m1);
            float a0 = u0 ? fast_exp2(m0 - mn0) : (h0 ? 0.5f : 1.0f);
            float a1 = u1 ? fast_exp2(m1 - mn1) : (h1 ? 0.5f : 1.0f);
            l0 *= a0; l1 *= a1;
            uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { O[dt][0] = hmul2_u32(O[dt][0], ha0); O[dt][1] = hmul2_u32(O[dt][1], ha1); }
            m0 = mn0; m1 = mn1;
        }
    };
    const float scA0 = sm_qsc[0] * k_sc, scA1 = sm_qsc[1] * k_sc;
    const float scB0 = sm_qsc[2] * k_sc, scB1 = sm_qsc[3] * k_sc;
    do_rsc(SA, scA0, scA1, mA0, mA1, lA0, lA1, OA);
    do_rsc(SB, scB0, scB1, mB0, mB1, lB0, lB1, OB);

    const float nmA0 = P_FP8_LOG2 - mA0, nmA1 = P_FP8_LOG2 - mA1;
    const float nmB0 = P_FP8_LOG2 - mB0, nmB1 = P_FP8_LOG2 - mB1;

    uint32_t vb0, vb1, vb2, vb3;
    nat_v(vb0, vb1, vb2, vb3, v_sm, 0, 0, k_sub_row, k_col_bit);

    auto sm_half = [&](const int32_t S[8][4], int jb, float sc0, float sc1, float nm0, float nm1,
                      uint32_t P[4], float& ps0, float& ps1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int j0 = jb + h * 2, j1 = j0 + 1;
            float a0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0 + bias[j0 * 8 + 2 * tid4 + 0])), a1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0 + bias[j0 * 8 + 2 * tid4 + 1]));
            float a2 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0 + bias[j1 * 8 + 2 * tid4 + 0])), a3 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0 + bias[j1 * 8 + 2 * tid4 + 1]));
            ps0 += (a0 + a1) + (a2 + a3);
            P[h * 2] = pack_4xe4m3(a0, a1, a2, a3);
            float b0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1 + bias[j0 * 8 + 2 * tid4 + 0])), b1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1 + bias[j0 * 8 + 2 * tid4 + 1]));
            float b2 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1 + bias[j1 * 8 + 2 * tid4 + 0])), b3 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1 + bias[j1 * 8 + 2 * tid4 + 1]));
            ps1 += (b0 + b1) + (b2 + b3);
            P[h * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
    };

    float psA0 = 0.0f, psA1 = 0.0f, psB0 = 0.0f, psB1 = 0.0f;
    uint32_t PA0[4], PB0[4], PA1[4], PB1[4];
    sm_half(SA, 0, scA0, scA1, nmA0, nmA1, PA0, psA0, psA1);
    sm_half(SB, 0, scB0, scB1, nmB0, nmB1, PB0, psB0, psB1);

    // FUSED PV(A+B, kblk=0) [8 LDSM.x4 for 32 QMMAs!] || Softmax(A+B, kblk=1)!
    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        int ndt2 = (dt2 + 1) & 7, nkblk = (dt2 == 7) ? 1 : 0;
        nat_v(nb0, nb1, nb2, nb3, v_sm, nkblk, ndt2, k_sub_row, k_col_bit);

        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA0[0], PA0[1], PA0[2], PA0[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB0[0], PB0[1], PB0[2], PB0[3], vb0, vb1);
        int is_B = dt2 >> 2, sub = dt2 & 3, row2 = sub >> 1, jbase = 4 + (sub & 1) * 2;
        const int32_t (*Sp)[4] = is_B ? SB : SA;
        float sc = is_B ? (row2 ? scB1 : scB0) : (row2 ? scA1 : scA0);
        float nm = is_B ? (row2 ? nmB1 : nmB0) : (row2 ? nmA1 : nmA0);
        float f0 = fast_exp2(fmaf((float)Sp[jbase][row2*2+0], sc, nm + bias[(jbase) * 8 + 2 * tid4 + 0]));
        float f1 = fast_exp2(fmaf((float)Sp[jbase][row2*2+1], sc, nm + bias[(jbase) * 8 + 2 * tid4 + 1]));
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA0[0], PA0[1], PA0[2], PA0[3], vb2, vb3);
        float f2 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+0], sc, nm + bias[(jbase+1) * 8 + 2 * tid4 + 0]));
        float f3 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+1], sc, nm + bias[(jbase+1) * 8 + 2 * tid4 + 1]));
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB0[0], PB0[1], PB0[2], PB0[3], vb2, vb3);
        uint32_t pk = pack_4xe4m3(f0, f1, f2, f3);
        float s4 = (f0 + f1) + (f2 + f3);
        if (!is_B) {
            if (row2 == 0) { psA0 += s4; if ((sub&1)==0) PA1[0]=pk; else PA1[2]=pk; }
            else           { psA1 += s4; if ((sub&1)==0) PA1[1]=pk; else PA1[3]=pk; }
        } else {
            if (row2 == 0) { psB0 += s4; if ((sub&1)==0) PB1[0]=pk; else PB1[2]=pk; }
            else           { psB1 += s4; if ((sub&1)==0) PB1[1]=pk; else PB1[3]=pk; }
        }
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }

    lA0 += warp_sum_4(psA0) * (1.0f / P_FP8_SCALE);
    lA1 += warp_sum_4(psA1) * (1.0f / P_FP8_SCALE);
    lB0 += warp_sum_4(psB0) * (1.0f / P_FP8_SCALE);
    lB1 += warp_sum_4(psB1) * (1.0f / P_FP8_SCALE);

    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        if (dt2 < 7) {
            nat_v(nb0, nb1, nb2, nb3, v_sm, 1, dt2 + 1, k_sub_row, k_col_bit);
        }
        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA1[0], PA1[1], PA1[2], PA1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB1[0], PB1[1], PB1[2], PB1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA1[0], PA1[1], PA1[2], PA1[3], vb2, vb3);
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB1[0], PB1[1], PB1[2], PB1[3], vb2, vb3);
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }
}


// ---- Attention with chosen keys and shared means (A/form.md, "shared mean, own weight") -------------------------------------------------
// Keys of a key head lie sorted: groups of 32 like keys, then sound and text. One mean query per block of 128 sorted queries reads the means of
// all groups, looks at the single keys of the groups that matter, and picks keys. Every query then computes: sound, text and picked keys exactly;
// each group that was looked at as ONE key (its mean) with the weight of its keys that were not picked; all other groups at the mean query.
#define U_ _Pragma("unroll")
#define DEV __device__ __forceinline__
typedef uint32_t u32; typedef int64_t i64;
constexpr int TILE = 16384; constexpr float LOG = 0.08838834764831845f * 1.4426950408889634f;
DEV void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float max4f(float x) { x = fmaxf(x, __shfl_xor_sync(~0u, x, 1)); return fmaxf(x, __shfl_xor_sync(~0u, x, 2)); }
DEV float sum4f(float x) { x += __shfl_xor_sync(~0u, x, 1); return x + __shfl_xor_sync(~0u, x, 2); }
DEV void mma88(float* c, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void put_tile(uint8_t* dst, const void* src, int id) {      // 128 rows of 128 bytes, by 256 threads; pieces of row j at c ^ (j & 7)
  U_ for (int c = 0; c < 4; c++) { const int j = id + c * 256, row = j >> 3; cp16(dst + (row * 8 + ((j ^ row) & 7)) * 16, (const char*)src + j * 16); }
}
DEV void mult(int S[16][4], const u32 A[4][4], const uint8_t* k, int m8, int mt) {
  U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
  U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 16; j += 2) {
    u32 B[4]; ldmatrix_x4(B[0], B[1], B[2], B[3], k + ((j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
    mma_s8_m16n8k32(S[j][0], S[j][1], S[j][2], S[j][3], A[c][0], A[c][1], A[c][2], A[c][3], B[0], B[1]);
    mma_s8_m16n8k32(S[j + 1][0], S[j + 1][1], S[j + 1][2], S[j + 1][3], A[c][0], A[c][1], A[c][2], A[c][3], B[2], B[3]);
  }
}
struct Tables {                 // all of one layer; heads h, key heads g = h / 8
  const int8_t* K; const uint8_t* V; const int8_t* Kb; const uint8_t* Vb;      // [8, Tn, 128], [8, G, 128] (values as e4m3 in units of Vs, mean taken off)
  const float *Sk, *Skb, *Bias, *Size, *SizeG, *Sink;                          // [8], [8], [8, G] log2(32) + var / 2, [64, Vn] and [64, G] log2 |v F|, [64]
  int T, Tn, Vn, G, n, nb;                                                     // tokens, rows of a head, picture tokens (sorted), groups, blocks, sorted blocks
};
struct Lists { int *Next, *KChunk, *KList, *KCount, *GChunk, *GCount; int2* GList; float *RU, *RM, *RN; int wide, gwide, room, groom; };   // of ONE key head: [8, ...]
constexpr int CK = 512, CG = 128;       // entries of a chunk

// ThrC, ThrD [64]: log2 of the least weight x |v F| x gate of a group that is looked at, of a key that is picked. B [64, mb, 128]: the mean queries.

// Blocks: all n query blocks of the 8 heads of key head kv, the heads of a block one after another. Blocks from nb on (sound and text queries) read every key.

// Keys and values of all key heads in their order, and the means of the groups of 32. K, V: INT8 rows of qkv_rows (pieces of row j at c ^ (j & 7)); Order [8, Vn], rows from Vn on stay where they are.
// Values: (v * Sv - Mu) / Vs as e4m3. Mean keys keep the scale of the keys. One block: 128 rows of one key head.
// log2 |v F| of the keys in their order, for each head, and the root mean square of each group. Size [64, Tn] -> S [64, Vn], SG [64, G]

// ==== B: choosing for blocks of 128 queries whose four parts of 32 decide for themselves (T/parts/parts.h, version 4). For ONE key head kv, hh = 0 .. 7 its query heads ====
// loose: the mean query of each block sets which groups are looked at, and sums all other groups. marks: the mean of each part: log2 Z, which listed groups it reads, the sum
// of what it does not read. keys4: the single keys of the groups read. A "part" of the groups: s, 128 groups of 32 keys. A "tile" of parts: 128 mean queries = 32 blocks.
struct Lists4 { int *Next, *KChunk, *KList, *KCount, *GChunk, *GList, *GCount; __half* GRest; float *RU, *RM, *RN; int wide, gwide, room, groom; };
struct Marks { u32 *Loose, *Look, *Any; float *BU, *BM, *BN; int *Work, *Order, *Count; uint4* Taken; int ng, tiles; };   // Loose [8, tiles, ng, 32, 4]; Look [8, tiles, ng, 128, 4]; Any [8, tiles, ng, 4]; BU, BM [8, nb], BN [8, nb, 128]; Work, Order [8 * tiles]; Taken beside GList: for each of the four parts the 32 keys of the group it takes
DEV bool listed(float score, float thr) { return score > thr; }               // the block's mean, log2 of weight x |v F| x gate of a group
DEV bool reads(bool in, float score, float thr) { return in && score > thr; }  // a part and a group of its block's list
DEV bool wants(float score, float thr) { return score > thr; }                 // a part and a single key of a group it reads
DEV void bulkcp(void* dst, const void* src, u32 bytes, uint64_t* b) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(smem_u32addr(dst)), "l"(src), "r"(bytes), "r"(smem_u32addr(b)) : "memory"); }
DEV void rows16(u32 A[4][4], const int8_t* B, i64 row, int q) { const u32 *p = (const u32*)(B + row * 128), *p1 = (const u32*)(B + (row + 8) * 128); U_ for (int c = 0; c < 4; c++) { A[c][0] = p[c * 8 + q]; A[c][2] = p[c * 8 + 4 + q]; A[c][1] = p1[c * 8 + q]; A[c][3] = p1[c * 8 + 4 + q]; } }

// PARTS false: rows of B are blocks; true: parts, 4 to a block. WHOLE: a part reads every group of its block's list, so one pass is enough. mb: rows of B per head, a multiple of 128.
template <bool PARTS, bool WHOLE> DEV void means_pass(const Tables& a, const Lists4& l, const Marks& mk, const int8_t* B, const float* Sb, const float* Gate, const float* Thr, int kv, int mb) {
  extern __shared__ __align__(128) uint8_t sm[];
  constexpr int SL = 2 * TILE + 1536;                    // a slot: mean keys, mean values, bias, sizes, the lists of 32 blocks
  const int bl = mb / 128, hh = blockIdx.x / bl, qt = blockIdx.x % bl, h = kv * 8 + hh, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8, r = qt * 128 + w * 16 + tr, rows = PARTS ? 4 * a.nb : a.nb;
  const i64 row = (i64)h * mb + r; const bool live[2] = {r < rows, r + 8 < rows}; u32 A[4][4]; rows16(A, B, row, q);
  const float sb[2] = {Sb[row] * LOG, Sb[row + 8] * LOG}, f[2] = {sb[0] * a.Sk[kv], sb[1] * a.Sk[kv]}, fm[2] = {sb[0] * a.Skb[kv], sb[1] * a.Skb[kv]};
  const float gt[2] = {live[0] ? Gate[(i64)h * rows + r] : 0, live[1] ? Gate[(i64)h * rows + r + 8] : 0}, lc[2] = {Thr[h] - gt[0], Thr[h] - gt[1]};
  const int8_t *K = a.K + (i64)kv * a.Tn * 128, *Kb = a.Kb + (i64)kv * a.G * 128; const uint8_t* Vb = a.Vb + (i64)kv * a.G * 128; const int ng = mk.ng, ns = (a.T - a.Vn + 127) / 128; int S[16][4];
  float Z[2] = {a.Sink[h] * LOG2E, a.Sink[h] * LOG2E}, M[2] = {1.f, 1.f};
  auto small = [&](uint8_t* p, const void* src) { if (id < 32) cp16(p + id * 16, (const char*)src + id * 16); };
  const i64 tile = (i64)hh * mk.tiles;                   // tiles of 32 blocks
  // log2 Z. A part: the groups of the block's list at its own mean, all others at the mean of the block (A's rule)
  auto first = [&](int s) { if (s < ng + ns) { uint8_t* p = sm + (s & 1) * SL; put_tile(p, s < ng ? Kb + (i64)s * TILE : K + ((i64)a.Vn + (s - ng) * 128) * 128, id); if (s < ng) { small(p + 2 * TILE, a.Bias + (i64)kv * a.G + s * 128); if (PARTS) small(p + 2 * TILE + 1024, mk.Loose + ((tile + qt) * ng + s) * 128); } } commit(); };
  u32* any = (u32*)(sm + 2 * SL); int work = 0; if (id < 8) any[id] = 0;
  first(0); first(1);
  for (int s = 0; s < ng + ns; s++) {
    waitg<1>(); __syncthreads(); const uint8_t* p = sm + (s & 1) * SL; mult(S, A, p, m8, mt);
    const float* z = (const float*)(p + 2 * TILE) + 2 * q; const int valid = s < ng ? 128 : a.T - a.Vn - (s - ng) * 128;
    U_ for (int y = 0; y < 2; y++) {
      const u32* list = (const u32*)(p + 2 * TILE + 1024) + ((w * 16 + tr + 8 * y) / 4) * 4; u32 in[4]; U_ for (int k = 0; k < 4; k++) in[k] = PARTS && s < ng ? list[k] : ~0u;
      const float g = s < ng ? fm[y] : f[y]; float top = -1e30f, sum = 0, x[16][2];
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) { const int c = j * 8 + 2 * q + i; x[j][i] = c < valid && (in[c >> 5] >> (c & 31) & 1) ? fmaf((float)S[j][2 * y + i], g, s < ng ? z[j * 8 + i] : 0.f) : -1e30f; top = fmaxf(top, x[j][i]); }
      const float N = fmaxf(Z[y], max4f(top)); U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) sum += ex2(x[j][i] - N);
      M[y] = fmaf(M[y], ex2(Z[y] - N), sum4f(sum)); Z[y] = N;
      if (WHOLE && s < ng) { const u32 on = live[y] ? ~0u : 0u; if (q == 0) *(uint4*)(mk.Look + (((tile + qt) * ng + s) * 128 + (r + 8 * y) % 128) * 4) = make_uint4(in[0] & on, in[1] & on, in[2] & on, in[3] & on); if (on && !q && !(tr & 3)) U_ for (int k = 0; k < 4; k++) if (in[k]) atomicOr(any + (s & 1) * 4 + k, in[k]); }
    }
    if (WHOLE && s < ng) { __syncthreads(); if (!id) { u32* now = any + (s & 1) * 4; U_ for (int k = 0; k < 4; k++) work += __popc(now[k]); *(uint4*)(mk.Any + ((tile + qt) * ng + s) * 4) = *(const uint4*)now; *(uint4*)now = make_uint4(0, 0, 0, 0); } }
    __syncthreads(); first(s + 2);
  }
  waitg<0>(); __syncthreads();
  if (PARTS) U_ for (int y = 0; y < 2; y++) if (live[y]) { const i64 b = (i64)hh * a.nb + (r + 8 * y) / 4; const float u = mk.BU[b], N = fmaxf(Z[y], u); M[y] = M[y] * ex2(Z[y] - N) + mk.BM[b] * ex2(u - N); Z[y] = N; }
  U_ for (int y = 0; y < 2; y++) Z[y] += lg2(M[y]);
  float acc[16][4]; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) acc[j][i] = 0;
  float mass[2] = {0, 0};
  auto next = [&](int s) {
    if (s < ng) { uint8_t* p = sm + (s & 1) * SL; put_tile(p, Kb + (i64)s * TILE, id); put_tile(p + TILE, Vb + (i64)s * TILE, id); small(p + 2 * TILE, a.Bias + (i64)kv * a.G + s * 128); small(p + 2 * TILE + 512, a.SizeG + (i64)h * a.G + s * 128); if (PARTS) small(p + 2 * TILE + 1024, mk.Loose + ((tile + qt) * ng + s) * 128); }
    commit();
  };
  if (!WHOLE) { next(0); next(1); }
  for (int s = 0; !WHOLE && s < ng; s++) {
    waitg<1>(); __syncthreads(); const uint8_t* p = sm + (s & 1) * SL; mult(S, A, p, m8, mt); const float *bias = (const float*)(p + 2 * TILE) + 2 * q, *sg = bias + 128; float E[2][16][2]; u32 look[2][4];
    U_ for (int y = 0; y < 2; y++) {
      const u32* list = (const u32*)(p + 2 * TILE + 1024) + ((w * 16 + tr + 8 * y) / 4) * 4; u32 in[4]; U_ for (int k = 0; k < 4; k++) { in[k] = PARTS ? list[k] : 0u; look[y][k] = 0; }
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) {
        const int at = j % 4 * 8 + 2 * q + i; const float e = fmaf((float)S[j][2 * y + i], fm[y], bias[j * 8 + i] - Z[y]); const bool here = PARTS ? in[j / 4] >> at & 1 : true, on = live[y] && (PARTS ? reads(here, e + sg[j * 8 + i], lc[y]) : listed(e + sg[j * 8 + i], lc[y]));
        look[y][j / 4] |= (u32)on << at; E[y][j][i] = live[y] && here && !on ? ex2(e) : 0.f;
      }
      U_ for (int k = 0; k < 4; k++) { look[y][k] |= __shfl_xor_sync(~0u, look[y][k], 1); look[y][k] |= __shfl_xor_sync(~0u, look[y][k], 2); }
      const int R = r + 8 * y; u32* o = PARTS ? mk.Look + (((tile + qt) * ng + s) * 128 + R % 128) * 4 : mk.Loose + (((tile + R / 32) * ng + s) * 32 + R % 32) * 4;
      if (q == 0 && (PARTS || R / 32 < mk.tiles)) *(uint4*)o = make_uint4(look[y][0], look[y][1], look[y][2], look[y][3]);
    }
    u32* now = any + (s & 1) * 4; if (PARTS) U_ for (int k = 0; k < 4; k++) { u32 u = look[0][k] | look[1][k]; U_ for (int e = 4; e < 32; e *= 2) u |= __shfl_xor_sync(~0u, u, e); if (!t && u) atomicOr(now + k, u); }
    u32 P[4][4]; float top[2] = {1e-20f, 1e-20f}, tmp[16][4]; const uint8_t* vb = p + TILE;
    U_ for (int y = 0; y < 2; y++) {
      float sum = 0; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) { top[y] = fmaxf(top[y], E[y][j][i]); sum += E[y][j][i]; }
      top[y] = max4f(top[y]); mass[y] += sum4f(sum); const float u = P_FP8_SCALE / top[y];
      U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 2; e++) { const int j = 4 * c + 2 * e; P[c][2 * e + y] = pack_4xe4m3(E[y][j][0] * u, E[y][j][1] * u, E[y][j + 1][0] * u, E[y][j + 1][1] * u); }
    }
    U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) tmp[j][i] = 0;
    U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 8; e++) { u32 b0, b1, o0, o1; nat_v(b0, b1, o0, o1, vb + (c >> 1) * 8192, c & 1, e, (mt >> 1) * 8 + m8, mt & 1); mma88(tmp[2 * e], P[c], b0, b1); mma88(tmp[2 * e + 1], P[c], o0, o1); }
    U_ for (int j = 0; j < 16; j++) { U_ for (int i = 0; i < 4; i++) acc[j][i] = fmaf(tmp[j][i], top[i / 2] / P_FP8_SCALE, acc[j][i]); }
    __syncthreads(); if (PARTS && !id) { U_ for (int k = 0; k < 4; k++) work += __popc(now[k]); *(uint4*)(mk.Any + ((tile + qt) * ng + s) * 4) = *(const uint4*)now; *(uint4*)now = make_uint4(0, 0, 0, 0); }
    next(s + 2);
  }
  if (PARTS && !id) mk.Work[tile + qt] = work;
  U_ for (int y = 0; y < 2; y++) if (live[y]) {
    const i64 o = (i64)hh * rows + r + 8 * y; float add = 0; const float* far = nullptr;
    if (PARTS) { const i64 b = (i64)hh * a.nb + (r + 8 * y) / 4; add = ex2(mk.BU[b] - Z[y]); mass[y] += mk.BM[b] * add; far = mk.BN + b * 128; }      // the groups outside the list, at the mean of the block
    if (!q) { (PARTS ? l.RU : mk.BU)[o] = Z[y]; (PARTS ? l.RM : mk.BM)[o] = mass[y]; }
    U_ for (int e = 0; e < 8; e++) { const int at = e * 16 + 4 * q; float4 v = make_float4(acc[2 * e][2 * y], acc[2 * e + 1][2 * y], acc[2 * e][2 * y + 1], acc[2 * e + 1][2 * y + 1]);
      if (PARTS) { const float4 z = *(const float4*)(far + at); v.x += z.x * add; v.y += z.y * add; v.z += z.z * add; v.w += z.w * add; } *(float4*)((PARTS ? l.RN : mk.BN) + o * 128 + at) = v; }
  }
}

// One tile of parts after the other, those with most work first. The ninth warp's first lane fetches the groups that some part reads, four to a slot.
struct Stage { uint8_t K[TILE]; float Z[128]; u32 look[128][4]; int G[4]; int s, tile, fresh, pad; uint8_t fill[480]; };        // 19,456 bytes; look only in the first slot of an s
constexpr int KS = 5;

// The keys taken, for each block sorted by which parts take them (bits 24 .. 27), every kind from a new tile of 64 on, empty places of a tile minus the number of its filled ones (parts.h). A thread: one group.

// ==== B: choosing pieces of 4 neighbouring keys. A part of 32 queries reads every group of its block's list, with its own log2 Z (kernel whole). For ONE key head kv ====================
constexpr float PIECE = 2.f;      // log2 of the keys of a piece
DEV bool takes(float score, float thr) { return score > thr; }                 // a part and a piece: log2 of weight x |v F| x gate of a key of the piece
// Mean keys of the pieces (INT8, scale of the keys) and the root mean square of |v F|. P [8, Vn / 4, 128], SP [64, Vn / 4]. One block: 128 pieces.
DEV void expect_tx(uint64_t* b, u32 n) { asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(smem_u32addr(b)), "r"(n) : "memory"); }
struct Stage4 { uint8_t K[TILE]; float Z[128]; u32 look[32][4]; int G[16]; int s, tile, fresh, pad; uint8_t fill[944]; };       // 18,432 bytes; look only in the first slot of an s
// The pieces taken, for each block sorted by which parts take them (bits 24 .. 27), every kind from a new tile on (64 keys: 16 pieces), empty places of a tile minus the number of its filled ones. A thread: one group.
// UNIT 1: an entry is a piece, rows 4 e .. 4 e + 3 of a.K. UNIT 4: an entry is a key (parts.h).
template <int UNIT> DEV void pack_pieces(const Lists4& l, const Marks& mk) {
  constexpr int TL = 16 * UNIT; __shared__ u32 cnt[4][8]; __shared__ int base[16], first; const i64 blk = blockIdx.x; const int id = threadIdx.x, w = id / 32, t = id % 32, gs = l.GCount[blk]; if (id < 16) base[id] = 0; __syncthreads();
  auto kinds = [](u32 v, u32 b[16]) { const u32 m0 = v & 255, m1 = v >> 8 & 255, m2 = v >> 16 & 255, m3 = v >> 24; b[0] = 0; U_ for (int k = 1; k < 16; k++) b[k] = (k & 1 ? m0 : ~m0) & (k & 2 ? m1 : ~m1) & (k & 4 ? m2 : ~m2) & (k & 8 ? m3 : ~m3) & 255; };
  auto place = [&](int s) { return (i64)l.GChunk[blk * l.gwide + s / CG] * CG + id; };
  u32 have[8]; U_ for (int k = 0; k < 8; k++) have[k] = 0;           // two counts to a word: kinds 2 k and 2 k + 1
  for (int s = 0; s + id < gs; s += CG) { u32 b[16]; const u32 v = ((const u32*)mk.Taken)[place(s)]; if (v) { kinds(v, b); U_ for (int k = 0; k < 8; k++) have[k] += __popc(b[2 * k]) | __popc(b[2 * k + 1]) << 16; } }
  U_ for (int k = 0; k < 8; k++) { u32 c = have[k]; U_ for (int e = 1; e < 32; e *= 2) c += __shfl_xor_sync(~0u, c, e); if (!t) { if (c & 65535) atomicAdd(base + 2 * k, (int)(c & 65535)); if (c >> 16) atomicAdd(base + 2 * k + 1, (int)(c >> 16)); } }
  __syncthreads();
  if (!id) {
    int sum = 0; U_ for (int k = 1; k < 16; k++) { const int c = base[k] * UNIT; base[k] = sum; sum += (c + TL - 1) / TL * TL; }
    const int chunks = (sum + CK - 1) / CK; first = chunks ? atomicAdd(l.Next, chunks) : 0; if (first + chunks <= l.room) { for (int i = 0; i < chunks; i++) l.KChunk[blk * l.wide + i] = first + i; } else { sum = 0; first = -1; } l.KCount[blk] = sum;
  }
  __syncthreads(); if (first < 0) return; int* out = l.KList + (i64)first * CK; int to[16]; U_ for (int k = 1; k < 16; k++) to[k] = base[k];
  for (int s = 0; s < gs; s += CG) {
    u32 b[16], v = 0; int g = 0; if (s + id < gs) { const i64 o = place(s); v = ((const u32*)mk.Taken)[o]; if (v) g = (l.GList[o] & 0xffffff) * 8; } kinds(v, b); u32 up[8];
    U_ for (int k = 0; k < 8; k++) { u32 c = __popc(b[2 * k]) | __popc(b[2 * k + 1]) << 16; U_ for (int e = 1; e < 32; e *= 2) { const u32 z = __shfl_up_sync(~0u, c, e); if (t >= e) c += z; } up[k] = c; if (t == 31) cnt[w][k] = c; }
    __syncthreads();
    U_ for (int k = 0; k < 8; k++) {
      u32 before = up[k], all = 0; U_ for (int x = 0; x < 4; x++) { const u32 c = cnt[x][k]; if (x < w) before += c; all += c; }
      U_ for (int j = 0; j < 2; j++) if (2 * k + j) { const int K = 2 * k + j; int p = to[K] + (int)(before >> (16 * j) & 65535) * UNIT; to[K] += (int)(all >> (16 * j) & 65535) * UNIT; for (u32 m = b[K]; m; m &= m - 1) { p -= UNIT; const int e = (g + __ffs(m) - 1) * UNIT; U_ for (int i = 0; i < UNIT; i++) out[p + i] = e + i | K << 24; } }
    }
    __syncthreads();
  }
  if (id < 16 && id) { int p = 0; U_ for (int k = 1; k < 16; k++) if (k == id) p = to[k]; if (p % TL) for (int i = p; i < (p + TL - 1) / TL * TL; i++) out[i] = -(p % TL); }
}

// ==== B: choosing in two stages. hint: a part lists pieces of 4 neighbouring keys by their mean, all others go into its leftover weight. pick2: single keys of the listed pieces.
// pack2: T's lists (parts.h). For ONE key head kv; a part of 32 queries looks at every group of its block's list, with its own log2 Z (kernel whole). ==============================
struct Two { u32* Hint; __half2* Left; __half* Rest; uint4* Union; };   // beside GList: Hint, part p's 8 pieces from bit 8 p on; Left [.., 4]: log2 of the weight of the pieces not listed, score of the group's mean, both relative to Z;
                                                                      // Rest [.., 4]: log2 of the weight of the single keys not taken, only where Hint is not 0. Union [8 tiles, ng, 8]: 8 bits for each of the 16 groups of a slot
DEV bool lists_piece(float score, float thr) { return score > thr; }          // log2 of weight x |v F| x gate of a key of the piece, half its spread included
struct Stage1 { uint8_t K[TILE]; float Z[128], Bi[128]; u32 look[32][4]; int G[16]; int s, tile, fresh, sl; uint8_t fill[432]; };        // 18,432 bytes; look only in the first slot of an s
template <int MODE> DEV void hint_run(const Tables& a, const Lists4& l, const Marks& mk, const Two& tw, const CUtensorMap& Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; Stage1* st = (Stage1*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(Stage1)); uint64_t* empty = full + KS; static_assert(sizeof(Stage1) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles, np = a.Vn / 4;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> Stage1& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi);
        for (int sl = 0; sl * 16 < c; sl++) {
          Stage1& x = open(); uint64_t* b = full + n % KS; const int m = min(c - sl * 16, 16); x.s = s; x.tile = hq; x.fresh = !sl; x.sl = sl; expect_tx(b, m * (1024 + 64) + (sl ? 0 : 512));
          for (int e = 0; e < 16; e++) {
            int g = -1; if (e < m) { if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; } }
            x.G[e] = g; if (g >= 0) { const int at = (s * 128 + g) * 8; tma_load_2d(x.K + e * 1024, &Pmap, b, 0, kv * np + at); bulkcp(x.Z + e * 8, PT + (i64)h * np + at, 32, b); bulkcp(x.Bi + e * 8, Bi + (i64)kv * np + at, 32, b); }
          }
          if (!sl) bulkcp(x.look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);
          mbarrier_arrive(b); n++;
        }
      }
    }
    Stage1& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of the 8 pieces of a group, part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, lead = t & 16; const u32 half = 65535u << lead; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  for (int n = 0;; n++) {
    const Stage1& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrP[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (MODE == 1) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 16; e++) { const int g = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1], un[4] = {0, 0, 0, 0}; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s;                     // groups that one of the warp's four blocks looks at
    for (int e0 = 0; e0 < 16; e0 += 2) {
      if (!(any >> e0 & 3)) continue; int S[2][4]; U_ for (int j = 0; j < 2; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      U_ for (int c = 0; c < 4; c++) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((e0 + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[0][0], S[0][1], S[0][2], S[0][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[1][0], S[1][1], S[1][2], S[1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      if (MODE == 2) { int c = 0; U_ for (int j = 0; j < 2; j++) U_ for (int i = 0; i < 4; i++) c ^= S[j][i]; if (c == 0x12345678) l.Next[0] = 1; continue; }
      U_ for (int j = 0; j < 2; j++) { const int e = e0 + j; const float z0 = x.Z[e * 8 + 2 * q], z1 = x.Z[e * 8 + 2 * q + 1], b0 = x.Bi[e * 8 + 2 * q], b1 = x.Bi[e * 8 + 2 * q + 1];
        U_ for (int y = 0; y < 2; y++) if (lk[y] >> e & 1) {      // the 16 lanes of a block agree
          const int c0 = S[j][2 * y], c1 = S[j][2 * y + 1]; const float v0 = fmaf((float)c0, f[y], -Z[y]), v1 = fmaf((float)c1, f[y], -Z[y]); const bool p0 = lists_piece(v0 + z0, ld[y]), p1 = lists_piece(v1 + z1, ld[y]);
          u32 on = ((u32)p0 | (u32)p1 << 1) << (8 * part + 2 * q); int sum = c0 + c1; float rest = (p0 ? 0.f : ex2(v0 + b0)) + (p1 ? 0.f : ex2(v1 + b1));
          U_ for (int k = 1; k < 4; k *= 2) { sum += __shfl_xor_sync(half, sum, k); rest += __shfl_xor_sync(half, rest, k); } U_ for (int k = 1; k < 16; k *= 2) on |= __shfl_xor_sync(half, on, k);
          const u32 u = (on | on >> 8 | on >> 16 | on >> 24) & 255; U_ for (int k = 0; k < 4; k++) if (e >> 2 == k) un[k] |= u << (e % 4 * 8);
          if (gc[y] == ghave[y] * CG) { int k = 0; if (!c16) { k = atomicAdd(l.Next + 1, 1); if (k < l.groom) l.GChunk[blk[y] * l.gwide + ghave[y]] = k; } gnow[y] = __shfl_sync(half, k, lead); ghave[y]++; }
          if (gnow[y] < l.groom && !q) { const i64 o = (i64)gnow[y] * CG + gc[y] % CG; if (!part) { l.GList[o] = s * 128 + x.G[e] | 15 << 24; tw.Hint[o] = on; } tw.Left[o * 4 + part] = __floats2half2_rn(rest > 1e-30f ? lg2(rest) + PIECE : -INFINITY, (float)sum * f[y] * .125f - Z[y]); }
          gc[y]++;
        } }
    }
    U_ for (int k = 0; k < 4; k++) un[k] |= __shfl_xor_sync(~0u, un[k], 16); u32* U = (u32*)(tw.Union + ((i64)tile * ng + s) * 8 + x.sl); U_ for (int k = 0; k < 4; k++) if (t == k && un[k]) atomicOr(U + k, un[k]);
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
  done();
}
template <int MODE> DEV void hintb_run(const Tables& a, const Lists4& l, const Marks& mk, const Two& tw, const CUtensorMap& Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; Stage1* st = (Stage1*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(Stage1)); uint64_t* empty = full + KS; static_assert(sizeof(Stage1) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles, np = a.Vn / 4;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> Stage1& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi);
        for (int sl = 0; sl * 16 < c; sl++) {
          Stage1& x = open(); uint64_t* b = full + n % KS; const int m = min(c - sl * 16, 16); x.s = s; x.tile = hq; x.fresh = !sl; x.sl = sl; expect_tx(b, m * (1024 + 64) + (sl ? 0 : 512));
          for (int e = 0; e < 16; e++) {
            int g = -1; if (e < m) { if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; } }
            x.G[e] = g; if (g >= 0) { const int at = (s * 128 + g) * 8; tma_load_2d(x.K + e * 1024, &Pmap, b, 0, kv * np + at); bulkcp(x.Z + e * 8, PT + (i64)h * np + at, 32, b); bulkcp(x.Bi + e * 8, Bi + (i64)kv * np + at, 32, b); }
          }
          if (!sl) bulkcp(x.look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);
          mbarrier_arrive(b); n++;
        }
      }
    }
    Stage1& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of the 8 pieces of a group, part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, lead = t & 16; const u32 half = 65535u << lead; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  for (int n = 0;; n++) {
    const Stage1& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrP[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (MODE == 1) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 16; e++) { const int g = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1]; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s; if (!any) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    int S[16][4]; mult(S, A, x.K, m8, mt);
    if (MODE == 2) { int c = 0; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) c ^= S[j][i]; if (c == 0x12345678) l.Next[0] = 1; __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    int sum[2][16]; float rest[2][16]; u32 bt[2][4]; U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) bt[y][k] = 0;
    U_ for (int e = 0; e < 16; e++) { const float2 z = *(const float2*)(x.Z + e * 8 + 2 * q), b = *(const float2*)(x.Bi + e * 8 + 2 * q);
      U_ for (int y = 0; y < 2; y++) {
        const bool on = lk[y] >> e & 1; const int c0 = S[e][2 * y], c1 = S[e][2 * y + 1]; const float v0 = fmaf((float)c0, f[y], -Z[y]), v1 = fmaf((float)c1, f[y], -Z[y]); const bool p0 = lists_piece(v0 + z.x, ld[y]), p1 = lists_piece(v1 + z.y, ld[y]);
        bt[y][e / 4] |= (on ? (u32)p0 | (u32)p1 << 1 : 0u) << (e % 4 * 8 + 2 * q); sum[y][e] = c0 + c1; rest[y][e] = (p0 ? 0.f : ex2(v0 + b.x)) + (p1 ? 0.f : ex2(v1 + b.y));
      } }
    U_ for (int k = 1; k < 4; k *= 2) { U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 16; e++) sum[y][e] += __shfl_xor_sync(~0u, sum[y][e], k); U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 16; e++) rest[y][e] += __shfl_xor_sync(~0u, rest[y][e], k); U_ for (int y = 0; y < 2; y++) U_ for (int c = 0; c < 4; c++) bt[y][c] |= __shfl_xor_sync(~0u, bt[y][c], k); }
    u32 un[4]; U_ for (int k = 0; k < 4; k++) un[k] = bt[0][k] | bt[1][k]; U_ for (int e = 4; e < 32; e *= 2) U_ for (int k = 0; k < 4; k++) un[k] |= __shfl_xor_sync(~0u, un[k], e);
    u32* U = (u32*)(tw.Union + ((i64)tile * ng + s) * 8 + x.sl); U_ for (int k = 0; k < 4; k++) if (t == k && un[k]) atomicOr(U + k, un[k]);
    U_ for (int y = 0; y < 2; y++) {
      const int c = __popc(lk[y]), old = gnow[y], room = ghave[y] * CG - gc[y];       // room left in the chunk in use
      if (c > room) { int k = 0; if (!c16) { k = atomicAdd(l.Next + 1, 1); if (k < l.groom) l.GChunk[blk[y] * l.gwide + ghave[y]] = k; } gnow[y] = __shfl_sync(half, k, lead); ghave[y]++; }
      if (!q) U_ for (int e = 0; e < 16; e++) if (lk[y] >> e & 1) {
        const int k = __popc(lk[y] & ((1u << e) - 1)), chunk = k < room ? old : gnow[y];
        if (chunk < l.groom) { const i64 o = (i64)chunk * CG + (gc[y] + k) % CG; if (!part) l.GList[o] = s * 128 + x.G[e] | 15 << 24; ((uint8_t*)(tw.Hint + o))[part] = bt[y][e / 4] >> (e % 4 * 8); const float w = rest[y][e]; tw.Left[o * 4 + part] = __floats2half2_rn(w > 1e-30f ? lg2(w) + PIECE : -INFINITY, (float)sum[y][e] * f[y] * .125f - Z[y]); }
      }
      gc[y] += c;
    }
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
  done();
}
// A slot: up to 32 pieces of 4 keys that some part of the tile of 32 blocks has listed; the pieces of a group never lie in two slots.
struct Stage2 { uint8_t K[TILE]; float Z[128]; u32 look[32][4]; int place[32]; int s, tile, fresh, count; uint8_t fill[880]; };     // 18,432 bytes; place: group (0 .. 127) * 8 + piece, -1: empty
template <int MODE> DEV void pick2_run(const Tables& a, const Lists4& l, const Marks& mk, const Two& tw, const CUtensorMap& Kmap, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; Stage2* st = (Stage2*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(Stage2)); uint64_t* empty = full + KS; int* spot = (int*)(empty + KS); static_assert(sizeof(Stage2) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> Stage2& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi); if (!c) continue;
        Stage2* x = &open(); uint64_t* b = full + n % KS; int m = 0; x->s = s; x->tile = hq; x->fresh = 1; expect_tx(b, 512); bulkcp(x->look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);       // also without pieces: the blocks count their groups
        for (int sl = 0; sl * 16 < c; sl++) {
          const uint4 v = tw.Union[((i64)hq * ng + s) * 8 + sl]; const u32 bits[4] = {v.x, v.y, v.z, v.w};
          for (int e = 0; e < 16 && sl * 16 + e < c; e++) {
            int g; if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; }
            const int ew = e >> 2; u32 p = (ew == 0 ? bits[0] : ew == 1 ? bits[1] : ew == 2 ? bits[2] : bits[3]) >> (e % 4 * 8) & 255; if (!p) continue;
            if (m + __popc(p) > 32) { x->count = m; for (; m < 32; m++) x->place[m] = -1; mbarrier_arrive(b); n++; x = &open(); b = full + n % KS; m = 0; x->s = s; x->tile = hq; x->fresh = 0; }
            for (; p; p &= p - 1, m++) { const int k = __ffs(p) - 1, at = (s * 128 + g) * 32 + k * 4; x->place[m] = g * 8 + k; expect_tx(b, 512 + 16); tma_load_2d(x->K + m * 512, &Kmap, b, 0, kv * a.Tn + at); bulkcp(x->Z + m * 4, a.Size + (i64)h * a.Vn + at, 16, b); }
          }
        }
        x->count = m; for (; m < 32; m++) x->place[m] = -1; mbarrier_arrive(b); n++;
      }
    }
    Stage2& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // rows: 16 parts of the warp's four blocks; lanes hold part tr of block t / 16 + 2 y and two of every 8 keys (two pieces: q / 2)
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, side = t >> 4; const u32 half = 65535u << (t & 16); int last = -1, at[4] = {0, 0, 0, 0}, ch[4][2]; spot += w * 128;
  u32 A[4][4], look[4][4]; float f[2], Z[2], ld[2]; int blk0 = 0; bool live[4] = {false, false, false, false}; U_ for (int b = 0; b < 4; b++) U_ for (int k = 0; k < 4; k++) look[b][k] = 0;
  for (int n = 0;; n++) {
    const Stage2& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (tile != last) {
      last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q); blk0 = hh * a.nb + tile % mk.tiles * 32 + w * 4;
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; const bool on = R < 4 * a.nb; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = on ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrD[h] - (on ? Gate[(i64)h * 4 * a.nb + R] : 0); }
      U_ for (int b = 0; b < 4; b++) { live[b] = tile % mk.tiles * 32 + w * 4 + b < a.nb; at[b] = 0; U_ for (int k = 0; k < 4; k++) look[b][k] = 0; }
    }
    if (MODE == 1) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    if (x.fresh) U_ for (int b = 0; b < 4; b++) {
      U_ for (int k = 0; k < 4; k++) { at[b] += __popc(look[b][k]); look[b][k] = live[b] ? x.look[w * 4 + b][k] : 0u; }
      const int* c = l.GChunk + (i64)(blk0 + b) * l.gwide + at[b] / CG; ch[b][0] = live[b] ? c[0] : 0; ch[b][1] = live[b] ? c[1] : 0;       // gwide has room for one more
    }
    // lane t: place t. Which parts of the four blocks have listed the piece, and where the group stands in their lists
    const int pl = x.place[t]; u32 want = 0;
    if (pl >= 0) { const int g = pl >> 3, gk = g >> 5; U_ for (int b = 0; b < 4; b++) {
      const u32 v = gk == 0 ? look[b][0] : gk == 1 ? look[b][1] : gk == 2 ? look[b][2] : look[b][3];
      if (v >> (g & 31) & 1) { int k = at[b] + __popc(v & ((1u << (g & 31)) - 1)); if (gk > 0) k += __popc(look[b][0]); if (gk > 1) k += __popc(look[b][1]); if (gk > 2) k += __popc(look[b][2]);
        const int c = k / CG == at[b] / CG ? ch[b][0] : ch[b][1]; if (c < l.groom) { const int o = c * CG + k % CG; spot[b * 32 + t] = o; const u32 z = tw.Hint[o] >> (pl & 7) & 0x01010101u; want |= ((z | z >> 7 | z >> 14 | z >> 21) & 15) << (4 * b); } }
    } }
    __syncwarp(); u32 has[4], own[2] = {0, 0}, all = 0;             // over the 32 places: some part of block b; my own part
    U_ for (int b = 0; b < 4; b++) { has[b] = 0; U_ for (int p = 0; p < 4; p++) { const u32 z = __ballot_sync(~0u, want >> (4 * b + p) & 1); has[b] |= z; if (p == part && (b & 1) == side) { if (b < 2) own[0] = z; else own[1] = z; } } all |= has[b]; }
    const u32 mine_[2] = {side ? has[1] : has[0], side ? has[3] : has[2]};
    int cur = -1, seat = 0; bool hit[2] = {false, false}; u32 bits[2] = {0, 0}; float rest[2] = {0, 0};
    auto flush = [&]() { U_ for (int y = 0; y < 2; y++) if (hit[y]) {
      u32 on = bits[y]; float r = rest[y]; U_ for (int k = 1; k < 4; k *= 2) { on |= __shfl_xor_sync(half, on, k); r += __shfl_xor_sync(half, r, k); }
      if (!q) { const i64 o = spot[(side + 2 * y) * 32 + (y ? seat >> 8 : seat & 255)]; ((u32*)(mk.Taken + o))[part] = on; tw.Rest[o * 4 + part] = __float2half_rn(r > 1e-30f ? lg2(r) : -INFINITY); }
      hit[y] = false; bits[y] = 0; rest[y] = 0;
    } };
    for (int j = 0; j < 16; j += 2) {
      if (!(all >> (2 * j) & 15)) continue; int S[2][4]; U_ for (int c = 0; c < 2; c++) U_ for (int i = 0; i < 4; i++) S[c][i] = 0;
      U_ for (int c = 0; c < 4; c++) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[0][0], S[0][1], S[0][2], S[0][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[1][0], S[1][1], S[1][2], S[1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      if (MODE == 2) { int c = 0; U_ for (int k = 0; k < 2; k++) U_ for (int i = 0; i < 4; i++) c ^= S[k][i]; if (c == 0x12345678) l.Next[0] = 1; continue; }
      U_ for (int i = 0; i < 4; i++) {
        const int pp = 2 * j + i; if (!(all >> pp & 1)) continue; const int z = x.place[pp], g = z >> 3; if (g != cur) { flush(); cur = g; }
        U_ for (int y = 0; y < 2; y++) if (mine_[y] >> pp & 1) {
          hit[y] = true; seat = y ? (seat & 255) | pp << 8 : (seat & ~255) | pp;
          if ((q >> 1) == (i & 1) && (own[y] >> pp & 1)) U_ for (int k = 0; k < 2; k++) { const float v = fmaf((float)S[i >> 1][2 * y + k], f[y], -Z[y]); const bool pick = wants(v + x.Z[pp * 4 + (q & 1) * 2 + k], ld[y]); bits[y] |= (u32)pick << ((z & 7) * 4 + (q & 1) * 2 + k); rest[y] += pick ? 0.f : ex2(v); }
        }
      }
    }
    flush(); __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
}
// The leftover weights of both stages together, and the keys taken, for each block sorted by which parts take them (parts.h). A thread: one group.
// Mean keys of the pieces of 4, half their spread (the 16 numbers y R by which the keys are sorted, R [8, 128, 16]), and for each head log2 |v F| (root mean square) + that. One warp: one piece.

// ==== B: single keys in one stage, written so that a warp always has independent instructions in flight. For the short rule (a part reads its block's whole list). ==============
// Measured before: a copy started by one thread costs about 150 cycles of that thread, and handling groups one after the other costs a warp about 600 cycles of waiting for each.
struct StageB { uint8_t K[TILE]; float Z[128]; u32 look[32][4]; int G[4]; int s, tile, fresh, pad; uint8_t fill[992]; };        // 18,432 bytes; look only in the first slot of an s
// MODE 0 all, 1 only fetching, 2 fetching and multiplying (for timing). GS: groups that are multiplied or skipped together
template <int MODE, int GS> DEV void keysb_run(const Tables& a, const Lists4& l, const Marks& mk, const CUtensorMap& Kmap, const int8_t* B, const float* Sb, const float* Gate, const float* ThrD, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; StageB* st = (StageB*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(StageB)); uint64_t* empty = full + KS; static_assert(sizeof(StageB) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> StageB& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi);
        for (int sl = 0; sl * 4 < c; sl++) {
          StageB& x = open(); uint64_t* b = full + n % KS; const int m = min(c - sl * 4, 4); x.s = s; x.tile = hq; x.fresh = !sl; expect_tx(b, m * (4096 + 128) + (sl ? 0 : 512));
          U_ for (int e = 0; e < 4; e++) {
            int g = -1; if (e < m) { if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; } }
            x.G[e] = g; if (g >= 0) { const int at = (s * 128 + g) * 32; tma_load_2d(x.K + e * 4096, &Kmap, b, 0, kv * a.Tn + at); bulkcp(x.Z + e * 32, a.Size + (i64)h * a.Vn + at, 128, b); }
          }
          if (!sl) bulkcp(x.look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);
          mbarrier_arrive(b); n++;
        }
      }
    }
    StageB& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of every 8 keys (at the end: the group q of the slot), part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, lead = t & 16; const u32 half = 65535u << lead; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  for (int n = 0;; n++) {
    const StageB& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (MODE == 1) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrD[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    int G[4]; u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 4; e++) { const int g = G[e] = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1]; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s; if (!any) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    int sum[2][4]; float rest[2][4]; u32 on[2][4]; U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 4; e++) { sum[y][e] = 0; rest[y][e] = 0; on[y][e] = 0; }
    U_ for (int e0 = 0; e0 < 4; e0 += GS) if (any >> e0 & ((1 << GS) - 1)) {
      int S[4 * GS][4]; U_ for (int j = 0; j < 4 * GS; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 4 * GS; j += 2) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((e0 * 4 + j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[j][0], S[j][1], S[j][2], S[j][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[j + 1][0], S[j + 1][1], S[j + 1][2], S[j + 1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      if (MODE == 2) { int c = 0; U_ for (int j = 0; j < 4 * GS; j++) U_ for (int i = 0; i < 4; i++) c ^= S[j][i]; if (c == 0x12345678) l.Next[0] = 1; }
      else { float val[4 * GS][4]; U_ for (int j = 0; j < 4 * GS; j++) { const int e = e0 + j / 4; const float2 z = *(const float2*)(x.Z + (e0 * 4 + j) * 8 + 2 * q);
        U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) {      // int + 0x4B400000 read as float is 12582912 + the number: no slow conversion. Subtract at once (exact): folded into Z it lost bits and moved keys over the threshold
          const int c = S[j][2 * y + i]; const float v = fmaf(__int_as_float(c + 0x4B400000) - 12582912.f, f[y], -Z[y]); const bool pick = wants(v + (i ? z.y : z.x), ld[y]);
          sum[y][e] += c; val[j][2 * y + i] = v; if (pick) on[y][e] |= 1u << (j % 4 * 8 + 2 * q + i);
        } }
        U_ for (int y = 0; y < 2; y++) U_ for (int e = e0; e < e0 + GS; e++) { on[y][e] |= __shfl_xor_sync(~0u, on[y][e], 4); on[y][e] |= __shfl_xor_sync(~0u, on[y][e], 8); }      // the picks of the block's four parts together, before the rests
        U_ for (int j = 0; j < 4 * GS; j++) U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) if (!(on[y][e0 + j / 4] >> (j % 4 * 8 + 2 * q + i) & 1)) rest[y][e0 + j / 4] += ex2(val[j][2 * y + i]); }
    }
    if (MODE == 2) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    // four sums over the lanes q, of which lane q keeps number q: halve and swap
    U_ for (int y = 0; y < 2; y++) {
      const bool u2 = q & 2, u1 = q & 1;
      U_ for (int k = 0; k < 2; k++) {
        const int ks = u2 ? sum[y][k + 2] : sum[y][k], gs = u2 ? sum[y][k] : sum[y][k + 2]; const float kr = u2 ? rest[y][k + 2] : rest[y][k], gr = u2 ? rest[y][k] : rest[y][k + 2]; const u32 ko = u2 ? on[y][k + 2] : on[y][k], go = u2 ? on[y][k] : on[y][k + 2];
        sum[y][k] = ks + __shfl_xor_sync(~0u, gs, 2); rest[y][k] = kr + __shfl_xor_sync(~0u, gr, 2); on[y][k] = ko | __shfl_xor_sync(~0u, go, 2);
      }
      const int ks = u1 ? sum[y][1] : sum[y][0], gs = u1 ? sum[y][0] : sum[y][1]; const float kr = u1 ? rest[y][1] : rest[y][0], gr = u1 ? rest[y][0] : rest[y][1]; const u32 ko = u1 ? on[y][1] : on[y][0], go = u1 ? on[y][0] : on[y][1];
      sum[y][0] = ks + __shfl_xor_sync(~0u, gs, 1); rest[y][0] = kr + __shfl_xor_sync(~0u, gr, 1); on[y][0] = ko | __shfl_xor_sync(~0u, go, 1);
    }
    U_ for (int y = 0; y < 2; y++) {
      const int old = gnow[y], room = ghave[y] * CG - gc[y], c = __popc(lk[y]);       // room left in the chunk in use
      if (c > room) { int k = 0; if (!c16) { k = atomicAdd(l.Next + 1, 1); if (k < l.groom) l.GChunk[blk[y] * l.gwide + ghave[y]] = k; } gnow[y] = __shfl_sync(half, k, lead); ghave[y]++; }
      const int k = __popc(lk[y] & ((1u << q) - 1)), chunk = k < room ? old : gnow[y]; const float r = rest[y][0]; const bool some = r > 1e-30f;
      u32 left = (u32)some << part; left |= __shfl_xor_sync(~0u, left, 4); left |= __shfl_xor_sync(~0u, left, 8);      // parts that leave keys of this group (parts.h)
      if ((lk[y] >> q & 1) && chunk < l.groom) {
        const i64 o = (i64)chunk * CG + (gc[y] + k) % CG; const int g = q == 0 ? G[0] : q == 1 ? G[1] : q == 2 ? G[2] : G[3];
        if (!part) l.GList[o] = s * 128 + g | left << 24; ((u32*)(mk.Taken + o))[part] = on[y][0]; l.GRest[o * 4 + part] = __float2half_rn(some ? lg2(r) + Z[y] - (float)sum[y][0] * f[y] / 32.f : -INFINITY);
      }
      gc[y] += c;
    }
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
  if (MODE == 0) done();
}

// pack4 with the same result, but every warp has its own stretch of the list: no waiting for the others inside the loops, and kinds that nobody in the warp has are skipped.

// ==== B: long_: the sound and text queries (blocks nb .. n - 1 of Perm) against all T keys, for all 64 heads, in pieces of 32 queries x 8 heads x a range of keys ====
struct Long { float *M, *L; u32* O; int* Count; int groups, ranges, per; };      // M, L [8 kv, groups, ranges, 8 hh, 32]; O the same with 4 x 16 pairs of half numbers; groups of 32 rows of Perm, `per` tiles of 64 keys to a range
// The ranges of a row added up in their order, then what near_ does at its end. One warp: one row.


// ==== B, from Z's design: keysb1 with the heavy tiles cut into units, so that no block of threads works alone at the end. A tile's groups are known before (the marks alone decide), so each
// unit knows where its groups go in every block's list: the lists have the same order as before. Only the numbers of the chunks differ, and those differed from run to run before.
constexpr int UM = 64;            // most units of a tile
// After "whole": At [8 * tiles, ng, 32] groups of each block before stretch s; GCount; the chunks of every block; the units, about all groups / (170 * per) each. One warp a tile.
extern "C" __global__ __launch_bounds__(256) void units(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, int* __restrict__ At, int4* __restrict__ Unit, int* __restrict__ Units, int per) {
  const int all = 8 * mk.tiles, hq = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32, ng = mk.ng; if (hq >= all) return;
  int sum = 0; for (int i = t; i < all; i += 32) sum += mk.Work[i]; U_ for (int e = 1; e < 32; e *= 2) sum += __shfl_xor_sync(~0u, sum, e);
  const int mine = mk.Work[hq], size = max(1, sum / (170 * per)), n = min(UM, (mine + size - 1) / size), b = hq % mk.tiles * 32 + t; const bool live = b < a.nb; int c = 0, seen = 0, from = 0, start = 0, u = 0;
  auto close = [&](int s) { if (!t && seen > start) { const int k = atomicAdd(Units, 1); Unit[k] = make_int4(hq, from, s, seen - start); } from = s; start = seen; };
  for (int s = 0; s < ng; s++) {
    const i64 o = (i64)hq * ng + s; const uint4 y = *(const uint4*)(mk.Any + o * 4); At[o * 32 + t] = c;
    if (n > 1) { const int v = (int)((i64)seen * n / mine); if (v > u) { close(s); u = v; } }
    if (live) { const uint4 v = *(const uint4*)(mk.Loose + (o * 32 + t) * 4); c += __popc(v.x & y.x) + __popc(v.y & y.y) + __popc(v.z & y.z) + __popc(v.w & y.w); }
    seen += __popc(y.x) + __popc(y.y) + __popc(y.z) + __popc(y.w);
  }
  close(ng);
  if (live) { const i64 blk = (i64)(hq / mk.tiles) * a.nb + b; const int k = (c + CG - 1) / CG, first = k ? atomicAdd(l.Next + 1, k) : 0; l.GCount[blk] = c;
    for (int i = 0; i < k; i++) l.GChunk[blk * l.gwide + i] = min(first + i, l.groom - 1); }      // no room: Next says so and the launch is done again; until then every number stays inside the pool
}

template <int GS> DEV void keysu_run(const Tables& a, const Lists4& l, const Marks& mk, const CUtensorMap& Kmap, const int8_t* B, const float* Sb, const float* Gate, const float* ThrD, const int4* Unit, const int* At, const int* Units, const int* Rank, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; StageB* st = (StageB*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(StageB)); uint64_t* empty = full + KS; static_assert(sizeof(StageB) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = *Units;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> StageB& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int4 un = Unit[Rank ? Rank[piece] : piece]; const int hq = un.x, h = kv * 8 + hq / mk.tiles;
      for (int s = un.y; s < un.z; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi);
        for (int sl = 0; sl * 4 < c; sl++) {
          StageB& x = open(); uint64_t* b = full + n % KS; const int m = min(c - sl * 4, 4); x.s = s; x.tile = hq; x.pad = piece; x.fresh = !sl; expect_tx(b, m * (4096 + 128) + (sl ? 0 : 512));
          U_ for (int e = 0; e < 4; e++) {
            int g = -1; if (e < m) { if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; } }
            x.G[e] = g; if (g >= 0) { const int at = (s * 128 + g) * 32; tma_load_2d(x.K + e * 4096, &Kmap, b, 0, kv * a.Tn + at); bulkcp(x.Z + e * 32, a.Size + (i64)h * a.Vn + at, 128, b); }
          }
          if (!sl) bulkcp(x.look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);
          mbarrier_arrive(b); n++;
        }
      }
    }
    StageB& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of every 8 keys (at the end: the group q of the slot), part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  for (int n = 0;; n++) {
    const StageB& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (x.pad != last) {                                 // another unit: other queries, or another stretch of groups for the same ones
      last = x.pad; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrD[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); 
        gc[y] = live[y] ? At[((i64)tile * ng + x.s) * 32 + R / 4 % 32] : 0; ghave[y] = (gc[y] + CG - 1) / CG; gnow[y] = gc[y] % CG ? l.GChunk[blk[y] * l.gwide + ghave[y] - 1] : 0; }      // so many groups of this block come before s
    }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    int G[4]; u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 4; e++) { const int g = G[e] = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1]; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s; if (!any) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    int sum[2][4]; float rest[2][4]; u32 on[2][4]; U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 4; e++) { sum[y][e] = 0; rest[y][e] = 0; on[y][e] = 0; }
    U_ for (int e0 = 0; e0 < 4; e0 += GS) if (any >> e0 & ((1 << GS) - 1)) {
      int S[4 * GS][4]; U_ for (int j = 0; j < 4 * GS; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 4 * GS; j += 2) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((e0 * 4 + j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[j][0], S[j][1], S[j][2], S[j][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[j + 1][0], S[j + 1][1], S[j + 1][2], S[j + 1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      { float val[4 * GS][4]; U_ for (int j = 0; j < 4 * GS; j++) { const int e = e0 + j / 4; const float2 z = *(const float2*)(x.Z + (e0 * 4 + j) * 8 + 2 * q);
        U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) {      // int + 0x4B400000 read as float is 12582912 + the number: no slow conversion. Subtract at once (exact): folded into Z it lost bits and moved keys over the threshold
          const int c = S[j][2 * y + i]; const float v = fmaf(__int_as_float(c + 0x4B400000) - 12582912.f, f[y], -Z[y]); const bool pick = wants(v + (i ? z.y : z.x), ld[y]);
          sum[y][e] += c; val[j][2 * y + i] = v; if (pick) on[y][e] |= 1u << (j % 4 * 8 + 2 * q + i);
        } }
        U_ for (int y = 0; y < 2; y++) U_ for (int e = e0; e < e0 + GS; e++) { on[y][e] |= __shfl_xor_sync(~0u, on[y][e], 4); on[y][e] |= __shfl_xor_sync(~0u, on[y][e], 8); }      // the picks of the block's four parts together, before the rests
        U_ for (int j = 0; j < 4 * GS; j++) U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) if (!(on[y][e0 + j / 4] >> (j % 4 * 8 + 2 * q + i) & 1)) rest[y][e0 + j / 4] += ex2(val[j][2 * y + i]); }
    }
    // four sums over the lanes q, of which lane q keeps number q: halve and swap
    U_ for (int y = 0; y < 2; y++) {
      const bool u2 = q & 2, u1 = q & 1;
      U_ for (int k = 0; k < 2; k++) {
        const int ks = u2 ? sum[y][k + 2] : sum[y][k], gs = u2 ? sum[y][k] : sum[y][k + 2]; const float kr = u2 ? rest[y][k + 2] : rest[y][k], gr = u2 ? rest[y][k] : rest[y][k + 2]; const u32 ko = u2 ? on[y][k + 2] : on[y][k], go = u2 ? on[y][k] : on[y][k + 2];
        sum[y][k] = ks + __shfl_xor_sync(~0u, gs, 2); rest[y][k] = kr + __shfl_xor_sync(~0u, gr, 2); on[y][k] = ko | __shfl_xor_sync(~0u, go, 2);
      }
      const int ks = u1 ? sum[y][1] : sum[y][0], gs = u1 ? sum[y][0] : sum[y][1]; const float kr = u1 ? rest[y][1] : rest[y][0], gr = u1 ? rest[y][0] : rest[y][1]; const u32 ko = u1 ? on[y][1] : on[y][0], go = u1 ? on[y][0] : on[y][1];
      sum[y][0] = ks + __shfl_xor_sync(~0u, gs, 1); rest[y][0] = kr + __shfl_xor_sync(~0u, gr, 1); on[y][0] = ko | __shfl_xor_sync(~0u, go, 1);
    }
    U_ for (int y = 0; y < 2; y++) {
      const int old = gnow[y], room = ghave[y] * CG - gc[y], c = __popc(lk[y]);       // room left in the chunk in use
      if (c > room) { gnow[y] = l.GChunk[blk[y] * l.gwide + ghave[y]]; ghave[y]++; }
      const int k = __popc(lk[y] & ((1u << q) - 1)), chunk = k < room ? old : gnow[y]; const float r = rest[y][0]; const bool some = r > 1e-30f;
      u32 left = (u32)some << part; left |= __shfl_xor_sync(~0u, left, 4); left |= __shfl_xor_sync(~0u, left, 8);      // parts that leave keys of this group (parts.h)
      if ((lk[y] >> q & 1) && chunk < l.groom) {
        const i64 o = (i64)chunk * CG + (gc[y] + k) % CG; const int g = q == 0 ? G[0] : q == 1 ? G[1] : q == 2 ? G[2] : G[3];
        if (!part) l.GList[o] = s * 128 + g | left << 24; ((u32*)(mk.Taken + o))[part] = on[y][0]; l.GRest[o * 4 + part] = __float2half_rn(some ? lg2(r) + Z[y] - (float)sum[y][0] * f[y] / 32.f : -INFINITY);
      }
      gc[y] += c;
    }
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
}
extern "C" __global__ __launch_bounds__(288, 1) void keysu1(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ CUtensorMap Kmap, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate,
                                                                          const float* __restrict__ ThrD, const int4* __restrict__ Unit, const int* __restrict__ At, const int* __restrict__ Units, const int* __restrict__ Rank, int kv, int mb) { keysu_run<1>(a, l, mk, Kmap, B, Sb, Gate, ThrD, Unit, At, Units, Rank, kv, mb); }
