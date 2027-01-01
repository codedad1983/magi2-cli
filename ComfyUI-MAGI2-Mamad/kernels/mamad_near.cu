// Mamad-Attn: the chosen keys exactly, all others as the mean of their group. Used: near4.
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
__global__ void pack_q_gqa_i8_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    int B, int Hq, int Hkv, int Tq, int Nq_blk
) {
    constexpr int GQA = 8;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t row_id = (int64_t)blockIdx.x * 8 + warp_id;
    const int64_t total_rows = (int64_t)B * Hkv * Nq_blk * GQA * Q_TOK_BLK;
    if (row_id >= total_rows) return;

    const int tok_in_blk = (int)(row_id & (Q_TOK_BLK - 1));
    const int64_t t1 = row_id / Q_TOK_BLK;
    const int g = (int)(t1 & 7);
    const int64_t t2 = t1 >> 3;
    const int qb = (int)(t2 % Nq_blk);
    const int64_t bh_kv = t2 / Nq_blk;
    const int b = (int)(bh_kv / Hkv);
    const int h_kv = (int)(bh_kv % Hkv);
    const int h_q = h_kv * GQA + g;
    const int t_idx = qb * Q_TOK_BLK + tok_in_blk;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (t_idx < Tq) {
        const __nv_bfloat16* src = q_bf16 + (((int64_t)b * Hq + h_q) * Tq + t_idx) * 128;
        uint2 raw = reinterpret_cast<const uint2*>(src)[lane];
        float2 f01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
        v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(warp_reduce_max32(amax), 1e-8f);
    float inv = 127.0f / amax;
    if (lane == 0) q_scale[row_id] = amax * (1.0f / 127.0f);
    reinterpret_cast<uint32_t*>(q_i8 + row_id * 128)[lane] = pack_4xs8(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
}

__global__ void v_chan_amax_kernel(
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ v_mean,
    float* __restrict__ v_chan_scale,
    int Tk
) {
    const int64_t bh = (int64_t)blockIdx.x;
    const int d = threadIdx.x;
    float mu = (v_mean != nullptr) ? v_mean[bh * 128 + d] : 0.0f;
    float mx = 1e-8f;
    const __nv_bfloat16* base = v_bf16 + bh * Tk * 128 + d;
    for (int t = blockIdx.y; t < Tk; t += gridDim.y) {
        float val = fabsf(__bfloat162float(base[(int64_t)t * 128]) - mu);
        mx = fmaxf(mx, val);
    }
    atomicMax(reinterpret_cast<unsigned int*>(&v_chan_scale[bh * 128 + d]), __float_as_uint(mx * (1.0f / V_FP8_MAX)));
}

__global__ void pack_k_tma_i8_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_scale,
    int B, int Hkv, int Tk, int Nk_pad
) {
    __shared__ float smem_tile[64][132];
    __shared__ float smem_wmax[8];
    const int64_t bh = (int64_t)blockIdx.y;
    const int tile = blockIdx.x;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    if (k_mean != nullptr) {
        const float4 mv = reinterpret_cast<const float4*>(k_mean + bh * 128)[lane];
        m0 = mv.x; m1 = mv.y; m2 = mv.z; m3 = mv.w;
    }
    float wmax = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lk = warp_id * 8 + it;
        int gk = tile * 64 + lk;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (gk < Tk) {
            uint2 raw = reinterpret_cast<const uint2*>(k_bf16 + (bh * Tk + gk) * 128)[lane];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
            v0 = f01.x - m0; v1 = f01.y - m1; v2 = f23.x - m2; v3 = f23.y - m3;
        }
        smem_tile[lk][4 * lane + 0] = v0; smem_tile[lk][4 * lane + 1] = v1;
        smem_tile[lk][4 * lane + 2] = v2; smem_tile[lk][4 * lane + 3] = v3;
        wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    wmax = warp_reduce_max32(wmax);
    if (lane == 0) smem_wmax[warp_id] = wmax;
    __syncthreads();

    float tmax = (lane < 8) ? smem_wmax[lane] : 0.0f;
    tmax = fmaxf(warp_reduce_max32(tmax), 1e-8f);
    float inv = 127.0f / tmax;
    if (threadIdx.x == 0) k_scale[bh * Nk_pad + tile] = tmax * (1.0f / 127.0f);

    int8_t* dst = k_i8 + (bh * Nk_pad + tile) * 8192;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lk = warp_id * 8 + it;
        reinterpret_cast<uint32_t*>(dst + lk * 128)[lane] = pack_4xs8(
            smem_tile[lk][4 * lane + 0] * inv, smem_tile[lk][4 * lane + 1] * inv,
            smem_tile[lk][4 * lane + 2] * inv, smem_tile[lk][4 * lane + 3] * inv);
    }
}

__global__ void pack_v_tma_fp8_kernel(
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ v_chan_scale,
    const float* __restrict__ v_mean,
    uint8_t* __restrict__ v_tma,
    int B, int Hkv, int Tk, int Nk_pad
) {
    __shared__ float smem_v[64][132];
    __shared__ float smem_inv_sc[128];
    __shared__ float smem_mu[128];

    const int64_t bh = (int64_t)blockIdx.y;
    const int tile = blockIdx.x;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;

    if (tid < 128) {
        smem_inv_sc[tid] = 1.0f / fmaxf(v_chan_scale[bh * 128 + tid], 1e-8f);
        smem_mu[tid] = (v_mean != nullptr) ? v_mean[bh * 128 + tid] : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lk = warp_id * 8 + it;
        int gk = tile * 64 + lk;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (gk < Tk) {
            uint2 raw = reinterpret_cast<const uint2*>(v_bf16 + (bh * Tk + gk) * 128)[lane];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
            int d0 = 4 * lane;
            v0 = (f01.x - smem_mu[d0 + 0]) * smem_inv_sc[d0 + 0];
            v1 = (f01.y - smem_mu[d0 + 1]) * smem_inv_sc[d0 + 1];
            v2 = (f23.x - smem_mu[d0 + 2]) * smem_inv_sc[d0 + 2];
            v3 = (f23.y - smem_mu[d0 + 3]) * smem_inv_sc[d0 + 3];
        }
        smem_v[lk][4 * lane + 0] = v0; smem_v[lk][4 * lane + 1] = v1;
        smem_v[lk][4 * lane + 2] = v2; smem_v[lk][4 * lane + 3] = v3;
    }
    __syncthreads();

    uint8_t* dst = v_tma + (bh * Nk_pad + tile) * 8192;
    const int d_base = tid >> 4;
    const int col4 = tid & 15;
    const int k_base = (col4 >> 2) * 16;
    const int sub = col4 & 3;
    const int k0 = k_base + 2 * sub, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int d = it * 16 + d_base;
        int sr = d & 63;
        int sc_byte = (d >> 6) * 64 + col4 * 4;
        *reinterpret_cast<uint32_t*>(dst + sr * 128 + sc_byte) = pack_4xe4m3(
            smem_v[k0][d], smem_v[k1][d], smem_v[k2][d], smem_v[k3][d]);
    }
}

__global__ void pack_v_tma_f16_kernel(
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ v_mean,
    uint8_t* __restrict__ v_tma,
    int B, int Hkv, int Tk, int Nk_pad
) {
    const int64_t bh = (int64_t)blockIdx.y;
    const int tile = blockIdx.x;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    if (v_mean != nullptr) {
        const float4 mv = reinterpret_cast<const float4*>(v_mean + bh * 128)[lane];
        m0 = mv.x; m1 = mv.y; m2 = mv.z; m3 = mv.w;
    }

    uint8_t* dst = v_tma + (bh * Nk_pad + tile) * 16384;
    const int d_half = lane >> 4, sub_lane = lane & 15;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lk = warp_id * 8 + it;
        int gk = tile * 64 + lk;
        uint2 out_u2 = {0u, 0u};
        if (gk < Tk) {
            uint2 raw = reinterpret_cast<const uint2*>(v_bf16 + (bh * Tk + gk) * 128)[lane];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
            out_u2.x = f32x2_to_h2_u32(f01.x - m0, f01.y - m1);
            out_u2.y = f32x2_to_h2_u32(f23.x - m2, f23.y - m3);
        }
        reinterpret_cast<uint2*>(dst + (d_half * 64 + lk) * 128)[sub_lane] = out_u2;
    }
}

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

template <class W> __device__ __forceinline__ void run_some(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc, const W& weight, int tid4,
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
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [&](const int32_t S[8][4], float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float t0 = -1e30f, t1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { const float z0 = weight(j * 8 + 2 * tid4), z1 = weight(j * 8 + 2 * tid4 + 1); t0 = fmaxf(t0, fmaxf(fmaf((float)S[j][0], sc0, z0), fmaf((float)S[j][1], sc0, z1))); t1 = fmaxf(t1, fmaxf(fmaf((float)S[j][2], sc1, z0), fmaf((float)S[j][3], sc1, z1))); }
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
            float a0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0 + weight(j0 * 8 + 2 * tid4 + 0))), a1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0 + weight(j0 * 8 + 2 * tid4 + 1)));
            float a2 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0 + weight(j1 * 8 + 2 * tid4 + 0))), a3 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0 + weight(j1 * 8 + 2 * tid4 + 1)));
            ps0 += (a0 + a1) + (a2 + a3);
            P[h * 2] = pack_4xe4m3(a0, a1, a2, a3);
            float b0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1 + weight(j0 * 8 + 2 * tid4 + 0))), b1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1 + weight(j0 * 8 + 2 * tid4 + 1)));
            float b2 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1 + weight(j1 * 8 + 2 * tid4 + 0))), b3 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1 + weight(j1 * 8 + 2 * tid4 + 1)));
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
        float f0 = fast_exp2(fmaf((float)Sp[jbase][row2*2+0], sc, nm + weight((jbase) * 8 + 2 * tid4 + 0)));
        float f1 = fast_exp2(fmaf((float)Sp[jbase][row2*2+1], sc, nm + weight((jbase) * 8 + 2 * tid4 + 1)));
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA0[0], PA0[1], PA0[2], PA0[3], vb2, vb3);
        float f2 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+0], sc, nm + weight((jbase+1) * 8 + 2 * tid4 + 0)));
        float f3 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+1], sc, nm + weight((jbase+1) * 8 + 2 * tid4 + 1)));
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

// Tight fused-AB run_nat (keeps 4 MMAs per LDSM on both K and V, 100% bit-exact with run_nat,
// reuses PA[4]/PB[4] across kblk=0/1 and drops nb0..3 double-buffer -> saves ~16 peak live regs -> 0 B spills in near4/near4_kv).
__device__ __forceinline__ void run_nat_tight(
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
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t kb0, kb1, kb2, kb3;
            int kr = j2 * 16 + k_sub_row;
            ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + kr * 128 + ((kk * 2 + k_col_bit) ^ (kr & 7)) * 16);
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
    #pragma unroll
    for (int kblk = 0; kblk < 2; ++kblk) {
        uint32_t PA[4], PB[4];
        sm_half(SA, kblk * 4, scA0, scA1, nmA0, nmA1, PA, psA0, psA1);
        sm_half(SB, kblk * 4, scB0, scB1, nmB0, nmB1, PB, psB0, psB1);
        asm volatile("" : "+r"(PA[0]), "+r"(PA[1]), "+r"(PA[2]), "+r"(PA[3]), "+r"(PB[0]), "+r"(PB[1]), "+r"(PB[2]), "+r"(PB[3]));
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t vb0, vb1, vb2, vb3;
            nat_v(vb0, vb1, vb2, vb3, v_sm, kblk, dt2, k_sub_row, k_col_bit);
            mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA[0], PA[1], PA[2], PA[3], vb0, vb1);
            mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB[0], PB[1], PB[2], PB[3], vb0, vb1);
            mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA[0], PA[1], PA[2], PA[3], vb2, vb3);
            mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB[0], PB[1], PB[2], PB[3], vb2, vb3);
        }
    }
    lA0 += warp_sum_4(psA0) * (1.0f / P_FP8_SCALE);
    lA1 += warp_sum_4(psA1) * (1.0f / P_FP8_SCALE);
    lB0 += warp_sum_4(psB0) * (1.0f / P_FP8_SCALE);
    lB1 += warp_sum_4(psB1) * (1.0f / P_FP8_SCALE);
}

// Low-register sequential-AB variants (100% bit-exact with run_nat / run_some: Slice A and Slice B are independent).
// Reusing a single S[8][4] + P[4] cuts peak live registers by ~48 per thread (eliminating spills in near4_kv and enabling 3 CTAs/SM in near4_kv_3cta).
__device__ __forceinline__ void run_nat_slice_lowreg(
    const uint32_t Q[4][4], uint32_t O[16][2],
    float sc0, float sc1, float& m0, float& m1, float& l0, float& l1,
    const uint8_t* k_sm, const uint8_t* v_sm, int k_sub_row, int k_col_bit
) {
    int32_t S[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { S[j][0]=0; S[j][1]=0; S[j][2]=0; S[j][3]=0; }
    int32_t im0 = -2147483647, im1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t kb0, kb1, kb2, kb3;
            int kr = j2 * 16 + k_sub_row;
            ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + kr * 128 + ((kk * 2 + k_col_bit) ^ (kr & 7)) * 16);
            mma_s8_m16n8k32(S[2*j2][0], S[2*j2][1], S[2*j2][2], S[2*j2][3],
                            Q[kk][0], Q[kk][1], Q[kk][2], Q[kk][3], kb0, kb1);
            mma_s8_m16n8k32(S[2*j2+1][0], S[2*j2+1][1], S[2*j2+1][2], S[2*j2+1][3],
                            Q[kk][0], Q[kk][1], Q[kk][2], Q[kk][3], kb2, kb3);
            if (kk == 3) {
                im0 = max(im0, max(max(S[2*j2][0], S[2*j2][1]), max(S[2*j2+1][0], S[2*j2+1][1])));
                im1 = max(im1, max(max(S[2*j2][2], S[2*j2][3]), max(S[2*j2+1][2], S[2*j2+1][3])));
            }
        }
    }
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
    const float nm0 = P_FP8_LOG2 - m0, nm1 = P_FP8_LOG2 - m1;
    float ps0 = 0.0f, ps1 = 0.0f;
    #pragma unroll
    for (int kblk = 0; kblk < 2; ++kblk) {
        uint32_t P[4];
        const int jb = kblk * 4;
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
        asm volatile("" : "+r"(P[0]), "+r"(P[1]), "+r"(P[2]), "+r"(P[3]));
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t vb0, vb1, vb2, vb3;
            nat_v(vb0, vb1, vb2, vb3, v_sm, kblk, dt2, k_sub_row, k_col_bit);
            mma_e4m3_f16_m16n8k32(O[2*dt2][0],   O[2*dt2][1],   P[0], P[1], P[2], P[3], vb0, vb1);
            mma_e4m3_f16_m16n8k32(O[2*dt2+1][0], O[2*dt2+1][1], P[0], P[1], P[2], P[3], vb2, vb3);
        }
    }
    l0 += warp_sum_4(ps0) * (1.0f / P_FP8_SCALE);
    l1 += warp_sum_4(ps1) * (1.0f / P_FP8_SCALE);
}

template <class W> __device__ __forceinline__ void run_some_slice_lowreg(
    const uint32_t Q[4][4], uint32_t O[16][2],
    float sc0, float sc1, float& m0, float& m1, float& l0, float& l1,
    const uint8_t* k_sm, const uint8_t* v_sm, const W& weight, int tid4, int k_sub_row, int k_col_bit
) {
    int32_t S[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { S[j][0]=0; S[j][1]=0; S[j][2]=0; S[j][3]=0; }
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t kb0, kb1, kb2, kb3;
            int kr = j2 * 16 + k_sub_row;
            ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + kr * 128 + ((kk * 2 + k_col_bit) ^ (kr & 7)) * 16);
            mma_s8_m16n8k32(S[2*j2][0], S[2*j2][1], S[2*j2][2], S[2*j2][3],
                            Q[kk][0], Q[kk][1], Q[kk][2], Q[kk][3], kb0, kb1);
            mma_s8_m16n8k32(S[2*j2+1][0], S[2*j2+1][1], S[2*j2+1][2], S[2*j2+1][3],
                            Q[kk][0], Q[kk][1], Q[kk][2], Q[kk][3], kb2, kb3);
        }
    }
    float t0 = -1e30f, t1 = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float z0 = weight(j * 8 + 2 * tid4), z1 = weight(j * 8 + 2 * tid4 + 1);
        t0 = fmaxf(t0, fmaxf(fmaf((float)S[j][0], sc0, z0), fmaf((float)S[j][1], sc0, z1)));
        t1 = fmaxf(t1, fmaxf(fmaf((float)S[j][2], sc1, z0), fmaf((float)S[j][3], sc1, z1)));
    }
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
    const float nm0 = P_FP8_LOG2 - m0, nm1 = P_FP8_LOG2 - m1;
    float ps0 = 0.0f, ps1 = 0.0f;
    #pragma unroll
    for (int kblk = 0; kblk < 2; ++kblk) {
        uint32_t P[4];
        const int jb = kblk * 4;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int j0 = jb + h * 2, j1 = j0 + 1;
            float a0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0 + weight(j0 * 8 + 2 * tid4 + 0))), a1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0 + weight(j0 * 8 + 2 * tid4 + 1)));
            float a2 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0 + weight(j1 * 8 + 2 * tid4 + 0))), a3 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0 + weight(j1 * 8 + 2 * tid4 + 1)));
            ps0 += (a0 + a1) + (a2 + a3);
            P[h * 2] = pack_4xe4m3(a0, a1, a2, a3);
            float b0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1 + weight(j0 * 8 + 2 * tid4 + 0))), b1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1 + weight(j0 * 8 + 2 * tid4 + 1)));
            float b2 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1 + weight(j1 * 8 + 2 * tid4 + 0))), b3 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1 + weight(j1 * 8 + 2 * tid4 + 1)));
            ps1 += (b0 + b1) + (b2 + b3);
            P[h * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
        asm volatile("" : "+r"(P[0]), "+r"(P[1]), "+r"(P[2]), "+r"(P[3]));
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t vb0, vb1, vb2, vb3;
            nat_v(vb0, vb1, vb2, vb3, v_sm, kblk, dt2, k_sub_row, k_col_bit);
            mma_e4m3_f16_m16n8k32(O[2*dt2][0],   O[2*dt2][1],   P[0], P[1], P[2], P[3], vb0, vb1);
            mma_e4m3_f16_m16n8k32(O[2*dt2+1][0], O[2*dt2+1][1], P[0], P[1], P[2], P[3], vb2, vb3);
        }
    }
    l0 += warp_sum_4(ps0) * (1.0f / P_FP8_SCALE);
    l1 += warp_sum_4(ps1) * (1.0f / P_FP8_SCALE);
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
struct Lists4 { int *Next, *KChunk, *KList, *KCount, *GChunk, *GList, *GCount; __half* GRest; float *RU, *RM, *RN; int wide, gwide, room, groom; };      // see parts.h
constexpr int CK = 512, CG = 128;       // entries of a chunk
#ifndef PIECE
#define PIECE 1                          // 4: an entry of KList stands for 4 neighbouring keys, rows 4e .. 4e + 3 of a.K; a tile of 64 keys has 16 entries, free places are -(filled entries)
#endif
constexpr int TE = 64 / PIECE;

// The exact part: all nb blocks of 128 sorted queries of the 8 heads of key head kv. A block loads tiles of 64 keys: sound and text, the keys that one of its four parts wants, the means of the groups that one of them read.
// A part of 32 is a warp; it leaves out the tiles it does not want. Shared memory: ST tiles of keys and values, then 1,024 bytes: 4 slots of 256 B for key list entries, later 2 slots of 512 B for group weights.
// ST=3 (50,176 B -> 2 CTAs/SM, fused-AB run_nat_tight + low-reg run_some_slice_lowreg -> zero spills); ST=2 (33,792 B -> 3 CTAs/SM, low-reg sequential AB in both).
template <bool COMPACT, int ST, bool LOWREG>
DEV void near4_body(const Tables& a, const Lists4& l, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm, const float* __restrict__ Gate,
    const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out, int kv, int out_heads, int head_base) {
  extern __shared__ __align__(128) uint8_t sm[];
  // Derive thread/block indices cheaply from hardware special registers (threadIdx.x / blockIdx.x) & __grid_constant__ `a`
  // inside each phase so ~14 scalar/pointer regs are not pinned live across the inner attention loop.
  u32 QA[4][4], QB[4][4]; float qsc[4];
  {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2;
    const int qb = a.nb - 1 - ((int)blockIdx.x >> 3), hh = (int)blockIdx.x & 7, h = kv * 8 + hh;
    const int* perm0 = Perm + (i64)h * a.n * 128 + qb * 128 + w * 32;
    const int8_t* Qh = Q + (i64)h * a.Tn * 128; const float* Sh = Sq + (i64)h * a.Tn;
    uint8_t* mine = sm + w * 4096;
    U_ for (int it = 0; it < 8; ++it) { const int i = it * 32 + lane, row = i >> 3; *(uint4*)(mine + row * 128 + ((i & 7) ^ (row & 7)) * 16) = *(const uint4*)(Qh + (i64)perm0[row] * 128 + (i & 7) * 16); }
    __syncwarp();
    U_ for (int kk = 0; kk < 4; ++kk) { const int lr = lane & 15, lb = lr + 16; ldmatrix_x4(QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], mine + lr * 128 + ((kk * 2 + (lane >> 4)) ^ (lr & 7)) * 16); ldmatrix_x4(QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], mine + lb * 128 + ((kk * 2 + (lane >> 4)) ^ (lb & 7)) * 16); }
    U_ for (int r = 0; r < 4; ++r) qsc[r] = Sh[perm0[g + r * 8]] * LOG;
  }
  __syncthreads();
  int tk, tiles;
  float mA0, mA1, mB0, mB1, lA0 = 1.f, lA1 = 1.f, lB0 = 1.f, lB1 = 1.f;
  {
    const int qb = a.nb - 1 - ((int)blockIdx.x >> 3), hh = (int)blockIdx.x & 7, h = kv * 8 + hh;
    const i64 blk = (i64)hh * a.nb + qb;
    const int ts0 = (a.T - a.Vn + 63) / 64;
    tk = ts0 + (l.KCount[blk] + TE - 1) / TE;
    tiles = tk + (l.GCount[blk] + 63) / 64;
    mA0 = mA1 = mB0 = mB1 = a.Sink[h] * LOG2E;
  }
  u32 OA[16][2], OB[16][2]; U_ for (int d = 0; d < 16; ++d) OA[d][0] = OA[d][1] = OB[d][0] = OB[d][1] = 0u;
  auto side = [&](int s) { return sm + ST * 16384 + (s & 3) * 256; };
  auto weights = [&](int s) { return sm + ST * 16384 + (s & 1) * 512; };
  // Pack per-stage want (4 bits) and full (7 bits) into compact registers (1 reg for ST=2, 2 regs for ST=3).
  u32 want_bits = (ST == 2) ? ((15u | (64u << 4)) | ((15u | (64u << 4)) << 16)) : 0xfffu;
  u32 full_bits = (64u) | (64u << 7) | (64u << 14);
  auto set_wf = [&](int sl, int wv, int fv) {
    if constexpr (ST == 2) {
      const u32 p = (u32)((wv & 15) | ((fv & 127) << 4));
      want_bits = sl ? ((want_bits & 0xffffu) | (p << 16)) : ((want_bits & 0xffff0000u) | p);
    } else {
      const int ws = sl * 4, fs = sl * 7;
      want_bits = (want_bits & ~(0xfu << ws)) | ((u32)(wv & 15) << ws);
      full_bits = (full_bits & ~(0x7fu << fs)) | ((u32)(fv & 127) << fs);
    }
  };
  auto prep = [&](int s) {
    const int tid = threadIdx.x, ts0 = (a.T - a.Vn + 63) / 64;
    if (s < ts0 || s >= tk || tid >= TE / 4) return;
    const i64 blk = (i64)((int)blockIdx.x & 7) * a.nb + (a.nb - 1 - ((int)blockIdx.x >> 3));
    const int u = s - ts0; cp16(side(s) + tid * 16, l.KList + (i64)l.KChunk[blk * l.wide + u / (CK / TE)] * CK + u % (CK / TE) * TE + tid * 4);
  };
  auto load = [&](int s) {
    if (s < tiles) {
      const int tid = threadIdx.x, sl = (ST == 2) ? (s & 1) : (s % ST), c = tid & 7;
      const int ns0 = a.T - a.Vn, ts0 = (ns0 + 63) / 64;
      const int* e = (const int*)side(s); int j[4];
      const int8_t* pk = s < tk ? (a.K + (i64)kv * a.Tn * 128) : (a.Kb + (i64)kv * a.G * 128);
      const uint8_t* pv = s < tk ? (a.V + (i64)kv * a.Tn * 128) : (a.Vb + (i64)kv * a.G * 128);
      if (s < ts0) {
        U_ for (int i = 0; i < 4; i++) { const int x = s * 64 + (tid >> 3) + i * 16; j[i] = a.Vn + (x < ns0 ? x : 0); }
        set_wf(sl, 15, min(64, ns0 - s * 64));
      } else if (s < tk) {
        U_ for (int i = 0; i < 4; i++) { const int r = (tid >> 3) + i * 16, x = e[r / PIECE]; j[i] = x < 0 ? 0 : (x & 0xffffff) * PIECE + r % PIECE; }
        const int last = e[TE - 1];
        set_wf(sl, (e[0] >> 24) & 15, last < 0 ? -last * PIECE : 64);
      } else {
        const i64 blk = (i64)((int)blockIdx.x & 7) * a.nb + (a.nb - 1 - ((int)blockIdx.x >> 3));
        const int u = s - tk, fn = min(64, l.GCount[blk] - u * 64);
        const i64 at = (i64)l.GChunk[blk * l.gwide + u / (CG / 64)] * CG + u % (CG / 64) * 64;
        set_wf(sl, 15, fn);
        if (tid < 32) cp16(weights(s) + tid * 16, l.GRest + (at + tid * 2) * 4);
        U_ for (int i = 0; i < 4; i++) { const int x = (tid >> 3) + i * 16; j[i] = x < fn ? (l.GList[at + x] & 0xffffff) : 0; }
      }
#ifdef ONLY_MULT      // for timing: chosen keys are not loaded, whatever lies there is used
      if (s < ts0 || s >= tk)
#endif
      U_ for (int i = 0; i < 4; i++) { const int row = (tid >> 3) + i * 16; uint8_t* dst = sm + sl * 16384 + row * 128 + (c ^ (row & 7)) * 16; cp16(dst, pk + (i64)j[i] * 128 + c * 16); cp16(dst + 8192, pv + (i64)j[i] * 128 + c * 16); }
    }
    prep(s + 2); commit();
  };
  if ((a.T - a.Vn + 63) / 64 < 2) { prep(0); prep(1); commit(); waitg<0>(); __syncthreads(); }
  load(0); load(1);
  for (int s = 0; s < tiles; ++s) {
    waitg<1>(); __syncthreads();
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, t4 = lane & 3;
    const int k_sub_row = ((lane >> 4) << 3) | (lane & 7), k_col_bit = (lane >> 3) & 1;
    const int sl = (ST == 2) ? (s & 1) : (s % ST);
    const uint8_t* p = sm + sl * 16384;
    const int w_s = (ST == 2) ? ((want_bits >> (sl * 16)) & 15) : ((want_bits >> (sl * 4)) & 15);
    const int n   = (ST == 2) ? ((want_bits >> (sl * 16 + 4)) & 127) : ((full_bits >> (sl * 7)) & 127);
#ifdef ONLY_LOAD      // for timing: chosen keys are loaded but not used
    if (s < (a.T - a.Vn + 63) / 64 || s >= tk)
#endif
    if (w_s >> w & 1) {
      if (s < tk && n == 64) {
        const float ksc = a.Sk[kv];
        if constexpr (LOWREG) {
          run_nat_slice_lowreg(QA, OA, qsc[0] * ksc, qsc[1] * ksc, mA0, mA1, lA0, lA1, p, p + 8192, k_sub_row, k_col_bit);
          run_nat_slice_lowreg(QB, OB, qsc[2] * ksc, qsc[3] * ksc, mB0, mB1, lB0, lB1, p, p + 8192, k_sub_row, k_col_bit);
        } else {
          run_nat_tight(QA, QB, OA, OB, qsc, mA0, mA1, lA0, lA1, mB0, mB1, lB0, lB1, p, p + 8192, ksc, k_sub_row, k_col_bit);
        }
      } else {
        const __half* z = s < tk ? nullptr : (const __half*)weights(s) + w;
        const float ksc = s < tk ? a.Sk[kv] : a.Skb[kv];
        auto weight = [&](int x) { return x >= n ? -1e9f : z ? __half2float(z[x * 4]) : 0.f; };
        run_some_slice_lowreg(QA, OA, qsc[0] * ksc, qsc[1] * ksc, mA0, mA1, lA0, lA1, p, p + 8192, weight, t4, k_sub_row, k_col_bit);
        run_some_slice_lowreg(QB, OB, qsc[2] * ksc, qsc[3] * ksc, mB0, mB1, lB0, lB1, p, p + 8192, weight, t4, k_sub_row, k_col_bit);
      }
    }
    __syncthreads(); load(s + 2);
  }
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int qb = a.nb - 1 - ((int)blockIdx.x >> 3), hh = (int)blockIdx.x & 7, h = kv * 8 + hh;
  const i64 blk = (i64)hh * a.nb + qb, part = blk * 4 + w;
  const int* perm = Perm + (i64)h * a.n * 128 + qb * 128 + w * 32;
  const float sink = a.Sink[h] * LOG2E;
  U_ for (int r = 0; r < 4; ++r) {
    const int R = perm[g + r * 8];
    const float m = r == 0 ? mA0 : r == 1 ? mA1 : r == 2 ? mB0 : mB1, l0 = r == 0 ? lA0 : r == 1 ? lA1 : r == 2 ? lB0 : lB1, rel = ex2(l.RU[part] - m), L = l0 + l.RM[part] * rel, gate = 1.f / (1.f + __expf(-Gate[(i64)R * 64 + h])), inv = gate / L, near = gate * (1.f - ex2(sink - m) / L);
    uint16_t* o = Out + (COMPACT ? ((i64)R * out_heads + (h - head_base)) : ((i64)R * 64 + h)) * 128;
    U_ for (int d = 0; d < 16; ++d) {
      const float2 f = __half22float2(*reinterpret_cast<__half2*>(r < 2 ? &OA[d][r] : &OB[d][r - 2])); const int d0 = (d >> 1) * 16 + (d & 1) + 4 * t4; const float x[2] = {f.x / P_FP8_SCALE, f.y / P_FP8_SCALE};
      U_ for (int i = 0; i < 2; i++) { const int e = d0 + 2 * i; u32 u = __float_as_uint((x[i] + l.RN[part * 128 + e] * rel) * inv * Vs[kv * 128 + e] + near * Mu[kv * 128 + e]); u += 0x7fff + ((u >> 16) & 1); o[e] = u >> 16; }
    }
  }
}

#ifndef MAMAD07
extern "C" __global__ __launch_bounds__(128, 2) void near4(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm, const float* __restrict__ Gate,
    const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out, int kv) {
  near4_body<false, 3, false>(a, l, Q, Sq, Perm, Gate, Vs, Mu, Out, kv, 64, 0);
}

// Compact per-KV-group output variant: writes Out[R, (h - head_base) * 128 ..] with row stride out_heads * 128 (bit-exact with near4).
extern "C" __global__ __launch_bounds__(128, 2) void near4_kv(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm, const float* __restrict__ Gate,
    const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out, int kv, int out_heads, int head_base) {
  near4_body<true, 3, false>(a, l, Q, Sq, Perm, Gate, Vs, Mu, Out, kv, out_heads, head_base);
}

// 3-CTA/SM occupancy variant (ST=2, 33,792 B SMEM, <=168 regs/thread -> +50% warps/SM to hide scattered cp.async gather latency; 100% bit-exact with near4_kv).
extern "C" __global__ __launch_bounds__(128, 3) void near4_kv_3cta(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm, const float* __restrict__ Gate,
    const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out, int kv, int out_heads, int head_base) {
  near4_body<true, 2, true>(a, l, Q, Sq, Perm, Gate, Vs, Mu, Out, kv, out_heads, head_base);
}

// ---- Bit-exact fused Mamad-Attn pipeline helper kernels ---------------------------------------------------------------------------------

// 1-pass H256 + row amax + INT8 quantization directly from compact [V, 1024] BF16 into strided x8[V, 8192] & s8[V, 8] for KV group `kv`.
// Uses explicit IEEE round-to-nearest-even intrinsics so output is 0-ULP bit-exact with Triton _quant_blocks_k even under -use_fast_math.
// Grid: V CTAs of 128 threads (4 warps; 1 warp = one 256-feature H256 block, 8 features/lane).
extern "C" __global__ __launch_bounds__(128) void quant_kv_strided(
    const uint16_t* __restrict__ X, int8_t* __restrict__ XQ, float* __restrict__ SX, int V, int kv) {
  const i64 row = blockIdx.x;
  if (row >= V) return;
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const uint4 raw = *(const uint4*)(X + row * 1024 + w * 256 + l * 8);
  const u32 uw[4] = {raw.x, raw.y, raw.z, raw.w};
  float v[8];
  U_ for (int i = 0; i < 4; ++i) {
    v[2 * i]     = __uint_as_float((uw[i] & 0xffffu) << 16);
    v[2 * i + 1] = __uint_as_float(uw[i] & 0xffff0000u);
  }
  // Stage 1 (stride 64): xor 8, 16, 24
  U_ for (int e = 0; e < 8; ++e) {
    float p01 = __fadd_rn(v[e], __shfl_xor_sync(~0u, v[e], 8));
    float s   = __fadd_rn(p01, __shfl_xor_sync(~0u, p01, 16));
    float fl  = __shfl_xor_sync(~0u, v[e], 24);
    v[e] = __fsub_rn(s, 2.0f * fl);
  }
  // Stage 2 (stride 16): xor 2, 4, 6
  U_ for (int e = 0; e < 8; ++e) {
    float p01 = __fadd_rn(v[e], __shfl_xor_sync(~0u, v[e], 2));
    float s   = __fadd_rn(p01, __shfl_xor_sync(~0u, p01, 4));
    float fl  = __shfl_xor_sync(~0u, v[e], 6);
    v[e] = __fsub_rn(s, 2.0f * fl);
  }
  // Stage 3 (stride 4): c and c+4 across lane ^ 1
  U_ for (int c = 0; c < 4; ++c) {
    float ph = __fadd_rn(v[c], v[c + 4]);
    float s  = __fadd_rn(ph, __shfl_xor_sync(~0u, ph, 1));
    float o0 = __shfl_xor_sync(~0u, v[c], 1);
    float o1 = __shfl_xor_sync(~0u, v[c + 4], 1);
    v[c]     = __fsub_rn(s, 2.0f * o1);
    v[c + 4] = __fsub_rn(s, 2.0f * o0);
  }
  // Stage 4 (stride 1): local H4 + exact * 0.0625f
  float am = 0.0f;
  U_ for (int off = 0; off < 8; off += 4) {
    float a = v[off], b = v[off + 1], c = v[off + 2], d = v[off + 3];
    float s = __fadd_rn(__fadd_rn(a, b), __fadd_rn(c, d));
    v[off]     = __fsub_rn(s, 2.0f * d) * 0.0625f;
    v[off + 1] = __fsub_rn(s, 2.0f * c) * 0.0625f;
    v[off + 2] = __fsub_rn(s, 2.0f * b) * 0.0625f;
    v[off + 3] = __fsub_rn(s, 2.0f * a) * 0.0625f;
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[off]), fabsf(v[off + 1])), fmaxf(fabsf(v[off + 2]), fabsf(v[off + 3]))));
  }
  U_ for (int step = 16; step >= 1; step >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, step));
  __shared__ float wmax[4];
  if (l == 0) wmax[w] = am;
  __syncthreads();
  const float row_max = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
  const float sc = __fdiv_rn(fmaxf(row_max, 1e-30f), 127.0f);
  const float inv = __fdiv_rn(1.0f, sc);
  if (tid == 0) SX[row * 8 + kv] = sc;
  u32 lo = 0u, hi = 0u;
  U_ for (int e = 0; e < 4; ++e) {
    int q0 = max(-128, min(127, __float2int_rn(__fmul_rn(v[e], inv))));
    int q1 = max(-128, min(127, __float2int_rn(__fmul_rn(v[e + 4], inv))));
    lo |= ((u32)(q0 & 0xff)) << (e * 8);
    hi |= ((u32)(q1 & 0xff)) << (e * 8);
  }
  *(uint2*)(XQ + row * 8192 + kv * 1024 + w * 256 + l * 8) = make_uint2(lo, hi);
}

// Direct BF16 x BF16 -> FP32 Tensor Core LoRA down-projection for one KV group (K=1024, zero padding, zero temp buffers).
// X: [V, 1024] BF16; A: [R, 8192] BF16 (reads slice kv*1024..(kv+1)*1024); Low: [T, R] FP32 (R multiple of 32).
// Grid: cdiv(V, 64) * (R / 32) CTAs of 128 threads (4 warps; BM=64, BN=32, BK=64).
extern "C" __global__ __launch_bounds__(128) void lora_down_kv_add(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ A, float* __restrict__ Low,
    int V, int R, int kv, int add) {
  __shared__ __align__(16) uint16_t smX[64][72];
  __shared__ __align__(16) uint16_t smA[32][72];
  const int n_tiles = R >> 5;
  const int n_blk = (int)blockIdx.x % n_tiles, m_blk = (int)blockIdx.x / n_tiles;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  float acc[4][4];
  U_ for (int nt = 0; nt < 4; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  for (int k0 = 0; k0 < 1024; k0 += 64) {
    U_ for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tid, r = idx >> 3, c8 = (idx & 7) * 8, gr = m_blk * 64 + r;
      *(uint4*)(&smX[r][c8]) = (gr < V) ? *(const uint4*)(X + (i64)gr * 1024 + k0 + c8) : make_uint4(0, 0, 0, 0);
    }
    U_ for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tid, r = idx >> 3, c8 = (idx & 7) * 8, gr = n_blk * 32 + r;
      *(uint4*)(&smA[r][c8]) = *(const uint4*)(A + (i64)gr * 8192 + kv * 1024 + k0 + c8);
    }
    __syncthreads();
    U_ for (int kk = 0; kk < 4; ++kk) {
      const int k_off = kk * 16 + t4 * 2;
      const u32 a0 = *(const u32*)(&smX[w * 16 + g    ][k_off]);
      const u32 a1 = *(const u32*)(&smX[w * 16 + g + 8][k_off]);
      const u32 a2 = *(const u32*)(&smX[w * 16 + g    ][k_off + 8]);
      const u32 a3 = *(const u32*)(&smX[w * 16 + g + 8][k_off + 8]);
      U_ for (int nt = 0; nt < 4; ++nt) {
        const u32 b0 = *(const u32*)(&smA[nt * 8 + g][k_off]);
        const u32 b1 = *(const u32*)(&smA[nt * 8 + g][k_off + 8]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }
  const int r0 = m_blk * 64 + w * 16 + g, r1 = r0 + 8;
  U_ for (int nt = 0; nt < 4; ++nt) {
    const int c0 = n_blk * 32 + nt * 8 + t4 * 2;
    if (r0 < V) {
      float* p = Low + (i64)r0 * R + c0;
      if (add) { p[0] += acc[nt][0]; p[1] += acc[nt][1]; } else { p[0] = acc[nt][0]; p[1] = acc[nt][1]; }
    }
    if (r1 < V) {
      float* p = Low + (i64)r1 * R + c0;
      if (add) { p[0] += acc[nt][2]; p[1] += acc[nt][3]; } else { p[0] = acc[nt][2]; p[1] = acc[nt][3]; }
    }
  }
}

// Fused H128 rotation + scale + clamp + _swap store for pack_keys: [H, T, 128] BF16 -> [H, Tn, 128] INT8 (zeroing T..Tn-1).
// Grid: H * (Tn / 4) CTAs of 128 threads (4 warps; 1 warp = 1 row of 128 features, 4 features/lane).
extern "C" __global__ __launch_bounds__(128) void pack_keys_swapped(
    const uint16_t* __restrict__ K, const float* __restrict__ scale_ptr, int8_t* __restrict__ Out, int T, int Tn) {
  const int tiles = Tn >> 2, h = (int)blockIdx.x / tiles, w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const int r = ((int)blockIdx.x % tiles) * 4 + w;
  if (r >= T) {
    *(u32*)(Out + ((i64)h * Tn + r) * 128 + l * 4) = 0u;
    return;
  }
  const uint2 raw = *(const uint2*)(K + ((i64)h * T + r) * 128 + l * 4);
  float v[4] = {
    __uint_as_float((raw.x & 0xffffu) << 16),
    __uint_as_float(raw.x & 0xffff0000u),
    __uint_as_float((raw.y & 0xffffu) << 16),
    __uint_as_float(raw.y & 0xffff0000u)
  };
  // Stage 1 (stride 32): xor 8, 16, 24
  U_ for (int e = 0; e < 4; ++e) {
    float p01 = __fadd_rn(v[e], __shfl_xor_sync(~0u, v[e], 8));
    float s   = __fadd_rn(p01, __shfl_xor_sync(~0u, p01, 16));
    float fl  = __shfl_xor_sync(~0u, v[e], 24);
    v[e] = __fsub_rn(s, 2.0f * fl);
  }
  // Stage 2 (stride 8): xor 2, 4, 6
  U_ for (int e = 0; e < 4; ++e) {
    float p01 = __fadd_rn(v[e], __shfl_xor_sync(~0u, v[e], 2));
    float s   = __fadd_rn(p01, __shfl_xor_sync(~0u, p01, 4));
    float fl  = __shfl_xor_sync(~0u, v[e], 6);
    v[e] = __fsub_rn(s, 2.0f * fl);
  }
  // Stage 3 (stride 2): c and c+2 across lane ^ 1
  U_ for (int c = 0; c < 2; ++c) {
    float ph = __fadd_rn(v[c], v[c + 2]);
    float s  = __fadd_rn(ph, __shfl_xor_sync(~0u, ph, 1));
    float o0 = __shfl_xor_sync(~0u, v[c], 1);
    float o1 = __shfl_xor_sync(~0u, v[c + 2], 1);
    v[c]     = __fsub_rn(s, 2.0f * o1);
    v[c + 2] = __fsub_rn(s, 2.0f * o0);
  }
  // Stage 4 (stride 1): H2 local
  U_ for (int off = 0; off < 4; off += 2) {
    float a = v[off], b = v[off + 1];
    v[off]     = __fadd_rn(a, b);
    v[off + 1] = __fsub_rn(a, b);
  }
  const float sc = scale_ptr[0];
  u32 packed = 0u;
  U_ for (int e = 0; e < 4; ++e) {
    int q = max(-127, min(127, __float2int_rn(__fdiv_rn(__fmul_rn(v[e], 0.08838834764831845f), sc))));
    packed |= ((u32)(q & 0xff)) << (e * 8);
  }
  const int dst_col = ((l >> 2) ^ (r & 7)) * 16 + (l & 3) * 4;
  *(u32*)(Out + ((i64)h * Tn + r) * 128 + dst_col) = packed;
}

// Per-(head, feature) abs-max reduction for pack_values (zero [H, T, 128] temp allocation; bit-exact with v.abs().amax(1)).
// Scale must be initialized to 1e-30f before launch. Grid: H * 64 CTAs of 128 threads.
extern "C" __global__ __launch_bounds__(128) void pack_values_amax(
    const uint16_t* __restrict__ V, float* __restrict__ Scale, int T) {
  const int h = (int)blockIdx.x >> 6, chunk = (int)blockIdx.x & 63, d = threadIdx.x;
  const int r0 = (int)((i64)T * chunk / 64), r1 = (int)((i64)T * (chunk + 1) / 64);
  const uint16_t* base = V + (i64)h * T * 128 + d;
  float am = 1e-30f;
  for (int r = r0; r < r1; ++r) {
    float x = __uint_as_float(((u32)base[(i64)r * 128]) << 16);
    am = fmaxf(am, fabsf(x));
  }
  atomicMax((int*)(Scale + h * 128 + d), __float_as_int(am));
}

// Fused scale + round + _swap store for pack_values: [H, T, 128] BF16 -> [H, Tn, 128] INT8 (zeroing T..Tn-1).
// Bit-exact (0-ULP IEEE __fdiv_rn + __float2int_rn) with (v[h].float() / scale[h]).round_().to(int8) + _swap.
// Grid: H * (Tn / 32) CTAs of 128 threads.
extern "C" __global__ __launch_bounds__(128) void pack_values_swapped(
    const uint16_t* __restrict__ V, const float* __restrict__ Scale, int8_t* __restrict__ Out, int T, int Tn) {
  const int tiles = Tn >> 5, h = (int)blockIdx.x / tiles, r0 = ((int)blockIdx.x % tiles) * 32, d = threadIdx.x;
  const float sc = Scale[h * 128 + d];
  const int col_hi = d >> 4, col_lo = d & 15;
  const uint16_t* vbase = V + (i64)h * T * 128 + d;
  int8_t* obase = Out + (i64)h * Tn * 128;
  for (int i = 0; i < 32; ++i) {
    const int r = r0 + i;
    if (r < T) {
      float x = __uint_as_float(((u32)vbase[(i64)r * 128]) << 16);
      int q = max(-127, min(127, __float2int_rn(__fdiv_rn(x, sc))));
      obase[(i64)r * 128 + ((col_hi ^ (r & 7)) * 16 + col_lo)] = (int8_t)q;
    } else {
      obase[(i64)r * 128 + d] = 0;
    }
  }
}

// Fused norm + 0.5*log2 + transpose epilogue for value_sizes: Y [8, M, 256] BF16 -> Dst [64, Tn] FP32 at column offset `a`.
// Uses FP64 log2 for exact IEEE log2f immunity to -use_fast_math, with 100% coalesced reads and writes via 1 KB SMEM transpose.
// Grid: 8 * cdiv(M, 32) CTAs of 256 threads (8 warps = 8 query heads per KV head).
extern "C" __global__ __launch_bounds__(256) void vsizes_epilogue(
    const uint16_t* __restrict__ Y, float* __restrict__ Dst, int a, int M, int Tn) {
  __shared__ float sm[8][32];
  const int blocks = (M + 31) >> 5, h_kv = (int)blockIdx.x / blocks, r0 = ((int)blockIdx.x % blocks) * 32;
  const int hh = threadIdx.x >> 5, lane = threadIdx.x & 31, n_rows = min(32, M - r0);
  if (n_rows <= 0) return;
  for (int r = 0; r < n_rows; ++r) {
    float x = __uint_as_float(((u32)Y[((i64)h_kv * M + r0 + r) * 256 + threadIdx.x]) << 16);
    float sq = __fmul_rn(x, x);
    U_ for (int step = 16; step >= 1; step >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(~0u, sq, step));
    if (lane == 0) sm[hh][r] = (float)(0.5 * log2((double)fmaxf(sq, 1e-30f)));
  }
  __syncthreads();
  if (lane < n_rows) Dst[(i64)(h_kv * 8 + hh) * Tn + a + r0 + lane] = sm[hh][lane];
}
#endif
