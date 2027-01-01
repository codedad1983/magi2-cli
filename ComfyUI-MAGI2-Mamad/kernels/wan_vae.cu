// The parts of the fast Wan 2.2 VAE around its convolutions (engine/fast_vae.py), 16 bits, channels last.
// norm_C_16, norm_C_8: a + b, RMS norm over the C channels, SiLU, and the result with 16 or 8 bits, all in one pass over the memory.
// a may come from the enlarging convolution, which gives the four halves of a 2 x 2 block as channels ("up").
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

static __device__ __forceinline__ void load8_fp16(const __half* p, float v[8]) {
    uint4 q = *reinterpret_cast<const uint4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&q);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

static __device__ __forceinline__ void save8_fp16(__half* p, const float v[8]) {
    uint4 q;
    __half2* h = reinterpret_cast<__half2*>(&q);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        h[i] = __float22half2_rn(make_float2(v[2 * i], v[2 * i + 1]));
    }
    *reinterpret_cast<uint4*>(p) = q;
}

static __device__ __forceinline__ void save8_fp8(uint8_t* p, const float v[8]) {
    uint2 q;
    __nv_fp8x2_e4m3* f8 = reinterpret_cast<__nv_fp8x2_e4m3*>(&q);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        f8[i] = __nv_fp8x2_e4m3(make_float2(fminf(fmaxf(v[2 * i], -448.f), 448.f),
                                            fminf(fmaxf(v[2 * i + 1], -448.f), 448.f)));
    }
    *reinterpret_cast<uint2*>(p) = q;
}

static __device__ __forceinline__ void load8_f32(const float* p, float out[8]) {
    const float4* p4 = reinterpret_cast<const float4*>(p);
    float4 a = p4[0], b = p4[1];
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

struct FusedNormArgs {
    const __half* a;
    const __half* b;
    __half* sum;
    void* out;                // __half* (fp8_out==0) or uint8_t* (fp8_out==1)
    const float* gamma;       // [C] optional RMSNorm weight
    const float* inv_d_scale; // [C] optional SmoothQuant (1/d[c]) * (448/act_bound) for fp8_out
    int64_t pixels;
    int T, H, W, before;
    float eps;
    int act;                  // 0=none, 1=SiLU, 2=ReLU
    int up;                   // 1 if `a` is polyphase [T, H/2+1, W/2+1, 4*C]
};

template <int C, int LANES, int ITERS, bool FP8_OUT>
static __device__ __forceinline__ void norm(const FusedNormArgs& p) {
    const int64_t id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t pixel = id / LANES;
    const int lane = threadIdx.x & (LANES - 1);
    const bool valid = pixel < p.pixels;
    const int64_t at = valid ? pixel : (p.pixels - 1);
    const int64_t HW = (int64_t)p.H * p.W;

    const __half* a_ptr = p.a + at * C;
    if (p.up) {
        const int t = (int)(at / HW);
        const int64_t yx = at - (int64_t)t * HW;
        const int y = (int)(yx / p.W), x = (int)(yx % p.W);
        const int qy = y & 1, qx = x & 1;
        const int h1 = p.H / 2 + 1, w1 = p.W / 2 + 1;
        a_ptr = p.a + ((((int64_t)t * h1 + (y >> 1) + qy) * w1 + (x >> 1) + qx) * 4 + (qy << 1) + qx) * C;
    }

    float v[ITERS][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int c = (i * LANES + lane) * 8;
        load8_fp16(a_ptr + c, v[i]);
        if (p.b) {
            float bv[8];
            load8_fp16(p.b + at * C + c, bv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[i][k] += bv[k];
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum_sq += v[i][k] * v[i][k];
    }

    #pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off, LANES);
    }
    if (!valid) return;

    const float inv_rms = rsqrtf(sum_sq / (float)C + p.eps);
    const int64_t dst_pix = at + (int64_t)p.before * HW;

    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int c = (i * LANES + lane) * 8;
        if (p.sum) save8_fp16(p.sum + at * C + c, v[i]);
        if (p.out) {
            float g[8], sc[8];
            if (p.gamma) load8_f32(p.gamma + c, g);
            if constexpr (FP8_OUT) {
                if (p.inv_d_scale) load8_f32(p.inv_d_scale + c, sc);
            }
            float o[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float q = v[i][k] * inv_rms;
                if (p.gamma) q *= g[k];
                if (p.act == 1) q = q / (1.0f + __expf(-q));
                else if (p.act == 2) q = fmaxf(q, 0.0f);
                if constexpr (FP8_OUT) {
                    if (p.inv_d_scale) q *= sc[k];
                }
                o[k] = q;
            }
            if constexpr (FP8_OUT) {
                save8_fp8(reinterpret_cast<uint8_t*>(p.out) + dst_pix * C + c, o);
            } else {
                save8_fp16(reinterpret_cast<__half*>(p.out) + dst_pix * C + c, o);
            }
        }
    }
}


#define NORM(C, LANES, ITERS, NAME, FP8) \
extern "C" __global__ void NAME(const __half* a, const __half* b, __half* sum, void* out, const float* gamma, const float* inv, int T, int H, int W, int before, int act, int up) { \
    norm<C, LANES, ITERS, FP8>(FusedNormArgs{a, b, sum, out, gamma, inv, (int64_t)T * H * W, T, H, W, before, 1e-20f, act, up}); }
#define BOTH(C, LANES, ITERS) NORM(C, LANES, ITERS, norm_##C##_16, false) NORM(C, LANES, ITERS, norm_##C##_8, true)
BOTH(160, 4, 5) BOTH(256, 32, 1) BOTH(320, 8, 5) BOTH(512, 32, 2) BOTH(640, 16, 5) BOTH(1024, 32, 4)

extern "C" __global__ void pad2(const __half* x, __half* y, int n, int H, int W, int C,
                            int parts, int drop, int top, int left, int H2, int W2) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int V = C / 8, c = (int)(i % V);
    const int64_t p = i / V;
    const int x2 = (int)(p % W2), y2 = (int)((p / W2) % H2), t = (int)(p / (W2 * H2)) + drop;
    const int h = y2 - top, w = x2 - left;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (h >= 0 && h < H && w >= 0 && w < W) {
        v = *reinterpret_cast<const uint4*>(
            x + (((int64_t)(t / parts) * H + h) * W + w) * C * parts + (t % parts) * C + c * 8);
    }
    reinterpret_cast<uint4*>(y)[i] = v;
}

extern "C" __global__ void dup(const __half* x, __half* y, int n, int H, int W, int C, int time, int drop, int half) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int V = C / 8, c = (int)((i % V) * 8);
    const int64_t p = i / V;
    const int W2 = 2 * W, H2 = 2 * H, x2 = (int)(p % W2), y2 = (int)((p / W2) % H2);
    const int t = (int)((p / (W2 * H2) + drop) / time);
    const __half* a = x + (((int64_t)t * H + (y2 >> 1)) * W + (x2 >> 1)) * C * (half ? 2 : 1);
    __half* o = y + i * 8;
    if (!half) {
        *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(a + c);
        return;
    }
    alignas(16) __half tmp[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) tmp[k] = a[2 * (c + k) + (y2 & 1)];
    *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(tmp);
}

extern "C" __global__ void avg2(const __half* x, __half* y, int n, int H, int W, int C, int pair, int lead) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int V = C / 8, c = (int)((i % V) * 8);
    const int64_t p = i / V;
    const int h = H / 2, w = W / 2, x1 = (int)(p % w), y1 = (int)((p / w) % h), t = (int)(p / (w * h));
    float m[2][8] = {};
    for (int f = 0; f < (pair ? 2 : 1); ++f) {
        const int from = pair ? (2 * t + f - lead) : t;
        if (from < 0) continue;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float v[8];
            load8_fp16(x + (((int64_t)from * H + 2 * y1 + (q >> 1)) * W + 2 * x1 + (q & 1)) * C + c, v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) m[f][k] += v[k] * 0.25f;
        }
    }
    if (!pair) { save8_fp16(y + p * C + c, m[0]); return; }
    float o[2][8];
    #pragma unroll
    for (int k = 0; k < 16; ++k) o[k >> 3][k & 7] = m[k & 1][k >> 1];
    save8_fp16(y + p * 2 * C + 2 * c, o[0]);
    save8_fp16(y + p * 2 * C + 2 * c + 8, o[1]);
}

template <typename Out>
static __device__ __forceinline__ void rgb(const __half* x, Out* y, int n, int W) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t row = i / W;
    const int w = (int)(i % W);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                const float v = fminf(fmaxf(__half2float(x[i * 12 + c * 4 + r * 2 + d]) * 0.5f + 0.5f, 0.0f), 1.0f);
                const int64_t px = (row * 2 + d) * (int64_t)(2 * W) + 2 * w + r;
                if constexpr (sizeof(Out) == 1) y[px * 3 + c] = (Out)(v * 255.0f + 0.5f);
                else if constexpr (sizeof(Out) == 2) y[px * 3 + c] = __float2half_rn(v);
                else y[px * 3 + c] = v;
            }
        }
    }
}

extern "C" __global__ void rgb_16(const __half* x, __half* y, int n, int W) { rgb<__half>(x, y, n, W); }
extern "C" __global__ void rgb_32(const __half* x, float* y, int n, int W) { rgb<float>(x, y, n, W); }
