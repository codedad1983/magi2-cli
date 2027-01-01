// Mamad-Attn 0.7: near4 of mamad_near.cu for several key heads in one launch. Every block sees every group in its own order; nothing is left at the mean query.
#define MAMAD07
#include "mamad_near.cu"
#define BX ((int)blockIdx.x % (8 * a.nb))

template <bool COMPACT, int ST, bool LOWREG>
DEV void near7_body(const Tables& a, const Lists4& l, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm, const float* __restrict__ Gate,
    const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out, int kv, int out_heads, int head_base) {
  extern __shared__ __align__(128) uint8_t sm[];
  u32 QA[4][4], QB[4][4]; float qsc[4];
  {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2;
    const int qb = a.nb - 1 - (BX >> 3), hh = BX & 7, h = kv * 8 + hh;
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
    const int qb = a.nb - 1 - (BX >> 3), hh = BX & 7, h = kv * 8 + hh;
    const i64 blk = (i64)h * a.nb + qb;
    const int ts0 = (a.T - a.Vn + 63) / 64;
    tk = ts0 + (l.KCount[blk] + TE - 1) / TE;
    tiles = tk + (a.Vn / 32 + 63) / 64;
    mA0 = mA1 = mB0 = mB1 = a.Sink[h] * LOG2E;
  }
  u32 OA[16][2], OB[16][2]; U_ for (int d = 0; d < 16; ++d) OA[d][0] = OA[d][1] = OB[d][0] = OB[d][1] = 0u;
  auto side = [&](int s) { return sm + ST * 16384 + (s & 3) * 256; };
  auto weights = [&](int s) { return sm + ST * 16384 + (s & 1) * 512; };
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
    const i64 blk = (i64)(kv * 8 + (BX & 7)) * a.nb + (a.nb - 1 - (BX >> 3));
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
        const i64 blk = (i64)(kv * 8 + (BX & 7)) * a.nb + (a.nb - 1 - (BX >> 3));
        const int u = s - tk, fn = min(64, a.Vn / 32 - u * 64);
        const i64 at = blk * a.G + u * 64;
        set_wf(sl, 15, fn);
        if (tid < 32) cp16(weights(s) + tid * 16, l.GRest + (at + tid * 2) * 4);
        U_ for (int i = 0; i < 4; i++) { const int x = (tid >> 3) + i * 16; j[i] = x < fn ? (u * 64 + x) : 0; }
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
  const int qb = a.nb - 1 - (BX >> 3), hh = BX & 7, h = kv * 8 + hh;
  const i64 blk = (i64)h * a.nb + qb;
  const int* perm = Perm + (i64)h * a.n * 128 + qb * 128 + w * 32;
  const float sink = a.Sink[h] * LOG2E;
  U_ for (int r = 0; r < 4; ++r) {
    const int R = perm[g + r * 8];
    const float m = r == 0 ? mA0 : r == 1 ? mA1 : r == 2 ? mB0 : mB1, l0 = r == 0 ? lA0 : r == 1 ? lA1 : r == 2 ? lB0 : lB1, L = l0, gate = 1.f / (1.f + __expf(-Gate[(i64)R * 64 + h])), inv = gate / L, near = gate * (1.f - ex2(sink - m) / L);
    uint16_t* o = Out + (COMPACT ? ((i64)R * out_heads + (h - head_base)) : ((i64)R * 64 + h)) * 128;
    U_ for (int d = 0; d < 16; ++d) {
      const float2 f = __half22float2(*reinterpret_cast<__half2*>(r < 2 ? &OA[d][r] : &OB[d][r - 2])); const int d0 = (d >> 1) * 16 + (d & 1) + 4 * t4; const float x[2] = {f.x / P_FP8_SCALE, f.y / P_FP8_SCALE};
      U_ for (int i = 0; i < 2; i++) { const int e = d0 + 2 * i; u32 u = __float_as_uint(x[i] * inv * Vs[kv * 128 + e] + near * Mu[kv * 128 + e]); u += 0x7fff + ((u >> 16) & 1); o[e] = u >> 16; }
    }
  }
}

// Lists of all 64 heads: KChunk [64 * nb, wide], KCount [64 * nb], GRest [64 * nb, G, 4]. A launch does the key heads from kv0 on, 8 * nb blocks each.
extern "C" __global__ __launch_bounds__(128, 2) void near7(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm, const float* __restrict__ Gate,
    const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out, int kv0) {
  near7_body<false, 3, false>(a, l, Q, Sq, Perm, Gate, Vs, Mu, Out, kv0 + blockIdx.x / (8 * a.nb), 64, 0);
}
