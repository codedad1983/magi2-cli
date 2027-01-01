// Attention for clips in pieces, RTX 50: the queries of one piece with the keys and values of all (kernels.attend_part). The same steps as attn.cu, faster in three ways:
//   16 warps in a block instead of 8, so that more of the card works at once;
//   the sums are kept as floats, which cost less than whole numbers and their conversion. So the last digits may differ from attn.cu;
//   all heads and rows that share keys and values run side by side (grid: rows and heads x groups of keys), so that these are read once from the card's memory.
#include <cstdint>

#define U_ _Pragma("unroll")
#define DEV static __device__ __forceinline__

namespace {

typedef uint32_t u32;
typedef int64_t i64;

template <bool V>
struct BoolTag { static constexpr bool value = V; };

constexpr float kLogScale = 0.08838834764831845f * 1.4426950408889634f;  // log2(e) / sqrt(128)
constexpr float kLog2e    = 1.4426950408889634f;
constexpr float kMagicF32 = 12582912.0f;  // 1.5 * 2^23 (0x4B400000)

DEV u32 sm(const void* p) {
  return static_cast<u32>(__cvta_generic_to_shared(p));
}

DEV void st_shared_u32x2(u32 addr, u32 a, u32 b) {
  asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(a), "r"(b) : "memory");
}

DEV void st_shared_f32x2(u32 addr, float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}

DEV void ld_shared_f32x2(u32 addr, float& a, float& b) {
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(a), "=f"(b) : "r"(addr));
}

DEV void ld_shared_u32x4(u32 addr, u32 P[4]) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(P[0]), "=r"(P[1]), "=r"(P[2]), "=r"(P[3]) : "r"(addr));
}

DEV void mma_ss(int* c, const u32* a, const u32* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

DEV void mma_us(int* c, const u32* a, const u32* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

DEV void ldm4(u32* r, u32 p) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(p));
}

DEV u32 prmt(u32 a, u32 b, u32 c) {
  u32 y;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(c));
  return y;
}

DEV u32 dp4a_u8_sum(u32 packed4, u32 acc) {
  u32 out;
  asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(packed4), "r"(0x01010101u), "r"(acc));
  return out;
}

DEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

DEV float lg2(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

DEV float fast_i2f(int c) {
  return __int_as_float(c + 0x4B400000) - kMagicF32;
}

template <class T>
DEV T max4(T x) {
  x = max(x, __shfl_xor_sync(0xFFFFFFFFu, x, 1));
  return max(x, __shfl_xor_sync(0xFFFFFFFFu, x, 2));
}

DEV u32 sum4_u32(u32 x) {
  x += __shfl_xor_sync(0xFFFFFFFFu, x, 1);
  return x + __shfl_xor_sync(0xFFFFFFFFu, x, 2);
}

// Barrier layout at smem + 99840 (40 x uint64_t = 320 B -> total 100,160 B):
//   [0..1]   kf (K full)
//   [2..3]   ke (K empty)
//   [4..5]   vf (V full)
//   [6..7]   ve (V empty)
//   [8..23]  hf (hand full, w*2 + o)
//   [24..39] he (hand empty, w*2 + o)
DEV u32 mb_addr(u32 m0, int idx) {
  return m0 + 99840u + static_cast<u32>(idx * 8);
}
DEV void bar_init_u(u32 addr, u32 n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(n) : "memory");
}
DEV void bar_wait_u(u32 addr, u32 phase) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra WAIT_%=;\n}"
      :: "r"(addr), "r"(phase) : "memory");
}
DEV void bar_arrive_u(u32 addr) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}
DEV void fetch_bulk_u(u32 dst_sm, const void* from, u32 bytes, u32 bar_sm) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar_sm), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_sm), "l"(from), "r"(bytes), "r"(bar_sm) : "memory");
}
DEV void fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// Quantize one 16-row tile S[16][4] -> uint8 P into SMEM `hand_sm` (32-bit shared addr, 0 64-bit
// ptr regs!), folding M *= r & U <- N early (-4 regs) and emitting row-by-row p0/p1 (-2 regs) -> 0 B spills!
template <bool LAST>
DEV void softmax_quant_tile(
    int S[16][4],
    int valid, int q,
    float f0, float f1,
    float& U0, float& U1, float& M0, float& M1,
    u32 hand_sm, u32 hand_c_bytes, u32 turn_sm) {
  if constexpr (LAST) {
    if (valid < 128) {
      U_ for (int j = 0; j < 16; ++j) {
        U_ for (int i = 0; i < 4; ++i) {
          if (j * 8 + 2 * q + (i & 1) >= valid) S[j][i] = -(1 << 30);
        }
      }
    }
  }

  int m0 = S[0][0], m1 = S[0][2];
  U_ for (int j = 0; j < 16; ++j) {
    m0 = max(m0, max(S[j][0], S[j][1]));
    m1 = max(m1, max(S[j][2], S[j][3]));
  }
  const float N0 = fmaxf(static_cast<float>(max4(m0)) * f0, U0 + lg2(M0) - 23.0f);
  const float N1 = fmaxf(static_cast<float>(max4(m1)) * f1, U1 + lg2(M1) - 23.0f);
  const float r0 = ex2(U0 - N0);
  const float r1 = ex2(U1 - N1);
  if (!q) st_shared_f32x2(turn_sm, r0, r1);
  M0 *= r0;
  M1 *= r1;
  U0 = N0;
  U1 = N1;

  u32 s0_i = 0u, s1_i = 0u;
  U_ for (int c = 0; c < 4; ++c) {
    U_ for (int z = 0; z < 2; ++z) {
      const int* C0 = S[4 * c + 2 * z + 0];
      const int* C1 = S[4 * c + 2 * z + 1];
      const u32 x00 = prmt(
          __float_as_uint(fmaf(ex2(fmaf(LAST ? static_cast<float>(C0[0]) : fast_i2f(C0[0]), f0, -U0)), 255.0f, kMagicF32)),
          __float_as_uint(fmaf(ex2(fmaf(LAST ? static_cast<float>(C0[1]) : fast_i2f(C0[1]), f0, -U0)), 255.0f, kMagicF32)), 0x0040);
      const u32 x01 = prmt(
          __float_as_uint(fmaf(ex2(fmaf(LAST ? static_cast<float>(C1[0]) : fast_i2f(C1[0]), f0, -U0)), 255.0f, kMagicF32)),
          __float_as_uint(fmaf(ex2(fmaf(LAST ? static_cast<float>(C1[1]) : fast_i2f(C1[1]), f0, -U0)), 255.0f, kMagicF32)), 0x0040);
      const u32 p0 = prmt(x00, x01, 0x5410);
      s0_i = dp4a_u8_sum(p0, s0_i);

      const u32 x10 = prmt(
          __float_as_uint(fmaf(ex2(fmaf(LAST ? static_cast<float>(C0[2]) : fast_i2f(C0[2]), f1, -U1)), 255.0f, kMagicF32)),
          __float_as_uint(fmaf(ex2(fmaf(LAST ? static_cast<float>(C0[3]) : fast_i2f(C0[3]), f1, -U1)), 255.0f, kMagicF32)), 0x0040);
      const u32 x11 = prmt(
          __float_as_uint(fmaf(ex2(fmaf(LAST ? static_cast<float>(C1[2]) : fast_i2f(C1[2]), f1, -U1)), 255.0f, kMagicF32)),
          __float_as_uint(fmaf(ex2(fmaf(LAST ? static_cast<float>(C1[3]) : fast_i2f(C1[3]), f1, -U1)), 255.0f, kMagicF32)), 0x0040);
      const u32 p1 = prmt(x10, x11, 0x5410);
      s1_i = dp4a_u8_sum(p1, s1_i);

      st_shared_u32x2(hand_sm + static_cast<u32>(c) * hand_c_bytes + static_cast<u32>(z * 8), p0, p1);
      asm volatile("" : "+r"(s0_i), "+r"(s1_i) : : "memory");
    }
  }
  M0 += static_cast<float>(sum4_u32(s0_i));
  M1 += static_cast<float>(sum4_u32(s1_i));
}

DEV void store_attend_16rows(
    const float acc_f[16][4],
    float Mx, float My,
    const float* __restrict__ SV_g,
    const float* __restrict__ Gate,
    uint16_t* __restrict__ Out,
    int row0, int rows, int H, int h, int q) {
  U_ for (int y = 0; y < 2; ++y) {
    const int R = row0 + y * 8;
    if (R < rows) {
      float f = 1.0f / (y ? My : Mx);
      if (Gate) f = f / (1.0f + __expf(-Gate[static_cast<i64>(R) * H + h]));
      uint16_t* o = Out + (Gate ? (static_cast<i64>(R) * H + h) * 128 : (static_cast<i64>(h) * rows + R) * 128);
      U_ for (int j = 0; j < 16; ++j) {
        const int d = j * 8 + 2 * q;
        u32 v[2];
        U_ for (int i = 0; i < 2; ++i) {
          u32 u = __float_as_uint(acc_f[j][y * 2 + i] * f * SV_g[d + i]);
          u += 0x7fffu + ((u >> 16) & 1u);
          v[i] = u >> 16;
        }
        *reinterpret_cast<u32*>(o + d) = v[0] | (v[1] << 16);
      }
    }
  }
}

// Which keys (g), rows (b) and head (h) this block has.
DEV void place(int qn, int per, int& g, int& b, int& h) {
  g = static_cast<int>(blockIdx.y);
  b = static_cast<int>(blockIdx.x) / per;
  h = g * per + static_cast<int>(blockIdx.x) % per;
}

DEV void body(
    u32 m0_,
    const int8_t* __restrict__ Q, const float* __restrict__ SQ,
    const int8_t* __restrict__ K, const float* __restrict__ SK,
    const int8_t* __restrict__ V, const float* __restrict__ SV,
    const float* __restrict__ Sink, const float* __restrict__ Gate,
    uint16_t* __restrict__ Out, int T, int H, int per, int rows) {
  constexpr int TILE = 128 * 128;
  const int n  = (T + 127) / 128;
  const int qn = (rows + 127) / 128;
  if (n <= 0 || qn <= 0) return;

  {
    int g0, b0, h0;
    place(qn, per, g0, b0, h0);
    if (h0 >= H || b0 >= qn) return;
  }

  const int id = static_cast<int>(threadIdx.x);
  const int W  = id >> 5;
  const int t  = id & 31;

  const bool second = ((W >> 2) & 1) != 0;
  const int w    = (W & 3) | ((W >> 3) << 2);  // 0..7
  const int me   = w * 32 + t;
  const int mine = w * 8 + (t >> 2);

  const int m8 = t & 7;
  const int mt = t >> 3;
  const u32 kv_off = static_cast<u32>(m8 * 128 + (mt >> 1) * 1024);
  const int x0 = (mt & 1) ^ m8;

  if (id == 0) {
    for (int i = 0; i < 2; ++i) {
      bar_init_u(mb_addr(m0_, 0 + i), 1);  // kf
      bar_init_u(mb_addr(m0_, 2 + i), 8);  // ke (8 QK warps)
      bar_init_u(mb_addr(m0_, 4 + i), 1);  // vf
      bar_init_u(mb_addr(m0_, 6 + i), 8);  // ve (8 PV warps)
    }
    for (int i = 0; i < 16; ++i) {
      bar_init_u(mb_addr(m0_, 8 + i), 1);   // hf
      bar_init_u(mb_addr(m0_, 24 + i), 1);  // he
    }
    fence_mbar_init();
  }
  __syncthreads();

  if (!second) {
    int g_kv;
    u32 A[4][4];
    float a0, a1, U0, U1, M0 = 255.0f, M1 = 255.0f;
    const int q = t & 3;
    {
      int b, h;
      place(qn, per, g_kv, b, h);
      if (id == 0) {
        fetch_bulk_u(m0_, K + static_cast<i64>(g_kv) * n * TILE, TILE, mb_addr(m0_, 0));
      }
      const int row = b * 128 + w * 16 + (t >> 2);
      const i64 q_at = static_cast<i64>(h) * qn * 128 + row;
      const u32* p = reinterpret_cast<const u32*>(Q + q_at * 128);
      U_ for (int c = 0; c < 4; ++c) {
        A[c][0] = p[c * 8 + q];
        A[c][2] = p[c * 8 + 4 + q];
        A[c][1] = p[256 + c * 8 + q];
        A[c][3] = p[256 + c * 8 + 4 + q];
      }
      a0 = SQ[q_at] * kLogScale;
      a1 = SQ[q_at + 8] * kLogScale;
      U0 = U1 = Sink[h] * kLog2e;
    }
    const int valid = T - (n - 1) * 128;

    auto run_qk_tile = [&](int s, auto last_tag) {
      constexpr bool LAST = decltype(last_tag)::value;
      const int o = s & 1;
      bar_wait_u(mb_addr(m0_, 0 + o), (s >> 1) & 1);

      int S[16][4];
      U_ for (int j = 0; j < 16; ++j) { S[j][0] = 0; S[j][1] = 0; S[j][2] = 0; S[j][3] = 0; }
      const u32 ks = m0_ + static_cast<u32>(o * TILE) + kv_off;
      U_ for (int c = 0; c < 4; ++c) {
        const u32 kc = ks + static_cast<u32>(((c * 2) ^ x0) * 16);
        U_ for (int j = 0; j < 16; j += 2) {
          u32 B[4];
          ldm4(B, kc + static_cast<u32>(j * 1024));
          mma_ss(S[j],     A[c], B);
          mma_ss(S[j + 1], A[c], B + 2);
        }
      }
      __syncwarp();
      if (!t) bar_arrive_u(mb_addr(m0_, 2 + o));
      if (id == 0 && s + 1 < n) {
        const int e = s + 1;
        if (e > 1) bar_wait_u(mb_addr(m0_, 2 + (e & 1)), ((e >> 1) - 1) & 1);
        const int8_t* kt_e = K + (static_cast<i64>(g_kv) * n + e) * TILE;
        fetch_bulk_u(m0_ + static_cast<u32>((e & 1) * TILE), kt_e, TILE, mb_addr(m0_, 0 + (e & 1)));
      }
      if (s > 1) bar_wait_u(mb_addr(m0_, 24 + w * 2 + o), ((s >> 1) - 1) & 1);

      const float f = SK[static_cast<i64>(g_kv) * n + s];
      const u32 hand_sm = m0_ + static_cast<u32>((4 + o) * TILE + me * 16);
      const u32 turn_sm = m0_ + static_cast<u32>(6 * TILE + (o * 64 + mine) * 8);
      softmax_quant_tile<LAST>(S, valid, q, a0 * f, a1 * f, U0, U1, M0, M1, hand_sm, 4096u, turn_sm);
      __syncwarp();
      if (!t) bar_arrive_u(mb_addr(m0_, 8 + w * 2 + o));
    };

    #pragma unroll 1
    for (int s = 0; s < n - 1; ++s) run_qk_tile(s, BoolTag<false>{});
    run_qk_tile(n - 1, BoolTag<true>{});

    if (n > 1) bar_wait_u(mb_addr(m0_, 24 + w * 2 + (n & 1)), ((n >> 1) - 1) & 1);
    if (!q) st_shared_f32x2(m0_ + static_cast<u32>(6 * TILE + (128 + mine) * 8), M0, M1);
    __syncwarp();
    if (!t) bar_arrive_u(mb_addr(m0_, 8 + w * 2 + (n & 1)));
    return;
  }

  int g_pv;
  {
    int b_tmp, h_tmp;
    place(qn, per, g_pv, b_tmp, h_tmp);
  }
  if (id == 128) {
    fetch_bulk_u(m0_ + 2 * TILE, V + static_cast<i64>(g_pv) * n * TILE, TILE, mb_addr(m0_, 4));
  }

  float acc_f[16][4];
  U_ for (int j = 0; j < 16; ++j) { acc_f[j][0] = 0.0f; acc_f[j][1] = 0.0f; acc_f[j][2] = 0.0f; acc_f[j][3] = 0.0f; }

  #pragma unroll 1
  for (int s = 0; s < n; ++s) {
    const int o = s & 1;
    bar_wait_u(mb_addr(m0_, 8 + w * 2 + o), (s >> 1) & 1);
    bar_wait_u(mb_addr(m0_, 4 + o), (s >> 1) & 1);

    if (id == 128 && s + 1 < n) {
      const int e = s + 1;
      if (e > 1) bar_wait_u(mb_addr(m0_, 6 + (e & 1)), ((e >> 1) - 1) & 1);
      const int8_t* vt_e = V + (static_cast<i64>(g_pv) * n + e) * TILE;
      fetch_bulk_u(m0_ + static_cast<u32>((2 + (e & 1)) * TILE), vt_e, TILE, mb_addr(m0_, 4 + (e & 1)));
    }

    float rx, ry;
    ld_shared_f32x2(m0_ + static_cast<u32>(6 * TILE + (o * 64 + mine) * 8), rx, ry);
    const u32 hand_sm = m0_ + static_cast<u32>((4 + o) * TILE + me * 16);
    const u32 vs = m0_ + static_cast<u32>((2 + o) * TILE) + kv_off;

    U_ for (int j = 0; j < 16; j += 2) {
      int ta0[4] = {0, 0, 0, 0};
      int ta1[4] = {0, 0, 0, 0};
      U_ for (int c = 0; c < 4; ++c) {
        u32 P[4], B[4];
        ld_shared_u32x4(hand_sm + static_cast<u32>(c * 4096), P);
        ldm4(B, vs + static_cast<u32>(j * 1024 + ((c * 2) ^ x0) * 16));
        mma_us(ta0, P, B);
        mma_us(ta1, P, B + 2);
      }
      acc_f[j][0]     = fmaf(acc_f[j][0],     rx, fast_i2f(ta0[0]));
      acc_f[j][1]     = fmaf(acc_f[j][1],     rx, fast_i2f(ta0[1]));
      acc_f[j][2]     = fmaf(acc_f[j][2],     ry, fast_i2f(ta0[2]));
      acc_f[j][3]     = fmaf(acc_f[j][3],     ry, fast_i2f(ta0[3]));
      acc_f[j + 1][0] = fmaf(acc_f[j + 1][0], rx, fast_i2f(ta1[0]));
      acc_f[j + 1][1] = fmaf(acc_f[j + 1][1], rx, fast_i2f(ta1[1]));
      acc_f[j + 1][2] = fmaf(acc_f[j + 1][2], ry, fast_i2f(ta1[2]));
      acc_f[j + 1][3] = fmaf(acc_f[j + 1][3], ry, fast_i2f(ta1[3]));
    }
    __syncwarp();
    if (!t) {
      bar_arrive_u(mb_addr(m0_, 24 + w * 2 + o));
      bar_arrive_u(mb_addr(m0_, 6 + o));
    }
  }

  bar_wait_u(mb_addr(m0_, 8 + w * 2 + (n & 1)), (n >> 1) & 1);
  float Mx, My;
  ld_shared_f32x2(m0_ + static_cast<u32>(6 * TILE + (128 + mine) * 8), Mx, My);
  {
    int g_out, b_out, h_out;
    place(qn, per, g_out, b_out, h_out);
    const int row_out = b_out * 128 + w * 16 + (t >> 2);
    store_attend_16rows(acc_f, Mx, My, SV + g_out * 128, Gate, Out, row_out, rows, H, h_out, t & 3);
  }

}

}  // namespace

extern "C" __global__ void __launch_bounds__(512, 1) attend_512(
    const int8_t* __restrict__ Q, const float* __restrict__ SQ, const int8_t* __restrict__ K, const float* __restrict__ SK, const int8_t* __restrict__ V, const float* __restrict__ SV,
    const float* __restrict__ Sink, const float* __restrict__ Gate, uint16_t* __restrict__ Out, int T, int H, int per, int rows) {
  extern __shared__ __align__(128) char smem[];
  body(sm(smem), Q, SQ, K, SK, V, SV, Sink, Gate, Out, T, H, per, rows);
}
