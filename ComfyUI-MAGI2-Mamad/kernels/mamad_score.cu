// Mamad-Attn 0.7: the choice in one pass. The mean of every 16 like queries (a leaf) meets every single key; a block of 128 queries takes a key if one of its 8 leaves wants it.
// All 64 heads in one launch: no lists of groups, nothing to wait for between stages. The lists for near4 come from pack4b as before.
#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define U_ _Pragma("unroll")
#define DEV __device__ __forceinline__
typedef uint32_t u32; typedef int64_t i64;
constexpr float LOG2E = 1.44269504088896340736f, LOG = 0.08838834764831845f * 1.4426950408889634f; constexpr int TILE = 16384, BINS = 1024;
DEV u32 smem_(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEV void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_(dst)), "l"(src)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float max4f(float x) { x = fmaxf(x, __shfl_xor_sync(~0u, x, 1)); return fmaxf(x, __shfl_xor_sync(~0u, x, 2)); }
DEV float max8(float x) { x = fmaxf(x, __shfl_xor_sync(~0u, x, 4)); x = fmaxf(x, __shfl_xor_sync(~0u, x, 8)); return fmaxf(x, __shfl_xor_sync(~0u, x, 16)); }      // over the 8 leaves of a block
DEV float sum4f(float x) { x += __shfl_xor_sync(~0u, x, 1); return x + __shfl_xor_sync(~0u, x, 2); }
DEV void ldmatrix_x4(u32& a, u32& b, u32& c, u32& d, const void* p) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(smem_(p))); }
DEV void mma_s8(int* c, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void put_tile(uint8_t* dst, const void* src, int id) { U_ for (int c = 0; c < 4; c++) { const int j = id + c * 256, row = j >> 3; cp16(dst + (row * 8 + ((j ^ row) & 7)) * 16, (const char*)src + j * 16); } }      // 128 rows of 128 bytes, by 256 threads; pieces of row j at c ^ (j & 7)
DEV void mult(int S[16][4], const u32 A[4][4], const uint8_t* k, int m8, int mt) {                      // 16 leaves x 128 keys
  U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
  U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 16; j += 2) { u32 B[4]; ldmatrix_x4(B[0], B[1], B[2], B[3], k + ((j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16); mma_s8(S[j], A[c], B[0], B[1]); mma_s8(S[j + 1], A[c], B[2], B[3]); }
}
DEV float number(int c) { return __int_as_float(c + 0x4B400000) - 12582912.f; }                          // int to float without the slow conversion
struct Tables {                 // as in mamad_near.cu
  const int8_t* K; const uint8_t* V; const int8_t* Kb; const uint8_t* Vb; const float *Sk, *Skb, *Bias, *Size, *SizeG, *Sink; int T, Tn, Vn, G, n, nb;
};

// A [64, na128, 128] INT8, SA, G2 [64, na]: the leaves (kernel "leaves" in mamad_sort.cu), 8 to a block of 128 queries. Thr [64]: log2 of weight x |v F| x gate from which on a key is taken.
// Taken [64, nb, G]: 32 bits, the keys of a group that the block takes; Rest [64, nb, G, 4 parts]: log2 of the weight that its other keys have, relative to the group's mean key, as near4 reads it.
// COUNT: every eighth tile of keys and every fourth block of leaves only; Hist [BINS] gets how many keys have which score (max of a block's 8 leaves), an eighth of a bit wide, from -96 on. A block of the grid: 128 leaves of one head.
template <bool COUNT> DEV void score_(const Tables& a, const int8_t* __restrict__ A8, const float* __restrict__ SA, const float* __restrict__ G2, const float* __restrict__ Thr, u32* __restrict__ Taken, __half* __restrict__ Rest, int* __restrict__ Hist, int na, int na128) {
  extern __shared__ __align__(128) uint8_t sm[];
  constexpr int SL = TILE + 512; const int bl = COUNT ? (na128 / 128 + 3) / 4 : na128 / 128, h = blockIdx.x / bl, qt = COUNT ? min((int)blockIdx.x % bl * 4 + h % 4, na128 / 128 - 1) : blockIdx.x % bl, kv = h / 8, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8, r = qt * 128 + w * 16 + tr;
  const i64 row = (i64)h * na128 + r; const bool live[2] = {r < na, r + 8 < na}; u32 A[4][4];
  { const u32 *p = (const u32*)(A8 + row * 128), *p1 = (const u32*)(A8 + (row + 8) * 128); U_ for (int c = 0; c < 4; c++) { A[c][0] = p[c * 8 + q]; A[c][2] = p[c * 8 + 4 + q]; A[c][1] = p1[c * 8 + q]; A[c][3] = p1[c * 8 + 4 + q]; } }
  const float s0[2] = {live[0] ? SA[row] * LOG : 0.f, live[1] ? SA[row + 8] * LOG : 0.f}, f[2] = {s0[0] * a.Sk[kv], s0[1] * a.Sk[kv]}, fm[2] = {s0[0] * a.Skb[kv], s0[1] * a.Skb[kv]};
  const int8_t *K = a.K + (i64)kv * a.Tn * 128, *Kb = a.Kb + (i64)kv * a.G * 128; const int ng = a.G / 128, ns = (a.T - a.Vn + 127) / 128; int S[16][4];
  auto small = [&](uint8_t* p, const void* src) { if (id < 32) cp16(p + id * 16, (const char*)src + id * 16); };
  // log2 of all weights of a leaf: the groups through their means, sound, text and references one by one, the sink
  float Z[2] = {a.Sink[h] * LOG2E, a.Sink[h] * LOG2E}, M[2] = {1.f, 1.f};
  auto first = [&](int s) { if (s < ng + ns) { uint8_t* p = sm + (s & 1) * SL; put_tile(p, s < ng ? Kb + (i64)s * TILE : K + ((i64)a.Vn + (s - ng) * 128) * 128, id); if (s < ng) small(p + TILE, a.Bias + (i64)kv * a.G + s * 128); } commit(); };
  first(0); first(1);
  for (int s = 0; s < ng + ns; s++) {
    waitg<1>(); __syncthreads(); const uint8_t* p = sm + (s & 1) * SL; mult(S, A, p, m8, mt); const float* z = (const float*)(p + TILE) + 2 * q; const int valid = s < ng ? 128 : a.T - a.Vn - (s - ng) * 128;
    U_ for (int y = 0; y < 2; y++) {
      const float g = s < ng ? fm[y] : f[y]; float top = -1e30f, sum = 0, x[16][2];
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) { const int c = j * 8 + 2 * q + i; x[j][i] = c < valid ? fmaf(number(S[j][2 * y + i]), g, s < ng ? z[j * 8 + i] : 0.f) : -1e30f; top = fmaxf(top, x[j][i]); }
      const float N = fmaxf(Z[y], max4f(top)); U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) sum += ex2(x[j][i] - N);
      M[y] = fmaf(M[y], ex2(Z[y] - N), sum4f(sum)); Z[y] = N;
    }
    __syncthreads(); first(s + 2);
  }
  waitg<0>(); __syncthreads(); U_ for (int y = 0; y < 2; y++) Z[y] += lg2(M[y]);
  const float gate[2] = {live[0] ? .5f * lg2(G2[(i64)h * na + r]) : -1e9f, live[1] ? .5f * lg2(G2[(i64)h * na + r + 8]) : -1e9f}, thr[2] = {(COUNT ? 0.f : Thr[h]) - gate[0], (COUNT ? 0.f : Thr[h]) - gate[1]};
  // every key
  const int tiles = a.Vn / 128, step = COUNT ? 8 : 1, start = COUNT ? (h + qt) % 8 : 0; const float* size = a.Size + (i64)h * a.Vn; int* hist = (int*)(sm + 2 * SL);
  if (COUNT) { for (int i = id; i < BINS; i += 256) hist[i] = 0; }
  auto next = [&](int s, int slot) { if (s < tiles) { uint8_t* p = sm + slot * SL; put_tile(p, K + (i64)s * TILE, id); small(p + TILE, size + s * 128); } commit(); };
  next(start, 0); next(start + step, 1);
  for (int s = start, slot = 0; s < tiles; s += step, slot ^= 1) {
    waitg<1>(); __syncthreads(); const uint8_t* p = sm + slot * SL; mult(S, A, p, m8, mt); const float* z = (const float*)(p + TILE) + 2 * q;
    if (COUNT) {
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) U_ for (int y = 0; y < 2; y++) {
        const float v = fmaf(number(S[j][2 * y + i]), f[y], z[j * 8 + i] - Z[y]) - thr[y], u = max8(v); if (live[y] && !tr) atomicAdd(hist + min(BINS - 1, max(0, (int)((u + 96.f) * 8.f))), 1);
      }
    } else {
      float val[2][4], rest[2][4]; int sum[2][4]; u32 on[2][4]; float v[16][4];
      U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 4; e++) { rest[y][e] = 0; sum[y][e] = 0; on[y][e] = 0; }
      U_ for (int j = 0; j < 16; j++) U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) { const int c = S[j][2 * y + i]; const float x = fmaf(number(c), f[y], -Z[y]); v[j][2 * y + i] = x; sum[y][j / 4] += c; on[y][j / 4] |= (u32)(x + z[j * 8 + i] > thr[y]) << (j % 4 * 8 + 2 * q + i); }
      U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 4; e++) { u32& o = on[y][e]; o |= __shfl_xor_sync(~0u, o, 4); o |= __shfl_xor_sync(~0u, o, 8); o |= __shfl_xor_sync(~0u, o, 16); }      // the block's 7 other leaves
      U_ for (int j = 0; j < 16; j++) U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) if (!(on[y][j / 4] >> (j % 4 * 8 + 2 * q + i) & 1)) rest[y][j / 4] += ex2(v[j][2 * y + i]);
      U_ for (int y = 0; y < 2; y++) {                   // four sums over the lanes q, of which lane q keeps number q: halve and swap
        const bool u2 = q & 2, u1 = q & 1; int si[2]; float re[2]; u32 o[2];
        U_ for (int k = 0; k < 2; k++) {
          si[k] = (u2 ? sum[y][k + 2] : sum[y][k]) + __shfl_xor_sync(~0u, u2 ? sum[y][k] : sum[y][k + 2], 2); re[k] = (u2 ? rest[y][k + 2] : rest[y][k]) + __shfl_xor_sync(~0u, u2 ? rest[y][k] : rest[y][k + 2], 2);
          o[k] = (u2 ? on[y][k + 2] : on[y][k]) | __shfl_xor_sync(~0u, u2 ? on[y][k] : on[y][k + 2], 2);
        }
        const int s1 = (u1 ? si[1] : si[0]) + __shfl_xor_sync(~0u, u1 ? si[0] : si[1], 1); const float r1 = (u1 ? re[1] : re[0]) + __shfl_xor_sync(~0u, u1 ? re[0] : re[1], 1); on[y][0] = (u1 ? o[1] : o[0]) | __shfl_xor_sync(~0u, u1 ? o[0] : o[1], 1);
        const float x = r1 > 1e-30f ? lg2(r1) + Z[y] - number(s1) * f[y] / 32.f : -1e30f; val[y][0] = .5f * (x + __shfl_xor_sync(~0u, x, 4));
      }
      const int y = tr & 1, b = qt * 16 + w * 2 + y; if (b < a.nb) { const i64 g = ((i64)h * a.nb + b) * a.G + s * 4 + q; if (tr < 2) Taken[g] = on[y][0]; Rest[g * 4 + tr / 2] = val[y][0] > -1000.f ? __float2half_rn(val[y][0]) : __ushort_as_half(0xfc00); }
    }
    __syncthreads(); next(s + 2 * step, slot);
  }
  if (COUNT) { __syncthreads(); for (int i = id; i < BINS; i += 256) if (hist[i]) atomicAdd(Hist + i, hist[i]); }
}
extern "C" __global__ __launch_bounds__(256, 1) void score(const __grid_constant__ Tables a, const int8_t* A8, const float* SA, const float* G2, const float* Thr, u32* Taken, __half* Rest, int na, int na128) { score_<false>(a, A8, SA, G2, Thr, Taken, Rest, nullptr, na, na128); }
extern "C" __global__ __launch_bounds__(256, 1) void count(const __grid_constant__ Tables a, const int8_t* A8, const float* SA, const float* G2, int* Hist, int na, int na128) { score_<true>(a, A8, SA, G2, nullptr, nullptr, nullptr, Hist, na, na128); }

// log2 |v F| for every head and picture key, in the order of the groups: S [64, Vn]. V8 [8, Tn, 128] INT8 from pack_values(); F8 [8, 256, 128]: for each of the 8 query heads 32 columns of (scale of the values x value_matrix()) as INT8 rows, packed like keys; SF [8].
// A block: 128 keys of one key head.
extern "C" __global__ __launch_bounds__(256, 2) void lengths(const int8_t* __restrict__ V8, const int* __restrict__ Order, const int8_t* __restrict__ F8, const float* __restrict__ SF, float* __restrict__ S_, int Tn, int Vn) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tiles = Vn / 128, kv = blockIdx.x / tiles, b = blockIdx.x % tiles, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8, r = b * 128 + w * 16 + tr;
  u32 A[4][4]; U_ for (int y = 0; y < 2; y++) { const int j = Order[(i64)kv * Vn + r + 8 * y]; const uint8_t* p = (const uint8_t*)V8 + ((i64)kv * Tn + j) * 128; U_ for (int c = 0; c < 8; c++) A[c / 2][c % 2 * 2 + y] = *(const u32*)(p + (c ^ (j & 7)) * 16 + q * 4); }
  put_tile(sm, F8 + (i64)kv * 2 * TILE, id); put_tile(sm + TILE, F8 + ((i64)kv * 2 + 1) * TILE, id); commit(); waitg<0>(); __syncthreads();
  U_ for (int k = 0; k < 2; k++) {
    int S[16][4]; mult(S, A, sm + k * TILE, m8, mt);
    U_ for (int g = 0; g < 4; g++) U_ for (int y = 0; y < 2; y++) {
      float s = 0; U_ for (int j = 0; j < 4; j++) U_ for (int i = 0; i < 2; i++) { const float x = number(S[g * 4 + j][2 * y + i]); s += x * x; }
      s = sum4f(s); if (!q) S_[((i64)kv * 8 + k * 4 + g) * Vn + r + 8 * y] = s > 0 ? .5f * lg2(s) + SF[kv] : -50.f;
    }
  }
}

// The lists for near7: for every block of 128 queries the keys it takes, in tiles of 64. Every entry says that all four parts want it. A launch does the blocks from first_block on. Next: chunks taken so far.
constexpr int CK = 512;
extern "C" __global__ __launch_bounds__(128, 8) void pack7(const u32* __restrict__ Taken, int* __restrict__ Next, int* __restrict__ KChunk, int* __restrict__ KList, int* __restrict__ KCount, int G, int groups, int wide, int room, int first_block) {
  __shared__ int cnt[4], first; const i64 blk = first_block + (i64)blockIdx.x; const int id = threadIdx.x, w = id / 32, t = id % 32, rows = (groups + 31) / 32, from = rows * w / 4, to = rows * (w + 1) / 4; const u32* m = Taken + blk * G + t;
  auto bits = [&](int r) { return r * 32 + t < groups ? m[r * 32] : 0u; };
  int have = 0; for (int r = from; r < to; r++) have += __popc(bits(r));
  U_ for (int e = 1; e < 32; e *= 2) have += __shfl_xor_sync(~0u, have, e);
  if (!t) cnt[w] = have;
  __syncthreads(); int at = 0; for (int i = 0; i < w; i++) at += cnt[i]; const int n = cnt[0] + cnt[1] + cnt[2] + cnt[3], sum = (n + 63) / 64 * 64;
  if (!id) { const int chunks = (sum + CK - 1) / CK; first = chunks ? atomicAdd(Next, chunks) : 0; const bool fits = first + chunks <= room; if (fits) { for (int i = 0; i < chunks; i++) KChunk[blk * wide + i] = first + i; } else first = -1; KCount[blk] = fits ? sum : 0; }
  __syncthreads(); if (first < 0) return; int* out = KList + (i64)first * CK;
  if (w == 3) for (int i = n + t; i < sum; i += 32) out[i] = -(n & 63);                                   // free places
  for (int r = from; r < to; r++) {
    const u32 b = bits(r); int c = __popc(b); U_ for (int e = 1; e < 32; e *= 2) { const int v = __shfl_up_sync(~0u, c, e); if (t >= e) c += v; }
    int p = at + c; at += __shfl_sync(~0u, c, 31); for (u32 z = b; z; z &= z - 1) out[--p] = ((r * 32 + t) * 32 + __ffs(z) - 1) | 15 << 24;
  }
}
