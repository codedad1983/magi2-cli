// Copyright 2026 ModelScope (upstream EntroPack lattice_rans / tile_ans)
// Modifications for MAGI-2 dynamic-prob_bits decode, INT8 & H256 expert packing,
// and batched/split fast paths.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Derived from modelscope/entropack:
//   - entropack/schemes/lattice_rans/lattice_rans.cu
//   - entropack/schemes/tile_ans/device.cuh
// Expert H256 rotation and INT8 bank layout match MAGI-2 kernels/experts7.cu and kernels/qtip.cu.
//
// Single-cubin EntroPack E8+rANS decoder supporting prob_bits in [9, 15] dynamically on GPU
// (zero runtime compilation, zero CPU sync):
//   Legacy 4 kernels (100% ABI-compatible):
//     1. ep_build_lut         : 1-warp-per-stream LUT builder (block 544 or 256), shlut8 up to freq_len<=3072.
//     2. ep_decode_bf16       : decodes tiled 32-state E8 rANS stream directly to [rows, cols] BF16.
//     3. ep_decode_int8       : decodes directly to exact [rows, cols] INT8 (code = 2*z + c) + optional FP32 scales.
//     4. ep_h256_pack_experts : H256-rotates BF16 or INT8+scale expert weights into MAGI-2 INT8 bank layout.
//   Batched / split fast-path kernels:
//     5. ep_build_lut_batch   : builds up to 8 shlut8 scratch slots in 1 launch (grid num_slabs, block 544).
//     6. ep_decode_int8_batch : decodes up to 4 shlut8 slabs into contiguous INT8 buffer in 1 launch.
//     7. ep_h256_pack_gate_i8 : gate/up INT8+4-slab-scale H256 packer (grid E*8, block 256, 16 KB smem).
//     8. ep_h256_pack_down_i8 : down INT8+4-slab-scale H256 packer (grid E*4, block 128, 34 KB smem).
//     9. ep_h256_pack_gate_bf16 : gate/up BF16 H256 packer (grid E*8, block 256, 16 KB smem).
//    10. ep_h256_pack_down_bf16 : down BF16 H256 packer (grid E*4, block 128, 34 KB smem).
//   Fused rANS -> int16 H256 -> swizzled bank-pack fast path (Task 21c, eliminates 256 MiB stage_i8):
//    11. ep_decode_pack_gate_fused : 4-slab gate/up fused rANS + int16 H256 + bank pack (block 256).
//    12. ep_decode_pack_down_fused : 4-slab down fused rANS + int16 H256 + bank pack (block 256).
//    13. ep_pack_boundary_gate     : finishes <=4*4609 boundary rows for gate/up (block 256, 8 KB smem).
//    14. ep_pack_boundary_down     : finishes <=4*2304 boundary rows for down (block 256, 32 KB smem).

#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int32_t kNumStreams = 17;
constexpr int32_t kMetaStride = 4;
constexpr int32_t kMetaNSym = 0;
constexpr int32_t kMetaSymMin = 1;
constexpr int32_t kMetaFreqOff = 2;
constexpr int32_t kMetaAlpha = 3;

constexpr uint32_t kStateMin = 1u << 15;
constexpr int32_t kNumStates = 32;

constexpr int32_t kShlutMaxProbBits = 11;
constexpr int32_t kShlutMaxAlpha = 255;
constexpr int32_t kShlutMaxFreqLen = 3072;

// Batch scratch slot layout (64-byte aligned):
//   +0      : plan_hdr[16]     (64 B)
//   +64     : sym_lut[17*2048] (34,816 B)
//   +34,880 : fb_lut[3072]     (12,288 B)
//   padded 47,168 -> 47,232 B
constexpr int64_t kBatchSlotBytes = 47232;
constexpr int64_t kBatchPlanOff = 0;
constexpr int64_t kBatchSymOff = 64;
constexpr int64_t kBatchFbOff = 34880;

__device__ __forceinline__ void set_error(int32_t* error, int32_t code) {
  if (error != nullptr) {
    atomicCAS(error, 0, code);
  }
}

__device__ __forceinline__ int32_t div_i64_i32(int64_t a, int32_t b) {
  return static_cast<int32_t>(a / b);
}

__device__ __forceinline__ uint32_t lane_mask_ge() {
  uint32_t mask;
  asm("mov.u32 %0, %%lanemask_ge;" : "=r"(mask));
  return mask;
}

__device__ __forceinline__ bool rans_renormalize_checked(
    bool valid,
    uint32_t& state,
    const uint16_t*& input,
    int64_t& avail,
    uint32_t mask_ge) {
  const bool read = valid && state < kStateMin;
  const uint32_t vote = __ballot_sync(0xFFFFFFFFu, read);
  const uint32_t count = __popc(vote);
  bool ok = true;
  if (read) {
    const uint32_t prefix = __popc(vote & mask_ge);
    ok = static_cast<int64_t>(prefix) <= avail;
    const uint32_t word = ok ? input[-static_cast<int32_t>(prefix)] : 0u;
    state = (state << 16) | word;
  }
  input -= count;
  avail -= static_cast<int64_t>(count);
  return ok;
}

template <bool FULL_WARP>
__device__ __forceinline__ void rans_renormalize_unchecked(
    bool valid,
    uint32_t& state,
    const uint16_t*& input,
    uint32_t mask_ge) {
  const bool read = FULL_WARP ? (state < kStateMin) : (valid && state < kStateMin);
  const uint32_t vote = __ballot_sync(0xFFFFFFFFu, read);
  if (read) {
    const uint32_t prefix = __popc(vote & mask_ge);
    state = (state << 16) | input[-static_cast<int32_t>(prefix)];
  }
  input -= __popc(vote);
}

template <int32_t PB>
__device__ __forceinline__ uint32_t ep_decode_coset(
    uint32_t& state,
    uint32_t freq0,
    int32_t prob_bits,
    uint32_t state_mask,
    uint32_t table_size) {
  if constexpr (PB == 11) {
    const uint32_t slot = state & 2047u;
    const uint32_t symbol = (slot >= freq0) ? 1u : 0u;
    const uint32_t begin = symbol ? freq0 : 0u;
    const uint32_t freq = symbol ? (2048u - freq0) : freq0;
    state = freq * (state >> 11) + (slot - begin);
    return symbol;
  } else {
    const uint32_t slot = state & state_mask;
    const uint32_t symbol = (slot >= freq0) ? 1u : 0u;
    const uint32_t begin = symbol ? freq0 : 0u;
    const uint32_t freq = symbol ? (table_size - freq0) : freq0;
    state = freq * (state >> prob_bits) + (slot - begin);
    return symbol;
  }
}

// Warp-parallel LUT builder shared by ep_build_lut (BATCH_SHLUT_ONLY=false)
// and ep_build_lut_batch (BATCH_SHLUT_ONLY=true).
// Optimal with blockDim.x = 544 (17 warps, 1 warp/stream); also works with blockDim.x = 256 (8 warps).
template <bool BATCH_SHLUT_ONLY>
__device__ __forceinline__ void ep_build_lut_block(
    const int64_t* __restrict__ layout,
    const int32_t* __restrict__ stream_meta,
    const uint16_t* __restrict__ freq_tables,
    int32_t* __restrict__ plan_hdr,
    uint8_t* __restrict__ sym_lut,
    uint32_t* __restrict__ fb_lut,
    uint64_t* __restrict__ wide_lut,
    int32_t freq_len,
    int32_t max_wide_entries,
    int32_t* __restrict__ batch_error) {
  __shared__ int32_t s_err;
  __shared__ int32_t s_prob_bits;
  __shared__ int32_t s_table_size;
  __shared__ int32_t s_tile_vectors;
  __shared__ int32_t s_coset_freq0;
  __shared__ int32_t s_use_shlut8;
  __shared__ int32_t s_meta_fits_int8;
  __shared__ int32_t s_sum_alpha;
  __shared__ int32_t s_freq_off[kNumStreams];
  __shared__ int32_t s_alpha[kNumStreams];
  __shared__ uint32_t s_warp_end[32][32];

  const int32_t tid = threadIdx.x;
  const int32_t bdim = blockDim.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t nwarps = bdim >> 5;

  if (tid == 0) {
    int32_t err = 0;
    int32_t prob_bits = 0;
    int32_t table_size = 0;
    int32_t tile_vectors = 0;
    int32_t max_alpha = 0;
    int32_t sum_alpha = 0;
    int32_t fits_int8 = 1;

    if (layout == nullptr || stream_meta == nullptr || freq_tables == nullptr ||
        plan_hdr == nullptr || freq_len < 0) {
      err = 1;
    }

    if (err == 0) {
      const int64_t padded_cols = layout[0];
      const int64_t pb64 = layout[1];
      const int64_t tile_elems = layout[2];

      if (padded_cols <= 0 || (padded_cols & 7) != 0 ||
          pb64 < 9 || pb64 > 15 ||
          tile_elems <= 0 || (tile_elems / 9) > 0x7FFFFFFFLL) {
        err = 1;
      } else {
        prob_bits = static_cast<int32_t>(pb64);
        table_size = 1 << prob_bits;
        const int32_t tv = static_cast<int32_t>(tile_elems / 9);
        tile_vectors = (tv < 32) ? 32 : tv;

        for (int32_t s = 0; s < kNumStreams; ++s) {
          const int32_t n_sym = stream_meta[s * kMetaStride + kMetaNSym];
          const int32_t sym_min = stream_meta[s * kMetaStride + kMetaSymMin];
          const int32_t freq_off = stream_meta[s * kMetaStride + kMetaFreqOff];
          const int32_t alpha = stream_meta[s * kMetaStride + kMetaAlpha];

          s_freq_off[s] = freq_off;
          s_alpha[s] = alpha;

          if (n_sym < 0 || freq_off < 0 || alpha < 0 || alpha > table_size ||
              (n_sym > 0 && alpha == 0) ||
              static_cast<int64_t>(freq_off) + static_cast<int64_t>(alpha) >
                  static_cast<int64_t>(freq_len)) {
            err = 1;
            break;
          }
          if (s == 0) {
            if (alpha < 1 || alpha > 2 || freq_off != 0 || sym_min != 0) {
              err = 1;
              break;
            }
          } else if (alpha > 0) {
            const int32_t field = (s - 1) >> 1;
            const int64_t c = static_cast<int64_t>((s - 1) & 1);
            const int64_t smin = static_cast<int64_t>(sym_min);
            const int64_t smax = smin + static_cast<int64_t>(alpha - 1);
            int64_t lo, hi;
            if (field < 7) {
              lo = 2LL * smin + c;
              hi = 2LL * smax + c;
            } else {
              // z7 = 2 * m + parity, parity in {0, 1}, code = 2 * z7 + c.
              lo = 4LL * smin + c;
              hi = 4LL * smax + 2LL + c;
            }
            if (lo < -127LL || hi > 127LL) {
              fits_int8 = 0;
            }
          }
          if (alpha > max_alpha) max_alpha = alpha;
          sum_alpha += alpha;
        }
      }
    }

    int32_t use_shlut8 = 0;
    int32_t coset_freq0 = 0;
    if (err == 0) {
      coset_freq0 = static_cast<int32_t>(freq_tables[0]);
      if (coset_freq0 < 0 || coset_freq0 > table_size) {
        err = 1;
      } else {
        for (int32_t f = 0; f < 8; ++f) {
          if (coset_freq0 > 0 && s_alpha[1 + 2 * f] == 0) err = 1;
          if (coset_freq0 < table_size && s_alpha[2 + 2 * f] == 0) err = 1;
        }
      }
    }

    if (err == 0) {
      use_shlut8 = (prob_bits <= kShlutMaxProbBits &&
                    max_alpha <= kShlutMaxAlpha &&
                    freq_len <= kShlutMaxFreqLen)
                       ? 1
                       : 0;
      if constexpr (BATCH_SHLUT_ONLY) {
        if (use_shlut8 == 0) {
          err = 5;
        } else if (sym_lut == nullptr || fb_lut == nullptr) {
          err = 1;
        }
      } else {
        if (use_shlut8 != 0) {
          if (sym_lut == nullptr || fb_lut == nullptr) err = 1;
        } else {
          if (wide_lut == nullptr ||
              static_cast<int64_t>(kNumStreams) * table_size >
                  static_cast<int64_t>(max_wide_entries)) {
            err = 1;
          }
        }
      }
    }

    s_err = err;
    s_prob_bits = prob_bits;
    s_table_size = table_size;
    s_tile_vectors = tile_vectors;
    s_coset_freq0 = coset_freq0;
    s_use_shlut8 = use_shlut8;
    s_meta_fits_int8 = fits_int8;
    s_sum_alpha = sum_alpha;
  }
  __syncthreads();

  // Warp-parallel validation of sum(freq) == table_size (zero inter-stream barriers).
  if (s_err == 0) {
    const uint32_t table_size = static_cast<uint32_t>(s_table_size);
    for (int32_t s = warp; s < kNumStreams; s += nwarps) {
      const int32_t alpha = s_alpha[s];
      if (alpha == 0) continue;
      const int32_t freq_off = s_freq_off[s];
      uint32_t sum = 0u;
      for (int32_t i = lane; i < alpha; i += 32) {
        sum += static_cast<uint32_t>(freq_tables[freq_off + i]);
      }
#pragma unroll
      for (int32_t o = 16; o > 0; o >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, o);
      }
      if (lane == 0 && sum != table_size) {
        atomicCAS(&s_err, 0, 1);
      }
    }
  }
  __syncthreads();

  if (s_err != 0) {
    if (plan_hdr != nullptr && tid < 16) {
      plan_hdr[tid] = (tid == 7) ? s_err : 0;
    }
    if constexpr (BATCH_SHLUT_ONLY) {
      if (tid == 0) {
        set_error(batch_error, s_err);
      }
    }
    return;
  }

  const uint32_t table_size = static_cast<uint32_t>(s_table_size);
  const int32_t use_shlut8 = s_use_shlut8;

  if (tid == 0) {
    plan_hdr[0] = s_prob_bits;
    plan_hdr[1] = s_table_size;
    plan_hdr[2] = s_table_size - 1;
    plan_hdr[3] = s_tile_vectors;
    plan_hdr[4] = s_coset_freq0;
    plan_hdr[5] = use_shlut8;
    plan_hdr[6] = use_shlut8 ? freq_len : 0;
    plan_hdr[7] = 0;
    plan_hdr[8] = s_meta_fits_int8;
#pragma unroll
    for (int32_t i = 9; i < 16; ++i) plan_hdr[i] = 0;
  }

  if (use_shlut8 != 0) {
    // Only zero fb_lut if trailing/gap entries exist (contiguous valid slabs cover [0..freq_len)).
    if (s_sum_alpha != freq_len) {
      for (int32_t i = tid; i < freq_len; i += bdim) {
        fb_lut[i] = 0u;
      }
      __syncthreads();
    }
    uint32_t* w_end = s_warp_end[warp];
    for (int32_t s = warp; s < kNumStreams; s += nwarps) {
      const int32_t alpha = s_alpha[s];
      const int32_t freq_off = s_freq_off[s];
      uint8_t* dst_sym = sym_lut + static_cast<int64_t>(s) * table_size;
      if (alpha == 0) {
        if ((reinterpret_cast<uintptr_t>(dst_sym) & 15u) == 0u) {
          uint4* dst4 = reinterpret_cast<uint4*>(dst_sym);
          const uint32_t n4 = table_size >> 4;
          const uint4 z = make_uint4(0u, 0u, 0u, 0u);
          for (uint32_t i = static_cast<uint32_t>(lane); i < n4; i += 32u) {
            dst4[i] = z;
          }
        } else {
          for (uint32_t slot = static_cast<uint32_t>(lane); slot < table_size; slot += 32u) {
            dst_sym[slot] = 0u;
          }
        }
        continue;
      }
      uint32_t running_cdf = 0u;
      for (int32_t chunk = 0; chunk < alpha; chunk += 32) {
        const int32_t chunk_len = (alpha - chunk < 32) ? (alpha - chunk) : 32;
        const uint32_t f = (lane < chunk_len)
                               ? static_cast<uint32_t>(freq_tables[freq_off + chunk + lane])
                               : 0u;
        uint32_t x = f;
#pragma unroll
        for (int32_t o = 1; o < 32; o <<= 1) {
          const uint32_t y = __shfl_up_sync(0xFFFFFFFFu, x, o);
          if (lane >= o) x += y;
        }
        w_end[lane] = x;
        __syncwarp();
        if (lane < chunk_len) {
          const uint32_t sym_cdf = running_cdf + (x - f);
          fb_lut[freq_off + chunk + lane] = sym_cdf | (f << 16);
        }
        const uint32_t chunk_total = w_end[chunk_len - 1];
        for (uint32_t k = static_cast<uint32_t>(lane); k < chunk_total; k += 32u) {
          int32_t lo = 0;
          int32_t hi = chunk_len - 1;
          while (lo < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (w_end[mid] <= k) lo = mid + 1;
            else hi = mid;
          }
          dst_sym[running_cdf + k] = static_cast<uint8_t>(chunk + lo);
        }
        __syncwarp();
        running_cdf += chunk_total;
      }
    }
  } else if constexpr (!BATCH_SHLUT_ONLY) {
    uint32_t* w_end = s_warp_end[warp];
    for (int32_t s = warp; s < kNumStreams; s += nwarps) {
      const int32_t alpha = s_alpha[s];
      const int32_t freq_off = s_freq_off[s];
      uint64_t* dst_wide = wide_lut + static_cast<int64_t>(s) * table_size;
      if (alpha == 0) {
        for (uint32_t slot = static_cast<uint32_t>(lane); slot < table_size; slot += 32u) {
          dst_wide[slot] = 0ull;
        }
        continue;
      }
      uint32_t running_cdf = 0u;
      for (int32_t chunk = 0; chunk < alpha; chunk += 32) {
        const int32_t chunk_len = (alpha - chunk < 32) ? (alpha - chunk) : 32;
        const uint32_t f = (lane < chunk_len)
                               ? static_cast<uint32_t>(freq_tables[freq_off + chunk + lane])
                               : 0u;
        uint32_t x = f;
#pragma unroll
        for (int32_t o = 1; o < 32; o <<= 1) {
          const uint32_t y = __shfl_up_sync(0xFFFFFFFFu, x, o);
          if (lane >= o) x += y;
        }
        w_end[lane] = x;
        __syncwarp();
        const uint32_t chunk_total = w_end[chunk_len - 1];
        for (uint32_t k = static_cast<uint32_t>(lane); k < chunk_total; k += 32u) {
          int32_t lo = 0;
          int32_t hi = chunk_len - 1;
          while (lo < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (w_end[mid] <= k) lo = mid + 1;
            else hi = mid;
          }
          const uint32_t prev_end = (lo == 0) ? 0u : w_end[lo - 1];
          const uint32_t sym = static_cast<uint32_t>(chunk + lo);
          const uint32_t freq = w_end[lo] - prev_end;
          const uint32_t cdf = running_cdf + prev_end;
          const uint32_t stored_freq = (freq == table_size) ? 0u : freq;
          dst_wide[running_cdf + k] =
              static_cast<uint64_t>(sym) |
              (static_cast<uint64_t>(stored_freq) << 16) |
              (static_cast<uint64_t>(cdf) << 32);
        }
        __syncwarp();
        running_cdf += chunk_total;
      }
    }
  }
}

// Single warp-group decode step (peeled remainder vs full-warp hot loop).
// PB == 11 : specialized shlut8 (prob_bits == 11, unchecked renorm)
// PB ==  0 : generic shlut8 (prob_bits 9..10, unchecked renorm)
// PB == -1 : wide_lut (prob_bits 9..15, checked renorm)
// VPR_SHIFT > 0 implies cols == padded_cols and properly aligned output pointer:
//   - OUT_INT8 == false: VPR_SHIFT in {6, 8, 10} shifts vector >> VPR_SHIFT for row
//   - OUT_INT8 == true : VPR_SHIFT > 0 writes directly to out_i8 + (vector << 3) with zero division
template <int32_t PB, bool OUT_INT8, int32_t VPR_SHIFT, bool GUARANTEED_I8, bool FULL_WARP>
__device__ __forceinline__ void ep_decode_step(
    const uint16_t* __restrict__ payload,
    const uint16_t* __restrict__ input_begin,
    const uint16_t*& input,
    int64_t& avail,
    uint32_t& state,
    const float* __restrict__ scales,
    const uint8_t* __restrict__ sym_sh,
    const uint32_t* __restrict__ fb_sh,
    const uint64_t* __restrict__ wide_lut,
    const int32_t* __restrict__ meta_sh,
    __nv_bfloat16* __restrict__ out_bf16,
    int8_t* __restrict__ out_i8,
    int32_t prob_bits,
    uint32_t table_size,
    uint32_t state_mask,
    uint32_t coset_freq0,
    int32_t cols,
    int32_t padded_cols,
    int32_t vecs_per_row,
    bool use_u32_div,
    int64_t vector,
    int32_t lane,
    uint32_t mask_ge,
    bool valid,
    int32_t* __restrict__ error) {
  if (lane < 4 && payload != nullptr) {
    const bool has_data = (PB < 0) ? (avail > 0) : (input > input_begin);
    if (has_data) {
      const size_t dist_words = static_cast<size_t>(input - payload);
      const size_t step_words = static_cast<size_t>(64 * (lane + 1));
      if (dist_words >= step_words) {
        const char* p = reinterpret_cast<const char*>(input - step_words);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
      }
    }
  }

  int32_t c = 0;
  int32_t value[8];
  if (FULL_WARP || valid) {
    c = static_cast<int32_t>(
        ep_decode_coset<PB>(state, coset_freq0, prob_bits, state_mask, table_size));
  }
  if constexpr (PB >= 0) {
    rans_renormalize_unchecked<FULL_WARP>(valid, state, input, mask_ge);
  } else {
    if (!rans_renormalize_checked(FULL_WARP || valid, state, input, avail, mask_ge)) {
      set_error(error, 2);
    }
  }

  const uint32_t cTS = (PB == 11) ? (static_cast<uint32_t>(c) << 11)
                                  : (static_cast<uint32_t>(c) * table_size);
#pragma unroll
  for (int32_t field = 0; field < 8; ++field) {
    if (FULL_WARP || valid) {
      const int32_t table = (2 * field + 1) + c;
      uint32_t sym;
      if constexpr (PB == 11) {
        const uint32_t slot = state & 2047u;
        sym = static_cast<uint32_t>(
            sym_sh[(static_cast<uint32_t>(2 * field + 1) << 11) + cTS + slot]);
        const uint32_t fb = fb_sh[meta_sh[table] + sym];
        const uint32_t begin = fb & 0xFFFFu;
        const uint32_t freq = fb >> 16;
        state = freq * (state >> 11) + (slot - begin);
      } else if constexpr (PB == 0) {
        const uint32_t slot = state & state_mask;
        sym = static_cast<uint32_t>(
            sym_sh[static_cast<uint32_t>(2 * field + 1) * table_size + cTS + slot]);
        const uint32_t fb = fb_sh[meta_sh[table] + sym];
        const uint32_t begin = fb & 0xFFFFu;
        const uint32_t freq = fb >> 16;
        state = freq * (state >> prob_bits) + (slot - begin);
      } else {
        const uint32_t slot = state & state_mask;
        const uint64_t entry = __ldg(
            wide_lut + static_cast<int64_t>(table) * table_size + slot);
        sym = static_cast<uint32_t>(entry & 0xFFFFu);
        uint32_t freq = static_cast<uint32_t>((entry >> 16) & 0xFFFFu);
        if (freq == 0u) freq = table_size;
        const uint32_t cdf = static_cast<uint32_t>(entry >> 32);
        state = freq * (state >> prob_bits) + (slot - cdf);
      }
      value[field] = static_cast<int32_t>(sym) + meta_sh[table + kNumStreams];
    }
    if constexpr (PB >= 0) {
      rans_renormalize_unchecked<FULL_WARP>(valid, state, input, mask_ge);
    } else {
      if (!rans_renormalize_checked(FULL_WARP || valid, state, input, avail, mask_ge)) {
        set_error(error, 2);
      }
    }
  }

  if (FULL_WARP || valid) {
    int32_t parity = 0;
#pragma unroll
    for (int32_t field = 0; field < 7; ++field) parity += value[field];
    value[7] = 2 * value[7] + (parity & 1);

    if constexpr (!OUT_INT8) {
      int32_t row;
      if constexpr (VPR_SHIFT > 0) {
        row = static_cast<int32_t>(vector >> VPR_SHIFT);
      } else {
        row = use_u32_div
                  ? static_cast<int32_t>(
                        static_cast<uint32_t>(vector) / static_cast<uint32_t>(vecs_per_row))
                  : div_i64_i32(vector, vecs_per_row);
      }
      const float chalf = c ? 0.5f : 0.0f;
      const float scale = scales[row];
      uint32_t w[4];
#pragma unroll
      for (int32_t pair = 0; pair < 4; ++pair) {
        const float p0 = __fadd_rn(static_cast<float>(value[2 * pair]), chalf);
        const float p1 = __fadd_rn(static_cast<float>(value[2 * pair + 1]), chalf);
        const __nv_bfloat162 pair_bf = __floats2bfloat162_rn(
            __fmul_rn(p0, scale), __fmul_rn(p1, scale));
        w[pair] = *reinterpret_cast<const uint32_t*>(&pair_bf);
      }
      const uint4 packed = make_uint4(w[0], w[1], w[2], w[3]);

      if constexpr (VPR_SHIFT > 0) {
        *reinterpret_cast<uint4*>(out_bf16 + (vector << 3)) = packed;
      } else if (cols == padded_cols && (reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(out_bf16 + (vector << 3)) = packed;
      } else {
        const int32_t vec_in_row =
            static_cast<int32_t>(vector - static_cast<int64_t>(row) * vecs_per_row);
        const int32_t col0 = vec_in_row << 3;
        const int32_t col_end = (cols - col0 < 8) ? (cols - col0) : 8;
        __nv_bfloat16* dst = out_bf16 + static_cast<int64_t>(row) * cols + col0;
        if (col0 + 8 <= cols && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
          *reinterpret_cast<uint4*>(dst) = packed;
        } else if (col_end > 0) {
          const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&packed);
          for (int32_t j = 0; j < col_end; ++j) {
            dst[j] = vals[j];
          }
        }
      }
    } else {
      if constexpr (VPR_SHIFT > 0 && GUARANTEED_I8) {
        const uint32_t cu = static_cast<uint32_t>(c);
        const uint32_t b0 = ((static_cast<uint32_t>(value[0]) << 1) + cu) & 0xFFu;
        const uint32_t b1 = ((static_cast<uint32_t>(value[1]) << 1) + cu) & 0xFFu;
        const uint32_t b2 = ((static_cast<uint32_t>(value[2]) << 1) + cu) & 0xFFu;
        const uint32_t b3 = ((static_cast<uint32_t>(value[3]) << 1) + cu) & 0xFFu;
        const uint32_t b4 = ((static_cast<uint32_t>(value[4]) << 1) + cu) & 0xFFu;
        const uint32_t b5 = ((static_cast<uint32_t>(value[5]) << 1) + cu) & 0xFFu;
        const uint32_t b6 = ((static_cast<uint32_t>(value[6]) << 1) + cu) & 0xFFu;
        const uint32_t b7 = ((static_cast<uint32_t>(value[7]) << 1) + cu) & 0xFFu;
        const uint32_t w0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t w1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
        *reinterpret_cast<uint2*>(out_i8 + (vector << 3)) = make_uint2(w0, w1);
      } else if constexpr (VPR_SHIFT > 0 && !GUARANTEED_I8) {
        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        bool overflow = false;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          int64_t code64 = 2LL * static_cast<int64_t>(value[j]) + static_cast<int64_t>(c);
          if (code64 < -127LL || code64 > 127LL) {
            overflow = true;
            code64 = (code64 < -127LL) ? -127LL : 127LL;
          }
          const uint32_t byte = static_cast<uint32_t>(
              static_cast<uint8_t>(static_cast<int8_t>(code64)));
          if (j < 4) w0 |= byte << (j * 8);
          else w1 |= byte << ((j - 4) * 8);
        }
        if (overflow) set_error(error, 4);
        *reinterpret_cast<uint2*>(out_i8 + (vector << 3)) = make_uint2(w0, w1);
      } else {
        const int32_t row = use_u32_div
                                ? static_cast<int32_t>(
                                      static_cast<uint32_t>(vector) /
                                      static_cast<uint32_t>(vecs_per_row))
                                : div_i64_i32(vector, vecs_per_row);
        const int32_t vec_in_row =
            static_cast<int32_t>(vector - static_cast<int64_t>(row) * vecs_per_row);
        const int32_t col0 = vec_in_row << 3;
        const int32_t col_end = (cols - col0 < 8) ? (cols - col0) : 8;

        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        if constexpr (GUARANTEED_I8) {
          const uint32_t cu = static_cast<uint32_t>(c);
          const uint32_t b0 = ((static_cast<uint32_t>(value[0]) << 1) + cu) & 0xFFu;
          const uint32_t b1 = ((static_cast<uint32_t>(value[1]) << 1) + cu) & 0xFFu;
          const uint32_t b2 = ((static_cast<uint32_t>(value[2]) << 1) + cu) & 0xFFu;
          const uint32_t b3 = ((static_cast<uint32_t>(value[3]) << 1) + cu) & 0xFFu;
          const uint32_t b4 = ((static_cast<uint32_t>(value[4]) << 1) + cu) & 0xFFu;
          const uint32_t b5 = ((static_cast<uint32_t>(value[5]) << 1) + cu) & 0xFFu;
          const uint32_t b6 = ((static_cast<uint32_t>(value[6]) << 1) + cu) & 0xFFu;
          const uint32_t b7 = ((static_cast<uint32_t>(value[7]) << 1) + cu) & 0xFFu;
          w0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
          w1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
        } else {
          bool overflow = false;
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) {
            int64_t code64 = 2LL * static_cast<int64_t>(value[j]) + static_cast<int64_t>(c);
            if (code64 < -127LL || code64 > 127LL) {
              if (j < col_end) overflow = true;
              code64 = (code64 < -127LL) ? -127LL : 127LL;
            }
            const uint32_t byte = static_cast<uint32_t>(
                static_cast<uint8_t>(static_cast<int8_t>(code64)));
            if (j < 4) w0 |= byte << (j * 8);
            else w1 |= byte << ((j - 4) * 8);
          }
          if (overflow) set_error(error, 4);
        }
        const uint2 packed = make_uint2(w0, w1);
        int8_t* dst = out_i8 + static_cast<int64_t>(row) * cols + col0;
        if (col0 + 8 <= cols && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
          *reinterpret_cast<uint2*>(dst) = packed;
        } else if (col_end > 0) {
          const int8_t* vals = reinterpret_cast<const int8_t*>(&packed);
          for (int32_t j = 0; j < col_end; ++j) {
            dst[j] = vals[j];
          }
        }
      }
    }
  }
}

template <int32_t PB, bool OUT_INT8, int32_t VPR_SHIFT, bool GUARANTEED_I8>
__device__ __forceinline__ void ep_decode_tile(
    const uint16_t* __restrict__ payload,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ states,
    const float* __restrict__ scales,
    const uint8_t* __restrict__ sym_sh,
    const uint32_t* __restrict__ fb_sh,
    const uint64_t* __restrict__ wide_lut,
    const int32_t* __restrict__ meta_sh,
    __nv_bfloat16* __restrict__ out_bf16,
    int8_t* __restrict__ out_i8,
    int32_t prob_bits,
    uint32_t table_size,
    uint32_t state_mask,
    uint32_t coset_freq0,
    int32_t cols,
    int32_t padded_cols,
    int32_t vecs_per_row,
    int64_t num_vectors,
    int32_t tile_vectors,
    int32_t tile,
    int32_t* __restrict__ error) {
  const int32_t lane = threadIdx.x & 31;
  const uint32_t mask_ge = lane_mask_ge();
  const int64_t tile_begin = static_cast<int64_t>(tile) * tile_vectors;
  const int64_t rem_vecs = num_vectors - tile_begin;
  if (rem_vecs <= 0) return;
  const int32_t tile_count = static_cast<int32_t>(
      rem_vecs < tile_vectors ? rem_vecs : tile_vectors);

  const uint32_t off_begin = offsets[tile];
  const uint32_t off_end = offsets[tile + 1];
  if (off_end < off_begin) {
    set_error(error, 1);
    return;
  }
  const uint16_t* input_begin = payload + off_begin;
  const uint16_t* input = payload + off_end;
  int64_t avail = static_cast<int64_t>(off_end) - static_cast<int64_t>(off_begin);
  uint32_t state = states[static_cast<int64_t>(tile) * kNumStates + lane];

  const bool use_u32_div = (num_vectors <= 0xFFFFFFFFLL);
  const int32_t remainder = tile_count & (kNumStates - 1);
  int32_t output_offset = tile_count - remainder;

  if (remainder != 0) {
    ep_decode_step<PB, OUT_INT8, VPR_SHIFT, GUARANTEED_I8, false>(
        payload, input_begin, input, avail, state,
        scales, sym_sh, fb_sh, wide_lut, meta_sh,
        out_bf16, out_i8,
        prob_bits, table_size, state_mask, coset_freq0,
        cols, padded_cols, vecs_per_row, use_u32_div,
        tile_begin + output_offset + lane, lane, mask_ge, lane < remainder, error);
  }
  while (output_offset > 0) {
    output_offset -= kNumStates;
    ep_decode_step<PB, OUT_INT8, VPR_SHIFT, GUARANTEED_I8, true>(
        payload, input_begin, input, avail, state,
        scales, sym_sh, fb_sh, wide_lut, meta_sh,
        out_bf16, out_i8,
        prob_bits, table_size, state_mask, coset_freq0,
        cols, padded_cols, vecs_per_row, use_u32_div,
        tile_begin + output_offset + lane, lane, mask_ge, true, error);
  }

  if constexpr (PB >= 0) {
    if (input != input_begin || state != kStateMin) {
      set_error(error, 3);
    }
  } else {
    if (avail != 0 || state != kStateMin) {
      set_error(error, 3);
    }
  }
}

__device__ __forceinline__ void ep_stage_shlut(
    const uint8_t* __restrict__ sym_lut,
    const uint32_t* __restrict__ fb_lut,
    uint4* shmem_raw,
    uint8_t* sym_sh,
    uint32_t* fb_sh,
    uint32_t table_size,
    int32_t fb_entries) {
  const int32_t sym_bytes = kNumStreams * static_cast<int32_t>(table_size);
  if ((reinterpret_cast<uintptr_t>(sym_lut) & 15u) == 0u) {
    const int32_t n4 = sym_bytes >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(sym_lut);
    for (int32_t i = threadIdx.x; i < n4; i += blockDim.x) {
      shmem_raw[i] = src4[i];
    }
  } else {
    for (int32_t i = threadIdx.x; i < sym_bytes; i += blockDim.x) {
      sym_sh[i] = sym_lut[i];
    }
  }
  if ((reinterpret_cast<uintptr_t>(fb_lut) & 15u) == 0u) {
    const int32_t fb4 = fb_entries >> 2;
    const uint4* fsrc4 = reinterpret_cast<const uint4*>(fb_lut);
    uint4* fdst4 = reinterpret_cast<uint4*>(fb_sh);
    for (int32_t i = threadIdx.x; i < fb4; i += blockDim.x) {
      fdst4[i] = fsrc4[i];
    }
    const int32_t tail_base = fb4 << 2;
    for (int32_t i = tail_base + threadIdx.x; i < fb_entries; i += blockDim.x) {
      fb_sh[i] = fb_lut[i];
    }
  } else {
    for (int32_t i = threadIdx.x; i < fb_entries; i += blockDim.x) {
      fb_sh[i] = fb_lut[i];
    }
  }
  __syncthreads();
}

template <bool OUT_INT8>
__device__ __forceinline__ void ep_decode_body(
    const uint16_t* __restrict__ payload,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ states,
    const int32_t* __restrict__ stream_meta,
    const float* __restrict__ scales,
    const int32_t* __restrict__ plan_hdr,
    const uint8_t* __restrict__ sym_lut,
    const uint32_t* __restrict__ fb_lut,
    const uint64_t* __restrict__ wide_lut,
    __nv_bfloat16* __restrict__ out_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    int32_t cols,
    int32_t padded_cols,
    int64_t num_vectors,
    int32_t num_tiles,
    int32_t* __restrict__ error,
    uint4* shmem_raw) {
  __shared__ int32_t hdr_sh[9];
  __shared__ int32_t meta_sh[34];  // [0..16]: freq_off, [17..33]: sym_min
  __shared__ int32_t abort_sh;

  if (threadIdx.x < 9) {
    hdr_sh[threadIdx.x] = plan_hdr[threadIdx.x];
  }
  if (threadIdx.x < kNumStreams) {
    meta_sh[threadIdx.x] = stream_meta[threadIdx.x * kMetaStride + kMetaFreqOff];
    meta_sh[threadIdx.x + kNumStreams] =
        stream_meta[threadIdx.x * kMetaStride + kMetaSymMin];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const int32_t pe = hdr_sh[7];
    if (pe != 0) {
      set_error(error, pe);
    }
    int32_t bad_geom = 0;
    if (pe == 0) {
      if (cols <= 0 || padded_cols <= 0 || (padded_cols & 7) != 0 ||
          cols > padded_cols || num_vectors <= 0 || num_tiles <= 0 ||
          (num_vectors % (padded_cols >> 3)) != 0 ||
          hdr_sh[0] < 9 || hdr_sh[0] > 15 || hdr_sh[3] <= 0) {
        set_error(error, 1);
        bad_geom = 1;
      }
    }
    abort_sh = (pe != 0 || bad_geom != 0 || error[0] != 0) ? 1 : 0;
  }
  __syncthreads();
  if (abort_sh != 0) return;

  const int32_t prob_bits = hdr_sh[0];
  const uint32_t table_size = static_cast<uint32_t>(hdr_sh[1]);
  const uint32_t state_mask = static_cast<uint32_t>(hdr_sh[2]);
  const int32_t tile_vectors = hdr_sh[3];
  const uint32_t coset_freq0 = static_cast<uint32_t>(hdr_sh[4]);
  const int32_t use_shlut8 = hdr_sh[5];
  const int32_t fb_entries = hdr_sh[6];
  const bool guaranteed_i8 = (hdr_sh[8] != 0);
  const int32_t vecs_per_row = padded_cols >> 3;

  if constexpr (OUT_INT8) {
    if (out_scales != nullptr && scales != nullptr) {
      const int64_t rows = num_vectors / vecs_per_row;
      const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      const int64_t gstride = static_cast<int64_t>(gridDim.x) * blockDim.x;
      for (int64_t r = gtid; r < rows; r += gstride) {
        out_scales[r] = __fmul_rn(scales[r], 0.5f);
      }
    }
  }

  uint8_t* sym_sh = reinterpret_cast<uint8_t*>(shmem_raw);
  uint32_t* fb_sh = reinterpret_cast<uint32_t*>(
      sym_sh + static_cast<size_t>(kNumStreams) * table_size);

  if (use_shlut8 != 0) {
    ep_stage_shlut(sym_lut, fb_lut, shmem_raw, sym_sh, fb_sh, table_size, fb_entries);
  }

  const int32_t warp_in_block = threadIdx.x >> 5;
  const int32_t warps_per_block = blockDim.x >> 5;
  const int32_t tile = static_cast<int32_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (tile >= num_tiles) return;

  if constexpr (!OUT_INT8) {
    const bool fast_full =
        (cols == padded_cols) && ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (use_shlut8 != 0) {
      if (prob_bits == 11) {
        if (fast_full && vecs_per_row == 64) {
          ep_decode_tile<11, false, 6, false>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, 11, 2048u, 2047u, coset_freq0,
              cols, padded_cols, 64, num_vectors, tile_vectors, tile, error);
        } else if (fast_full && vecs_per_row == 256) {
          ep_decode_tile<11, false, 8, false>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, 11, 2048u, 2047u, coset_freq0,
              cols, padded_cols, 256, num_vectors, tile_vectors, tile, error);
        } else if (fast_full && vecs_per_row == 1024) {
          ep_decode_tile<11, false, 10, false>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, 11, 2048u, 2047u, coset_freq0,
              cols, padded_cols, 1024, num_vectors, tile_vectors, tile, error);
        } else {
          ep_decode_tile<11, false, 0, false>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, 11, 2048u, 2047u, coset_freq0,
              cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
        }
      } else {
        ep_decode_tile<0, false, 0, false>(
            payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
            out_bf16, out_i8, prob_bits, table_size, state_mask, coset_freq0,
            cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
      }
    } else {
      ep_decode_tile<-1, false, 0, false>(
          payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
          out_bf16, out_i8, prob_bits, table_size, state_mask, coset_freq0,
          cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
    }
  } else {
    const bool fast_full =
        (cols == padded_cols) && ((reinterpret_cast<uintptr_t>(out_i8) & 7u) == 0u);
    if (use_shlut8 != 0) {
      if (prob_bits == 11) {
        if (fast_full && guaranteed_i8) {
          ep_decode_tile<11, true, 1, true>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, 11, 2048u, 2047u, coset_freq0,
              cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
        } else if (fast_full) {
          ep_decode_tile<11, true, 1, false>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, 11, 2048u, 2047u, coset_freq0,
              cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
        } else if (guaranteed_i8) {
          ep_decode_tile<11, true, 0, true>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, 11, 2048u, 2047u, coset_freq0,
              cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
        } else {
          ep_decode_tile<11, true, 0, false>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, 11, 2048u, 2047u, coset_freq0,
              cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
        }
      } else {
        if (fast_full && guaranteed_i8) {
          ep_decode_tile<0, true, 1, true>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, prob_bits, table_size, state_mask, coset_freq0,
              cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
        } else {
          ep_decode_tile<0, true, 0, false>(
              payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
              out_bf16, out_i8, prob_bits, table_size, state_mask, coset_freq0,
              cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
        }
      }
    } else {
      ep_decode_tile<-1, true, 0, false>(
          payload, offsets, states, scales, sym_sh, fb_sh, wide_lut, meta_sh,
          out_bf16, out_i8, prob_bits, table_size, state_mask, coset_freq0,
          cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
    }
  }
}

// H4 = ones - 2 * antidiagonal, matching kernels/experts7.cu.
__device__ __forceinline__ void h4(float& a, float& b, float& c, float& d) {
  const float s = (a + b) + (c + d);
  const float A = s - 2.0f * d;
  const float B = s - 2.0f * c;
  const float C = s - 2.0f * b;
  const float D = s - 2.0f * a;
  a = A;
  b = B;
  c = C;
  d = D;
}

__device__ __forceinline__ void h16(float* v) {
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) h4(v[i], v[i + 4], v[i + 8], v[i + 12]);
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) h4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

// Bank address of 16 weights from column c (multiple of 16): exact match to kernels/qtip.cu & experts7.cu.
__device__ __forceinline__ int32_t slot_g(int32_t col) {
  return ((col >> 6) & 3) * 32 + ((col >> 1) & 3) * 8 + ((col >> 4) & 3) * 2 + (col & 1);
}

__device__ __forceinline__ int32_t slot_d(int32_t col) {
  return (col & 192) + (((col >> 4) & 3) * 2 + ((col >> 1) & 1)) * 8 + ((col >> 2) & 3) * 2 + (col & 1);
}

__device__ __forceinline__ int64_t at(bool down, int32_t row, int32_t c) {
  const int32_t z = down ? slot_d(row & 255) : slot_g(row & 255) + (row >> 11) * 128;
  const int32_t piece = down ? (row >> 8) * 32 : (((row >> 8) & 7) * 2 + ((row >> 3) & 1)) * 8;
  return static_cast<int64_t>(
      (piece + (c >> 6)) * 16384 + z * 64 + ((((c >> 4) & 3) ^ ((z >> 1) & 3)) << 4));
}

template <bool SRC_BF16>
__device__ __forceinline__ void ep_load16(const void* __restrict__ src, int64_t elem_off, float* v) {
  if constexpr (SRC_BF16) {
    const uint4* p4 = reinterpret_cast<const uint4*>(
        static_cast<const __nv_bfloat16*>(src) + elem_off);
    const uint4 a0 = p4[0];
    const uint4 a1 = p4[1];
    const uint32_t words[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      v[2 * i] = __uint_as_float(words[i] << 16);
      v[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
  } else {
    union {
      uint4 u4;
      int8_t s8[16];
    } packed;
    packed.u4 = *reinterpret_cast<const uint4*>(
        static_cast<const int8_t*>(src) + elem_off);
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      v[i] = static_cast<float>(packed.s8[i]);
    }
  }
}

// Legacy row packer (used by ep_h256_pack_experts for both K=512 and K=2048).
template <int32_t K, bool SRC_BF16>
__device__ __forceinline__ void ep_h256_pack_row(
    const void* __restrict__ src,
    const float* __restrict__ in_scales,
    int8_t* __restrict__ expert_bank,
    float* __restrict__ out_scales,
    float* __restrict__ warp_buf,
    int64_t src_row,
    int64_t dst_scale_idx,
    int32_t r) {
  constexpr int32_t kChunks = K / 512;
  const int32_t lane = threadIdx.x & 31;
  const int32_t g = lane >> 4;
  const int32_t h = lane & 15;

  float v[kChunks][16];
  float m = 1e-30f;

#pragma unroll
  for (int32_t p = 0; p < kChunks; ++p) {
    const int64_t elem_off = src_row * K + p * 512 + g * 256 + h * 16;
    ep_load16<SRC_BF16>(src, elem_off, v[p]);

    h16(v[p]);
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      warp_buf[g * 256 + i * 16 + h] = v[p][i];
    }
    __syncwarp();
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      v[p][i] = warp_buf[g * 256 + h * 16 + i];
    }
    __syncwarp();

    h16(v[p]);
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      m = fmaxf(m, fabsf(v[p][i]));
    }
  }

#pragma unroll
  for (int32_t o = 1; o < 32; o <<= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
  }

  if (lane == 0) {
    const float row_in_scale = SRC_BF16 ? 1.0f : in_scales[src_row];
    out_scales[dst_scale_idx] = __fdiv_rn(__fmul_rn(row_in_scale, m), 127.0f * 16.0f);
  }

  const float inv = __fdiv_rn(127.0f, m);
  int8_t* b = reinterpret_cast<int8_t*>(warp_buf);
#pragma unroll
  for (int32_t p = 0; p < kChunks; ++p) {
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      int32_t q = __float2int_rn(v[p][i] * inv);
      if (q < -127) q = -127;
      else if (q > 127) q = 127;
      b[g * 256 + i * 16 + h] = static_cast<int8_t>(q);
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(expert_bank + at(K == 2048, r, (p * 32 + lane) * 16)) =
        reinterpret_cast<const uint4*>(b)[lane];
    __syncwarp();
  }
}

// Fast gate/up row packer (K=512, 16 float regs/thread, 16 KB smem per 8-warp block).
template <bool SRC_BF16>
__device__ __forceinline__ void ep_h256_pack_gate_row(
    const void* __restrict__ src,
    const float* __restrict__ slab_scales,
    float scale_mul,
    int8_t* __restrict__ expert_bank,
    float* __restrict__ out_scales,
    float* __restrict__ warp_buf,
    int64_t src_row,
    int64_t scale_row,
    int64_t dst_scale_idx,
    int32_t r) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t g = lane >> 4;
  const int32_t h = lane & 15;

  float v[16];
  ep_load16<SRC_BF16>(src, src_row * 512 + g * 256 + h * 16, v);

  h16(v);
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    warp_buf[g * 256 + i * 16 + h] = v[i];
  }
  __syncwarp();
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    v[i] = warp_buf[g * 256 + h * 16 + i];
  }
  __syncwarp();

  h16(v);
  float m = 1e-30f;
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    m = fmaxf(m, fabsf(v[i]));
  }
#pragma unroll
  for (int32_t o = 1; o < 32; o <<= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
  }

  if (lane == 0) {
    if constexpr (SRC_BF16) {
      out_scales[dst_scale_idx] = __fdiv_rn(m, 127.0f * 16.0f);
    } else {
      const float row_scale = __fmul_rn(slab_scales[scale_row], scale_mul);
      out_scales[dst_scale_idx] = __fdiv_rn(__fmul_rn(row_scale, m), 127.0f * 16.0f);
    }
  }

  const float inv = __fdiv_rn(127.0f, m);
  int8_t* b = reinterpret_cast<int8_t*>(warp_buf);
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    int32_t q = __float2int_rn(v[i] * inv);
    if (q < -127) q = -127;
    else if (q > 127) q = 127;
    b[g * 256 + i * 16 + h] = static_cast<int8_t>(q);
  }
  __syncwarp();
  *reinterpret_cast<uint4*>(expert_bank + at(false, r, lane * 16)) =
      reinterpret_cast<const uint4*>(b)[lane];
  __syncwarp();
}

// Fast down row packer (K=2048, 16 float regs/thread via rot[4][2048] + qbuf[4][512] = 34 KB smem).
// Stores rotated floats conflict-free at chunk_rot[i * 32 + lane], stages int8 in qbuf[w][512].
template <bool SRC_BF16>
__device__ __forceinline__ void ep_h256_pack_down_row(
    const void* __restrict__ src,
    const float* __restrict__ slab_scales,
    float scale_mul,
    int8_t* __restrict__ expert_bank,
    float* __restrict__ out_scales,
    float* __restrict__ warp_rot,
    int8_t* __restrict__ warp_qbuf,
    int64_t src_row,
    int64_t scale_row,
    int64_t dst_scale_idx,
    int32_t r) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t g = lane >> 4;
  const int32_t h = lane & 15;

  float m = 1e-30f;

#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    float* chunk_rot = warp_rot + p * 512;
    float v[16];
    ep_load16<SRC_BF16>(src, src_row * 2048 + p * 512 + g * 256 + h * 16, v);

    h16(v);
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      chunk_rot[g * 256 + i * 16 + h] = v[i];
    }
    __syncwarp();
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      v[i] = chunk_rot[g * 256 + h * 16 + i];
    }
    __syncwarp();

    h16(v);
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      m = fmaxf(m, fabsf(v[i]));
      chunk_rot[i * 32 + lane] = v[i];
    }
  }

#pragma unroll
  for (int32_t o = 1; o < 32; o <<= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
  }

  if (lane == 0) {
    if constexpr (SRC_BF16) {
      out_scales[dst_scale_idx] = __fdiv_rn(m, 127.0f * 16.0f);
    } else {
      const float row_scale = __fmul_rn(slab_scales[scale_row], scale_mul);
      out_scales[dst_scale_idx] = __fdiv_rn(__fmul_rn(row_scale, m), 127.0f * 16.0f);
    }
  }

  const float inv = __fdiv_rn(127.0f, m);
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const float* chunk_rot = warp_rot + p * 512;
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      int32_t q = __float2int_rn(chunk_rot[i * 32 + lane] * inv);
      if (q < -127) q = -127;
      else if (q > 127) q = 127;
      warp_qbuf[g * 256 + i * 16 + h] = static_cast<int8_t>(q);
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(expert_bank + at(true, r, (p * 32 + lane) * 16)) =
        reinterpret_cast<const uint4*>(warp_qbuf)[lane];
    __syncwarp();
  }
}

__device__ __forceinline__ const float* select_slab_scales(
    int32_t e,
    const float* s0,
    const float* s1,
    const float* s2,
    const float* s3,
    int32_t rows_per_expert,
    int64_t& scale_row_base) {
  const int32_t slab_idx = e >> 6;
  const float* ptr =
      (slab_idx == 0) ? s0 : (slab_idx == 1) ? s1 : (slab_idx == 2) ? s2 : s3;
  if (ptr != nullptr) {
    scale_row_base = static_cast<int64_t>(e & 63) * rows_per_expert;
    return ptr;
  }
  scale_row_base = static_cast<int64_t>(e) * rows_per_expert;
  return s0;
}

// Exact integer H4 / H16 for lossless int16 H256 rotation on INT8 lattice codes (2*z+c in [-127, 127]).
// Every entry of H256 = H16 (x) H16 is +/-1, so max |H256 @ x| <= 127 * 256 = 32,512 < 32,767:
// fits losslessly in int16 SMEM and matches float H256 bit-for-bit (exact integers <= 32,512).
__device__ __forceinline__ void h4_i32(int32_t& a, int32_t& b, int32_t& c, int32_t& d) {
  const int32_t s = (a + b) + (c + d);
  const int32_t A = s - (d + d);
  const int32_t B = s - (c + c);
  const int32_t C = s - (b + b);
  const int32_t D = s - (a + a);
  a = A;
  b = B;
  c = C;
  d = D;
}

__device__ __forceinline__ void h16_i32(int32_t* v) {
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) h4_i32(v[i], v[i + 4], v[i + 8], v[i + 12]);
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) h4_i32(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

// Warp-collaborative int16 H256 + quant + swizzled bank-pack for one full row r of a slab.
// Safe whether src_row == wsmem (in-place fused interior row) or src_row == boundary_buf (boundary row).
// Required wsmem size (16-byte aligned):
//   IS_DOWN == false (K=512)  : 1,024 B (512 int16)
//   IS_DOWN == true  (K=2048) : 4,096 B (2048 int16; backward p=3..0 in-place rotation, forward p=0..3 quant)
template <bool IS_DOWN>
__device__ __forceinline__ void ep_h256_pack_i16_row(
    const int8_t* __restrict__ src_row,
    const float* __restrict__ slab_scales,
    int8_t* __restrict__ out_bank,
    float* __restrict__ out_scales,
    uint8_t* __restrict__ wsmem,
    int64_t r,
    int64_t dst_expert_base) {
  constexpr int32_t kRowsPerExpert = IS_DOWN ? 512 : 4096;
  constexpr int32_t kRowExpShift = IS_DOWN ? 9 : 12;
  constexpr int64_t kExpertElems = IS_DOWN ? (512LL * 2048LL) : (4096LL * 512LL);

  const int32_t lane = threadIdx.x & 31;
  const int32_t g = lane >> 4;
  const int32_t h = lane & 15;

  const int32_t e_in_slab = static_cast<int32_t>(r >> kRowExpShift);
  const int32_t r_in_expert = static_cast<int32_t>(r & (kRowsPerExpert - 1));
  const int64_t dst_expert = dst_expert_base + e_in_slab;
  int8_t* expert_bank = out_bank + dst_expert * kExpertElems;

  if constexpr (!IS_DOWN) {
    int32_t v[16];
    {
      union {
        uint4 u4;
        int8_t s8[16];
      } packed;
      packed.u4 = *reinterpret_cast<const uint4*>(src_row + g * 256 + h * 16);
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) v[i] = static_cast<int32_t>(packed.s8[i]);
    }
    __syncwarp();

    h16_i32(v);
    int16_t* hbuf = reinterpret_cast<int16_t*>(wsmem);
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      hbuf[g * 256 + i * 16 + h] = static_cast<int16_t>(v[i]);
    }
    __syncwarp();
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      v[i] = static_cast<int32_t>(hbuf[g * 256 + h * 16 + i]);
    }
    __syncwarp();

    h16_i32(v);
    int32_t m_i32 = 0;
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      const int32_t av = (v[i] < 0) ? -v[i] : v[i];
      if (av > m_i32) m_i32 = av;
    }
#pragma unroll
    for (int32_t o = 1; o < 32; o <<= 1) {
      const int32_t other = __shfl_xor_sync(0xFFFFFFFFu, m_i32, o);
      if (other > m_i32) m_i32 = other;
    }

    const float m = (m_i32 == 0) ? 1e-30f : static_cast<float>(m_i32);
    if (lane == 0) {
      const float row_scale = __fmul_rn(slab_scales[r], 0.5f);
      out_scales[dst_expert * kRowsPerExpert + r_in_expert] =
          __fdiv_rn(__fmul_rn(row_scale, m), 127.0f * 16.0f);
    }

    const float inv = __fdiv_rn(127.0f, m);
    int8_t* qbuf = reinterpret_cast<int8_t*>(wsmem);
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      int32_t q = __float2int_rn(static_cast<float>(v[i]) * inv);
      if (q < -127) q = -127;
      else if (q > 127) q = 127;
      qbuf[g * 256 + i * 16 + h] = static_cast<int8_t>(q);
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(expert_bank + at(false, r_in_expert, lane * 16)) =
        reinterpret_cast<const uint4*>(qbuf)[lane];
    __syncwarp();
  } else {
    int16_t* rot_all = reinterpret_cast<int16_t*>(wsmem);  // 4,096 B
    int32_t m_i32 = 0;

    // Reverse chunk order p=3..0 allows in-place expansion from bytes [0..2047] -> [0..4095].
#pragma unroll
    for (int32_t p = 3; p >= 0; --p) {
      int32_t v[16];
      {
        union {
          uint4 u4;
          int8_t s8[16];
        } packed;
        packed.u4 = *reinterpret_cast<const uint4*>(src_row + p * 512 + g * 256 + h * 16);
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) v[i] = static_cast<int32_t>(packed.s8[i]);
      }
      __syncwarp();

      h16_i32(v);
      int16_t* chunk_rot = rot_all + p * 512;
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        chunk_rot[g * 256 + i * 16 + h] = static_cast<int16_t>(v[i]);
      }
      __syncwarp();
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        v[i] = static_cast<int32_t>(chunk_rot[g * 256 + h * 16 + i]);
      }
      __syncwarp();

      h16_i32(v);
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        const int32_t av = (v[i] < 0) ? -v[i] : v[i];
        if (av > m_i32) m_i32 = av;
        chunk_rot[i * 32 + lane] = static_cast<int16_t>(v[i]);
      }
    }

#pragma unroll
    for (int32_t o = 1; o < 32; o <<= 1) {
      const int32_t other = __shfl_xor_sync(0xFFFFFFFFu, m_i32, o);
      if (other > m_i32) m_i32 = other;
    }

    const float m = (m_i32 == 0) ? 1e-30f : static_cast<float>(m_i32);
    if (lane == 0) {
      const float row_scale = __fmul_rn(slab_scales[r], 0.5f);
      out_scales[dst_expert * kRowsPerExpert + r_in_expert] =
          __fdiv_rn(__fmul_rn(row_scale, m), 127.0f * 16.0f);
    }

    const float inv = __fdiv_rn(127.0f, m);
    int8_t* qbuf = reinterpret_cast<int8_t*>(wsmem);  // reuses bytes [0..511] after p=0 load
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int16_t* chunk_rot = rot_all + p * 512;
      int32_t qv[16];
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        int32_t q = __float2int_rn(static_cast<float>(chunk_rot[i * 32 + lane]) * inv);
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        qv[i] = q;
      }
      if (p == 0) __syncwarp();
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        qbuf[g * 256 + i * 16 + h] = static_cast<int8_t>(qv[i]);
      }
      __syncwarp();
      *reinterpret_cast<uint4*>(expert_bank + at(true, r_in_expert, (p * 32 + lane) * 16)) =
          reinterpret_cast<const uint4*>(qbuf)[lane];
      __syncwarp();
    }
  }
}

// Single warp step of fused rANS decode -> per-warp SMEM row buffer / boundary buffer -> int16 H256 bank pack.
// Vectors are decoded backwards from tile_end toward tile_begin; a full interior row completes
// whenever its vec_in_row == 0 arrives (strictly impossible on FULL_WARP == false remainder step
// since remainder <= 31 < kVpr).
template <int32_t PB, bool IS_DOWN, bool GUARANTEED_I8, bool FULL_WARP>
__device__ __forceinline__ void ep_decode_step_fused(
    const uint16_t* __restrict__ payload,
    const uint16_t* __restrict__ input_begin,
    const uint16_t*& input,
    uint32_t& state,
    const float* __restrict__ slab_scales,
    const uint8_t* __restrict__ sym_sh,
    const uint32_t* __restrict__ fb_sh,
    const int32_t* __restrict__ meta_sh,
    int8_t* __restrict__ out_bank,
    float* __restrict__ out_scales,
    int8_t* __restrict__ slab_b_buf,
    uint8_t* __restrict__ wsmem,
    int32_t prob_bits,
    uint32_t table_size,
    uint32_t state_mask,
    uint32_t coset_freq0,
    int64_t vec0,
    int32_t step_len,
    int64_t first_full_row,
    int64_t last_full_row_excl,
    int32_t tile,
    int64_t dst_expert_base,
    int32_t lane,
    uint32_t mask_ge,
    int32_t* __restrict__ error) {
  constexpr int32_t kCols = IS_DOWN ? 2048 : 512;
  constexpr int32_t kVpr = IS_DOWN ? 256 : 64;
  constexpr int32_t kVprShift = IS_DOWN ? 8 : 6;

  if (lane < 4 && payload != nullptr && input > input_begin) {
    const size_t dist_words = static_cast<size_t>(input - payload);
    const size_t step_words = static_cast<size_t>(64 * (lane + 1));
    if (dist_words >= step_words) {
      const char* p = reinterpret_cast<const char*>(input - step_words);
      asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
    }
  }

  const bool valid = FULL_WARP || (lane < step_len);
  int32_t c = 0;
  int32_t value[8];
  if (valid) {
    c = static_cast<int32_t>(
        ep_decode_coset<PB>(state, coset_freq0, prob_bits, state_mask, table_size));
  }
  rans_renormalize_unchecked<FULL_WARP>(valid, state, input, mask_ge);

  const uint32_t cTS = (PB == 11) ? (static_cast<uint32_t>(c) << 11)
                                  : (static_cast<uint32_t>(c) * table_size);
#pragma unroll
  for (int32_t field = 0; field < 8; ++field) {
    if (valid) {
      const int32_t table = (2 * field + 1) + c;
      uint32_t sym;
      if constexpr (PB == 11) {
        const uint32_t slot = state & 2047u;
        sym = static_cast<uint32_t>(
            sym_sh[(static_cast<uint32_t>(2 * field + 1) << 11) + cTS + slot]);
        const uint32_t fb = fb_sh[meta_sh[table] + sym];
        const uint32_t begin = fb & 0xFFFFu;
        const uint32_t freq = fb >> 16;
        state = freq * (state >> 11) + (slot - begin);
      } else {
        const uint32_t slot = state & state_mask;
        sym = static_cast<uint32_t>(
            sym_sh[static_cast<uint32_t>(2 * field + 1) * table_size + cTS + slot]);
        const uint32_t fb = fb_sh[meta_sh[table] + sym];
        const uint32_t begin = fb & 0xFFFFu;
        const uint32_t freq = fb >> 16;
        state = freq * (state >> prob_bits) + (slot - begin);
      }
      value[field] = static_cast<int32_t>(sym) + meta_sh[table + kNumStreams];
    }
    rans_renormalize_unchecked<FULL_WARP>(valid, state, input, mask_ge);
  }

  uint2 packed = make_uint2(0u, 0u);
  if (valid) {
    int32_t parity = 0;
#pragma unroll
    for (int32_t field = 0; field < 7; ++field) parity += value[field];
    value[7] = 2 * value[7] + (parity & 1);

    if constexpr (GUARANTEED_I8) {
      const uint32_t cu = static_cast<uint32_t>(c);
      const uint32_t b0 = ((static_cast<uint32_t>(value[0]) << 1) + cu) & 0xFFu;
      const uint32_t b1 = ((static_cast<uint32_t>(value[1]) << 1) + cu) & 0xFFu;
      const uint32_t b2 = ((static_cast<uint32_t>(value[2]) << 1) + cu) & 0xFFu;
      const uint32_t b3 = ((static_cast<uint32_t>(value[3]) << 1) + cu) & 0xFFu;
      const uint32_t b4 = ((static_cast<uint32_t>(value[4]) << 1) + cu) & 0xFFu;
      const uint32_t b5 = ((static_cast<uint32_t>(value[5]) << 1) + cu) & 0xFFu;
      const uint32_t b6 = ((static_cast<uint32_t>(value[6]) << 1) + cu) & 0xFFu;
      const uint32_t b7 = ((static_cast<uint32_t>(value[7]) << 1) + cu) & 0xFFu;
      packed = make_uint2(
          b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
          b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    } else {
      uint32_t w0 = 0u;
      uint32_t w1 = 0u;
      bool overflow = false;
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        int64_t code64 = 2LL * static_cast<int64_t>(value[j]) + static_cast<int64_t>(c);
        if (code64 < -127LL || code64 > 127LL) {
          overflow = true;
          code64 = (code64 < -127LL) ? -127LL : 127LL;
        }
        const uint32_t byte = static_cast<uint32_t>(
            static_cast<uint8_t>(static_cast<int8_t>(code64)));
        if (j < 4) w0 |= byte << (j * 8);
        else w1 |= byte << ((j - 4) * 8);
      }
      if (overflow) set_error(error, 4);
      packed = make_uint2(w0, w1);
    }
  }

  // Uniform warp-level row routing (step touches at most two consecutive rows: row_lo, row_hi).
  const int64_t vec_last = vec0 + static_cast<int64_t>(step_len - 1);
  const int64_t row_lo = vec0 >> kVprShift;
  const int64_t row_hi = vec_last >> kVprShift;
  const int64_t my_vec = vec0 + lane;
  const int64_t my_row = my_vec >> kVprShift;
  const int32_t my_col0 = static_cast<int32_t>(my_vec & (kVpr - 1)) << 3;
  int8_t* row_i8 = reinterpret_cast<int8_t*>(wsmem);

  // Phase A: handle row_hi (higher row in backward sweep; may complete now).
  if (row_hi >= last_full_row_excl) {
    if (valid && my_row == row_hi) {
      *reinterpret_cast<uint2*>(
          slab_b_buf + static_cast<int64_t>(tile) * kCols + my_col0) = packed;
    }
  } else if (row_hi < first_full_row) {
    if (valid && my_row == row_hi) {
      *reinterpret_cast<uint2*>(
          slab_b_buf + static_cast<int64_t>(tile - 1) * kCols + my_col0) = packed;
    }
  } else {
    if (valid && my_row == row_hi) {
      *reinterpret_cast<uint2*>(row_i8 + my_col0) = packed;
    }
    if constexpr (FULL_WARP) {
      if ((row_hi << kVprShift) >= vec0) {
        __syncwarp();
        ep_h256_pack_i16_row<IS_DOWN>(
            row_i8, slab_scales, out_bank, out_scales, wsmem, row_hi, dst_expert_base);
      }
    }
  }

  // Phase B: handle row_lo when this step straddles two rows (can never complete in same step since kVpr >= 64 > 32).
  if (row_lo != row_hi) {
    if (row_lo < first_full_row) {
      if (valid && my_row == row_lo) {
        *reinterpret_cast<uint2*>(
            slab_b_buf + static_cast<int64_t>(tile - 1) * kCols + my_col0) = packed;
      }
    } else {
      if (valid && my_row == row_lo) {
        *reinterpret_cast<uint2*>(row_i8 + my_col0) = packed;
      }
    }
  }
}

template <int32_t PB, bool IS_DOWN, bool GUARANTEED_I8>
__device__ __forceinline__ void ep_decode_pack_tile(
    const uint16_t* __restrict__ payload,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ states,
    const float* __restrict__ slab_scales,
    const uint8_t* __restrict__ sym_sh,
    const uint32_t* __restrict__ fb_sh,
    const int32_t* __restrict__ meta_sh,
    int8_t* __restrict__ out_bank,
    float* __restrict__ out_scales,
    int8_t* __restrict__ slab_b_buf,
    uint8_t* __restrict__ wsmem,
    int32_t prob_bits,
    uint32_t table_size,
    uint32_t state_mask,
    uint32_t coset_freq0,
    int64_t num_vectors,
    int32_t tile_vectors,
    int32_t tile,
    int64_t dst_expert_base,
    int32_t* __restrict__ error) {
  constexpr int32_t kVpr = IS_DOWN ? 256 : 64;
  constexpr int32_t kVprShift = IS_DOWN ? 8 : 6;

  const int32_t lane = threadIdx.x & 31;
  const uint32_t mask_ge = lane_mask_ge();
  const int64_t tile_begin = static_cast<int64_t>(tile) * tile_vectors;
  const int64_t rem_vecs = num_vectors - tile_begin;
  if (rem_vecs <= 0) return;
  const int32_t tile_count = static_cast<int32_t>(
      rem_vecs < tile_vectors ? rem_vecs : tile_vectors);
  const int64_t tile_end = tile_begin + tile_count;

  const uint32_t off_begin = offsets[tile];
  const uint32_t off_end = offsets[tile + 1];
  if (off_end < off_begin) {
    set_error(error, 1);
    return;
  }
  const uint16_t* input_begin = payload + off_begin;
  const uint16_t* input = payload + off_end;
  uint32_t state = states[static_cast<int64_t>(tile) * kNumStates + lane];

  const int64_t first_full_row = (tile_begin + (kVpr - 1)) >> kVprShift;
  const int64_t last_full_row_excl = tile_end >> kVprShift;

  const int32_t remainder = tile_count & (kNumStates - 1);
  int32_t output_offset = tile_count - remainder;

  if (remainder != 0) {
    ep_decode_step_fused<PB, IS_DOWN, GUARANTEED_I8, false>(
        payload, input_begin, input, state,
        slab_scales, sym_sh, fb_sh, meta_sh,
        out_bank, out_scales, slab_b_buf, wsmem,
        prob_bits, table_size, state_mask, coset_freq0,
        tile_begin + output_offset, remainder,
        first_full_row, last_full_row_excl, tile, dst_expert_base,
        lane, mask_ge, error);
  }
  while (output_offset > 0) {
    output_offset -= kNumStates;
    ep_decode_step_fused<PB, IS_DOWN, GUARANTEED_I8, true>(
        payload, input_begin, input, state,
        slab_scales, sym_sh, fb_sh, meta_sh,
        out_bank, out_scales, slab_b_buf, wsmem,
        prob_bits, table_size, state_mask, coset_freq0,
        tile_begin + output_offset, kNumStates,
        first_full_row, last_full_row_excl, tile, dst_expert_base,
        lane, mask_ge, error);
  }

  if (input != input_begin || state != kStateMin) {
    set_error(error, 3);
  }
}

template <bool IS_DOWN>
__device__ __forceinline__ void ep_decode_pack_fused_body(
    const uint16_t* p0, const uint32_t* o0, const uint32_t* st0, const int32_t* m0, const float* sc0, int32_t nt0,
    const uint16_t* p1, const uint32_t* o1, const uint32_t* st1, const int32_t* m1, const float* sc1, int32_t nt1,
    const uint16_t* p2, const uint32_t* o2, const uint32_t* st2, const int32_t* m2, const float* sc2, int32_t nt2,
    const uint16_t* p3, const uint32_t* o3, const uint32_t* st3, const int32_t* m3, const float* sc3, int32_t nt3,
    const uint8_t* __restrict__ batch_buf, int32_t slot_offset,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int8_t* __restrict__ boundary_buf, int32_t bstride_rows,
    int32_t experts_per_slab, int32_t expert_offset,
    int32_t num_slabs, int32_t* __restrict__ error,
    uint4* shmem_raw) {
  constexpr int32_t kCols = IS_DOWN ? 2048 : 512;
  constexpr int32_t kVpr = IS_DOWN ? 256 : 64;
  constexpr int32_t kRowsPerExpert = IS_DOWN ? 512 : 4096;
  constexpr int32_t kWarpSmemBytes = IS_DOWN ? 4096 : 1024;

  __shared__ int32_t hdr_sh[9];
  __shared__ int32_t meta_sh[34];
  __shared__ int32_t abort_sh;

  const int32_t s = static_cast<int32_t>(blockIdx.y);
  if (s < 0 || s >= num_slabs || s >= 4) return;

  const uint16_t* payload = nullptr;
  const uint32_t* offsets = nullptr;
  const uint32_t* states = nullptr;
  const int32_t* stream_meta = nullptr;
  const float* slab_scales = nullptr;
  int32_t num_tiles = 0;
  switch (s) {
    case 0: payload = p0; offsets = o0; states = st0; stream_meta = m0; slab_scales = sc0; num_tiles = nt0; break;
    case 1: payload = p1; offsets = o1; states = st1; stream_meta = m1; slab_scales = sc1; num_tiles = nt1; break;
    case 2: payload = p2; offsets = o2; states = st2; stream_meta = m2; slab_scales = sc2; num_tiles = nt2; break;
    default: payload = p3; offsets = o3; states = st3; stream_meta = m3; slab_scales = sc3; num_tiles = nt3; break;
  }

  const int32_t warps_per_block = blockDim.x >> 5;
  if (blockIdx.x > 0 && static_cast<int32_t>(blockIdx.x) * warps_per_block >= num_tiles) {
    return;
  }

  const uint8_t* slot_base =
      batch_buf + static_cast<int64_t>(slot_offset + s) * kBatchSlotBytes;
  const int32_t* plan_hdr = reinterpret_cast<const int32_t*>(slot_base + kBatchPlanOff);
  const uint8_t* sym_lut = slot_base + kBatchSymOff;
  const uint32_t* fb_lut = reinterpret_cast<const uint32_t*>(slot_base + kBatchFbOff);

  if (threadIdx.x < 9) {
    hdr_sh[threadIdx.x] = plan_hdr[threadIdx.x];
  }
  if (threadIdx.x < kNumStreams) {
    meta_sh[threadIdx.x] = stream_meta[threadIdx.x * kMetaStride + kMetaFreqOff];
    meta_sh[threadIdx.x + kNumStreams] =
        stream_meta[threadIdx.x * kMetaStride + kMetaSymMin];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const int32_t pe = hdr_sh[7];
    if (pe != 0) {
      set_error(error, pe);
    }
    int32_t bad = 0;
    if (pe == 0) {
      if (hdr_sh[5] == 0 || hdr_sh[3] < kVpr) {
        set_error(error, 5);
        bad = 1;
      } else if (experts_per_slab <= 0 || hdr_sh[0] < 9 || hdr_sh[0] > 11 ||
                 (num_tiles > 1 && (boundary_buf == nullptr || bstride_rows < num_tiles - 1))) {
        set_error(error, 1);
        bad = 1;
      }
    }
    abort_sh = (pe != 0 || bad != 0 || num_tiles <= 0 || error[0] != 0) ? 1 : 0;
  }
  __syncthreads();
  if (abort_sh != 0) return;

  const int32_t prob_bits = hdr_sh[0];
  const uint32_t table_size = static_cast<uint32_t>(hdr_sh[1]);
  const uint32_t state_mask = static_cast<uint32_t>(hdr_sh[2]);
  const int32_t tile_vectors = hdr_sh[3];
  const uint32_t coset_freq0 = static_cast<uint32_t>(hdr_sh[4]);
  const int32_t fb_entries = hdr_sh[6];
  const bool guaranteed_i8 = (hdr_sh[8] != 0);

  uint8_t* sym_sh = reinterpret_cast<uint8_t*>(shmem_raw);
  const size_t sym_bytes = static_cast<size_t>(kNumStreams) * table_size;
  uint32_t* fb_sh = reinterpret_cast<uint32_t*>(sym_sh + sym_bytes);
  ep_stage_shlut(sym_lut, fb_lut, shmem_raw, sym_sh, fb_sh, table_size, fb_entries);

  const int32_t warp_in_block = threadIdx.x >> 5;
  const int32_t tile = static_cast<int32_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (tile >= num_tiles) return;

  const size_t warp_base = (sym_bytes + static_cast<size_t>(fb_entries) * 4u + 15u) & ~static_cast<size_t>(15u);
  uint8_t* wsmem = sym_sh + warp_base + static_cast<size_t>(warp_in_block) * kWarpSmemBytes;

  const int64_t num_vectors =
      static_cast<int64_t>(experts_per_slab) * kRowsPerExpert * kVpr;
  const int64_t dst_expert_base =
      static_cast<int64_t>(expert_offset) + static_cast<int64_t>(s) * experts_per_slab;
  int8_t* slab_b_buf =
      (boundary_buf != nullptr)
          ? (boundary_buf + static_cast<int64_t>(s) * bstride_rows * kCols)
          : nullptr;

  if (prob_bits == 11) {
    if (guaranteed_i8) {
      ep_decode_pack_tile<11, IS_DOWN, true>(
          payload, offsets, states, slab_scales, sym_sh, fb_sh, meta_sh,
          out_bank, out_scales, slab_b_buf, wsmem,
          11, 2048u, 2047u, coset_freq0,
          num_vectors, tile_vectors, tile, dst_expert_base, error);
    } else {
      ep_decode_pack_tile<11, IS_DOWN, false>(
          payload, offsets, states, slab_scales, sym_sh, fb_sh, meta_sh,
          out_bank, out_scales, slab_b_buf, wsmem,
          11, 2048u, 2047u, coset_freq0,
          num_vectors, tile_vectors, tile, dst_expert_base, error);
    }
  } else {
    if (guaranteed_i8) {
      ep_decode_pack_tile<0, IS_DOWN, true>(
          payload, offsets, states, slab_scales, sym_sh, fb_sh, meta_sh,
          out_bank, out_scales, slab_b_buf, wsmem,
          prob_bits, table_size, state_mask, coset_freq0,
          num_vectors, tile_vectors, tile, dst_expert_base, error);
    } else {
      ep_decode_pack_tile<0, IS_DOWN, false>(
          payload, offsets, states, slab_scales, sym_sh, fb_sh, meta_sh,
          out_bank, out_scales, slab_b_buf, wsmem,
          prob_bits, table_size, state_mask, coset_freq0,
          num_vectors, tile_vectors, tile, dst_expert_base, error);
    }
  }
}

template <bool IS_DOWN>
__device__ __forceinline__ void ep_pack_boundary_body(
    const int8_t* __restrict__ boundary_buf, int32_t bstride_rows,
    const float* sc0, int32_t nt0,
    const float* sc1, int32_t nt1,
    const float* sc2, int32_t nt2,
    const float* sc3, int32_t nt3,
    const uint8_t* __restrict__ batch_buf, int32_t slot_offset,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int32_t experts_per_slab, int32_t expert_offset,
    int32_t num_slabs, int32_t* __restrict__ error,
    uint8_t* wsmem_all) {
  constexpr int32_t kCols = IS_DOWN ? 2048 : 512;
  constexpr int32_t kVpr = IS_DOWN ? 256 : 64;
  constexpr int32_t kVprShift = IS_DOWN ? 8 : 6;
  constexpr int32_t kWarpSmemBytes = IS_DOWN ? 4096 : 1024;

  __shared__ int32_t tile_vectors_sh;
  __shared__ int32_t abort_sh;

  const int32_t s = static_cast<int32_t>(blockIdx.y);
  if (s < 0 || s >= num_slabs || s >= 4) return;

  const float* slab_scales = nullptr;
  int32_t num_tiles = 0;
  switch (s) {
    case 0: slab_scales = sc0; num_tiles = nt0; break;
    case 1: slab_scales = sc1; num_tiles = nt1; break;
    case 2: slab_scales = sc2; num_tiles = nt2; break;
    default: slab_scales = sc3; num_tiles = nt3; break;
  }

  const int32_t warps_per_block = blockDim.x >> 5;
  const int32_t num_brows = num_tiles - 1;
  if (num_brows <= 0 || static_cast<int32_t>(blockIdx.x) * warps_per_block >= num_brows) {
    return;
  }

  if (threadIdx.x == 0) {
    const uint8_t* slot_base =
        batch_buf + static_cast<int64_t>(slot_offset + s) * kBatchSlotBytes;
    const int32_t* plan_hdr = reinterpret_cast<const int32_t*>(slot_base + kBatchPlanOff);
    const int32_t tv = plan_hdr[3];
    const int32_t pe = plan_hdr[7];
    tile_vectors_sh = tv;
    abort_sh = (pe != 0 || tv < kVpr || (error != nullptr && error[0] != 0)) ? 1 : 0;
  }
  __syncthreads();
  if (abort_sh != 0) return;

  const int32_t warp_in_block = threadIdx.x >> 5;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (b >= num_brows) return;

  const int64_t cut = static_cast<int64_t>(b + 1) * tile_vectors_sh;
  if ((cut & (kVpr - 1)) == 0) return;

  const int64_t r = cut >> kVprShift;
  const int64_t dst_expert_base =
      static_cast<int64_t>(expert_offset) + static_cast<int64_t>(s) * experts_per_slab;
  const int8_t* src_row =
      boundary_buf + (static_cast<int64_t>(s) * bstride_rows + b) * kCols;
  uint8_t* wsmem = wsmem_all + static_cast<size_t>(warp_in_block) * kWarpSmemBytes;

  ep_h256_pack_i16_row<IS_DOWN>(
      src_row, slab_scales, out_bank, out_scales, wsmem, r, dst_expert_base);
}

}  // namespace

// -----------------------------------------------------------------------------
// Kernel 1 (Legacy): ep_build_lut
// Launch: grid (1,), block (544,) [17 warps] or (256,), dynamic shared = 0.
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_build_lut(
    const int64_t* __restrict__ layout,
    const int32_t* __restrict__ stream_meta,
    const uint16_t* __restrict__ freq_tables,
    int32_t* __restrict__ plan_hdr,
    uint8_t* __restrict__ sym_lut,
    uint32_t* __restrict__ fb_lut,
    uint64_t* __restrict__ wide_lut,
    int32_t freq_len,
    int32_t max_wide_entries) {
  if (blockIdx.x != 0) return;
  ep_build_lut_block<false>(
      layout, stream_meta, freq_tables, plan_hdr,
      sym_lut, fb_lut, wide_lut, freq_len, max_wide_entries, nullptr);
}

// -----------------------------------------------------------------------------
// Kernel 2 (Legacy): ep_decode_bf16
// Launch: grid cdiv(num_tiles, 8), block 256, dynamic shared <= 47104 bytes.
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_decode_bf16(
    const uint16_t* __restrict__ payload,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ states,
    const int32_t* __restrict__ stream_meta,
    const float* __restrict__ scales,
    const int32_t* __restrict__ plan_hdr,
    const uint8_t* __restrict__ sym_lut,
    const uint32_t* __restrict__ fb_lut,
    const uint64_t* __restrict__ wide_lut,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t cols,
    int32_t padded_cols,
    int64_t num_vectors,
    int32_t num_tiles,
    int32_t* __restrict__ error) {
  extern __shared__ uint4 shmem_raw[];
  ep_decode_body<false>(
      payload, offsets, states, stream_meta, scales, plan_hdr,
      sym_lut, fb_lut, wide_lut, out_bf16, nullptr, nullptr,
      cols, padded_cols, num_vectors, num_tiles, error, shmem_raw);
}

// -----------------------------------------------------------------------------
// Kernel 3 (Legacy): ep_decode_int8
// Launch: grid cdiv(num_tiles, 8), block 256, dynamic shared <= 47104 bytes.
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_decode_int8(
    const uint16_t* __restrict__ payload,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ states,
    const int32_t* __restrict__ stream_meta,
    const float* __restrict__ scales,
    const int32_t* __restrict__ plan_hdr,
    const uint8_t* __restrict__ sym_lut,
    const uint32_t* __restrict__ fb_lut,
    const uint64_t* __restrict__ wide_lut,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    int32_t cols,
    int32_t padded_cols,
    int64_t num_vectors,
    int32_t num_tiles,
    int32_t* __restrict__ error) {
  extern __shared__ uint4 shmem_raw[];
  ep_decode_body<true>(
      payload, offsets, states, stream_meta, scales, plan_hdr,
      sym_lut, fb_lut, wide_lut, nullptr, out_i8, out_scales,
      cols, padded_cols, num_vectors, num_tiles, error, shmem_raw);
}

// -----------------------------------------------------------------------------
// Kernel 4 (Legacy): ep_h256_pack_experts
// Launch: grid E * (down ? 1 : 8), block 256 (8 warps, 512 rows/block), dynamic shared = 0.
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_h256_pack_experts(
    const void* __restrict__ src,
    const float* __restrict__ in_scales,
    int32_t src_is_bf16,
    int8_t* __restrict__ out_bank,
    float* __restrict__ out_scales,
    int32_t E,
    int32_t down,
    int32_t expert_offset) {
  __shared__ __align__(16) float buf[8][512];

  const int32_t w = threadIdx.x >> 5;
  const int32_t warps_per_blk = blockDim.x >> 5;
  if (w >= 8) return;

  const bool is_down = (down != 0);
  const int32_t per = is_down ? 1 : 8;
  const int32_t R = is_down ? 512 : 4096;
  const int32_t e = static_cast<int32_t>(blockIdx.x) / per;
  if (e >= E) return;

  const int32_t blk = static_cast<int32_t>(blockIdx.x) % per;
  const int32_t row0 = blk * 512;
  const int64_t dst_expert = static_cast<int64_t>(expert_offset) + e;
  int8_t* expert_bank = out_bank + dst_expert * (is_down ? (512 * 2048) : (4096 * 512));

  for (int32_t row_in_blk = w; row_in_blk < 512; row_in_blk += warps_per_blk) {
    const int32_t r = row0 + row_in_blk;
    const int64_t src_row = static_cast<int64_t>(e) * R + r;
    const int64_t dst_scale_idx = dst_expert * R + r;
    if (is_down) {
      if (src_is_bf16 != 0) {
        ep_h256_pack_row<2048, true>(
            src, in_scales, expert_bank, out_scales, buf[w], src_row, dst_scale_idx, r);
      } else {
        ep_h256_pack_row<2048, false>(
            src, in_scales, expert_bank, out_scales, buf[w], src_row, dst_scale_idx, r);
      }
    } else {
      if (src_is_bf16 != 0) {
        ep_h256_pack_row<512, true>(
            src, in_scales, expert_bank, out_scales, buf[w], src_row, dst_scale_idx, r);
      } else {
        ep_h256_pack_row<512, false>(
            src, in_scales, expert_bank, out_scales, buf[w], src_row, dst_scale_idx, r);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Kernel 5: ep_build_lut_batch
// Launch: grid (num_slabs,), block (544,) [17 warps], dynamic shared = 0.
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_build_lut_batch(
    const int64_t* l0, const int32_t* m0, const uint16_t* f0, int32_t fl0,
    const int64_t* l1, const int32_t* m1, const uint16_t* f1, int32_t fl1,
    const int64_t* l2, const int32_t* m2, const uint16_t* f2, int32_t fl2,
    const int64_t* l3, const int32_t* m3, const uint16_t* f3, int32_t fl3,
    const int64_t* l4, const int32_t* m4, const uint16_t* f4, int32_t fl4,
    const int64_t* l5, const int32_t* m5, const uint16_t* f5, int32_t fl5,
    const int64_t* l6, const int32_t* m6, const uint16_t* f6, int32_t fl6,
    const int64_t* l7, const int32_t* m7, const uint16_t* f7, int32_t fl7,
    uint8_t* __restrict__ batch_buf,
    int32_t num_slabs,
    int32_t* __restrict__ error) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  if (s == 0 && threadIdx.x == 0 && error != nullptr) {
    error[0] = 0;
  }
  if (s < 0 || s >= num_slabs || s >= 8) return;

  const int64_t* layout = nullptr;
  const int32_t* stream_meta = nullptr;
  const uint16_t* freq_tables = nullptr;
  int32_t freq_len = 0;
  switch (s) {
    case 0: layout = l0; stream_meta = m0; freq_tables = f0; freq_len = fl0; break;
    case 1: layout = l1; stream_meta = m1; freq_tables = f1; freq_len = fl1; break;
    case 2: layout = l2; stream_meta = m2; freq_tables = f2; freq_len = fl2; break;
    case 3: layout = l3; stream_meta = m3; freq_tables = f3; freq_len = fl3; break;
    case 4: layout = l4; stream_meta = m4; freq_tables = f4; freq_len = fl4; break;
    case 5: layout = l5; stream_meta = m5; freq_tables = f5; freq_len = fl5; break;
    case 6: layout = l6; stream_meta = m6; freq_tables = f6; freq_len = fl6; break;
    default: layout = l7; stream_meta = m7; freq_tables = f7; freq_len = fl7; break;
  }

  uint8_t* slot_base = batch_buf + static_cast<int64_t>(s) * kBatchSlotBytes;
  int32_t* plan_hdr = reinterpret_cast<int32_t*>(slot_base + kBatchPlanOff);
  uint8_t* sym_lut = slot_base + kBatchSymOff;
  uint32_t* fb_lut = reinterpret_cast<uint32_t*>(slot_base + kBatchFbOff);

  ep_build_lut_block<true>(
      layout, stream_meta, freq_tables, plan_hdr,
      sym_lut, fb_lut, nullptr, freq_len, 0, error);
}

// -----------------------------------------------------------------------------
// Kernel 6: ep_decode_int8_batch
// Launch: grid (cdiv(max_num_tiles, 8), num_slabs), block (256,), dynamic shared = 47104 bytes.
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_decode_int8_batch(
    const uint16_t* p0, const uint32_t* o0, const uint32_t* st0, const int32_t* m0, int32_t nt0,
    const uint16_t* p1, const uint32_t* o1, const uint32_t* st1, const int32_t* m1, int32_t nt1,
    const uint16_t* p2, const uint32_t* o2, const uint32_t* st2, const int32_t* m2, int32_t nt2,
    const uint16_t* p3, const uint32_t* o3, const uint32_t* st3, const int32_t* m3, int32_t nt3,
    const uint8_t* __restrict__ batch_buf, int32_t slot_offset,
    int8_t* __restrict__ out_i8,
    int32_t cols, int32_t padded_cols, int64_t num_vectors,
    int32_t num_slabs, int32_t* __restrict__ error) {
  extern __shared__ uint4 shmem_raw[];
  __shared__ int32_t hdr_sh[9];
  __shared__ int32_t meta_sh[34];
  __shared__ int32_t abort_sh;

  const int32_t s = static_cast<int32_t>(blockIdx.y);
  if (s < 0 || s >= num_slabs || s >= 4) return;

  const uint16_t* payload = nullptr;
  const uint32_t* offsets = nullptr;
  const uint32_t* states = nullptr;
  const int32_t* stream_meta = nullptr;
  int32_t num_tiles = 0;
  switch (s) {
    case 0: payload = p0; offsets = o0; states = st0; stream_meta = m0; num_tiles = nt0; break;
    case 1: payload = p1; offsets = o1; states = st1; stream_meta = m1; num_tiles = nt1; break;
    case 2: payload = p2; offsets = o2; states = st2; stream_meta = m2; num_tiles = nt2; break;
    default: payload = p3; offsets = o3; states = st3; stream_meta = m3; num_tiles = nt3; break;
  }

  const int32_t warps_per_block = blockDim.x >> 5;
  if (blockIdx.x > 0 && static_cast<int32_t>(blockIdx.x) * warps_per_block >= num_tiles) {
    return;
  }

  const uint8_t* slot_base =
      batch_buf + static_cast<int64_t>(slot_offset + s) * kBatchSlotBytes;
  const int32_t* plan_hdr = reinterpret_cast<const int32_t*>(slot_base + kBatchPlanOff);
  const uint8_t* sym_lut = slot_base + kBatchSymOff;
  const uint32_t* fb_lut = reinterpret_cast<const uint32_t*>(slot_base + kBatchFbOff);

  if (threadIdx.x < 9) {
    hdr_sh[threadIdx.x] = plan_hdr[threadIdx.x];
  }
  if (threadIdx.x < kNumStreams) {
    meta_sh[threadIdx.x] = stream_meta[threadIdx.x * kMetaStride + kMetaFreqOff];
    meta_sh[threadIdx.x + kNumStreams] =
        stream_meta[threadIdx.x * kMetaStride + kMetaSymMin];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const int32_t pe = hdr_sh[7];
    if (pe != 0) {
      set_error(error, pe);
    }
    int32_t bad = 0;
    if (pe == 0) {
      if (hdr_sh[5] == 0) {
        set_error(error, 5);
        bad = 1;
      } else if (cols <= 0 || padded_cols <= 0 || (padded_cols & 7) != 0 ||
                 cols > padded_cols || num_vectors <= 0 ||
                 (num_vectors % (padded_cols >> 3)) != 0 ||
                 hdr_sh[0] < 9 || hdr_sh[0] > 11 || hdr_sh[3] <= 0) {
        set_error(error, 1);
        bad = 1;
      }
    }
    abort_sh = (pe != 0 || bad != 0 || num_tiles <= 0 || error[0] != 0) ? 1 : 0;
  }
  __syncthreads();
  if (abort_sh != 0) return;

  const int32_t prob_bits = hdr_sh[0];
  const uint32_t table_size = static_cast<uint32_t>(hdr_sh[1]);
  const uint32_t state_mask = static_cast<uint32_t>(hdr_sh[2]);
  const int32_t tile_vectors = hdr_sh[3];
  const uint32_t coset_freq0 = static_cast<uint32_t>(hdr_sh[4]);
  const int32_t fb_entries = hdr_sh[6];
  const bool guaranteed_i8 = (hdr_sh[8] != 0);
  const int32_t vecs_per_row = padded_cols >> 3;

  uint8_t* sym_sh = reinterpret_cast<uint8_t*>(shmem_raw);
  uint32_t* fb_sh = reinterpret_cast<uint32_t*>(
      sym_sh + static_cast<size_t>(kNumStreams) * table_size);
  ep_stage_shlut(sym_lut, fb_lut, shmem_raw, sym_sh, fb_sh, table_size, fb_entries);

  const int32_t warp_in_block = threadIdx.x >> 5;
  const int32_t tile = static_cast<int32_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (tile >= num_tiles) return;

  const int64_t rows = num_vectors / vecs_per_row;
  int8_t* slab_out_i8 = out_i8 + static_cast<int64_t>(s) * rows * cols;
  const bool fast_full =
      (cols == padded_cols) && ((reinterpret_cast<uintptr_t>(slab_out_i8) & 7u) == 0u);

  if (prob_bits == 11) {
    if (fast_full && guaranteed_i8) {
      ep_decode_tile<11, true, 1, true>(
          payload, offsets, states, nullptr, sym_sh, fb_sh, nullptr, meta_sh,
          nullptr, slab_out_i8, 11, 2048u, 2047u, coset_freq0,
          cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
    } else if (fast_full) {
      ep_decode_tile<11, true, 1, false>(
          payload, offsets, states, nullptr, sym_sh, fb_sh, nullptr, meta_sh,
          nullptr, slab_out_i8, 11, 2048u, 2047u, coset_freq0,
          cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
    } else {
      ep_decode_tile<11, true, 0, false>(
          payload, offsets, states, nullptr, sym_sh, fb_sh, nullptr, meta_sh,
          nullptr, slab_out_i8, 11, 2048u, 2047u, coset_freq0,
          cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
    }
  } else {
    if (fast_full && guaranteed_i8) {
      ep_decode_tile<0, true, 1, true>(
          payload, offsets, states, nullptr, sym_sh, fb_sh, nullptr, meta_sh,
          nullptr, slab_out_i8, prob_bits, table_size, state_mask, coset_freq0,
          cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
    } else {
      ep_decode_tile<0, true, 0, false>(
          payload, offsets, states, nullptr, sym_sh, fb_sh, nullptr, meta_sh,
          nullptr, slab_out_i8, prob_bits, table_size, state_mask, coset_freq0,
          cols, padded_cols, vecs_per_row, num_vectors, tile_vectors, tile, error);
    }
  }
}

// -----------------------------------------------------------------------------
// Kernel 7: ep_h256_pack_gate_i8
// Launch: grid (E * 8,), block (256,) [8 warps, 512 rows/block, 16 KB static smem].
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_h256_pack_gate_i8(
    const int8_t* __restrict__ src,
    const float* __restrict__ s0, const float* __restrict__ s1,
    const float* __restrict__ s2, const float* __restrict__ s3,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int32_t E, int32_t expert_offset, float scale_mul) {
  __shared__ __align__(16) float buf[8][512];

  const int32_t w = threadIdx.x >> 5;
  const int32_t warps_per_blk = blockDim.x >> 5;
  if (w >= 8) return;

  const int32_t e = static_cast<int32_t>(blockIdx.x) >> 3;
  if (e >= E) return;

  const int32_t blk = static_cast<int32_t>(blockIdx.x) & 7;
  const int32_t row0 = blk * 512;
  const int64_t dst_expert = static_cast<int64_t>(expert_offset) + e;
  int8_t* expert_bank = out_bank + dst_expert * (4096 * 512);

  int64_t scale_row_base = 0;
  const float* slab_scales = select_slab_scales(e, s0, s1, s2, s3, 4096, scale_row_base);

  for (int32_t row_in_blk = w; row_in_blk < 512; row_in_blk += warps_per_blk) {
    const int32_t r = row0 + row_in_blk;
    const int64_t src_row = static_cast<int64_t>(e) * 4096 + r;
    const int64_t dst_scale_idx = dst_expert * 4096 + r;
    ep_h256_pack_gate_row<false>(
        src, slab_scales, scale_mul, expert_bank, out_scales, buf[w],
        src_row, scale_row_base + r, dst_scale_idx, r);
  }
}

// -----------------------------------------------------------------------------
// Kernel 8: ep_h256_pack_down_i8
// Launch: grid (E * 4,), block (128,) [4 warps, 128 rows/block, 34 KB static smem].
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_h256_pack_down_i8(
    const int8_t* __restrict__ src,
    const float* __restrict__ s0, const float* __restrict__ s1,
    const float* __restrict__ s2, const float* __restrict__ s3,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int32_t E, int32_t expert_offset, float scale_mul) {
  __shared__ __align__(16) float rot[4][2048];
  __shared__ __align__(16) int8_t qbuf[4][512];

  const int32_t w = threadIdx.x >> 5;
  const int32_t warps_per_blk = blockDim.x >> 5;
  if (w >= 4) return;

  const int32_t e = static_cast<int32_t>(blockIdx.x) >> 2;
  if (e >= E) return;

  const int32_t blk = static_cast<int32_t>(blockIdx.x) & 3;
  const int32_t row0 = blk * 128;
  const int64_t dst_expert = static_cast<int64_t>(expert_offset) + e;
  int8_t* expert_bank = out_bank + dst_expert * (512 * 2048);

  int64_t scale_row_base = 0;
  const float* slab_scales = select_slab_scales(e, s0, s1, s2, s3, 512, scale_row_base);

  for (int32_t row_in_blk = w; row_in_blk < 128; row_in_blk += warps_per_blk) {
    const int32_t r = row0 + row_in_blk;
    const int64_t src_row = static_cast<int64_t>(e) * 512 + r;
    const int64_t dst_scale_idx = dst_expert * 512 + r;
    ep_h256_pack_down_row<false>(
        src, slab_scales, scale_mul, expert_bank, out_scales, rot[w], qbuf[w],
        src_row, scale_row_base + r, dst_scale_idx, r);
  }
}

// -----------------------------------------------------------------------------
// Kernel 9: ep_h256_pack_gate_bf16
// Launch: grid (E * 8,), block (256,) [8 warps, 512 rows/block, 16 KB static smem].
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_h256_pack_gate_bf16(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int32_t E, int32_t expert_offset) {
  __shared__ __align__(16) float buf[8][512];

  const int32_t w = threadIdx.x >> 5;
  const int32_t warps_per_blk = blockDim.x >> 5;
  if (w >= 8) return;

  const int32_t e = static_cast<int32_t>(blockIdx.x) >> 3;
  if (e >= E) return;

  const int32_t blk = static_cast<int32_t>(blockIdx.x) & 7;
  const int32_t row0 = blk * 512;
  const int64_t dst_expert = static_cast<int64_t>(expert_offset) + e;
  int8_t* expert_bank = out_bank + dst_expert * (4096 * 512);

  for (int32_t row_in_blk = w; row_in_blk < 512; row_in_blk += warps_per_blk) {
    const int32_t r = row0 + row_in_blk;
    const int64_t src_row = static_cast<int64_t>(e) * 4096 + r;
    const int64_t dst_scale_idx = dst_expert * 4096 + r;
    ep_h256_pack_gate_row<true>(
        src, nullptr, 1.0f, expert_bank, out_scales, buf[w],
        src_row, 0, dst_scale_idx, r);
  }
}

// -----------------------------------------------------------------------------
// Kernel 10: ep_h256_pack_down_bf16
// Launch: grid (E * 4,), block (128,) [4 warps, 128 rows/block, 34 KB static smem].
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_h256_pack_down_bf16(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int32_t E, int32_t expert_offset) {
  __shared__ __align__(16) float rot[4][2048];
  __shared__ __align__(16) int8_t qbuf[4][512];

  const int32_t w = threadIdx.x >> 5;
  const int32_t warps_per_blk = blockDim.x >> 5;
  if (w >= 4) return;

  const int32_t e = static_cast<int32_t>(blockIdx.x) >> 2;
  if (e >= E) return;

  const int32_t blk = static_cast<int32_t>(blockIdx.x) & 3;
  const int32_t row0 = blk * 128;
  const int64_t dst_expert = static_cast<int64_t>(expert_offset) + e;
  int8_t* expert_bank = out_bank + dst_expert * (512 * 2048);

  for (int32_t row_in_blk = w; row_in_blk < 128; row_in_blk += warps_per_blk) {
    const int32_t r = row0 + row_in_blk;
    const int64_t src_row = static_cast<int64_t>(e) * 512 + r;
    const int64_t dst_scale_idx = dst_expert * 512 + r;
    ep_h256_pack_down_row<true>(
        src, nullptr, 1.0f, expert_bank, out_scales, rot[w], qbuf[w],
        src_row, 0, dst_scale_idx, r);
  }
}

// -----------------------------------------------------------------------------
// Kernel 11: ep_decode_pack_gate_fused
// Launch: grid (cdiv(max_num_tiles, 8), num_slabs), block (256,),
//         dynamic shared = aligned16(17*table_size + max_freq_len*4) + 8*1024 (<= 55,296 B).
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_decode_pack_gate_fused(
    const uint16_t* p0, const uint32_t* o0, const uint32_t* st0, const int32_t* m0, const float* sc0, int32_t nt0,
    const uint16_t* p1, const uint32_t* o1, const uint32_t* st1, const int32_t* m1, const float* sc1, int32_t nt1,
    const uint16_t* p2, const uint32_t* o2, const uint32_t* st2, const int32_t* m2, const float* sc2, int32_t nt2,
    const uint16_t* p3, const uint32_t* o3, const uint32_t* st3, const int32_t* m3, const float* sc3, int32_t nt3,
    const uint8_t* __restrict__ batch_buf, int32_t slot_offset,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int8_t* __restrict__ boundary_buf, int32_t bstride_rows,
    int32_t experts_per_slab, int32_t expert_offset,
    int32_t num_slabs, int32_t* __restrict__ error) {
  extern __shared__ uint4 shmem_raw[];
  ep_decode_pack_fused_body<false>(
      p0, o0, st0, m0, sc0, nt0,
      p1, o1, st1, m1, sc1, nt1,
      p2, o2, st2, m2, sc2, nt2,
      p3, o3, st3, m3, sc3, nt3,
      batch_buf, slot_offset, out_bank, out_scales,
      boundary_buf, bstride_rows, experts_per_slab, expert_offset,
      num_slabs, error, shmem_raw);
}

// -----------------------------------------------------------------------------
// Kernel 12: ep_decode_pack_down_fused
// Launch: grid (cdiv(max_num_tiles, 8), num_slabs), block (256,),
//         dynamic shared = aligned16(17*table_size + max_freq_len*4) + 8*4096 (<= 79,872 B).
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_decode_pack_down_fused(
    const uint16_t* p0, const uint32_t* o0, const uint32_t* st0, const int32_t* m0, const float* sc0, int32_t nt0,
    const uint16_t* p1, const uint32_t* o1, const uint32_t* st1, const int32_t* m1, const float* sc1, int32_t nt1,
    const uint16_t* p2, const uint32_t* o2, const uint32_t* st2, const int32_t* m2, const float* sc2, int32_t nt2,
    const uint16_t* p3, const uint32_t* o3, const uint32_t* st3, const int32_t* m3, const float* sc3, int32_t nt3,
    const uint8_t* __restrict__ batch_buf, int32_t slot_offset,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int8_t* __restrict__ boundary_buf, int32_t bstride_rows,
    int32_t experts_per_slab, int32_t expert_offset,
    int32_t num_slabs, int32_t* __restrict__ error) {
  extern __shared__ uint4 shmem_raw[];
  ep_decode_pack_fused_body<true>(
      p0, o0, st0, m0, sc0, nt0,
      p1, o1, st1, m1, sc1, nt1,
      p2, o2, st2, m2, sc2, nt2,
      p3, o3, st3, m3, sc3, nt3,
      batch_buf, slot_offset, out_bank, out_scales,
      boundary_buf, bstride_rows, experts_per_slab, expert_offset,
      num_slabs, error, shmem_raw);
}

// -----------------------------------------------------------------------------
// Kernel 13: ep_pack_boundary_gate
// Launch: grid (cdiv(max_brows, 8), num_slabs), block (256,), 8 KB static smem.
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_pack_boundary_gate(
    const int8_t* __restrict__ boundary_buf, int32_t bstride_rows,
    const float* sc0, int32_t nt0,
    const float* sc1, int32_t nt1,
    const float* sc2, int32_t nt2,
    const float* sc3, int32_t nt3,
    const uint8_t* __restrict__ batch_buf, int32_t slot_offset,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int32_t experts_per_slab, int32_t expert_offset,
    int32_t num_slabs, int32_t* __restrict__ error) {
  __shared__ __align__(16) uint8_t wsmem_all[8 * 1024];
  ep_pack_boundary_body<false>(
      boundary_buf, bstride_rows,
      sc0, nt0, sc1, nt1, sc2, nt2, sc3, nt3,
      batch_buf, slot_offset, out_bank, out_scales,
      experts_per_slab, expert_offset, num_slabs, error, wsmem_all);
}

// -----------------------------------------------------------------------------
// Kernel 14: ep_pack_boundary_down
// Launch: grid (cdiv(max_brows, 8), num_slabs), block (256,), 32 KB static smem.
// -----------------------------------------------------------------------------
extern "C" __global__ void ep_pack_boundary_down(
    const int8_t* __restrict__ boundary_buf, int32_t bstride_rows,
    const float* sc0, int32_t nt0,
    const float* sc1, int32_t nt1,
    const float* sc2, int32_t nt2,
    const float* sc3, int32_t nt3,
    const uint8_t* __restrict__ batch_buf, int32_t slot_offset,
    int8_t* __restrict__ out_bank, float* __restrict__ out_scales,
    int32_t experts_per_slab, int32_t expert_offset,
    int32_t num_slabs, int32_t* __restrict__ error) {
  __shared__ __align__(16) uint8_t wsmem_all[8 * 4096];
  ep_pack_boundary_body<true>(
      boundary_buf, bstride_rows,
      sc0, nt0, sc1, nt1, sc2, nt2, sc3, nt3,
      batch_buf, slot_offset, out_bank, out_scales,
      experts_per_slab, expert_offset, num_slabs, error, wsmem_all);
}
