// qwen36_moe_grouped_sm120.cu - Blackwell sm_120 Pre-Hadamarded Dense EXL3 + Grouped Split-K MoE MMA Kernels
// Covers:
//  1. Pre-Hadamarded Dense EXL3 (bits=4, 5, 6, mul1 cb=2): M_TILE=128, M_TILE=64 (2-CTA/SM), M<=16 Split-K
//  2. Grouped Split-K MoE MMA (bits=3, 4, mul1 cb=2): 256 experts, up to 1024 routed slots (M<=128 x top8)!

#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#define CEIL_DIVIDE(x, y) (((x) + (y) - 1) / (y))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#include "exllamav3_ext/util.cuh"
#include "exllamav3_ext/ptx.cuh"
#include "exllamav3_ext/quant/exl3_dq.cuh"
#include "exllamav3_ext/quant/exl3_devctx.cuh"
#include "exllamav3_ext/quant/hadamard_inner.cuh"
#include "qwen4_moe_grouped_splitk.cuh"

// ----------------------------------------------------------------------------
// 1. 1-Pass Pre-Hadamard: A_had[m, kc*128..+127] = H_128(A * suh)
// ----------------------------------------------------------------------------
extern "C" __global__ void q36_had128_suh_f16(
    const half* __restrict__ A,
    const half* __restrict__ suh,
    half*       __restrict__ A_had,
    int M, int K)
{
  const int kc = blockIdx.x;
  const int r0 = blockIdx.y * 2;
  const int lane_id = threadIdx.x;
  const int sub = lane_id >> 4;
  const int col_i4 = lane_id & 15;
  const int r = r0 + sub;
  const bool valid = (r < M);

  const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane_id);
  const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane_id);
  const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
  constexpr float MMA_SCALE = 0.088388347648f * 4.0f;

  uint4 raw = valid
      ? __ldg(&reinterpret_cast<const uint4*>(A + (size_t)r * K + kc * 128)[col_i4])
      : make_uint4(0u, 0u, 0u, 0u);
  raw = had_mul_u4_h2(raw, suh_v);
  uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
  if (valid) {
    reinterpret_cast<uint4*>(A_had + (size_t)r * K + kc * 128)[col_i4] = res;
  }
}

// 1b. Multi-Matrix 1-Pass Pre-Hadamard (up to 3 matrices sharing input A via blockIdx.z in 0..2!)
//     Grid: (K / 128, (M + 1) / 2, n_mats), Block: (32, 1, 1)
extern "C" __global__ void q36_had128_suh_multi_f16(
    const half* __restrict__ A,
    const half* __restrict__ suh0, half* __restrict__ A_had0,
    const half* __restrict__ suh1, half* __restrict__ A_had1,
    const half* __restrict__ suh2, half* __restrict__ A_had2,
    int M, int K)
{
  const int kc = blockIdx.x;
  const int r0 = blockIdx.y * 2;
  const int mi = blockIdx.z;
  const half* suh = (mi == 0) ? suh0 : ((mi == 1) ? suh1 : suh2);
  half* A_had     = (mi == 0) ? A_had0 : ((mi == 1) ? A_had1 : A_had2);
  const int lane_id = threadIdx.x;
  const int sub = lane_id >> 4;
  const int col_i4 = lane_id & 15;
  const int r = r0 + sub;
  const bool valid = (r < M);

  const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane_id);
  const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane_id);
  const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
  constexpr float MMA_SCALE = 0.088388347648f * 4.0f;

  uint4 raw = valid
      ? __ldg(&reinterpret_cast<const uint4*>(A + (size_t)r * K + kc * 128)[col_i4])
      : make_uint4(0u, 0u, 0u, 0u);
  raw = had_mul_u4_h2(raw, suh_v);
  uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
  if (valid) {
    reinterpret_cast<uint4*>(A_had + (size_t)r * K + kc * 128)[col_i4] = res;
  }
}

// ----------------------------------------------------------------------------
// 2. Pack up to 1024 routed slots (M <= 128 x top8) across 256 experts into <= 384 groups of <= 16 tokens!
// ----------------------------------------------------------------------------
extern "C" __global__ void q36_moe_group_slots_256(
    const int32_t* __restrict__ topk_ids,
    int32_t*       __restrict__ grp_meta,
    int n_slots)
{
  __shared__ int32_t sh_ids[1024];
  __shared__ int32_t sh_cnt[256];
  __shared__ int32_t sh_off[256];
  const int tid = threadIdx.x; // 0..255
  for (int i = tid; i < n_slots; i += 256) sh_ids[i] = topk_ids[i];
  sh_cnt[tid] = 0;
  __syncthreads();

  int cnt = 0;
  for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == tid) cnt++;
  sh_cnt[tid] = cnt;
  __syncthreads();

  if (tid == 0) {
    int u = 0, off = 0;
    for (int ex = 0; ex < 256; ++ex) {
      int c = sh_cnt[ex];
      sh_off[ex] = off;
      if (c > 0) {
        int rem = c, cur_off = off;
        while (rem > 0) {
          int take = (rem > 16) ? 16 : rem;
          grp_meta[1 + u] = ex;
          grp_meta[1 + QW4_MAX_GRPS + u] = cur_off;
          grp_meta[1 + 2 * QW4_MAX_GRPS + u] = take;
          cur_off += take;
          rem -= take;
          u++;
        }
        off += c;
      }
    }
    grp_meta[0] = u;
  }
  __syncthreads();

  if (cnt > 0) {
    int p = sh_off[tid];
    int32_t* perm = grp_meta + (1 + 3 * QW4_MAX_GRPS);
    for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == tid) perm[p++] = i;
  }
}

// ----------------------------------------------------------------------------
// 3. Pre-Hadamarded M_TILE=128 Prefill Kernel (SH_STAGES=3 for A & B, 16 MMAs/dequant!)
// ----------------------------------------------------------------------------
template <int bits, bool half_k, bool c_fp32, int cb>
__global__ __launch_bounds__(256, 1)
void q36_dense_prehad_m128_kernel(
    const half*     __restrict__ A_had,
    const uint16_t* __restrict__ B,
    void*           __restrict__ C_base,
    const int size_m_total,
    const int size_k,
    const int size_n,
    const half*     __restrict__ svh)
{
  constexpr int KSTEP        = 4;
  constexpr int SH_STAGES    = 3;
  constexpr int THREADS      = 256;
  constexpr int WARPS        = 8;
  constexpr int TILEBLOCKS_N = 8;
  constexpr int TILE_U16     = 16 * bits + (half_k ? 8 : 0);
  constexpr int TILE_INT4    = TILE_U16 / 8;
  constexpr int ROW_INT4     = TILEBLOCKS_N * TILE_INT4;
  constexpr int STAGE_INT4   = KSTEP * ROW_INT4;
  constexpr int LOAD_B_ITERS = CEIL_DIVIDE(STAGE_INT4, THREADS);
  constexpr int STAGE_A_I4   = 128 * 8;
  constexpr int SH_A_BYTES   = SH_STAGES * STAGE_A_I4 * 16;

  const int ntiles_m = (size_m_total + 127) >> 7;
  const int g_tile = blockIdx.x;
  const int tile_n = g_tile / ntiles_m;
  const int tile_m = g_tile % ntiles_m;
  const int m0 = tile_m * 128;
  const int size_m = min(128, size_m_total - m0);
  if (size_m <= 0) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
  constexpr bool USE_H_ACC = true;
#else
  constexpr bool USE_H_ACC = false;
#endif

  extern __shared__ uint8_t smem_raw[];
  int4* sh_a_base = reinterpret_cast<int4*>(smem_raw);
  int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
  const int nsteps = size_k >> 6;
  const int blocks_n_full = size_n >> 4;
  const size_t gl_b_stride_k_i4 = (size_t)blocks_n_full * TILE_INT4;
  const int4* gl_b_base = reinterpret_cast<const int4*>(B) + (size_t)(tile_n * TILEBLOCKS_N) * TILE_INT4;
  const size_t gl_a_stride_i4 = (size_t)(size_k >> 3);
  const int4* gl_a_base = reinterpret_cast<const int4*>(A_had) + (size_t)m0 * gl_a_stride_i4;

  int load_b_gl[LOAD_B_ITERS];
  #pragma unroll
  for (int i = 0; i < LOAD_B_ITERS; ++i) {
    int idx = i * THREADS + tid;
    load_b_gl[i] = (int)((size_t)(idx / ROW_INT4) * gl_b_stride_k_i4 + (idx % ROW_INT4));
  }
  const int a_c4 = tid & 7;
  const int a_r_base = tid >> 3;

  auto load_ab_stage = [&](int step_idx, int slot) {
    if (step_idx < nsteps) {
      const int4* src_a = gl_a_base + (size_t)(step_idx * 8);
      int4* dst_a = sh_a_base + slot * STAGE_A_I4;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        int r = a_r_base + i * 32;
        if (r < size_m) {
          cp_async(dst_a + r * 8 + (a_c4 ^ (r & 7)), src_a + (size_t)r * gl_a_stride_i4 + a_c4);
        }
      }
      const int4* src_b = gl_b_base + (size_t)(step_idx * KSTEP) * gl_b_stride_k_i4;
      int4* dst_b = sh_b_base + slot * STAGE_INT4;
      #pragma unroll
      for (int i = 0; i < LOAD_B_ITERS; ++i) {
        int idx = i * THREADS + tid;
        if constexpr (STAGE_INT4 % THREADS == 0) cp_async(dst_b + idx, src_b + load_b_gl[i]);
        else if (idx < STAGE_INT4) cp_async(dst_b + idx, src_b + load_b_gl[i]);
      }
    }
    cp_async_fence();
  };

  FragC frag_c[8][2];
  #pragma unroll
  for (int mi = 0; mi < 8; ++mi) { frag_c[mi][0] = {}; frag_c[mi][1] = {}; }
  FragC_h frag_c_h[USE_H_ACC ? 8 : 1][2];
  if constexpr (USE_H_ACC) {
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) { frag_c_h[mi][0] = {}; frag_c_h[mi][1] = {}; }
  }
  auto fold_h = [&]() {
    if constexpr (USE_H_ACC) {
      #pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
          float2 f0 = __half22float2(frag_c_h[mi][n][0]);
          float2 f1 = __half22float2(frag_c_h[mi][n][1]);
          frag_c[mi][n][0] += f0.x; frag_c[mi][n][1] += f0.y;
          frag_c[mi][n][2] += f1.x; frag_c[mi][n][3] += f1.y;
          frag_c_h[mi][n] = {};
        }
      }
    }
  };

  const DqLaneMeta<bits, half_k> dq_meta(lane_id);
  const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
  const int ld_c_bit = lane_id >> 4, ld_sw = ld_r & 7;

  load_ab_stage(0, 0);
  load_ab_stage(1, 1);
  int cur_slot = 0, nxt_slot = 2;

  for (int step = 0; step < nsteps; ++step) {
    cp_async_wait<1>();
    __syncthreads();
    load_ab_stage(step + 2, nxt_slot);

    const int4* sh_a_i4 = sh_a_base + cur_slot * STAGE_A_I4;
    const uint16_t* sh_b_u16 = reinterpret_cast<const uint16_t*>(sh_b_base + cur_slot * STAGE_INT4);
    #pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      int col_i4 = (ks << 1) | ld_c_bit;
      const uint32_t* shb = reinterpret_cast<const uint32_t*>(sh_b_u16 + (ks * TILEBLOCKS_N + warp_id) * TILE_U16);
      FragB fb0, fb1;
      dq_dispatch_pre<bits, cb, half_k>(shb, dq_meta, fb0, fb1);
      FragA fa_cur, fa_nxt;
      if (size_m > 0) ldsm4(fa_cur, sh_a_i4 + ld_r * 8 + (col_i4 ^ ld_sw));
      #pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        if (mi * 16 >= size_m) break;
        if ((mi + 1) < 8 && (mi + 1) * 16 < size_m) {
          ldsm4(fa_nxt, sh_a_i4 + ((mi + 1) * 16 + ld_r) * 8 + (col_i4 ^ ld_sw));
        }
        if constexpr (USE_H_ACC) {
          ptx_mma_m16n8k16(fa_cur, fb0, frag_c_h[mi][0]);
          ptx_mma_m16n8k16(fa_cur, fb1, frag_c_h[mi][1]);
        } else {
          ptx_mma_m16n8k16(fa_cur, fb0, frag_c[mi][0]);
          ptx_mma_m16n8k16(fa_cur, fb1, frag_c[mi][1]);
        }
        fa_cur = fa_nxt;
      }
    }
    if ((step & 3) == 3 || step == nsteps - 1) fold_h();
    if (++cur_slot == SH_STAGES) cur_slot = 0;
    if (++nxt_slot == SH_STAGES) nxt_slot = 0;
  }
  cp_async_wait<0>();
  __syncthreads();

  float* sh_c = reinterpret_cast<float*>(smem_raw);
  const int r0 = lane_id >> 2, r1 = r0 + 8, c = (lane_id & 3) * 2;
  const int col_base = tile_n * 128;
  const half* post_scale_c = svh + col_base;
  for (int mi = 0; mi < 8; ++mi) {
    const int sub_m = min(16, size_m - mi * 16);
    if (sub_m <= 0) break;
    if (mi > 0) __syncthreads();
    if (r0 < sub_m) {
      float* dst = sh_c + r0 * 128 + warp_id * 16 + c;
      *reinterpret_cast<float2*>(dst)     = make_float2(frag_c[mi][0][0], frag_c[mi][0][1]);
      *reinterpret_cast<float2*>(dst + 8) = make_float2(frag_c[mi][1][0], frag_c[mi][1][1]);
    }
    if (r1 < sub_m) {
      float* dst = sh_c + r1 * 128 + warp_id * 16 + c;
      *reinterpret_cast<float2*>(dst)     = make_float2(frag_c[mi][0][2], frag_c[mi][0][3]);
      *reinterpret_cast<float2*>(dst + 8) = make_float2(frag_c[mi][1][2], frag_c[mi][1][3]);
    }
    __syncthreads();
    for (int row = warp_id; row < sub_m; row += WARPS) {
      const float* had_in = sh_c + row * 128;
      if constexpr (c_fp32) {
        float* had_out = reinterpret_cast<float*>(C_base) + (size_t)(m0 + mi * 16 + row) * size_n + col_base;
        had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
      } else {
        half* had_out = reinterpret_cast<half*>(C_base) + (size_t)(m0 + mi * 16 + row) * size_n + col_base;
        had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 4. Pre-Hadamarded M_TILE=64 2-CTA/SM High-Occupancy Prefill Kernel
// ----------------------------------------------------------------------------
template <int bits, bool half_k, bool c_fp32, int cb>
__global__ __launch_bounds__(256, 2)
void q36_dense_prehad_m64_2cta_kernel(
    const half*     __restrict__ A_had,
    const uint16_t* __restrict__ B,
    void*           __restrict__ C_base,
    const int size_m_total,
    const int size_k,
    const int size_n,
    const half*     __restrict__ svh)
{
  constexpr int KSTEP        = 4;
  constexpr int SH_STAGES    = 3;
  constexpr int THREADS      = 256;
  constexpr int WARPS        = 8;
  constexpr int TILEBLOCKS_N = 8;
  constexpr int TILE_U16     = 16 * bits + (half_k ? 8 : 0);
  constexpr int TILE_INT4    = TILE_U16 / 8;
  constexpr int ROW_INT4     = TILEBLOCKS_N * TILE_INT4;
  constexpr int STAGE_INT4   = KSTEP * ROW_INT4;
  constexpr int LOAD_B_ITERS = CEIL_DIVIDE(STAGE_INT4, THREADS);
  constexpr int STAGE_A_I4   = 64 * 8;
  constexpr int SH_A_BYTES   = SH_STAGES * STAGE_A_I4 * 16;

  const int ntiles_m = (size_m_total + 63) >> 6;
  const int g_tile = blockIdx.x;
  const int tile_n = g_tile / ntiles_m;
  const int tile_m = g_tile % ntiles_m;
  const int m0 = tile_m * 64;
  const int size_m = min(64, size_m_total - m0);
  if (size_m <= 0) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
  constexpr bool USE_H_ACC = true;
#else
  constexpr bool USE_H_ACC = false;
#endif

  extern __shared__ uint8_t smem_raw[];
  int4* sh_a_base = reinterpret_cast<int4*>(smem_raw);
  int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
  const int nsteps = size_k >> 6;
  const int blocks_n_full = size_n >> 4;
  const size_t gl_b_stride_k_i4 = (size_t)blocks_n_full * TILE_INT4;
  const int4* gl_b_base = reinterpret_cast<const int4*>(B) + (size_t)(tile_n * TILEBLOCKS_N) * TILE_INT4;
  const size_t gl_a_stride_i4 = (size_t)(size_k >> 3);
  const int4* gl_a_base = reinterpret_cast<const int4*>(A_had) + (size_t)m0 * gl_a_stride_i4;

  int load_b_gl[LOAD_B_ITERS];
  #pragma unroll
  for (int i = 0; i < LOAD_B_ITERS; ++i) {
    int idx = i * THREADS + tid;
    load_b_gl[i] = (int)((size_t)(idx / ROW_INT4) * gl_b_stride_k_i4 + (idx % ROW_INT4));
  }
  const int a_c4 = tid & 7;
  const int a_r_base = tid >> 3;

  auto load_ab_stage = [&](int step_idx, int slot) {
    if (step_idx < nsteps) {
      const int4* src_a = gl_a_base + (size_t)(step_idx * 8);
      int4* dst_a = sh_a_base + slot * STAGE_A_I4;
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        int r = a_r_base + i * 32;
        if (r < size_m) {
          cp_async(dst_a + r * 8 + (a_c4 ^ (r & 7)), src_a + (size_t)r * gl_a_stride_i4 + a_c4);
        }
      }
      const int4* src_b = gl_b_base + (size_t)(step_idx * KSTEP) * gl_b_stride_k_i4;
      int4* dst_b = sh_b_base + slot * STAGE_INT4;
      #pragma unroll
      for (int i = 0; i < LOAD_B_ITERS; ++i) {
        int idx = i * THREADS + tid;
        if constexpr (STAGE_INT4 % THREADS == 0) cp_async(dst_b + idx, src_b + load_b_gl[i]);
        else if (idx < STAGE_INT4) cp_async(dst_b + idx, src_b + load_b_gl[i]);
      }
    }
    cp_async_fence();
  };

  FragC frag_c[4][2];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) { frag_c[mi][0] = {}; frag_c[mi][1] = {}; }
  FragC_h frag_c_h[USE_H_ACC ? 4 : 1][2];
  if constexpr (USE_H_ACC) {
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) { frag_c_h[mi][0] = {}; frag_c_h[mi][1] = {}; }
  }
  auto fold_h = [&]() {
    if constexpr (USE_H_ACC) {
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
          float2 f0 = __half22float2(frag_c_h[mi][n][0]);
          float2 f1 = __half22float2(frag_c_h[mi][n][1]);
          frag_c[mi][n][0] += f0.x; frag_c[mi][n][1] += f0.y;
          frag_c[mi][n][2] += f1.x; frag_c[mi][n][3] += f1.y;
          frag_c_h[mi][n] = {};
        }
      }
    }
  };

  const DqLaneMeta<bits, half_k> dq_meta(lane_id);
  const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
  const int ld_c_bit = lane_id >> 4, ld_sw = ld_r & 7;

  load_ab_stage(0, 0);
  load_ab_stage(1, 1);
  int cur_slot = 0, nxt_slot = 2;

  for (int step = 0; step < nsteps; ++step) {
    cp_async_wait<1>();
    __syncthreads();
    load_ab_stage(step + 2, nxt_slot);

    const int4* sh_a_i4 = sh_a_base + cur_slot * STAGE_A_I4;
    const uint16_t* sh_b_u16 = reinterpret_cast<const uint16_t*>(sh_b_base + cur_slot * STAGE_INT4);
    #pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      int col_i4 = (ks << 1) | ld_c_bit;
      const uint32_t* shb = reinterpret_cast<const uint32_t*>(sh_b_u16 + (ks * TILEBLOCKS_N + warp_id) * TILE_U16);
      FragB fb0, fb1;
      dq_dispatch_pre<bits, cb, half_k>(shb, dq_meta, fb0, fb1);
      FragA fa_cur, fa_nxt;
      if (size_m > 0) ldsm4(fa_cur, sh_a_i4 + ld_r * 8 + (col_i4 ^ ld_sw));
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi * 16 >= size_m) break;
        if ((mi + 1) < 4 && (mi + 1) * 16 < size_m) {
          ldsm4(fa_nxt, sh_a_i4 + ((mi + 1) * 16 + ld_r) * 8 + (col_i4 ^ ld_sw));
        }
        if constexpr (USE_H_ACC) {
          ptx_mma_m16n8k16(fa_cur, fb0, frag_c_h[mi][0]);
          ptx_mma_m16n8k16(fa_cur, fb1, frag_c_h[mi][1]);
        } else {
          ptx_mma_m16n8k16(fa_cur, fb0, frag_c[mi][0]);
          ptx_mma_m16n8k16(fa_cur, fb1, frag_c[mi][1]);
        }
        fa_cur = fa_nxt;
      }
    }
    if ((step & 3) == 3 || step == nsteps - 1) fold_h();
    if (++cur_slot == SH_STAGES) cur_slot = 0;
    if (++nxt_slot == SH_STAGES) nxt_slot = 0;
  }
  cp_async_wait<0>();
  __syncthreads();

  float* sh_c = reinterpret_cast<float*>(smem_raw);
  const int r0 = lane_id >> 2, r1 = r0 + 8, c = (lane_id & 3) * 2;
  const int col_base = tile_n * 128;
  const half* post_scale_c = svh + col_base;
  for (int mi = 0; mi < 4; ++mi) {
    const int sub_m = min(16, size_m - mi * 16);
    if (sub_m <= 0) break;
    if (mi > 0) __syncthreads();
    if (r0 < sub_m) {
      float* dst = sh_c + r0 * 128 + warp_id * 16 + c;
      *reinterpret_cast<float2*>(dst)     = make_float2(frag_c[mi][0][0], frag_c[mi][0][1]);
      *reinterpret_cast<float2*>(dst + 8) = make_float2(frag_c[mi][1][0], frag_c[mi][1][1]);
    }
    if (r1 < sub_m) {
      float* dst = sh_c + r1 * 128 + warp_id * 16 + c;
      *reinterpret_cast<float2*>(dst)     = make_float2(frag_c[mi][0][2], frag_c[mi][0][3]);
      *reinterpret_cast<float2*>(dst + 8) = make_float2(frag_c[mi][1][2], frag_c[mi][1][3]);
    }
    __syncthreads();
    for (int row = warp_id; row < sub_m; row += WARPS) {
      const float* had_in = sh_c + row * 128;
      if constexpr (c_fp32) {
        float* had_out = reinterpret_cast<float*>(C_base) + (size_t)(m0 + mi * 16 + row) * size_n + col_base;
        had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
      } else {
        half* had_out = reinterpret_cast<half*>(C_base) + (size_t)(m0 + mi * 16 + row) * size_n + col_base;
        had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 5. Pre-Hadamarded Split-K Kernel for M <= 16 (ZERO load_had_a_chunk, SH_STAGES=3!)
// ----------------------------------------------------------------------------
template <int bits, bool half_k, bool c_fp32, int cb, int TILESIZE_N, int MIN_BLKS>
__global__ __launch_bounds__(128, MIN_BLKS)
void q36_dense_prehad_m16_splitk_kernel(
    const half*     __restrict__ A_had,
    const uint16_t* __restrict__ B,
    void*           __restrict__ C_base,
    const int size_m,
    const int size_k,
    const int size_n,
    int*            __restrict__ locks,
    const half*     __restrict__ svh)
{
  constexpr int KSTEP = 4;
  constexpr int SH_STAGES = 3;
  constexpr int THREADS = 128;
  constexpr int WARPS = 4;
  constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
  constexpr int FRAGS_N_PER_WARP = (2 * TILEBLOCKS_N) / WARPS;
  constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
  constexpr int TILE_INT4 = TILE_U16 / 8;
  constexpr int ROW_INT4 = TILEBLOCKS_N * TILE_INT4;
  constexpr int STAGE_INT4 = KSTEP * ROW_INT4;
  constexpr int LOAD_B_ITERS = CEIL_DIVIDE(STAGE_INT4, THREADS);
  constexpr int STAGE_A_I4 = 16 * 8;
  constexpr int SH_A_BYTES = SH_STAGES * STAGE_A_I4 * 16;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
  constexpr bool USE_H_ACC = true;
#else
  constexpr bool USE_H_ACC = false;
#endif

  extern __shared__ uint8_t smem_raw[];
  int4* sh_a_base = reinterpret_cast<int4*>(smem_raw);
  int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
  const int tile_n = blockIdx.x, slice = blockIdx.z, ksplit = gridDim.z;

  const int kchunks_total = size_k >> 7;
  const int kc0 = (kchunks_total * slice) / ksplit;
  const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
  const int nsteps = (kc1 - kc0) * 2;
  if (nsteps <= 0) return;

  const int blocks_n_full = size_n >> 4;
  const size_t gl_b_stride_k_i4 = (size_t)blocks_n_full * TILE_INT4;
  const int4* gl_b_base = reinterpret_cast<const int4*>(B)
      + (size_t)(kc0 * 8) * gl_b_stride_k_i4
      + (size_t)(tile_n * TILEBLOCKS_N) * TILE_INT4;
  const size_t gl_a_stride_i4 = (size_t)(size_k >> 3);
  const int4* gl_a_base = reinterpret_cast<const int4*>(A_had) + (size_t)(kc0 * 16);

  int load_b_gl[LOAD_B_ITERS];
  #pragma unroll
  for (int i = 0; i < LOAD_B_ITERS; ++i) {
    int idx = i * THREADS + tid;
    load_b_gl[i] = (int)((size_t)(idx / ROW_INT4) * gl_b_stride_k_i4 + (idx % ROW_INT4));
  }
  const int a_r = tid >> 3;
  const int a_c4 = tid & 7;

  auto load_ab_stage = [&](int step_idx, int slot) {
    if (step_idx < nsteps) {
      if (a_r < size_m) {
        cp_async(sh_a_base + slot * STAGE_A_I4 + a_r * 8 + (a_c4 ^ (a_r & 7)),
                 gl_a_base + (size_t)a_r * gl_a_stride_i4 + (size_t)(step_idx * 8) + a_c4);
      }
      const int4* src_b = gl_b_base + (size_t)(step_idx * KSTEP) * gl_b_stride_k_i4;
      int4* dst_b = sh_b_base + slot * STAGE_INT4;
      #pragma unroll
      for (int i = 0; i < LOAD_B_ITERS; ++i) {
        int idx = i * THREADS + tid;
        if constexpr (STAGE_INT4 % THREADS == 0) cp_async(dst_b + idx, src_b + load_b_gl[i]);
        else if (idx < STAGE_INT4) cp_async(dst_b + idx, src_b + load_b_gl[i]);
      }
    }
    cp_async_fence();
  };

  FragC frag_c[FRAGS_N_PER_WARP];
  #pragma unroll
  for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c[n] = {};
  FragC_h frag_c_h[USE_H_ACC ? FRAGS_N_PER_WARP : 1];
  if constexpr (USE_H_ACC) {
    #pragma unroll
    for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c_h[n] = {};
  }
  auto fold_h = [&]() {
    if constexpr (USE_H_ACC) {
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        float2 f0 = __half22float2(frag_c_h[n][0]);
        float2 f1 = __half22float2(frag_c_h[n][1]);
        frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
        frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
        frag_c_h[n] = {};
      }
    }
  };

  const DqLaneMeta<bits, half_k> dq_meta(lane_id);
  const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
  const int ld_c_bit = lane_id >> 4, ld_sw = ld_r & 7;
  const int warp_n_tile_base = warp_id * (FRAGS_N_PER_WARP / 2);

  load_ab_stage(0, 0);
  load_ab_stage(1, 1);
  int cur_slot = 0, nxt_slot = 2;

  for (int step = 0; step < nsteps; ++step) {
    cp_async_wait<1>();
    __syncthreads();
    load_ab_stage(step + 2, nxt_slot);

    const int4* sh_a_i4 = sh_a_base + cur_slot * STAGE_A_I4;
    const uint16_t* sh_b_u16 = reinterpret_cast<const uint16_t*>(sh_b_base + cur_slot * STAGE_INT4);
    #pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      int col_i4 = (ks << 1) | ld_c_bit;
      FragA frag_a;
      ldsm4(frag_a, sh_a_i4 + ld_r * 8 + (col_i4 ^ ld_sw));
      const uint16_t* sh_b_row = sh_b_u16 + (ks * TILEBLOCKS_N + warp_n_tile_base) * TILE_U16;
      #pragma unroll
      for (int n2 = 0; n2 < FRAGS_N_PER_WARP; n2 += 2) {
        const uint32_t* shb = reinterpret_cast<const uint32_t*>(sh_b_row + (n2 >> 1) * TILE_U16);
        FragB fb0, fb1;
        dq_dispatch_pre<bits, cb, half_k>(shb, dq_meta, fb0, fb1);
        if constexpr (USE_H_ACC) {
          ptx_mma_m16n8k16(frag_a, fb0, frag_c_h[n2]);
          ptx_mma_m16n8k16(frag_a, fb1, frag_c_h[n2 + 1]);
        } else {
          ptx_mma_m16n8k16(frag_a, fb0, frag_c[n2]);
          ptx_mma_m16n8k16(frag_a, fb1, frag_c[n2 + 1]);
        }
      }
    }
    if ((step & 3) == 3 || step == nsteps - 1) fold_h();
    if (++cur_slot == SH_STAGES) cur_slot = 0;
    if (++nxt_slot == SH_STAGES) nxt_slot = 0;
  }
  cp_async_wait<0>();
  __syncthreads();

  float* sh_c = reinterpret_cast<float*>(smem_raw);
  {
    const int r0 = lane_id >> 2, r1 = r0 + 8, c = (lane_id & 3) * 2;
    const int n0 = warp_id * FRAGS_N_PER_WARP;
    if (r0 < size_m) {
      float* dst = sh_c + r0 * TILESIZE_N + n0 * 8 + c;
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        dst[n * 8 + 0] = frag_c[n][0]; dst[n * 8 + 1] = frag_c[n][1];
      }
    }
    if (r1 < size_m) {
      float* dst = sh_c + r1 * TILESIZE_N + n0 * 8 + c;
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        dst[n * 8 + 0] = frag_c[n][2]; dst[n * 8 + 1] = frag_c[n][3];
      }
    }
  }
  __syncthreads();

  if (ksplit > 1) {
    const int tile_f4 = (size_m * TILESIZE_N) >> 2;
    const size_t tile_stride = (size_t)size_m * TILESIZE_N;
    float* partial_base = reinterpret_cast<float*>(locks + EXL3_SLOT_OFFSET)
        + ((size_t)tile_n * ksplit) * tile_stride;
    float4* dst_f4 = reinterpret_cast<float4*>(partial_base + (size_t)slice * tile_stride);
    const float4* src_f4 = reinterpret_cast<const float4*>(sh_c);
    for (int i = tid; i < tile_f4; i += THREADS) {
      float4 v = src_f4[i];
      asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(dst_f4 + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
      int done = atomicAdd(&locks[tile_n], 1) + 1;
      is_last = (done == ksplit) ? 1 : 0;
      if (is_last) locks[tile_n] = 0;
    }
    __syncthreads();
    if (!is_last) return;

    float4* sh_f4 = reinterpret_cast<float4*>(sh_c);
    for (int i = tid; i < tile_f4; i += THREADS) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < ksplit; ++s) {
        const float4* sp = reinterpret_cast<const float4*>(partial_base + (size_t)s * tile_stride) + i;
        float4 v;
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(sp));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
      sh_f4[i] = acc;
    }
    __syncthreads();
  }

  constexpr int HBLOCKS_N = TILESIZE_N / 128;
  const int total_had = size_m * HBLOCKS_N;
  const int col_base = tile_n * TILESIZE_N;
  for (int idx = warp_id; idx < total_had; idx += WARPS) {
    int row = idx / HBLOCKS_N;
    int hb = idx % HBLOCKS_N;
    const float* had_in = sh_c + row * TILESIZE_N + hb * 128;
    const half* post_scale_c = svh + col_base + hb * 128;
    if constexpr (c_fp32) {
      float* had_out = reinterpret_cast<float*>(C_base) + (size_t)row * size_n + col_base + hb * 128;
      had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
    } else {
      half* had_out = reinterpret_cast<half*>(C_base) + (size_t)row * size_n + col_base + hb * 128;
      had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
    }
  }
}

// ----------------------------------------------------------------------------
// 6. Fused Multi-Matrix (up to 3 projections!) Pre-Hadamarded M<=16 Split-K Kernel!
//    Fuses GDN (qkv+z), Attn (q+k+v), Shared Expert (sh_gate+sh_up) into 1 launch each!
//    Grid: ((N0 + N1 + N2) / 128, 1, ksplit), Block: (128, 1, 1)
// ----------------------------------------------------------------------------
template <int bits, bool c_fp32, int cb, int MIN_BLKS>
__global__ __launch_bounds__(128, MIN_BLKS)
void q36_dense_prehad_m16_multi_kernel(
    const half*     __restrict__ A_had0, const uint16_t* __restrict__ B0, void* __restrict__ C0, const half* __restrict__ svh0, int N0,
    const half*     __restrict__ A_had1, const uint16_t* __restrict__ B1, void* __restrict__ C1, const half* __restrict__ svh1, int N1,
    const half*     __restrict__ A_had2, const uint16_t* __restrict__ B2, void* __restrict__ C2, const half* __restrict__ svh2, int N2,
    const int size_m,
    const int size_k,
    int*            __restrict__ locks)
{
  constexpr int TILESIZE_N = 128;
  constexpr int KSTEP = 4;
  constexpr int SH_STAGES = 3;
  constexpr int THREADS = 128;
  constexpr int WARPS = 4;
  constexpr int TILEBLOCKS_N = 8;
  constexpr int FRAGS_N_PER_WARP = 4;
  constexpr int TILE_U16 = 16 * bits;
  constexpr int TILE_INT4 = TILE_U16 / 8;
  constexpr int ROW_INT4 = TILEBLOCKS_N * TILE_INT4;
  constexpr int STAGE_INT4 = KSTEP * ROW_INT4;
  constexpr int LOAD_B_ITERS = CEIL_DIVIDE(STAGE_INT4, THREADS);
  constexpr int STAGE_A_I4 = 16 * 8;
  constexpr int SH_A_BYTES = SH_STAGES * STAGE_A_I4 * 16;

  const int g_tile = blockIdx.x;
  const int t0 = N0 >> 7;
  const int t1 = N1 >> 7;
  const half* A_had;
  const uint16_t* B;
  void* C_base;
  const half* svh;
  int size_n, tile_n;
  if (g_tile < t0) {
    A_had = A_had0; B = B0; C_base = C0; svh = svh0; size_n = N0; tile_n = g_tile;
  } else if (g_tile < t0 + t1) {
    A_had = A_had1; B = B1; C_base = C1; svh = svh1; size_n = N1; tile_n = g_tile - t0;
  } else {
    A_had = A_had2; B = B2; C_base = C2; svh = svh2; size_n = N2; tile_n = g_tile - t0 - t1;
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
  constexpr bool USE_H_ACC = true;
#else
  constexpr bool USE_H_ACC = false;
#endif

  extern __shared__ uint8_t smem_raw[];
  int4* sh_a_base = reinterpret_cast<int4*>(smem_raw);
  int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
  const int slice = blockIdx.z, ksplit = gridDim.z;

  const int kchunks_total = size_k >> 7;
  const int kc0 = (kchunks_total * slice) / ksplit;
  const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
  const int nsteps = (kc1 - kc0) * 2;
  if (nsteps <= 0) return;

  const int blocks_n_full = size_n >> 4;
  const size_t gl_b_stride_k_i4 = (size_t)blocks_n_full * TILE_INT4;
  const int4* gl_b_base = reinterpret_cast<const int4*>(B)
      + (size_t)(kc0 * 8) * gl_b_stride_k_i4
      + (size_t)(tile_n * TILEBLOCKS_N) * TILE_INT4;
  const size_t gl_a_stride_i4 = (size_t)(size_k >> 3);
  const int4* gl_a_base = reinterpret_cast<const int4*>(A_had) + (size_t)(kc0 * 16);

  int load_b_gl[LOAD_B_ITERS];
  #pragma unroll
  for (int i = 0; i < LOAD_B_ITERS; ++i) {
    int idx = i * THREADS + tid;
    load_b_gl[i] = (int)((size_t)(idx / ROW_INT4) * gl_b_stride_k_i4 + (idx % ROW_INT4));
  }
  const int a_r = tid >> 3, a_c4 = tid & 7;

  auto load_ab_stage = [&](int step_idx, int slot) {
    if (step_idx < nsteps) {
      if (a_r < size_m) {
        cp_async(sh_a_base + slot * STAGE_A_I4 + a_r * 8 + (a_c4 ^ (a_r & 7)),
                 gl_a_base + (size_t)a_r * gl_a_stride_i4 + (size_t)(step_idx * 8) + a_c4);
      }
      const int4* src_b = gl_b_base + (size_t)(step_idx * KSTEP) * gl_b_stride_k_i4;
      int4* dst_b = sh_b_base + slot * STAGE_INT4;
      #pragma unroll
      for (int i = 0; i < LOAD_B_ITERS; ++i) {
        int idx = i * THREADS + tid;
        if constexpr (STAGE_INT4 % THREADS == 0) cp_async(dst_b + idx, src_b + load_b_gl[i]);
        else if (idx < STAGE_INT4) cp_async(dst_b + idx, src_b + load_b_gl[i]);
      }
    }
    cp_async_fence();
  };

  FragC frag_c[FRAGS_N_PER_WARP];
  #pragma unroll
  for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c[n] = {};
  FragC_h frag_c_h[USE_H_ACC ? FRAGS_N_PER_WARP : 1];
  if constexpr (USE_H_ACC) {
    #pragma unroll
    for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c_h[n] = {};
  }
  auto fold_h = [&]() {
    if constexpr (USE_H_ACC) {
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        float2 f0 = __half22float2(frag_c_h[n][0]);
        float2 f1 = __half22float2(frag_c_h[n][1]);
        frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
        frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
        frag_c_h[n] = {};
      }
    }
  };

  const DqLaneMeta<bits, false> dq_meta(lane_id);
  const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
  const int ld_c_bit = lane_id >> 4, ld_sw = ld_r & 7;
  const int warp_n_tile_base = warp_id * 2;

  load_ab_stage(0, 0);
  load_ab_stage(1, 1);
  int cur_slot = 0, nxt_slot = 2;

  for (int step = 0; step < nsteps; ++step) {
    cp_async_wait<1>();
    __syncthreads();
    load_ab_stage(step + 2, nxt_slot);

    const int4* sh_a_i4 = sh_a_base + cur_slot * STAGE_A_I4;
    const uint16_t* sh_b_u16 = reinterpret_cast<const uint16_t*>(sh_b_base + cur_slot * STAGE_INT4);
    #pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      int col_i4 = (ks << 1) | ld_c_bit;
      FragA frag_a;
      ldsm4(frag_a, sh_a_i4 + ld_r * 8 + (col_i4 ^ ld_sw));
      const uint16_t* sh_b_row = sh_b_u16 + (ks * TILEBLOCKS_N + warp_n_tile_base) * TILE_U16;
      #pragma unroll
      for (int n2 = 0; n2 < FRAGS_N_PER_WARP; n2 += 2) {
        const uint32_t* shb = reinterpret_cast<const uint32_t*>(sh_b_row + (n2 >> 1) * TILE_U16);
        FragB fb0, fb1;
        dq_dispatch_pre<bits, cb, false>(shb, dq_meta, fb0, fb1);
        if constexpr (USE_H_ACC) {
          ptx_mma_m16n8k16(frag_a, fb0, frag_c_h[n2]);
          ptx_mma_m16n8k16(frag_a, fb1, frag_c_h[n2 + 1]);
        } else {
          ptx_mma_m16n8k16(frag_a, fb0, frag_c[n2]);
          ptx_mma_m16n8k16(frag_a, fb1, frag_c[n2 + 1]);
        }
      }
    }
    if ((step & 3) == 3 || step == nsteps - 1) fold_h();
    if (++cur_slot == SH_STAGES) cur_slot = 0;
    if (++nxt_slot == SH_STAGES) nxt_slot = 0;
  }
  cp_async_wait<0>();
  __syncthreads();

  float* sh_c = reinterpret_cast<float*>(smem_raw);
  {
    const int r0 = lane_id >> 2, r1 = r0 + 8, c = (lane_id & 3) * 2;
    const int n0 = warp_id * FRAGS_N_PER_WARP;
    if (r0 < size_m) {
      float* dst = sh_c + r0 * TILESIZE_N + n0 * 8 + c;
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        dst[n * 8 + 0] = frag_c[n][0]; dst[n * 8 + 1] = frag_c[n][1];
      }
    }
    if (r1 < size_m) {
      float* dst = sh_c + r1 * TILESIZE_N + n0 * 8 + c;
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        dst[n * 8 + 0] = frag_c[n][2]; dst[n * 8 + 1] = frag_c[n][3];
      }
    }
  }
  __syncthreads();

  if (ksplit > 1) {
    const int tile_f4 = (size_m * TILESIZE_N) >> 2;
    const size_t tile_stride = (size_t)size_m * TILESIZE_N;
    float* partial_base = reinterpret_cast<float*>(locks + EXL3_SLOT_OFFSET)
        + ((size_t)g_tile * ksplit) * tile_stride;
    float4* dst_f4 = reinterpret_cast<float4*>(partial_base + (size_t)slice * tile_stride);
    const float4* src_f4 = reinterpret_cast<const float4*>(sh_c);
    for (int i = tid; i < tile_f4; i += THREADS) {
      float4 v = src_f4[i];
      asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(dst_f4 + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
      int done = atomicAdd(&locks[g_tile], 1) + 1;
      is_last = (done == ksplit) ? 1 : 0;
      if (is_last) locks[g_tile] = 0;
    }
    __syncthreads();
    if (!is_last) return;

    float4* sh_f4 = reinterpret_cast<float4*>(sh_c);
    for (int i = tid; i < tile_f4; i += THREADS) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < ksplit; ++s) {
        const float4* sp = reinterpret_cast<const float4*>(partial_base + (size_t)s * tile_stride) + i;
        float4 v;
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(sp));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
      sh_f4[i] = acc;
    }
    __syncthreads();
  }

  const int col_base = tile_n * TILESIZE_N;
  const half* post_scale_c = svh + col_base;
  for (int row = warp_id; row < size_m; row += WARPS) {
    const float* had_in = sh_c + row * TILESIZE_N;
    if constexpr (c_fp32) {
      float* had_out = reinterpret_cast<float*>(C_base) + (size_t)row * size_n + col_base;
      had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
    } else {
      half* had_out = reinterpret_cast<half*>(C_base) + (size_t)row * size_n + col_base;
      had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
    }
  }
}

// ----------------------------------------------------------------------------
// 7. Fused Dual-Projection (gate + up via blockIdx.y in {0, 1}!) Grouped MoE MMA Kernel!
//    Grid: (max_grps * (N / 128), 2, ksplit), Block: (128, 1, 1) -> ZERO split-K barriers at ksplit=1!
// ----------------------------------------------------------------------------
template <int bits, bool c_fp32, int cb, int TILESIZE_N, int SH_STAGES, int MIN_BLKS>
__global__ __launch_bounds__(128, MIN_BLKS)
void q36_moe_grouped_gu_dual_kernel(
    const half*     __restrict__ A_base,
    const uint16_t* __restrict__ B_g,
    const uint16_t* __restrict__ B_u,
    void*           __restrict__ C_g,
    void*           __restrict__ C_u,
    const int32_t*  __restrict__ grp_meta,
    const int top_k,
    const int size_k,
    const int size_n,
    const uint64_t stride_b_u16,
    int*            __restrict__ locks,
    const half*     __restrict__ suh_g,
    const half*     __restrict__ suh_u,
    const half*     __restrict__ svh_g,
    const half*     __restrict__ svh_u)
{
  const int per_mat_tiles = gridDim.x >> 1;
  const int is_u = (blockIdx.x >= per_mat_tiles) ? 1 : 0;
  const int ntiles_n = size_n / TILESIZE_N;
  const int loc_tile = blockIdx.x - is_u * per_mat_tiles;
  const int grp = loc_tile / ntiles_n;
  if (grp >= grp_meta[0]) return;
  const int exp_id = grp_meta[1 + grp];
  const int g_off  = grp_meta[1 + QW4_MAX_GRPS + grp];
  const int size_m = grp_meta[1 + 2 * QW4_MAX_GRPS + grp];
  const int32_t* __restrict__ g_slots = grp_meta + (1 + 3 * QW4_MAX_GRPS) + g_off;

  const uint16_t* __restrict__ B   = (is_u ? B_u   : B_g)   + (size_t)exp_id * stride_b_u16;
  void*           __restrict__ C_base = is_u ? C_u : C_g;
  const half*     __restrict__ suh = (is_u ? suh_u : suh_g) + (size_t)exp_id * size_k;
  const half*     __restrict__ svh = (is_u ? svh_u : svh_g) + (size_t)exp_id * size_n;

  constexpr int KSTEP = 4;
  constexpr int THREADS = 128;
  constexpr int WARPS = 4;
  constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
  constexpr int FRAGS_N_PER_WARP = (2 * TILEBLOCKS_N) / WARPS;
  constexpr int TILE_U16 = 16 * bits;
  constexpr int TILE_INT4 = TILE_U16 / 8;
  constexpr int ROW_INT4 = TILEBLOCKS_N * TILE_INT4;
  constexpr int STAGE_INT4 = KSTEP * ROW_INT4;
  constexpr int LOAD_B_ITERS = CEIL_DIVIDE(STAGE_INT4, THREADS);
  constexpr int SH_A_BYTES = 2 * 16 * 128 * (int)sizeof(half);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
  constexpr bool USE_H_ACC = true;
#else
  constexpr bool USE_H_ACC = false;
#endif

  extern __shared__ uint8_t smem_raw[];
  half* sh_a_base = reinterpret_cast<half*>(smem_raw);
  int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
  const int tile_n = loc_tile % ntiles_n;
  const int g_tile_lock = blockIdx.x;
  const int slice = blockIdx.z, ksplit = gridDim.z;

  const int kchunks_total = size_k >> 7;
  const int kc0 = (kchunks_total * slice) / ksplit;
  const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
  const int nchunks = kc1 - kc0;
  if (nchunks <= 0) return;
  const int nsteps = nchunks * 2;

  const int blocks_n_full = size_n >> 4;
  const size_t gl_b_stride_k_i4 = (size_t)blocks_n_full * TILE_INT4;
  const int4* gl_b_base = reinterpret_cast<const int4*>(B)
      + (size_t)(kc0 * 8) * gl_b_stride_k_i4
      + (size_t)(tile_n * TILEBLOCKS_N) * TILE_INT4;

  int load_b_gl[LOAD_B_ITERS];
  #pragma unroll
  for (int i = 0; i < LOAD_B_ITERS; ++i) {
    int idx = i * THREADS + tid;
    load_b_gl[i] = (int)((size_t)(idx / ROW_INT4) * gl_b_stride_k_i4 + (idx % ROW_INT4));
  }

  auto load_b_stage = [&](int step_idx, int stage_slot) {
    if (step_idx < nsteps) {
      const int4* src = gl_b_base + (size_t)(step_idx * KSTEP) * gl_b_stride_k_i4;
      int4* dst = sh_b_base + stage_slot * STAGE_INT4;
      #pragma unroll
      for (int i = 0; i < LOAD_B_ITERS; ++i) {
        int idx = i * THREADS + tid;
        if constexpr (STAGE_INT4 % THREADS == 0) cp_async(dst + idx, src + load_b_gl[i]);
        else if (idx < STAGE_INT4) cp_async(dst + idx, src + load_b_gl[i]);
      }
    }
    cp_async_fence();
  };

  auto load_had_a_chunk = [&](int kc, int a_buf) {
    uint4* sh_a_u4 = reinterpret_cast<uint4*>(sh_a_base + a_buf * (16 * 128));
    const int sub = lane_id >> 4, col_i4 = lane_id & 15;
    const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane_id);
    const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane_id);
    const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
    constexpr float MMA_SCALE = 0.088388347648f * 4.0f;
    #pragma unroll
    for (int r0 = warp_id * 2; r0 < 16; r0 += WARPS * 2) {
      if (r0 >= size_m) break;
      const int r = r0 + sub;
      const bool valid = r < size_m;
      int a_row = valid ? (g_slots[r] / top_k) : 0;
      uint4 raw = valid
          ? reinterpret_cast<const uint4*>(A_base + (size_t)a_row * size_k + kc * 128)[col_i4]
          : make_uint4(0u, 0u, 0u, 0u);
      raw = had_mul_u4_h2(raw, suh_v);
      uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
      if (valid) sh_a_u4[r * 16 + (col_i4 ^ (r & 7))] = res;
    }
  };

  FragC frag_c[FRAGS_N_PER_WARP];
  #pragma unroll
  for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c[n] = {};
  FragC_h frag_c_h[USE_H_ACC ? FRAGS_N_PER_WARP : 1];
  if constexpr (USE_H_ACC) {
    #pragma unroll
    for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c_h[n] = {};
  }
  auto fold_h = [&]() {
    if constexpr (USE_H_ACC) {
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        float2 f0 = __half22float2(frag_c_h[n][0]);
        float2 f1 = __half22float2(frag_c_h[n][1]);
        frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
        frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
        frag_c_h[n] = {};
      }
    }
  };

  const DqLaneMeta<bits, false> dq_meta(lane_id);
  const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
  const int ld_c_bit = lane_id >> 4, ld_sw = ld_r & 7;
  const int warp_n_tile_base = warp_id * (FRAGS_N_PER_WARP / 2);

  #pragma unroll
  for (int i = 0; i < SH_STAGES - 1; ++i) load_b_stage(i, i);

  auto compute_stage = [&](int stage_slot, int a_buf, int k_half_off) {
    const int4* sh_a_i4 = reinterpret_cast<const int4*>(sh_a_base + a_buf * (16 * 128));
    const uint16_t* sh_b_u16 = reinterpret_cast<const uint16_t*>(sh_b_base + stage_slot * STAGE_INT4);
    #pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      int col_i4 = ((k_half_off + ks) << 1) | ld_c_bit;
      FragA frag_a;
      ldsm4(frag_a, sh_a_i4 + ld_r * 16 + (col_i4 ^ ld_sw));
      const uint16_t* sh_b_row = sh_b_u16 + (ks * TILEBLOCKS_N + warp_n_tile_base) * TILE_U16;
      #pragma unroll
      for (int n2 = 0; n2 < FRAGS_N_PER_WARP; n2 += 2) {
        const uint32_t* shb = reinterpret_cast<const uint32_t*>(sh_b_row + (n2 >> 1) * TILE_U16);
        FragB fb0, fb1;
        dq_dispatch_pre<bits, cb, false>(shb, dq_meta, fb0, fb1);
        if constexpr (USE_H_ACC) {
          ptx_mma_m16n8k16(frag_a, fb0, frag_c_h[n2]);
          ptx_mma_m16n8k16(frag_a, fb1, frag_c_h[n2 + 1]);
        } else {
          ptx_mma_m16n8k16(frag_a, fb0, frag_c[n2]);
          ptx_mma_m16n8k16(frag_a, fb1, frag_c[n2 + 1]);
        }
      }
    }
  };

  int step = 0, b_slot = 0, nxt_slot = (SH_STAGES - 1) % SH_STAGES;
  for (int ci = 0; ci < nchunks; ++ci) {
    const int a_buf = ci & 1;
    load_had_a_chunk(kc0 + ci, a_buf);
    cp_async_wait<SH_STAGES - 2>();
    __syncthreads();
    load_b_stage(step + SH_STAGES - 1, nxt_slot);
    compute_stage(b_slot, a_buf, 0);
    step++;
    if (++b_slot == SH_STAGES) b_slot = 0;
    if (++nxt_slot == SH_STAGES) nxt_slot = 0;

    cp_async_wait<SH_STAGES - 2>();
    __syncthreads();
    load_b_stage(step + SH_STAGES - 1, nxt_slot);
    compute_stage(b_slot, a_buf, 4);
    step++;
    if (++b_slot == SH_STAGES) b_slot = 0;
    if (++nxt_slot == SH_STAGES) nxt_slot = 0;

    if ((ci & 1) == 1 || ci == nchunks - 1) fold_h();
  }
  cp_async_wait<0>();
  __syncthreads();

  float* sh_c = reinterpret_cast<float*>(smem_raw);
  {
    const int r0 = lane_id >> 2, r1 = r0 + 8, c = (lane_id & 3) * 2;
    const int n0 = warp_id * FRAGS_N_PER_WARP;
    if (r0 < size_m) {
      float* dst = sh_c + r0 * TILESIZE_N + n0 * 8 + c;
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        dst[n * 8 + 0] = frag_c[n][0]; dst[n * 8 + 1] = frag_c[n][1];
      }
    }
    if (r1 < size_m) {
      float* dst = sh_c + r1 * TILESIZE_N + n0 * 8 + c;
      #pragma unroll
      for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
        dst[n * 8 + 0] = frag_c[n][2]; dst[n * 8 + 1] = frag_c[n][3];
      }
    }
  }
  __syncthreads();

  if (ksplit > 1) {
    const int tile_f4 = (size_m * TILESIZE_N) >> 2;
    // Fixed 16-row stride per (g_tile_lock, slice) because size_m varies per group!
    const size_t tile_stride = (size_t)16 * TILESIZE_N;
    float* partial_base = reinterpret_cast<float*>(locks + 16384)
        + ((size_t)g_tile_lock * ksplit) * tile_stride;
    float4* dst_f4 = reinterpret_cast<float4*>(partial_base + (size_t)slice * tile_stride);
    const float4* src_f4 = reinterpret_cast<const float4*>(sh_c);
    for (int i = tid; i < tile_f4; i += THREADS) {
      float4 v = src_f4[i];
      asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(dst_f4 + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
      int done = atomicAdd(&locks[g_tile_lock], 1) + 1;
      is_last = (done == ksplit) ? 1 : 0;
      if (is_last) locks[g_tile_lock] = 0;
    }
    __syncthreads();
    if (!is_last) return;

    float4* sh_f4 = reinterpret_cast<float4*>(sh_c);
    for (int i = tid; i < tile_f4; i += THREADS) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < ksplit; ++s) {
        const float4* sp = reinterpret_cast<const float4*>(partial_base + (size_t)s * tile_stride) + i;
        float4 v;
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(sp));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
      sh_f4[i] = acc;
    }
    __syncthreads();
  }

  constexpr int HBLOCKS_N = TILESIZE_N / 128;
  const int total_had = size_m * HBLOCKS_N;
  const int col_base = tile_n * TILESIZE_N;
  for (int idx = warp_id; idx < total_had; idx += WARPS) {
    int row = idx / HBLOCKS_N;
    int hb  = idx % HBLOCKS_N;
    int out_slot = g_slots[row];
    const float* had_in = sh_c + row * TILESIZE_N + hb * 128;
    const half* post_scale_c = svh + col_base + hb * 128;
    if constexpr (c_fp32) {
      float* had_out = reinterpret_cast<float*>(C_base) + (size_t)out_slot * size_n + col_base + hb * 128;
      had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
    } else {
      half* had_out = reinterpret_cast<half*>(C_base) + (size_t)out_slot * size_n + col_base + hb * 128;
      had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
    }
  }
}

// Pre-Hadamarded Dense EXL3 instantiations (bits=4, 5, 6, mul1 cb=2)
#define INST_Q36_DENSE(BITS) \
  template __global__ void q36_dense_prehad_m128_kernel<BITS, false, false, 2>(const half*, const uint16_t*, void*, int, int, int, const half*); \
  template __global__ void q36_dense_prehad_m128_kernel<BITS, false, true,  2>(const half*, const uint16_t*, void*, int, int, int, const half*); \
  template __global__ void q36_dense_prehad_m64_2cta_kernel<BITS, false, false, 2>(const half*, const uint16_t*, void*, int, int, int, const half*); \
  template __global__ void q36_dense_prehad_m64_2cta_kernel<BITS, false, true,  2>(const half*, const uint16_t*, void*, int, int, int, const half*); \
  template __global__ void q36_dense_prehad_m16_splitk_kernel<BITS, false, false, 2, 128, 4>(const half*, const uint16_t*, void*, int, int, int, int*, const half*); \
  template __global__ void q36_dense_prehad_m16_splitk_kernel<BITS, false, true,  2, 128, 4>(const half*, const uint16_t*, void*, int, int, int, int*, const half*); \
  template __global__ void q36_dense_prehad_m16_splitk_kernel<BITS, false, false, 2, 256, 2>(const half*, const uint16_t*, void*, int, int, int, int*, const half*); \
  template __global__ void q36_dense_prehad_m16_splitk_kernel<BITS, false, true,  2, 256, 2>(const half*, const uint16_t*, void*, int, int, int, int*, const half*); \
  template __global__ void q36_dense_prehad_m16_multi_kernel<BITS, false, 2, 4>(const half*, const uint16_t*, void*, const half*, int, const half*, const uint16_t*, void*, const half*, int, const half*, const uint16_t*, void*, const half*, int, int, int, int*); \
  template __global__ void q36_dense_prehad_m16_multi_kernel<BITS, true,  2, 4>(const half*, const uint16_t*, void*, const half*, int, const half*, const uint16_t*, void*, const half*, int, const half*, const uint16_t*, void*, const half*, int, int, int, int*); \
  template __global__ void qwen4_dense_mtile_splitk_kernel<BITS, false, false, 2, 128, 4, 3, 128, (BITS <= 4 ? 4 : 3)>(const half*, const uint16_t*, void*, int, int, int, int*, const half*, const half*); \
  template __global__ void qwen4_dense_mtile_splitk_kernel<BITS, false, true,  2, 128, 4, 3, 128, (BITS <= 4 ? 4 : 3)>(const half*, const uint16_t*, void*, int, int, int, int*, const half*, const half*);

INST_Q36_DENSE(4)
INST_Q36_DENSE(5)
INST_Q36_DENSE(6)

// Grouped Split-K MoE MMA instantiations (bits=3, 4, mul1 cb=2)
#define INST_Q36_MOE(BITS, FP32, TN, STG, TH, MB) \
  template __global__ void qwen4_moe_grouped_splitk_kernel<BITS, false, FP32, 2, TN, 4, STG, TH, MB>( \
    const half*, const uint16_t*, void*, const int32_t*, int, int, int, int, uint64_t, int*, const half*, const half*);

INST_Q36_MOE(3, false, 128, 3, 128, 4)
INST_Q36_MOE(3, false, 256, 3, 128, 3)
INST_Q36_MOE(3, true,  128, 3, 128, 4)
INST_Q36_MOE(3, true,  256, 3, 128, 3)
INST_Q36_MOE(4, false, 128, 3, 128, 4)
INST_Q36_MOE(4, true,  128, 3, 128, 4)
INST_Q36_MOE(4, true,  256, 3, 128, 3)

template __global__ void q36_moe_grouped_gu_dual_kernel<3, false, 2, 128, 3, 4>(
  const half*, const uint16_t*, const uint16_t*, void*, void*, const int32_t*, int, int, int, uint64_t, int*, const half*, const half*, const half*, const half*);
template __global__ void q36_moe_grouped_gu_dual_kernel<4, false, 2, 128, 3, 4>(
  const half*, const uint16_t*, const uint16_t*, void*, void*, const int32_t*, int, int, int, uint64_t, int*, const half*, const half*, const half*, const half*);
